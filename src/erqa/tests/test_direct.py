import asyncio
import json
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from harbor.models.agent.context import AgentContext

from erqa.parity_agent import ErqaDirect, load_parts, record_usage
from erqa.provider import MODELS, Route, parse, query, request


@pytest.mark.parametrize("model,kind", MODELS.items())
def test_request(model, kind):
    route = Route(model, kind, "https://example.invalid/v1", "sensitive-placeholder")
    url, _, payload = request(route, [b"ab", "q", b"cd"])
    assert "sensitive-placeholder" not in repr(route) + url + str(payload)
    assert "temperature" not in payload
    if kind == "gemini":
        assert payload["generationConfig"]["maxOutputTokens"] == 131_072
    elif kind == "responses":
        assert payload["max_output_tokens"] == 131_072
    elif model == "claude-opus-5-5":
        assert payload["max_tokens"] == 128_000
    else:
        assert payload["max_tokens"] == 131_072
    if model == "gpt-6.3-astra":
        assert payload["reasoning"] == {"effort": "high"}
        assert "instructions" not in payload
        assert "reasoning_effort" not in payload
    else:
        assert "reasoning" not in payload and "reasoning_effort" not in payload
    if model == "claude-opus-5-5":
        assert payload["output_config"] == {"effort": "high"}
        assert "system" not in payload
    else:
        assert "output_config" not in payload
    encoded = json.dumps(payload)
    assert encoded.index("YWI=") < encoded.index('"q"') < encoded.index("Y2Q=")
    assert url.count("/v1") == 1


@pytest.mark.parametrize("reported", [None, "high"])
def test_opus_effort_receipt(reported):
    route = Route("claude-opus-5-5", "messages", "https://example.invalid", "dummy")
    data = {
        "model": route.model,
        "content": [{"type": "text", "text": "B"}],
        "stop_reason": "end_turn",
    }
    if reported:
        data["output_config"] = {"effort": reported}
    response = httpx.Response(200, json=data)
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=response)) as call:
        row = asyncio.run(query(route, ["q"]))
    assert call.await_args is not None
    assert call.await_args.kwargs["json"]["output_config"] == {"effort": "high"}
    assert row["requested_reasoning_effort"] == "high"
    assert row["max_output_tokens"] == 128_000
    assert row.get("reported_reasoning_effort") == reported


def test_astra_chat_effort():
    route = Route("gpt-6.3-astra", "chat", "https://example.invalid", "dummy")
    _, _, body = request(route, ["q"])
    assert body["reasoning_effort"] == "high"
    assert "reasoning" not in body


def test_responses():
    text = " Answer: A.\n"
    assert (
        parse(
            "responses",
            {
                "output": [
                    {"type": "reasoning"},
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": text}],
                    },
                ],
                "status": "completed",
            },
        )[0]
        == text
    )
    assert (
        parse(
            "chat",
            {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]},
        )[0]
        == text
    )
    assert (
        parse(
            "messages",
            {
                "content": [{"type": "thinking"}, {"type": "text", "text": text}],
                "stop_reason": "end_turn",
            },
        )[0]
        == text
    )
    assert (
        parse(
            "gemini",
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "ignored"},
                                {"text": text},
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        )[0]
        == text
    )


@pytest.mark.parametrize("status", [429, 503, 200])
def test_invalid_response(status):
    route = Route("model", "responses", "https://example.invalid", "dummy")
    response = httpx.Response(
        status, json={"model": "model", "status": "incomplete", "output": []}
    )
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=response)) as call:
        with pytest.raises(RuntimeError):
            asyncio.run(query(route, ["q"]))
        assert call.await_count == 1


def test_direct(tmp_path):
    root = tmp_path / "input"
    (root / "images").mkdir(parents=True)
    (root / "images/00.png").write_bytes(b"png")
    manifest = root / "question.json"
    manifest.write_text(
        json.dumps(
            {"question": "q", "content": [{"text": "q"}, {"image": "images/00.png"}]}
        )
    )
    output = tmp_path / "response.txt"

    async def download(src, dst):
        assert src == "/app/input"
        shutil.copytree(root, dst)

    async def upload(src, dst):
        assert dst == "/app/answer.txt"
        shutil.copyfile(src, output)

    agent = ErqaDirect(model_name="gpt-6.3-astra", logs_dir=tmp_path)
    environment = Mock(download_dir=download, upload_file=upload)
    receipt = {
        "answer": "Answer: C.\n",
        "usage": {"input_tokens": 7, "output_tokens": 3},
    }
    context = AgentContext()
    with (
        patch("erqa.parity_agent.Route.from_env"),
        patch("erqa.parity_agent.query", new=AsyncMock(return_value=receipt)) as call,
    ):
        asyncio.run(agent.run("Do not prepend this", environment, context))
        assert call.await_args is not None
        assert call.await_args.args[1] == ["q", b"png"]
        assert output.read_text() == receipt["answer"]
        assert context.n_input_tokens == 7
    manifest.write_text(
        json.dumps({"question": "", "content": [{"image": "../answer.json"}]})
    )
    with pytest.raises(ValueError):
        load_parts(root)


@pytest.mark.parametrize("model,kind", MODELS.items())
@pytest.mark.parametrize("resolved", [None, "wrong-snapshot"])
def test_reject_unverified_model(model, kind, resolved):
    route = Route(model, kind, "https://example.invalid", "dummy")
    field = "modelVersion" if kind == "gemini" else "model"
    data = {} if resolved is None else {field: resolved}
    response = httpx.Response(200, json=data)
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=response)) as call:
        with pytest.raises(RuntimeError, match="model ID"):
            asyncio.run(query(route, ["q"]))
        call.assert_awaited_once()


def test_gemini_snapshot(monkeypatch):
    monkeypatch.setenv("ERQA_GEMINI_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ERQA_GEMINI_API_KEY", "dummy")
    monkeypatch.delenv("ERQA_GEMINI_PROTOCOL", raising=False)
    monkeypatch.setenv("ERQA_GEMINI_EXPECTED_MODEL", "neon-snapshot")
    route = Route.from_env("gemini-4-neon")
    assert route.protocol == "gemini"
    response = httpx.Response(
        200,
        json={
            "modelVersion": "neon-snapshot",
            "candidates": [
                {"content": {"parts": [{"text": "A"}]}, "finishReason": "STOP"}
            ],
        },
    )
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=response)):
        receipt = asyncio.run(query(route, ["q"]))
        assert receipt["resolved_model"] == "neon-snapshot"
        assert receipt["answer"] == "A"
        monkeypatch.delenv("ERQA_GEMINI_EXPECTED_MODEL")
        with pytest.raises(RuntimeError, match="model ID"):
            asyncio.run(query(Route.from_env("gemini-4-neon"), ["q"]))
    monkeypatch.setenv("ERQA_GEMINI_EXPECTED_MODEL", " ")
    with pytest.raises(ValueError, match="blank"):
        Route.from_env("gemini-4-neon")


def test_reference_resume(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from parity import reference

    model = "gpt-6.3-astra"
    monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ERQA_GPT_API_KEY", "sensitive-placeholder")
    monkeypatch.delenv("ERQA_GPT_PROTOCOL", raising=False)
    monkeypatch.delenv("ERQA_GPT_EXPECTED_MODEL", raising=False)

    def harness(root, split, answer):
        return 1, int(answer(0, ["q"]) == "A")

    monkeypatch.setattr(reference, "official", harness)
    response = httpx.Response(
        200,
        json={
            "model": model,
            "status": "completed",
            "reasoning": {"effort": "high"},
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "A"}]}
            ],
        },
    )
    args = (tmp_path, "smoke", model, tmp_path)
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=response)) as call:
        reference.run(*args, execute=True)
        path = tmp_path / "smoke" / model / "erqa-0000.json"
        saved = path.read_text()
        row = json.loads(saved)
        assert row["requested_reasoning_effort"] == "high"
        assert row["reported_reasoning_effort"] == "high"
        assert "sensitive-placeholder" not in saved and "example.invalid" not in saved
        reference.run(*args, execute=False)
        monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://another.invalid")
        with pytest.raises(ValueError, match="Configuration changed"):
            reference.run(*args, execute=True)
        monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://example.invalid")
        monkeypatch.setenv("ERQA_GPT_EXPECTED_MODEL", "another-snapshot")
        with pytest.raises(RuntimeError, match="model ID"):
            reference.run(*args, execute=True)
        monkeypatch.delenv("ERQA_GPT_EXPECTED_MODEL")
        legacy = json.loads(saved)
        del legacy["endpoint_sha256"]
        path.write_text(json.dumps(legacy))
        with pytest.raises(ValueError, match="Configuration changed"):
            reference.run(*args, execute=False)
        call.assert_awaited_once()


def test_deepseek_replay_preserves_previous_limit():
    route = Route("deepseek-v4.1-flash", "chat", "https://example.invalid", "dummy")
    _, _, previous = request(route, ["q"], max_tokens=16_384)
    _, _, current = request(route, ["q"])
    assert previous["max_tokens"] == 16_384
    assert current == {**previous, "max_tokens": 131_072}


def test_neon_replay_preserves_previous_limit():
    route = Route("gemini-4-neon", "gemini", "https://example.invalid", "dummy")
    _, _, previous = request(route, ["q"], max_tokens=16_384)
    _, _, current = request(route, ["q"])
    assert previous["generationConfig"]["maxOutputTokens"] == 16_384
    assert current == {**previous, "generationConfig": {"maxOutputTokens": 131_072}}


def test_truncated_direct(tmp_path, monkeypatch):
    model = "deepseek-v4.1-flash"
    monkeypatch.setenv("ERQA_DEEPSEEK_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ERQA_DEEPSEEK_API_KEY", "dummy")
    agent = ErqaDirect(model_name=model, logs_dir=tmp_path)
    env = Mock(download_dir=AsyncMock(), upload_file=AsyncMock())
    response = httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"finish_reason": "length", "message": {"content": "partial"}}],
            "usage": {"completion_tokens": 131_072, "details": "private"},
        },
    )
    with (
        patch("erqa.parity_agent.load_parts", return_value=["q"]),
        patch("httpx.AsyncClient.post", new=AsyncMock(return_value=response)) as call,
    ):
        asyncio.run(agent.run("q", env, AgentContext()))
    assert call.await_args is not None
    assert call.await_args.kwargs["json"]["max_tokens"] == 131_072
    env.upload_file.assert_awaited_once()
    assert not (tmp_path / "errors.jsonl").exists()
    row = json.loads((tmp_path / "response.json").read_text(encoding="utf-8"))
    assert row["answer"] == "partial"
    assert row["output_limit_reached"] is True
    assert row["finish_reason"] == "length"
    assert row["resolved_model"] == model
    assert row["http_status"] == 200
    assert row["max_output_tokens"] == 131_072


def test_reference_failure_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from parity import reference

    model = "deepseek-v4.1-flash"
    monkeypatch.setenv("ERQA_DEEPSEEK_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ERQA_DEEPSEEK_API_KEY", "dummy")
    monkeypatch.setattr(
        reference,
        "official",
        lambda root, split, answer: (1, int(answer(0, ["q"]) == "A")),
    )
    args = (tmp_path, "smoke", model, tmp_path)
    response = httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"finish_reason": "stop", "message": {"content": " "}}],
        },
    )
    with patch(
        "httpx.AsyncClient.post",
        new=AsyncMock(side_effect=[httpx.Response(429, text="private"), response]),
    ) as call:
        for reason in ("HTTP 429", "Incomplete"):
            with pytest.raises(RuntimeError, match=reason):
                reference.run(*args, execute=True)
        with pytest.raises(ValueError, match="No saved response"):
            reference.run(*args, execute=False)
        assert call.await_count == 2
    directory = tmp_path / "smoke" / model
    assert not (directory / "erqa-0000.json").exists()
    log = (directory / "errors/erqa-0000.jsonl").read_text()
    assert "private" not in log
    first, second = map(json.loads, log.splitlines())
    assert first["http_status"] == 429
    assert second["finish_reason"] == "stop"
    assert first["request_sha256"] == second["request_sha256"]


def test_provider_timeouts():
    route = Route("gemini-4-neon", "gemini", "https://example.invalid", "dummy")
    with (
        patch(
            "httpx.AsyncClient.send",
            new=AsyncMock(side_effect=httpx.ReadTimeout("timeout")),
        ) as send,
        pytest.raises(RuntimeError, match="ReadTimeout"),
    ):
        asyncio.run(query(route, ["q"]))
    send.assert_awaited_once()
    assert send.await_args is not None
    timeout = send.await_args.args[0].extensions["timeout"]
    assert timeout == {"connect": 20, "read": 1200, "write": 480, "pool": 480}


def test_route_override_and_provider_prefix(monkeypatch):
    monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ERQA_GPT_API_KEY", "dummy")
    monkeypatch.delenv("ERQA_GPT_PROTOCOL", raising=False)
    assert Route.from_env("openai/gpt-6.3-astra") == Route.from_env("gpt-6.3-astra")
    with pytest.raises(ValueError, match="ERQA_GPT_PROTOCOL"):
        Route.from_env("gpt-5")
    monkeypatch.setenv("ERQA_GPT_PROTOCOL", "responses")
    route = Route.from_env("openai/gpt-5")
    assert request(route, ["q"])[2]["model"] == "gpt-5"
    assert route.protocol == "responses"
    with pytest.raises(ValueError, match="model ID"):
        Route.from_env("provider/../../foo")


@pytest.mark.parametrize(
    ("kind", "payload", "text", "limited"),
    [
        ("messages", {"stop_reason": "refusal", "content": []}, "", False),
        (
            "messages",
            {
                "stop_reason": "max_tokens",
                "content": [{"type": "text", "text": "some text"}],
            },
            "some text",
            True,
        ),
        ("gemini", {"candidates": [{"finishReason": "MAX_TOKENS"}]}, "", True),
        (
            "chat",
            {"choices": [{"finish_reason": "length", "message": {"content": None}}]},
            "",
            True,
        ),
        (
            "responses",
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "reasoning"}],
            },
            "",
            True,
        ),
    ],
)
def test_explicit_model_stop(kind, payload, text, limited):
    field = "modelVersion" if kind == "gemini" else "model"
    route = Route("model", kind, "https://example.invalid", "dummy")
    response = httpx.Response(200, json={field: "model", **payload})
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=response)):
        result = asyncio.run(query(route, ["q"]))
    assert result["answer"] == text
    assert result.get("output_limit_reached", False) is limited


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {
                "promptTokenCount": 1206,
                "candidatesTokenCount": 2,
                "thoughtsTokenCount": 47473,
                "cachedContentTokenCount": 211,
            },
            (1206, 211, 47475),
        ),
        (
            {
                "input_tokens": 4,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 10,
                "output_tokens": 1,
            },
            (19, 10, 1),
        ),
        (
            {
                "prompt_tokens": 43,
                "prompt_cache_hit_tokens": 7,
                "completion_tokens": 21,
            },
            (43, 7, 21),
        ),
        (
            {
                "input_tokens": 42,
                "input_tokens_details": {"cached_tokens": 12},
                "output_tokens": 8,
                "output_tokens_details": {"reasoning_tokens": 6},
            },
            (42, 12, 8),
        ),
        (
            {
                "prompt_tokens": 11,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens": 6,
            },
            (11, 3, 6),
        ),
        (
            {
                "prompt_tokens": 374,
                "input_tokens": 374,
                "cache_read_input_tokens": 256,
                "completion_tokens": 128,
            },
            (374, 256, 128),
        ),
        ({}, (None, None, None)),
    ],
)
def test_usage_totals(usage, expected):
    ctx = AgentContext()
    record_usage(ctx, usage)
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == expected


@pytest.mark.parametrize(
    ("model", "provider", "path", "auth"),
    [
        (
            "gemini-4-neon",
            "google",
            "/v1beta/models/gemini-4-neon:generateContent",
            "x-goog-api-key",
        ),
        ("claude-opus-5-5", "anthropic", "/v1/messages", "x-api-key"),
        ("gpt-6.3-astra", "openai", "/v1/responses", "Authorization"),
        ("deepseek-v4.1-flash", "deepseek", "/v1/chat/completions", "Authorization"),
    ],
)
def test_native_and_custom_routes(monkeypatch, model, provider, path, auth):
    family = "ERQA_" + model.split("-")[0].upper()
    monkeypatch.delenv(family + "_PROTOCOL", raising=False)
    monkeypatch.delenv(family + "_EXPECTED_MODEL", raising=False)
    monkeypatch.setenv(family + "_BASE_URL", "https://native.invalid")
    monkeypatch.setenv(family + "_API_KEY", "native-key")
    native = Route.from_env(f"{provider}/{model}")
    parts = ["a", b"1", "b", b"2"]
    url, headers, body = request(native, parts)
    assert url == "https://native.invalid" + path
    assert (
        headers[auth] == ("Bearer " if auth == "Authorization" else "") + "native-key"
    )

    base = "https://custom.invalid/team"
    version = "/v1beta/" if provider == "google" else "/v1/"
    monkeypatch.setenv(family + "_BASE_URL", base + version)
    monkeypatch.setenv(family + "_API_KEY", "custom-key")
    custom = Route.from_env(f"custom/{model}")
    other_url, other_headers, other_body = request(custom, parts)
    assert other_url == base + path
    assert other_headers[auth] == headers[auth].replace("native-key", "custom-key")
    assert other_body == body
    assert "custom.invalid" not in repr(custom) and "custom-key" not in repr(custom)


@pytest.mark.parametrize("missing", ["BASE_URL", "API_KEY"])
def test_incomplete_route_never_falls_back(monkeypatch, missing):
    monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://custom.invalid")
    monkeypatch.setenv("ERQA_GPT_API_KEY", "custom-key")
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.invalid")
    monkeypatch.delenv("ERQA_GPT_PROTOCOL", raising=False)
    monkeypatch.delenv("ERQA_GPT_" + missing)
    with pytest.raises(ValueError, match="ERQA_GPT_" + missing):
        Route.from_env("openai/gpt-6.3-astra")


@pytest.mark.parametrize("field", ["metadata", "answer", "finish", "transport"])
def test_private_route_values_never_reach_receipts(tmp_path, field):
    route = Route("model", "chat", "https://private.invalid/team", "test-secret")
    echoed = f"{route.base_url} {route.key}"
    data = {
        "model": route.model,
        "choices": [
            {
                "message": {"content": echoed if field == "answer" else "A"},
                "finish_reason": echoed if field == "finish" else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 23,
            "prompt_tokens_details": {"cached_tokens": 11, "debug": [echoed]},
            route.key: 99,
        },
    }
    log = tmp_path / "errors.jsonl"
    post = AsyncMock(return_value=httpx.Response(200, json=data))
    if field == "transport":
        post.side_effect = httpx.InvalidURL(echoed)
    with patch("httpx.AsyncClient.post", new=post):
        if field == "metadata":
            receipt = asyncio.run(query(route, ["q"], error_log=log))
            assert receipt["usage"]["prompt_tokens"] == 23
            assert receipt["usage"]["prompt_tokens_details"]["cached_tokens"] == 11
            saved = json.dumps(receipt)
        else:
            with pytest.raises(RuntimeError) as exc:
                asyncio.run(query(route, ["q"], error_log=log))
            saved = str(exc.value) + log.read_text(encoding="utf-8")
    assert "private.invalid" not in saved and route.key not in saved
