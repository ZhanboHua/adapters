import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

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


def test_deepseek_replay_preserves_previous_limit():
    route = Route("deepseek-v4.1-flash", "chat", "https://example.invalid", "dummy")
    _, _, previous = request(route, ["q"], max_tokens=16_384)
    _, _, current = request(route, ["q"])
    assert previous["max_tokens"] == 16_384
    assert current == {**previous, "max_tokens": 131_072}
    with pytest.raises(ValueError, match="positive"):
        request(route, ["q"], max_tokens=0)


def test_neon_replay_preserves_previous_limit():
    route = Route("gemini-4-neon", "gemini", "https://example.invalid", "dummy")
    _, _, previous = request(route, ["q"], max_tokens=16_384)
    _, _, current = request(route, ["q"])
    assert previous["generationConfig"]["maxOutputTokens"] == 16_384
    assert current == {**previous, "generationConfig": {"maxOutputTokens": 131_072}}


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
            "responses",
            {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "refusal", "refusal": "Declined"}],
                    }
                ],
            },
            "Declined",
            False,
        ),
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
            "gemini",
            {"candidates": [{"finishReason": "MAX_TOKENS", "content": None}]},
            "",
            True,
        ),
        (
            "gemini",
            {
                "candidates": [
                    {"finishReason": "MAX_TOKENS", "content": {"parts": None}}
                ]
            },
            "",
            True,
        ),
        (
            "chat",
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": None, "refusal": "Declined"},
                    }
                ]
            },
            "Declined",
            False,
        ),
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


@pytest.mark.parametrize(
    ("model", "family", "protocol", "field"),
    [
        ("openai/gpt-5", "GPT", "responses", "max_output_tokens"),
        ("anthropic/claude-sonnet-4-5-20250929", "CLAUDE", "messages", "max_tokens"),
        ("custom/qwen2.5-vl", "QWEN2_5", "chat", "max_tokens"),
        ("gemini-4-neon", "GEMINI", "gemini", "maxOutputTokens"),
    ],
)
def test_family_limits(monkeypatch, model, family, protocol, field):
    prefix = f"ERQA_{family}_"
    monkeypatch.setenv(prefix + "PROTOCOL", protocol)
    monkeypatch.setenv(prefix + "BASE_URL", "https://example.invalid")
    monkeypatch.setenv(prefix + "API_KEY", "dummy")
    monkeypatch.setenv(prefix + "MAX_OUTPUT_TOKENS", "2048")
    route = Route.from_env(model)
    assert route.model == model.split("/")[-1]
    body = request(route, ["q"])[2]
    assert body.get("generationConfig", body)[field] == 2048


@pytest.mark.parametrize("limit", ["", "0", "-1", "1.5", "8k", "  ", "1_024"])
def test_invalid_limit(monkeypatch, limit):
    monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ERQA_GPT_API_KEY", "dummy")
    monkeypatch.setenv("ERQA_GPT_MAX_OUTPUT_TOKENS", limit)
    with pytest.raises(ValueError, match="ERQA_GPT_MAX_OUTPUT_TOKENS"):
        Route.from_env("gpt-6.3-astra")


@pytest.mark.parametrize(
    ("kind", "data"),
    [
        (
            "chat",
            {"choices": [{"message": {"content": "A"}, "finish_reason": "end_turn"}]},
        ),
        (
            "gemini",
            {
                "candidates": [
                    {"content": {"parts": [{"text": "A"}]}, "finishReason": "stop"}
                ]
            },
        ),
        (
            "messages",
            {"content": [{"type": "text", "text": "A"}], "stop_reason": "completed"},
        ),
        (
            "responses",
            {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "A"}],
                    }
                ],
                "status": "STOP",
            },
        ),
        (
            "responses",
            {
                "output": [],
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            },
        ),
        (
            "responses",
            {
                "output": {},
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
        ),
        ("gemini", {"candidates": [{"content": [], "finishReason": "MAX_TOKENS"}]}),
        (
            "gemini",
            {"candidates": [{"content": {"parts": {}}, "finishReason": "MAX_TOKENS"}]},
        ),
        ("gemini", {"candidates": [{"content": None, "finishReason": "STOP"}]}),
    ],
)
def test_invalid_completion(kind, data):
    route = Route("model", kind, "https://example.invalid", "dummy")
    field = "modelVersion" if kind == "gemini" else "model"
    response = httpx.Response(200, json={field: route.model, **data})
    with (
        patch("httpx.AsyncClient.post", return_value=response),
        pytest.raises(RuntimeError, match="Malformed|Incomplete"),
    ):
        asyncio.run(query(route, ["q"]))
