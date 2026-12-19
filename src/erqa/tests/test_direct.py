import asyncio
import json
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from harbor.models.agent.context import AgentContext

from erqa.parity_agent import ErqaDirect, load_parts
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


def test_incomplete_direct(tmp_path, monkeypatch):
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
        pytest.raises(RuntimeError, match="Incomplete"),
    ):
        asyncio.run(agent.run("q", env, AgentContext()))
    assert call.await_args is not None
    assert call.await_args.kwargs["json"]["max_tokens"] == 131_072
    env.upload_file.assert_not_awaited()
    assert not (tmp_path / "response.json").exists()
    log = (tmp_path / "errors.jsonl").read_text()
    assert all(x not in log for x in ("dummy", "example.invalid", "partial", "private"))
    row = json.loads(log)
    assert row["usage"] == {"completion_tokens": 131_072}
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
