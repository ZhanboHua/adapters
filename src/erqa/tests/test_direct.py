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
    encoded = json.dumps(payload)
    assert encoded.index("YWI=") < encoded.index('"q"') < encoded.index("Y2Q=")
    assert url.count("/v1") == 1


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
