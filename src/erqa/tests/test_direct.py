import asyncio
import json
import shutil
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
    response = httpx.Response(status, json={"status": "incomplete", "output": []})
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
