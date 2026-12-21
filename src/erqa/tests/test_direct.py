import asyncio
import json
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from harbor.models.agent.context import AgentContext

from erqa.parity_agent import ErqaDirect, load_parts, record_usage


def test_direct(tmp_path):
    root = tmp_path / "input"
    (root / "images").mkdir(parents=True)
    (root / "images/00.png").write_bytes(b"png")
    manifest = root / "question.json"
    manifest.write_text(
        json.dumps(
            {"question": "q", "content": [{"text": "q"}, {"image": "images/00.png"}]}
        ),
        encoding="utf-8",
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
        assert output.read_text(encoding="utf-8") == receipt["answer"]
        assert context.n_input_tokens == 7
    manifest.write_text(
        json.dumps({"question": "", "content": [{"image": "../answer.json"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_parts(root)


def test_reference_resume(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from parity import reference

    model = "gpt-6.3-astra"
    monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ERQA_GPT_API_KEY", "sensitive-placeholder")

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
    monkeypatch.setenv("ERQA_GPT_MAX_OUTPUT_TOKENS", "4096")
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=response)) as call:
        reference.run(*args, execute=True)
        path = tmp_path / "smoke" / model / "erqa-0000.json"
        saved = path.read_text(encoding="utf-8")
        row = json.loads(saved)
        assert row["requested_reasoning_effort"] == "high"
        assert row["reported_reasoning_effort"] == "high"
        assert row["max_output_tokens"] == 4096
        assert call.await_args is not None
        assert call.await_args.kwargs["json"]["max_output_tokens"] == 4096
        assert "sensitive-placeholder" not in saved and "example.invalid" not in saved
        reference.run(*args, execute=False)
        for invalid in (
            {"finish_reason": "stop"},
            {"http_status": 503},
            {"answer": []},
            {"output_limit_reached": True},
        ):
            path.write_text(json.dumps({**row, **invalid}), encoding="utf-8")
            with pytest.raises(RuntimeError, match="Incomplete|Malformed"):
                reference.run(*args, execute=False)
        path.write_text(saved, encoding="utf-8")
        monkeypatch.setenv("ERQA_GPT_MAX_OUTPUT_TOKENS", "4095")
        with pytest.raises(ValueError, match="Configuration changed"):
            reference.run(*args, execute=True)
        monkeypatch.setenv("ERQA_GPT_MAX_OUTPUT_TOKENS", "4096")
        monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://another.invalid")
        with pytest.raises(ValueError, match="Configuration changed"):
            reference.run(*args, execute=True)
        monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://example.invalid")
        monkeypatch.setenv("ERQA_GPT_EXPECTED_MODEL", "another-snapshot")
        with pytest.raises(RuntimeError, match="model ID"):
            reference.run(*args, execute=True)
        monkeypatch.delenv("ERQA_GPT_EXPECTED_MODEL")
        incomplete = json.loads(saved)
        del incomplete["endpoint_sha256"]
        path.write_text(json.dumps(incomplete), encoding="utf-8")
        with pytest.raises(ValueError, match="Configuration changed"):
            reference.run(*args, execute=False)
        call.assert_awaited_once()


@pytest.mark.parametrize("limit", [None, 4096])
def test_truncated_direct(tmp_path, monkeypatch, limit):
    if limit is not None:
        monkeypatch.setenv("ERQA_DEEPSEEK_MAX_OUTPUT_TOKENS", str(limit))
    expected = limit or 131_072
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
            "usage": {"completion_tokens": expected, "details": "private"},
        },
    )
    with (
        patch("erqa.parity_agent.load_parts", return_value=["q"]),
        patch("httpx.AsyncClient.post", new=AsyncMock(return_value=response)) as call,
    ):
        asyncio.run(agent.run("q", env, AgentContext()))
    assert call.await_args is not None
    assert call.await_args.kwargs["json"]["max_tokens"] == expected
    env.upload_file.assert_awaited_once()
    assert not (tmp_path / "errors.jsonl").exists()
    row = json.loads((tmp_path / "response.json").read_text(encoding="utf-8"))
    assert row["answer"] == "partial"
    assert row["output_limit_reached"] is True
    assert row["finish_reason"] == "length"
    assert row["resolved_model"] == model
    assert row["http_status"] == 200
    assert row["max_output_tokens"] == expected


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
    log = (directory / "errors/erqa-0000.jsonl").read_text(encoding="utf-8")
    assert "private" not in log
    first, second = map(json.loads, log.splitlines())
    assert first["http_status"] == 429
    assert second["finish_reason"] == "stop"
    assert first["request_sha256"] == second["request_sha256"]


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
        ({"thoughtsTokenCount": 19}, (None, None, 19)),
        ({}, (None, None, None)),
    ],
)
def test_usage_totals(usage, expected):
    ctx = AgentContext()
    record_usage(ctx, usage)
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == expected


@pytest.mark.parametrize(
    "message",
    [
        {},
        {"content": {}},
        {"content": False, "refusal": "A"},
        {"content": [], "refusal": None},
        {"content": "A", "refusal": 0},
        {"refusal": {}},
    ],
)
def test_malformed_chat_never_uploads_answer(tmp_path, monkeypatch, message):
    model = "deepseek-v4.1-flash"
    monkeypatch.setenv("ERQA_DEEPSEEK_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ERQA_DEEPSEEK_API_KEY", "dummy")
    agent = ErqaDirect(model_name=model, logs_dir=tmp_path)
    env = Mock(download_dir=AsyncMock(), upload_file=AsyncMock())
    data = {
        "model": model,
        "choices": [{"message": message, "finish_reason": "length"}],
    }
    with (
        patch("erqa.parity_agent.load_parts", return_value=["q"]),
        patch("httpx.AsyncClient.post", return_value=httpx.Response(200, json=data)),
        pytest.raises(RuntimeError, match="Malformed"),
    ):
        asyncio.run(agent.run("q", env, AgentContext()))
    env.upload_file.assert_not_awaited()
    assert not (tmp_path / "response.json").exists()
    error = json.loads((tmp_path / "errors.jsonl").read_text(encoding="utf-8"))
    assert "answer" not in error and error["http_status"] == 200
