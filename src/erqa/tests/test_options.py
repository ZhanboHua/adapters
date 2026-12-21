"""Exercise the same agent kwargs through Harbor and the upstream runner."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from harbor.agents.factory import AgentFactory
from harbor.cli.utils import parse_kwargs
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig

from erqa.options import ErqaOptions
from erqa.parity_agent import ErqaDirect
from erqa.provider import MODELS, Route, input_tokens, query, request, validate_answer

AGENT = "erqa.parity_agent:ErqaDirect"


@pytest.mark.parametrize("model,kind", MODELS.items())
def test_protocol_options(model, kind, monkeypatch):
    family = "ERQA_" + model.split("-")[0].upper()
    monkeypatch.setenv(family + "_BASE_URL", "https://example.invalid")
    monkeypatch.setenv(family + "_API_KEY", "dummy")
    monkeypatch.setenv(family + "_MAX_OUTPUT_TOKENS", "65536")
    options = ErqaOptions.model_validate(
        {
            "model_info": {"max_output_tokens": 8192},
            "reasoning_effort": "medium",
            "temperature": 0,
        }
    )
    route = Route.from_env(model, options)
    _, _, body = request(route, ["q"])
    expected = {
        "responses": {"reasoning": {"effort": "medium"}, "max_output_tokens": 8192},
        "messages": {"output_config": {"effort": "medium"}, "max_tokens": 8192},
        "chat": {"reasoning_effort": "medium", "max_tokens": 8192},
        "gemini": {
            "thinkingConfig": {"thinkingLevel": "MEDIUM"},
            "maxOutputTokens": 8192,
        },
    }[kind]
    config = body.get("generationConfig", body)
    assert config["temperature"] == 0
    assert all(config[key] == value for key, value in expected.items())
    assert "max_input_tokens" not in body and "model_info" not in body


@pytest.mark.parametrize("model", ["gpt-6.3-astra", "claude-opus-5-5"])
def test_default_suppresses_recorded_effort(model):
    options = ErqaOptions(reasoning_effort="default")
    route = Route(
        model, MODELS[model], "https://example.invalid", "dummy", options=options
    )
    body = request(route, ["q"])[2]
    assert "reasoning" not in body and "output_config" not in body


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_info": {"max_input_tokens": 0}},
        {"model_info": {"max_output_tokens": -1}},
        {"model_info": {"max_input_tokens": True}},
        {"model_info": {"max_output_tokens": 2.1}},
        {"model_info": {"max_output_token": 512}},
        {"model_info": {"input_cost_per_token": 0.1}},
        {"temperature": -1},
        {"temperature": float("nan")},
        {"reasoning_effort": "invalid"},
        {"reasoning_effort": "low", "max_thinking_tokens": 1024},
    ],
)
def test_bad_options_fail_preflight(kwargs):
    with pytest.raises(ValueError, match="Invalid kwargs"):
        ErqaDirect.preflight(kwargs=kwargs)


@pytest.mark.parametrize("kind", ["messages", "gemini"])
def test_explicit_thinking_budget(kind):
    options = ErqaOptions(max_thinking_tokens=1024)
    route = Route(
        "claude-opus-5-5", kind, "https://example.invalid", "dummy", options=options
    )
    body = request(route, ["q"])[2]
    if kind == "messages":
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
        assert "output_config" not in body
    else:
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 1024}
    with pytest.raises(ValueError, match="max_output_tokens"):
        request(route, ["q"], max_tokens=1024)


@pytest.mark.parametrize(
    ("kind", "kwargs"),
    [
        ("messages", {"max_thinking_tokens": 512}),
        ("responses", {"max_thinking_tokens": 2048}),
        ("chat", {"max_thinking_tokens": 2048}),
        ("gemini", {"reasoning_effort": "max"}),
    ],
)
def test_invalid_protocol_option(kind, kwargs):
    with pytest.raises(ValueError):
        Route(
            "model",
            kind,
            "https://example.invalid",
            "dummy",
            options=ErqaOptions.model_validate(kwargs),
        )


def test_over_budget_never_sends_or_truncates(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    options = ErqaOptions.model_validate({"model_info": {"max_input_tokens": 8}})
    route = Route("model", "chat", "https://example.invalid", "dummy", options=options)
    parts = ["before", b"image", "after"]
    with (
        patch("litellm.utils.token_counter", return_value=9) as counter,
        patch("httpx.AsyncClient.post") as post,
        pytest.raises(ValueError, match="Estimated input"),
    ):
        asyncio.run(query(route, parts))
    post.assert_not_called()
    content = counter.call_args.kwargs["messages"][0]["content"]
    assert [part["type"] for part in content] == ["text", "image_url", "text"]
    assert content[0]["text"] == "before" and content[-1]["text"] == "after"


def test_reported_usage_includes_cache_when_checking_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    options = ErqaOptions.model_validate({"model_info": {"max_input_tokens": 10}})
    route = Route(
        "model", "messages", "https://example.invalid", "dummy", options=options
    )
    data = {
        "model": "model",
        "content": [{"type": "text", "text": "A"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 4, "cache_read_input_tokens": 7},
    }
    log = tmp_path / "errors.jsonl"
    with (
        patch("litellm.utils.token_counter", return_value=10),
        patch("httpx.AsyncClient.post", return_value=httpx.Response(200, json=data)),
        pytest.raises(RuntimeError, match="Reported input"),
    ):
        asyncio.run(query(route, ["q"], error_log=log))
    error = json.loads(log.read_text(encoding="utf-8"))
    assert error["max_input_tokens"] == 10 and "answer" not in error


def test_cached_answer_with_null_usage():
    receipt = {
        "http_status": 200,
        "answer": "A",
        "finish_reason": "stop",
        "max_input_tokens": 10,
        "usage": None,
    }
    assert validate_answer("chat", receipt) == "A"
    with pytest.raises(RuntimeError, match="Incomplete"):
        validate_answer("chat", {**receipt, "finish_reason": "end_turn"})
    with pytest.raises(RuntimeError, match="Reported input"):
        validate_answer("chat", {**receipt, "usage": {"prompt_tokens": 11}})


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": "11"},
        {"promptTokenCount": True},
        {"input_tokens": 11, "cache_read_input_tokens": -1},
    ],
)
def test_invalid_counts_only_block_an_explicit_input_limit(usage):
    assert input_tokens(usage) is None
    with pytest.raises(RuntimeError, match="Invalid input token count"):
        input_tokens(usage, limit=10)


def test_same_kwargs_same_requests_and_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from parity import reference

    model = "gpt-6.3-astra"
    monkeypatch.setenv("ERQA_GPT_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ERQA_GPT_API_KEY", "dummy")
    kwargs = [
        'model_info={"max_input_tokens":8192,"max_output_tokens":2048,"input_cost_per_token":0.01,"output_cost_per_token":0.02}',
        "temperature=0",
        "reasoning_effort=low",
    ]
    config = AgentConfig(name=AGENT, model_name=model, kwargs=parse_kwargs(kwargs))
    AgentFactory.run_preflight(config, skip_credential_checks=True)
    agent = AgentFactory.create_agent_from_config(config, logs_dir=tmp_path)
    assert isinstance(agent, ErqaDirect)
    env = Mock(download_dir=AsyncMock(), upload_file=AsyncMock())
    context = AgentContext()
    parts = ["q", b"image"]
    data = {
        "model": model,
        "status": "completed",
        "usage": {"input_tokens": 40, "output_tokens": 3},
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "A"}]}
        ],
    }
    monkeypatch.setattr(
        reference,
        "official",
        lambda root, split, answer: (1, int(answer(0, parts) == "A")),
    )
    args = (tmp_path, "smoke", model, tmp_path)
    with (
        patch("erqa.parity_agent.load_parts", return_value=parts),
        patch("litellm.utils.token_counter", return_value=40),
        patch(
            "httpx.AsyncClient.post", return_value=httpx.Response(200, json=data)
        ) as post,
    ):
        asyncio.run(agent.run("unused", env, context))
        reference.run(*args, execute=True, agent_kwargs=kwargs)
        reference.run(*args, execute=False, agent_kwargs=kwargs)
        for changes in [
            [kwargs[0].replace("8192", "8193"), *kwargs[1:]],
            [kwargs[0].replace("2048", "4096"), *kwargs[1:]],
            [kwargs[0], "temperature=0.5", kwargs[2]],
            [*kwargs[:2], "reasoning_effort=high"],
        ]:
            with pytest.raises(ValueError, match="Configuration changed"):
                reference.run(*args, execute=True, agent_kwargs=changes)
    assert post.await_count == 2
    assert post.await_args_list[0] == post.await_args_list[1]
    assert context.cost_usd == pytest.approx(0.46)
    row = json.loads((tmp_path / "response.json").read_text(encoding="utf-8"))
    assert row["max_input_tokens"] == 8192 and row["max_output_tokens"] == 2048
    assert row["requested_reasoning_effort"] == "low" and row["temperature"] == 0
