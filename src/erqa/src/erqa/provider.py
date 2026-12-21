"""Single-request vision transports shared by the two ERQA runners."""

import base64
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .options import ErqaOptions

MODELS = {
    "gemini-4-neon": "gemini",
    "gpt-6.3-astra": "responses",
    "claude-opus-5-5": "messages",
    "deepseek-v4.1-flash": "chat",
}
COMPLETED = {
    "gemini": "STOP",
    "responses": "completed",
    "messages": "end_turn",
    "chat": "stop",
}
TOKEN_LIMIT = {
    "gemini": "MAX_TOKENS",
    "responses": "incomplete",
    "messages": "max_tokens",
    "chat": "length",
}
Part = str | bytes


@dataclass(frozen=True)
class Route:
    model: str
    protocol: str
    base_url: str = field(repr=False)
    key: str = field(repr=False)
    expected_model: str | None = None
    options: ErqaOptions = field(default_factory=ErqaOptions)
    env_output_limit: int | None = None

    @property
    def max_output_tokens(self) -> int:
        default = 128_000 if self.model == "claude-opus-5-5" else 131_072
        return (
            self.options.model_info.max_output_tokens
            or self.env_output_limit
            or default
        )

    @property
    def effort(self) -> str | None:
        effort = self.options.reasoning_effort
        if effort == "default" or self.options.max_thinking_tokens is not None:
            return None
        if effort is not None:
            return effort
        # Preserve the two explicit effort settings in the recorded experiment.
        if self.model == "gpt-6.3-astra" and self.protocol in ("chat", "responses"):
            return "high"
        if self.model == "claude-opus-5-5" and self.protocol == "messages":
            return "high"
        return None

    def __post_init__(self) -> None:
        if self.expected_model is not None and not self.expected_model.strip():
            raise ValueError("Expected model ID cannot be blank")

        budget = self.options.max_thinking_tokens
        if budget is not None:
            if self.protocol not in ("messages", "gemini"):
                raise ValueError("max_thinking_tokens requires Messages or Gemini")
            if self.protocol == "messages" and budget < 1024:
                raise ValueError("Messages requires max_thinking_tokens >= 1024")
        if self.protocol == "gemini" and self.effort in ("none", "max"):
            raise ValueError("Unsupported Gemini reasoning_effort")

    def validate_model(self, resolved: object) -> None:
        expected = self.model if self.expected_model is None else self.expected_model
        if resolved != expected:
            raise RuntimeError("Missing or unexpected model ID")

    @classmethod
    def from_env(cls, model: str, options: ErqaOptions | None = None) -> "Route":
        # A Harbor provider prefix is routing metadata, not part of the API ID.
        if not re.fullmatch(r"(?:[\w.-]+/)?[a-zA-Z0-9][a-zA-Z0-9._:-]*", model):
            raise ValueError("Expected a model ID or provider/model ID")
        model = model.rsplit("/", 1)[-1]
        family = re.sub(r"[^A-Z0-9_]", "_", model.split("-", 1)[0].upper())
        prefix = f"ERQA_{family}"
        protocol = os.getenv(prefix + "_PROTOCOL") or MODELS.get(model)
        if protocol not in COMPLETED:
            raise ValueError(
                f"Set {prefix}_PROTOCOL to gemini, responses, messages or chat"
            )
        for suffix in ("_BASE_URL", "_API_KEY"):
            if not os.getenv(prefix + suffix, "").strip():
                raise ValueError(f"Set {prefix}{suffix} before running ERQA")
        options = options or ErqaOptions()
        limit_name = prefix + "_MAX_OUTPUT_TOKENS"
        raw_limit = os.getenv(limit_name)
        limit = None
        if options.model_info.max_output_tokens is None and raw_limit is not None:
            if not re.fullmatch(r"0*[1-9][0-9]*", raw_limit):
                raise ValueError(f"{limit_name} must be a positive integer")
            limit = int(raw_limit)
        return cls(
            model,
            protocol,
            os.environ[prefix + "_BASE_URL"],
            os.environ[prefix + "_API_KEY"],
            expected_model=os.getenv(prefix + "_EXPECTED_MODEL"),
            options=options,
            env_output_limit=limit,
        )


def encode(part: Part, protocol: str) -> dict:
    if isinstance(part, str):
        if protocol == "gemini":
            return {"text": part}
        return {
            "type": "input_text" if protocol == "responses" else "text",
            "text": part,
        }
    data = base64.b64encode(part).decode("ascii")
    if protocol == "gemini":
        return {"inlineData": {"mimeType": "image/png", "data": data}}
    if protocol == "messages":
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": data},
        }
    url = "data:image/png;base64," + data
    if protocol == "responses":
        return {"type": "input_image", "image_url": url}
    return {"type": "image_url", "image_url": {"url": url}}


def check_context(route: Route, parts: list[Part]) -> None:
    """Use Terminus 2's local estimate without dropping text or images."""
    limit = route.options.model_info.max_input_tokens
    if limit is None:
        return
    from litellm.utils import token_counter

    message = {"role": "user", "content": [encode(part, "chat") for part in parts]}
    estimate = token_counter(model=route.model, messages=[message])
    if estimate > limit:
        raise ValueError(
            f"Estimated input ({estimate}) exceeds max_input_tokens ({limit})"
        )


def request(
    route: Route, parts: list[Part], max_tokens: int | None = None
) -> tuple[str, dict, dict]:
    if max_tokens is None:
        max_tokens = route.max_output_tokens
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("Output limit must be a positive integer")
    base = route.base_url.rstrip("/")
    try:
        endpoint = urlsplit(base)
        # Validate the port here so parser errors cannot echo the supplied URL.
        _ = endpoint.port
    except ValueError:
        raise ValueError("Invalid API base") from None
    if (
        endpoint.scheme != "https"
        or not endpoint.hostname
        or endpoint.username is not None
        or any(c.isspace() for c in base)
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("Use an HTTPS API base without credentials or query strings.")
    kind = route.protocol
    check_context(route, parts)
    effort = route.effort
    budget = route.options.max_thinking_tokens
    if budget is not None and budget >= max_tokens:
        raise ValueError("max_thinking_tokens must be smaller than max_output_tokens")
    settings: dict[str, Any] = {}
    if route.options.temperature is not None:
        settings["temperature"] = route.options.temperature
    content = [encode(part, kind) for part in parts]
    if kind == "gemini":
        if effort:
            settings["thinkingConfig"] = {"thinkingLevel": effort.upper()}
        elif budget is not None:
            settings["thinkingConfig"] = {"thinkingBudget": budget}
        base = base.removesuffix("/v1")
        if not base.endswith("/v1beta"):
            base += "/v1beta"
        return (
            f"{base}/models/{route.model}:generateContent",
            {"x-goog-api-key": route.key},
            {
                "contents": [{"role": "user", "parts": content}],
                "generationConfig": {"maxOutputTokens": max_tokens, **settings},
            },
        )
    if not base.endswith("/v1"):
        base += "/v1"
    messages = [{"role": "user", "content": content}]
    if kind == "messages":
        if effort:
            settings["output_config"] = {"effort": effort}
        elif budget is not None:
            settings["thinking"] = {"type": "enabled", "budget_tokens": budget}
        return (
            base + "/messages",
            {"x-api-key": route.key, "anthropic-version": "2023-06-01"},
            {
                "model": route.model,
                "messages": messages,
                "max_tokens": max_tokens,
                **settings,
            },
        )
    headers = {"Authorization": "Bearer " + route.key}
    if kind == "responses":
        if effort:
            settings["reasoning"] = {"effort": effort}
        return (
            base + "/responses",
            headers,
            {
                "model": route.model,
                "input": messages,
                "max_output_tokens": max_tokens,
                "store": False,
                **settings,
            },
        )
    if kind == "chat":
        if effort:
            settings["reasoning_effort"] = effort
        return (
            base + "/chat/completions",
            headers,
            {
                "model": route.model,
                "messages": messages,
                "max_tokens": max_tokens,
                **settings,
            },
        )
    raise ValueError("Unrecognized protocol")


def _blocks(value: object) -> list:
    if not isinstance(value, list):
        raise TypeError("Expected a list of response blocks")
    return value


def parse(kind: str, data: dict) -> tuple[str, str]:
    """Extract only visible text. Missing output at a token limit can be valid."""
    if kind == "gemini":
        message = data["candidates"][0]
        content = message.get("content")
        parts = content.get("parts") if content is not None else None
        blocks = [] if parts is None else _blocks(parts)
        text = "".join(x.get("text", "") for x in blocks if not x.get("thought"))
        return text, message["finishReason"]
    if kind == "responses":
        fragments = []
        for item in _blocks(data["output"]):
            if item["type"] != "message":
                continue
            for part in _blocks(item["content"]):
                if part["type"] == "output_text":
                    fragments.append(part["text"])
                elif part["type"] == "refusal":
                    fragments.append(part["refusal"])
        return "".join(fragments), data["status"]
    if kind == "messages":
        blocks = _blocks(data["content"])
        text = "".join(x["text"] for x in blocks if x["type"] == "text")
        return text, data["stop_reason"]
    if kind == "chat":
        choice = data["choices"][0]
        message = choice["message"]
        if "content" not in message and "refusal" not in message:
            raise TypeError("Missing chat content")
        content, refusal = message.get("content"), message.get("refusal")
        if not isinstance(content, str | None) or not isinstance(refusal, str | None):
            raise TypeError("Invalid chat message")
        return content or refusal or "", choice["finish_reason"]
    raise ValueError("Unrecognized protocol")


def input_tokens(usage: dict | None, *, limit: int | None = None) -> int | None:
    """Prefer a prompt total over separate Messages counters to avoid double counting."""
    if not isinstance(usage, dict):
        return None
    if usage.get("promptTokenCount") is not None:
        counts = [usage["promptTokenCount"]]
    elif usage.get("prompt_tokens") is not None:
        counts = [usage["prompt_tokens"]]
    else:
        keys = (
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
        counts = [usage[key] for key in keys if usage.get(key) is not None]
    if not counts:
        return None
    if any(type(n) is not int or n < 0 for n in counts):
        if limit is not None:
            raise RuntimeError("Invalid input token count")
        return None
    total = sum(counts)
    if limit is not None and total > limit:
        raise RuntimeError(
            f"Reported input ({total}) exceeds max_input_tokens ({limit})"
        )
    return total


def validate_answer(protocol: str, receipt: dict) -> str:
    """Apply the same completion rules to new and cached answers."""
    answer = receipt.get("answer")
    finish = receipt.get("finish_reason")
    if (
        receipt.get("http_status") != 200
        or receipt.get("error") is not None
        or not isinstance(answer, str)
    ):
        raise RuntimeError("Malformed model response")
    limit = receipt.get("max_input_tokens")
    if limit is not None:
        input_tokens(receipt.get("usage"), limit=limit)
    limited = receipt.get("output_limit_reached", False)
    if limited is True and finish == TOKEN_LIMIT[protocol]:
        return answer
    refused = protocol == "messages" and finish == "refusal"
    complete = finish == COMPLETED[protocol] and bool(answer.strip())
    if limited is False and (refused or complete):
        return answer
    raise RuntimeError("Incomplete model response")


def request_identity(route: Route, url: str, payload: dict) -> dict[str, str]:
    """Bind saved results to the effective endpoint without storing credentials."""
    body = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return {
        "model": route.model,
        "protocol": route.protocol,
        "endpoint_sha256": hashlib.sha256(url.encode()).hexdigest(),
        "request_sha256": hashlib.sha256(body).hexdigest(),
    }


async def query(
    route: Route,
    parts: list[Part],
    max_tokens: int | None = None,
    *,
    error_log: Path | None = None,
) -> dict[str, Any]:
    if max_tokens is None:
        max_tokens = route.max_output_tokens
    url, headers, payload = request(route, parts, max_tokens)
    receipt: dict[str, Any] = {
        **request_identity(route, url, payload),
        "max_output_tokens": max_tokens,
    }
    effort = route.effort
    if effort:
        receipt["requested_reasoning_effort"] = effort
    if route.options.temperature is not None:
        receipt["temperature"] = route.options.temperature
    if route.options.max_thinking_tokens is not None:
        receipt["max_thinking_tokens"] = route.options.max_thinking_tokens
    if route.options.model_info.max_input_tokens is not None:
        receipt["max_input_tokens"] = route.options.model_info.max_input_tokens
    start = time.monotonic()

    # Compatible servers may echo request details in extra response fields.
    host = urlsplit(url).hostname

    def private(value: str) -> bool:
        return bool(route.key and route.key in value) or bool(
            host and host in value.lower()
        )

    def clean_metadata(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: clean_metadata(v) for k, v in value.items() if not private(k)}
        if isinstance(value, list):
            return [clean_metadata(v) for v in value]
        if isinstance(value, str) and private(value):
            return "[redacted]"
        return value

    def failure(reason: str) -> RuntimeError:
        if error_log is not None:
            receipt.update(error=reason, elapsed_sec=round(time.monotonic() - start, 3))
            error_log.parent.mkdir(parents=True, exist_ok=True)
            with error_log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(receipt) + "\n")
        return RuntimeError(reason)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(480, connect=20, read=1_200), trust_env=False
    ) as client:
        try:
            response = await client.post(url, json=payload, headers=headers)
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeError) as err:
            raise failure(type(err).__name__) from None
    receipt["http_status"] = response.status_code
    if response.status_code != 200:
        raise failure(f"Provider HTTP {response.status_code}")
    try:
        data = response.json()
    except ValueError:
        raise failure("Invalid provider JSON") from None
    if not isinstance(data, dict):
        raise failure("Invalid provider response")
    usage = data.get("usage", data.get("usageMetadata"))
    if not isinstance(usage, dict):
        usage = {}
    # Retain nested billing counters, but never persist echoed connection details.
    usage = clean_metadata(usage)
    receipt["usage"] = {k: v for k, v in usage.items() if isinstance(v, int)}
    resolved = data.get("modelVersion" if route.protocol == "gemini" else "model")
    try:
        route.validate_model(resolved)
    except RuntimeError as exc:
        raise failure(str(exc)) from None
    if private(resolved):
        raise failure("Invalid returned model ID")
    receipt["resolved_model"] = resolved
    reasoning = data.get(
        "output_config" if route.protocol == "messages" else "reasoning"
    )
    if effort and isinstance(reasoning, dict):
        reported = reasoning.get("effort")
        if isinstance(reported, str) and not private(reported):
            receipt["reported_reasoning_effort"] = reported
    try:
        text, finish = parse(route.protocol, data)
    except (AttributeError, IndexError, KeyError, TypeError):
        raise failure("Malformed model response") from None
    if not isinstance(finish, str) or private(finish):
        raise failure("Invalid finish reason")
    receipt["finish_reason"] = finish
    if data.get("error") is not None:
        raise failure("Malformed model response")
    if private(text):
        raise failure("Provider echoed private connection details")
    if finish == TOKEN_LIMIT[route.protocol]:
        if route.protocol == "responses":
            details = data.get("incomplete_details")
            if (
                not isinstance(details, dict)
                or details.get("reason") != "max_output_tokens"
            ):
                raise failure("Incomplete model response")
        receipt["output_limit_reached"] = True
    result = {**receipt, "answer": text, "usage": usage}
    try:
        validate_answer(route.protocol, result)
    except RuntimeError as exc:
        raise failure(str(exc)) from None
    result["elapsed_sec"] = round(time.monotonic() - start, 3)
    return result
