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

MODELS = {
    "gemini-4-neon": "gemini",
    "gpt-6.3-astra": "responses",
    "claude-opus-5-5": "messages",
    "deepseek-v4.1-flash": "chat",
}
Part = str | bytes


@dataclass(frozen=True)
class Route:
    model: str
    protocol: str
    base_url: str = field(repr=False)
    key: str = field(repr=False)
    expected_model: str | None = None

    @property
    def max_output_tokens(self) -> int:
        return 128_000 if self.model == "claude-opus-5-5" else 131_072

    def __post_init__(self) -> None:
        if self.expected_model is not None and not self.expected_model.strip():
            raise ValueError("Expected model ID cannot be blank")

    def validate_model(self, resolved: object) -> None:
        expected = self.model if self.expected_model is None else self.expected_model
        if resolved != expected:
            raise RuntimeError("Missing or unexpected model ID")

    @classmethod
    def from_env(cls, model: str) -> "Route":
        # A Harbor provider prefix is routing metadata, not part of the API ID.
        if not re.fullmatch(r"(?:[\w.-]+/)?[a-zA-Z0-9][a-zA-Z0-9._:-]*", model):
            raise ValueError("Expected a model ID or provider/model ID")
        model = model.rsplit("/", 1)[-1]
        prefix = "ERQA_" + model.split("-", 1)[0].upper()
        protocol = os.getenv(prefix + "_PROTOCOL") or MODELS.get(model)
        if not protocol or protocol not in MODELS.values():
            raise ValueError(
                f"Set {prefix}_PROTOCOL to gemini, responses, messages or chat"
            )
        for suffix in ("_BASE_URL", "_API_KEY"):
            if not os.getenv(prefix + suffix, "").strip():
                raise ValueError(f"Set {prefix}{suffix} before running ERQA")
        return cls(
            model,
            protocol,
            os.environ[prefix + "_BASE_URL"],
            os.environ[prefix + "_API_KEY"],
            os.getenv(prefix + "_EXPECTED_MODEL"),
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


def request(
    route: Route, parts: list[Part], max_tokens: int | None = None
) -> tuple[str, dict, dict]:
    if max_tokens is None:
        max_tokens = route.max_output_tokens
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
    content = [encode(part, kind) for part in parts]
    if kind == "gemini":
        base = base.removesuffix("/v1")
        if not base.endswith("/v1beta"):
            base += "/v1beta"
        return (
            f"{base}/models/{route.model}:generateContent",
            {"x-goog-api-key": route.key},
            {
                "contents": [{"role": "user", "parts": content}],
                "generationConfig": {"maxOutputTokens": max_tokens},
            },
        )
    if not base.endswith("/v1"):
        base += "/v1"
    messages = [{"role": "user", "content": content}]
    astra = route.model == "gpt-6.3-astra"
    if kind == "messages":
        return (
            base + "/messages",
            {"x-api-key": route.key, "anthropic-version": "2023-06-01"},
            {
                "model": route.model,
                "messages": messages,
                "max_tokens": max_tokens,
                **(
                    {"output_config": {"effort": "high"}}
                    if route.model == "claude-opus-5-5"
                    else {}
                ),
            },
        )
    headers = {"Authorization": "Bearer " + route.key}
    if kind == "responses":
        return (
            base + "/responses",
            headers,
            {
                "model": route.model,
                "input": messages,
                "max_output_tokens": max_tokens,
                "store": False,
                **({"reasoning": {"effort": "high"}} if astra else {}),
            },
        )
    if kind == "chat":
        return (
            base + "/chat/completions",
            headers,
            {
                "model": route.model,
                "messages": messages,
                "max_tokens": max_tokens,
                **({"reasoning_effort": "high"} if astra else {}),
            },
        )
    raise ValueError("Unrecognized protocol")


def parse(kind: str, data: dict) -> tuple[str, str]:
    if kind == "gemini":
        message = data["candidates"][0]
        return "".join(
            x.get("text", "")
            for x in message.get("content", {}).get("parts", [])
            if not x.get("thought")
        ), message["finishReason"]
    if kind == "responses":
        blocks = [
            part
            for x in data["output"]
            if x["type"] == "message"
            for part in x["content"]
        ]
        return "".join(
            x.get("text", x.get("refusal", ""))
            for x in blocks
            if x["type"] in ("output_text", "refusal")
        ), data["status"]
    if kind == "messages":
        content = data["content"]
        if not isinstance(content, list):
            raise TypeError("Invalid message content")
        return "".join(x["text"] for x in content if x["type"] == "text"), data[
            "stop_reason"
        ]
    choice = data["choices"][0]
    return choice["message"].get("content") or choice["message"].get(
        "refusal"
    ) or "", choice["finish_reason"]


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
    effort = (
        payload.get("reasoning", {}).get("effort")
        or payload.get("reasoning_effort")
        or payload.get("output_config", {}).get("effort")
    )
    if effort:
        receipt["requested_reasoning_effort"] = effort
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
    # Only explicit model decisions reach grading without a complete answer.
    reason = data.get("incomplete_details")
    truncated = (route.protocol, finish) in (
        ("chat", "length"),
        ("messages", "max_tokens"),
        ("gemini", "MAX_TOKENS"),
    ) or (
        route.protocol == "responses"
        and finish == "incomplete"
        and isinstance(reason, dict)
        and reason.get("reason") == "max_output_tokens"
    )
    refused = route.protocol == "messages" and finish == "refusal"
    if data.get("error") or not isinstance(text, str):
        raise failure("Malformed model response")
    if private(text):
        raise failure("Provider echoed private connection details")
    if truncated:
        receipt["output_limit_reached"] = True
    elif not refused and (
        finish not in ("stop", "completed", "end_turn", "STOP") or not text.strip()
    ):
        raise failure("Incomplete model response")
    return {
        **receipt,
        "answer": text,
        "usage": usage,
        "elapsed_sec": round(time.monotonic() - start, 3),
    }
