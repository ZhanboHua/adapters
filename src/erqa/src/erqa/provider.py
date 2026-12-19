"""Single-request vision transports shared by the two ERQA runners."""

import base64
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

MODELS = {
    "gemini-4-neon": "gemini",
    "gpt-6.3-astra": "responses",
    "claude-fable-5-2": "messages",
    "deepseek-v4.1-flash": "chat",
}
Part = str | bytes


@dataclass(frozen=True)
class Route:
    model: str
    protocol: str
    base_url: str
    key: str = field(repr=False)
    expected_model: str | None = None

    def __post_init__(self) -> None:
        if self.expected_model is not None and not self.expected_model.strip():
            raise ValueError("Expected model ID cannot be blank")

    def validate_model(self, resolved: object) -> None:
        expected = self.model if self.expected_model is None else self.expected_model
        if resolved != expected:
            raise RuntimeError(
                f"Missing or unexpected model ID (expected {expected!r})"
            )

    @classmethod
    def from_env(cls, model: str) -> "Route":
        prefix = "ERQA_" + model.split("-")[0].upper()
        return cls(
            model,
            os.getenv(prefix + "_PROTOCOL", MODELS[model]),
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
    route: Route, parts: list[Part], max_tokens: int = 8192
) -> tuple[str, dict, dict]:
    base = route.base_url.rstrip("/")
    endpoint = urlsplit(base)
    if (
        endpoint.scheme != "https"
        or endpoint.username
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
    if kind == "messages":
        return (
            base + "/messages",
            {"x-api-key": route.key, "anthropic-version": "2023-06-01"},
            {"model": route.model, "messages": messages, "max_tokens": max_tokens},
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
            },
        )
    if kind == "chat":
        return (
            base + "/chat/completions",
            headers,
            {"model": route.model, "messages": messages, "max_tokens": max_tokens},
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
        return "".join(x["text"] for x in data["content"] if x["type"] == "text"), data[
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
    route: Route, parts: list[Part], max_tokens: int = 8192
) -> dict[str, Any]:
    url, headers, payload = request(route, parts, max_tokens)
    identity = request_identity(route, url, payload)
    start = time.monotonic()
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(480, connect=20), trust_env=False
    ) as client:
        try:
            response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as err:
            raise RuntimeError(type(err).__name__) from None
    if response.status_code != 200:
        raise RuntimeError(f"Provider HTTP {response.status_code}")
    data = response.json()
    resolved = data.get("modelVersion" if route.protocol == "gemini" else "model")
    route.validate_model(resolved)
    text, finish = parse(route.protocol, data)
    if finish not in {
        "stop",
        "completed",
        "end_turn",
        "STOP",
        "refusal",
    } or not isinstance(text, str):
        raise RuntimeError("Incomplete model response")
    return {
        "answer": text,
        **identity,
        "resolved_model": resolved,
        "usage": data.get("usage", data.get("usageMetadata", {})),
        "finish_reason": finish,
        "elapsed_sec": round(time.monotonic() - start, 3),
    }
