"""Direct, single-turn ERQA client for Harbor."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .options import ErqaOptions
from .provider import Part, Route, input_tokens, query


def load_parts(inputs: Path) -> list[Part]:
    manifest = json.loads((inputs / "question.json").read_text(encoding="utf-8"))
    parts: list[Part] = []
    for block in manifest["content"]:
        if set(block) == {"text"}:
            parts.append(block["text"])
        elif set(block) == {"image"} and re.fullmatch(
            r"images/[0-9]{2}\.png", block["image"]
        ):
            path = inputs / block["image"]
            if not path.resolve().is_relative_to(inputs.resolve()):
                raise ValueError("Image outside input directory")
            parts.append(path.read_bytes())
        else:
            raise ValueError("Unexpected ERQA block")
    if "".join(p for p in parts if isinstance(p, str)) != manifest["question"]:
        raise ValueError("Question segments disagree with the original prompt")
    return parts


def record_usage(context: AgentContext, usage: dict) -> None:
    """Count cache reads within input and reasoning within output, once."""
    context.n_input_tokens = input_tokens(usage)
    if usage.keys() & {
        "promptTokenCount",
        "candidatesTokenCount",
        "thoughtsTokenCount",
    }:
        context.n_cache_tokens = usage.get("cachedContentTokenCount")
        if "candidatesTokenCount" in usage or "thoughtsTokenCount" in usage:
            context.n_output_tokens = (usage.get("candidatesTokenCount") or 0) + (
                usage.get("thoughtsTokenCount") or 0
            )
        return
    # Chat endpoints can also expose Messages-style counters. Their prompt
    # total already includes cache hits.
    if "prompt_tokens" not in usage and (
        "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage
    ):
        context.n_cache_tokens = usage.get("cache_read_input_tokens") or 0
    else:
        details = usage.get("input_tokens_details") or usage.get(
            "prompt_tokens_details"
        )
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        context.n_cache_tokens = usage.get(
            "prompt_cache_hit_tokens",
            cached if cached is not None else usage.get("cache_read_input_tokens"),
        )
    context.n_output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))


class ErqaDirect(BaseAgent):
    capabilities = AgentCapabilities(reasoning_effort=True)
    options_model = ErqaOptions
    options: ErqaOptions

    @staticmethod
    def name() -> str:
        return "erqa-direct"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        if not self.model_name:
            raise ValueError("Missing model for erqa-direct")
        route = Route.from_env(self.model_name, self.options)
        with TemporaryDirectory(dir=self.logs_dir) as tmp:
            inputs = Path(tmp) / "input"
            await environment.download_dir("/app/input", inputs)
            result = await query(
                route, load_parts(inputs), error_log=self.logs_dir / "errors.jsonl"
            )
            output = Path(tmp) / "answer.txt"
            output.write_text(result["answer"], encoding="utf-8")
            (self.logs_dir / "response.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            await environment.upload_file(output, "/app/answer.txt")
        record_usage(context, result["usage"])
        rates = self.options.model_info
        if (
            rates.input_cost_per_token is not None
            and rates.output_cost_per_token is not None
            and context.n_input_tokens is not None
            and context.n_output_tokens is not None
        ):
            context.cost_usd = (
                context.n_input_tokens * rates.input_cost_per_token
                + context.n_output_tokens * rates.output_cost_per_token
            )
        context.metadata = {k: v for k, v in result.items() if k != "answer"}
