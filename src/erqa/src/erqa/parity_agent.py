"""Direct, single-turn ERQA client for Harbor."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .provider import Part, Route, query


def load_parts(inputs: Path) -> list[Part]:
    manifest = json.loads((inputs / "question.json").read_text())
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


class ErqaDirect(BaseAgent):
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
        route = Route.from_env(self.model_name)
        with TemporaryDirectory(dir=self.logs_dir) as tmp:
            inputs = Path(tmp) / "input"
            await environment.download_dir("/app/input", inputs)
            result = await query(
                route, load_parts(inputs), error_log=self.logs_dir / "errors.jsonl"
            )
            output = Path(tmp) / "answer.txt"
            output.write_text(result["answer"], encoding="utf-8")
            (self.logs_dir / "response.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2)
            )
            await environment.upload_file(output, "/app/answer.txt")
        usage = result["usage"]
        context.n_input_tokens = usage.get(
            "input_tokens", usage.get("prompt_tokens", usage.get("promptTokenCount"))
        )
        context.n_output_tokens = usage.get(
            "output_tokens",
            usage.get("completion_tokens", usage.get("candidatesTokenCount")),
        )
        context.metadata = {k: v for k, v in result.items() if k != "answer"}
