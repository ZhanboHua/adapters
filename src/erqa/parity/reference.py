"""Run the pinned upstream harness with a replaceable model transport."""

import argparse
import asyncio
import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from harbor.cli.utils import parse_kwargs

from erqa.dataset import load_split, records, source_bytes
from erqa.options import ErqaOptions
from erqa.parity_agent import ErqaDirect
from erqa.provider import Route, query, request, request_identity, validate_answer

HARNESS = "2fb26aa3b0c343b729c1ef2a864e64c60d58a2a6eae57664437282330debc8de"


def official(root: Path, split: str, respond):
    """Retain upstream decoding, interleaving, PNG serialization and scoring."""
    script = root / "eval_harness.py"
    if hashlib.sha256(script.read_bytes()).hexdigest() != HARNESS:
        raise ValueError("Unexpected ERQA evaluation harness")
    data = source_bytes(root / "data/erqa.tfrecord")
    items = load_split(data, split)
    spec = importlib.util.spec_from_file_location("erqa_upstream", script)
    if spec is None or spec.loader is None:
        raise ImportError(script)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    summary = []
    failures = []
    issued = 0

    def capture(**kwargs):
        nonlocal issued
        if failures:
            raise reference.ResourceExhaustedError("Previous request failed")
        try:
            parts = [
                p["text"]
                if p["type"] == "text"
                else base64.b64decode(p["image_url"]["url"].split(",")[1])
                for p in kwargs["messages"][0]["content"]
            ]
            text = respond(items[issued].index, parts)
            issued += 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
            )
        except Exception as exc:
            failures.append(exc)
            raise

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=capture))
    )
    with TemporaryDirectory() as scratch:
        source = Path(scratch) / "selected.tfrecord"
        indices = {x.index for x in items}
        with source.open("wb") as f:
            for i, (frame, _) in enumerate(records(data)):
                if i in indices:
                    f.write(frame)
        args = [
            "eval_harness.py",
            "--api",
            "openai",
            "--num_examples",
            str(len(items)),
            "--tfrecord_path",
            str(source),
            "--max_retries",
            "1",
            "--connection_retries",
            "1",
        ]
        # The reference harness prints labels. Keep its stdout out of model logs.
        with (
            patch.object(sys, "argv", args),
            patch.object(
                reference,
                "configure_openai_api",
                return_value=([client], ["transport"]),
            ),
            patch.object(
                reference,
                "print_summary",
                side_effect=lambda *args: summary.append(args[:2]),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            reference.main()
    if failures:
        raise failures[0]
    if issued != len(items) or len(summary) != 1 or summary[0][0] != len(items):
        raise RuntimeError(
            f"Missing upstream responses: {issued} issued, summary {summary}"
        )
    return summary[0]


def run(
    upstream: Path,
    split: str,
    model: str,
    output: Path,
    execute: bool,
    agent_kwargs: list[str] | None = None,
):
    """Resume an explicitly selected run only if existing requests still match."""
    options = ErqaDirect.parse_options(parse_kwargs(agent_kwargs))
    if not isinstance(options, ErqaOptions):
        raise TypeError("Expected ERQA agent options")
    route = Route.from_env(model, options)
    directory = output / split / route.model
    directory.mkdir(parents=True, exist_ok=True)

    def answer(index, parts):
        path = directory / f"erqa-{index:04d}.json"
        if path.exists():
            receipt = json.loads(path.read_text(encoding="utf-8"))
            url, _, body = request(route, parts)
            identity = request_identity(route, url, body)
            route.validate_model(receipt.get("resolved_model"))
            input_limit = route.options.model_info.max_input_tokens
            if receipt.get("max_input_tokens") != input_limit or any(
                receipt.get(k) != v for k, v in identity.items()
            ):
                raise ValueError(f"Configuration changed at {index}")
            return validate_answer(route.protocol, receipt)
        if not execute:
            raise ValueError(
                f"No saved response at {index}. Use --execute only for an approved live run."
            )
        error_log = directory / "errors" / f"{path.stem}.jsonl"
        receipt = asyncio.run(query(route, parts, error_log=error_log))
        with path.open("x", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
        return receipt["answer"]

    total, correct = official(upstream, split, answer)
    summary = {"total": total, "correct": correct, "accuracy": correct / total}
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=["smoke", "parity"])
    parser.add_argument("--model", required=True, help="Model ID or provider/model")
    parser.add_argument(
        "--ak",
        "--agent-kwarg",
        dest="agent_kwargs",
        action="append",
        help="Repeatable key=value option, as in harbor run.",
    )
    parser.add_argument(
        "--execute", action="store_true", help="Send missing requests to the provider"
    )
    run(**vars(parser.parse_args()))
