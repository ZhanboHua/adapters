"""Compare generated inputs against the original ERQA script without network access."""

import argparse
import json
import runpy
import tomllib
from collections import Counter
from pathlib import Path

from harbor.models.task.config import TaskConfig
from reference import HARNESS, official
from tqdm import tqdm

from erqa.adapter import TEMPLATE
from erqa.dataset import SHA256
from erqa.parity_agent import load_parts


def audit(upstream, tasks):
    verifier = TEMPLATE / "tests/verify.py"
    score = runpy.run_path(str(verifier))["score"]
    progress = tqdm(total=400, desc="Comparing official ERQA inputs", unit="task")
    counts = Counter()
    answers = []

    def capture(i, expected):
        name = f"erqa-{i:04d}"
        task = tasks / name
        config = TaskConfig.model_validate(
            tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
        )
        if config.task is None or config.task.name != f"google-deepmind/{name}":
            raise ValueError(f"Task name mismatch at {i}")
        public = task / "environment/input"
        blocks = load_parts(public)
        if blocks != expected:
            raise ValueError(f"Different input at {i}")
        gold = json.loads((task / "tests/answer.json").read_text(encoding="utf-8"))[
            "answer"
        ]
        if (task / "tests/verify.py").read_bytes() != verifier.read_bytes():
            raise ValueError(f"Verifier drift at {i}")
        wrong = "ABCD"[("ABCD".index(gold) + 1) % 4]
        for text, value in [
            (gold, 1),
            (gold.lower() + ".\n", 1),
            (wrong, 0),
            ("", 0),
            ("(" + gold + ")", 0),
            ("Answer: " + gold, 0),
            (gold + " because", 0),
        ]:
            if score(text, gold) != value:
                raise ValueError(f"Scoring mismatch at {i}")
            counts["scoring_checks"] += 1
        images = sum(isinstance(x, bytes) for x in blocks)
        counts["images"] += images
        counts["multi_image"] += int(images > 1)
        counts["nonzero_positions"] += int(
            any(
                json.loads((public / "question.json").read_text(encoding="utf-8"))[
                    "visual_indices"
                ]
            )
        )
        answers.append(gold)
        progress.update()
        return gold.lower() + ".\n"

    total, correct = official(upstream, "full", capture)
    progress.close()
    if (total, correct) != (400, 400):
        raise ValueError(f"Upstream accepted {correct} of {total} oracle answers")
    return {
        "source_sha256": SHA256,
        "harness_sha256": HARNESS,
        "identical_requests": len(answers),
        "official_correct": correct,
        **counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    options = parser.parse_args()
    print(json.dumps(audit(options.upstream, options.tasks), indent=2))
