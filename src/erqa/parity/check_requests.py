"""Check both experimental splits on all model transports without sending requests."""

import argparse
import json
from collections import Counter
from pathlib import Path

from reference import official

from erqa.parity_agent import load_parts
from erqa.provider import MODELS, Route, request


def check(upstream: Path, datasets: Path, split: str, n: int) -> Counter:
    counts = Counter()

    def compare(index, parts):
        task = datasets / f"erqa-{split}" / f"erqa-{index:04d}"
        direct = load_parts(task / "environment/input")
        for model, kind in MODELS.items():
            route = Route(model, kind, "https://example.invalid", "unused")
            if request(route, parts) != request(route, direct):
                raise ValueError(f"{kind} input mismatch for {task.name}")
            counts[f"{split}-{kind}"] += 1
        return json.loads((task / "tests/answer.json").read_text(encoding="utf-8"))[
            "answer"
        ]

    if official(upstream, split, compare) != (n, n):
        raise ValueError(f"Reference scorer disagrees with the {split} gold answers")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.upstream, args.datasets, "smoke", 8) + check(
        args.upstream, args.datasets, "parity", 40
    )
    print(json.dumps(result, indent=2))
