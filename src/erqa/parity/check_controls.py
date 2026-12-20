"""Audit per-trial evidence from two complete local Harbor jobs."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from harbor.models.task.task import Task
from harbor.publisher.packager import Packager
from tqdm import tqdm


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def trials(job: Path, agent: str) -> dict[str, Path]:
    summary = read(job / "result.json")
    if not summary.get("finished_at"):
        raise ValueError(f"{agent} job is not finished")
    stats = summary["stats"]
    if (
        summary["n_total_trials"] != 400
        or stats["n_completed_trials"] != 400
        or any(
            stats[k]
            for k in (
                "n_errored_trials",
                "n_cancelled_trials",
                "n_running_trials",
                "n_pending_trials",
            )
        )
    ):
        raise ValueError(f"Unexpected job totals for {agent}")
    mapped = {}
    for path in job.glob("*/result.json"):
        trial = read(path)
        key = trial["task_name"]
        if key in mapped:
            raise ValueError(f"Duplicate trial for {key} in {job.name}")
        if (
            trial["agent_info"]["name"] != agent
            or trial["config"]["agent"]["name"] != agent
        ):
            raise ValueError("Wrong agent")
        mapped[key] = path.parent
    if len(mapped) != 400 or list(job.glob("*/exception.txt")):
        raise ValueError(f"Incomplete {agent} job or exceptions present")
    return mapped


def audit(tasks: Path, oracle: Path, nop: Path, output: Path):
    runs = {"oracle": trials(oracle, "oracle"), "nop": trials(nop, "nop")}
    rows = []
    for directory in tqdm(
        sorted(tasks.glob("erqa-*")), desc="Validating control pairs"
    ):
        task = Task(directory)
        gold = read(directory / "tests/answer.json")["answer"]
        content_hash, _ = Packager.compute_content_hash(directory)
        digest = f"sha256:{content_hash}"
        for agent, job in runs.items():
            root = job[task.name]
            result = read(root / "result.json")
            lock = read(root / "lock.json")["task"]["digest"]
            actual = (root / "artifacts/app/answer.txt").read_text(encoding="utf-8")
            expected = 1 if agent == "oracle" else 0
            value = result["verifier_result"]["rewards"]["reward"]
            valid = (
                result["finished_at"]
                and result["exception_info"] is None
                and result["verifier_environment_mode"] == "separate"
                and result.get("reward_valid", True) is True
                and not isinstance(value, bool)
                and digest == lock
                and value
                == expected
                == float((root / "verifier/reward.txt").read_text(encoding="utf-8"))
                and (actual == gold + "\n" if expected else actual == "")
            )
            if not valid:
                raise ValueError(f"Inconsistent evidence for {agent} / {task.name}")
            rows.append(
                {
                    "task": task.name,
                    "digest": digest,
                    "agent": agent,
                    "trial_id": result["id"],
                    "reward": int(value),
                    "started_at": result["started_at"],
                    "finished_at": result["finished_at"],
                    "result_sha256": hashlib.sha256(
                        (root / "result.json").read_bytes()
                    ).hexdigest(),
                }
            )
    if (
        len(rows) != 800
        or len({r["trial_id"] for r in rows}) != 800
        or len({r["digest"] for r in rows}) != 400
    ):
        raise ValueError("Expected 400 distinct task revisions and 800 distinct trials")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "control-trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        agent: dict(Counter(r["reward"] for r in rows if r["agent"] == agent))
        for agent in runs
    }
    (output / "controls.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    for agent, counts in summary.items():
        passed = counts.get(1, 0)
        total = sum(counts.values())
        print(
            f"{agent.upper():6}  {passed:3}/{total} passed ({passed / total:.1%})"
            f"    reward=0: {counts.get(0, 0)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["tasks", "oracle", "nop", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    audit(**vars(parser.parse_args()))
