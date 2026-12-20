"""Recompute the stratified selection and verify the full and subset outputs."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from harbor.models.dataset.manifest import DatasetManifest
from harbor.models.task.task import Task
from harbor.publisher.packager import Packager

from erqa.dataset import load_split, source_bytes


def stratify(items):
    groups = defaultdict(list)
    for item in items:
        groups[item.category, len(item.images) > 1].append(item.index)
    # Give every observed stratum one slot, then minimize its signed deficit.
    quota = dict.fromkeys(groups, 1)
    for multi, target in [(False, 29), (True, 11)]:
        keys = sorted(k for k in groups if k[1] == multi)
        n = sum(len(groups[k]) for k in keys)
        while sum(quota[k] for k in keys) < target:
            best = max(keys, key=lambda k: target * len(groups[k]) - n * quota[k])
            quota[best] += 1

    def rank(index):
        return hashlib.sha256(f"42:{index}".encode()).digest()

    return sorted(
        i for key, ids in groups.items() for i in sorted(ids, key=rank)[: quota[key]]
    )


def files(directory):
    return {
        p.relative_to(directory): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*")
        if p.is_file()
    }


def check_manifest(root: Path, names: list[str]) -> None:
    manifest = DatasetManifest.from_toml_file(root / "dataset.toml")
    expected = {
        Task(root / name).name: "sha256:"
        + Packager.compute_content_hash(root / name)[0]
        for name in names
    }
    actual = {task.name: task.digest for task in manifest.tasks}
    if (
        manifest.dataset.name != "google-deepmind/erqa"
        or len(manifest.tasks) != len(names)
        or actual != expected
    ):
        raise ValueError(f"Missing, duplicate or stale tasks in {root}/dataset.toml")


def check(source: Path, datasets: Path, require_manifests: bool = False):
    data = source_bytes(source)
    full = load_split(data, "full")
    chosen = stratify(full)
    smoke = [0, 115, 151, 167, 183, 186, 193, 372]
    if set(chosen) & set(smoke):
        raise ValueError("Smoke and parity selections overlap")
    summary = {}
    for split, indices in [
        ("full", list(range(400))),
        ("parity", chosen),
        ("smoke", smoke),
    ]:
        items = load_split(data, split)
        if [item.index for item in items] != indices:
            raise ValueError(f"Wrong selection for {split}")
        root = datasets / ("erqa" if split == "full" else f"erqa-{split}")
        if sorted(p.name for p in root.glob("erqa-*")) != [item.name for item in items]:
            raise ValueError(f"Wrong tasks in {root}")
        if (root / "dataset.toml").exists() or (require_manifests and split != "smoke"):
            check_manifest(root, [item.name for item in items])
        for item in items:
            if split != "full" and files(root / item.name) != files(
                datasets / "erqa" / item.name
            ):
                raise ValueError(f"Different task content for {item.name}")
        summary[split] = {
            "n": len(items),
            "images": sum(len(x.images) for x in items),
            "single": sum(len(x.images) == 1 for x in items),
            "multi": sum(len(x.images) > 1 for x in items),
            "types": len({x.category for x in items}),
            "max_images": max(len(x.images) for x in items),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument(
        "--require-manifests",
        action="store_true",
        help="Require full and parity manifests",
    )
    check(**vars(parser.parse_args()))
