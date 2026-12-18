import argparse
from pathlib import Path

from .adapter import ErqaAdapter
from .dataset import SPLITS


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ERQA tasks for Harbor")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source",
        type=Path,
        help="Local pinned erqa.tfrecord (default: fetch from upstream)",
    )
    parser.add_argument("--split", choices=SPLITS, default="full")
    parser.add_argument(
        "--task-ids",
        nargs="+",
        help="Space-separated task names, e.g. erqa-0000 erqa-0167",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    ErqaAdapter(**vars(parser.parse_args())).run()
