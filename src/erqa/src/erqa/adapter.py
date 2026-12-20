"""Generate self-contained ERQA tasks from verified examples."""

import io
import json
import shutil
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from tqdm import tqdm

from .dataset import Example, load_split, source_bytes

ROOT = Path(__file__).parent
TEMPLATE = ROOT / "task-template"


def png(image: bytes) -> bytes:
    import tensorflow as tf

    stream = io.BytesIO()
    Image.fromarray(tf.io.decode_image(image).numpy()).save(stream, format="PNG")
    return stream.getvalue()


def blocks(item: Example) -> list[dict[str, str]]:
    offsets = item.positions or (0,) * len(item.images)
    parts = []
    cursor = 0
    for i in sorted(range(len(offsets)), key=offsets.__getitem__):
        position = offsets[i]
        if position > cursor:
            parts.append({"text": item.question[cursor:position]})
        parts.append({"image": f"images/{i:02d}.png"})
        cursor = position
    if cursor < len(item.question):
        parts.append({"text": item.question[cursor:]})
    return parts


def render(task: Path, item: Example) -> None:
    shutil.copytree(
        TEMPLATE, task, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    inputs = task / "environment/input"
    (inputs / "images").mkdir(parents=True)
    for idx, image in enumerate(item.images):
        (inputs / f"images/{idx:02d}.png").write_bytes(png(image))
    ordered = blocks(item)
    manifest = {
        "question": item.question,
        "visual_indices": item.positions,
        "content": ordered,
    }
    (inputs / "question.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    prompt = "".join(
        p["text"] if "text" in p else f"\n![Image](/app/input/{p['image']})\n"
        for p in ordered
    )
    values = {
        "task_id": item.name,
        "index": item.index,
        "question_type": item.category,
        "image_count": len(item.images),
        "answer": item.answer,
    }
    instruction = task / "instruction.md"
    instruction.write_text(
        instruction.read_text(encoding="utf-8").replace("{prompt}", prompt),
        encoding="utf-8",
    )
    for filename in ("task.toml", "solution/solve.sh"):
        path = task / filename
        path.write_text(
            path.read_text(encoding="utf-8").format(**values), encoding="utf-8"
        )
    (task / "tests/answer.json").write_text(
        json.dumps({"answer": item.answer}) + "\n", encoding="utf-8"
    )


class ErqaAdapter:
    def __init__(
        self,
        output_dir: Path,
        source: Path | None = None,
        split: str = "full",
        limit: int | None = None,
        task_ids: list[str] | None = None,
        overwrite: bool = False,
    ):
        self.output_dir = output_dir
        self.source = source
        self.split = split
        self.limit = limit
        self.task_ids = task_ids
        self.overwrite = overwrite

    def run(self) -> None:
        if self.limit is not None and self.limit < 1:
            raise ValueError("Limit must be positive")
        items = load_split(source_bytes(self.source), self.split)
        split_names = {item.name for item in items}
        if self.task_ids:
            names = {name.removeprefix("google-deepmind/") for name in self.task_ids}
            missing = names - split_names
            if missing:
                raise ValueError(f"Unknown tasks in {self.split}: {sorted(missing)}")
            items = [item for item in items if item.name in names]
        items = items[: self.limit]
        root = self.output_dir
        root.mkdir(parents=True, exist_ok=True)
        # Apply filters only to the tasks we write, not to split membership.
        existing = {p.name for p in root.glob("erqa-*") if p.is_dir()}
        if existing - split_names:
            raise FileExistsError("Output contains tasks outside the selected split")
        manifest = root / "dataset.toml"
        if manifest.is_symlink():
            raise FileExistsError(f"Refusing a symlink at {manifest}")
        if manifest.exists():
            metadata = tomllib.loads(manifest.read_text(encoding="utf-8"))
            if metadata.get("dataset", {}).get("name") != "google-deepmind/erqa":
                raise FileExistsError("Output belongs to another dataset")
        license_file = root / "LICENSE-ERQA.txt"
        source_license = ROOT / license_file.name
        if license_file.is_symlink() or (
            license_file.exists()
            and license_file.read_bytes() != source_license.read_bytes()
        ):
            raise FileExistsError(f"Refusing to replace {license_file}")
        for item in items:
            dst = root / item.name
            if dst.is_symlink() or (
                dst.exists()
                and (
                    not self.overwrite
                    or not (dst / "environment/input/question.json").is_file()
                )
            ):
                raise FileExistsError(
                    f"Refusing to replace {dst}. Use --overwrite for generated ERQA tasks."
                )
        for item in tqdm(items, desc="Generating ERQA", unit="task"):
            dst = root / item.name
            with TemporaryDirectory(dir=root) as scratch:
                stage = Path(scratch) / item.name
                render(stage, item)
                previous = Path(scratch) / "previous"
                if dst.exists():
                    dst.rename(previous)
                try:
                    stage.rename(dst)
                except OSError:
                    if previous.exists():
                        previous.rename(dst)
                    raise
        if not license_file.exists():
            shutil.copyfile(source_license, license_file)
