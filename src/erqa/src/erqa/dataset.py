"""Read the pinned ERQA TFRecord and verify its example identities."""

import csv
import hashlib
import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import google_crc32c

REV = "5bba488252c5b345a43335bfb9239b6bf12bd91c"
SOURCE = (
    f"https://raw.githubusercontent.com/embodiedreasoning/ERQA/{REV}/data/erqa.tfrecord"
)
SHA256 = "1974f5e587eac144cc3ba325477477b8ad6a56c22ce4e419c34229520b4c93e2"
MANIFESTS = Path(__file__).parent / "manifests"
SPLITS = {"full": 400, "parity": 40, "smoke": 8}


def source_bytes(path: Path | None) -> bytes:
    if path is None:
        with urlopen(SOURCE, timeout=180) as stream:
            data = stream.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(
            "Expected the complete, pinned ERQA TFRecord (SHA-256 mismatch)"
        )
    return data


def crc(data: bytes) -> int:
    value = google_crc32c.value(data)
    return (((value >> 15) | (value << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def records(data: bytes) -> Iterator[tuple[bytes, bytes]]:
    offset = 0
    while offset < len(data):
        if len(data) - offset < 16:
            raise ValueError(f"Truncated TFRecord header at byte {offset}")
        length, header = struct.unpack_from("<QI", data, offset)
        end = offset + 12 + length
        if end + 4 > len(data):
            raise ValueError(f"Truncated TFRecord payload at byte {offset}")
        payload = data[offset + 12 : end]
        if (
            header != crc(data[offset : offset + 8])
            or crc(payload) != struct.unpack_from("<I", data, end)[0]
        ):
            raise ValueError(f"TFRecord checksum mismatch at byte {offset}")
        yield data[offset : end + 4], payload
        offset = end + 4


@dataclass(frozen=True)
class Example:
    index: int
    question: str
    category: str
    positions: tuple[int, ...]
    images: tuple[bytes, ...]
    answer: str

    @property
    def name(self) -> str:
        return f"erqa-{self.index:04d}"

    @classmethod
    def parse(cls, index: int, raw: bytes) -> "Example":
        import tensorflow as tf

        f = tf.train.Example.FromString(raw).features.feature
        question = f["question"].bytes_list.value[0].decode()
        answer = f["answer"].bytes_list.value[0].decode()
        categories = f["question_type"].bytes_list.value
        images = tuple(f["image/encoded"].bytes_list.value)
        positions = tuple(f["visual_indices"].int64_list.value)
        if not images or answer not in {"A", "B", "C", "D"}:
            raise ValueError(f"Bad image or answer at {index}")
        if positions and (
            len(positions) != len(images)
            or any(not 0 <= p <= len(question) for p in positions)
        ):
            raise ValueError(f"Invalid image positions at {index}")
        return cls(
            index,
            question,
            categories[0].decode() if categories else "Unknown",
            positions,
            images,
            answer,
        )


def load_split(data: bytes, split: str) -> list[Example]:
    manifest = {}
    if split != "full":
        with (MANIFESTS / f"{split}-{SPLITS[split]}.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            manifest = {int(r["tfrecord_index"]): r for r in csv.DictReader(stream)}
    result = []
    for index, (_, payload) in enumerate(records(data)):
        if split != "full" and index not in manifest:
            continue
        item = Example.parse(index, payload)
        row = manifest.get(index)
        if row and (
            row["example_sha256"] != hashlib.sha256(payload).hexdigest()
            or row["question_type"] != item.category
            or int(row["image_count"]) != len(item.images)
            or json.loads(row["visual_indices"]) != list(item.positions)
        ):
            raise ValueError(f"Manifest drift at {index}")
        result.append(item)
    if len(result) != SPLITS[split]:
        raise ValueError(f"Incomplete split: {split}")
    return result
