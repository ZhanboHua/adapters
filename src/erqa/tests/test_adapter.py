import csv
import hashlib
import json
import runpy
import struct
import subprocess
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest

from erqa.adapter import TEMPLATE, ErqaAdapter, blocks
from erqa.dataset import MANIFESTS, Example, crc, records, source_bytes
from erqa.main import main

ITEM = Example(17, "a b?", "Spatial Reasoning", (2, 0, 2), (b"x", b"y", b"z"), "C")


def tree(root):
    return {
        p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


def test_positions():
    assert blocks(ITEM) == [
        {"image": "images/01.png"},
        {"text": "a "},
        {"image": "images/00.png"},
        {"image": "images/02.png"},
        {"text": "b?"},
    ]
    for indices in ((), (0, 0)):
        item = Example(0, "abc", "Test", indices, (b"x", b"y"), "A")
        assert blocks(item) == [
            {"image": "images/00.png"},
            {"image": "images/01.png"},
            {"text": "abc"},
        ]


def test_integrity(tmp_path):
    payload = b"abc"
    size = struct.pack("<Q", 3)
    frame = (
        size + struct.pack("<I", crc(size)) + payload + struct.pack("<I", crc(payload))
    )
    assert list(records(frame)) == [(frame, payload)]
    for pos in (8, 12, -1):
        broken = bytearray(frame)
        broken[pos] ^= 1
        with pytest.raises(ValueError):
            list(records(bytes(broken)))
    path = tmp_path / "bad"
    path.write_bytes(frame)
    with pytest.raises(ValueError, match="SHA-256"):
        source_bytes(path)


def test_splits():
    def manifest(split):
        with (MANIFESTS / f"{split}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    smoke, parity = manifest("smoke-8"), manifest("parity-40")
    assert len(smoke) == 8 and len(parity) == 40
    assert len({r["example_sha256"] for r in smoke + parity}) == 48
    assert sum(r["image_count"] == "1" for r in parity) == 29
    assert len({r["question_type"] for r in parity}) == 8
    assert len({(r["question_type"], r["image_count"] == "1") for r in parity}) == 15
    assert max(int(r["image_count"]) for r in smoke) == 16


def test_generation(tmp_path, monkeypatch):
    other = Example(18, "question", "Other", (), (b"x",), "D")
    with (
        patch("erqa.adapter.source_bytes", return_value=b""),
        patch("erqa.adapter.load_split", return_value=[ITEM, other]),
        patch("erqa.adapter.png", side_effect=lambda x: x),
    ):
        monkeypatch.setattr(
            "sys.argv",
            [
                "erqa",
                "--output-dir",
                str(tmp_path),
                "--task-ids",
                "google-deepmind/erqa-0017",
                "--limit",
                "1",
            ],
        )
        main()
        task = tmp_path / "erqa-0017"
        assert not (tmp_path / "erqa-0018").exists()
        config = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
        assert config["task"]["name"] == "google-deepmind/erqa-0017"
        assert config["agent"]["timeout_sec"] == 1320
        assert config["verifier"]["network_mode"] == "no-network"
        assert config["verifier"]["environment_mode"] == "separate"
        assert config["environment"]["memory_mb"] == 2048
        assert config["environment"]["storage_mb"] == 10240
        assert not (tmp_path / "dataset.toml").exists()
        public = task / "environment"
        assert not (public / "docker-compose.yaml").exists()
        assert (public / "answer.txt").read_bytes() == b""
        assert set(
            json.loads((public / "input/question.json").read_text(encoding="utf-8"))
        ) == {
            "question",
            "content",
            "visual_indices",
        }
        assert not any(
            p.name in {"tests", "solution", "answer.json"} for p in public.rglob("*")
        )
        before = tree(tmp_path)
        with pytest.raises(FileExistsError):
            main()
        ErqaAdapter(tmp_path, limit=1, overwrite=True).run()
        assert tree(tmp_path) == before
        with pytest.raises(ValueError):
            ErqaAdapter(tmp_path, task_ids=["erqa-9999"]).run()
        with pytest.raises(ValueError):
            ErqaAdapter(tmp_path, limit=0).run()


def test_exact_match(tmp_path):
    verifier = runpy.run_path(str(TEMPLATE / "tests/verify.py"))
    score, read = verifier["score"], verifier["read_answer"]
    for answer in ("C", " c.\n", ".C."):
        assert score(answer, "C") == 1
    for answer in ("Answer: C", "(C)", "C because", "B", "C D", "", "C。"):
        assert score(answer, "C") == 0
    path = tmp_path / "answer.txt"
    assert read(path) == ""
    path.write_bytes(b"\xff")
    assert read(path) == ""
    link = tmp_path / "link"
    link.symlink_to(path)
    assert read(link) == ""


@pytest.mark.parametrize(
    ("output", "status", "expected"),
    [
        ("echo 1", 0, "1\n"),
        ("echo 0", 1, "0\n"),
        ("echo invalid", 2, None),
        ("exit 3", 3, None),
    ],
)
def test_reward_file(tmp_path, output, status, expected):
    script = (TEMPLATE / "tests/test.sh").read_text(encoding="utf-8")
    reward = tmp_path / "reward.txt"
    script = script.replace("python3 -I /tests/verify.py", output).replace(
        "/logs/verifier/reward.txt", "reward.txt"
    )
    result = subprocess.run(["sh", "-c", script], cwd=tmp_path, check=False)
    assert result.returncode == status
    assert (reward.read_text(encoding="utf-8") if reward.exists() else None) == expected


def test_incremental_generation(tmp_path, monkeypatch):
    other = Example(18, "Use {A} or {B}.", "Other", (), (b"x",), "D")
    monkeypatch.setattr("erqa.adapter.source_bytes", lambda _: b"")
    monkeypatch.setattr("erqa.adapter.load_split", lambda *_: [ITEM, other])
    monkeypatch.setattr("erqa.adapter.png", lambda image: image)
    ErqaAdapter(tmp_path, task_ids=[ITEM.name]).run()
    manifest = tmp_path / "dataset.toml"
    custom = '[dataset]\nname = "google-deepmind/erqa"\ndescription = "custom"\n'
    manifest.write_text(custom, encoding="utf-8")
    ErqaAdapter(tmp_path, task_ids=[other.name]).run()
    question = tmp_path / other.name / "instruction.md"
    assert other.question in question.read_text(encoding="utf-8")
    question.write_text("Keep me", encoding="utf-8")
    ErqaAdapter(tmp_path, limit=1, overwrite=True).run()
    assert question.read_text(encoding="utf-8") == "Keep me"
    ErqaAdapter(tmp_path, limit=2, overwrite=True).run()
    assert other.question in question.read_text(encoding="utf-8")
    assert manifest.read_text(encoding="utf-8") == custom
    (tmp_path / "erqa-0321").mkdir()
    with pytest.raises(FileExistsError, match="outside"):
        ErqaAdapter(tmp_path, task_ids=[ITEM.name], overwrite=True).run()


def test_harbor_indexes_generated_tasks(tmp_path, monkeypatch):
    from harbor.cli.init import _init_dataset

    check_manifest = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "parity/check_splits.py")
    )["check_manifest"]
    monkeypatch.setattr("erqa.adapter.source_bytes", lambda _: b"")
    monkeypatch.setattr("erqa.adapter.load_split", lambda *_: [ITEM])
    monkeypatch.setattr("erqa.adapter.png", lambda image: image)
    ErqaAdapter(tmp_path).run()
    _init_dataset("google-deepmind/erqa", tmp_path)
    check_manifest(tmp_path, [ITEM.name])
    (tmp_path / ITEM.name / "instruction.md").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        check_manifest(tmp_path, [ITEM.name])
    (tmp_path / "dataset.toml").write_text(
        '[dataset]\nname = "google-deepmind/erqa"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Missing"):
        check_manifest(tmp_path, [ITEM.name])
