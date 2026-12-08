import subprocess
import sys
from pathlib import Path

import numpy as np

from rgbt_aug import Box
from rgbt_aug.export import read_yolo, write_yolo

ROOT = Path(__file__).resolve().parents[1]


def test_yolo_roundtrip(tmp_path):
    boxes = [Box(10.0, 20.0, 30.0, 60.0, "person")]
    write_yolo(tmp_path / "a.txt", boxes, 100, 80, ["person"])
    assert (tmp_path / "a.txt").read_text().startswith("0 0.200000 0.500000 0.200000 0.500000")
    (b, conf), = read_yolo(tmp_path / "a.txt", 100, 80, ["person"])
    assert conf is None and np.allclose(b.xyxy(), boxes[0].xyxy(), atol=1e-4)


def test_yolo_skip_difficult(tmp_path):
    boxes = [Box(10, 20, 30, 60, "person", difficult=1), Box(40, 20, 50, 60, "person")]
    write_yolo(tmp_path / "a.txt", boxes, 100, 80, ["person"], skip_difficult=True)
    assert len((tmp_path / "a.txt").read_text().splitlines()) == 1


def run(*args):
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_build_dataset(fake_llvip, tmp_path):
    llvip, splits = fake_llvip
    out = tmp_path / "yolo"
    run("scripts.build_dataset", "--llvip", str(llvip), "--splits", str(splits), "--out", str(out))
    for sub in ("visible", "infrared"):
        assert len(list((out / sub / "train_split").glob("*.jpg"))) == 4
        assert len(list((out / sub / "val_split").glob("*.txt"))) == 2
        assert len(list((out / sub / "test").glob("*.txt"))) == 2
    # 1-based VOC (11, 13, 26, 50) -> YOLO on a 96x80 frame
    first = (out / "visible" / "train_split" / "010001.txt").read_text().splitlines()[0]
    assert first == "0 0.187500 0.387500 0.166667 0.475000"


def test_build_dataset_with_augmented(fake_llvip, tmp_path):
    llvip, splits = fake_llvip
    config = tmp_path / "flip.yaml"
    config.write_text("transforms:\n  - {name: HorizontalFlip, p: 1.0}\n")
    aug = tmp_path / "aug"
    run("scripts.generate", "--llvip", str(llvip), "--ids", str(splits / "train.txt"),
        "--config", str(config), "--out", str(aug))
    out = tmp_path / "yolo"
    run("scripts.build_dataset", "--llvip", str(llvip), "--splits", str(splits),
        "--aug", str(aug), "--out", str(out))
    assert len(list((out / "visible" / "train_split").glob("*.jpg"))) == 4 + 4
    flipped = (out / "visible" / "train_split" / "010001_aug0.txt").read_text().splitlines()
    assert flipped[0].startswith("0 0.812500 ")
