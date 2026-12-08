import json
import subprocess
import sys
from pathlib import Path

import yaml

from rgbt_aug.augs import GaussianNoise, HorizontalFlip
from rgbt_aug.config import build_pipeline, load_classes

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "box_filter": {"min_area": 16, "min_visibility": 0.3, "min_side": 2},
    "difficult": {"max_mean": 20.0, "max_std": 6.0},
    "transforms": [
        {"name": "HorizontalFlip", "p": 0.5},
        {"name": "GaussianNoise", "p": 1.0, "sigma_rgb": [3.0, 12.0]},
    ],
}


def write_config(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(CONFIG))
    return path


def test_build_pipeline(tmp_path):
    pipe, cfg = build_pipeline(write_config(tmp_path))
    assert [type(t) for t in pipe.transforms] == [HorizontalFlip, GaussianNoise]
    assert pipe.transforms[1].ranges["sigma_rgb"] == (3.0, 12.0)
    assert pipe.box_filter.min_area == 16 and "difficult" in cfg


def test_load_classes():
    assert load_classes(ROOT / "configs" / "classes.yaml") == ["person"]


def run_generate(llvip, ids, config, out):
    r = subprocess.run([sys.executable, "-m", "scripts.generate", "--llvip", str(llvip),
                        "--ids", str(ids), "--config", str(config), "--out", str(out),
                        "--copies", "2", "--seed", "3"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return (out / "manifest.jsonl").read_text().splitlines()


def test_generate(fake_llvip, tmp_path):
    llvip, splits = fake_llvip
    config = write_config(tmp_path)
    first = run_generate(llvip, splits / "train.txt", config, tmp_path / "a")
    second = run_generate(llvip, splits / "train.txt", config, tmp_path / "b")
    assert first == second                       # same seed -> same parameters
    assert len(first) == 1 + 4 * 2               # pipeline header + 4 frames x 2 copies
    header = json.loads(first[0])
    assert header["type"] == "pipeline" and len(header["transforms"]) == 2
    rec = json.loads(first[1])
    assert rec["source"] == "010001" and rec["out"] == "010001_aug0" and rec["seed"] == 3
    out = tmp_path / "a"
    assert len(list((out / "visible" / "train").glob("*.jpg"))) == 8
    assert len(list((out / "infrared" / "train").glob("*.jpg"))) == 8
    assert len(list((out / "Annotations").glob("*_rgb.xml"))) == 8
    stats = json.loads((out / "stats.json").read_text())
    assert stats["samples"] == 8 and 0 <= stats["drop_rate"] <= 1
