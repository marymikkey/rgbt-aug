"""configs/full.yaml end to end on a tiny fake LLVIP: generate -> build_dataset -> check_export."""

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT):
    r = subprocess.run([sys.executable, "-m", *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def full_config_all_on(tmp_path, reference):
    """configs/full.yaml with every algorithm at p=1 and the reference file from tmp."""
    cfg = yaml.safe_load((ROOT / "configs" / "full.yaml").read_text())
    for t in cfg["transforms"]:
        t["p"] = 1.0
        if "reference" in t:
            t["reference"] = str(reference)
    path = tmp_path / "full_all.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_generate_build_check(fake_llvip, tmp_path):
    llvip, splits = fake_llvip
    ref = tmp_path / "ref.json"
    run("scripts.reference_stats", "--llvip", str(llvip), "--ids", str(splits / "train.txt"),
        "--n", "2", "--out", str(ref))
    config = full_config_all_on(tmp_path, ref)
    aug = tmp_path / "aug"
    for _ in range(2):  # same seed twice -> same manifest
        run("scripts.generate", "--llvip", str(llvip), "--ids", str(splits / "train.txt"),
            "--config", str(config), "--out", str(aug), "--copies", "2", "--seed", "3")
        lines = (aug / "manifest.jsonl").read_text().splitlines()
        if _ == 0:
            first = lines
    assert lines == first
    assert len(lines) == 1 + 4 * 2
    applied = {r["name"] for line in lines[1:] for r in json.loads(line)["applied"]}
    assert len(applied) == 22
    stats = json.loads((aug / "stats.json").read_text())
    assert stats["samples"] == 8 and 0 <= stats["drop_rate"] <= 1
    assert len(list((aug / "Annotations").glob("*_rgb.xml"))) == 8
    assert len(list((aug / "visible" / "train").glob("*.jpg"))) == 8

    data = tmp_path / "yolo"
    run("scripts.build_dataset", "--llvip", str(llvip), "--splits", str(splits),
        "--aug", str(aug), "--out", str(data))
    for sub in ("visible", "infrared"):
        assert len(list((data / sub / "train_split").glob("*.jpg"))) == 4 + 8
        assert len(list((data / sub / "val_split").glob("*.txt"))) == 2
        assert len(list((data / sub / "test").glob("*.txt"))) == 2

    report = tmp_path / "check.json"
    run("scripts.check_export", "--llvip", str(llvip), "--aug", str(aug),
        "--splits", str(splits), "--out", str(report))
    r = json.loads(report.read_text())
    assert r["llvip"]["ok"] and r["aug"]["ok"]
