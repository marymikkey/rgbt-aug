import json
import subprocess
import sys
from pathlib import Path

from rgbt_aug.export import read_voc

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_coordinates_and_metrics_after_export(fake_llvip, tmp_path):
    llvip, splits = fake_llvip
    preds = tmp_path / "preds"
    preds.mkdir()
    # predictions = test GT in YOLO format with a confidence column
    for pid in (splits / "test.txt").read_text().split():
        meta, boxes = read_voc(llvip / "Annotations" / f"{pid}.xml")
        w, h = meta["width"], meta["height"]
        lines = [f"0 {(b.x1 + b.x2) / 2 / w} {(b.y1 + b.y2) / 2 / h} {b.w / w} {b.h / h} 0.9"
                 for b in boxes]
        (preds / f"{pid}.txt").write_text("\n".join(lines))
    report = tmp_path / "check.json"
    run("scripts.check_export", "--llvip", str(llvip), "--preds", str(preds),
        "--splits", str(splits), "--out", str(report))
    r = json.loads(report.read_text())
    assert r["llvip"]["ok"]
    assert r["metrics"]["ok"] and r["metrics"]["original"]["mAP50"] > 0.99
