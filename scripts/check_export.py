"""Export checks from the assignment.

1. Coordinates: every box goes through write_voc -> read_voc; the largest difference
   must be <= 1e-3 px. Run on the original annotations (--llvip) and/or on a generated
   folder (--aug).
2. Metrics (--preds): mAP on the test set computed with the original annotations and
   with annotations after export -> import must differ by <= 0.5 %.

    python -m scripts.check_export --llvip /data/LLVIP --aug out/aug_full \
        --preds runs/eval/full_rgbt/labels
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from rgbt_aug.config import load_classes
from rgbt_aug.export import read_voc, write_voc
from rgbt_aug.llvip import LLVIP_ONE_BASED, read_ids
from rgbt_aug.metrics import evaluate
from rgbt_aug.types import Sample
from scripts.evaluate import load_preds

TOL_PX = 1e-3
TOL_METRIC = 0.005


def roundtrip(meta, boxes, modality, tmp: Path):
    s = Sample(pair_id=meta.get("pair_id") or Path(meta["filename"]).stem,
               rgb=np.zeros((meta["height"], meta["width"], 3), np.uint8),
               ir=np.zeros((meta["height"], meta["width"]), np.uint8),
               boxes={"rgb": boxes, "ir": boxes})
    path = write_voc(s, modality, tmp, meta["filename"])
    _, back = read_voc(path)
    if len(back) != len(boxes):
        return float("inf"), back
    err = max((float(np.abs(a.xyxy() - b.xyxy()).max()) for a, b in zip(boxes, back)), default=0.0)
    lost = any((a.cls, a.difficult, a.occluded, a.truncated, a.track_id)
               != (b.cls, b.difficult, b.occluded, b.truncated, b.track_id) for a, b in zip(boxes, back))
    return (float("inf") if lost else err), back


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvip", type=Path)
    ap.add_argument("--aug", type=Path)
    ap.add_argument("--preds", type=Path, help="label dir saved by evaluate.py (save_txt)")
    ap.add_argument("--splits", type=Path, default=Path("splits"))
    ap.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/export_check.json"))
    args = ap.parse_args()
    classes = load_classes(args.classes)
    report = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if args.llvip:
            worst, n = 0.0, 0
            gts, gts_back, sizes = {}, {}, {}
            test_ids = set(read_ids(args.splits / "test.txt"))
            for xml in sorted((args.llvip / "Annotations").glob("*.xml")):
                meta, boxes = read_voc(xml, one_based=LLVIP_ONE_BASED)
                boxes = [b for b in boxes if b.cls in classes]
                err, back = roundtrip(meta, boxes, "rgb", tmp)
                worst, n = max(worst, err), n + len(boxes)
                if xml.stem in test_ids:
                    gts[xml.stem], gts_back[xml.stem] = boxes, back
                    sizes[xml.stem] = (meta["width"], meta["height"])
            report["llvip"] = {"boxes": n, "max_err_px": worst, "ok": worst <= TOL_PX}
            print(f"LLVIP: {n} boxes, max error {worst:.2e} px")

            if args.preds:
                preds = load_preds(args.preds, list(gts), sizes, classes)
                a, b = evaluate(gts, preds), evaluate(gts_back, preds)
                diff = {k: abs(a[k] - b[k]) / max(a[k], 1e-9) for k in ("mAP50", "mAP50_95")}
                report["metrics"] = {"original": {k: a[k] for k in diff},
                                     "after_export": {k: b[k] for k in diff},
                                     "rel_diff": diff,
                                     "ok": all(v <= TOL_METRIC for v in diff.values())}
                print(f"metric difference after export: {diff}")

        if args.aug:
            worst, n = 0.0, 0
            for xml in sorted((args.aug / "Annotations").glob("*.xml")):
                meta, boxes = read_voc(xml)
                err, _ = roundtrip(meta, boxes, meta["modality"], tmp)
                worst, n = max(worst, err), n + len(boxes)
            report["aug"] = {"boxes": n, "max_err_px": worst, "ok": worst <= TOL_PX}
            print(f"{args.aug}: {n} boxes, max error {worst:.2e} px")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
