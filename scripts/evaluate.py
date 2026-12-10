"""Evaluate a trained model on the official LLVIP test set.

Runs Ultralytics val on the test split with saved predictions, then computes the
metrics of the assignment from those predictions and the original VOC annotations:
mAP@0.5, mAP@0.5:0.95, recall@0.5 overall and by size group.

    python -m scripts.evaluate --weights runs/none_rgb_seed0/weights/best.pt \
        --data out/yolo_none --modality rgb --llvip /data/LLVIP --out results/none_rgb.json
"""

import argparse
import json
import sys
from pathlib import Path

from rgbt_aug.config import load_classes
from rgbt_aug.export import read_voc, read_yolo
from rgbt_aug.llvip import LLVIP_ONE_BASED, read_ids
from rgbt_aug.metrics import evaluate
from scripts.train import FORK_MODALITIES, write_data_yaml


def load_gts(llvip: Path, ids, classes):
    gts, sizes = {}, {}
    for pid in ids:
        meta, boxes = read_voc(llvip / "Annotations" / f"{pid}.xml", one_based=LLVIP_ONE_BASED)
        gts[pid] = [b for b in boxes if b.cls in classes]
        sizes[pid] = (meta["width"], meta["height"])
    return gts, sizes


def load_preds(label_dir: Path, ids, sizes, classes):
    preds = {}
    for pid in ids:
        w, h = sizes[pid]
        preds[pid] = [(b, c if c is not None else 1.0)
                      for b, c in read_yolo(label_dir / f"{pid}.txt", w, h, classes)]
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--modality", choices=["rgb", "ir", "rgbt"], default="rgb")
    ap.add_argument("--llvip", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=Path("splits"))
    ap.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    ap.add_argument("--fork", type=Path, default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", type=Path, default=Path("runs/eval"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.fork:
        sys.path.insert(0, str(args.fork.resolve()))
    from ultralytics import YOLO

    classes = load_classes(args.classes)
    ids = read_ids(args.splits / "test.txt")
    name = args.out.stem
    data_yaml = write_data_yaml(args.data, args.modality, args.project / "data" / f"{name}.yaml")
    extra = {}
    if args.fork:
        spec = FORK_MODALITIES[args.modality]
        extra = dict(use_simotm=spec["use_simotm"], channels=spec["channels"])
        if args.modality == "rgbt":
            extra["pairs_rgb_ir"] = ["visible", "infrared"]

    model = YOLO(str(args.weights))
    res = model.val(data=str(data_yaml), split="test", imgsz=640, batch=16, conf=0.001,
                    iou=0.6, single_cls=True, save_txt=True, save_conf=True, device=args.device,
                    project=str(args.project.resolve()), name=name, exist_ok=True, **extra)

    gts, sizes = load_gts(args.llvip, ids, classes)
    preds = load_preds(Path(res.save_dir) / "labels", ids, sizes, classes)
    metrics = evaluate(gts, preds)
    metrics["ultralytics"] = {"mAP50": float(res.box.map50), "mAP50_95": float(res.box.map)}
    metrics["weights"] = str(args.weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    r = metrics["recall@0.5"]
    print(f"mAP50 {metrics['mAP50']:.4f}  mAP50-95 {metrics['mAP50_95']:.4f}  "
          f"recall {r['all']['recall']:.4f} (S {r['small']['recall']:.3f} "
          f"M {r['medium']['recall']:.3f} L {r['large']['recall']:.3f})  -> {args.out}")


if __name__ == "__main__":
    main()
