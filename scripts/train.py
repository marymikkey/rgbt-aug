"""Train YOLO11s on a dataset built by build_dataset.py.

Built-in Ultralytics augmentations are off in every mode, so the only difference
between modes is the data (none / geometry / full). This includes the Albumentations
transforms Ultralytics adds on its own when the package is installed, and the fork's
`brightness` probability.

RGB and IR train with stock Ultralytics. RGBT needs the YOLOv11-RGBT fork
(the one used in multispectral_uav_detection): pass --fork /path/to/YOLOv11-RGBT.

    python -m scripts.train --data out/yolo_none --mode none --modality rgb
    python -m scripts.train --data out/yolo_full --mode full --modality rgbt --fork ~/YOLOv11-RGBT
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

NO_AUG = dict(
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, bgr=0.0,
    degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
    flipud=0.0, fliplr=0.0, mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0,
)

# Schedule as in multispectral_uav_detection/experiments/llvip/common.py
TRAIN_ARGS = dict(
    imgsz=640, epochs=100, batch=32, workers=8, optimizer="AdamW", lr0=0.001, lrf=0.1,
    cos_lr=True, patience=30, save=True, plots=True, val=True, deterministic=True,
    single_cls=True, exist_ok=False, cache=False,
)


def disable_albumentations(augment_module) -> list[str]:
    """Make Ultralytics' Albumentations wrappers pass labels through unchanged.

    They are switched on automatically when albumentations is installed (Blur, MedianBlur,
    ToGray, CLAHE with p=0.01) and have no training argument to turn them off.
    The fork adds Albumentations4C for 4-channel input.
    """
    patched = []
    for name in ("Albumentations", "Albumentations4C"):
        cls = getattr(augment_module, name, None)
        if cls is not None:
            cls.__call__ = lambda self, labels: labels
            patched.append(name)
    return patched


FORK_MODALITIES = {
    "rgb": dict(model="ultralytics/cfg/models/11/yolo11s.yaml", use_simotm="RGB", channels=3),
    "ir": dict(model="ultralytics/cfg/models/11/yolo11s-gray.yaml", use_simotm="Gray", channels=1),
    "rgbt": dict(model="ultralytics/cfg/models/11-RGBT/yolo11s-RGBT-midfusion-P3.yaml",
                 use_simotm="RGBT", channels=4),
}


def write_data_yaml(data_root: Path, modality: str, out: Path) -> Path:
    sub = "infrared" if modality == "ir" else "visible"
    cfg = {"path": str(data_root.resolve()),
           "train": f"{sub}/train_split", "val": f"{sub}/val_split", "test": f"{sub}/test",
           "nc": 1, "names": {0: "person"}}
    if modality == "rgbt":
        cfg.update(ch=4, pairs_rgb_ir=["visible", "infrared"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--mode", required=True, help="none / geometry / full, used in the run name")
    ap.add_argument("--modality", choices=["rgb", "ir", "rgbt"], default="rgb")
    ap.add_argument("--fork", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=TRAIN_ARGS["epochs"])
    ap.add_argument("--batch", type=int, default=TRAIN_ARGS["batch"])
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", type=Path, default=Path("runs"))
    args = ap.parse_args()

    if args.modality == "rgbt" and args.fork is None:
        sys.exit("RGBT needs the YOLOv11-RGBT fork: --fork /path/to/YOLOv11-RGBT")
    if args.fork:
        sys.path.insert(0, str(args.fork.resolve()))
    from ultralytics import YOLO
    from ultralytics.data import augment

    print(f"albumentations off: {', '.join(disable_albumentations(augment))}")

    name = f"{args.mode}_{args.modality}_seed{args.seed}"
    data_yaml = write_data_yaml(args.data, args.modality, args.project / "data" / f"{name}.yaml")

    extra = {}
    if args.fork:
        spec = FORK_MODALITIES[args.modality]
        model = YOLO(str(args.fork / spec["model"]))
        extra = dict(use_simotm=spec["use_simotm"], channels=spec["channels"], brightness=0.0)
        if args.modality == "rgbt":
            extra["pairs_rgb_ir"] = ["visible", "infrared"]
    else:
        model = YOLO("yolo11s.yaml")

    train_args = {**TRAIN_ARGS, **NO_AUG, **extra, "epochs": args.epochs, "batch": args.batch,
                  "seed": args.seed, "device": args.device, "data": str(data_yaml),
                  "project": str(args.project.resolve()), "name": name}
    model.train(**train_args)
    save_dir = Path(model.trainer.save_dir)
    (save_dir / "run_meta.json").write_text(
        json.dumps({"mode": args.mode, "modality": args.modality, "seed": args.seed,
                    "data": str(args.data), "train_args": train_args}, indent=2, default=str),
        encoding="utf-8")
    print(f"done: {save_dir}")


if __name__ == "__main__":
    main()
