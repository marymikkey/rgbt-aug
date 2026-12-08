"""Build a YOLO dataset for one training mode.

Layout (as in multispectral_uav_detection, images and labels side by side):
    <out>/{visible,infrared}/{train_split,val_split,test}/<id>.jpg + <id>.txt

train_split = original train frames + every frame of the --aug folders.
val_split and test are the original frames. Images are symlinked unless --copy.

    # mode "none"
    python -m scripts.build_dataset --llvip /data/LLVIP --out out/yolo_none
    # mode "geometry"
    python -m scripts.build_dataset --llvip /data/LLVIP --aug out/aug_geometry --out out/yolo_geometry
"""

import argparse
import os
import shutil
from pathlib import Path

from rgbt_aug.config import load_classes
from rgbt_aug.export import read_voc, write_yolo
from rgbt_aug.llvip import LLVIP_ONE_BASED, SUBDIR, read_ids

OUT_SPLIT = {"train": "train_split", "val": "val_split", "test": "test"}
LLVIP_SPLIT = {"train": "train", "val": "train", "test": "test"}


def place(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvip", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=Path("splits"))
    ap.add_argument("--aug", type=Path, nargs="*", default=[])
    ap.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--skip-difficult", action="store_true",
                    help="leave difficult boxes out of the RGB labels")
    args = ap.parse_args()
    classes = load_classes(args.classes)

    for split, out_split in OUT_SPLIT.items():
        ids = read_ids(args.splits / f"{split}.txt")
        for pid in ids:
            meta, boxes = read_voc(args.llvip / "Annotations" / f"{pid}.xml", one_based=LLVIP_ONE_BASED)
            boxes = [b for b in boxes if b.cls in classes]
            for m, sub in SUBDIR.items():
                src = args.llvip / sub / LLVIP_SPLIT[split] / f"{pid}.jpg"
                dst = args.out / sub / out_split / f"{pid}.jpg"
                place(src, dst, args.copy)
                write_yolo(dst.with_suffix(".txt"), boxes, meta["width"], meta["height"], classes)
        print(f"{out_split}: {len(ids)} original frames")

    for aug in args.aug:
        xmls = sorted((aug / "Annotations").glob("*_rgb.xml"))
        for x in xmls:
            out_id = x.name[: -len("_rgb.xml")]
            for m, sub in SUBDIR.items():
                meta, boxes = read_voc(aug / "Annotations" / f"{out_id}_{m}.xml")
                src = aug / sub / "train" / meta["filename"]
                dst = args.out / sub / "train_split" / meta["filename"]
                if not src.exists():
                    raise FileNotFoundError(src)
                place(src, dst, args.copy)
                write_yolo(dst.with_suffix(".txt"), boxes, meta["width"], meta["height"], classes,
                           skip_difficult=args.skip_difficult and m == "rgb")
        print(f"train_split: +{len(xmls)} frames from {aug}")


if __name__ == "__main__":
    main()
