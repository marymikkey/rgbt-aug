"""LLVIP loading and saving.

Official layout:
    LLVIP/{visible,infrared}/{train,test}/<id>.jpg
    LLVIP/Annotations/<id>.xml   one VOC file per pair, 1-based inclusive coordinates
"""

from pathlib import Path

import cv2
import numpy as np

from .export.voc import read_voc
from .ops.filters import luma
from .types import Sample

LLVIP_ONE_BASED = True  # checked on the release: min xmin = 1, xmax reaches the width
SUBDIR = {"rgb": "visible", "ir": "infrared"}


def load_pair(root: Path, split: str, pair_id: str, classes=("person",)) -> Sample:
    rgb = cv2.imread(str(root / "visible" / split / f"{pair_id}.jpg"), cv2.IMREAD_COLOR)
    ir = cv2.imread(str(root / "infrared" / split / f"{pair_id}.jpg"), cv2.IMREAD_GRAYSCALE)
    if rgb is None or ir is None:
        raise FileNotFoundError(f"missing images for {split}/{pair_id} in {root}")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    _, boxes = read_voc(root / "Annotations" / f"{pair_id}.xml", one_based=LLVIP_ONE_BASED)
    boxes = [b for b in boxes if b.cls in classes]
    return Sample(pair_id=pair_id, rgb=rgb, ir=ir,
                  boxes={"rgb": boxes, "ir": [b.with_xyxy(b.xyxy()) for b in boxes]})


def save_images(sample: Sample, out_root: Path, split: str, ext: str = ".jpg") -> dict:
    paths = {}
    for m in ("rgb", "ir"):
        d = out_root / SUBDIR[m] / split
        d.mkdir(parents=True, exist_ok=True)
        img = cv2.cvtColor(sample.rgb, cv2.COLOR_RGB2BGR) if m == "rgb" else sample.ir
        p = d / f"{sample.pair_id}{ext}"
        params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext == ".jpg" else []
        cv2.imwrite(str(p), img, params)
        paths[m] = p
    return paths


def mark_ir_only(sample: Sample, max_mean: float = 20.0, max_std: float = 6.0) -> Sample:
    """Set difficult=1 on RGB boxes whose RGB crop is too dark and flat to see the person.

    The IR copy of the box is left as is.
    """
    y = luma(sample.rgb)
    h, w = y.shape
    for b in sample.boxes["rgb"]:
        x1, y1 = max(0, int(b.x1)), max(0, int(b.y1))
        x2, y2 = min(w, int(np.ceil(b.x2))), min(h, int(np.ceil(b.y2)))
        crop = y[y1:y2, x1:x2]
        if crop.size and crop.mean() < max_mean and crop.std() < max_std:
            b.difficult = 1
    return sample


def read_ids(path: Path) -> list[str]:
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
