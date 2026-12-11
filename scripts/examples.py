"""Before/after pictures for the report: one PNG per algorithm.

Each picture: RGB before | RGB after on top, IR before | IR after below, boxes drawn.
Every algorithm runs with p=1 and its default parameter ranges, fixed seed.

    python -m scripts.examples --llvip /data/LLVIP --pair 190001 --split train --out docs/img
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from rgbt_aug import Compose
from rgbt_aug.augs import catalog
from rgbt_aug.llvip import load_pair


def draw(img: np.ndarray, boxes, color) -> np.ndarray:
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    for b in boxes:
        c = (0, 0, 255) if b.difficult else color
        cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2) - 1, int(b.y2) - 1), c, 2)
    return out


def label(img, text):
    cv2.putText(img, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvip", type=Path, required=True)
    ap.add_argument("--pair", default="190001")
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--reference", default=None, help="reference_stats.json for colour algorithms")
    ap.add_argument("--out", type=Path, default=Path("docs/img"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    src = load_pair(args.llvip, args.split, args.pair)
    for n, cls in catalog():
        kwargs = {}
        if args.reference and "reference" in cls.PARAMS:
            kwargs["reference"] = args.reference
        out = Compose([cls(p=1.0, **kwargs)])(src, args.seed)
        params = out.history[0]["applied_to"] if out.history else {}
        top = np.hstack([label(draw(src.rgb, src.boxes["rgb"], (0, 255, 0)), "RGB before"),
                         label(draw(out.rgb, out.boxes["rgb"], (0, 255, 0)), "RGB after")])
        bottom = np.hstack([label(draw(src.ir, src.boxes["ir"], (0, 255, 0)), "IR before"),
                            label(draw(out.ir, out.boxes["ir"], (0, 255, 0)), "IR after")])
        grid = np.vstack([top, bottom])
        if args.scale != 1:
            grid = cv2.resize(grid, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        path = args.out / f"{n:02d}_{cls.__name__}.png"
        cv2.imwrite(str(path), grid)
        print(f"{path.name}: {params}")


if __name__ == "__main__":
    main()
