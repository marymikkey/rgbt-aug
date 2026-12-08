"""Night reference statistics for StatColorTransfer and ColorRestoration.

Takes the N darkest RGB frames of the train split (by mean luminance), computes their
per-channel RGB mean/std and a chroma table (mean I, Q per luminance bin).

    python -m scripts.reference_stats --llvip /data/LLVIP --ids splits/train.txt \
        --n 20 --out out/reference_stats.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from rgbt_aug.augs.color import ColorRestoration
from rgbt_aug.ops import color as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvip", type=Path, required=True)
    ap.add_argument("--ids", type=Path, default=Path("splits/train.txt"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--scan", type=int, default=2000, help="how many train frames to scan")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("out/reference_stats.json"))
    args = ap.parse_args()

    ids = [l.strip() for l in args.ids.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = np.random.default_rng(args.seed)
    scan = [ids[i] for i in rng.choice(len(ids), size=min(args.scan, len(ids)), replace=False)]

    def load(pid):
        img = cv2.imread(str(args.llvip / "visible" / "train" / f"{pid}.jpg"))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    means = [C.luminance(load(pid)[::8, ::8]).mean() for pid in scan]
    refs = [scan[i] for i in np.argsort(means)[:args.n]]

    pixels, yiqs = [], []
    for pid in refs:
        img = load(pid).astype(np.float64)
        pixels.append(img.reshape(-1, 3))
        yiqs.append(C.rgb_to_yiq(img[::2, ::2]).reshape(-1, 3))
    px = np.concatenate(pixels)
    table = ColorRestoration.table_from_yiq(np.concatenate(yiqs)[None])

    out = {"reference_ids": refs, "rgb_mean": px.mean(0).tolist(),
           "rgb_std": px.std(0).tolist(), "chroma_table": table}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{len(refs)} references, mean RGB {np.round(out['rgb_mean'], 1)} -> {args.out}")


if __name__ == "__main__":
    main()
