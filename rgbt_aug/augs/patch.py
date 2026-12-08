"""Patch blending with an alpha transition."""

import numpy as np

from ..base import Augmentation, to_uint8


def alpha_mask(size: int, border: int) -> np.ndarray:
    """1 inside, linear ramp to 0 over `border` pixels at the edges."""
    if border <= 0:
        return np.ones((size, size))
    t = np.arange(size, dtype=np.float64)
    ramp = np.clip(np.minimum(t + 0.5, size - t - 0.5) / border, 0.0, 1.0)
    return np.outer(ramp, ramp)


def overlap_frac(box, x, y, p) -> float:
    ix = max(0.0, min(box.x2, x + p) - max(box.x1, x))
    iy = max(0.0, min(box.y2, y + p) - max(box.y1, y))
    return ix * iy / box.area if box.area > 0 else 0.0


class PatchBlend(Augmentation):
    """Copy square patches inside the frame and blend them in with a soft border.

    Same positions in RGB and IR, so the pair stays aligned. Destinations are chosen
    at random or on a checkerboard grid and must not cover more than `max_cover` of
    any box, so boxes stay valid.
    """

    NUMBER = 13
    PARAMS = {"size": (48, 128), "border_frac": (0.0, 0.5), "n": (1, 4),
              "layout": ["random", "checker"], "max_cover": 0.2}
    KIND = "pair"

    def _destinations(self, params, w, h, boxes, rng):
        p = params["size"]
        if params["layout"] == "checker":
            cells = [(i * p, j * p) for i in range(w // p) for j in range(h // p) if (i + j) % 2 == 0]
            cand = [cells[k] for k in rng.permutation(len(cells))]
        else:
            cand = [(int(rng.integers(0, w - p + 1)), int(rng.integers(0, h - p + 1)))
                    for _ in range(params["n"] * 10)]
        out = []
        for x, y in cand:
            if all(overlap_frac(b, x, y, p) <= params["max_cover"] for b in boxes):
                out.append((x, y))
            if len(out) == params["n"]:
                break
        return out

    def apply_pair(self, sample, params, rng):
        h, w = sample.rgb.shape[:2]
        p = params["size"]
        if p >= min(h, w):
            return sample
        mask = alpha_mask(p, int(params["border_frac"] * p))
        boxes = sample.boxes["rgb"] + sample.boxes["ir"]
        dests = self._destinations(params, w, h, boxes, rng)
        srcs = [(int(rng.integers(0, w - p + 1)), int(rng.integers(0, h - p + 1))) for _ in dests]
        params["placed"] = [[*dd, *ss] for dd, ss in zip(dests, srcs)]
        for m in ("rgb", "ir"):
            img = sample.image(m).astype(np.float64)
            src_img = img.copy()
            a = mask[..., None] if img.ndim == 3 else mask
            for (dx, dy), (sx, sy) in zip(dests, srcs):
                img[dy:dy + p, dx:dx + p] = a * src_img[sy:sy + p, sx:sx + p] + (1 - a) * img[dy:dy + p, dx:dx + p]
            sample.set_image(m, to_uint8(img))
        return sample
