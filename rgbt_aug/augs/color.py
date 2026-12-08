"""Histogram equalization, statistical colour correction, YIQ, Gray/Binary,
colour restoration.
"""

import json
from functools import lru_cache
from pathlib import Path
import numpy as np

from ..base import Augmentation, to_uint8
from ..ops import color as C
from ..ops import filters as F


class HistEqualization(Augmentation):
    """Histogram equalization: RGB on Y (YIQ), IR on intensity.

    mode "global" or "clahe" (local, tiles 8x8, clip 2.0 - extension of the group).
    """

    NUMBER = 7
    PARAMS = {"mode": ["global", "clahe"], "tiles": 8, "clip": 2.0}

    def _eq(self, ch, params):
        if params["mode"] == "clahe":
            return C.clahe(ch, params["tiles"], params["clip"])
        return C.equalize(ch)

    def apply_image(self, img, params, rng, modality):
        x = img.astype(np.float64)
        if x.ndim == 2:
            return to_uint8(self._eq(x, params))
        yiq = C.rgb_to_yiq(x)
        yiq[..., 0] = self._eq(yiq[..., 0], params)
        return to_uint8(C.yiq_to_rgb(yiq))


class YIQAugment(Augmentation):
    """YIQ components: lift Y by up to +40, suppress I and Q. Full RGB->YIQ->RGB cycle."""

    NUMBER = 9
    PARAMS = {"y_lift": (0.0, 40.0), "iq_scale": (0.5, 1.0)}
    MODALITIES = ("rgb",)

    def apply_image(self, img, params, rng, modality):
        yiq = C.rgb_to_yiq(img.astype(np.float64))
        yiq[..., 0] += params["y_lift"]
        yiq[..., 1:] *= params["iq_scale"]
        return to_uint8(C.yiq_to_rgb(yiq))


class GrayBinary(Augmentation):
    """RGB -> Gray or RGB -> Binary (Otsu threshold) to isolate the silhouette.

    The output keeps three channels so the RGB slot stays HxWx3.
    """

    NUMBER = 10
    PARAMS = {"mode": ["gray", "binary"]}
    MODALITIES = ("rgb",)

    def apply_image(self, img, params, rng, modality):
        y = C.luminance(img)
        if params["mode"] == "binary":
            y = np.where(y > C.otsu_threshold(y), 255.0, 0.0)
        out = to_uint8(y)
        return np.repeat(out[..., None], 3, axis=2) if img.ndim == 3 else out


@lru_cache(maxsize=4)
def load_reference(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class _UsesReference:
    def check_reference(self):
        ref = self.ranges.get("reference")
        if ref and not Path(ref).exists():
            raise FileNotFoundError(f"{type(self).__name__}: {ref} not found, "
                                    "run scripts.reference_stats first or set reference: null")


class StatColorTransfer(_UsesReference, Augmentation):
    """Statistical colour correction: match per-channel mean/std to low-light references.

    With a reference file the target is its mean/std; strength blends source and target
    statistics. Without one the mean is lifted by `lift` DN and std is kept.
    """

    NUMBER = 8
    PARAMS = {"strength": (0.3, 1.0), "lift": (10.0, 40.0), "reference": None}
    MODALITIES = ("rgb",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.check_reference()

    def apply_image(self, img, params, rng, modality):
        x = img.astype(np.float64).reshape(-1, img.shape[-1] if img.ndim == 3 else 1)
        mu, sd = x.mean(0), x.std(0) + 1e-6
        if params["reference"]:
            ref = load_reference(params["reference"])
            t_mu = np.asarray(ref["rgb_mean"], dtype=np.float64)
            t_sd = np.asarray(ref["rgb_std"], dtype=np.float64)
        else:
            t_mu, t_sd = mu + params["lift"], sd
        s = params["strength"]
        t_mu = (1 - s) * mu + s * t_mu
        t_sd = (1 - s) * sd + s * t_sd
        out = (x - mu) / sd * t_sd + t_mu
        return to_uint8(out.reshape(img.shape))


class ColorRestoration(_UsesReference, Augmentation):
    """Colour restoration from night references: chroma (I, Q) looked up by luminance.

    Y is smoothed first (mandatory step), then I and Q are taken from the reference table
    for that Y level and blended with the frame's own chroma by `strength`. Without a
    reference file the table is built from the frame itself.
    """

    NUMBER = 11
    PARAMS = {"strength": (0.3, 0.8), "smooth_sigma": (1.0, 3.0), "reference": None}
    MODALITIES = ("rgb",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.check_reference()

    @staticmethod
    def table_from_yiq(yiq: np.ndarray, bins: int = 32) -> dict:
        y = yiq[..., 0].ravel()
        idx = np.clip((y / 256 * bins).astype(int), 0, bins - 1)
        cnt = np.bincount(idx, minlength=bins)
        i_mean = np.bincount(idx, yiq[..., 1].ravel(), minlength=bins) / np.maximum(cnt, 1)
        q_mean = np.bincount(idx, yiq[..., 2].ravel(), minlength=bins) / np.maximum(cnt, 1)
        return {"bins": bins, "i": i_mean.tolist(), "q": q_mean.tolist(), "count": cnt.tolist()}

    def apply_image(self, img, params, rng, modality):
        yiq = C.rgb_to_yiq(img.astype(np.float64))
        y_s = F.gaussian_blur(yiq[..., 0], params["smooth_sigma"])
        if params["reference"]:
            table = load_reference(params["reference"])["chroma_table"]
        else:
            table = self.table_from_yiq(yiq)
        bins = table["bins"]
        centers = (np.arange(bins) + 0.5) * 256 / bins
        i_new = np.interp(y_s, centers, np.asarray(table["i"]))
        q_new = np.interp(y_s, centers, np.asarray(table["q"]))
        s = params["strength"]
        yiq[..., 1] = (1 - s) * yiq[..., 1] + s * F.gaussian_blur(i_new, params["smooth_sigma"])
        yiq[..., 2] = (1 - s) * yiq[..., 2] + s * F.gaussian_blur(q_new, params["smooth_sigma"])
        return to_uint8(C.yiq_to_rgb(yiq))
