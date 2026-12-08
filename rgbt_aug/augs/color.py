"""Histogram equalization, statistical colour correction, YIQ, Gray/Binary,
colour restoration.
"""

import numpy as np

from ..base import Augmentation, to_uint8
from ..ops import color as C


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
