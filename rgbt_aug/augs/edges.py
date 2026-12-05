"""Sobel/Prewitt + unsharp masking."""

import numpy as np

from ..base import Augmentation, to_uint8
from ..ops import filters as F


class EdgeUnsharp(Augmentation):
    """Unsharp masking weighted by Sobel or Prewitt gradient magnitude.

    out = img + k * (img - blur(img)) * edge, edge = |grad| of luminance scaled to 0..1
    by its 99th percentile, so sharpening acts on contours and leaves flat areas alone.
    """

    NUMBER = 12
    PARAMS = {"operator": ["sobel", "prewitt"], "k": (0.3, 0.9), "sigma": 1.0}

    def apply_image(self, img, params, rng, modality):
        x = img.astype(np.float64)
        g = F.gradient_magnitude(F.luma(x), params["operator"])
        edge = np.clip(g / (np.percentile(g, 99) + 1e-9), 0.0, 1.0)
        detail = x - F.per_channel(F.gaussian_blur, x, params["sigma"])
        if x.ndim == 3:
            edge = edge[..., None]
        return to_uint8(x + params["k"] * detail * edge)
