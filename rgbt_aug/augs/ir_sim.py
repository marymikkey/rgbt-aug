"""IR imaging simulated from the RGB frame."""

import numpy as np

from ..base import Augmentation, to_uint8
from ..ops import color as C
from ..ops import filters as F


class IRSimulation(Augmentation):
    """Pseudo-IR from RGB written into the IR slot.

    Steps: luminance -> white-hot / black-hot polarity -> gamma -> histogram tone
    mapping (blend with the equalized frame) -> sensor noise (NETD in mK, converted
    with mk_per_dn) -> optics blur (Gaussian) and defocus (disk).
    IR boxes are replaced with the RGB boxes, the pair is aligned.
    """

    NUMBER = 16
    PARAMS = {
        "polarity": ["white_hot", "black_hot"],
        "gamma": (0.5, 2.0),
        "tonemap": (0.0, 1.0),
        "netd_mk": (20.0, 80.0),
        "mk_per_dn": 40.0,
        "blur_sigma": (0.5, 1.5),
        "defocus": (0.0, 2.0),
    }
    KIND = "pair"
    MODALITIES = ("ir",)

    def simulate(self, rgb: np.ndarray, params: dict, rng) -> np.ndarray:
        y = C.luminance(rgb)
        if params["polarity"] == "black_hot":
            y = 255.0 - y
        y = 255.0 * (y / 255.0) ** params["gamma"]
        t = params["tonemap"]
        y = (1 - t) * y + t * C.equalize(y)
        y = y + rng.normal(0.0, params["netd_mk"] / params["mk_per_dn"], size=y.shape)
        y = F.gaussian_blur(y, params["blur_sigma"])
        y = F.disk_blur(y, params["defocus"])
        return to_uint8(y)

    def apply_pair(self, sample, params, rng):
        ir = self.simulate(sample.rgb, params, rng)
        if ir.shape != sample.ir.shape:
            raise ValueError("IRSimulation expects aligned RGB and IR of the same size")
        sample.ir = ir
        sample.boxes["ir"] = [b.with_xyxy(b.xyxy()) for b in sample.boxes["rgb"]]
        for b in sample.boxes["ir"]:
            b.difficult = 0
        return sample
