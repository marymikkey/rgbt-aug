"""Noise removal filters."""

from ..base import Augmentation, to_uint8
from ..ops import filters as F


class MeanFilter(Augmentation):
    """Box (mean) filter, 3x3 as the base step against amplified noise."""

    NUMBER = 4
    PARAMS = {"size": 3}

    def apply_image(self, img, params, rng, modality):
        return to_uint8(F.per_channel(F.box_blur, img.astype(float), params["size"]))


class GaussianFilter(Augmentation):
    """Gaussian blur, kernel radius ceil(3 sigma)."""

    NUMBER = 5
    PARAMS = {"sigma": (0.8, 2.5)}

    def apply_image(self, img, params, rng, modality):
        return to_uint8(F.per_channel(F.gaussian_blur, img.astype(float), params["sigma"]))


class MedianFilter(Augmentation):
    """Median filter 3x3."""

    NUMBER = 6
    PARAMS = {"size": 3}

    def apply_image(self, img, params, rng, modality):
        return to_uint8(F.per_channel(F.median_filter, img.astype(float), params["size"]))


class BilateralFilter(Augmentation):
    """Bilateral filter: edge-preserving smoothing, range weight on luminance."""

    NUMBER = 15
    PARAMS = {"radius": (3, 7), "sigma_s": (10.0, 50.0), "sigma_r": (10.0, 50.0)}

    def apply_image(self, img, params, rng, modality):
        return to_uint8(F.bilateral(img, params["radius"], params["sigma_s"], params["sigma_r"]))
