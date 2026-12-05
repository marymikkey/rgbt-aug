"""Additive noise."""

import numpy as np

from ..base import Augmentation, to_uint8


class GaussianNoise(Augmentation):
    """Additive Gaussian noise, independent per channel and per modality.

    sigma_rgb in DN (0..255), sigma_ir in percent of the 0..255 range.
    """

    NUMBER = 1
    PARAMS = {"sigma_rgb": (3.0, 12.0), "sigma_ir": (1.0, 3.0)}

    def apply_image(self, img, params, rng, modality):
        sigma = params["sigma_rgb"] if modality == "rgb" else params["sigma_ir"] / 100 * 255
        return to_uint8(img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape))


class RayleighNoise(Augmentation):
    """Additive Rayleigh noise on IR: positive, imitates hot pixels."""

    NUMBER = 2
    PARAMS = {"scale": (2.0, 10.0)}
    MODALITIES = ("ir",)

    def apply_image(self, img, params, rng, modality):
        return to_uint8(img.astype(np.float64) + rng.rayleigh(params["scale"], size=img.shape))


class ExponentialNoise(Augmentation):
    """Additive exponential noise on IR."""

    NUMBER = 3
    PARAMS = {"scale": (5.0, 15.0)}
    MODALITIES = ("ir",)

    def apply_image(self, img, params, rng, modality):
        return to_uint8(img.astype(np.float64) + rng.exponential(params["scale"], size=img.shape))
