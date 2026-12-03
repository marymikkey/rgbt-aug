"""Group 1: additive noise. Parameters from variant 2."""

import numpy as np

from ..base import Augmentation, to_uint8


class GaussianNoise(Augmentation):
    """Additive Gaussian noise, independent per channel and per modality.

    sigma_rgb in DN (0..255), sigma_ir in percent of the 0..255 range.
    """

    PARAMS = {"sigma_rgb": (3.0, 12.0), "sigma_ir": (1.0, 3.0)}

    def apply_image(self, img, params, rng, modality):
        sigma = params["sigma_rgb"] if modality == "rgb" else params["sigma_ir"] / 100 * 255
        return to_uint8(img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape))
