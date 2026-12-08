"""Colour and histogram NumPy helpers: YIQ, luminance, equalization, CLAHE, Otsu.

Images are float64 inside; values in the 0..255 range.
"""

import numpy as np

RGB2YIQ = np.array([[0.299, 0.587, 0.114],
                    [0.596, -0.274, -0.322],
                    [0.211, -0.523, 0.312]])
YIQ2RGB = np.linalg.inv(RGB2YIQ)


def rgb_to_yiq(rgb: np.ndarray) -> np.ndarray:
    return rgb @ RGB2YIQ.T


def yiq_to_rgb(yiq: np.ndarray) -> np.ndarray:
    return yiq @ YIQ2RGB.T


def luminance(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float64)
    return img.astype(np.float64) @ RGB2YIQ[0]
