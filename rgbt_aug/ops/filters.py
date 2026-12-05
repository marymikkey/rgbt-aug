"""Convolution-based NumPy helpers: blurs, median, bilateral, gradients.

Inputs are float64 arrays (HxW); per_channel() lifts a 2D function to HxWxC.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

LUMA = np.array([0.299, 0.587, 0.114])


def luma(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float64) if img.ndim == 2 else img.astype(np.float64) @ LUMA


def per_channel(fn, img, *args, **kwargs):
    if img.ndim == 2:
        return fn(img, *args, **kwargs)
    return np.stack([fn(img[..., c], *args, **kwargs) for c in range(img.shape[2])], axis=-1)


def conv2d(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D correlation with reflect padding, output has the input size."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    xp = np.pad(x, ((ph, ph), (pw, pw)), mode="reflect")
    win = sliding_window_view(xp, (kh, kw))
    return np.einsum("ijkl,kl->ij", win, kernel, optimize=True)


def conv_separable(x: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    rx, ry = len(kx) // 2, len(ky) // 2
    xp = np.pad(x, ((0, 0), (rx, rx)), mode="reflect")
    tmp = sliding_window_view(xp, len(kx), axis=1) @ kx
    tp = np.pad(tmp, ((ry, ry), (0, 0)), mode="reflect")
    return sliding_window_view(tp, len(ky), axis=0) @ ky


def gaussian_kernel1d(sigma: float, radius: int | None = None) -> np.ndarray:
    if radius is None:
        radius = max(1, int(np.ceil(3 * sigma)))
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    k = gaussian_kernel1d(sigma)
    return conv_separable(x, k, k)


def box_blur(x: np.ndarray, size: int) -> np.ndarray:
    k = np.full(size, 1.0 / size)
    return conv_separable(x, k, k)


def median_filter(x: np.ndarray, size: int = 3) -> np.ndarray:
    r = size // 2
    xp = np.pad(x, r, mode="reflect")
    win = sliding_window_view(xp, (size, size)).reshape(x.shape[0], x.shape[1], -1)
    return np.median(win, axis=-1)
