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


def disk_blur(x: np.ndarray, radius: float) -> np.ndarray:
    r = int(np.ceil(radius))
    if r < 1:
        return x
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = (xx ** 2 + yy ** 2 <= radius ** 2).astype(np.float64)
    return conv2d(x, k / k.sum())


def median_filter(x: np.ndarray, size: int = 3) -> np.ndarray:
    r = size // 2
    xp = np.pad(x, r, mode="reflect")
    win = sliding_window_view(xp, (size, size)).reshape(x.shape[0], x.shape[1], -1)
    return np.median(win, axis=-1)


def bilateral(img: np.ndarray, radius: int, sigma_s: float, sigma_r: float) -> np.ndarray:
    """Bilateral filter; the range weight is computed on luminance and shared by channels."""
    x = img.astype(np.float64)
    guide = luma(x)
    h, w = guide.shape
    pad = ((radius, radius), (radius, radius)) + (((0, 0),) if x.ndim == 3 else ())
    xp = np.pad(x, pad, mode="reflect")
    gp = np.pad(guide, radius, mode="reflect")
    num = np.zeros_like(x)
    den = np.zeros((h, w))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            ws = np.exp(-(dx * dx + dy * dy) / (2 * sigma_s ** 2))
            g = gp[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            wgt = ws * np.exp(-((g - guide) ** 2) / (2 * sigma_r ** 2))
            shifted = xp[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            num += shifted * (wgt[..., None] if x.ndim == 3 else wgt)
            den += wgt
    return num / (den[..., None] if x.ndim == 3 else den)


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)


def gradient_magnitude(x: np.ndarray, operator: str = "sobel") -> np.ndarray:
    kx = SOBEL_X if operator == "sobel" else PREWITT_X
    gx = conv2d(x, kx)
    gy = conv2d(x, kx.T)
    return np.hypot(gx, gy)
