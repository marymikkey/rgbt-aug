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


def equalize(x: np.ndarray) -> np.ndarray:
    """Global histogram equalization of a 0..255 channel."""
    v = np.clip(np.rint(x), 0, 255).astype(np.int64)
    hist = np.bincount(v.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    nz = cdf[np.nonzero(cdf)[0][0]]
    if cdf[-1] == nz:
        return x.astype(np.float64)
    lut = (cdf - nz) / (cdf[-1] - nz) * 255.0
    return lut[v]


def _clip_hist(hist: np.ndarray, limit: float) -> np.ndarray:
    hist = hist.astype(np.float64)
    excess = np.maximum(hist - limit, 0).sum()
    hist = np.minimum(hist, limit)
    return hist + excess / hist.size


def clahe(x: np.ndarray, tiles: int = 8, clip: float = 2.0) -> np.ndarray:
    """Contrast-limited adaptive histogram equalization of a 0..255 channel.

    clip is relative to the mean bin count of a tile (as in OpenCV). Tile LUTs are
    interpolated bilinearly between tile centres.
    """
    v = np.clip(np.rint(x), 0, 255).astype(np.int64)
    h, w = v.shape
    th, tw = int(np.ceil(h / tiles)), int(np.ceil(w / tiles))
    vp = np.pad(v, ((0, th * tiles - h), (0, tw * tiles - w)), mode="reflect")
    luts = np.empty((tiles, tiles, 256))
    limit = max(1.0, clip * th * tw / 256)
    for i in range(tiles):
        for j in range(tiles):
            tile = vp[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            hist = _clip_hist(np.bincount(tile.ravel(), minlength=256), limit)
            cdf = np.cumsum(hist)
            luts[i, j] = cdf / cdf[-1] * 255.0
    # position of every pixel relative to tile centres
    fy = (np.arange(h) + 0.5) / th - 0.5
    fx = (np.arange(w) + 0.5) / tw - 0.5
    y0 = np.clip(np.floor(fy).astype(int), 0, tiles - 1)
    x0 = np.clip(np.floor(fx).astype(int), 0, tiles - 1)
    y1 = np.clip(y0 + 1, 0, tiles - 1)
    x1 = np.clip(x0 + 1, 0, tiles - 1)
    wy = np.clip(fy - y0, 0, 1)[:, None]
    wx = np.clip(fx - x0, 0, 1)[None, :]
    a = luts[y0[:, None], x0[None, :], v]
    b = luts[y0[:, None], x1[None, :], v]
    c = luts[y1[:, None], x0[None, :], v]
    d = luts[y1[:, None], x1[None, :], v]
    return (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy


def otsu_threshold(x: np.ndarray) -> float:
    v = np.clip(np.rint(x), 0, 255).astype(np.int64)
    hist = np.bincount(v.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b = np.nan_to_num(sigma_b)
    return float(np.argmax(sigma_b))
