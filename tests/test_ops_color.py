"""NumPy helpers checked against OpenCV (allowed for verification)."""

import cv2
import numpy as np

from rgbt_aug.ops import color as C

rng = np.random.default_rng(0)


def test_yiq_roundtrip():
    rgb = rng.uniform(0, 255, (10, 10, 3))
    assert np.abs(C.yiq_to_rgb(C.rgb_to_yiq(rgb)) - rgb).max() < 1e-9


def test_luminance_matches_cv2_gray():
    rgb = rng.integers(0, 256, (20, 20, 3)).astype(np.uint8)
    ref = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    assert np.abs(C.luminance(rgb) - ref).max() <= 1.0
def test_equalize_close_to_cv2():
    u8 = rng.integers(0, 256, (60, 70)).astype(np.uint8)
    ref = cv2.equalizeHist(u8).astype(float)
    assert np.abs(C.equalize(u8.astype(float)) - ref).max() <= 1.0


def test_clahe_close_to_cv2():
    img = cv2.GaussianBlur(rng.integers(0, 80, (128, 128)).astype(np.uint8), (0, 0), 3)
    ref = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img).astype(float)
    assert np.abs(C.clahe(img.astype(float), 8, 2.0) - ref).mean() < 4.0
def test_otsu_matches_cv2():
    v = np.concatenate([rng.normal(50, 10, 500), rng.normal(180, 15, 500)])
    u8 = v.clip(0, 255).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert abs(C.otsu_threshold(u8.astype(float)) - t) <= 1
