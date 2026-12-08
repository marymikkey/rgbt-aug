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
