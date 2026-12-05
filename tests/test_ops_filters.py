"""NumPy helpers checked against OpenCV (allowed for verification)."""

import cv2
import numpy as np

from rgbt_aug.ops import filters as F

IMG = np.random.default_rng(0).integers(0, 256, (60, 70)).astype(np.float64)


def test_box_blur_matches_cv2():
    ref = cv2.blur(IMG, (3, 3), borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(F.box_blur(IMG, 3) - ref).max() < 1e-9


def test_gaussian_blur_matches_cv2():
    sigma = 1.3
    r = int(np.ceil(3 * sigma))
    ref = cv2.GaussianBlur(IMG, (2 * r + 1, 2 * r + 1), sigma, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(F.gaussian_blur(IMG, sigma) - ref).max() < 1e-6


def test_conv2d_identity():
    k = np.zeros((3, 3))
    k[1, 1] = 1
    assert np.allclose(F.conv2d(IMG, k), IMG)
def test_median_matches_cv2_inside():
    u8 = IMG.astype(np.uint8)
    ref = cv2.medianBlur(u8, 3).astype(float)
    ours = F.median_filter(u8.astype(float), 3)
    assert np.array_equal(ours[1:-1, 1:-1], ref[1:-1, 1:-1])
def test_bilateral_flat_image_unchanged():
    flat = np.full((20, 20, 3), 77.0)
    assert np.allclose(F.bilateral(flat, 3, 10, 10), 77.0)


def test_bilateral_keeps_edge():
    step = np.zeros((20, 20))
    step[:, 10:] = 200.0
    out = F.bilateral(step, 3, 10, 10)
    assert out[:, :9].max() < 5 and out[:, 11:].min() > 195
def test_sobel_matches_cv2():
    gx = cv2.Sobel(IMG, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(IMG, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(F.gradient_magnitude(IMG, "sobel") - np.hypot(gx, gy)).max() < 1e-9
