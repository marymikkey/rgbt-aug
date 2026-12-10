"""Geometric transforms, one transform for both modalities.

Each transform is a 3x3 matrix from source to output pixel coordinates (continuous,
boxes half-open). Boxes go through their four corners and are replaced with the
axis-aligned box around the result, so rotation and shear make boxes a bit larger.
Images are warped with the same matrix; interpolation via cv2.warpAffine.
"""

import cv2
import numpy as np

from ..base import Augmentation


def transform_boxes(boxes, M: np.ndarray):
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy()
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], dtype=np.float64)
        t = corners @ M.T
        t = t[:, :2] / t[:, 2:3]
        out.append(b.with_xyxy([t[:, 0].min(), t[:, 1].min(), t[:, 0].max(), t[:, 1].max()]))
    return out


def about_center(A: np.ndarray, w: int, h: int) -> np.ndarray:
    cx, cy = w / 2, h / 2
    T = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
    Ti = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    return T @ A @ Ti


class AffineBase(Augmentation):
    KIND = "pair"
    AFFECTS_BOXES = True

    def matrix(self, params: dict, w: int, h: int) -> np.ndarray:
        raise NotImplementedError

    def apply_pair(self, sample, params, rng):
        for m in ("rgb", "ir"):
            img = sample.image(m)
            h, w = img.shape[:2]
            M = self.matrix(params, w, h)
            # continuous coordinates -> pixel-centre coordinates used by warpAffine
            S = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]], dtype=np.float64)
            Mc = np.linalg.inv(S) @ M @ S
            warped = cv2.warpAffine(img, Mc[:2], (w, h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            sample.set_image(m, warped)
            sample.boxes[m] = transform_boxes(sample.boxes[m], M)
        return sample


class HorizontalFlip(AffineBase):
    """Mirror around the vertical axis."""

    NUMBER = 14

    def matrix(self, params, w, h):
        return np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1]], dtype=np.float64)


class VerticalFlip(AffineBase):
    """Mirror around the horizontal axis."""

    NUMBER = 14

    def matrix(self, params, w, h):
        return np.array([[1, 0, 0], [0, -1, h], [0, 0, 1]], dtype=np.float64)


class Rotate(AffineBase):
    """Rotation about the image centre, angle in degrees."""

    NUMBER = 14
    PARAMS = {"angle": (-15.0, 15.0)}

    def matrix(self, params, w, h):
        a = np.deg2rad(params["angle"])
        c, s = np.cos(a), np.sin(a)
        return about_center(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64), w, h)


class Scale(AffineBase):
    """Uniform scaling about the image centre."""

    NUMBER = 14
    PARAMS = {"factor": (0.8, 1.2)}

    def matrix(self, params, w, h):
        f = params["factor"]
        return about_center(np.diag([f, f, 1.0]), w, h)


class Translate(AffineBase):
    """Shift by a fraction of the image size."""

    NUMBER = 14
    PARAMS = {"dx": (-0.1, 0.1), "dy": (-0.1, 0.1)}

    def matrix(self, params, w, h):
        return np.array([[1, 0, params["dx"] * w], [0, 1, params["dy"] * h], [0, 0, 1]],
                        dtype=np.float64)


class Shear(AffineBase):
    """Horizontal shear about the image centre, angle in degrees."""

    NUMBER = 14
    PARAMS = {"angle": (-10.0, 10.0)}

    def matrix(self, params, w, h):
        t = np.tan(np.deg2rad(params["angle"]))
        return about_center(np.array([[1, t, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64), w, h)


class CropResize(AffineBase):
    """Random crop (fraction of the frame, same aspect) resized back to the full size."""

    NUMBER = 14
    PARAMS = {"frac": (0.7, 1.0), "px": (0.0, 1.0), "py": (0.0, 1.0)}

    def matrix(self, params, w, h):
        f = params["frac"]
        x0 = params["px"] * (1 - f) * w
        y0 = params["py"] * (1 - f) * h
        s = 1.0 / f
        return np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1]], dtype=np.float64)
