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
