# Boxes are in pixels, half-open: [x1, x2) x [y1, y2).

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

MODALITIES = ("rgb", "ir")


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: str
    occluded: int = 0
    truncated: int = 0
    difficult: int = 0
    track_id: Optional[int] = None

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def xyxy(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float64)

    def with_xyxy(self, xyxy) -> "Box":
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        return replace(self, x1=x1, y1=y1, x2=x2, y2=y2)


@dataclass
class Sample:
    # rgb: HxWx3 uint8, ir: HxW uint8. Boxes are kept per modality.
    pair_id: str
    rgb: np.ndarray
    ir: np.ndarray
    boxes: dict = field(default_factory=lambda: {m: [] for m in MODALITIES})
    history: list = field(default_factory=list)

    def image(self, modality: str) -> np.ndarray:
        return self.rgb if modality == "rgb" else self.ir

    def set_image(self, modality: str, img: np.ndarray) -> None:
        if modality == "rgb":
            self.rgb = img
        else:
            self.ir = img

    def copy(self) -> "Sample":
        return Sample(
            pair_id=self.pair_id,
            rgb=self.rgb.copy(),
            ir=self.ir.copy(),
            boxes={m: [replace(b) for b in bs] for m, bs in self.boxes.items()},
            history=list(self.history),
        )
