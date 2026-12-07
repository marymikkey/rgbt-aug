"""Box validation after transforms: clip to frame, drop degenerate boxes, count drops."""

from dataclasses import dataclass, field

from .types import Sample


@dataclass
class BoxFilter:
    min_area: float = 16.0        # px^2 after clipping
    min_visibility: float = 0.3   # clipped area / unclipped area
    min_side: float = 2.0         # px
    stats: dict = field(default_factory=lambda: {"kept": 0, "dropped": 0})

    def __call__(self, sample: Sample) -> Sample:
        for m, boxes in sample.boxes.items():
            h, w = sample.image(m).shape[:2]
            kept = []
            for b in boxes:
                full = b.area
                x1, y1 = max(0.0, b.x1), max(0.0, b.y1)
                x2, y2 = min(float(w), b.x2), min(float(h), b.y2)
                c = b.with_xyxy([x1, y1, x2, y2])
                vis = c.area / full if full > 0 else 0.0
                if c.w < self.min_side or c.h < self.min_side or c.area < self.min_area \
                        or vis < self.min_visibility:
                    self.stats["dropped"] += 1
                    continue
                if vis < 1.0:
                    c.truncated = 1
                kept.append(c)
                self.stats["kept"] += 1
            sample.boxes[m] = kept
        return sample

    @property
    def drop_rate(self) -> float:
        total = self.stats["kept"] + self.stats["dropped"]
        return self.stats["dropped"] / total if total else 0.0
