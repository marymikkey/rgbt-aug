"""YOLO txt labels for training (class xc yc w h, normalized)."""

from pathlib import Path

from ..types import Box


def to_yolo_lines(boxes: list[Box], width: int, height: int, classes: list[str],
                  skip_difficult: bool = False) -> list[str]:
    lines = []
    for b in boxes:
        if skip_difficult and b.difficult:
            continue
        xc = (b.x1 + b.x2) / 2 / width
        yc = (b.y1 + b.y2) / 2 / height
        lines.append(f"{classes.index(b.cls)} {xc:.6f} {yc:.6f} {b.w / width:.6f} {b.h / height:.6f}")
    return lines


def write_yolo(path: Path, boxes, width, height, classes, skip_difficult=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = to_yolo_lines(boxes, width, height, classes, skip_difficult)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def read_yolo(path: Path, width: int, height: int, classes: list[str]) -> list[tuple]:
    """Returns (Box, conf) pairs; conf is None for label files without a 6th column."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").split("\n"):
        v = line.split()
        if len(v) < 5:
            continue
        c, xc, yc, w, h = int(v[0]), *(float(t) for t in v[1:5])
        conf = float(v[5]) if len(v) > 5 else None
        x1, y1 = (xc - w / 2) * width, (yc - h / 2) * height
        out.append((Box(x1, y1, x1 + w * width, y1 + h * height, classes[c]), conf))
    return out
