from pathlib import Path

import cv2
import numpy as np
import pytest


def write_voc_1based(path: Path, pid: str, boxes, w: int, h: int):
    objs = "".join(
        "<object><name>person</name><truncated>0</truncated><difficult>0</difficult>"
        f"<bndbox><xmin>{x1 + 1}</xmin><ymin>{y1 + 1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>"
        "</object>" for x1, y1, x2, y2 in boxes)
    path.write_text(f"<annotation><filename>{pid}.jpg</filename>"
                    f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>{objs}</annotation>")


@pytest.fixture
def fake_llvip(tmp_path):
    """Tiny LLVIP-shaped dataset: 4 train + 2 val frames (train folder), 2 test frames."""
    root, splits = tmp_path / "LLVIP", tmp_path / "splits"
    (root / "Annotations").mkdir(parents=True)
    splits.mkdir()
    layout = {"train": ["010001", "010002", "010003", "010004", "020001", "020002"],
              "test": ["190001", "190002"]}
    w, h = 96, 80
    boxes = [(10, 12, 26, 50), (50, 20, 70, 70)]
    for split, ids in layout.items():
        for i, pid in enumerate(ids):
            rng = np.random.default_rng(i)
            rgb = rng.integers(0, 40, (h, w, 3), dtype=np.uint8)
            ir = rng.integers(20, 60, (h, w), dtype=np.uint8)
            for x1, y1, x2, y2 in boxes:
                ir[y1:y2, x1:x2] = 200
            for sub, img in (("visible", rgb), ("infrared", ir)):
                (root / sub / split).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(root / sub / split / f"{pid}.jpg"), img)
            write_voc_1based(root / "Annotations" / f"{pid}.xml", pid, boxes, w, h)
    (splits / "train.txt").write_text("\n".join(layout["train"][:4]) + "\n")
    (splits / "val.txt").write_text("\n".join(layout["train"][4:]) + "\n")
    (splits / "test.txt").write_text("\n".join(layout["test"]) + "\n")
    return root, splits
