import cv2
import numpy as np

from rgbt_aug import Box, Sample
from rgbt_aug.llvip import load_pair, mark_ir_only, read_ids, save_images


def fake_llvip(root, pid="010001", w=96, h=80):
    rgb = np.full((h, w, 3), 20, np.uint8)
    ir = np.full((h, w), 40, np.uint8)
    for sub, img in (("visible", rgb), ("infrared", ir)):
        (root / sub / "train").mkdir(parents=True)
        cv2.imwrite(str(root / sub / "train" / f"{pid}.jpg"), img)
    (root / "Annotations").mkdir()
    (root / "Annotations" / f"{pid}.xml").write_text(
        f"<annotation><filename>{pid}.jpg</filename>"
        f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>"
        "<object><name>person</name><truncated>0</truncated><difficult>0</difficult>"
        "<bndbox><xmin>11</xmin><ymin>13</ymin><xmax>26</xmax><ymax>50</ymax></bndbox></object>"
        "</annotation>")


def test_load_pair(tmp_path):
    fake_llvip(tmp_path)
    s = load_pair(tmp_path, "train", "010001")
    assert s.rgb.shape == (80, 96, 3) and s.ir.shape == (80, 96)
    assert s.boxes["rgb"][0].xyxy().tolist() == [10.0, 12.0, 26.0, 50.0]
    assert s.boxes["ir"][0].xyxy().tolist() == [10.0, 12.0, 26.0, 50.0]
    assert s.boxes["rgb"][0] is not s.boxes["ir"][0]


def test_save_images(tmp_path):
    fake_llvip(tmp_path / "src")
    s = load_pair(tmp_path / "src", "train", "010001")
    paths = save_images(s, tmp_path / "out", "train")
    assert paths["rgb"].exists() and paths["ir"].exists()
    assert cv2.imread(str(paths["ir"]), cv2.IMREAD_UNCHANGED).ndim == 2


def test_mark_ir_only():
    rgb = np.full((80, 96, 3), 5, np.uint8)
    rgb[12:50, 10:26] = 120                       # first person visible on RGB
    boxes = [Box(10, 12, 26, 50, "person"), Box(50, 20, 70, 70, "person")]
    s = Sample("x", rgb, np.zeros((80, 96), np.uint8),
               {"rgb": boxes, "ir": [b.with_xyxy(b.xyxy()) for b in boxes]})
    mark_ir_only(s, max_mean=20, max_std=6)
    assert [b.difficult for b in s.boxes["rgb"]] == [0, 1]
    assert [b.difficult for b in s.boxes["ir"]] == [0, 0]


def test_read_ids(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("010001\n\n010002\n")
    assert read_ids(p) == ["010001", "010002"]
