import numpy as np

from rgbt_aug import Box, Sample
from rgbt_aug.export import read_voc, write_voc


def make_sample():
    rgb = np.zeros((80, 96, 3), dtype=np.uint8)
    ir = np.zeros((80, 96), dtype=np.uint8)
    boxes = [Box(10.25, 12.0, 26.75, 50.5, "person", occluded=1),
             Box(50.0, 20.0, 70.0, 70.0, "person", track_id=42)]
    return Sample("010001", rgb, ir, {"rgb": boxes, "ir": [b.with_xyxy(b.xyxy()) for b in boxes]})


def test_roundtrip_both_modalities(tmp_path):
    s = make_sample()
    s.boxes["rgb"][0].difficult = 1
    for m in ("rgb", "ir"):
        path = write_voc(s, m, tmp_path, f"{s.pair_id}.jpg")
        assert path.name == f"{s.pair_id}_{m}.xml"
        meta, back = read_voc(path)
        assert meta["pair_id"] == s.pair_id and meta["modality"] == m
        assert (meta["width"], meta["height"]) == (96, 80)
        assert len(back) == len(s.boxes[m])
        for a, b in zip(s.boxes[m], back):
            assert np.abs(a.xyxy() - b.xyxy()).max() <= 1e-3
            assert (a.cls, a.occluded, a.truncated, a.difficult, a.track_id) == \
                   (b.cls, b.occluded, b.truncated, b.difficult, b.track_id)


def test_coordinates_are_one_based_inclusive(tmp_path):
    s = make_sample()
    s.boxes["rgb"] = [Box(0.0, 0.0, 10.0, 5.0, "person")]
    text = write_voc(s, "rgb", tmp_path, "x.jpg").read_text()
    assert "<xmin>1.0000</xmin>" in text and "<xmax>10.0000</xmax>" in text


def test_reads_plain_llvip_annotation(tmp_path):
    xml = tmp_path / "010001.xml"
    xml.write_text("<annotation><filename>010001.jpg</filename>"
                   "<size><width>1280</width><height>1024</height><depth>3</depth></size>"
                   "<object><name>person</name><truncated>0</truncated><difficult>0</difficult>"
                   "<bndbox><xmin>1</xmin><ymin>2</ymin><xmax>100</xmax><ymax>300</ymax></bndbox>"
                   "</object></annotation>")
    meta, boxes = read_voc(xml)
    assert meta["width"] == 1280
    assert boxes[0].xyxy().tolist() == [0.0, 1.0, 100.0, 300.0]
