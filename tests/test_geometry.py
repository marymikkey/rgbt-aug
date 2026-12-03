import numpy as np

from rgbt_aug import Box, Compose, Sample
from rgbt_aug.augs import HorizontalFlip


def make_sample(w=96, h=80):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    ir = rng.integers(0, 256, (h, w), dtype=np.uint8)
    boxes = [Box(10.0, 12.0, 26.0, 50.0, "person"), Box(50.5, 20.25, 70.0, 70.0, "person")]
    return Sample("000001", rgb, ir, {"rgb": boxes, "ir": [b.with_xyxy(b.xyxy()) for b in boxes]})


def test_hflip_pixels_and_boxes():
    s = make_sample()
    out = Compose([HorizontalFlip()])(s, 0)
    w = s.rgb.shape[1]
    for m in ("rgb", "ir"):
        assert np.array_equal(out.image(m), s.image(m)[:, ::-1])
        for b0, b1 in zip(s.boxes[m], out.boxes[m]):
            assert np.allclose([b1.x1, b1.x2, b1.y1, b1.y2], [w - b0.x2, w - b0.x1, b0.y1, b0.y2])


def test_double_flip_is_identity():
    s = make_sample()
    out = Compose([HorizontalFlip(), HorizontalFlip()])(s, 0)
    assert np.array_equal(out.rgb, s.rgb) and np.array_equal(out.ir, s.ir)
    for a, b in zip(out.boxes["rgb"], s.boxes["rgb"]):
        assert np.allclose(a.xyxy(), b.xyxy())


def test_describe():
    d = HorizontalFlip().describe()
    assert d["affects_boxes"] and d["kind"] == "pair"
