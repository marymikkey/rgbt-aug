import numpy as np

from rgbt_aug import Box, Compose, Sample
from rgbt_aug.augs import GaussianFilter, MeanFilter
from rgbt_aug.augs import MedianFilter
from rgbt_aug.augs import BilateralFilter


def make_sample(w=96, h=80):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 40, (h, w, 3), dtype=np.uint8)
    ir = rng.integers(20, 60, (h, w), dtype=np.uint8)
    boxes = [Box(10.0, 12.0, 26.0, 50.0, "person"), Box(50.5, 20.25, 70.0, 70.0, "person")]
    for b in boxes:
        ir[int(b.y1):int(b.y2), int(b.x1):int(b.x2)] = 200
        rgb[int(b.y1):int(b.y2), int(b.x1):int(b.x2)] += 30
    return Sample("000001", rgb, ir, {"rgb": boxes, "ir": [b.with_xyxy(b.xyxy()) for b in boxes]})


def check_common(cls, **kw):
    """Shape, dtype, determinism, boxes untouched, unlisted modality untouched."""
    s = make_sample()
    pipe = Compose([cls(p=1.0, **kw)])
    a, b = pipe(s, 7), pipe(s, 7)
    for m in ("rgb", "ir"):
        assert a.image(m).shape == s.image(m).shape and a.image(m).dtype == np.uint8
        assert np.array_equal(a.image(m), b.image(m))
        if m not in cls.MODALITIES and cls.KIND == "photometric":
            assert np.array_equal(a.image(m), s.image(m))
    if cls.KIND == "photometric":
        assert a.boxes == s.boxes
    assert cls().describe()["doc"]
    return s, a


def test_mean_filter():
    s, out = check_common(MeanFilter)
    assert out.ir.std() < s.ir.std()


def test_gaussian_filter():
    s, out = check_common(GaussianFilter)
    assert out.ir.std() < s.ir.std()


def test_median_filter_removes_salt():
    s = make_sample()
    s.ir[40, 40] = 255
    out = Compose([MedianFilter()])(s, 0)
    assert out.ir[40, 40] < 255
    check_common(MedianFilter)


def test_bilateral_filter():
    check_common(BilateralFilter, radius=(3, 3))
