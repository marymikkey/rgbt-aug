import numpy as np
import pytest

from rgbt_aug import Box, Compose, Sample
from rgbt_aug.augs import (CropResize, HorizontalFlip, Rotate, Scale, Shear, Translate,
                           VerticalFlip, catalog)

GEOMETRY = [cls for n, cls in catalog() if n == 14]


def make_sample(w=96, h=80):
    """Dark noisy frames with bright blocks under the boxes (IR 200, RGB +30)."""
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 40, (h, w, 3), dtype=np.uint8)
    ir = rng.integers(20, 60, (h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in ((10, 12, 26, 50), (50, 20, 70, 70)):
        ir[y1:y2, x1:x2] = 200
        rgb[y1:y2, x1:x2] += 30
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


def test_vflip_pixels_and_boxes():
    s = make_sample()
    out = Compose([VerticalFlip()])(s, 0)
    h = s.rgb.shape[0]
    assert np.array_equal(out.ir, s.ir[::-1])
    for b0, b1 in zip(s.boxes["ir"], out.boxes["ir"]):
        assert np.allclose([b1.y1, b1.y2], [h - b0.y2, h - b0.y1])


def test_double_vflip_is_identity():
    s = make_sample()
    out = Compose([VerticalFlip(), VerticalFlip()])(s, 0)
    assert np.array_equal(out.rgb, s.rgb)
    assert all(np.allclose(a.xyxy(), b.xyxy()) for a, b in zip(out.boxes["rgb"], s.boxes["rgb"]))


def test_scale_one_is_identity():
    s = make_sample()
    out = Compose([Scale(factor=1.0)])(s, 0)
    assert np.array_equal(out.rgb, s.rgb)
    assert np.allclose(out.boxes["ir"][1].xyxy(), s.boxes["ir"][1].xyxy())


def test_scale_boxes_about_centre():
    s = make_sample()
    out = Compose([Scale(factor=0.5)])(s, 0)
    h, w = s.rgb.shape[:2]
    b0, b1 = s.boxes["rgb"][0], out.boxes["rgb"][0]
    assert np.allclose([b1.x1, b1.y1], [w / 2 + 0.5 * (b0.x1 - w / 2), h / 2 + 0.5 * (b0.y1 - h / 2)])


def test_rotate_box_contains_object():
    # the rotated box must contain the rotated bright IR block
    s = make_sample()
    out = Compose([Rotate(angle=10.0)])(s, 0)
    b = out.boxes["ir"][0]
    ys, xs = np.nonzero(out.ir > 150)
    near = (xs >= b.x1 - 3) & (xs < b.x2 + 3) & (ys >= b.y1 - 3) & (ys < b.y2 + 3)
    assert near.any()
    inside = (xs[near] >= b.x1 - 1) & (xs[near] < b.x2 + 1) & (ys[near] >= b.y1 - 1) & (ys[near] < b.y2 + 1)
    assert inside.mean() > 0.98


def test_seven_geometric_transforms():
    assert len(GEOMETRY) == 7


def test_translate_boxes():
    s = make_sample()
    out = Compose([Translate(dx=0.1, dy=0.0)])(s, 0)
    shift = 0.1 * s.rgb.shape[1]
    assert np.allclose(out.boxes["rgb"][0].x1, s.boxes["rgb"][0].x1 + shift)


def test_shear_zero_is_identity():
    s = make_sample()
    out = Compose([Shear(angle=0.0)])(s, 0)
    assert np.array_equal(out.rgb, s.rgb)


def test_crop_resize_full_frame_is_identity():
    s = make_sample()
    out = Compose([CropResize(frac=1.0, px=0.0, py=0.0)])(s, 0)
    assert np.array_equal(out.rgb, s.rgb)
    assert np.allclose(out.boxes["ir"][1].xyxy(), s.boxes["ir"][1].xyxy())


@pytest.mark.parametrize("cls", GEOMETRY, ids=lambda c: c.__name__)
def test_same_transform_for_both_modalities(cls):
    s = make_sample()
    out = Compose([cls()])(s, 11)
    for a, b in zip(out.boxes["rgb"], out.boxes["ir"]):
        assert np.allclose(a.xyxy(), b.xyxy())
    # the bright IR blocks and the brighter RGB blocks move together
    assert np.corrcoef((out.ir > 150).ravel(), (out.rgb.mean(2) > 45).ravel())[0, 1] > 0.8
