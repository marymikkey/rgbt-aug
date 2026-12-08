import numpy as np

from rgbt_aug import Box, Compose, Sample
from rgbt_aug.augs import PatchBlend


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


def test_patch_blend_same_positions_both_modalities():
    s = make_sample()
    out = Compose([PatchBlend(size=(16, 16), n=(2, 2), max_cover=1.0)])(s, 4)
    placed = out.history[0]["params"]["placed"]
    assert placed
    for dx, dy, sx, sy in placed:
        assert dx + 16 <= s.rgb.shape[1] and dy + 16 <= s.rgb.shape[0]
    assert out.boxes == s.boxes


def test_patch_blend_respects_boxes():
    s = make_sample()
    out = Compose([PatchBlend(size=(16, 16), n=(4, 4), max_cover=0.0)])(s, 5)
    for dx, dy, _, _ in out.history[0]["params"]["placed"]:
        for b in s.boxes["rgb"]:
            ix = max(0, min(b.x2, dx + 16) - max(b.x1, dx))
            iy = max(0, min(b.y2, dy + 16) - max(b.y1, dy))
            assert ix * iy == 0


def test_patch_blend_deterministic():
    s = make_sample()
    a = Compose([PatchBlend()])(s, 9)
    b = Compose([PatchBlend()])(s, 9)
    assert np.array_equal(a.rgb, b.rgb) and np.array_equal(a.ir, b.ir)
