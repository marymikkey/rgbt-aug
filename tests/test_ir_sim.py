import numpy as np

from rgbt_aug import Box, Compose, Sample
from rgbt_aug.augs import IRSimulation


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


def test_ir_simulation():
    s = make_sample()
    s.boxes["rgb"][0].difficult = 1
    out = Compose([IRSimulation()])(s, 0)
    assert out.ir.shape == s.ir.shape and out.ir.dtype == np.uint8
    assert not np.array_equal(out.ir, s.ir)
    assert [b.xyxy().tolist() for b in out.boxes["ir"]] == [b.xyxy().tolist() for b in out.boxes["rgb"]]
    assert all(b.difficult == 0 for b in out.boxes["ir"])
    assert np.array_equal(out.rgb, s.rgb)


def test_ir_simulation_deterministic():
    s = make_sample()
    a, b = Compose([IRSimulation()])(s, 3), Compose([IRSimulation()])(s, 3)
    assert np.array_equal(a.ir, b.ir)
