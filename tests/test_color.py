import numpy as np
import pytest

from rgbt_aug import Box, Compose, Sample
from rgbt_aug.augs import ColorRestoration, GrayBinary, HistEqualization, StatColorTransfer, YIQAugment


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


def test_hist_equalization_both_modes():
    for mode in ("global", "clahe"):
        s, out = check_common(HistEqualization, mode=mode)
        assert out.rgb.mean() > s.rgb.mean()


def test_yiq_lift_brightens():
    s, out = check_common(YIQAugment, y_lift=(30.0, 30.0), iq_scale=(1.0, 1.0))
    assert out.rgb.mean() > s.rgb.mean() + 20


def test_gray_and_binary():
    _, g = check_common(GrayBinary, mode="gray")
    assert np.array_equal(g.rgb[..., 0], g.rgb[..., 1])
    _, b = check_common(GrayBinary, mode="binary")
    assert set(np.unique(b.rgb)) <= {0, 255}


def test_stat_color_transfer(tmp_path):
    s, out = check_common(StatColorTransfer, strength=(1.0, 1.0), lift=(30.0, 30.0))
    assert out.rgb.mean() > s.rgb.mean() + 20
    ref = tmp_path / "ref.json"
    ref.write_text('{"rgb_mean": [60, 60, 60], "rgb_std": [10, 10, 10]}')
    _, out = check_common(StatColorTransfer, strength=(1.0, 1.0), reference=str(ref))
    assert abs(out.rgb.mean() - 60) < 3


def test_missing_reference_fails_early():
    with pytest.raises(FileNotFoundError):
        StatColorTransfer(reference="no/such/file.json")


def test_color_restoration(tmp_path):
    check_common(ColorRestoration)
    table = {"bins": 4, "i": [0, 10, 20, 30], "q": [0, -5, -10, -15]}
    ref = tmp_path / "ref.json"
    ref.write_text('{"chroma_table": ' + str(table).replace("'", '"') + "}")
    s = make_sample()
    s.rgb[:] = 128
    out = Compose([ColorRestoration(strength=(0.8, 0.8), reference=str(ref))])(s, 0)
    assert not np.array_equal(out.rgb[..., 0], out.rgb[..., 2])
