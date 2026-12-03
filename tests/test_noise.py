import numpy as np

from rgbt_aug import Box, Compose, Sample
from rgbt_aug.augs import GaussianNoise


def make_sample(w=64, h=48):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    ir = rng.integers(0, 256, (h, w), dtype=np.uint8)
    boxes = [Box(10.25, 5.5, 30.75, 40.0, "person")]
    return Sample("000001", rgb, ir, {"rgb": list(boxes), "ir": [Box(**vars(b)) for b in boxes]})


def test_seed_determinism_and_independent_modalities():
    s = make_sample()
    pipe = Compose([GaussianNoise()])
    a, b, c = pipe(s, 1), pipe(s, 1), pipe(s, 2)
    assert np.array_equal(a.rgb, b.rgb) and np.array_equal(a.ir, b.ir)
    assert not np.array_equal(a.rgb, c.rgb)
    p = a.history[0]["applied_to"]
    assert p["rgb"] != p["ir"]  # parameters sampled per modality
    assert a.boxes == s.boxes   # photometry does not move boxes


def test_source_sample_untouched():
    s = make_sample()
    before = s.rgb.copy()
    Compose([GaussianNoise()])(s, 0)
    assert np.array_equal(s.rgb, before)


def test_probability_zero_skips():
    s = make_sample()
    out = Compose([GaussianNoise(p=0.0)])(s, 0)
    assert np.array_equal(out.rgb, s.rgb) and out.history == []


def test_describe_fields():
    d = GaussianNoise(p=0.3).describe()
    for k in ("class", "params", "p", "modalities", "affects_boxes", "deterministic_with_seed"):
        assert k in d
