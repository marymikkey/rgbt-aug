import numpy as np

from rgbt_aug import Box, BoxFilter, Compose, Sample
from rgbt_aug.augs import HorizontalFlip


def make_sample(boxes, w=96, h=80):
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    ir = np.zeros((h, w), dtype=np.uint8)
    return Sample("000001", rgb, ir, {"rgb": boxes, "ir": [b.with_xyxy(b.xyxy()) for b in boxes]})


def test_inside_box_unchanged():
    s = make_sample([Box(10, 10, 30, 40, "person")])
    out = BoxFilter()(s)
    assert out.boxes["rgb"][0].xyxy().tolist() == [10, 10, 30, 40]
    assert out.boxes["rgb"][0].truncated == 0


def test_partly_outside_is_clipped_and_truncated():
    s = make_sample([Box(90, 0, 100, 10, "person")])  # 60% inside
    f = BoxFilter(min_area=1, min_side=1)
    out = f(s)
    b = out.boxes["rgb"][0]
    assert b.x2 == 96 and b.truncated == 1


def test_drops_mostly_outside_and_thin():
    s = make_sample([Box(95, 0, 120, 10, "person"),   # 4% inside
                     Box(5, 5, 5.5, 30, "person"),    # thinner than min_side
                     Box(10, 10, 30, 40, "person")])
    f = BoxFilter(min_area=1, min_visibility=0.3, min_side=1)
    out = f(s)
    assert len(out.boxes["rgb"]) == 1
    assert f.stats == {"kept": 2, "dropped": 4}
    assert abs(f.drop_rate - 4 / 6) < 1e-9


def test_filter_runs_at_the_end_of_compose():
    s = make_sample([Box(90, 0, 100, 10, "person")])
    out = Compose([HorizontalFlip()], box_filter=BoxFilter(min_area=1, min_side=1))(s, 0)
    assert out.boxes["rgb"][0].x1 == 0
