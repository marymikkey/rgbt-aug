from rgbt_aug import Box
from rgbt_aug.metrics import average_precision, evaluate, recall_by_size

GT = {"a": [Box(0, 0, 10, 10, "person"), Box(100, 100, 200, 200, "person")],
      "b": [Box(50, 50, 90, 90, "person")]}


def test_perfect_predictions():
    preds = {k: [(b, 0.9) for b in v] for k, v in GT.items()}
    m = evaluate(GT, preds)
    assert abs(m["mAP50"] - 1) < 1e-9 and abs(m["mAP50_95"] - 1) < 1e-9
    assert m["recall@0.5"]["all"]["recall"] == 1.0


def test_no_predictions():
    assert average_precision(GT, {}, 0.5) == 0.0


def test_false_positive_ranked_first_lowers_ap():
    preds = {k: [(b, 0.5) for b in v] for k, v in GT.items()}
    preds["a"].append((Box(300, 300, 310, 310, "person"), 0.99))
    assert average_precision(GT, preds, 0.5) < 1.0


def test_size_groups():
    preds = {"a": [(GT["a"][1], 0.9)]}
    r = recall_by_size(GT, preds)
    assert r["small"]["recall"] == 0.0 and r["large"]["recall"] == 1.0
    assert r["medium"]["n_gt"] == 1


def test_difficult_ignored():
    gt = {"a": [Box(0, 0, 10, 10, "person", difficult=1)]}
    preds = {"a": [(Box(0, 0, 10, 10, "person"), 0.9)]}
    assert recall_by_size(gt, preds)["all"]["n_gt"] == 0
