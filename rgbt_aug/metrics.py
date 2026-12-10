"""Detection metrics: AP@0.5, AP@0.5:0.95 (101-point, COCO style), recall by size.

gts:   {image_id: [Box, ...]}
preds: {image_id: [(Box, conf), ...]}
Single class (LLVIP). Difficult GT boxes are ignored: matching them is neither TP nor FP.
Size groups by GT area: small < 32^2, medium < 96^2, large >= 96^2 (pixels).
"""

import numpy as np

IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)
SIZE_GROUPS = {"small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, np.inf)}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def _match(gts, preds, thr):
    """Greedy matching by confidence. Returns (scores, tp flags, ignored flags,
    matched gt mask per image, n positives)."""
    scores, tps, ign = [], [], []
    matched = {}
    n_pos = 0
    for img_id in set(gts) | set(preds):
        g = gts.get(img_id, [])
        p = sorted(preds.get(img_id, []), key=lambda t: -t[1])
        gb = np.array([b.xyxy() for b in g]).reshape(-1, 4)
        gd = np.array([b.difficult for b in g], dtype=bool)
        n_pos += int((~gd).sum())
        pb = np.array([b.xyxy() for b, _ in p]).reshape(-1, 4)
        iou = iou_matrix(pb, gb)
        used = np.zeros(len(g), dtype=bool)
        for i, (_, conf) in enumerate(p):
            j_best, best = -1, thr
            for j in range(len(g)):
                if used[j] or iou[i, j] < best:
                    continue
                j_best, best = j, iou[i, j]
            scores.append(conf)
            if j_best >= 0:
                used[j_best] = True
                tps.append(not gd[j_best])
                ign.append(bool(gd[j_best]))
            else:
                tps.append(False)
                ign.append(False)
        matched[img_id] = used
    return np.array(scores), np.array(tps, bool), np.array(ign, bool), matched, n_pos


def average_precision(gts, preds, thr: float) -> float:
    scores, tp, ign, _, n_pos = _match(gts, preds, thr)
    if n_pos == 0:
        return float("nan")
    keep = ~ign
    order = np.argsort(-scores[keep], kind="stable")
    tp = tp[keep][order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    recall = ctp / n_pos
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def recall_by_size(gts, preds, thr: float = 0.5, min_conf: float = 0.0) -> dict:
    preds = {k: [(b, c) for b, c in v if c >= min_conf] for k, v in preds.items()}
    _, _, _, matched, _ = _match(gts, preds, thr)
    out = {}
    for name, (lo, hi) in {"all": (0, np.inf), **SIZE_GROUPS}.items():
        hit = tot = 0
        for img_id, g in gts.items():
            used = matched.get(img_id, np.zeros(len(g), bool))
            for b, u in zip(g, used):
                if b.difficult or not (lo <= b.area < hi):
                    continue
                tot += 1
                hit += int(u)
        out[name] = {"recall": hit / tot if tot else float("nan"), "n_gt": tot}
    return out


def evaluate(gts, preds, min_conf_recall: float = 0.25) -> dict:
    ap = {f"{t:.2f}": average_precision(gts, preds, float(t)) for t in IOU_THRS}
    return {
        "mAP50": ap["0.50"],
        "mAP50_95": float(np.mean(list(ap.values()))),
        "AP_per_iou": ap,
        "recall@0.5": recall_by_size(gts, preds, 0.5, min_conf_recall),
    }
