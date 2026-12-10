"""Collect results/*.json and the drop rates into results/summary.md.

    python -m scripts.summary
"""

import json
from pathlib import Path

MODES = ["none", "geometry", "full"]


def main():
    res = Path("results")
    lines = ["| Mode | Modality | mAP@0.5 | mAP@0.5:0.95 | Recall | Recall S | Recall M | Recall L |",
             "|---|---|---|---|---|---|---|---|"]
    for path in sorted(res.glob("*_*.json")):
        mode, _, modality = path.stem.partition("_")
        if mode not in MODES:
            continue
        m = json.loads(path.read_text())
        r = m["recall@0.5"]
        lines.append(f"| {mode} | {modality} | {m['mAP50']:.4f} | {m['mAP50_95']:.4f} | "
                     f"{r['all']['recall']:.4f} | {r['small']['recall']:.4f} | "
                     f"{r['medium']['recall']:.4f} | {r['large']['recall']:.4f} |")

    lines += ["", "| Augmented set | Samples | Boxes kept | Boxes dropped | Drop rate |", "|---|---|---|---|---|"]
    for name in ("aug_geometry", "aug_full"):
        p = Path("out") / name / "stats.json"
        if p.exists():
            s = json.loads(p.read_text())
            lines.append(f"| {name} | {s['samples']} | {s['boxes_kept']} | {s['boxes_dropped']} | "
                         f"{s['drop_rate']:.4f} |")

    check = res / "export_check.json"
    if check.exists():
        c = json.loads(check.read_text())
        lines += ["", "Export check:"]
        for k in ("llvip", "aug"):
            if k in c:
                lines.append(f"- {k}: {c[k]['boxes']} boxes, max error {c[k]['max_err_px']:.2e} px")
        if "metrics" in c:
            d = c["metrics"]["rel_diff"]
            lines.append(f"- metric difference after export: mAP50 {d['mAP50']:.2e}, "
                         f"mAP50-95 {d['mAP50_95']:.2e}")

    res.mkdir(exist_ok=True)
    (res / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
