"""Table of all algorithms from describe(): docs/algorithms.md and docs/algorithms.json.

    python -m scripts.describe
"""

import json
from pathlib import Path

from rgbt_aug.augs import catalog


def fmt(v):
    if isinstance(v, list):
        return " / ".join(map(str, v)) if any(isinstance(x, str) for x in v) else f"{v[0]}..{v[1]}"
    return str(v)


def main():
    out = Path("docs")
    out.mkdir(exist_ok=True)
    rows = []
    for n, cls in catalog():
        rows.append(cls().describe())
    (out / "algorithms.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["| # | Class | Modalities | Moves boxes | Parameters | Description |",
             "|---|---|---|---|---|---|"]
    for d in rows:
        params = ", ".join(f"{k}: {fmt(v)}" for k, v in d["params"].items() if v is not None) or "-"
        lines.append(f"| {d['number']} | {d['class']} | {', '.join(d['modalities'])} | "
                     f"{'yes' if d['affects_boxes'] else 'no'} | {params} | {d['doc']} |")
    (out / "algorithms.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} algorithms -> docs/algorithms.md")


if __name__ == "__main__":
    main()
