"""Manifest: one JSON line per generated sample, enough to regenerate it.

Fields: source pair, output name, seed, pipeline config file, and the list of
applied transforms with the parameters sampled for each modality.
"""

import json
from pathlib import Path


class Manifest:
    def __init__(self, path: Path, pipeline_desc: list, config_name: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = {"type": "pipeline", "config": config_name, "transforms": pipeline_desc}
        self.path.write_text(json.dumps(header, ensure_ascii=False) + "\n", encoding="utf-8")

    def add(self, source_id: str, out_id: str, seed: int, history: list) -> None:
        rec = {"type": "sample", "source": source_id, "out": out_id, "seed": seed,
               "applied": history}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
