from pathlib import Path

import yaml

from .augs import REGISTRY
from .base import Compose
from .boxes import BoxFilter


def load_classes(path: Path) -> list[str]:
    return list(yaml.safe_load(Path(path).read_text(encoding="utf-8"))["classes"])


def build_pipeline(config_path: Path) -> tuple[Compose, dict]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    transforms = []
    for t in cfg.get("transforms", []):
        t = dict(t)
        cls = REGISTRY[t.pop("name")]
        p = t.pop("p", 1.0)
        mods = t.pop("modalities", None)
        params = {k: tuple(v) if isinstance(v, list) and len(v) == 2
                  and all(isinstance(x, (int, float)) for x in v) else v
                  for k, v in t.items()}
        transforms.append(cls(p=p, modalities=mods, **params))
    return Compose(transforms, box_filter=BoxFilter(**cfg.get("box_filter", {}))), cfg
