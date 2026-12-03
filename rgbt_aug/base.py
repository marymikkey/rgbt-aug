from __future__ import annotations

from typing import Any

import numpy as np

from .types import Sample

REGISTRY: dict[str, type] = {}


class Augmentation:
    """Base class.

    Subclasses with NUMBER set are added to REGISTRY on import.

    PARAMS: name -> (low, high) sampled uniformly (ints if both ends are ints),
    a list of choices, or a fixed value.

    KIND:
      "photometric" - apply_image() is called for each modality in MODALITIES,
                      parameters are sampled separately for each one;
      "pair"        - apply_pair() gets both images, one set of parameters
                      (geometry, patch blending, cross-modal transforms).
    """

    PARAMS: dict[str, Any] = {}
    NUMBER = None  # number of the algorithm in the assignment
    KIND = "photometric"
    MODALITIES = ("rgb", "ir")
    AFFECTS_BOXES = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.NUMBER is not None:
            REGISTRY[cls.__name__] = cls

    def __init__(self, p: float = 1.0, modalities=None, **params):
        self.p = p
        self.modalities = tuple(modalities) if modalities else self.MODALITIES
        unknown = set(params) - set(self.PARAMS)
        if unknown:
            raise ValueError(f"{type(self).__name__}: unknown params {sorted(unknown)}")
        self.ranges = {**self.PARAMS, **params}

    def sample_value(self, rng: np.random.Generator, spec):
        if isinstance(spec, list):
            return spec[int(rng.integers(len(spec)))]
        if isinstance(spec, tuple) and len(spec) == 2:
            lo, hi = spec
            if isinstance(lo, int) and isinstance(hi, int) and not isinstance(lo, bool):
                return int(rng.integers(lo, hi + 1))
            return float(rng.uniform(lo, hi))
        return spec

    def sample_params(self, rng: np.random.Generator) -> dict:
        return {k: self.sample_value(rng, v) for k, v in self.ranges.items()}

    def apply_image(self, img, params, rng, modality):
        raise NotImplementedError

    def apply_pair(self, sample: Sample, params: dict, rng) -> Sample:
        raise NotImplementedError

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        if rng.random() >= self.p:
            return sample
        record = {"name": type(self).__name__, "kind": self.KIND, "applied_to": {}}
        if self.KIND == "pair":
            params = self.sample_params(rng)
            sample = self.apply_pair(sample, params, rng)
            record["params"] = params
            record["applied_to"] = {m: params for m in self.modalities}
        else:
            for m in self.modalities:
                params = self.sample_params(rng)
                sample.set_image(m, self.apply_image(sample.image(m), params, rng, m))
                record["applied_to"][m] = params
        sample.history.append(record)
        return sample

    def describe(self) -> dict:
        doc = (type(self).__doc__ or "").strip()
        return {
            "class": type(self).__name__,
            "number": self.NUMBER,
            "kind": self.KIND,
            "params": {k: list(v) if isinstance(v, tuple) else v for k, v in self.ranges.items()},
            "p": self.p,
            "modalities": list(self.modalities),
            "affects_boxes": self.AFFECTS_BOXES,
            "deterministic_with_seed": True,
            "doc": doc.splitlines()[0] if doc else "",
        }


class Compose:
    def __init__(self, transforms: list[Augmentation], box_filter=None):
        self.transforms = transforms
        self.box_filter = box_filter

    def __call__(self, sample: Sample, seed: int) -> Sample:
        rng = np.random.default_rng(seed)
        out = sample.copy()
        for t in self.transforms:
            out = t(out, rng)
        if self.box_filter is not None:
            out = self.box_filter(out)
        return out

    def describe(self) -> list[dict]:
        return [t.describe() for t in self.transforms]


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)
