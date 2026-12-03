from .geometry import HorizontalFlip
from .noise import GaussianNoise

REGISTRY = {cls.__name__: cls for cls in (GaussianNoise, HorizontalFlip)}
