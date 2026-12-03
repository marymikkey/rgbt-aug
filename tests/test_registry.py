from rgbt_aug.augs import REGISTRY, catalog


def test_registry_has_examples():
    assert {"GaussianNoise", "HorizontalFlip"} <= set(REGISTRY)


def test_every_registered_class_describes_itself():
    for number, cls in catalog():
        d = cls().describe()
        assert d["number"] == number and d["doc"]
