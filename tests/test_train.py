from types import SimpleNamespace

import yaml

from scripts.train import NO_AUG, disable_albumentations, write_data_yaml


def test_data_yaml_rgb(tmp_path):
    cfg = yaml.safe_load(write_data_yaml(tmp_path / "data", "rgb", tmp_path / "rgb.yaml").read_text())
    assert cfg["train"] == "visible/train_split" and cfg["test"] == "visible/test"
    assert cfg["nc"] == 1 and "pairs_rgb_ir" not in cfg


def test_data_yaml_ir_and_rgbt(tmp_path):
    ir = yaml.safe_load(write_data_yaml(tmp_path, "ir", tmp_path / "ir.yaml").read_text())
    assert ir["val"] == "infrared/val_split"
    rgbt = yaml.safe_load(write_data_yaml(tmp_path, "rgbt", tmp_path / "rgbt.yaml").read_text())
    assert rgbt["ch"] == 4 and rgbt["pairs_rgb_ir"] == ["visible", "infrared"]


def test_builtin_augmentations_off():
    for key in ("mosaic", "fliplr", "flipud", "hsv_h", "hsv_s", "hsv_v",
                "degrees", "translate", "scale", "shear", "mixup"):
        assert NO_AUG[key] == 0


def test_disable_albumentations():
    class Albumentations:
        def __call__(self, labels):
            labels["img"] = "changed"
            return labels

    class Albumentations4C(Albumentations):
        pass

    module = SimpleNamespace(Albumentations=Albumentations, Albumentations4C=Albumentations4C)
    assert disable_albumentations(module) == ["Albumentations", "Albumentations4C"]
    for cls in (Albumentations, Albumentations4C):
        labels = {"img": "original"}
        assert cls()(labels) == {"img": "original"}


def test_disable_albumentations_stock_ultralytics():
    module = SimpleNamespace(Albumentations=type("Albumentations", (), {}))
    assert disable_albumentations(module) == ["Albumentations"]
