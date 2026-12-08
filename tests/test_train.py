import yaml

from scripts.train import NO_AUG, write_data_yaml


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
