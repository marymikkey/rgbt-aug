import json

from rgbt_aug.augs import catalog
from scripts import describe


def test_every_algorithm_described(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    describe.main()
    rows = json.loads((tmp_path / "docs" / "algorithms.json").read_text(encoding="utf-8"))
    assert len(rows) == len(catalog()) == 22
    assert sorted({r["number"] for r in rows}) == list(range(1, 17))
    for r in rows:
        assert {"class", "params", "p", "modalities", "affects_boxes",
                "deterministic_with_seed", "doc"} <= set(r)
    table = (tmp_path / "docs" / "algorithms.md").read_text(encoding="utf-8").splitlines()
    assert len(table) == 2 + 22
