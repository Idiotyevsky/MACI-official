import json

from maci.artifacts import HeadScore, HeadSet


def test_signed_selection_and_roundtrip(tmp_path):
    value = HeadSet(
        [
            HeadScore(0, 0, 0.1),
            HeadScore(0, 1, 0.8),
            HeadScore(1, 0, -0.2),
            HeadScore(1, 1, -0.9),
        ],
        "toy",
        "toy/model",
        2,
    )
    driving, resisting = value.select(1, 1)
    assert driving == [(0, 1)]
    assert resisting == [(1, 1)]
    path = tmp_path / "heads.json"
    value.save(path)
    loaded = HeadSet.load(path)
    assert loaded.select(2, 2) == ([(0, 1), (0, 0)], [(1, 1), (1, 0)])
    assert json.loads(path.read_text())["sign_convention"] == "positive=driving, negative=resisting"
