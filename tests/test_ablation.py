from maci.ablation import random_head_control


def test_random_control_is_reproducible_and_unique():
    a = random_head_control(3, 4, 5, seed=42, exclude=[(0, 0)])
    b = random_head_control(3, 4, 5, seed=42, exclude=[(0, 0)])
    assert a == b
    assert len(a) == len(set(a)) == 5
    assert (0, 0) not in a
