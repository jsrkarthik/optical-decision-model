import pytest

from odm.render import Sample
from odm.split import LeakageError, assert_disjoint, assign_groups, split_samples, split_stats


def samples(n_groups=20, per_group=5):
    return [Sample(id=f"g{g}_{i}", task="T4_yang_validity", group_id=f"g{g}", state_text="s",
                   question="q", options=("valid", "invalid"), answer_idx=i % 2)
            for g in range(n_groups) for i in range(per_group)]


def test_groups_never_cross_splits():
    splits = split_samples(samples())
    owner = {}
    for name, items in splits.items():
        for s in items:
            assert owner.setdefault(s.group_id, name) == name
    assert sum(len(v) for v in splits.values()) == 100


def test_every_split_nonempty_and_close_to_target():
    splits = split_samples(samples(n_groups=50))
    sizes = {k: len(v) for k, v in splits.items()}
    assert all(sizes.values())
    assert abs(sizes["test"] - 50) <= 10


def test_deterministic_per_seed_and_seed_changes_split():
    a = assign_groups({f"g{i}": 1 for i in range(30)}, seed=1)
    assert a == assign_groups({f"g{i}": 1 for i in range(30)}, seed=1)
    assert a != assign_groups({f"g{i}": 1 for i in range(30)}, seed=2)


def test_leak_detected():
    s = samples(2, 1)
    with pytest.raises(LeakageError):
        assert_disjoint({"train": [s[0]], "test": [s[0]]})


def test_too_few_groups():
    with pytest.raises(ValueError):
        split_samples(samples(n_groups=3))


def test_stats():
    st = split_stats(split_samples(samples()))
    assert sum(v["samples"] for v in st.values()) == 100
