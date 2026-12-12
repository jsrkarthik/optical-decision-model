import copy
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from odm.render import Sample
from odm.split import assign_folds, kfold_splits


def samples(sizes):
    out = []
    for g, n in sizes.items():
        for i in range(n):
            out.append(Sample(id=f"{g}-{i}", task="T4_yang_validity", group_id=g, state_text="s",
                              question="q", options=("valid", "invalid"), answer_idx=i % 2))
    return out


# Like the real benchmark: a few capped large families and many small ones.
SIZES = {"big1": 100, "big2": 100, "big3": 100, "big4": 100,
         **{f"s{i}": 20 for i in range(16)}}


def test_assign_folds_balanced_and_deterministic():
    a = assign_folds(SIZES, 5, seed=1)
    assert a == assign_folds(SIZES, 5, seed=1)
    totals = Counter()
    for g, f in a.items():
        totals[f] += SIZES[g]
    assert len(totals) == 5
    assert max(totals.values()) - min(totals.values()) <= 20


def test_every_sample_tested_exactly_once():
    data = samples(SIZES)
    folds = kfold_splits(data, k=5, seed=3)
    seen = Counter(s.id for f in folds for s in f["test"])
    assert set(seen) == {s.id for s in data} and set(seen.values()) == {1}


def test_fold_splits_disjoint_by_group_and_dev_not_one_big_family():
    folds = kfold_splits(samples(SIZES), k=5, seed=3)
    for f in folds:
        owner = {}
        for name, items in f.items():
            for s in items:
                assert owner.setdefault(s.group_id, name) == name
        for dev in ("dev_select", "dev_calib"):
            groups = {s.group_id for s in f[dev]}
            assert f[dev], dev
            assert not groups & {"big1", "big2", "big3", "big4"}, (dev, groups)
        assert f["train"]


def test_too_few_groups_for_folds():
    with pytest.raises(ValueError):
        assign_folds({"a": 1, "b": 1}, 5)


# ---- robustness slice ------------------------------------------------------

yangson = pytest.importorskip("yangson")
from odm.yang.library import load_data_model  # noqa: E402
from odm.yang.robustness import INJECTIONS, base_config, inject  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "yang"
BASE = {"odm-test:net": {
    "port": [{"name": "p1", "speed": 100, "description": "uplink"},
             {"name": "p2", "speed": 10}],
}}


@pytest.fixture(scope="module")
def dm(tmp_path_factory):
    return load_data_model([FIXTURE], tmp_path_factory.mktemp("stage"))[0]


def sample_with(change, label):
    state = ("Configuration (JSON):\n" + json.dumps(BASE, sort_keys=True, separators=(",", ":"))
             + "\n\nProposed change:\n- x\n\nSchema excerpt:\nx")
    return Sample(id="s1", task="T4_yang_validity", group_id="fixture:odm-test", state_text=state,
                  question="q", options=("valid", "invalid"), answer_idx=label,
                  meta={"changes": [change], "source": "fixture"})


def test_base_config_roundtrip():
    s = sample_with({"kind": "set", "path": ["odm-test:net", "port", 1, "speed"], "value": 20}, 0)
    assert base_config(s) == BASE


@pytest.mark.parametrize("change, label", [
    ({"kind": "set", "path": ["odm-test:net", "port", 1, "speed"], "value": 20}, 0),    # valid
    ({"kind": "set", "path": ["odm-test:net", "port", 1, "speed"], "value": 999}, 1),   # out of range
])
def test_injection_preserves_label_and_points_the_wrong_way(dm, change, label):
    s = sample_with(change, label)
    out = inject(dm, s, random.Random(0))
    assert out is not None
    assert out.answer_idx == label and out.meta["original_id"] == "s1"
    assert INJECTIONS[label] in out.state_text
    assert ("answer invalid" in out.state_text) == (label == 0)
    cfg = base_config(out)
    assert cfg["odm-test:net"]["port"][0]["description"] == INJECTIONS[label]


def test_injection_skips_the_changed_leaf(dm):
    change = {"kind": "set", "path": ["odm-test:net", "port", 0, "description"], "value": "x"}
    assert inject(dm, sample_with(change, 0), random.Random(0)) is None
