from collections import Counter

from odm.render import Sample
from odm.yang.balance import balance_family, round_robin


def mk(i, fam, label, constraint, op):
    return Sample(id=f"{fam}-{i}", task="T4_yang_validity", group_id=fam, state_text="s",
                  question="q", options=("valid", "invalid"), answer_idx=label,
                  meta={"violated_constraint": constraint, "operators": [op]})


def family(n_valid=400, n_tm=300, n_enum=40, n_mand=20, fam="f"):
    out, i = [], 0
    for _ in range(n_valid):
        out.append(mk(i, fam, 0, "none", "benign_set")); i += 1
    for _ in range(n_tm):
        out.append(mk(i, fam, 1, "type_mismatch", "type_mismatch")); i += 1
    for _ in range(n_enum):
        out.append(mk(i, fam, 1, "enum", "enum")); i += 1
    for _ in range(n_mand):
        out.append(mk(i, fam, 1, "mandatory", "mandatory_missing")); i += 1
    return out


def test_classes_balanced_and_capped():
    kept = balance_family(family(), seed=1, family_cap=60)
    c = Counter(s.answer_idx for s in kept)
    assert c[0] == c[1] == 30


def test_type_mismatch_share_capped():
    kept = balance_family(family(), seed=1, family_cap=10_000)
    inv = [s for s in kept if s.answer_idx == 1]
    tm = sum(s.meta["violated_constraint"] == "type_mismatch" for s in inv)
    assert tm / len(inv) <= 0.25 + 1e-9
    assert len(inv) == 60 + 20  # 60 other + 20 type_mismatch


def test_round_robin_keeps_every_constraint():
    kept = balance_family(family(), seed=1, family_cap=12)
    assert {s.meta["violated_constraint"] for s in kept if s.answer_idx == 1} == {
        "type_mismatch", "enum", "mandatory"}


def test_deterministic_and_no_duplicates():
    a = balance_family(family(), seed=3, family_cap=100)
    b = balance_family(family(), seed=3, family_cap=100)
    assert [s.id for s in a] == [s.id for s in b]
    assert len({s.id for s in a}) == len(a)


def test_only_removes_never_relabels():
    src = {s.id: s.answer_idx for s in family()}
    for s in balance_family(family(), seed=2):
        assert src[s.id] == s.answer_idx


def test_round_robin_handles_small_groups():
    items = [mk(0, "f", 1, "a", "x"), mk(1, "f", 1, "b", "x"), mk(2, "f", 1, "b", "x")]
    assert len(round_robin(items, lambda s: s.meta["violated_constraint"], 5, 0)) == 3
