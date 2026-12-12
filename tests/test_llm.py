import pytest

from odm.baselines import llm
from odm.render import Sample


def mk(i, label, task="T4_yang_validity", ftype=None):
    return Sample(id=f"s{i}", task=task, group_id=f"g{i % 3}", state_text=f"state {i}",
                  question="Is it valid?", options=("valid", "invalid"), answer_idx=label,
                  meta={"failure_type": ftype} if ftype else {})


@pytest.mark.parametrize("text, expected", [
    ("B 80", (1, 0.80)),
    ("A 95", (0, 0.95)),
    ("A", (0, 1.0)),
    ("Answer: B (confidence 70)", (1, 0.70)),
    ("<think>maybe A</think>\nB 60", (1, 0.60)),
    ("A 30", (0, 0.505)),          # below 50 clamped: stays on the chosen side
    ("B 150", (1, 1.0)),
    ("I cannot tell", None),
    ("", None),
])
def test_parse(text, expected):
    got = llm.parse(text)
    if expected is None:
        assert got is None
    else:
        assert got[0] == expected[0] and got[1] == pytest.approx(expected[1])


def test_prob_b_consistent_with_letter_and_unparsed_is_wrong():
    assert llm.prob_b((1, 0.8), 0) == pytest.approx(0.8)
    assert llm.prob_b((0, 0.8), 1) == pytest.approx(0.2)
    assert llm.prob_b(None, 1) < 0.5 and llm.prob_b(None, 0) >= 0.5


def test_few_shot_balanced_deterministic_and_from_train_only():
    train = [mk(i, i % 2) for i in range(40)]
    a = llm.few_shot(train, 4, "T4_yang_validity", "fold_0")
    assert a == llm.few_shot(train, 4, "T4_yang_validity", "fold_0")
    assert sum(s.answer_idx for s in a) == 4 and len(a) == 8
    assert {s.id for s in a} <= {s.id for s in train}


def test_few_shot_spreads_failure_types():
    train = [mk(i, 0, "T1_soft_failure") for i in range(20)]
    train += [mk(100 + i, 1, "T1_soft_failure", ["ECL", "EDFA", "NLI"][i % 3]) for i in range(30)]
    ex = llm.few_shot(train, 4, "T1_soft_failure", "single")
    types = [s.meta["failure_type"] for s in ex if s.answer_idx == 1]
    assert len(set(types)) == 3


def test_few_shot_needs_both_classes():
    with pytest.raises(ValueError):
        llm.few_shot([mk(i, 0) for i in range(10)], 4, "T4_yang_validity", "fold_0")


def test_prompt_contains_examples_with_answers_and_ends_open():
    train = [mk(i, i % 2) for i in range(20)]
    ex = llm.few_shot(train, 2, "T4_yang_validity", "fold_0")
    p = llm.build_prompt("T4_yang_validity", ex, mk(99, 1))
    import re
    assert len(re.findall(r"^Example \d+:$", p, flags=re.M)) == 4 and "Example reply: B 80" in p
    assert p.rstrip().endswith("Answer:")
    assert "state 99" in p and p.index("state 99") > p.index("Example 4")


def test_cached_parts_join_to_the_full_prompt():
    train = [mk(i, i % 2) for i in range(20)]
    ex = llm.few_shot(train, 2, "T4_yang_validity", "fold_0")
    target = mk(99, 1)
    from odm.render import render_prompt
    assert llm.build_prefix("T4_yang_validity", ex) + "\n" + render_prompt(target) == \
        llm.build_prompt("T4_yang_validity", ex, target)


def test_spend_counts_cache_reads_cheaply(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RUN_DIR", tmp_path)
    cfg = {"models": {"c": {"price_input": 3.0, "price_output": 15.0, "discount": 1.0,
                            "cache_read_factor": 0.1, "cache_write_factor": 1.25}}}
    s = llm.Spend(cfg)
    paid = s.add("c", "standard", 100_000, 0, cache_read=900_000, cache_write=0)
    assert paid == pytest.approx(0.3 + 0.27)
    assert s.data["c"]["standard_usd"] == pytest.approx(3.0)   # uncached Standard equivalent


def test_spend_discount_and_total(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RUN_DIR", tmp_path)
    cfg = {"models": {"m": {"price_input": 3.0, "price_output": 15.0, "discount": 0.5}}}
    s = llm.Spend(cfg)
    assert s.add("m", "batch", 1_000_000, 0) == pytest.approx(1.5)
    assert s.add("m", "standard", 1_000_000, 0) == pytest.approx(3.0)
    assert s.total() == pytest.approx(4.5)
    s.save()
    assert llm.Spend(cfg).total() == pytest.approx(4.5)
