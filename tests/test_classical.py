import pytest

from odm.baselines.classical import run_majority, run_threshold
from odm.render import Sample


def mk(i, label, x):
    return Sample(id=str(i), task="T1_soft_failure", group_id=f"g{i % 7}", state_text="s",
                  question="q", options=("no failure", "failure"), answer_idx=label,
                  meta={"features": {"a": x, "noise": (i * 37) % 11}})


def data(n=200):
    # label 1 iff a > 5; "noise" is unrelated
    rows = [mk(i, int(i % 10 > 5), i % 10) for i in range(n)]
    return {"train": rows[:120], "dev_select": rows[120:160], "dev_calib": rows[160:180],
            "test": rows[180:]}


def test_majority_predicts_train_majority():
    d = data()
    predict, params, _ = run_majority(d)
    p = predict(d["test"])
    assert len(set(p)) == 1
    assert (p[0] >= 0.5) == (params["train_positive_rate"] > 0.5)


def test_majority_tie_predicts_label_zero():
    d = {"train": [mk(0, 0, 1), mk(1, 1, 9)]}
    predict, _, _ = run_majority(d)
    assert predict([mk(2, 0, 0)])[0] < 0.5


def test_threshold_rule_finds_signal_feature():
    d = data()
    predict, params, _ = run_threshold(d)
    assert params["feature"] == "a" and params["direction"] == ">"
    assert 5 <= params["threshold"] < 6
    preds = [int(q >= 0.5) for q in predict(d["test"])]
    assert preds == [s.answer_idx for s in d["test"]]
