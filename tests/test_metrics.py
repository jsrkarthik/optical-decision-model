"""Metric tests against hand-computed values (task 5.1)."""
import math

import pytest

from odm import metrics as M


def test_accuracy():
    assert M.accuracy([0, 1, 1, 0], [0, 1, 0, 0]) == 0.75


def test_macro_f1_hand_computed():
    # class 1: tp=1 fp=0 fn=1 -> F1 = 2/3 ; class 0: tp=2 fp=1 fn=0 -> F1 = 4/5
    y, yhat = [0, 1, 1, 0], [0, 1, 0, 0]
    assert M.macro_f1(y, yhat) == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_macro_f1_missing_predicted_class_scores_zero():
    assert M.macro_f1([0, 1], [0, 0], labels=[0, 1]) == pytest.approx((2 / 3 + 0) / 2)


def test_majority_uses_train_labels():
    assert M.majority_accuracy([1, 1, 0], [0, 0, 1, 1]) == 0.5
    assert M.majority_accuracy([0, 1], [0, 0, 1]) == pytest.approx(2 / 3)  # tie -> label 0


@pytest.mark.parametrize("acc, maj, expected", [
    (0.8, 0.6, 0.5), (0.5, 0.6, 0.0), (1.0, 0.5, 1.0), (0.9, 1.0, 0.0)])
def test_baseline_adjusted(acc, maj, expected):
    assert M.baseline_adjusted(acc, maj) == pytest.approx(expected)


def test_auroc_perfect_random_and_ties():
    assert M.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert M.auroc([0, 1], [0.5, 0.5]) == 0.5
    # pairs (pos, neg): (0.4,0.1)>,(0.4,0.6)<,(0.7,0.1)>,(0.7,0.6)> -> 3/4
    assert M.auroc([0, 1, 0, 1], [0.1, 0.4, 0.6, 0.7]) == 0.75


def test_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        M.auroc([1, 1], [0.2, 0.3])


def test_ece_hand_computed():
    # p=0.9 (pred 1, conf .9) correct; p=0.8 (pred 1, conf .8) wrong;
    # p=0.3 (pred 0, conf .7) correct; p=0.6 (pred 1, conf .6) correct.
    y, p = [1, 0, 0, 1], [0.9, 0.8, 0.3, 0.6]
    # 10 bins of width .05 on [.5, 1]: .9 -> bin (.85,.9], .8 -> (.75,.8], .7 -> (.65,.7], .6 -> (.55,.6]
    expected = (abs(0.9 - 1) + abs(0.8 - 0) + abs(0.7 - 1) + abs(0.6 - 1)) / 4
    assert M.ece(y, p) == pytest.approx(expected)


def test_ece_two_bins_aggregates():
    y, p = [1, 1, 0, 1], [0.6, 0.7, 0.9, 0.95]
    # bins (.5,.75]: confs .6,.7 both correct -> |1.3 - 2| ; (.75,1]: .9 (pred1, y0 wrong), .95 correct
    expected = (abs(1.3 - 2) + abs(1.85 - 1)) / 4
    assert M.ece(y, p, n_bins=2) == pytest.approx(expected)


def test_ece_perfect_calibration_is_zero():
    assert M.ece([1, 1, 1, 1], [1.0, 1.0, 1.0, 1.0]) == 0.0


def test_reliability_bins_match_ece():
    y, p = [1, 1, 0, 1], [0.6, 0.7, 0.9, 0.95]
    bins = M.reliability_bins(y, p, n_bins=2)
    assert [b["n"] for b in bins] == [2, 2]
    recon = sum(b["n"] * abs(b["conf"] - b["acc"]) for b in bins) / 4
    assert recon == pytest.approx(M.ece(y, p, n_bins=2))


def test_coverage_accuracy():
    y = [1, 0, 1, 0]
    p = [0.95, 0.9, 0.6, 0.45]   # confs .95 ok, .9 wrong, .6 ok, .55 ok
    out = {r["coverage"]: r["accuracy"] for r in M.coverage_accuracy(y, p, [0.25, 0.5, 1.0])}
    assert out == {0.25: 1.0, 0.5: 0.5, 1.0: 0.75}


def test_mean_ci95_hand_computed():
    r = M.mean_ci95([0.8, 0.9, 1.0])
    sd = math.sqrt(((0.1) ** 2 + 0 + (0.1) ** 2) / 2)
    h = 4.303 * sd / math.sqrt(3)
    assert r["mean"] == pytest.approx(0.9)
    assert r["ci_low"] == pytest.approx(0.9 - h) and r["ci_high"] == pytest.approx(0.9 + h)


def test_mean_ci95_single_value_has_no_ci():
    assert M.mean_ci95([0.7])["ci_low"] is None


def test_bootstrap_ci_contains_point_estimate():
    y = [0, 1] * 50
    p = [0.2 if t == 0 else 0.8 for t in y]
    p[0] = 0.9  # one error
    ci = M.bootstrap_ci(y, p, lambda a, b: M.accuracy(a, [1 if q >= .5 else 0 for q in b]), n_boot=300)
    assert ci["ci_low"] <= 0.99 <= ci["ci_high"]


def test_binary_report_fields():
    rep = M.binary_report([0, 1, 1, 0], [0.2, 0.7, 0.4, 0.1], y_train=[0, 0, 1])
    assert rep["accuracy"] == 0.75 and rep["majority_accuracy"] == 0.5
    assert rep["baseline_adjusted"] == pytest.approx(0.5)
    assert set(rep) >= {"macro_f1", "auroc", "ece"}


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        M.accuracy([0, 1], [0])
