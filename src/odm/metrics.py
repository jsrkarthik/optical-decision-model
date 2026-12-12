"""Evaluation metrics (task 5.1, R6.1, R6.4, R6.8). Pure Python, no numpy needed.

Binary convention: y in {0, 1}; p = predicted probability of class 1.
Multiclass helpers take integer labels and predicted labels.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Sequence


def _check(y, other):
    if len(y) != len(other):
        raise ValueError(f"length mismatch: {len(y)} vs {len(other)}")
    if not y:
        raise ValueError("empty input")


def accuracy(y: Sequence[int], yhat: Sequence[int]) -> float:
    _check(y, yhat)
    return sum(a == b for a, b in zip(y, yhat)) / len(y)


def macro_f1(y: Sequence[int], yhat: Sequence[int], labels: Sequence[int] | None = None) -> float:
    """Mean F1 over labels. A label with no true and no predicted samples is skipped;
    a label present in only one of them scores F1 = 0."""
    _check(y, yhat)
    labels = sorted(set(y) | set(yhat)) if labels is None else list(labels)
    scores = []
    for c in labels:
        tp = sum(a == c and b == c for a, b in zip(y, yhat))
        fp = sum(a != c and b == c for a, b in zip(y, yhat))
        fn = sum(a == c and b != c for a, b in zip(y, yhat))
        if tp + fp + fn == 0:
            continue
        scores.append(2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores) if scores else 0.0


def majority_accuracy(y_train: Sequence[int], y_test: Sequence[int]) -> float:
    """Accuracy of always predicting the most common TRAIN label on the test set.
    Ties go to the smallest label, so the result is deterministic."""
    if not y_train or not y_test:
        raise ValueError("empty input")
    counts = {}
    for v in y_train:
        counts[v] = counts.get(v, 0) + 1
    major = min(counts, key=lambda k: (-counts[k], k))
    return sum(v == major for v in y_test) / len(y_test)


def baseline_adjusted(acc: float, majority_acc: float) -> float:
    """(acc - majority) / (1 - majority), clipped to [0, 1] (R6.1)."""
    if majority_acc >= 1.0:
        return 0.0
    return min(1.0, max(0.0, (acc - majority_acc) / (1.0 - majority_acc)))


def auroc(y: Sequence[int], p: Sequence[float]) -> float:
    """Area under the ROC curve via the rank statistic; ties count one half."""
    _check(y, p)
    pos = [s for s, t in zip(p, y) if t == 1]
    neg = [s for s, t in zip(p, y) if t == 0]
    if not pos or not neg:
        raise ValueError("AUROC needs both classes")
    order = sorted(range(len(p)), key=lambda i: p[i])
    ranks = [0.0] * len(p)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1  # 1-based average rank for ties
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_pos = sum(r for r, t in zip(ranks, y) if t == 1)
    n1, n0 = len(pos), len(neg)
    return (rank_pos - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece(y: Sequence[int], p: Sequence[float], n_bins: int = 10) -> float:
    """Expected calibration error of the predicted class (top-label ECE).

    Confidence = max(p, 1 - p); correct = predicted class equals y.
    Equal-width bins on [0.5, 1]; bin k covers (lo, hi], first bin includes 0.5.
    """
    _check(y, p)
    lo_all, width = 0.5, 0.5 / n_bins
    bins = [[0, 0.0, 0.0] for _ in range(n_bins)]  # count, sum_conf, sum_correct
    for t, q in zip(y, p):
        if not 0.0 <= q <= 1.0:
            raise ValueError(f"probability out of range: {q}")
        pred = 1 if q >= 0.5 else 0
        conf = q if pred == 1 else 1 - q
        k = min(n_bins - 1, max(0, math.ceil((conf - lo_all) / width) - 1))
        b = bins[k]
        b[0] += 1
        b[1] += conf
        b[2] += 1.0 if pred == t else 0.0
    n = len(y)
    return sum(abs(b[1] - b[2]) / n for b in bins if b[0])


def reliability_bins(y, p, n_bins: int = 10) -> list[dict]:
    """Per-bin counts for the reliability diagram (same binning as ece)."""
    _check(y, p)
    width = 0.5 / n_bins
    out = [{"lo": 0.5 + i * width, "hi": 0.5 + (i + 1) * width, "n": 0, "conf": 0.0, "acc": 0.0}
           for i in range(n_bins)]
    for t, q in zip(y, p):
        pred = 1 if q >= 0.5 else 0
        conf = q if pred == 1 else 1 - q
        k = min(n_bins - 1, max(0, math.ceil((conf - 0.5) / width) - 1))
        out[k]["n"] += 1
        out[k]["conf"] += conf
        out[k]["acc"] += 1.0 if pred == t else 0.0
    for b in out:
        if b["n"]:
            b["conf"] /= b["n"]
            b["acc"] /= b["n"]
    return out


def coverage_accuracy(y: Sequence[int], p: Sequence[float],
                      coverages: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """Accuracy on the most confident fraction of samples, for each coverage level.

    Ties in confidence are broken by input order, so results are deterministic.
    """
    _check(y, p)
    conf = [max(q, 1 - q) for q in p]
    order = sorted(range(len(y)), key=lambda i: (-conf[i], i))
    out = []
    for c in coverages:
        if not 0 < c <= 1:
            raise ValueError(f"coverage must be in (0, 1]: {c}")
        k = max(1, round(c * len(y)))
        idx = order[:k]
        acc = sum((1 if p[i] >= 0.5 else 0) == y[i] for i in idx) / k
        out.append({"coverage": c, "n": k, "accuracy": acc})
    return out


def binary_report(y, p, y_train) -> dict:
    yhat = [1 if q >= 0.5 else 0 for q in p]
    acc = accuracy(y, yhat)
    maj = majority_accuracy(y_train, y)
    rep = {"n": len(y), "accuracy": acc, "macro_f1": macro_f1(y, yhat, labels=[0, 1]),
           "majority_accuracy": maj, "baseline_adjusted": baseline_adjusted(acc, maj),
           "ece": ece(y, p)}
    try:
        rep["auroc"] = auroc(y, p)
    except ValueError:
        rep["auroc"] = None
    return rep


# ---- across seeds --------------------------------------------------------

_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def t_critical_95(df: int) -> float:
    if df < 1:
        raise ValueError("need at least 2 values for a CI")
    if df in _T95:
        return _T95[df]
    keys = sorted(_T95)
    return _T95[max(k for k in keys if k <= df)] if df < 30 else 1.96 + 2.4 / df


def mean_ci95(values: Sequence[float]) -> dict:
    """Mean and two-sided 95% t-interval across seeds (R6.8)."""
    n = len(values)
    if n == 0:
        raise ValueError("empty input")
    m = sum(values) / n
    if n == 1:
        return {"mean": m, "ci_low": None, "ci_high": None, "n": 1}
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))
    h = t_critical_95(n - 1) * sd / math.sqrt(n)
    return {"mean": m, "ci_low": m - h, "ci_high": m + h, "n": n}


def bootstrap_ci(y, p, metric: Callable, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI over test samples (for single-run baselines)."""
    rng = random.Random(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        try:
            vals.append(metric([y[i] for i in idx], [p[i] for i in idx]))
        except ValueError:
            continue
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return {"ci_low": lo, "ci_high": hi, "n_boot": len(vals)}
