"""Classical baselines (task 6.1, R4.1-R4.2). Local CPU only, no cloud cost.

Usage:  python -m odm.baselines.classical --out results/baselines/classical.json

Per task, on identical splits:
  majority          most common train label; probability = train class rate
  T1 soft failure:
    threshold_rule  best single-feature threshold: fit on train per feature,
                    feature chosen on dev_select
    xgboost         gradient boosting on the summary features; hyperparameters
                    chosen on dev_select (macro-F1); +platt = logistic
                    calibration fitted on dev_calib
  T4 YANG validity:
    validator       yangson; exact on the validator-labeled slice by
                    construction (labels come from it), reported as an upper
                    reference, not as a competitor (design.md)
    tfidf_logreg    word/char n-gram logistic regression on the rendered text;
                    a shortcut detector: if it scores high, the benchmark has
                    surface cues a model can exploit
Test metrics include bootstrap 95% CIs. Test data is never used for tuning.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path

from odm import metrics as M
from odm.footprint import measure
from odm.render import Sample, render_prompt

SPLITS = ("train", "dev_select", "dev_calib", "test")
BENCH = {"T1_soft_failure": Path("data/benchmarks/t1_softfail"),
         "T4_yang_validity": Path("data/benchmarks/t4_yang")}
SEED = 11


def load(root: Path, split: str):
    p = root / f"{split}.jsonl"
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [Sample.from_json(l) for l in f if l.strip()]


def labels(samples):
    return [s.answer_idx for s in samples]


def evaluate(y, p, y_train, n_boot=1000):
    rep = M.binary_report(y, p, y_train)
    acc = lambda a, b: M.accuracy(a, [1 if q >= 0.5 else 0 for q in b])  # noqa: E731
    f1 = lambda a, b: M.macro_f1(a, [1 if q >= 0.5 else 0 for q in b], labels=[0, 1])  # noqa: E731
    rep["accuracy_ci95"] = M.bootstrap_ci(y, p, acc, n_boot=n_boot, seed=SEED)
    rep["macro_f1_ci95"] = M.bootstrap_ci(y, p, f1, n_boot=n_boot, seed=SEED)
    rep["coverage_accuracy"] = M.coverage_accuracy(y, p)
    return rep


def logit(q, eps=1e-6):
    q = min(1 - eps, max(eps, q))
    return math.log(q / (1 - q))


def platt(dev_p, dev_y):
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit([[logit(q)] for q in dev_p], dev_y)
    return lambda ps: [float(x) for x in lr.predict_proba([[logit(q)] for q in ps])[:, 1]]


# ---- methods ------------------------------------------------------------

def run_majority(data):
    y_tr = labels(data["train"])
    rate = sum(y_tr) / len(y_tr)
    major = 1 if rate > 0.5 else 0  # tie -> label 0, matching metrics.majority_accuracy
    # Constant probability = train rate, nudged below 0.5 on a tie so the
    # predicted label (p >= 0.5 -> 1) agrees with the majority label.
    p_const = rate if major == 1 else min(rate, 0.5 - 1e-9)
    predict = lambda xs: [p_const] * len(xs)  # noqa: E731
    return predict, {"train_positive_rate": rate}, None


def features(samples, keys):
    return [[float(s.meta["features"][k]) for k in keys] for s in samples]


def run_threshold(data):
    keys = sorted(data["train"][0].meta["features"])
    Xtr, ytr = features(data["train"], keys), labels(data["train"])
    Xdv, ydv = features(data["dev_select"], keys), labels(data["dev_select"])
    best = None
    for j, k in enumerate(keys):
        vals = sorted({row[j] for row in Xtr})
        cands = [(a + b) / 2 for a, b in zip(vals, vals[1:])][:: max(1, len(vals) // 200)] or vals
        fit = None
        for t in cands:
            for sign in (1, -1):
                pred = [1 if sign * (row[j] - t) > 0 else 0 for row in Xtr]
                acc = M.accuracy(ytr, pred)
                if fit is None or acc > fit[0]:
                    fit = (acc, t, sign)
        _, t, sign = fit
        dev_f1 = M.macro_f1(ydv, [1 if sign * (row[j] - t) > 0 else 0 for row in Xdv], labels=[0, 1])
        if best is None or dev_f1 > best[0]:
            best = (dev_f1, j, k, t, sign)
    dev_f1, j, k, t, sign = best

    def predict(samples):
        X = features(samples, keys)
        # Hard rule; probability 0.99/0.01 keeps ECE comparable to a confident rule.
        return [0.99 if sign * (row[j] - t) > 0 else 0.01 for row in X]
    return predict, {"feature": k, "threshold": t, "direction": ">" if sign > 0 else "<",
                     "dev_select_macro_f1": dev_f1}, None


def run_xgboost(data):
    from xgboost import XGBClassifier
    keys = sorted(data["train"][0].meta["features"])
    Xtr, ytr = features(data["train"], keys), labels(data["train"])
    Xdv, ydv = features(data["dev_select"], keys), labels(data["dev_select"])
    grid = [(d, n, lr) for d in (2, 4, 6) for n in (100, 300) for lr in (0.05, 0.1)]
    best = None
    for d, n, lr in grid:
        m = XGBClassifier(max_depth=d, n_estimators=n, learning_rate=lr, random_state=SEED,
                          n_jobs=4, eval_metric="logloss", tree_method="hist")
        m.fit(Xtr, ytr)
        f1 = M.macro_f1(ydv, [int(x) for x in m.predict(Xdv)], labels=[0, 1])
        key = (f1, -d, -n)  # ties -> simpler model
        if best is None or key > best[0]:
            best = (key, m, {"max_depth": d, "n_estimators": n, "learning_rate": lr,
                             "dev_select_macro_f1": f1})
    _, model, params = best
    predict = lambda samples: [float(x) for x in model.predict_proba(features(samples, keys))[:, 1]]  # noqa: E731
    importances = sorted(zip(keys, model.feature_importances_.tolist()), key=lambda x: -x[1])[:8]
    params["top_features"] = importances
    return predict, params, model


def run_tfidf(data):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    text = lambda samples: [render_prompt(s) for s in samples]  # noqa: E731
    ytr, ydv = labels(data["train"]), labels(data["dev_select"])
    best = None
    for C in (0.1, 1.0, 10.0):
        pipe = Pipeline([
            ("feats", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                                         token_pattern=r"[A-Za-z0-9_\-:\.\"]+")),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                         max_features=50000)),
            ])),
            ("lr", LogisticRegression(C=C, max_iter=2000)),
        ])
        pipe.fit(text(data["train"]), ytr)
        f1 = M.macro_f1(ydv, [int(x) for x in pipe.predict(text(data["dev_select"]))], labels=[0, 1])
        if best is None or f1 > best[0]:
            best = (f1, pipe, C)
    f1, pipe, C = best
    predict = lambda samples: [float(x) for x in pipe.predict_proba(text(samples))[:, 1]]  # noqa: E731
    # Strongest n-grams in each direction: which surface cues the model relies on.
    names = pipe.named_steps["feats"].get_feature_names_out()
    coef = pipe.named_steps["lr"].coef_[0]
    order = sorted(range(len(coef)), key=lambda i: coef[i])
    cues = {"toward_invalid": [(names[i], round(float(coef[i]), 3)) for i in reversed(order[-25:])],
            "toward_valid": [(names[i], round(float(coef[i]), 3)) for i in order[:25]]}
    return predict, {"C": C, "dev_select_macro_f1": f1, "top_cues": cues}, pipe


def breakdown(samples, probs, key):
    """Accuracy per group (e.g. violated constraint or failure type)."""
    groups = {}
    for s, q in zip(samples, probs):
        g = groups.setdefault(key(s), [0, 0])
        g[0] += int((q >= 0.5) == bool(s.answer_idx))
        g[1] += 1
    return {k: {"n": n, "accuracy": round(c / n, 4)} for k, (c, n) in sorted(groups.items())}


BREAKDOWN_KEYS = {
    "T4_yang_validity": {
        "by_constraint": lambda s: s.meta["violated_constraint"],
        "by_operator": lambda s: "+".join(s.meta["operators"]),
        "by_family": lambda s: s.group_id,
    },
    "T1_soft_failure": {"by_failure_type": lambda s: s.meta["failure_type"]},
}


METHODS = {
    "T1_soft_failure": {"majority": run_majority, "threshold_rule": run_threshold, "xgboost": run_xgboost},
    "T4_yang_validity": {"majority": run_majority, "tfidf_logreg": run_tfidf},
}
CALIBRATE = {"xgboost", "tfidf_logreg"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/baselines/classical.json")
    a = ap.parse_args(argv)
    results = {"seed": SEED, "hardware": "local CPU (development laptop)", "tasks": {}}
    for task, root in BENCH.items():
        fold_dirs = sorted(root.glob("fold_*"))
        if not fold_dirs:
            results["tasks"][task] = run_task(task, root, results["hardware"])
            continue
        per_fold = [run_task(task, d, results["hardware"], footprint=(i == 0))
                    for i, d in enumerate(fold_dirs)]
        agg = {}
        for method in per_fold[0]:
            entry = {"folds": per_fold_summary(per_fold, method)}
            if "reference_only" in per_fold[0][method]:
                entry.update(reference_only=True, note=per_fold[0][method]["note"],
                             test={"accuracy": 1.0, "macro_f1": 1.0})
            else:
                entry["test"] = {m: M.mean_ci95([f[method]["test"][m] for f in per_fold])
                                 for m in ("accuracy", "macro_f1", "baseline_adjusted", "ece")}
                aurocs = [f[method]["test"].get("auroc") for f in per_fold]
                if all(x is not None for x in aurocs):
                    entry["test"]["auroc"] = M.mean_ci95(aurocs)
                if all("robustness_test" in f[method] for f in per_fold):
                    entry["robustness_test"] = {m: M.mean_ci95([f[method]["robustness_test"][m] for f in per_fold])
                                                for m in ("accuracy", "macro_f1")}
                entry["footprint"] = per_fold[0][method].get("footprint")
            agg[method] = entry
        results["tasks"][task] = {"protocol": f"{len(fold_dirs)}-fold grouped CV by module family",
                                  "methods": agg, "per_fold": per_fold}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    summary = {}
    for t, r in results["tasks"].items():
        methods = r.get("methods", r)
        summary[t] = {}
        for m, v in methods.items():
            acc = v["test"]["accuracy"]
            summary[t][m] = round(acc["mean"], 4) if isinstance(acc, dict) else round(acc, 4)
    print(json.dumps(summary, indent=1))


def per_fold_summary(per_fold, method):
    out = []
    for i, f in enumerate(per_fold):
        t = f[method]["test"]
        out.append({"fold": i, "accuracy": t.get("accuracy"), "macro_f1": t.get("macro_f1"),
                    "n": t.get("n")})
    return out


def run_task(task, root, hardware, footprint=True):
    if True:
        data = {s: load(root, s) for s in SPLITS}
        extra = {"robustness_test": load(root, "robustness_test")}
        y_train = labels(data["train"])
        tres = {}
        for name, fn in METHODS[task].items():
            t0 = time.time()
            predict, params, model = fn(data)
            fit_s = time.time() - t0
            variants = {name: predict}
            if name in CALIBRATE:
                variants[name + "+platt"] = (lambda pr, cal: (lambda xs: cal(pr(xs))))(
                    predict, platt(predict(data["dev_calib"]), labels(data["dev_calib"])))
            for vname, pr in variants.items():
                entry = {"params": params, "fit_seconds": round(fit_s, 2)}
                entry["dev_select"] = M.binary_report(labels(data["dev_select"]), pr(data["dev_select"]), y_train)
                entry["dev_calib"] = M.binary_report(labels(data["dev_calib"]), pr(data["dev_calib"]), y_train)
                test_p = pr(data["test"])
                entry["test"] = evaluate(labels(data["test"]), test_p, y_train)
                entry["test_breakdown"] = {k: breakdown(data["test"], test_p, f)
                                           for k, f in BREAKDOWN_KEYS[task].items()}
                for ename, samples in extra.items():
                    if samples:
                        entry[ename] = M.binary_report(labels(samples), pr(samples), y_train)
                if footprint:
                    fp = measure(pr, data["test"], method=vname, task=task, hardware=hardware,
                                 batch_size=64, n_batches=20, warmup_batches=3)
                    entry["footprint"] = fp.to_dict()
                    entry["footprint"]["model_size_mb"] = (len(pickle.dumps(model)) / 1e6) if model is not None else 0.0
                tres[vname] = entry
        if task == "T4_yang_validity":
            tres["validator"] = {
                "reference_only": True,
                "note": "Labels are produced by yangson, so the validator is exact on this "
                        "validator-labeled test set by construction. Upper reference only.",
                "test": {"accuracy": 1.0, "macro_f1": 1.0},
            }
        return tres


if __name__ == "__main__":
    main()
