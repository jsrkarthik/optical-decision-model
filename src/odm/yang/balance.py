"""Balance the raw YANG benchmark and re-split it by module family (task 3.3).

Usage:
  python -m odm.yang.balance --src data/benchmarks/t4_yang_full --out data/benchmarks/t4_yang

Only removes samples; labels are never changed. Per module family:
  1. type-mismatch invalids are capped at `tm_share` of that family's invalids,
     so the invalid class is not dominated by the easiest error type;
  2. valid samples are downsampled to the number of invalid samples (50/50);
  3. the family is capped at `family_cap` samples (half per class), so no
     family dominates whichever split it lands in.
Selection inside each step is round-robin over constraint (invalid) or
operator (valid) in a seeded hash order, so it is deterministic and keeps the
mix of error types. The full, unbalanced set stays in --src.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from odm.render import Sample
from odm.split import assert_disjoint, split_samples, split_stats

SPLITS = ("train", "dev_select", "dev_calib", "test")
OPTIONS = ("valid", "invalid")


def _order(items, seed):
    return sorted(items, key=lambda s: hashlib.sha256(f"{seed}:{s.id}".encode()).hexdigest())


def round_robin(items, key, n, seed):
    """Pick n items, cycling over key groups so each group is represented."""
    groups = defaultdict(list)
    for s in _order(items, seed):
        groups[key(s)].append(s)
    names = sorted(groups)
    out, i = [], 0
    while len(out) < n and any(groups.values()):
        g = groups[names[i % len(names)]]
        if g:
            out.append(g.pop(0))
        i += 1
    return out


def constraint(s):
    return s.meta["violated_constraint"]


def operator_key(s):
    return "+".join(s.meta["operators"])


def balance_family(samples, seed, tm_share=0.25, family_cap=300, tm_floor=5):
    valid = [s for s in samples if s.answer_idx == 0]
    inv = [s for s in samples if s.answer_idx == 1]
    tm = [s for s in inv if constraint(s) == "type_mismatch"]
    other = [s for s in inv if constraint(s) != "type_mismatch"]
    # tm / (tm + other) <= tm_share  =>  tm <= other * share / (1 - share)
    tm_keep = min(len(tm), max(tm_floor, int(len(other) * tm_share / (1 - tm_share))))
    inv = other + _order(tm, seed)[:tm_keep]
    per_class = min(len(inv), len(valid), family_cap // 2)
    return (round_robin(inv, constraint, per_class, seed)
            + round_robin(valid, operator_key, per_class, seed))


def load(src: Path):
    out = []
    for name in SPLITS:
        with (src / f"{name}.jsonl").open(encoding="utf-8") as f:
            out += [Sample.from_json(line) for line in f if line.strip()]
    return out


def write_jsonl(path: Path, samples):
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.to_json() + "\n")


def counts(items, key):
    return dict(sorted(Counter(key(s) for s in items).items()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/benchmarks/t4_yang_full")
    ap.add_argument("--out", default="data/benchmarks/t4_yang")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--tm-share", type=float, default=0.25)
    ap.add_argument("--family-cap", type=int, default=300)
    ap.add_argument("--folds", type=int, default=5, help="grouped k-fold by family; 0 = single split")
    ap.add_argument("--stage", default="data/interim/yang_stage")
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.folds:
        return main_kfold(a, src, out)

    raw = load(src)
    by_family = defaultdict(list)
    for s in raw:
        by_family[s.group_id].append(s)
    kept = []
    for fam in sorted(by_family):
        kept += balance_family(by_family[fam], a.seed, a.tm_share, a.family_cap)
    families = {s.group_id for s in kept}
    if len(families) < 4:
        raise SystemExit(f"only {len(families)} families left after balancing")

    splits = split_samples(kept, seed=a.seed)
    assert_disjoint(splits)
    for name, items in splits.items():
        write_jsonl(out / f"{name}.jsonl", items)

    # Robustness slice: injected variants whose original is in the new test split.
    test_ids = {s.id for s in splits["test"]}
    rob = []
    rob_path = src / "robustness_test.jsonl"
    if rob_path.exists():
        with rob_path.open(encoding="utf-8") as f:
            rob = [x for x in (Sample.from_json(l) for l in f if l.strip())
                   if x.meta.get("original_id") in test_ids]
    write_jsonl(out / "robustness_test.jsonl", rob)
    tmpl = src / "hand_labeled_TEMPLATE.json"
    if tmpl.exists():
        (out / "hand_labeled_TEMPLATE.json").write_text(tmpl.read_text(encoding="utf-8"), encoding="utf-8")

    report = {
        "source": str(src), "seed": a.seed, "tm_share": a.tm_share, "family_cap": a.family_cap,
        "raw_samples": len(raw), "kept_samples": len(kept),
        "raw_per_family": counts(raw, lambda s: s.group_id),
        "kept_per_family": counts(kept, lambda s: s.group_id),
        "splits": split_stats(splits),
        "families_per_split": {k: sorted({s.group_id for s in v}) for k, v in splits.items()},
        "class_balance": {k: counts(v, lambda s: OPTIONS[s.answer_idx]) for k, v in splits.items()},
        "per_constraint": {k: counts(v, constraint) for k, v in splits.items()},
        "per_operator": {k: counts(v, operator_key) for k, v in splits.items()},
        "robustness_test": {"samples": len(rob),
                            "class_balance": counts(rob, lambda s: OPTIONS[s.answer_idx])},
    }
    (out / "stats.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"kept": len(kept), "splits": report["class_balance"],
                      "robustness_test": len(rob)}, indent=1))


def balanced(raw, seed, tm_share, family_cap):
    by_family = defaultdict(list)
    for s in raw:
        by_family[s.group_id].append(s)
    kept = []
    for fam in sorted(by_family):
        kept += balance_family(by_family[fam], seed, tm_share, family_cap)
    return kept


def main_kfold(a, src: Path, out: Path):
    """Grouped k-fold by module family: out/fold_<i>/{train,dev_select,dev_calib,test,robustness_test}.jsonl."""
    import random
    import shutil

    from odm.split import kfold_splits

    from .benchmark import SOURCES
    from .library import load_data_model
    from .robustness import inject

    raw = load(src)
    kept = balanced(raw, a.seed, a.tm_share, a.family_cap)
    if len({s.group_id for s in kept}) < a.folds:
        raise SystemExit(f"fewer families than folds ({a.folds})")
    for old in out.glob("*.jsonl"):  # remove a previous single-split layout
        old.unlink()
    folds = kfold_splits(kept, k=a.folds, seed=a.seed)
    dms = {name: load_data_model(dirs, f"{a.stage}/{name}")[0] for name, dirs in SOURCES.items()}

    report = {"source": str(src), "seed": a.seed, "tm_share": a.tm_share, "family_cap": a.family_cap,
              "folds": a.folds, "raw_samples": len(raw), "kept_samples": len(kept),
              "kept_per_family": counts(kept, lambda s: s.group_id), "per_fold": []}
    test_seen = Counter()
    for i, splits in enumerate(folds):
        d = out / f"fold_{i}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for name, items in splits.items():
            write_jsonl(d / f"{name}.jsonl", items)
        rng = random.Random(f"{a.seed}:rob:{i}")
        rob = [x for x in (inject(dms[s.meta["source"]], s, rng) for s in splits["test"]) if x is not None]
        write_jsonl(d / "robustness_test.jsonl", rob)
        test_seen.update(s.id for s in splits["test"])
        report["per_fold"].append({
            "fold": i, "splits": split_stats(splits),
            "families": {k: sorted({s.group_id for s in v}) for k, v in splits.items()},
            "test_per_constraint": counts(splits["test"], constraint),
            "robustness_test": {"samples": len(rob),
                                "class_balance": counts(rob, lambda s: OPTIONS[s.answer_idx])},
        })
    # every sample is in exactly one test fold
    assert set(test_seen) == {s.id for s in kept} and max(test_seen.values()) == 1
    report["per_constraint_all"] = counts(kept, constraint)
    report["per_operator_all"] = counts(kept, operator_key)
    (out / "stats.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    tmpl = src / "hand_labeled_TEMPLATE.json"
    if tmpl.exists():
        (out / "hand_labeled_TEMPLATE.json").write_text(tmpl.read_text(encoding="utf-8"), encoding="utf-8")
    print(json.dumps({"kept": len(kept), "folds": [
        {"test": f["splits"]["test"]["samples"], "test_families": len(f["families"]["test"]),
         "dev_select_families": len(f["families"]["dev_select"]),
         "robustness": f["robustness_test"]["samples"]} for f in report["per_fold"]]}, indent=1))


if __name__ == "__main__":
    main()
