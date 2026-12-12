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
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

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


if __name__ == "__main__":
    main()
