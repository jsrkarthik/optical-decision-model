"""Task B fallback (task 4): binarized soft-failure detection from the Mendeley set.

Usage:
  python -m odm.softfail --out data/benchmarks/t1_softfail [--window 30] [--per-class 2]

Data layout (checked while reading, the build fails if it does not hold):
  each file = 756 lightpaths x 4 conditions, one block per (lightpath, condition),
  conditions in order 0 none, 1 ECL, 2 EDFA, 3 NLI; the time stamp restarts at 1
  in every block; LP length is constant within a lightpath. The train and test
  files hold the same lightpaths in the same order.

Samples: one window of `window` consecutive rows, summarized as text with the
versioned summarizer. Label 0 = no failure, 1 = failure (any of ECL/EDFA/NLI).
Per lightpath: `per_class` no-failure windows and `per_class` failure windows,
alternating source files and rotating failure types, so classes are 50/50 and
the three failure types are equally represented.

Groups: LP length in km. Lightpaths sharing a length may share a route, so all
of them go to the same split (stricter than splitting by lightpath).
The authors' own train/test files are merged and re-split by group, because a
within-lightpath split would leak.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from odm.render import Sample
from odm.split import split_samples, split_stats
from odm.summarize import series_stats, summarize_window

COLUMNS = ("time", "length_km", "laser_current_ma", "power_dbm", "osnr_db", "ber_db", "failure")
SERIES = (("laser_current_ma", "mA"), ("power_dbm", "dBm"), ("osnr_db", "dB"), ("ber_db", "dB"))
FAILURE_NAMES = {0: "none", 1: "ECL", 2: "EDFA", 3: "NLI"}
QUESTION = "Is there a soft failure on this lightpath during this window?"
OPTIONS = ("no failure", "failure")
N_CONDITIONS = 4


class LayoutError(ValueError):
    pass


def read_blocks(path: Path):
    """Yield (lightpath_index, condition, length_km, rows) per block.

    rows: list of 4-tuples (current, power, osnr, ber) in time order.
    """
    block, prev_t, b = None, None, -1

    def emit():
        lp, cond = divmod(b, N_CONDITIONS)
        if block["cond"] != cond:
            raise LayoutError(f"{path.name}: block {b} has condition {block['cond']}, expected {cond}")
        return lp, cond, block["length"], block["rows"]

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != len(COLUMNS):
                continue  # header lines
            try:
                t = int(float(parts[0]))
                length = float(parts[1])
                vals = tuple(float(x) for x in parts[2:6])
                cond = int(float(parts[6]))
            except ValueError:
                continue
            if prev_t is None or t != prev_t + 1:
                if block is not None:
                    yield emit()
                if t != 1:
                    raise LayoutError(f"{path.name}: block starts at time {t}, expected 1")
                b += 1
                block = {"cond": cond, "length": length, "rows": []}
            if cond != block["cond"] or length != block["length"]:
                raise LayoutError(f"{path.name}: condition or length changes inside block {b}")
            block["rows"].append(vals)
            prev_t = t
    if block is not None:
        yield emit()


def _h(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def window_start(n_rows: int, window: int, *key) -> int:
    if n_rows < window:
        raise LayoutError(f"block has {n_rows} rows, window needs {window}")
    return _h(*key) % (n_rows - window + 1)


def plan(lp: int, per_class: int):
    """[(file_index, condition)] to sample for one lightpath: no-failure windows
    alternate files; failure windows rotate ECL/EDFA/NLI starting at lp % 3."""
    picks = [(i % 2, 0) for i in range(per_class)]
    picks += [(i % 2, 1 + (lp + i) % 3) for i in range(per_class)]
    return picks


def make_sample(lp, cond, length, rows, start, window, file_tag):
    cols = list(zip(*rows[start:start + window]))
    series = [{"name": name, "values": list(cols[i]), "unit": unit} for i, (name, unit) in enumerate(SERIES)]
    text = (f"Lightpath length: {length:g} km\n"
            f"Telemetry over {window} consecutive time steps:\n" + summarize_window(series))
    feats = {"length_km": length}
    for i, (name, _unit) in enumerate(SERIES):
        st = series_stats(cols[i])
        for k in ("mean", "min", "max", "slope", "delta"):
            feats[f"{name}_{k}"] = st[k]
    label = 0 if cond == 0 else 1
    sid = hashlib.sha256(f"{file_tag}:{lp}:{cond}:{start}:{window}".encode()).hexdigest()[:16]
    return Sample(id=sid, task="T1_soft_failure", group_id=f"len:{length:g}", state_text=text,
                  question=QUESTION, options=OPTIONS, answer_idx=label,
                  meta={"lightpath": lp, "length_km": length, "failure_type": FAILURE_NAMES[cond],
                        "source_file": file_tag, "window_start": start, "window": window,
                        "summarizer_version": "v1", "features": feats})


def build(paths, window=30, per_class=2, seed=11):
    """paths: [train_file, test_file] (same lightpaths, same order)."""
    wanted = {}  # (file_idx, lp, cond) -> True
    lengths = [{}, {}]
    samples = []
    # First pass over file 0 tells us lightpath count; plans are per lightpath.
    for fi, path in enumerate(paths):
        for lp, cond, length, rows in read_blocks(Path(path)):
            prev = lengths[fi].setdefault(lp, length)
            if prev != length:
                raise LayoutError(f"{Path(path).name}: lightpath {lp} changes length")
            for k, (pf, pc) in enumerate(plan(lp, per_class)):
                if pf == fi and pc == cond:
                    start = window_start(len(rows), window, seed, fi, lp, cond, k)
                    samples.append(make_sample(lp, cond, length, rows, start, window, Path(path).name))
    if lengths[0] != lengths[1]:
        diff = [lp for lp in lengths[0] if lengths[1].get(lp) != lengths[0][lp]][:5]
        raise LayoutError(f"train and test files disagree on lightpath lengths, e.g. lightpaths {diff}")
    return samples, len(lengths[0])


def write_jsonl(path: Path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.to_json() + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/soft_failure_mendeley")
    ap.add_argument("--out", default="data/benchmarks/t1_softfail")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args(argv)
    raw = Path(a.raw)
    train = next(raw.glob("*_train_*.txt"))
    test = next(raw.glob("*_test_*.txt"))
    samples, n_lp = build([train, test], a.window, a.per_class, a.seed)
    splits = split_samples(samples, seed=a.seed)
    out = Path(a.out)
    for name, items in splits.items():
        write_jsonl(out / f"{name}.jsonl", items)

    def counts(items, key):
        return dict(sorted(Counter(key(s) for s in items).items()))
    report = {
        "source_files": [train.name, test.name], "lightpaths": n_lp,
        "window": a.window, "per_class": a.per_class, "seed": a.seed,
        "samples": len(samples), "groups": len({s.group_id for s in samples}),
        "splits": split_stats(splits),
        "class_balance": {k: counts(v, lambda s: OPTIONS[s.answer_idx]) for k, v in splits.items()},
        "failure_types": {k: counts(v, lambda s: s.meta["failure_type"]) for k, v in splits.items()},
        "lightpaths_per_split": {k: len({s.meta["lightpath"] for s in v}) for k, v in splits.items()},
    }
    (out / "stats.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"samples": len(samples), **report["class_balance"]}, indent=1))


if __name__ == "__main__":
    main()
