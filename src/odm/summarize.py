"""Deterministic, versioned numeric-window summarizer (task 2.2, R2.2).

Changing the output format or statistics requires a new version string;
old versions stay available so earlier datasets can be regenerated exactly.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

SUMMARIZER_VERSIONS = ("v1",)


def _fmt(x: float) -> str:
    if x == 0:
        return "0"
    return f"{x:.4g}"


def _stats_v1(values: Sequence[float], lo: Optional[float], hi: Optional[float]) -> dict:
    xs = [(i, float(v)) for i, v in enumerate(values) if v is not None and not math.isnan(float(v))]
    n_missing = len(values) - len(xs)
    if not xs:
        return {"n": 0, "missing": n_missing}
    ys = [y for _, y in xs]
    n = len(ys)
    mean = sum(ys) / n
    if n >= 2:
        mi = sum(i for i, _ in xs) / n
        den = sum((i - mi) ** 2 for i, _ in xs)
        slope = sum((i - mi) * (y - mean) for i, y in xs) / den
    else:
        slope = 0.0
    out = {"n": n, "missing": n_missing, "mean": mean, "min": min(ys), "max": max(ys),
           "slope": slope, "delta": ys[-1] - ys[0]}
    if lo is not None or hi is not None:
        bad = sum(1 for y in ys if (lo is not None and y < lo) or (hi is not None and y > hi))
        out["out_of_range"] = bad / n
    return out


def series_stats(values: Sequence[float], nominal: Optional[tuple] = None, version: str = "v1") -> dict:
    """The numbers behind the text summary, for classical baselines."""
    if version not in SUMMARIZER_VERSIONS:
        raise ValueError(f"unknown summarizer version {version!r}")
    lo, hi = nominal if nominal else (None, None)
    return _stats_v1(values, lo, hi)


def summarize_series(name: str, values: Sequence[float], unit: str = "",
                     nominal: Optional[tuple] = None, version: str = "v1") -> str:
    """One line per series, e.g.
    'osnr_db: mean=18.2 min=17.9 max=18.6 slope=-0.01/step delta=-0.3 out_of_range=0% (n=60)'
    """
    if version not in SUMMARIZER_VERSIONS:
        raise ValueError(f"unknown summarizer version {version!r}")
    lo, hi = nominal if nominal else (None, None)
    s = _stats_v1(values, lo, hi)
    u = f" {unit}" if unit else ""
    if s["n"] == 0:
        return f"{name}: no data (missing={s['missing']})"
    parts = [f"mean={_fmt(s['mean'])}{u}", f"min={_fmt(s['min'])}{u}", f"max={_fmt(s['max'])}{u}",
             f"slope={_fmt(s['slope'])}{u}/step", f"delta={_fmt(s['delta'])}{u}"]
    if "out_of_range" in s:
        parts.append(f"out_of_range={round(100 * s['out_of_range'])}%")
    tail = f"n={s['n']}" + (f", missing={s['missing']}" if s["missing"] else "")
    return f"{name}: " + " ".join(parts) + f" ({tail})"


def summarize_window(series: Iterable[dict], version: str = "v1") -> str:
    """series: dicts with keys name, values, optional unit and nominal=(lo, hi).
    Output order is sorted by name so input order cannot change the text."""
    rows = sorted(series, key=lambda s: s["name"])
    return "\n".join(
        summarize_series(s["name"], s["values"], s.get("unit", ""), s.get("nominal"), version)
        for s in rows
    )
