"""Group-based splitting with disjointness assertions (task 2.3).

Whole groups (YANG module family, lightpath, ...) go to one split, never rows.
Default splits: train, dev_select (adapter strength), dev_calib (temperature),
test. dev_select and dev_calib are disjoint so temperature is never fitted on
the split used for model selection, and neither touches test.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Iterable, Mapping

DEFAULT_FRACTIONS = {"train": 0.6, "dev_select": 0.1, "dev_calib": 0.1, "test": 0.2}


class LeakageError(AssertionError):
    pass


def _group_order(groups: Iterable[str], seed: int) -> list[str]:
    # Hash-based order: deterministic across Python versions and platforms.
    return sorted(groups, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())


def assign_groups(group_sizes: Mapping[str, int], fractions: Mapping[str, float] = DEFAULT_FRACTIONS,
                  seed: int = 0) -> dict[str, str]:
    """Map group_id -> split name, filling splits to their target sample counts.

    Non-train splits are filled first (in the given order), the remainder goes
    to train. Each non-train split gets at least one group when enough groups exist.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {sum(fractions.values())}")
    if "train" not in fractions:
        raise ValueError("fractions must include 'train'")
    others = [s for s in fractions if s != "train"]
    if len(group_sizes) < len(fractions):
        raise ValueError(f"need at least {len(fractions)} groups, got {len(group_sizes)}")

    total = sum(group_sizes.values())
    order = _group_order(group_sizes, seed)
    assignment, idx = {}, 0
    for split in others:
        target, filled = fractions[split] * total, 0
        while idx < len(order) and (filled == 0 or filled + group_sizes[order[idx]] / 2 <= target):
            if len(order) - idx <= 1:  # keep at least one group for train
                break
            g = order[idx]
            assignment[g] = split
            filled += group_sizes[g]
            idx += 1
    for g in order[idx:]:
        assignment[g] = "train"
    return assignment


def split_samples(samples, fractions: Mapping[str, float] = DEFAULT_FRACTIONS, seed: int = 0) -> dict:
    sizes = Counter(s.group_id for s in samples)
    assignment = assign_groups(sizes, fractions, seed)
    out = defaultdict(list)
    for s in samples:
        out[assignment[s.group_id]].append(s)
    result = {name: out.get(name, []) for name in fractions}
    assert_disjoint(result)
    return result


def assert_disjoint(splits: Mapping[str, list]) -> None:
    seen_groups, seen_ids = {}, {}
    for name, items in splits.items():
        for s in items:
            other = seen_groups.setdefault(s.group_id, name)
            if other != name:
                raise LeakageError(f"group {s.group_id!r} appears in both {other} and {name}")
            if s.id in seen_ids:
                raise LeakageError(f"sample {s.id!r} appears twice ({seen_ids[s.id]}, {name})")
            seen_ids[s.id] = name


def split_stats(splits: Mapping[str, list]) -> dict:
    stats = {}
    for name, items in splits.items():
        labels = Counter(s.answer_idx for s in items)
        stats[name] = {"samples": len(items), "groups": len({s.group_id for s in items}),
                       "label_counts": {str(k): v for k, v in sorted(labels.items())}}
    return stats
