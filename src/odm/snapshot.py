"""Freeze an evaluation snapshot (task 5.2, R6.3).

Usage:
  python -m odm.snapshot --out results/eval_snapshot.json

Records SHA-256 of every benchmark file, the evaluator code (git commit, plus a
hash of src/ so the snapshot is meaningful even without git), and the date.
`verify` recomputes the hashes and reports any file that changed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

from odm.manifest import git_commit, hash_data_dir, sha256_file

DEFAULT_BENCHMARKS = ("data/benchmarks/t4_yang", "data/benchmarks/t1_softfail")


def tree_hash(root, pattern: str = "*.py") -> str:
    """One hash over all matching files (relative path + content), order-independent."""
    root = Path(root)
    h = hashlib.sha256()
    for p in sorted(root.rglob(pattern)):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(sha256_file(p).encode())
        h.update(b"\n")
    return h.hexdigest()


def make_snapshot(benchmarks=DEFAULT_BENCHMARKS, code_root="src", now=None) -> dict:
    data = {}
    for b in benchmarks:
        if not Path(b).is_dir():
            raise FileNotFoundError(f"benchmark folder not found: {b}")
        data[Path(b).as_posix()] = hash_data_dir(b)
    return {
        "created_utc": (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "code_tree_sha256": tree_hash(code_root),
        "python": sys.version.split()[0],
        "data": data,
    }


def verify(snapshot: dict, code_root="src") -> list[str]:
    """Return human-readable differences; empty list means the snapshot still holds."""
    problems = []
    for folder, files in snapshot["data"].items():
        current = hash_data_dir(folder) if Path(folder).is_dir() else {}
        for name in sorted(set(files) | set(current)):
            if files.get(name) != current.get(name):
                state = "missing" if name not in current else "added" if name not in files else "changed"
                problems.append(f"{folder}/{name}: {state}")
    if tree_hash(code_root) != snapshot["code_tree_sha256"]:
        problems.append("evaluator code under src/ changed since the snapshot")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/eval_snapshot.json")
    ap.add_argument("--verify", action="store_true", help="check an existing snapshot instead")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.verify:
        problems = verify(json.loads(out.read_text(encoding="utf-8")))
        print("\n".join(problems) or "snapshot OK")
        return 1 if problems else 0
    snap = make_snapshot()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=1), encoding="utf-8")
    print(f"wrote {out}: {sum(len(v) for v in snap['data'].values())} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
