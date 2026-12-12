"""Per-run manifest writer (R9.1)."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def hash_data_dir(root) -> dict:
    """SHA-256 of every file under root, keyed by posix relative path."""
    root = Path(root)
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def git_commit(cwd=None) -> str:
    """Current commit hash, or 'unknown' when git is unavailable or not a repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"


@dataclass
class Manifest:
    git_commit: str
    recipe_hash: str
    data_hashes: dict
    seed: int
    instance: str
    runtime_s: float
    est_cost_usd: float
    versions: dict = field(default_factory=dict)
    recipe: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def write(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return path


def default_versions() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform()}


def build_manifest(recipe, seed, data_hashes, instance, runtime_s, est_cost_usd, cwd=None) -> Manifest:
    if seed not in recipe.seed_list:
        raise ValueError(f"seed {seed} is not in recipe.seed_list {list(recipe.seed_list)}")
    if runtime_s < 0 or est_cost_usd < 0:
        raise ValueError("runtime_s and est_cost_usd must be non-negative")
    return Manifest(
        git_commit=git_commit(cwd),
        recipe_hash=recipe.hash(),
        data_hashes=dict(data_hashes),
        seed=seed,
        instance=instance,
        runtime_s=float(runtime_s),
        est_cost_usd=float(est_cost_usd),
        versions=default_versions(),
        recipe=recipe.to_dict(),
    )
