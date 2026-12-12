"""Recipe schema: the single source of truth for a run (see design.md)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

KNOWN_TASKS = {"T1_soft_failure", "T2_qot", "T3_pon_fault", "T4_yang_validity"}


class RecipeError(ValueError):
    pass


@dataclass(frozen=True)
class Backbone:
    hf_id: str
    revision: str = ""      # pinned commit of the model repository
    license: str = ""       # license recorded after the check
    dtype: str = "bfloat16"


@dataclass(frozen=True)
class Render:
    summarizer_version: str = "v1"
    answer_codes: dict = field(default_factory=lambda: {"binary": ["A", "B"]})


@dataclass(frozen=True)
class Lora:
    rank: int = 16
    alpha: int = 32
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    lr: float = 2.0e-4
    epochs: int = 3
    strength_candidates: tuple = (0.5, 0.75, 1.0, 1.25)


@dataclass(frozen=True)
class Gate:
    margin_pp: float = 2.0
    ci: float = 0.95


@dataclass(frozen=True)
class Compute:
    train_instance: str = "ml.g5.2xlarge"
    use_spot: bool = True
    max_runtime_hours: float = 6
    eval_cpu_instance: str = "ml.c6i.4xlarge"


@dataclass(frozen=True)
class Recipe:
    name: str
    seed_list: tuple
    backbone: Backbone
    tasks: tuple
    render: Render = field(default_factory=Render)
    lora: Lora = field(default_factory=Lora)
    calibration: dict = field(default_factory=lambda: {"per_answer_type": True, "fit_split": "dev"})
    gate: Gate = field(default_factory=Gate)
    compute: Compute = field(default_factory=Compute)
    datasets: tuple = ()

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self), default=list))

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()


def _section(cls, raw, name):
    raw = raw or {}
    if not isinstance(raw, dict):
        raise RecipeError(f"'{name}' must be a mapping")
    try:
        return cls(**raw)
    except TypeError as e:
        raise RecipeError(f"invalid '{name}': {e}") from e


def _tuple(raw, name):
    if not isinstance(raw, (list, tuple)):
        raise RecipeError(f"'{name}' must be a list")
    return tuple(raw)


def from_dict(raw: dict) -> Recipe:
    if not isinstance(raw, dict):
        raise RecipeError("recipe must be a mapping")
    for key in ("name", "seed_list", "backbone", "tasks"):
        if key not in raw:
            raise RecipeError(f"missing required key '{key}'")
    unknown = set(raw) - set(Recipe.__dataclass_fields__)
    if unknown:
        raise RecipeError(f"unknown keys: {sorted(unknown)}")

    seeds = _tuple(raw["seed_list"], "seed_list")
    if not seeds or not all(isinstance(s, int) for s in seeds):
        raise RecipeError("seed_list must be a non-empty list of integers")
    if len(set(seeds)) != len(seeds):
        raise RecipeError("seed_list contains duplicates")

    tasks = _tuple(raw["tasks"], "tasks")
    bad = [t for t in tasks if t not in KNOWN_TASKS]
    if not tasks or bad:
        raise RecipeError(f"tasks must be a non-empty subset of {sorted(KNOWN_TASKS)}; got bad={bad}")

    backbone = _section(Backbone, raw["backbone"], "backbone")
    if not backbone.hf_id or backbone.hf_id.startswith("<"):
        raise RecipeError("backbone.hf_id must be set (license check required)")

    lora_raw = dict(raw.get("lora") or {})
    for k in ("target_modules", "strength_candidates"):
        if k in lora_raw:
            lora_raw[k] = _tuple(lora_raw[k], f"lora.{k}")
    lora = _section(Lora, lora_raw, "lora")
    if lora.rank <= 0 or lora.epochs <= 0 or lora.lr <= 0:
        raise RecipeError("lora.rank, lora.epochs and lora.lr must be positive")
    if not lora.strength_candidates or any(s <= 0 for s in lora.strength_candidates):
        raise RecipeError("lora.strength_candidates must be positive numbers")

    gate = _section(Gate, raw.get("gate"), "gate")
    if not 0 < gate.ci < 1:
        raise RecipeError("gate.ci must be in (0, 1)")

    compute = _section(Compute, raw.get("compute"), "compute")
    if compute.max_runtime_hours <= 0:
        raise RecipeError("compute.max_runtime_hours must be positive")

    return Recipe(
        name=str(raw["name"]),
        seed_list=seeds,
        backbone=backbone,
        tasks=tasks,
        render=_section(Render, raw.get("render"), "render"),
        lora=lora,
        calibration=raw.get("calibration") or {"per_answer_type": True, "fit_split": "dev"},
        gate=gate,
        compute=compute,
        datasets=tuple(raw.get("datasets") or ()),
    )


def load_recipe(path) -> Recipe:
    with open(path, "r", encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f))
