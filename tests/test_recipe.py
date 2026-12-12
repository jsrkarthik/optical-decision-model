import copy
from pathlib import Path

import pytest

from odm.recipe import RecipeError, from_dict, load_recipe

BASE = {
    "name": "t",
    "seed_list": [1, 2, 3],
    "backbone": {"hf_id": "org/model"},
    "tasks": ["T4_yang_validity"],
}


def make(**over):
    d = copy.deepcopy(BASE)
    d.update(over)
    return from_dict(d)


def test_minimal_recipe_uses_defaults():
    r = make()
    assert r.lora.rank == 16
    assert r.gate.margin_pp == 2.0
    assert r.seed_list == (1, 2, 3)


def test_hash_is_stable_and_sensitive():
    assert make().hash() == make().hash()
    assert make().hash() != make(seed_list=[1, 2, 4]).hash()


@pytest.mark.parametrize("key", ["name", "seed_list", "backbone", "tasks"])
def test_missing_required_key(key):
    d = copy.deepcopy(BASE)
    del d[key]
    with pytest.raises(RecipeError, match=key):
        from_dict(d)


@pytest.mark.parametrize(
    "over",
    [
        {"seed_list": []},
        {"seed_list": [1, 1]},
        {"seed_list": ["a"]},
        {"tasks": ["nope"]},
        {"tasks": []},
        {"backbone": {"hf_id": "<set-after-license-check>"}},
        {"lora": {"rank": 0}},
        {"lora": {"strength_candidates": [0]}},
        {"gate": {"ci": 1.5}},
        {"compute": {"max_runtime_hours": 0}},
        {"extra_key": 1},
        {"lora": {"bogus": 1}},
    ],
)
def test_invalid_recipes_rejected(over):
    with pytest.raises(RecipeError):
        make(**over)


def test_shipped_recipe_requires_backbone_choice():
    path = Path(__file__).resolve().parents[1] / "recipes" / "odm-v1.yaml"
    with pytest.raises(RecipeError, match="hf_id"):
        load_recipe(path)
