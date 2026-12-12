"""Unit tests for the YANG benchmark: validator, generator, each mutation operator (task 3.6)."""
import copy
import random
from pathlib import Path

import pytest

pytest.importorskip("yangson")
pytest.importorskip("rstr")

from odm.yang.generate import Generator, find_foci, focus_raw_path  # noqa: E402
from odm.yang.library import load_data_model, scan, staged_name  # noqa: E402
from odm.yang.mutate import (OPERATORS, apply_operator, benign_change,  # noqa: E402
                             collect_pools)
from odm.yang.tree import render_path  # noqa: E402
from odm.yang.validate import check  # noqa: E402
from odm.yang.values import ValueGen  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "yang"

BASE = {"odm-test:net": {
    "port": [{"name": "p1", "speed": 100, "admin": "up", "kind": "odm-test:fiber",
              "mtu": 1500, "description": "uplink", "enabled": True},
             {"name": "p2", "speed": 10}],
    "link": [{"id": 1, "a-port": "p1", "min-speed": 10, "mode": "fast"}],
}}
UNDER = ("odm-test:net",)


@pytest.fixture(scope="module")
def dm(tmp_path_factory):
    model, _ = load_data_model([FIXTURE], tmp_path_factory.mktemp("stage"))
    return model


@pytest.fixture(scope="module")
def pools(dm):
    return collect_pools(dm)


def test_library_stages_with_revision(tmp_path):
    mods = scan([FIXTURE])
    assert staged_name(mods["odm-test"]) == "odm-test@2024-01-01.yang"


def test_base_is_valid(dm):
    assert check(dm, BASE).valid


@pytest.mark.parametrize("raw_edit, expected", [
    (lambda r: r["odm-test:net"]["port"][0].update(speed=999), "range"),
    (lambda r: r["odm-test:net"]["port"][0].update(name="x" * 17), "length"),
    (lambda r: r["odm-test:net"]["port"][0].update(admin="sideways"), "enum"),
    (lambda r: r["odm-test:net"]["port"][0].update(kind="odm-test:other-thing"), "identity"),
    (lambda r: r["odm-test:net"]["port"][0].pop("speed"), "mandatory"),
    (lambda r: r["odm-test:net"]["link"][0].update({"a-port": "nope"}), "leafref"),
    (lambda r: r["odm-test:net"]["link"][0].update({"min-speed": 200}), "must"),
    (lambda r: r["odm-test:net"]["port"][0].update(mtu="abc"), "type_mismatch"),
])
def test_validator_names_constraint(dm, raw_edit, expected):
    raw = copy.deepcopy(BASE)
    raw_edit(raw)
    r = check(dm, raw)
    assert not r.valid and r.constraint == expected, r


EXPECTED = {
    "range": {"range", "length"},
    "enum": {"enum", "identity"},
    "mandatory_missing": {"mandatory"},
    "leafref_broken": {"leafref"},
    "must_violation": {"must"},
    "type_mismatch": {"type_mismatch", "type"},
}


def test_type_mismatch_values_vary(dm, pools):
    vals = set()
    for seed in range(30):
        rng = random.Random(seed)
        ch = apply_operator("type_mismatch", dm, BASE, UNDER, rng, ValueGen(dm, rng), pools)
        vals.add(repr(ch.value))
    assert len(vals) >= 15, vals  # no fixed literal identifies the class


@pytest.mark.parametrize("op", ["range", "enum", "mandatory_missing", "leafref_broken",
                                "must_violation", "type_mismatch"])
def test_contrast_is_valid_twin(dm, pools, op):
    from odm.yang.mutate import contrast_change
    made = 0
    for seed in range(10):
        rng = random.Random(seed)
        vg = ValueGen(dm, rng)
        ch = apply_operator(op, dm, BASE, UNDER, rng, vg, pools)
        twin = contrast_change(dm, BASE, ch, rng, vg)
        if twin is None:
            continue
        made += 1
        assert check(dm, twin.apply(BASE)).valid
        assert twin.op == "contrast_" + op and twin.kind == ch.kind
        if ch.kind == "set":
            assert twin.path == ch.path and twin.value != ch.value
        else:
            assert twin.path[:-1] == ch.path[:-1] and twin.path != ch.path
    assert made > 0, f"no contrast for {op} on the fixture"


@pytest.mark.parametrize("op", OPERATORS)
def test_each_operator_produces_its_violation(dm, pools, op):
    seen = set()
    for seed in range(8):
        rng = random.Random(seed)
        ch = apply_operator(op, dm, BASE, UNDER, rng, ValueGen(dm, rng), pools)
        assert ch is not None, f"{op} not applicable to fixture"
        r = check(dm, ch.apply(BASE))
        assert not r.valid, (op, ch)
        seen.add(r.constraint)
    assert seen <= EXPECTED[op], (op, seen)


def test_operators_do_not_modify_base(dm, pools):
    before = copy.deepcopy(BASE)
    rng = random.Random(0)
    for op in OPERATORS:
        ch = apply_operator(op, dm, BASE, UNDER, rng, ValueGen(dm, rng), pools)
        ch.apply(BASE)
    assert BASE == before


def test_benign_change_is_valid(dm):
    for seed in range(5):
        rng = random.Random(seed)
        ch = benign_change(dm, BASE, UNDER, rng, ValueGen(dm, rng))
        assert ch is not None and check(dm, ch.apply(BASE)).valid


def test_generator_yields_valid_configs(dm):
    foci = find_foci(dm, "fixture")
    assert {f.node.name for f in foci} == {"port", "link"}
    produced = 0
    for f in foci:
        gen = Generator(dm, random.Random(1))
        for _ in range(5):
            raw = gen.generate(f)
            if raw is not None:
                assert check(dm, raw).valid
                assert focus_raw_path(raw, f)
                produced += 1
    assert produced >= 5


def test_generator_creates_leafref_targets(dm):
    f = [x for x in find_foci(dm, "fixture") if x.node.name == "link"][0]
    gen = Generator(dm, random.Random(3))
    built = [r for r in (gen.generate(f) for _ in range(10)) if r is not None]
    assert built, "link focus should be buildable once port targets are created"
    for raw in built:
        assert check(dm, raw).valid
        names = {p["name"] for p in raw["odm-test:net"].get("port", [])}
        assert all(l["a-port"] in names for l in raw["odm-test:net"]["link"])
    assert gen.diag["leafref_targets_created"] > 0


def test_generator_adds_optional_content_at_depth(dm):
    f = [x for x in find_foci(dm, "fixture") if x.node.name == "port"][0]
    gen = Generator(dm, random.Random(5))
    optional = {"admin", "kind", "mtu", "description", "enabled"}
    seen = set()
    for _ in range(10):
        raw = gen.generate(f)
        if raw:
            for p in raw["odm-test:net"]["port"]:
                seen |= set(p) & optional
    assert len(seen) >= 3, seen


def test_generator_is_deterministic(dm):
    f = [x for x in find_foci(dm, "fixture") if x.node.name == "port"][0]
    a = Generator(dm, random.Random(7)).generate(f)
    b = Generator(dm, random.Random(7)).generate(f)
    assert a == b


def test_render_path_uses_keys(dm):
    p = render_path(dm, BASE, ("odm-test:net", "port", 0, "mtu"))
    assert p == '/odm-test:net/port[name="p1"]/mtu'


def test_render_path_for_leaf_not_yet_present(dm):
    raw = copy.deepcopy(BASE)
    del raw["odm-test:net"]["port"][0]["mtu"]
    p = render_path(dm, raw, ("odm-test:net", "port", 0, "mtu"))
    assert p == '/odm-test:net/port[name="p1"]/mtu'
