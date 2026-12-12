"""Mutation operators and benign edits for the YANG validity benchmark (task 3.2).

Each operator proposes one change to a valid config and returns a Change, or
None when it does not apply. Operators never decide the label: the validator
labels the mutated config, and the label can be "valid" when a mutation turns
out to be harmless (for example a value accepted by another union member).
"""
from __future__ import annotations

import copy
import decimal
import json
from dataclasses import dataclass, field

from yangson import datatype as dt
from yangson import schemanode as sn

from .tree import delete_at, get, is_key, leaves, render_path, set_at, walk
from .validate import check
from .values import Deferred, Unsupported, ValueGen, intervals, to_raw_number

OPERATORS = ("range", "enum", "mandatory_missing", "leafref_broken", "must_violation", "type_mismatch")


@dataclass
class Change:
    op: str
    kind: str            # set | delete
    path: tuple
    value: object = None
    nodes: list = field(default_factory=list)   # schema nodes touched (for the excerpt)

    def apply(self, raw: dict) -> dict:
        out = copy.deepcopy(raw)
        if self.kind == "set":
            set_at(out, self.path, self.value)
        else:
            delete_at(out, self.path)
        return out

    def describe(self, dm, raw: dict) -> str:
        p = render_path(dm, raw, self.path)
        return f"set {p} = {json.dumps(self.value)}" if self.kind == "set" else f"delete {p}"


def _base(t):
    while isinstance(t, dt.LeafrefType):
        t = t.ref_type
    return t


def _editable_leaves(dm, raw, under):
    return [(p, n, v) for p, n, v in leaves(dm, raw, under) if not is_key(n)]


def _pick(rng, items):
    return rng.choice(items) if items else None


# ---- operators -------------------------------------------------------------

def op_range(dm, raw, under, rng, vg):
    cands = []
    for p, n, v in _editable_leaves(dm, raw, under):
        t = _base(n.type)
        if isinstance(t, dt.NumericType):
            ivs, full = intervals(t), list(t._range)
            hi, lo = ivs[-1][-1], ivs[0][0]
            eps = t._epsilon if isinstance(t, dt.Decimal64Type) else 1
            for bad in (hi + eps, lo - eps):
                if full[0] <= bad <= full[1]:
                    cands.append((p, n, to_raw_number(t, bad)))
                    break
        elif isinstance(t, dt.StringType) and t.length is not None:
            hi = t.length.intervals[-1][-1]
            if hi < 256 and isinstance(v, str) and v:
                cands.append((p, n, (v * (hi // len(v) + 2))[: hi + 1]))
    c = _pick(rng, cands)
    return Change("range", "set", c[0], c[2], [c[1]]) if c else None


def op_enum(dm, raw, under, rng, vg, pools):
    cands = []
    for p, n, v in _editable_leaves(dm, raw, under):
        t = _base(n.type)
        if isinstance(t, dt.EnumerationType):
            others = sorted(set(pools["enum"]) - set(t.enum))
            if others:
                cands.append((p, n, rng.choice(others)))
        elif isinstance(t, dt.IdentityrefType):
            own = set(vg.identities(t))
            others = sorted(set(pools["identity"]) - own)
            if others:
                cands.append((p, n, rng.choice(others)))
    c = _pick(rng, cands)
    return Change("enum", "set", c[0], c[2], [c[1]]) if c else None


def op_mandatory_missing(dm, raw, under, rng, vg):
    cands = [(p, n) for p, n, _ in walk(dm, raw)
             if p[: len(under)] == under and len(p) > len(under) and not isinstance(p[-1], int)
             and getattr(n, "mandatory", False) and not (isinstance(n, sn.LeafNode) and is_key(n))]
    c = _pick(rng, cands)
    return Change("mandatory_missing", "delete", c[0], None, [c[1]]) if c else None


def op_leafref_broken(dm, raw, under, rng, vg):
    targets_by_node = {}
    for p, n, v in walk(dm, raw):
        if isinstance(n, sn.LeafNode):
            targets_by_node.setdefault(id(n), set()).add(json.dumps(v))
    cands = []
    for p, n, v in leaves(dm, raw, under):
        if isinstance(n.type, dt.LeafrefType) and n.type.require_instance:
            try:
                target = n._follow_leafref(n.type.path, n)
            except Exception:
                continue
            existing = targets_by_node.get(id(target), set())
            for _ in range(10):
                try:
                    nv = vg.value(n.type.ref_type)
                except (Unsupported, Deferred):
                    break
                if json.dumps(nv) not in existing:
                    cands.append((p, n, nv))
                    break
    c = _pick(rng, cands)
    return Change("leafref_broken", "set", c[0], c[2], [c[1]]) if c else None


def op_must_violation(dm, raw, under, rng, vg, attempts: int = 30):
    """Search single-leaf rewrites near nodes that carry a must expression."""
    objs = []
    for p, n, v in walk(dm, raw):
        if p[: len(under)] != under or not isinstance(v, dict):
            continue
        if not isinstance(n, sn.InternalNode):
            continue
        leaf_children = [c for c in n.data_children() if isinstance(c, sn.LeafNode)
                         and c.content_type().name != "nonconfig" and not is_key(c)]
        has_must = bool(n.must) or any(c.must for c in leaf_children)
        if has_must and leaf_children:
            objs.append((p, n, leaf_children))
    if not objs:
        return None
    for _ in range(attempts):
        p, n, kids = rng.choice(objs)
        mk = [c for c in kids if c.must] or kids
        leaf = rng.choice(mk)
        try:
            nv = vg.value(leaf.type)
        except (Unsupported, Deferred):
            continue
        ch = Change("must_violation", "set", p + (leaf.iname(),), nv, [leaf, n])
        if check(dm, ch.apply(raw)).constraint == "must":
            return ch
    return None


def op_type_mismatch(dm, raw, under, rng, vg):
    cands = []
    for p, n, v in _editable_leaves(dm, raw, under):
        t = _base(n.type)
        if isinstance(t, dt.UnionType):
            continue
        if isinstance(t, (dt.IntegralType, dt.Decimal64Type)):
            bad = "not-a-number"
        elif isinstance(t, dt.BooleanType):
            bad = "yes"
        elif isinstance(t, (dt.StringType, dt.EnumerationType, dt.IdentityrefType, dt.BitsType)):
            bad = 12345
        elif isinstance(t, dt.EmptyType):
            bad = "x"
        else:
            continue
        cands.append((p, n, bad))
    c = _pick(rng, cands)
    return Change("type_mismatch", "set", c[0], c[2], [c[1]]) if c else None


def apply_operator(name, dm, raw, under, rng, vg, pools):
    if name == "range":
        return op_range(dm, raw, under, rng, vg)
    if name == "enum":
        return op_enum(dm, raw, under, rng, vg, pools)
    if name == "mandatory_missing":
        return op_mandatory_missing(dm, raw, under, rng, vg)
    if name == "leafref_broken":
        return op_leafref_broken(dm, raw, under, rng, vg)
    if name == "must_violation":
        return op_must_violation(dm, raw, under, rng, vg)
    if name == "type_mismatch":
        return op_type_mismatch(dm, raw, under, rng, vg)
    raise ValueError(name)


# ---- benign edits (valid-class changes) -------------------------------------

def benign_change(dm, raw, under, rng, vg, attempts: int = 20):
    """A change the validator accepts: new in-type value or deleting an optional leaf."""
    items = _editable_leaves(dm, raw, under)
    if not items:
        return None
    for _ in range(attempts):
        p, n, v = rng.choice(items)
        if rng.random() < 0.75 and not isinstance(n.type, dt.LeafrefType):
            try:
                nv = vg.value(n.type)
            except (Unsupported, Deferred):
                continue
            if nv == v:
                continue
            ch = Change("benign_set", "set", p, nv, [n])
        elif not n.mandatory:
            ch = Change("benign_delete", "delete", p, None, [n])
        else:
            continue
        if check(dm, ch.apply(raw)).valid:
            return ch
    return None


def collect_pools(dm) -> dict:
    """All enum names and identity values in the schema (for wrong-enum mutations)."""
    vg = ValueGen(dm, __import__("random").Random(0))
    enums, idents = set(), set()

    def rec(node, depth):
        if depth > 12:
            return
        for c in node.data_children():
            if isinstance(c, (sn.LeafNode, sn.LeafListNode)):
                t = _base(c.type)
                if isinstance(t, dt.EnumerationType):
                    enums.update(t.enum)
                elif isinstance(t, dt.IdentityrefType):
                    idents.update(vg.identities(t))
            if isinstance(c, sn.InternalNode):
                rec(c, depth + 1)
    rec(dm.schema, 0)
    return {"enum": sorted(enums), "identity": sorted(idents)}
