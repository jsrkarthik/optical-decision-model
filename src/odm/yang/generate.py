"""Build valid instance configs around a focus list (task 3.1).

A config contains the path from the schema root to one focus list, the focus
list's entries with random optional content, and only the mandatory content
elsewhere. After generation, leafrefs are filled from values present in the
config, then a repair loop deletes optional nodes that the validator rejects
until the config is valid. Only validator-approved configs are returned.
"""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from yangson import schemanode as sn
from yangson.enumerations import ContentType

from .tree import delete_at, get, is_key  # noqa: F401  (is_key used in _repair)
from .validate import check
from .values import Deferred, Unsupported, ValueGen


@dataclass(frozen=True)
class Focus:
    node: object          # yangson ListNode
    family: str           # module that defines the focus list
    source: str           # e.g. "openroadm" or "tapi"

    @property
    def id(self) -> str:
        return f"{self.source}:{self.node.ns}:{schema_path(self.node)}"


def schema_path(node) -> str:
    parts = []
    while node is not None and not isinstance(node, sn.SchemaTreeNode):
        if isinstance(node, sn.DataNode):
            parts.append(node.iname())
        node = node.parent
    return "/" + "/".join(reversed(parts))


def is_config(node) -> bool:
    return node.content_type() != ContentType.nonconfig


def find_foci(dm, source: str, max_depth: int = 8) -> list[Focus]:
    """Every config list reachable from the root through config nodes."""
    out = []

    def rec(node, depth):
        if depth > max_depth:
            return
        for c in node.data_children():
            if not is_config(c):
                continue
            if isinstance(c, sn.ListNode):
                out.append(Focus(c, c.ns, source))
            if isinstance(c, sn.InternalNode):
                rec(c, depth + 1)
    rec(dm.schema, 0)
    return out


class Generator:
    def __init__(self, dm, rng: random.Random, p_optional: float = 0.5, max_depth: int = 4,
                 max_entries: int = 2, max_repairs: int = 40):
        self.dm = dm
        self.rng = rng
        self.vals = ValueGen(dm, rng)
        self.p_optional = p_optional
        self.max_depth = max_depth
        self.max_entries = max_entries
        self.max_repairs = max_repairs
        self.diag = defaultdict(int)   # generation diagnostics, summed over calls
        self.deadline = None           # time.monotonic() value; None = no limit
        self.max_raw_chars = 20000     # skip configs too large to repair cheaply

    # ---- structure -------------------------------------------------------
    def _members(self, node, path_nodes):
        for c in node.children:
            if isinstance(c, sn.ChoiceNode):
                cases = list(c.children)
                forced = [k for k in cases if k in path_nodes]
                if forced:
                    yield from self._members(forced[0], path_nodes)
                elif cases and (c.mandatory or self.rng.random() < 0.5):
                    yield from self._members(self.rng.choice(cases), path_nodes)
            elif isinstance(c, sn.CaseNode):
                yield from self._members(c, path_nodes)
            elif isinstance(c, sn.DataNode):
                yield c

    def _object(self, node, depth, mode, path_nodes, focus):
        obj = {}
        for c in self._members(node, path_nodes):
            if not is_config(c) or isinstance(c, (sn.RpcActionNode, sn.NotificationNode)):
                continue
            on_path = mode == "path" and c in path_nodes
            key = isinstance(node, sn.ListNode) and c.qual_name in node.keys
            optional_pick = (mode == "full" and depth < self.max_depth
                             and self.rng.random() < self.p_optional * (0.8 ** depth))
            if not (on_path or key or c.mandatory or optional_pick):
                continue
            if on_path:
                child_mode = "full" if c is focus else "path"
            else:
                child_mode = "full" if mode == "full" else "min"
            # Depth (for the optional-content budget) counts from the focus
            # list, not the schema root; focus lists often sit 3-6 levels deep.
            val = self._node(c, 0 if c is focus else depth + 1, child_mode, path_nodes, focus, obj)
            if val is not None:
                obj[c.iname()] = val
        return obj

    def _node(self, c, depth, mode, path_nodes, focus, parent_obj):
        if isinstance(c, sn.ListNode):
            if mode == "full":
                n = self.rng.randint(1, self.max_entries)
            else:
                n = 1 if mode == "path" else 0
            n = max(n, c.min_elements)
            if c.max_elements is not None:
                n = min(n, c.max_elements)
            if n == 0:
                return None
            entries, seen = [], set()
            for _ in range(n * 3):
                if len(entries) == n:
                    break
                e = self._object(c, depth, mode, path_nodes, focus)
                k = tuple(repr(e.get(c.get_data_child(*q).iname())) for q in c.keys)
                if c.keys and k in seen:
                    continue
                seen.add(k)
                entries.append(e)
            return entries or None
        if isinstance(c, sn.InternalNode):  # container
            return self._object(c, depth, mode, path_nodes, focus)
        if isinstance(c, sn.LeafListNode):
            n = max(c.min_elements, 1)
            out = []
            for _ in range(n * 3):
                if len(out) == n:
                    break
                try:
                    v = self.vals.value(c.type)
                except (Unsupported, Deferred):
                    return None
                if v not in out:
                    out.append(v)
            return out or None
        if isinstance(c, sn.LeafNode):
            try:
                return self.vals.value(c.type)
            except Deferred:
                self._pending.append((parent_obj, c.iname(), c))
                return "__LEAFREF__"
            except Unsupported:
                return None
        if isinstance(c, (sn.AnydataNode, sn.AnyxmlNode)):
            return {} if c.mandatory else None
        return None

    # ---- leafrefs --------------------------------------------------------
    def _fill_leafrefs(self, raw, max_pending: int = 200):
        from .tree import walk
        by_node = defaultdict(list)
        for _path, node, val in walk(self.dm, raw):
            if isinstance(node, sn.LeafNode) and val != "__LEAFREF__":
                by_node[id(node)].append(val)
        i = 0
        # Creating a target entry can add new pending leafrefs; process them too.
        while i < len(self._pending) and i < max_pending:
            obj, key, node = self._pending[i]
            i += 1
            try:
                target = node._follow_leafref(node.type.path, node)
            except Exception:
                target = None
            cands = sorted({repr(v): v for v in by_node.get(id(target), [])}.items())
            if cands:
                obj[key] = self.rng.choice(cands)[1]
                continue
            v = self._create_target(raw, target) if target is not None else None
            if v is not None:
                by_node[id(target)].append(v)
                obj[key] = v
                self.diag["leafref_targets_created"] += 1
            else:
                obj.pop(key, None)
        for obj, key, _node in self._pending[i:]:
            obj.pop(key, None)

    def _create_target(self, raw, target):
        """Add an entry to the list whose single key is `target`; return its key value.

        Walks the containers from the root to that list, creating containers as
        needed and using the first entry of any list on the way. Returns None
        when the target is not a single-key list key or the path cannot be built.
        """
        lst = target.data_parent()
        if not isinstance(lst, sn.ListNode) or lst.keys != [target.qual_name]:
            return None
        if not is_config(lst):
            return None
        chain, n = [], lst
        while n is not None and not isinstance(n, sn.SchemaTreeNode):
            if isinstance(n, sn.DataNode):
                chain.append(n)
            n = n.parent
        chain.reverse()
        cur = raw
        for node in chain[:-1]:
            k = node.iname()
            if isinstance(node, sn.ListNode):
                entries = cur.get(k) if isinstance(cur, dict) else None
                if not entries or not isinstance(entries[0], dict):
                    return None
                cur = entries[0]
            else:
                if not isinstance(cur, dict):
                    return None
                cur = cur.setdefault(k, {})
                if not isinstance(cur, dict):
                    return None
        if not isinstance(cur, dict):
            return None
        try:
            v = self.vals.value(target.type)
        except (Unsupported, Deferred):
            return None
        entries = cur.setdefault(lst.iname(), [])
        if not isinstance(entries, list):
            return None
        if any(isinstance(e, dict) and e.get(target.iname()) == v for e in entries):
            return None
        entry = self._object(lst, 1, "min", set(), None)
        entry[target.iname()] = v
        entries.append(entry)
        return v

    # ---- repair ----------------------------------------------------------
    def _repair(self, raw, min_len: int):
        for _ in range(self.max_repairs):
            if self.deadline is not None and time.monotonic() > self.deadline:
                self.diag["repair_timeout"] += 1
                return None
            r = check(self.dm, raw)
            if r.valid:
                return raw
            self.diag[f"repair:{r.constraint}:{r.tag}"] += 1
            if r.validator_error or not r.path:
                return None
            path = r.path
            # Delete the deepest offending element that is not a list key and
            # not on the wrapper path above the focus list. For "missing-data"
            # the path is the node lacking a member, so that node is removed.
            while len(path) > min_len:
                last = path[-1]
                try:
                    parent = get(raw, path[:-1])
                except (KeyError, IndexError, TypeError):
                    return None
                if isinstance(last, str) and isinstance(parent, dict):
                    node = None
                    try:
                        from .tree import walk
                        node = next((n for p, n, _ in walk(self.dm, raw) if p == path), None)
                    except Exception:
                        pass
                    if node is not None and isinstance(node, sn.LeafNode) and is_key(node):
                        path = path[:-1]
                        continue
                delete_at(raw, path)
                # drop now-empty lists
                container = get(raw, path[:-1]) if len(path) > 1 else raw
                if isinstance(container, list) and not container and len(path) >= 2:
                    delete_at(raw, path[:-1])
                break
            else:
                return None
        return raw if check(self.dm, raw).valid else None

    # ---- public ----------------------------------------------------------
    def generate(self, focus: Focus) -> Optional[dict]:
        path_nodes, n = set(), focus.node
        while n is not None and not isinstance(n, sn.SchemaTreeNode):
            path_nodes.add(n)
            n = n.parent
        self._pending = []
        raw = self._object(self.dm.schema, 0, "path", path_nodes, focus.node)
        self.diag["leaves_before_repair"] += _count_leaves(raw)
        self.diag["leafrefs_pending"] += len(self._pending)
        self._fill_leafrefs(raw)
        self.diag["leafrefs_unfilled"] += sum(1 for o, k, _ in self._pending if k not in o)
        self.diag["leaves_after_fill"] += _count_leaves(raw)
        if len(json.dumps(raw, separators=(",", ":"))) > self.max_raw_chars:
            self.diag["too_large_before_repair"] += 1
            return None
        min_len = len(focus_raw_path(raw, focus))
        if min_len == 0:
            return None
        fixed = self._repair(raw, min_len)
        if fixed is None:
            return None
        # Require the focus list to survive repair with at least one entry.
        # (Repair may delete every entry, leaving only the empty wrapper.)
        path = focus_raw_path(fixed, focus)
        if not path:
            return None
        try:
            entries = get(fixed, path)
        except (KeyError, IndexError, TypeError):
            return None
        return fixed if isinstance(entries, list) and entries else None


def _count_leaves(obj) -> int:
    if isinstance(obj, dict):
        return sum(_count_leaves(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_leaves(v) for v in obj) if obj and isinstance(obj[0], dict) else 1
    return 1


def focus_raw_path(raw, focus: Focus) -> tuple:
    """Raw path (names and indices) from the root to the focus list."""
    chain, n = [], focus.node
    while n is not None and not isinstance(n, sn.SchemaTreeNode):
        if isinstance(n, sn.DataNode):
            chain.append(n)
        n = n.parent
    chain.reverse()
    path, cur = (), raw
    for node in chain:
        key = node.iname()
        if not isinstance(cur, dict) or key not in cur:
            return ()
        path += (key,)
        cur = cur[key]
        if isinstance(node, sn.ListNode) and node is not focus.node:
            if not cur:
                return ()
            path += (0,)
            cur = cur[0]
    return path
