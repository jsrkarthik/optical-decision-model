"""Helpers for walking raw JSON configs alongside the yangson schema."""
from __future__ import annotations

import json
from typing import Iterator

from yangson import schemanode as sn


def child_schema(parent, iname: str):
    name, _, rest = iname.partition(":")
    if rest:
        ns, name = name, rest
    else:
        ns = parent.ns
    return parent.get_data_child(name, ns)


def walk(dm, raw: dict) -> Iterator[tuple[tuple, object, object]]:
    """Yield (path, schema_node, value) for every node; list entries yield the
    ListNode with an int as the last path element."""
    def rec(snode, obj, path):
        for key, val in obj.items():
            c = child_schema(snode, key)
            if c is None:
                continue
            p = path + (key,)
            yield p, c, val
            if isinstance(c, sn.ListNode) and isinstance(val, list):
                for i, entry in enumerate(val):
                    if isinstance(entry, dict):
                        yield p + (i,), c, entry
                        yield from rec(c, entry, p + (i,))
            elif isinstance(c, sn.InternalNode) and isinstance(val, dict):
                yield from rec(c, val, p)
    yield from rec(dm.schema, raw, ())


def leaves(dm, raw: dict, under: tuple = ()):
    """(path, LeafNode, value) for leaves at or below `under`."""
    for path, node, val in walk(dm, raw):
        if isinstance(node, sn.LeafNode) and path[: len(under)] == under:
            yield path, node, val


def get(raw, path):
    cur = raw
    for k in path:
        cur = cur[k]
    return cur


def set_at(raw, path, value):
    get(raw, path[:-1])[path[-1]] = value


def delete_at(raw, path):
    parent = get(raw, path[:-1])
    if isinstance(parent, list):
        parent.pop(path[-1])
    else:
        del parent[path[-1]]


def is_key(node) -> bool:
    parent = node.data_parent()
    return isinstance(parent, sn.ListNode) and node.qual_name in parent.keys


def render_path(dm, raw, path) -> str:
    """'/mod:cont/list[key=val]/leaf' with key predicates instead of indices."""
    out, snode, cur = [], dm.schema, raw
    for k in path:
        if isinstance(k, int):
            entry = cur[k]
            keys = [snode.get_data_child(*kq) for kq in snode.keys]
            preds = "".join(f"[{kn.iname()}={json.dumps(entry.get(kn.iname()))}]" for kn in keys if kn)
            out[-1] += preds or f"[{k}]"
            cur = entry
        else:
            snode = child_schema(snode, k) if snode is not None else None
            out.append(k)
            # The last element may be a leaf the change adds (not yet in raw).
            cur = cur.get(k) if isinstance(cur, dict) else None
    return "/" + "/".join(out)
