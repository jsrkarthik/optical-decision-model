"""Label configs with yangson and name the violated constraint (task 3.1/3.2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from yangson import datatype as dt
from yangson.enumerations import ContentType
from yangson.exceptions import (RawMemberError, RawTypeError, SchemaError, SemanticError,
                                ValidationError, YangsonException, YangTypeError)

# Constraint names used in labels and statistics.
VALID = "none"
CONSTRAINTS = ("range", "length", "pattern", "enum", "identity", "type", "type_mismatch",
               "unknown_member", "mandatory", "leafref", "must", "when_or_choice",
               "cardinality", "unique", "schema")


@dataclass(frozen=True)
class Check:
    valid: bool
    constraint: str            # VALID when valid
    tag: str = ""
    message: str = ""
    path: tuple = ()           # raw path of the offending instance
    validator_error: bool = False   # yangson itself failed; exclude the sample


def _inst_path(inst) -> tuple:
    p = getattr(inst, "path", ())
    return tuple(p() if callable(p) else p)


def _base_type(t):
    while isinstance(t, dt.LeafrefType):
        t = t.ref_type
    return t


def _classify_type_error(e: YangTypeError) -> str:
    msg = (e.message or "").lower()
    t = _base_type(getattr(e.instance.schema_node, "type", None))
    if isinstance(t, dt.NumericType):
        return "range" if "range" in msg or t.range is not None else "type"
    if isinstance(t, dt.EnumerationType):
        return "enum"
    if isinstance(t, dt.IdentityrefType):
        return "identity"
    if isinstance(t, dt.StringType):
        # Decide from the value: leafref errors carry no message from the target type.
        val = getattr(e.instance, "value", None)
        if isinstance(val, str) and t.length is not None and len(val) not in t.length:
            return "length"
        if not isinstance(val, str):
            return "type"
        return "pattern"
    if isinstance(t, dt.BinaryType):
        return "length"
    return "type"


def _classify_semantic(e: SemanticError) -> str:
    tag = e.tag or ""
    if tag == "instance-required":
        return "leafref"
    if tag in ("too-few-elements", "too-many-elements"):
        return "cardinality"
    if tag.startswith(("non-unique-key", "data-not-unique", "repeated-leaf-list-value")):
        return "unique"
    return "must"


def _classify_schema(e: SchemaError) -> str:
    tag = e.tag or ""
    if tag.endswith("missing-data"):
        return "mandatory"
    if tag.endswith("member-not-allowed"):
        return "when_or_choice"
    return "schema"


def check(dm, raw: dict) -> Check:
    try:
        inst = dm.from_raw(raw)
    except RawTypeError as e:
        return Check(False, "type_mismatch", "raw-type", str(e), _ptr_to_path(e.path))
    except RawMemberError as e:
        return Check(False, "unknown_member", "raw-member", str(e), _ptr_to_path(e.path))
    except YangsonException as e:
        return Check(False, "schema", type(e).__name__, str(e)[:300], (), validator_error=True)
    try:
        inst.validate(ctype=ContentType.config)
    except YangTypeError as e:
        return Check(False, _classify_type_error(e), e.tag or "", e.message or "", _inst_path(e.instance))
    except SemanticError as e:
        return Check(False, _classify_semantic(e), e.tag or "", e.message or "", _inst_path(e.instance))
    except SchemaError as e:
        return Check(False, _classify_schema(e), e.tag or "", e.message or "", _inst_path(e.instance))
    except ValidationError as e:
        return Check(False, "schema", e.tag or "", e.message or "", _inst_path(e.instance))
    except (YangsonException, RecursionError, TypeError, ValueError, KeyError) as e:
        return Check(False, "schema", type(e).__name__, str(e)[:300], (), validator_error=True)
    return Check(True, VALID)


def _ptr_to_path(ptr: Optional[str]) -> tuple:
    if not ptr:
        return ()
    parts = []
    for p in str(ptr).strip("/").split("/"):
        p = p.replace("~1", "/").replace("~0", "~")
        parts.append(int(p) if p.isdigit() else p)
    return tuple(parts)
