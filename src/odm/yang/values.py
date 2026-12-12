"""Generate type-valid raw (RFC 7951 JSON) values for yangson data types."""
from __future__ import annotations

import base64
import decimal
import string

import rstr
from yangson import datatype as dt


class Unsupported(Exception):
    """No value can be generated for this type (e.g. instance-identifier)."""


class Deferred(Exception):
    """Leafref: value must come from an existing target, filled in later."""


_RAW_AS_STRING = (dt.Int64Type, dt.Uint64Type)


def intervals(t):
    if t.range is not None:
        return [list(r) for r in t.range.intervals]
    return [list(t._range)]


def to_raw_number(t, v):
    if isinstance(t, dt.Decimal64Type):
        return t.canonical_string(decimal.Decimal(v).quantize(t._epsilon))
    return str(int(v)) if isinstance(t, _RAW_AS_STRING) else int(v)


class ValueGen:
    def __init__(self, dm, rng, max_tries: int = 25):
        self.dm = dm
        self.rng = rng
        self.rs = rstr.Rstr(rng)
        self.max_tries = max_tries

    def identities(self, t: dt.IdentityrefType) -> list[str]:
        ids = self.dm.schema_data.derived_from_all(t.bases)
        return sorted(f"{q[1]}:{q[0]}" for q in ids)

    def value(self, t):
        rng = self.rng
        if isinstance(t, dt.LeafrefType):
            raise Deferred()
        if isinstance(t, dt.BooleanType):
            return rng.choice([True, False])
        if isinstance(t, dt.EmptyType):
            return [None]
        if isinstance(t, dt.EnumerationType):
            if not t.enum:
                raise Unsupported("empty enumeration")
            return rng.choice(sorted(t.enum))
        if isinstance(t, dt.IdentityrefType):
            ids = self.identities(t)
            if not ids:
                raise Unsupported("no derived identities")
            return rng.choice(ids)
        if isinstance(t, dt.BitsType):
            names = sorted(t.bit)
            if not names:
                raise Unsupported("no bits")
            return " ".join(sorted(rng.sample(names, rng.randint(1, min(2, len(names))))))
        if isinstance(t, dt.Decimal64Type):
            r = rng.choice(intervals(t))
            lo, hi = decimal.Decimal(r[0]), decimal.Decimal(r[-1])
            clo, chi = max(lo, decimal.Decimal(-1000)), min(hi, decimal.Decimal(1000))
            if clo <= chi:  # prefer realistic magnitudes when the interval allows
                lo, hi = clo, chi
            v = lo + (hi - lo) * decimal.Decimal(str(rng.random()))
            return to_raw_number(t, v)
        if isinstance(t, dt.IntegralType):
            r = rng.choice(intervals(t))
            lo, hi = int(r[0]), int(r[-1])
            # Prefer small, realistic numbers inside the allowed interval.
            if hi >= 0:
                start = max(lo, 0)
                end = min(hi, start + 1000)
            else:
                start, end = max(lo, hi - 1000), hi
            return to_raw_number(t, rng.randint(start, end))
        if isinstance(t, dt.StringType):
            return self.string(t)
        if isinstance(t, dt.BinaryType):
            return base64.b64encode(bytes(rng.randrange(256) for _ in range(4))).decode()
        if isinstance(t, dt.UnionType):
            members = list(t.types)
            rng.shuffle(members)
            for m in members:
                if isinstance(m, dt.LeafrefType):
                    continue
                try:
                    v = self.value(m)
                except (Unsupported, Deferred):
                    continue
                return v
            raise Unsupported("no usable union member")
        raise Unsupported(type(t).__name__)

    def _from_pattern(self, p) -> str | None:
        # Try the compiled (Python) regex, then the original XSD pattern text.
        for src in (getattr(getattr(p, "regex", None), "pattern", None), getattr(p, "pattern", None)):
            if not isinstance(src, str):
                continue
            try:
                return self.rs.xeger(src)
            except Exception:  # rstr cannot parse some XSD-derived regexes
                continue
        # Last resort: short random strings tested against the type.
        return "".join(self.rng.choice(string.ascii_lowercase + string.digits)
                       for _ in range(self.rng.randint(1, 8)))

    def string(self, t: dt.StringType) -> str:
        pos = [p for p in t.patterns if not p.invert_match]
        for _ in range(self.max_tries):
            if pos:
                v = self._from_pattern(self.rng.choice(pos))
                if v is None:
                    continue
            else:
                lo, hi = (0, 12)
                if t.length is not None:
                    r = self.rng.choice(t.length.intervals)
                    lo, hi = int(r[0]), int(min(r[-1], max(r[0], 12)))
                n = self.rng.randint(max(lo, 1) if hi >= 1 else 0, max(hi, lo))
                v = "".join(self.rng.choice(string.ascii_lowercase + string.digits) for _ in range(n))
            if v in t:
                return v
        raise Unsupported("could not satisfy string restrictions")
