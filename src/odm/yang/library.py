"""Stage YANG modules for yangson and build an RFC 7895 module library (task 3.1).

yangson finds modules as <name>@<revision>.yang and imports may pin a
revision-date, so every module is copied to a staging folder under its latest
revision. Sources are never modified.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

_HDR = re.compile(r"^\s*(module|submodule)\s+([\w\-.]+)\s*\{", re.M)
_REV = re.compile(r"^\s*revision\s+\"?(\d{4}-\d{2}-\d{2})", re.M)
_NS = re.compile(r"^\s*namespace\s+\"?([^\";\s]+)", re.M)
_BELONGS = re.compile(r"^\s*belongs-to\s+([\w\-.]+)", re.M)


@dataclass(frozen=True)
class ModuleFile:
    name: str
    kind: str          # module | submodule
    revision: str      # "" if the module has no revision statement
    namespace: str     # "" for submodules
    belongs_to: str    # "" for modules
    source: Path


def parse_header(path: Path) -> ModuleFile | None:
    text = path.read_text(encoding="utf-8", errors="replace")
    m = _HDR.search(text)
    if not m:
        return None
    revs = sorted(_REV.findall(text), reverse=True)
    ns = _NS.search(text)
    bel = _BELONGS.search(text)
    return ModuleFile(name=m.group(2), kind=m.group(1), revision=revs[0] if revs else "",
                      namespace=ns.group(1) if ns else "", belongs_to=bel.group(1) if bel else "",
                      source=path)


def scan(dirs) -> dict[str, ModuleFile]:
    found: dict[str, ModuleFile] = {}
    for d in dirs:
        for p in sorted(Path(d).rglob("*.yang")):
            mf = parse_header(p)
            if mf is None:
                continue
            prev = found.get(mf.name)
            if prev is None or mf.revision > prev.revision:
                found[mf.name] = mf
    return found


def staged_name(mf: ModuleFile) -> str:
    return f"{mf.name}@{mf.revision}.yang" if mf.revision else f"{mf.name}.yang"


def stage(modules: dict[str, ModuleFile], out_dir) -> Path:
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for mf in modules.values():
        shutil.copyfile(mf.source, out / staged_name(mf))
    return out


def yang_library(modules: dict[str, ModuleFile], implement=None) -> dict:
    """implement: module names to mark 'implement' (default: all modules)."""
    items = []
    for mf in sorted(modules.values(), key=lambda m: m.name):
        if mf.kind != "module":
            continue
        item = {"name": mf.name, "revision": mf.revision, "namespace": mf.namespace,
                "conformance-type": "implement" if implement is None or mf.name in implement else "import"}
        subs = [{"name": s.name, "revision": s.revision} for s in modules.values()
                if s.kind == "submodule" and s.belongs_to == mf.name]
        if subs:
            item["submodule"] = sorted(subs, key=lambda s: s["name"])
        items.append(item)
    return {"ietf-yang-library:modules-state": {"module-set-id": "odm", "module": items}}


def load_data_model(dirs, stage_dir, implement=None):
    """Return (yangson.DataModel, modules)."""
    from yangson import DataModel

    modules = scan(dirs)
    staged = stage(modules, stage_dir)
    lib = yang_library(modules, implement)
    (staged / "yang-library.json").write_text(json.dumps(lib, indent=1), encoding="utf-8")
    return DataModel(json.dumps(lib), [str(staged)]), modules
