"""Pull public datasets automatically and report what could not be downloaded.

Usage:  python -m odm.ingest [--out data/raw] [--config datasets.yaml]

Writes, per dataset, PROVENANCE.json (source, date, sha256 of files, license).
Writes DATA_STATUS.md and data_status.json summarizing: OK / NEEDS_MANUAL / FAILED,
with the exact manual steps for anything not obtained.
Standard library + PyYAML only. Never uploads anything anywhere.
"""
import argparse
import datetime as dt
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import yaml

UA = {"User-Agent": "odm-ingest/0.1 (research)"}
TIMEOUT = 60


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read()


def http_download(url: str, dest: pathlib.Path) -> None:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r, dest.open("wb") as f:
        shutil.copyfileobj(r, f)


MARKER_FILES = {"PROVENANCE.json", "NEEDS_MANUAL.json"}


def files_in(d: pathlib.Path):
    return [p for p in d.rglob("*") if p.is_file() and ".git" not in p.parts]


def data_files_in(d: pathlib.Path):
    """Files that are actual data, not the markers this script writes itself."""
    return [p for p in files_in(d) if p.name not in MARKER_FILES]


def already_present(d: pathlib.Path) -> bool:
    return d.exists() and any(data_files_in(d))


def fetch_mendeley(ds, d: pathlib.Path):
    """Use Mendeley Data public API to list and download files."""
    did, ver = ds["mendeley_id"], ds.get("version", 1)
    url = (f"https://data.mendeley.com/public-api/datasets/{did}/files"
           f"?folder_id=root&version={ver}")
    listing = json.loads(http_get(url))
    if not isinstance(listing, list) or not listing:
        raise RuntimeError("Mendeley file listing was empty or unexpected")
    for item in listing:
        name = item.get("filename") or item.get("name")
        dl = (item.get("content_details") or {}).get("download_url")
        if not name or not dl:
            raise RuntimeError(f"Missing filename/download_url in listing entry: {item}")
        http_download(dl, d / pathlib.Path(name).name)


def extract_zip_stripped(zip_path: pathlib.Path, d: pathlib.Path) -> str:
    """Extract a GitHub archive, dropping its single top-level folder.
    Returns the zip comment (GitHub stores the commit SHA there)."""
    root = d.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = pathlib.PurePosixPath(info.filename).parts[1:]
            if not parts or info.is_dir():
                continue
            target = (d / pathlib.Path(*parts)).resolve()
            if root not in target.parents:
                raise RuntimeError(f"unsafe path in archive: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        return z.comment.decode("ascii", errors="ignore").strip()


def fetch_git(ds, d: pathlib.Path):
    if d.exists():
        shutil.rmtree(d)
    d.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("git"):
        subprocess.run(["git", "clone", "--depth", "1", ds["repo"], str(d)],
                       check=True, timeout=300, capture_output=True, text=True)
        return
    # No git: download the GitHub archive of the default branch.
    repo = ds["repo"].rstrip("/").removesuffix(".git")
    if not repo.startswith("https://github.com/"):
        raise RuntimeError("git is not installed and the repo is not on GitHub")
    d.mkdir(parents=True)
    tmp = d.parent / f".{ds['id']}.zip"
    try:
        http_download(f"{repo}/archive/HEAD.zip", tmp)
        commit = extract_zip_stripped(tmp, d)
    finally:
        tmp.unlink(missing_ok=True)
    if commit:
        (d / ".archive_commit").write_text(commit)


def fetch_http_files(ds, d: pathlib.Path):
    """Download an explicit list of files: base_url + name for each name in `files`."""
    base = ds["base_url"].rstrip("/") + "/"
    if not base.startswith("https://"):
        raise RuntimeError("base_url must be https")
    for name in ds["files"]:
        if "/" in name or "\\" in name or name.startswith("."):
            raise RuntimeError(f"invalid file name {name!r}")
        http_download(base + urllib.parse.quote(name), d / name)


def write_provenance(ds, d: pathlib.Path, status: str, note: str = ""):
    files = files_in(d) if d.exists() else []
    prov = {
        "id": ds["id"],
        "status": status,
        "source": ds.get("page") or ds.get("repo") or ds.get("portal"),
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "license_stated": ds.get("license", "unknown"),
        "license_verified": False,   # a human must flip this after reading the terms
        "citation": ds.get("citation", ""),
        "note": note,
        "files": [{"path": str(p.relative_to(d)), "bytes": p.stat().st_size,
                   "sha256": sha256_file(p)} for p in sorted(files)],
    }
    if ds["kind"] == "git" and (d / ".archive_commit").exists():
        prov["git_commit"] = (d / ".archive_commit").read_text().strip()
    elif ds["kind"] == "git" and d.exists():
        try:
            prov["git_commit"] = subprocess.run(
                ["git", "-C", str(d), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            pass
        lic = next((p for p in d.glob("LICENSE*")), None)
        if lic:
            prov["license_file_excerpt"] = lic.read_text(errors="ignore")[:400]
    d.mkdir(parents=True, exist_ok=True)
    (d / "PROVENANCE.json").write_text(json.dumps(prov, indent=2))
    return prov


def process(ds, out: pathlib.Path):
    d = out / ds["id"]
    res = {"id": ds["id"], "task": ds.get("task"), "optional": ds.get("optional", False),
           "kind": ds["kind"], "manual_steps": ds.get("manual_steps", []),
           "page": ds.get("page") or ds.get("repo"), "license": ds.get("license", "unknown")}
    # Manual-only datasets: use files if the user already placed them.
    if ds["kind"] == "manual":
        if already_present(d):
            (d / "NEEDS_MANUAL.json").unlink(missing_ok=True)
            write_provenance(ds, d, "OK", "files provided manually")
            res.update(status="OK", detail="found files placed manually")
        else:
            d.mkdir(parents=True, exist_ok=True)
            (d / "NEEDS_MANUAL.json").write_text(json.dumps(res, indent=2))
            res.update(status="NEEDS_MANUAL",
                       detail="no automatic download available for this source")
        return res
    # Automatic datasets
    if already_present(d):
        (d / "NEEDS_MANUAL.json").unlink(missing_ok=True)
        write_provenance(ds, d, "OK", "already present")
        res.update(status="OK", detail="already present (skipped download)")
        return res
    try:
        d.mkdir(parents=True, exist_ok=True)
        if ds["kind"] == "mendeley":
            fetch_mendeley(ds, d)
        elif ds["kind"] == "git":
            fetch_git(ds, d)
        elif ds["kind"] == "http_files":
            fetch_http_files(ds, d)
        else:
            raise RuntimeError(f"unknown kind {ds['kind']}")
        write_provenance(ds, d, "OK")
        res.update(status="OK", detail=f"{len(files_in(d))} files")
    except (urllib.error.URLError, subprocess.SubprocessError, RuntimeError,
            json.JSONDecodeError, OSError) as e:
        msg = getattr(e, "stderr", None) or str(e)
        msg = " ".join(str(msg).split())[:300]
        d.mkdir(parents=True, exist_ok=True)
        (d / "NEEDS_MANUAL.json").write_text(json.dumps({**res, "error": msg}, indent=2))
        res.update(status="NEEDS_MANUAL", detail=f"automatic download failed: {msg}")
    return res


def write_report(results, out: pathlib.Path):
    lines = ["# Data status", "",
             f"Generated {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} UTC", "",
             "| Dataset | Task | Status | Detail |", "|---|---|---|---|"]
    for r in results:
        opt = " (optional)" if r["optional"] else ""
        lines.append(f"| {r['id']}{opt} | {r['task']} | **{r['status']}** | {r['detail']} |")
    need = [r for r in results if r["status"] != "OK"]
    lines += ["", "## What you need to do by hand", ""]
    if not need:
        lines.append("Nothing. All datasets were obtained.")
    for r in need:
        lines += [f"### {r['id']}" + (" (optional)" if r["optional"] else ""),
                  f"- Source: {r['page']}",
                  f"- License as stated: {r['license']}"]
        lines += [f"- Step: {s}" for s in r["manual_steps"]]
        lines.append("")
    lines += ["## Reminder",
              "License fields are what the source page states. `license_verified` in each "
              "PROVENANCE.json is false until a human confirms the terms. Datasets with "
              "unverified licenses must not be redistributed."]
    (out / "DATA_STATUS.md").write_text("\n".join(lines))
    (out / "data_status.json").write_text(json.dumps(results, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="datasets.yaml")
    ap.add_argument("--out", default="data/raw")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(pathlib.Path(a.config).read_text())
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = [process(ds, out) for ds in cfg["datasets"]]
    write_report(results, out)
    print((out / "DATA_STATUS.md").read_text())
    required_missing = [r for r in results if r["status"] != "OK" and not r["optional"]]
    # Exit 0 even with missing items: the pipeline continues with what exists,
    # and the report tells the user what to supply.
    return 0 if not required_missing else 0


if __name__ == "__main__":
    sys.exit(main())
