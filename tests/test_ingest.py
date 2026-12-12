import zipfile

import pytest

from odm import ingest


def test_marker_files_do_not_count_as_data(tmp_path):
    (tmp_path / "NEEDS_MANUAL.json").write_text("{}")
    (tmp_path / "PROVENANCE.json").write_text("{}")
    assert not ingest.already_present(tmp_path)
    (tmp_path / "real.yang").write_text("module x {}")
    assert ingest.already_present(tmp_path)


def test_manual_dataset_with_only_marker_is_needs_manual(tmp_path):
    ds = {"id": "m", "kind": "manual", "task": "T"}
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "NEEDS_MANUAL.json").write_text("{}")
    assert ingest.process(ds, tmp_path)["status"] == "NEEDS_MANUAL"


def test_manual_dataset_with_files_clears_stale_marker(tmp_path):
    ds = {"id": "m", "kind": "manual", "task": "T"}
    d = tmp_path / "m"
    d.mkdir()
    (d / "NEEDS_MANUAL.json").write_text("{}")
    (d / "data.nc").write_bytes(b"x")
    assert ingest.process(ds, tmp_path)["status"] == "OK"
    assert not (d / "NEEDS_MANUAL.json").exists()


def test_extract_zip_strips_top_folder_and_returns_comment(tmp_path):
    zp = tmp_path / "a.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("repo-abc/LICENSE", "Apache")
        z.writestr("repo-abc/models/x.yang", "module x {}")
        z.comment = b"abc123"
    out = tmp_path / "out"
    out.mkdir()
    assert ingest.extract_zip_stripped(zp, out) == "abc123"
    assert (out / "models" / "x.yang").read_text() == "module x {}"


def test_extract_zip_rejects_path_traversal(tmp_path):
    zp = tmp_path / "evil.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("repo/../../escape.txt", "x")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(RuntimeError, match="unsafe"):
        ingest.extract_zip_stripped(zp, out)
