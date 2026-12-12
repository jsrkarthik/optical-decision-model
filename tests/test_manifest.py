import json

import pytest

from odm.manifest import build_manifest, git_commit, hash_data_dir, sha256_file
from odm.recipe import from_dict


@pytest.fixture
def recipe():
    return from_dict(
        {"name": "t", "seed_list": [1, 2], "backbone": {"hf_id": "org/m"}, "tasks": ["T2_qot"]}
    )


def test_sha256_known_value(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_hash_data_dir_is_relative_and_sorted(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x.txt").write_bytes(b"abc")
    (tmp_path / "y.txt").write_bytes(b"abc")
    hashes = hash_data_dir(tmp_path)
    assert list(hashes) == ["d/x.txt", "y.txt"]


def test_git_commit_never_raises(tmp_path):
    assert isinstance(git_commit(tmp_path), str)


def test_manifest_roundtrip(tmp_path, recipe):
    m = build_manifest(recipe, 1, {"f": "h"}, "ml.g5.2xlarge", 12.5, 0.4, cwd=tmp_path)
    out = m.write(tmp_path / "runs" / "r1" / "manifest.json")
    data = json.loads(out.read_text())
    assert data["recipe_hash"] == recipe.hash()
    assert data["seed"] == 1
    assert data["data_hashes"] == {"f": "h"}
    assert {"git_commit", "instance", "runtime_s", "est_cost_usd", "versions"} <= set(data)
    assert m.hash() == m.hash()


def test_seed_must_be_in_recipe(recipe):
    with pytest.raises(ValueError, match="seed"):
        build_manifest(recipe, 99, {}, "x", 1, 1)


def test_negative_cost_rejected(recipe):
    with pytest.raises(ValueError):
        build_manifest(recipe, 1, {}, "x", 1, -1)
