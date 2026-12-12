import datetime as dt
import itertools

import pytest

from odm import footprint as F
from odm.snapshot import make_snapshot, tree_hash, verify


def test_snapshot_and_verify(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "test.jsonl").write_text("{}\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    snap = make_snapshot(["bench"], "src", now=dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc))
    assert snap["created_utc"] == "2026-01-01T00:00:00+00:00"
    assert verify(snap, "src") == []
    (tmp_path / "bench" / "test.jsonl").write_text("{changed}\n")
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    problems = verify(snap, "src")
    assert any("test.jsonl: changed" in p for p in problems)
    assert any("evaluator code" in p for p in problems)


def test_tree_hash_ignores_pycache(tmp_path):
    (tmp_path / "a.py").write_text("1")
    h = tree_hash(tmp_path)
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.py").write_text("junk")
    assert tree_hash(tmp_path) == h


def test_missing_benchmark_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        make_snapshot(["nope"], ".")


def fake_clock(step):
    c = itertools.count()
    return lambda: next(c) * step


def test_measure_uses_median_after_warmup():
    calls = []
    fp = F.measure(lambda b: calls.append(len(b)), list(range(10)), method="m", task="t",
                   hardware="cpu", batch_size=4, n_batches=5, warmup_batches=2,
                   clock=fake_clock(0.5))
    # each timed batch spans one clock step of 0.5 s
    assert len(calls) == 7 and all(n == 4 for n in calls)
    assert fp.latency_ms_median == pytest.approx(500)
    assert fp.latency_ms_per_decision == pytest.approx(125)
    assert fp.decisions_per_second == pytest.approx(8)
    assert fp.energy_j_per_1k is None and "not measured" in fp.energy_note


def test_measure_energy_when_reader_given():
    readings = iter([100.0, 140.0])
    fp = F.measure(lambda b: None, [1, 2], method="m", task="t", hardware="gpu",
                   batch_size=2, n_batches=10, warmup_batches=0,
                   energy_reader=lambda: next(readings), peak_memory_reader=lambda: 512.0)
    assert fp.energy_j_per_1k == pytest.approx(40 / 20 * 1000)
    assert fp.peak_memory_mb == 512.0 and fp.energy_note == "measured"


def test_usd_from_time():
    # $3.60/h, 10 decisions/s -> 1000 decisions take 100 s = $0.10
    assert F.usd_per_1k_from_time(10, 3.60) == pytest.approx(0.10)


def test_usd_from_tokens_with_cache():
    # 1000 decisions, 2M input (1M cached), 10k output
    usd = F.usd_per_1k_from_tokens(2_000_000, 10_000, 1000, usd_per_m_input=3.0,
                                   usd_per_m_output=15.0, cached_input_tokens=1_000_000,
                                   usd_per_m_cached=0.3)
    assert usd == pytest.approx(3.0 + 0.3 + 0.15)


def test_cached_cannot_exceed_input():
    with pytest.raises(ValueError):
        F.usd_per_1k_from_tokens(10, 0, 1, 1, 1, cached_input_tokens=11)


def test_model_size(tmp_path):
    (tmp_path / "w.bin").write_bytes(b"x" * 2_000_000)
    assert F.dir_size_mb(tmp_path) == pytest.approx(2.0)
