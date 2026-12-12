from collections import Counter

import pytest

from odm.softfail import LayoutError, build, plan, read_blocks
from odm.split import split_samples

HEADER = ('failure_description = "x"\n'
          '"Time stamp" "LP length (km)" "Laser current (mA)" "LP power (dBm)" "OSNR (dB)" "BER (dB)" "Failure type"\n')


def write(path, lengths, rows_per_block, swap_conditions=False, offset=0.0):
    lines = [HEADER]
    for lp, length in enumerate(lengths):
        for cond in range(4):
            c = (3 - cond) if swap_conditions and lp == 0 else cond
            for t in range(1, rows_per_block + 1):
                lines.append(f"{t} {length} {40 + c + offset} {-2 + 0.01 * t} {24.7 - c} {-267 + c} {c}\n")
    path.write_text("".join(lines))
    return path


@pytest.fixture
def files(tmp_path):
    lengths = [100, 200, 300, 400, 500, 600, 700, 800]
    return (write(tmp_path / "a_train_9.txt", lengths, 40),
            write(tmp_path / "a_test_3.txt", lengths, 20, offset=0.5))


def test_read_blocks_layout(files):
    blocks = list(read_blocks(files[0]))
    assert len(blocks) == 32
    assert [(lp, c) for lp, c, _, _ in blocks[:5]] == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
    assert len(blocks[0][3]) == 40


def test_wrong_condition_order_is_rejected(tmp_path):
    p = write(tmp_path / "bad_train.txt", [100, 200], 10, swap_conditions=True)
    with pytest.raises(LayoutError):
        list(read_blocks(p))


def test_plan_balances_classes_and_rotates_types():
    picks = [c for lp in range(6) for _, c in plan(lp, 2)]
    assert Counter(c == 0 for c in picks) == Counter({True: 12, False: 12})
    assert Counter(c for c in picks if c) == Counter({1: 4, 2: 4, 3: 4})


def test_build_balanced_and_grouped_by_length(files):
    samples, n_lp = build(list(files), window=10, per_class=2)
    assert n_lp == 8 and len(samples) == 8 * 4
    assert Counter(s.answer_idx for s in samples) == Counter({0: 16, 1: 16})
    assert {s.group_id for s in samples} == {f"len:{x}" for x in range(100, 900, 100)}
    assert len({s.id for s in samples}) == len(samples)
    assert "laser_current_ma: mean=" in samples[0].state_text
    assert samples[0].meta["features"]["length_km"] in range(100, 900, 100)


def test_build_is_deterministic(files):
    a, _ = build(list(files), window=10, per_class=2, seed=5)
    b, _ = build(list(files), window=10, per_class=2, seed=5)
    assert [s.id for s in a] == [s.id for s in b]


def test_files_must_agree_on_lengths(tmp_path):
    a = write(tmp_path / "x_train_1.txt", [100, 200], 20)
    b = write(tmp_path / "x_test_1.txt", [100, 999], 20)
    with pytest.raises(LayoutError, match="disagree"):
        build([a, b], window=5, per_class=2)


def test_window_longer_than_block_rejected(files):
    with pytest.raises(LayoutError):
        build(list(files), window=25, per_class=2)  # test-file blocks have 20 rows


def test_split_keeps_lengths_together(files):
    samples, _ = build(list(files), window=10, per_class=2)
    splits = split_samples(samples, seed=1)
    owner = {}
    for name, items in splits.items():
        for s in items:
            assert owner.setdefault(s.group_id, name) == name
