import math

import pytest

from odm.summarize import summarize_series, summarize_window


def test_hand_computed_values():
    # values 1,2,3,4 -> mean 2.5, slope 1, delta 3; nominal [1.5, 3.5] -> 2 of 4 out
    line = summarize_series("x", [1, 2, 3, 4], unit="dB", nominal=(1.5, 3.5))
    assert line == ("x: mean=2.5 dB min=1 dB max=4 dB slope=1 dB/step delta=3 dB "
                    "out_of_range=50% (n=4)")


def test_missing_values_reported():
    line = summarize_series("x", [1.0, math.nan, None, 3.0])
    assert "(n=2, missing=2)" in line and "mean=2" in line


def test_empty_series():
    assert summarize_series("x", [math.nan]) == "x: no data (missing=1)"


def test_deterministic_and_order_independent():
    a = [{"name": "b", "values": [1, 2]}, {"name": "a", "values": [3, 1]}]
    assert summarize_window(a) == summarize_window(list(reversed(a)))
    assert summarize_window(a).splitlines()[0].startswith("a:")


def test_unknown_version_rejected():
    with pytest.raises(ValueError):
        summarize_series("x", [1], version="v9")
