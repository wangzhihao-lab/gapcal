"""Tests of code/e24_block_levels.py (block edges and per-block statistics of valid readings).

Run: .venv/bin/python -I -m pytest -q code/tests/test_e24_block_levels.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import e24_block_levels as bl


def test_block_edges_leap_year_matches_time_record() -> None:
    # The edges recorded in e20_time.json of the European network (8784 hourly steps).
    assert bl.block_edges(8784) == [4392, 5124, 5856, 6588, 7320, 8052, 8784]


def test_block_edges_cover_second_half_without_gaps() -> None:
    edges = bl.block_edges(8760)
    assert edges[0] == 4380
    assert edges[-1] == 8760
    assert len(edges) == bl.N_BLOCKS + 1
    assert all(b > a for a, b in itertools.pairwise(edges))


def test_block_levels_use_only_valid_readings() -> None:
    values = np.arange(24, dtype=float).reshape(12, 2)
    valid = np.ones_like(values, dtype=bool)
    valid[7, 1] = False  # reading 15 is not valid
    values[7, 1] = 1.0e9  # and must not enter any statistic
    rows = bl.block_levels(values, valid, [6, 8, 12])
    assert [r["n"] for r in rows] == [3, 8]
    assert rows[0]["mean"] == (12 + 13 + 14) / 3
    assert rows[0]["median"] == 13
    assert rows[1]["mean"] == sum(range(16, 24)) / 8
    assert (rows[0]["lo"], rows[0]["hi"]) == (6, 8)
