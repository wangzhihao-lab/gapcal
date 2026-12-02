"""Tests of code/e12_deficit_deciles_v3.py: the decile table with a variant argument equals the frozen one.

decile_table_v on a small synthetic long table must give, for the variants of e12_deficit_index.VARIANTS, exactly the
columns of e12_deficit_index.decile_table; compare_frames must catch a changed value and a NaN on one side only.

Run (from the project root):
    .venv/bin/python -I -m pytest code/tests/test_e12_deficit_deciles_v3.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
sys.path.insert(0, str(ROOT / "code"))
import e12_deficit_deciles_v3 as v3
import e12_deficit_index as edi


def _long_table(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for base in edi.BASES:
        d: dict[str, object] = {"base": base, "delta_loo": rng.normal(size=n), "delta_gam": rng.normal(size=n)}
        for v in v3.VARIANTS_V3:
            npairs = rng.integers(0, 50, size=n).astype(float)
            d[f"n_pairs_{v}"] = npairs
            d[f"cov_{v}"] = np.where(npairs > 0, rng.uniform(0.6, 1.0, size=n), np.nan)
            d[f"logk_{v}"] = np.where(npairs > 0, rng.normal(size=n), np.nan)
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("index", ["delta_loo", "delta_gam"])
def test_same_as_frozen_decile_table(index: str) -> None:
    t = _long_table()
    old = edi.decile_table(t, index)
    new = v3.decile_table_v(t, index, v3.VARIANTS_V3)
    pd.testing.assert_frame_equal(new[list(old.columns)], old)
    assert {f"cov_{v3.NEW}", f"loc_{v3.NEW}", f"logk_med_{v3.NEW}"} <= set(new.columns)


def test_compare_frames_flags_differences() -> None:
    a = pd.DataFrame({"k": [1, 2], "x": [0.5, np.nan]})
    assert v3.compare_frames(a, a.copy(), ["k"], ["x"]) == (2, 0.0)
    b = a.assign(x=[0.6, np.nan])
    assert v3.compare_frames(b, a, ["k"], ["x"])[1] == pytest.approx(0.1)
    c = a.assign(x=[0.5, 0.1])
    assert v3.compare_frames(c, a, ["k"], ["x"])[1] == float("inf")
    with pytest.raises(ValueError):
        v3.compare_frames(a.assign(k=[1, 3]), a, ["k"], ["x"])
