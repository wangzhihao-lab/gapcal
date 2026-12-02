"""Tests of code/e16_center_error.py on small synthetic inputs (no data files).

Run from the project root: .venv/bin/python -m pytest code/tests/test_e16_center_error.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e16_center_error as e16


def test_centre_errors_skips_invalid_pairs() -> None:
    """MAE and RMSE use only the kept pairs; NaN or huge values elsewhere do not enter."""
    resid = np.array([[1.0, -3.0, np.nan], [2.0, 1e9, -4.0]])
    keep = np.array([[True, True, False], [True, False, True]])
    n, mae, rmse = e16.centre_errors(resid, keep)
    assert n == 4
    assert mae == pytest.approx((1 + 3 + 2 + 4) / 4)
    assert rmse == pytest.approx(math.sqrt((1 + 9 + 4 + 16) / 4))


def test_centre_errors_no_pairs_and_bad_input() -> None:
    """No kept pair gives NaN; a non-finite kept residual or a shape mismatch raises."""
    n, mae, rmse = e16.centre_errors(np.ones((2, 2)), np.zeros((2, 2), dtype=bool))
    assert n == 0 and math.isnan(mae) and math.isnan(rmse)
    with pytest.raises(ValueError):
        e16.centre_errors(np.array([[np.nan]]), np.array([[True]]))
    with pytest.raises(ValueError):
        e16.centre_errors(np.ones((2, 2)), np.ones((2, 3), dtype=bool))


def test_rel_diff() -> None:
    """Equal values (inf included) give 0; one-sided inf gives inf."""
    assert e16.rel_diff(math.inf, math.inf) == 0.0
    assert e16.rel_diff(2.0, 2.0) == 0.0
    assert e16.rel_diff(1.0, math.inf) == math.inf
    assert e16.rel_diff(1.01, 1.0) == pytest.approx(0.01)


def _rows(vals: list[tuple[str, str, int, float, float, float]]) -> pd.DataFrame:
    rows = []
    for d, s, i, sw, krg, lr in vals:
        row = {"dataset": d, "scheme": s, "deploy": i, "mae_krg": krg, "mae_lr": lr}
        for c in e16.CENTRES:
            row[f"mae_{c}"] = sw
            row[f"rmse_{c}"] = 2 * sw
        row["rmse_krg"], row["rmse_lr"] = 2 * krg, 2 * lr
        rows.append(row)
    return pd.DataFrame(rows)


def test_cell_summary_pairs_ratios_within_deployment() -> None:
    """Ratios are taken row by row (same deployment), then geometric mean per cell; cells stay apart."""
    # cell A: ratios sw/krg = 2 and 0.5 -> geometric mean 1 (the ratio of the means would be 12/10.5 != 1)
    df = _rows([("a", "cluster", 30, 2.0, 1.0, 4.0), ("a", "cluster", 31, 10.0, 20.0, 5.0),
                ("b", "isolated", 30, 3.0, 1.0, 1.0)])
    cs = e16.cell_summary(df).set_index(["dataset", "scheme"])
    a = cs.loc[("a", "cluster")]
    assert a["n_deploy"] == 2
    assert a["ratio_sw_global_krg_gm"] == pytest.approx(1.0)
    assert a["ratio_sw_global_lr_gm"] == pytest.approx(math.sqrt(0.5 * 2.0))
    assert a["ratio_sw_global_krg_lo"] < 1.0 < a["ratio_sw_global_krg_hi"]
    assert a["mae_sw_snap_global"] == pytest.approx(6.0)
    b = cs.loc[("b", "isolated")]
    assert b["ratio_sw_global_krg_gm"] == pytest.approx(3.0)
    assert b["ratio_sw_global_krg_n"] == 1 and math.isnan(b["ratio_sw_global_krg_lo"])


def test_resume_skips_done_deployments(tmp_path: Path) -> None:
    """Tasks already in deploy.csv are skipped; the default range is the report set's first ten."""
    tasks = e16.build_tasks(["aqs_pm25", "aqi36"], ["cluster"], None, None)
    assert tasks[0] == ("aqs_pm25", "cluster", 10) and tasks[9] == ("aqs_pm25", "cluster", 19)
    assert tasks[10] == ("aqi36", "cluster", 30) and len(tasks) == 20
    assert e16.pending(tasks, e16.load_done(tmp_path)) == tasks
    _rows([("aqs_pm25", "cluster", 12, 1, 1, 1), ("aqi36", "cluster", 30, 1, 1, 1),
           ("aqi36", "isolated", 31, 1, 1, 1)]).to_csv(tmp_path / "deploy.csv", index=False)
    left = e16.pending(tasks, e16.load_done(tmp_path))
    assert len(left) == 18
    assert ("aqs_pm25", "cluster", 12) not in left and ("aqi36", "cluster", 30) not in left
    assert ("aqi36", "cluster", 31) in left
    assert e16.build_tasks(["aqi36"], ["isolated"], 5, 7) == [("aqi36", "isolated", 5), ("aqi36", "isolated", 6)]
