"""Tests of code/e23_conf_predict.py on hand-made tables (no data directory is read).

1. country_codes inverts rules.country_number of a meta.json (number -> ISO code).
2. extrapolated counts, per base, the countries whose delta_mean lies below / above the x range of the network line
   of loo_global_sc and names them by code; values on the range ends count as inside.
3. unit_table replaces the state column of e17_conf_predict._unit_table by the country number and code.
4. write_csv writes "%.6f" (the format of e17_conf_predict.run_predict); compare_rows of e17_conf_predict finds the
   written table text-equal to itself and a one-cell change.
5. run_predict refuses to overwrite an existing output before computing anything.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e23_conf_predict.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e13_admin_predict as eap
import e17_conf_predict as ecp
import e23_conf_predict as p23


def _rules() -> pd.DataFrame:
    rows = []
    for base, lo, hi in (("krg", 0.0, 0.5), ("lr", 0.1, 0.4)):
        rows.append({"variant": "loo_global_sc", "rule": "line", "fit_on": "aqs_pm25", "base": base, "intercept": 0.9,
                     "slope": -0.1, "r2": 0.5, "n": 10, "r_lo": -0.02, "r_hi": 0.02, "x_min": lo, "x_max": hi})
    return pd.DataFrame(rows)


def _pred() -> pd.DataFrame:
    rows = []
    for base in ("krg", "lr"):
        for d, uid, x in ((1000, "59", -0.1), (1001, "60", 0.0), (1002, "61", 0.45), (1003, "65", 0.6)):
            row = {"dataset": "aqs_pm25", "deploy": d, "unit_type": "state", "unit_id": uid, "n_targets": 5,
                   "base": base, "delta_mean": x}
            for v in eap.VARIANTS:
                for pre in ("pred", "lo", "hi"):
                    row[f"{pre}_{v}"] = 0.85
            for v in eap.LINE_VARIANTS:
                for pre in ("pred", "lo", "hi"):
                    row[f"{pre}_pool_{v}"] = 0.84
            rows.append(row)
    return pd.DataFrame(rows)


def test_country_codes(tmp_path: Path) -> None:
    meta = tmp_path / "m.json"
    meta.write_text(json.dumps({"rules": {"country_number": {"AT": "59", "BA": "60"}}}))
    assert p23.country_codes(meta) == {"59": "AT", "60": "BA"}


def test_extrapolated() -> None:
    codes = {"59": "AT", "60": "BA", "61": "BE", "65": "CZ"}
    ex = p23.extrapolated(_pred(), _rules(), codes).set_index("base")
    assert ex.loc["krg", "n_below"] == 1 and ex.loc["krg", "below"] == "AT"
    assert ex.loc["krg", "n_above"] == 1 and ex.loc["krg", "above"] == "CZ"  # 0.0 is the range end: inside
    assert ex.loc["lr", "n_below"] == 2 and ex.loc["lr", "below"] == "AT, BA"
    assert ex.loc["lr", "n_above"] == 2 and ex.loc["lr", "above"] == "BE, CZ"
    assert set(ex["n_dep"]) == {4}


def test_unit_table() -> None:
    t = p23.unit_table(_pred(), {"59": "AT", "60": "BA", "61": "BE", "65": "CZ"})
    assert list(t["country_no"]) == ["59", "60", "61", "65"]
    assert list(t["country"]) == ["AT", "BA", "BE", "CZ"]
    assert "state" not in t.columns and np.allclose(t["krg_pred"], 0.85)


def test_write_csv_format(tmp_path: Path) -> None:
    pred = _pred()
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    p23.write_csv(pred, a)
    assert "0.850000" in a.read_text()
    r = ecp.compare_rows(a, a)
    assert r["text_equal"] and r["n_cells_differ"] == 0
    p23.write_csv(pred.assign(pred_loo_global_sc=np.where(pred["deploy"] == 1000, 0.851, 0.85)), b)
    r = ecp.compare_rows(b, a)
    assert not r["text_equal"] and r["n_cells_differ"] == 2  # KRG and LR rows of deployment 1000
    assert r["max_abs_diff"] == pytest.approx(0.001)


def test_run_predict_refuses_overwrite(tmp_path: Path) -> None:
    out = p23.Outputs.of(tmp_path / "x")
    out.csv.write_text("exists")
    with pytest.raises(FileExistsError):
        p23.run_predict("2024", tmp_path / "no_data", tmp_path / "no_splits", out, tmp_path / "no_meta.json", "cmd")
