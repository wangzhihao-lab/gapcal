"""Tests of code/e17_conf_predict.py on hand-made tables.

1. only_dataset sets e13_admin_predict.ADMIN_DATASETS to ("aqs_pm25",) inside and restores it after, also on error;
   run_predict carries it as a decorator.
2. compare_rows: two CSVs with the same AQS rows in different order and a differing aqi437 row are text-equal on
   AQS (order_equal False); changing one AQS cell from 0.900000 to 0.900001 gives one differing cell and
   max |diff| 1e-6.
3. mean_table: two deployments, KRG pred_loo_global_sc (0.80, 0.90) -> mean 0.85, one below 0.85; the 5 env
   version (0.70, 0.86) -> 0.78, one below; the constant variants have only the network version.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_conf_predict.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e13_admin_predict as eap
import e17_conf_predict as cp


def test_only_dataset_restores() -> None:
    before = eap.ADMIN_DATASETS
    with cp.only_dataset("aqs_pm25"):
        assert eap.ADMIN_DATASETS == ("aqs_pm25",)
    assert eap.ADMIN_DATASETS == before
    with pytest.raises(RuntimeError), cp.only_dataset("aqs_pm25"):
        raise RuntimeError("x")
    assert eap.ADMIN_DATASETS == before


def _write(path: Path, rows: list[list[str]]) -> None:
    head = "dataset,deploy,unit_type,unit_id,base,pred_loo_global_sc\n"
    path.write_text(head + "".join(",".join(r) + "\n" for r in rows))


def test_compare_rows(tmp_path: Path) -> None:
    a1 = ["aqs_pm25", "1000", "state", "01", "krg", "0.900000"]
    a2 = ["aqs_pm25", "1000", "state", "01", "lr", "0.800000"]
    ref, new, bad = tmp_path / "ref.csv", tmp_path / "new.csv", tmp_path / "bad.csv"
    _write(ref, [["aqi437", "1000", "city", "1", "krg", "0.5"], a1, a2])
    _write(new, [a2, a1])
    r = cp.compare_rows(new, ref)
    assert r["text_equal"] and r["n_cells_differ"] == 0 and r["n_new"] == r["n_ref"] == 2
    assert not r["order_equal"]
    _write(bad, [a1[:-1] + ["0.900001"], a2])
    r = cp.compare_rows(bad, ref)
    assert not r["text_equal"] and r["n_cells_differ"] == 1
    assert r["max_abs_diff"] == pytest.approx(1e-6)


def test_mean_table() -> None:
    rows = []
    for base in ("krg", "lr"):
        for d, (p, pp) in enumerate([(0.80, 0.70), (0.90, 0.86)]):
            r = {"dataset": "aqs_pm25", "deploy": 1000 + d, "base": base}
            for v in eap.VARIANTS:
                r.update({f"pred_{v}": p, f"lo_{v}": p - 0.02, f"hi_{v}": p + 0.02})
            for v in eap.LINE_VARIANTS:
                r.update({f"pred_pool_{v}": pp, f"lo_pool_{v}": pp - 0.05, f"hi_pool_{v}": pp + 0.05})
            rows.append(r)
    mt = cp.mean_table(pd.DataFrame(rows))
    k = mt[(mt["base"] == "krg") & (mt["variant"] == "loo_global_sc")].set_index("version")
    assert k.loc["network", "mean_pred"] == pytest.approx(0.85) and k.loc["network", "n_lt85"] == 1
    assert k.loc["5 env", "mean_pred"] == pytest.approx(0.78) and k.loc["5 env", "n_lt85"] == 1
    assert k.loc["network", "mean_lo"] == pytest.approx(0.83)
    c = mt[(mt["base"] == "lr") & (mt["variant"] == "t_gbm")]
    assert list(c["version"]) == ["network"]
    assert len(mt) == 2 * (len(eap.VARIANTS) + len(eap.LINE_VARIANTS))
