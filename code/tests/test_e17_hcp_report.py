"""Tests of code/e17_hcp_report.py on synthetic targets.csv blocks and a hand-made SW frame (no experiment).

1. row_numbers uses e17_select's numbers: coverage cells equal e17_select.admin_numbers, the ratio to SW equals
   e17_select.ratio_stats on the same rows, M* / M* is 1 with log 0, nominal follows e11_dev._nominal, the mean width
   and interval score are the means of the per-deployment values.
2. completeness: a complete synthetic pool passes; a missing deployment, a missing row variant and missing SW
   deployments are reported.
3. self_check: equal to an entry written by e17_select's own long-table code; a changed value is reported.
4. Argument guards: --allow-incomplete into evidence/ and an --out that would overwrite the selection files exit 2.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_hcp_report.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_dev as e11
import e11_vs_opponents as vo
import e13_admin_report as e13r
import e17_hcp_report as hr
import e17_select as e17s

NETS = {"aqi437": 4, "aqs_pm25": 5, "aurn_pm25": 3}  # deployments per network (synthetic, not the real counts)
N_SENSORS = 3


def _targets(rng: np.random.Generator, variants: tuple[str, ...], skip: tuple[str, int] | None = None
             ) -> pd.DataFrame:
    rows = []
    for net, n_dep in NETS.items():
        for dep in range(1000, 1000 + n_dep):
            if skip == (net, dep):
                continue
            for base in e11.BASES:
                for k, var in enumerate(variants):
                    for sensor in range(N_SENSORS):
                        w = 1.0 + 0.1 * k + rng.random()
                        rows.append({"dataset": net, "scheme": "cluster", "deploy": dep, "sensor": sensor,
                                     "base": base, "variant": var, "cov": rng.uniform(0.8, 1.0), "width": w,
                                     "is": w * rng.uniform(1.1, 1.6), "n_pairs": 50, "q0": 1.0, "kappa": 1.0,
                                     "mu": np.nan, "log_d1": 0.0, "n_dom": 0, "flag": 0, "m": np.nan})
    return pd.DataFrame(rows, columns=list(e11.TARGET_COLUMNS))


def _write_pool(root: Path, t: pd.DataFrame) -> None:
    for (net, dep), g in t.groupby(["dataset", "deploy"]):
        d = root / f"{net}_cluster_{dep}_{dep + 1}"
        d.mkdir(parents=True)
        g.to_csv(d / "targets.csv", index=False)
        pd.DataFrame([{"dataset": net, "scheme": "cluster", "deploy": dep}]).to_csv(d / "deploy.csv", index=False)
        (d / "failures.csv").write_text("dataset,scheme,deploy,error\n")


def _sw(rng: np.random.Generator, drop: str | None = None) -> pd.DataFrame:
    rows = []
    for net, n_dep in NETS.items():
        if net == drop:
            continue
        for dep in range(1000, 1000 + n_dep):
            for base in e11.BASES:
                rows.append({"dataset": net, "scheme": "cluster", "base": base, "source": "heavy",
                             "method": e17s.SW, "score": "abs", "predictor": vo.SNAP_PREDICTOR, "deploy": dep,
                             "cov": 0.88, "loc_all": np.nan, "width": 1.5, "inf_pairs": 0.0,
                             "is": 2.0 + rng.random(), "is_mean": np.nan, "n_pairs": 150.0, "n_times": np.nan})
    return pd.DataFrame(rows, columns=vo.COLUMNS)


def _units() -> pd.DataFrame:
    return pd.DataFrame([{"dataset": net, "deploy": dep, "unit_type": "x", "unit_id": str(dep), "n_targets": N_SENSORS,
                          "n_observed": 10} for net, n in NETS.items() for dep in range(1000, 1000 + n)],
                        columns=e13r.UNIT_COLUMNS)


def _inputs(tmp: Path, t: pd.DataFrame, sw: pd.DataFrame) -> e17s.Inputs:
    _write_pool(tmp / "fam", t)
    fam = e17s.load_pool("fam", [tmp / "fam"], e13r.admin_mask)
    empty = e17s.PoolData("admin", (), pd.DataFrame(columns=list(e11.TARGET_COLUMNS)),
                          pd.DataFrame(columns=e13r.KEY), pd.DataFrame(columns=[*e13r.KEY, "error"]))
    return e17s.Inputs(empty, fam, empty, sw, _units(), {"fam": frozenset()})


@pytest.fixture
def inp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> e17s.Inputs:
    monkeypatch.setattr(e17s, "NET_EXPECTED", dict(NETS))
    rng = np.random.default_rng(0)
    return _inputs(tmp_path, _targets(rng, hr.ROWS), _sw(rng))


def test_row_numbers_use_select_functions(inp: e17s.Inputs) -> None:
    m = hr.row_numbers(inp, hr.MSTAR)
    cells, ratio, eq = e17s.admin_numbers(inp, "fam", hr.MSTAR)
    assert m.cells == cells and m.ratio_sw == ratio and m.ratio_sw_eq == eq
    for n in e17s.NETS:
        assert m.ratio_m[n]["ratio_gm"] == 1.0 and m.ratio_m[n]["ratio_logmean"] == 0.0
        assert m.ratio_m[n]["ratio_n"] == NETS[n]
    assert m.ratio_m_eq == 0.0
    h = hr.row_numbers(inp, "hcp_jk")
    for n in e17s.NETS:
        a = e17s._rows(inp.fam.frame, n, "cluster", "krg", "hcp_jk")
        b = e17s._rows(inp.fam.frame, n, "cluster", "krg", hr.MSTAR)
        assert h.ratio_m[n] == e17s.ratio_stats(a, b, frozenset())
    for c in e17s.ADMIN_CELLS:
        rows = e17s._rows(inp.fam.frame, c[0], "cluster", c[1], "hcp_jk")
        assert h.width[c] == float(np.mean(rows["width"])) and h.isc[c] == float(np.mean(rows["is"]))
        covs = rows["cov"].to_numpy(dtype=np.float64)
        assert h.nominal[c] == e11._nominal(covs)[0]
        assert h.cells[c]["n_deploy"] == NETS[c[0]]
    assert math.isfinite(h.ratio_sw_eq) and math.isfinite(h.ratio_m_eq)


def test_completeness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e17s, "NET_EXPECTED", dict(NETS))
    rng = np.random.default_rng(1)
    full = _inputs(tmp_path / "a", _targets(rng, hr.ROWS), _sw(rng))
    assert hr.completeness(full) == []
    part = _inputs(tmp_path / "b", _targets(rng, hr.ROWS[:-1], skip=("aqs_pm25", 1002)), _sw(rng, drop="aurn_pm25"))
    lines = hr.completeness(part)
    assert any("`aqs_pm25`: 1 deployment(s) missing" in s for s in lines)
    assert any("loo_global_sc" in s for s in lines)
    assert any(s.startswith("`sw` · `aurn_pm25`") for s in lines)


def test_self_check(inp: e17s.Inputs, tmp_path: Path) -> None:
    m = hr.row_numbers(inp, hr.MSTAR)
    rows = e17s._entry_rows(hr.MSTAR_ENTRY, "candidate", "fam", hr.MSTAR, inp, False)
    rows.append({**dict.fromkeys(e17s.LONG_COLUMNS, ""), "entry": "selection", "metric": "kind", "value": "M*"})
    csv_path = tmp_path / "sel.csv"
    pd.DataFrame(rows, columns=e17s.LONG_COLUMNS).to_csv(csv_path, index=False, float_format="%.6g")
    assert hr.self_check(m, csv_path) == []
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    i = df.index[(df["source"] == "fam ÷ sw") & (df["dataset"] == "aqs_pm25") & (df["metric"] == "ratio_gm")][0]
    df.loc[i, "value"] = str(float(df.loc[i, "value"]) * (1 + 1e-9))
    df.to_csv(csv_path, index=False)
    diff = hr.self_check(m, csv_path)
    assert len(diff) == 1 and "aqs_pm25" in diff[0] and "ratio_gm" in diff[0]
    (tmp_path / "other.csv").write_text(",".join(e17s.LONG_COLUMNS) + "\n")
    assert hr.self_check(m, tmp_path / "other.csv") != []


def test_argument_guards(tmp_path: Path) -> None:
    assert hr.main(["--fam", str(tmp_path), "--allow-incomplete", "--out", str(ROOT / "evidence" / "x_hcp.md")]) == 2
    sel = tmp_path / "sel.csv"
    assert hr.main(["--fam", str(tmp_path), "--selection-csv", str(sel), "--out", str(tmp_path / "sel.md")]) == 2


def test_rows() -> None:
    assert hr.ROWS == ("gam_t_global_f01", "gam_t_global_f01_gw", "hcp_jk", "gamma_global", "gam_nt_global",
                       "loo_global_sc")
    assert hr.MSTAR == "gam_t_global_f01"
