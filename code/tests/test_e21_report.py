"""Tests of code/e21_report.py on small stand-in run directories (tmp_path; no project run directory is read).

1. Settings: the ten one-at-a-time settings of e21_sens in order, their row labels from e21_sens' own values
   (iteration cap 100 / 400, leaves 7 / 31, neighbours 3 / 10); SKIP equals cloud/make_jobs_e20.E21_SKIP.
2. analyse_block end to end (AURN 2023 block, 12 deployments): coverage and paired ratio / difference to the frozen
   setting (a setting whose interval scores are 1.1 x the frozen ones has ratio 1.1 exactly); a failed deployment
   (failures.csv) is counted as failed, not missing; a deployment with neither output nor failure is missing and a
   problem; (AURN, fam025) is "not run" and its directory is not read; usage from e21_sens.json and, for the frozen
   setting, from deploy.csv and e21_sens.frozen_values().
3. usage_setting reports a wrong tag, a count that differs from deploy.csv and a deployment without a json entry.
4. reading_line: unchanged verdicts and ratios in the band; a changed verdict and a ratio outside the band are named;
   a cell with fewer than 2 deployments is "cannot be judged", not "changed".
5. render_sens: two panels of 11 rows, empty cells for the cell not run, -- for no result; long_table one line per cell.
6. check_cells_admin: equal once written with %.10g; a changed value is reported.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e21_report.py -q

"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
for _p in (CODE, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e21_report as e

BLK = e.BLOCKS[2]  # AURN 2023, dataset aurn_pm25, 12 deployments
DEPS = list(range(1000, 1012))
T_COLS = ["dataset", "scheme", "deploy", "sensor", "base", "variant", "cov", "width", "is", "n_pairs", "q0", "kappa",
          "mu", "log_d1", "n_dom", "flag", "m"]


def _chunk(root: Path, d: int, cov: float, is_: float, n_cal: int = 1000, n_masks: int = 11,
           info: dict | None = None, fail: bool = False) -> Path:
    c = root / f"aurn_pm25_cluster_{d}_{d + 1}"
    c.mkdir(parents=True)
    fails = pd.DataFrame(columns=["dataset", "scheme", "deploy", "error"])
    if fail:
        fails = pd.DataFrame({"dataset": ["aurn_pm25"], "scheme": ["cluster"], "deploy": [d], "error": ["boom"]})
        pd.DataFrame(columns=["dataset", "scheme", "deploy", "n_cal", "n_masks", "n_pseudo_units"]).to_csv(
            c / "deploy.csv", index=False)
        pd.DataFrame(columns=T_COLS).to_csv(c / "targets.csv", index=False)
    else:
        rows = [{"dataset": "aurn_pm25", "scheme": "cluster", "deploy": d, "sensor": s, "base": b,
                 "variant": e.VARIANT, "cov": cov, "width": 2.0, "is": is_ * (1 + 0.1 * (b == "lr")), "n_pairs": 100,
                 "q0": 1.0, "kappa": 1.0, "mu": np.nan, "log_d1": 1.0, "n_dom": 1, "flag": True, "m": np.nan}
                for s in (1, 2) for b in ("krg", "lr")]
        pd.DataFrame(rows, columns=T_COLS).to_csv(c / "targets.csv", index=False)
        pd.DataFrame({"dataset": ["aurn_pm25"], "scheme": ["cluster"], "deploy": [d], "n_cal": [n_cal],
                      "n_masks": [n_masks], "n_pseudo_units": [89], "gbm_raw_iter_krg": [140.0],
                      "gbm_raw_iter_lr": [150.0]}).to_csv(c / "deploy.csv", index=False)
    fails.to_csv(c / "failures.csv", index=False)
    if info is not None:
        (c / "e21_sens.json").write_text(json.dumps(info))
    return c


def _info(tag: str, deps: list[int], n_cal: int = 1000, fails: dict[int, str] | None = None) -> dict:
    s = next(x for x in e.all_settings() if x.tag() == tag)
    gp = e.e21.gbm_params(s)
    ent = {f"aurn_pm25|cluster|{d}": {"n_cal_used": n_cal, "n_fam_used": 11, "n_fam_stored": 11, "n_pseudo_units": 89,
                                       "gbm_max_iter": gp["max_iter"], "gbm_max_leaf_nodes": gp["max_leaf_nodes"],
                                       "k_feat_units": [e.e21.k_feat(s)], "k_feat_targets": [e.e21.k_feat(s)],
                                       "gbm_raw_iter_mean": {"krg": 100.0, "lr": 120.0}} for d in deps}
    return {"tag": tag, "variant": e.VARIANT, "deployments": ent,
            "failures": {f"aurn_pm25|cluster|{d}": err for d, err in (fails or {}).items()}}


@pytest.fixture()
def runs(tmp_path: Path) -> tuple[Path, Path]:
    fz, rr = tmp_path / "fam", tmp_path / "sens"
    covs = [0.88, 0.90, 0.92, 0.91, 0.93, 0.89, 0.90, 0.94, 0.92, 0.91, 0.90, 0.93]
    for d, c in zip(DEPS, covs, strict=True):
        _chunk(fz, d, c, 10.0)
        _chunk(rr / "iter050", d, c, 11.0, info=_info("iter050", [d]))  # ratio 1.1 everywhere
    for d, c in zip(DEPS[:-1], covs[:-1], strict=True):  # cal050: 1011 failed
        _chunk(rr / "cal050", d, c - 0.05, 10.0, n_cal=500, info=_info("cal050", [d], n_cal=500))
    _chunk(rr / "cal050", 1011, 0.0, 0.0, fail=True, info=_info("cal050", [], fails={1011: "ValueError"}))
    for d, c in zip(DEPS[:-1], covs[:-1], strict=True):  # nbr200: 1011 missing entirely
        _chunk(rr / "nbr200", d, c, 10.0, info=_info("nbr200", [d]))
    _chunk(rr / "fam025", 1000, 0.5, 1.0, info=_info("fam025", [1000]))  # must not be read
    return fz, rr


# ----------------------------------------------------------------------------- 1


def test_settings_and_labels() -> None:
    assert [s.tag() for s in e.SETTINGS] == ["cal050", "cal025", "fam050", "fam025", "iter050", "iter200", "depthm1",
                                             "depthp1", "nbr050", "nbr200"]
    lab = {s.tag(): e.label_of(s) for s in e.all_settings()}
    assert lab["frozen"] == "Frozen setting" and lab["iter050"] == "Iteration cap 100"
    assert lab["iter200"] == "Iteration cap 400" and lab["depthm1"] == "Leaves 7" and lab["depthp1"] == "Leaves 31"
    assert lab["nbr050"] == "Neighbors 3" and lab["nbr200"] == "Neighbors 10"
    assert lab["cal025"] == "Calibration times, quarter" and lab["fam050"] == "Regions in the family, half"
    try:
        import make_jobs_e20
    except ImportError:
        pytest.skip("cloud/make_jobs_e20.py not importable")
    assert e.SKIP == make_jobs_e20.E21_SKIP


# ----------------------------------------------------------------------------- 2


def test_analyse_block(runs: tuple[Path, Path]) -> None:
    fz, rr = runs
    cells, reads, problems = e.analyse_block(BLK, rr, fz)
    by = {(c.base, c.tag): c for c in cells}
    assert len(cells) == 2 * 11
    f = by[("krg", "frozen")]
    assert f.status == "ok" and f.stats["n_deploy"] == 12 and f.stats["ratio_gm"] == 1.0
    assert f.usage.n_cal == [1000] * 12 and f.usage.iter_cap == [200] * 12 and f.usage.leaves == [15] * 12
    assert f.usage.iter_mean["lr"] == pytest.approx(150.0)
    it = by[("krg", "iter050")]
    assert it.stats["ratio_gm"] == pytest.approx(1.1) and it.stats["ratio_n"] == 12
    assert it.stats["diff_pp"] == pytest.approx(0.0, abs=1e-9)
    assert it.usage.iter_cap == [100] * 12 and it.usage.iter_mean["krg"] == pytest.approx(100.0)
    cal = by[("lr", "cal050")]
    assert cal.failed == {1011: "ValueError"} and cal.missing == [] and cal.stats["n_deploy"] == 11
    assert cal.stats["diff_pp"] == pytest.approx(-5.0)
    assert set(cal.usage.n_cal) == {500}
    nb = by[("krg", "nbr200")]
    assert nb.missing == [1011] and not nb.failed
    assert any("nbr200 · KRG: missing deployment 1011" in p for p in problems)
    assert not any("cal050" in p for p in problems)
    assert by[("krg", "fam025")].status == "not run" and any("fam025: not run by design 2.1, item 1 (1 block in the directory, not read)" in r
                                                             for r in reads)
    assert by[("krg", "cal025")].status == "no result" and any("cal025 · KRG: no result" in p for p in problems)


# ----------------------------------------------------------------------------- 3


def test_usage_setting_checks(tmp_path: Path) -> None:
    c1 = _chunk(tmp_path / "x", 1000, 0.9, 1.0, info=_info("iter200", [1000]))  # wrong tag for directory "iter050"
    _chunk(tmp_path / "x", 1001, 0.9, 1.0, n_cal=999, info=_info("iter050", [1001]))
    _chunk(tmp_path / "x", 1002, 0.9, 1.0, info=_info("iter050", []))
    u, fails = e.usage_setting(sorted((tmp_path / "x").iterdir()), "aurn_pm25", "iter050")
    assert not fails
    assert any("setting iter200" in p for p in u.problems)
    assert any("deployment 1001" in p and "999" in p for p in u.problems)
    assert any("deployment 1002: in deploy.csv, no record in e21_sens.json" in p for p in u.problems)
    assert c1.is_dir()


# ----------------------------------------------------------------------------- 4, 5, 6


def _cell(tag: str, base: str, nominal: float, ratio: float, n: float = 12.0) -> e.Cell:
    s = next(x for x in e.all_settings() if x.tag() == tag)
    st = {"n_deploy": n, "cov_mean": 0.9, "cov_lo": 0.89, "cov_hi": 0.91, "nominal": nominal, "judged": 1.0,
          "ratio_gm": ratio, "ratio_lo": ratio - 0.01, "ratio_hi": ratio + 0.01, "ratio_n": n, "below85": 0.0,
          "inf_share": 0.0, "is": 1.0}
    return e.Cell(BLK, base, s, "ok", st)


def test_reading_line() -> None:
    ok = [_cell("frozen", "krg", 1.0, 1.0), _cell("iter050", "krg", 1.0, 1.02)]
    line = e.reading_line(ok)[0]
    assert "cells that can be judged: 1, all the same as the frozen setting" in line and "all within 0.95–1.05" in line
    bad = [_cell("frozen", "krg", 1.0, 1.0), _cell("iter050", "krg", 0.0, 1.07), _cell("cal025", "krg", math.nan, 1.0,
                                                                                         n=1.0)]
    line = e.reading_line(bad)[0]
    assert "cells changed: 1: AURN 2023 · KRG · iter050 (frozen reached → not reached)" in line
    assert "cells outside 0.95–1.05: 1: AURN 2023 · KRG · iter050 (1.070)" in line
    assert "cannot be judged (fewer than 2 deployments): AURN 2023 · KRG · cal025" in line


def test_render_and_table(runs: tuple[Path, Path]) -> None:
    fz, rr = runs
    cells, _r, _p = e.analyse_block(BLK, rr, fz)
    lines = e.render_sens(cells)
    rows = [x for x in lines if " % " in x and x.rstrip().split(" % ")[-1] in {s.tag() for s in e.all_settings()}]
    assert len(rows) == 2 * 11
    fam = [x.split(" & ") for x in rows if x.endswith("% fam025")]
    assert len(fam) == 2 and all(p[5] == "" and p[6] == r" \\ % fam025" for p in fam)  # AURN cells empty
    cal025 = next(x for x in rows if x.endswith("% cal025"))
    assert cal025.split(" & ")[5:7] == ["--", r"-- \\ % cal025"]
    frozen = next(x for x in rows if x.endswith("% frozen"))
    assert "1.00" in frozen
    t = e.long_table(cells)
    assert len(t) == 22 and set(t["status"]) == {"ok", "not run", "no result"}
    assert t.loc[(t["setting"] == "iter050") & (t["base"] == "krg"), "ratio_in_band"].iloc[0] == 0.0


def test_check_cells_admin(runs: tuple[Path, Path]) -> None:
    fz, rr = runs
    cells, _r, _p = e.analyse_block(BLK, rr, fz)
    rows = []
    for c in cells:
        if c.tag != "frozen":
            continue
        row = {"block": BLK.key, "base": c.base, "row": "gapcal"}
        for mine, col in e.e20r.CHECK_COLS:
            v = c.stats[mine]
            row[col] = (("True" if v == 1.0 else "False") if col == "judged" else float(e.e20r.CELLS_FMT % v)) \
                if not math.isnan(v) else np.nan
        rows.append(row)
    adm = pd.DataFrame(rows)
    n, bad = e.check_cells_admin(cells, adm)
    assert n == 2 * len(e.e20r.CHECK_COLS) and not bad
    adm.loc[0, "below85"] = 0.5
    _n, bad = e.check_cells_admin(cells, adm)
    assert len(bad) == 1 and "below85" in bad[0]
