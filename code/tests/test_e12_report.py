"""Tests of code/e12_report.py on small synthetic CSV files (temporary directories, no real data).

1. compare_values: equal values, NaN / inf patterns, relative tolerance.
2. Item a: identical rows pass; a perturbed GBM row fails only the GBM group; a row missing from --ours-full fails.
3. Items b, c: deployment level and per-target coverage pass on equal numbers and fail on a changed one.
4. Items d, e: a different target set is listed; missing deployments, variants and heavy groups are counted.
5. "Significant": CI upper < 1, lower > 1, otherwise not significant, below 2 deployments not enough.
6. Ablation table: row order and labels; a missing variant is written as no result.
7. Ablation readings: the counts of reading 1 (nominal and not significantly worse) and reading 2.
8. Report end to end: missing and empty directories do not raise; failing checks are named at the top; mem.tsv.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e12_report.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e11_dev as e11
import e11_vs_opponents as vo
import e12_ours as e12o
import e12_report as rp
from uk_e7_report import Interval

DS = "aqi36"  # report deployments 30-299; ablation subset 30-79
DEPLOYS = (30, 31, 32, 33)
NAN = float("nan")


# ----------------------------------------------------------------------------- synthetic inputs


def _targets(variants: tuple[str, ...], deploys: tuple[int, ...] = DEPLOYS, sensors: tuple[int, ...] = (0, 1, 2),
             scheme: str = "cluster") -> pd.DataFrame:
    """targets.csv rows: every variant, base, deployment and sensor; numbers depend on the deployment and sensor."""
    rows = []
    for d in deploys:
        for base in rp.BASES:
            for vi, v in enumerate(variants):
                for k in sensors:
                    cov = 0.86 + 0.02 * ((d + k + vi) % 4)
                    rows.append({"dataset": DS, "scheme": scheme, "deploy": d, "sensor": k, "base": base,
                                 "variant": v, "cov": cov, "width": 10.0 + k + 0.1 * vi, "is": 15.0 + k + 0.1 * d,
                                 "n_pairs": 100 + 10 * k, "q0": 4.0 + k, "kappa": 1.0, "mu": 0.0, "log_d1": 0.0,
                                 "n_dom": 10, "flag": False, "m": 50})
    return pd.DataFrame(rows, columns=list(e11.TARGET_COLUMNS))


def _write_ours(path: Path, t: pd.DataFrame) -> Path:
    """targets.csv, deploy.csv (one row per deployment) and an empty failures.csv."""
    path.mkdir(parents=True, exist_ok=True)
    t.to_csv(path / "targets.csv", index=False, float_format="%.10g")
    t[rp.KEY].drop_duplicates().to_csv(path / "deploy.csv", index=False)
    pd.DataFrame(columns=[*rp.KEY, "error"]).to_csv(path / "failures.csv", index=False)
    return path


def _metrics_from(frame: pd.DataFrame, method: str) -> list[dict[str, object]]:
    """metrics.csv rows equal to vo.e11_frame rows of a variant."""
    return [{"dataset": r.dataset, "scheme": r.scheme, "deploy": r.deploy, "predictor": r.base, "method": method,
             "score": "abs", "n_targets": 3, "n_test_pairs": r.n_pairs, "cov": r.cov, "share_loc90": r.loc_all,
             "width": r.width, "width_finite": r.width, "share_pairs_inf": 0.0, "is_mean": r.is_, "is_finite": r.is_}
            for r in frame.rename(columns={"is": "is_"}).itertuples(index=False)]


def _write_cheap(path: Path, full_t: pd.DataFrame, abl_t: pd.DataFrame, change: bool = False) -> Path:
    """Cheap-group output whose ours_m / ours_pac equal g / pac and scp_b equals loo_global_sc (change: one ours_m
    coverage off)."""
    path.mkdir(parents=True, exist_ok=True)
    f = vo.e11_frame(full_t, ["g", "pac"])
    a = vo.e11_frame(abl_t, ["loo_global_sc"])
    rows = (_metrics_from(f[f["method"] == "g"], "ours_m") + _metrics_from(f[f["method"] == "pac"], "ours_pac")
            + _metrics_from(a, "scp_b"))
    for r in _metrics_from(f[f["method"] == "g"], "scp_a"):
        rows.append({**r, "cov": 0.95, "is_finite": 30.0, "is_mean": 30.0})
    m = pd.DataFrame(rows)
    if change:
        m.loc[(m["method"] == "ours_m") & (m["deploy"] == DEPLOYS[0]) & (m["predictor"] == "krg"), "cov"] += 0.01
    m.to_csv(path / "metrics.csv", index=False)
    sites = full_t[[*rp.KEY, "sensor"]].drop_duplicates().copy()
    for base in rp.BASES:
        for var, meth, src in (("g", "ours_m", full_t), ("pac", "ours_pac", full_t), ("loo_global_sc", "scp_b", abl_t)):
            s = src[(src["variant"] == var) & (src["base"] == base)][[*rp.KEY, "sensor", "cov"]]
            sites = sites.merge(s.rename(columns={"cov": f"cov__{base}__{meth}__abs"}), on=[*rp.KEY, "sensor"],
                                how="left")
    if change:
        sites.loc[0, "cov__lr__ours_m__abs"] += 0.05
    sites.to_csv(path / "sites.csv", index=False, float_format="%.6g")
    dep = full_t[rp.KEY].drop_duplicates().assign(n_test_t=2000)
    dep.to_csv(path / "deploy.csv", index=False)
    return path


def _write_heavy(path: Path, full_t: pd.DataFrame, groups: str = "snap condconf jx jx_dist sw_pool fx") -> Path:
    """Heavy output: one opponent (lscp_jx, LR) with the valid pairs of scp_a."""
    path.mkdir(parents=True, exist_ok=True)
    f = vo.e11_frame(full_t, ["g"])
    rows = [{**r, "cov": 0.85, "n_test_times_used": 2000, "group": "jx"}
            for r in _metrics_from(f[f["base"] == "lr"], "lscp_jx")]
    pd.DataFrame(rows).to_csv(path / "metrics.csv", index=False)
    full_t[[*rp.KEY, "sensor"]].drop_duplicates().to_csv(path / "sites.csv", index=False)
    full_t[rp.KEY].drop_duplicates().assign(groups=groups, n_test_t=2000).to_csv(path / "deploy.csv", index=False)
    return path


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, object]:
    """--ours-full, --ours-abl (identical E11 variants), cheap and heavy blocks under tmp_path."""
    full_t = _targets(e11.VARIANTS)
    abl_t = _targets(rp.ABL_VARIANTS)
    full = _write_ours(tmp_path / "full" / "aqi36_cluster_30_34", full_t)
    abl = _write_ours(tmp_path / "abl" / "aqi36_cluster_30_34", abl_t)
    cheap = _write_cheap(tmp_path / "cheap" / "aqi36_cluster_30_34", full_t, abl_t)
    heavy = _write_heavy(tmp_path / "heavy" / "aqi36_cluster_30_34", full_t)
    return {"full_t": full_t, "abl_t": abl_t, "full": full, "abl": abl, "cheap": cheap, "heavy": heavy,
            "tmp": tmp_path}


# ----------------------------------------------------------------------------- 1-4: reconciliation


def test_compare_values() -> None:
    """Equal values, NaN / inf patterns and the relative tolerance."""
    x = np.array([1.0, NAN, math.inf, 2.0, 1.0 + 1e-12, NAN])
    y = np.array([1.0, NAN, math.inf, 2.1, 1.0, 3.0])
    mabs, mrel, bad = rp.compare_values(x, y, 1e-9)
    assert mabs == pytest.approx(0.1)
    assert mrel == pytest.approx(0.1 / 2.1)
    assert bad == 2  # 2.0 vs 2.1, NaN vs 3.0
    assert rp.compare_values(np.array([math.inf]), np.array([1.0]), 1e-9)[2] == 1


def test_check_a(inputs: dict[str, object]) -> None:
    """Identical rows pass; a perturbed t_gbm row fails only the GBM group; a missing row fails."""
    full_t, abl_t = inputs["full_t"], inputs["abl_t"]
    res = rp.check_a(full_t, abl_t)
    assert [r.passed for r in res] == [True, True]
    assert res[0].n == 4 * 2 * 3 * len(rp.NON_GBM_VARIANTS)
    bad = abl_t.copy()
    bad.loc[bad.index[(bad["variant"] == "t_gbm")][0], "is"] *= 1.001
    res = rp.check_a(full_t, bad)
    assert [r.passed for r in res] == [True, False]
    assert res[1].bad == 1 and res[1].max_rel == pytest.approx(0.001, rel=1e-6)
    part = full_t[~((full_t["variant"] == "g") & (full_t["deploy"] == 30))]
    assert rp.check_a(part, abl_t)[0].passed is False
    assert rp.check_a(full_t, abl_t.iloc[0:0])[0].passed is None


def test_check_b_c(inputs: dict[str, object], tmp_path: Path) -> None:
    """Deployment level and per-target items pass on equal numbers, fail on changed ones."""
    full_t, abl_t = inputs["full_t"], inputs["abl_t"]
    src = rp.load_sources([inputs["full"]], [inputs["abl"]], [inputs["cheap"]], [inputs["heavy"]])
    ours = vo.e11_frame(src.full.targets, rp.MAIN_OURS)
    cheap = vo.opponent_frame(src.cheap.metrics, "e7")
    for var, meth in rp.CHEAP_CHECK:
        assert all(r.passed for r in rp.check_b_deploy(ours, cheap, var, meth, "b"))
        r = rp.check_target_cov(src.full.targets, src.site_cov, var, meth, "b")
        assert r.passed and r.n == 4 * 2 * 3
    a = vo.e11_frame(src.abl.targets, ["loo_global_sc"])
    assert all(r.passed for r in rp.check_b_deploy(a, cheap, "loo_global_sc", "scp_b", "c"))
    assert rp.check_target_cov(src.abl.targets, src.site_cov, "loo_global_sc", "scp_b", "c").passed
    changed = _write_cheap(tmp_path / "cheap2" / "x", full_t, abl_t, change=True)
    src2 = rp.load_sources([inputs["full"]], [inputs["abl"]], [changed], [])
    cheap2 = vo.opponent_frame(src2.cheap.metrics, "e7")
    cov, isc = rp.check_b_deploy(ours, cheap2, "g", "ours_m", "b")
    assert cov.passed is False and cov.bad == 1 and isc.passed is True
    r = rp.check_target_cov(src2.full.targets, src2.site_cov, "g", "ours_m", "b")
    assert r.passed is False and r.bad == 1


def test_target_sets_and_completeness(inputs: dict[str, object], tmp_path: Path) -> None:
    """A different target set is listed; missing deployments, variants and heavy groups are counted."""
    src = rp.load_sources([inputs["full"]], [inputs["abl"]], [inputs["cheap"]], [inputs["heavy"]])
    d, rows = rp.target_set_rows(src)
    assert d.passed is True and d.n == len(DEPLOYS) and rows == []
    t2 = inputs["abl_t"]
    t2 = t2[~((t2["deploy"] == 31) & (t2["sensor"] == 2))]
    t2 = t2[~((t2["deploy"] == 32) & (t2["variant"] == "g_sc"))]
    abl2 = _write_ours(tmp_path / "abl2" / "x", t2)
    heavy2 = _write_heavy(tmp_path / "heavy2" / "x", inputs["full_t"], groups="snap condconf jx")
    src2 = rp.load_sources([inputs["full"]], [abl2], [inputs["cheap"]], [heavy2])
    d, rows = rp.target_set_rows(src2)
    assert d.passed is False and d.bad == 1 and rows[0][1] == 31 and "ours-abl: 1 fewer than ours-full" in rows[0][3]
    res, erows = rp.completeness(src2)
    by = {r.what: r for r in res}
    abl = by["e. completeness: ours-abl"]
    n_abl = 3 * sum(b - a for a, b in rp.E12_OURS_RANGES.values())
    assert abl.n == n_abl and abl.bad == n_abl - 4 + 1  # missing deployments + 1 without g_sc
    heavy = by["e. completeness: heavy"]
    n_opp = 3 * sum(b - a for a, b in rp.E12_OPP_RANGES.values())
    assert heavy.n == n_opp and heavy.bad == n_opp - 4 + 4  # every present deployment lacks jx_dist, sw_pool, fx
    row = next(r for r in erows if r[0] == "ours-abl" and r[1].endswith("cluster"))
    assert row[3] == 4 and row[5] == "34–79" and row[6] == 1 and row[7] == "`g_sc`"
    assert rp._ranges([1, 2, 3, 7, 9, 10]) == "1–3, 7, 9–10"


# ----------------------------------------------------------------------------- 5-7: significance and ablation


def test_verdict() -> None:
    """CI upper < 1 smaller, lower > 1 larger, otherwise not significant; n < 2 not enough."""
    assert rp.verdict(Interval(0.9, 0.85, 0.95, 10), 1.0) == "significantly smaller"
    assert rp.verdict(Interval(1.1, 1.05, 1.15, 10), 1.0) == "significantly larger"
    assert rp.verdict(Interval(1.0, 0.95, 1.05, 10), 1.0) == "not significant"
    assert rp.verdict(Interval(1.0, 1.0, 1.05, 10), 1.0) == "not significant"
    assert rp.verdict(Interval(1.2, NAN, NAN, 1), 1.0) == "too few deployments"
    assert rp.verdict(Interval(-0.5, -0.8, -0.2, 5), 0.0) == "significantly smaller"


def test_ablation_rows_order_and_missing() -> None:
    """Rows in ABLATION_ROWS order with the three labels; a missing variant is no result."""
    variants = tuple(v for v, *_ in rp.ABLATION_ROWS if v != "g_sc")
    pdm = e11.per_deploy_metrics(_targets(variants))
    cell = e11._cell_rows(pdm, DS, "cluster", "krg")
    rows = rp.ablation_rows(cell)
    assert [r[0] for r in rows] == [f"`{v}`" for v, *_ in rp.ABLATION_ROWS]
    assert rows[0][1:4] == ["leave-one-out", "none", "global, equal-weight pooling (= SCP-b)"]
    assert rows[1][3] == "global, equal-weight pooling (standard locally adaptive conformal)"
    g_sc = rows[[v for v, *_ in rp.ABLATION_ROWS].index("g_sc")]
    assert g_sc[4] == "no result"
    t = rows[[v for v, *_ in rp.ABLATION_ROWS].index("t_gbm")]
    assert t[10] == "1 (itself)" and t[11] == "0 (itself)" and t[4] == len(DEPLOYS)
    assert {v for v, *_ in rp.ABLATION_ROWS} <= set(rp.ABL_VARIANTS)
    assert set(rp.ABL_VARIANTS) == {*e11.VARIANTS, *e12o.OUTPUT_VARIANTS}


def _pdm_rows(dataset: str, scheme: str, base: str, variant: str, covs: list[float], iss: list[float]
              ) -> list[dict[str, object]]:
    return [{"dataset": dataset, "scheme": scheme, "base": base, "variant": variant, "deploy": i, "cov": c,
             "width": 10.0, "is": s} for i, (c, s) in enumerate(zip(covs, iss, strict=True))]


def test_reading_counts() -> None:
    """Reading 1 counts the cells where loo_t_sc is nominal and not significantly worse; reading 2 the cells with no
    significant difference in coverage and interval score."""
    tg_cov = [0.90, 0.91, 0.90, 0.92, 0.89]
    tg_is = [10.0, 11.0, 12.0, 10.5, 11.5]
    rows: list[dict[str, object]] = []
    # aqi36 cluster krg: loo_t_sc nominal, interval score equal up to noise -> counted
    rows += _pdm_rows("aqi36", "cluster", "krg", "t_gbm", tg_cov, tg_is)
    rows += _pdm_rows("aqi36", "cluster", "krg", "loo_t_sc", [0.91, 0.90, 0.92, 0.90, 0.91],
                      [x * f for x, f in zip(tg_is, [1.01, 0.99, 1.0, 1.02, 0.98], strict=True)])
    rows += _pdm_rows("aqi36", "cluster", "krg", "gam_nt_global", [c + d for c, d in
                      zip(tg_cov, [0.001, -0.001, 0.002, -0.002, 0.0], strict=True)],
                      [x * f for x, f in zip(tg_is, [1.01, 0.99, 1.0, 1.02, 0.98], strict=True)])
    # aurn isolated lr: loo_t_sc nominal but 20% worse -> not counted; gam_nt_global 20% worse -> not counted
    rows += _pdm_rows("aurn_pm25", "isolated", "lr", "t_gbm", tg_cov, tg_is)
    rows += _pdm_rows("aurn_pm25", "isolated", "lr", "loo_t_sc", tg_cov,
                      [x * f for x, f in zip(tg_is, [1.2, 1.21, 1.19, 1.2, 1.22], strict=True)])
    rows += _pdm_rows("aurn_pm25", "isolated", "lr", "gam_nt_global", tg_cov,
                      [x * f for x, f in zip(tg_is, [1.2, 1.21, 1.19, 1.2, 1.22], strict=True)])
    pdm = pd.DataFrame(rows)
    head, cells, count_head, net = rp.reading_rows(pdm, 1)
    assert count_head == "cells nominal and not significantly worse"
    assert len(cells) == 20 and len(head) == len(cells[0])
    by = {(r[0], r[1]): r for r in cells}
    assert by[("AQI-36 · cluster", "KRG")][-1] == "yes"
    assert by[("AURN · isolated", "LR")][-1] == "no" and by[("AURN · isolated", "LR")][11] == "significantly larger"
    assert by[("AQI-437 · cluster", "KRG")][2] == "no result"
    tot = {r[0]: r for r in net}
    assert tot["`aqi36`"][1:3] == [1, 1] and tot["`aurn_pm25`"][1:3] == [1, 0] and tot["total"][1:3] == [2, 1]
    _h, cells2, _c, net2 = rp.reading_rows(pdm, 2)
    by2 = {(r[0], r[1]): r for r in cells2}
    assert by2[("AQI-36 · cluster", "KRG")][-1] == "yes" and by2[("AURN · isolated", "LR")][-1] == "no"
    assert {r[0]: r for r in net2}["total"][2] == 1
    _h, cells3, _c, _n = rp.reading_rows(pdm, 3)  # t_gbm_sc missing everywhere
    assert all(r[2] == "no result" for r in cells3)


# ----------------------------------------------------------------------------- 8: report end to end


def test_report_missing_dirs(tmp_path: Path) -> None:
    """Missing and empty directories: every section says no result, no exception."""
    (tmp_path / "empty").mkdir()
    out = tmp_path / "r.md"
    text = rp.write_report([tmp_path / "nope"], [tmp_path / "empty"], [tmp_path / "nope2"], [], out,
                           status_dir=tmp_path / "no_status")
    assert out.read_text() == text
    assert "## 1. Main table" in text and "No result." in text and "## 3. Ablation" in text
    assert "Reading 1 (`t_gbm` nominal cells ≥ 16/20): no result" in text
    assert "## 5. Runs" not in text


def test_report_end_to_end(inputs: dict[str, object], tmp_path: Path) -> None:
    """Failing items at the top; main table, ablation and location sections; mem.tsv section."""
    abl_t = inputs["abl_t"]
    bad = abl_t.copy()
    bad.loc[(bad["variant"] == "t_gbm") & (bad["deploy"] == 30), "is"] *= 1.01
    abl_bad = _write_ours(tmp_path / "ablbad" / "x", bad)
    status = tmp_path / "status"
    status.mkdir()
    (status / "mem.tsv").write_text("job_id\tclass\tmax_rss_mb\tsecs\texit\n"
                                    "ours_a\tours_aqi36\t1024\t100\t0\n"
                                    "ours_b\tours_aqi36\t2048\t300\t1\n"
                                    "ours_b\tours_aqi36\t2000\t200\t0\n"
                                    "cheap_a\tcheap_aqi36\t512\t10\t137\n")
    out = tmp_path / "r.md"
    text = rp.write_report([inputs["full"]], [abl_bad], [inputs["cheap"]], [inputs["heavy"]], out, status)
    first = text.split("\n## 0.")[0]
    assert "Failed reconciliation items" in first and "variants with GBM" in first and "variants without GBM" not in first
    assert "### AQI-36 · cluster · KRG" in text and "`lscp_jx` · abs" in text and "E12 heavy group" in text
    assert "`t_gbm_l4` · abs" in text
    i_loo, i_tg = text.index("| `loo_global_sc` | leave-one-out"), text.index("| `t_gbm` | Γ")
    assert i_loo < i_tg
    assert "With many such cells the claim has to be narrowed or fails, for the authors to decide" in text
    assert "## 4. Location level" in text and "| AQI-36 · cluster | KRG | `pac_n` |" in text
    sec5 = text.split("## 5. Runs")[1]
    assert "| `ours_aqi36` | 2 | 3 | 2 | 150 | 2.00 | 1 |" in sec5
    assert "| `cheap_a` | `cheap_aqi36` | 137 |" in sec5 and "| `ours_b` | `ours_aqi36` | 1 | 300 |" in sec5
    clean = rp.write_report([inputs["full"]], [inputs["abl"]], [inputs["cheap"]], [inputs["heavy"]],
                            tmp_path / "r2.md", None)
    assert "## 5." not in clean
    head = clean.split("\n## 0.")[0]
    # completeness of the 2940 / 960 expected deployments fails on a 4-deployment sample; a-d pass
    assert "completeness" in head and "a. " not in head and "b. " not in head and "c. " not in head and "d. " not in head
