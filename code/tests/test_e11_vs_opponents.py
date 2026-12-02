"""Tests of code/e11_vs_opponents.py on small synthetic CSV files (temporary directories, no real data).

1. Split: dev / report / all from the ranges of cloud/make_jobs.py; a dataset without a range is left out.
2. E11 aggregation: pooled coverage, location share, width and interval score over the bounded targets, share of
   unbounded pairs, by hand; equal to e11_dev.per_deploy_metrics.
3. E7 layout: column mapping (share_loc90, width_finite, share_pairs_inf, is_finite) and the gp rows under both bases.
4. Paired ratio: common deployments only, NaN for a zero denominator, t interval by hand.
5. Target sets: a deployment whose sensors differ is flagged.
6. Report end to end: table 0 ratios equal 1 on identical numbers; the mismatching deployment is excluded and named;
   missing method and missing deployments written in table 1; split filtering; table 2 picks the smallest nominal
   opponent; an opponent with > 5% unbounded pairs is not judged; the 500-time heavy method is marked.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e11_vs_opponents.py -q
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
from uk_e7_report import t_interval

DS = "aqi36"  # dev 0-29, report 30-299 in cloud/make_jobs.py


def test_split() -> None:
    """dev / report / all on the make_jobs ranges; unknown datasets dropped from dev and report."""
    ds = pd.Series([DS, DS, DS, "aqs_pm25", "aqs_pm25", "nope"])
    dep = pd.Series([0, 29, 30, 9, 10, 0])
    assert vo.in_split(ds, dep, "dev").tolist() == [True, True, False, True, False, False]
    assert vo.in_split(ds, dep, "report").tolist() == [False, False, True, False, True, False]
    assert vo.in_split(ds, dep, "all").all()
    with pytest.raises(ValueError):
        vo.in_split(ds, dep, "x")


def _targets(deploys: list[int], variants: list[str], base: str = "krg", scale: float = 1.0,
             sensors: tuple[int, ...] = (0, 1, 2)) -> pd.DataFrame:
    """targets.csv rows: target 0 covered 95%, target 1 80%, target 2 unbounded (only for pac)."""
    rows = []
    for d in deploys:
        for v in variants:
            for k, s in enumerate(sensors):
                n = (100, 300, 100)[k % 3]
                cov = (0.95, 0.80, 1.0)[k % 3]
                width = (10.0 * scale, 20.0 * scale, math.inf if v == "pac" else 30.0 * scale)[k % 3]
                isc = (12.0 * scale, 30.0 * scale, NAN if v == "pac" else 33.0 * scale)[k % 3]
                rows.append({"dataset": DS, "scheme": "cluster", "deploy": d, "sensor": s, "base": base,
                             "variant": v, "cov": cov, "width": width, "is": isc, "n_pairs": n, "q0": 5.0 + k,
                             "kappa": 1.0, "mu": 0.0, "log_d1": 0.0, "n_dom": 10, "flag": False, "m": 50})
    return pd.DataFrame(rows, columns=list(e11.TARGET_COLUMNS))


NAN = float("nan")


def test_e11_frame_by_hand() -> None:
    """Pooled coverage, location share, width and IS on bounded targets, unbounded-pair share."""
    t = _targets([0], ["g", "pac"])
    f = vo.e11_frame(t).set_index("method")
    # g: coverage (0.95*100 + 0.8*300 + 1*100) / 500
    assert f.loc["g", "cov"] == pytest.approx((95 + 240 + 100) / 500)
    assert f.loc["g", "loc_all"] == pytest.approx(2 / 3)
    assert f.loc["g", "width"] == pytest.approx((10 * 100 + 20 * 300 + 30 * 100) / 500)
    assert f.loc["g", "is"] == pytest.approx((12 * 100 + 30 * 300 + 33 * 100) / 500)
    assert f.loc["g", "inf_pairs"] == 0.0
    # pac: target 2 unbounded -> width / IS over targets 0, 1; 100 of 500 pairs unbounded
    assert f.loc["pac", "width"] == pytest.approx((10 * 100 + 20 * 300) / 400)
    assert f.loc["pac", "is"] == pytest.approx((12 * 100 + 30 * 300) / 400)
    assert f.loc["pac", "inf_pairs"] == pytest.approx(0.2)
    assert f.loc["pac", "n_pairs"] == 500
    pdm = e11.per_deploy_metrics(t).set_index("variant")
    for c in ("cov", "loc_all", "width", "is"):
        assert f.loc["g", c] == pytest.approx(pdm.loc["g", c])


def _metrics_row(deploy: int, method: str, score: str, predictor: str, cov: float, isc: float,
                 inf: float = 0.0, width: float = 20.0, loc: float = 0.5, n_pairs: int = 500,
                 times: float | None = None) -> dict[str, object]:
    """One metrics.csv row."""
    r: dict[str, object] = {"dataset": DS, "scheme": "cluster", "deploy": deploy, "predictor": predictor,
                            "method": method, "score": score, "n_targets": 3, "n_test_pairs": n_pairs, "cov": cov,
                            "share_loc90": loc, "width": math.inf if inf else width, "width_finite": width,
                            "share_pairs_inf": inf, "is_mean": math.inf if inf else isc, "is_finite": isc}
    if times is not None:
        r["n_test_times_used"] = times
        r["group"] = "x"
    return r


def test_opponent_frame_mapping() -> None:
    """Column mapping and the gp rows under both bases."""
    m = pd.DataFrame([_metrics_row(0, "scp_a", "abs", "krg", 0.8, 40.0, loc=0.3, width=25.0),
                      _metrics_row(0, "sw_snap_local", "abs", "gp", 0.9, 50.0, inf=0.1),
                      _metrics_row(0, "scp_a", "abs", "idw", 0.8, 40.0)])
    f = vo.opponent_frame(m, "e7")
    assert len(f) == 3  # idw dropped, gp twice
    assert sorted(f[f["predictor"] == "gp"]["base"]) == ["krg", "lr"]
    r = f[f["method"] == "scp_a"].iloc[0]
    assert (r["cov"], r["loc_all"], r["width"], r["is"], r["inf_pairs"]) == (0.8, 0.3, 25.0, 40.0, 0.0)
    assert f[f["method"] == "sw_snap_local"]["is_mean"].iloc[0] == math.inf


def test_paired_ratio() -> None:
    """Common deployments only; zero denominator gives NaN, dropped by t_interval."""
    a = pd.DataFrame({"deploy": [0, 1, 2, 3], "is": [1.0, 2.0, 3.0, 4.0]})
    b = pd.DataFrame({"deploy": [1, 2, 3, 5], "is": [4.0, 0.0, 2.0, 1.0]})
    r = vo.paired_ratio(a, b)
    assert r[0] == 0.5 and math.isnan(r[1]) and r[2] == 2.0 and len(r) == 3
    iv = t_interval(r)
    assert iv.n == 2 and iv.mean == pytest.approx(1.25)


def test_target_set_check() -> None:
    """A deployment with a different sensor set is flagged with the counts."""
    t = pd.concat([_targets([0], ["g"]), _targets([1], ["g"], sensors=(0, 1, 5))])
    sites = pd.DataFrame({"dataset": DS, "scheme": "cluster", "deploy": [0, 0, 0, 1, 1, 1],
                          "sensor": [0, 1, 2, 0, 1, 2]})
    ts = vo.target_set_check(t, [sites]).set_index("deploy")
    assert bool(ts.loc[0, "same"]) and not bool(ts.loc[1, "same"])
    assert (ts.loc[1, "e11_only"], ts.loc[1, "other_only"]) == (1, 1)


def _write_inputs(root: Path) -> tuple[Path, Path, Path]:
    """E11, cheap and heavy directories: deployments 0, 1, 2 (dev) and 30 (report); deployment 2 has a different
    target set in E11; t_gbm has half the scale of g."""
    e11_dir, e7_dir, hv_dir = root / "e11" / "a", root / "e7" / "a", root / "heavy" / "w1"
    for d in (e11_dir, e7_dir, hv_dir):
        d.mkdir(parents=True)
    deps = [0, 1, 2, 30]
    t = pd.concat([_targets([d], ["g", "pac", "n_match", "pac_n"], sensors=(0, 1, 2) if d != 2 else (0, 1, 7))
                   for d in deps] + [_targets([d], ["t_gbm"], scale=0.5, sensors=(0, 1, 2) if d != 2 else (0, 1, 7))
                                     for d in deps])
    t.to_csv(e11_dir / "targets.csv", index=False)
    pd.DataFrame({"dataset": DS, "scheme": "cluster", "deploy": deps}).to_csv(e11_dir / "deploy.csv", index=False)
    g = vo.e11_frame(t).set_index(["method", "deploy"])
    rows = []
    for d in deps:
        for var, meth in vo.CHECK_PAIRS:
            r = g.loc[(var, d)]
            row = _metrics_row(d, meth, "abs", "krg", float(r["cov"]), float(r["is"]), inf=float(r["inf_pairs"]),
                               width=float(r["width"]), loc=float(r["loc_all"]))
            rows.append(row)
        # scp_a: nominal (0.9 / 0.91), IS 40; omnist: nominal, IS 30 (best nominal) but only deploys 0-1 and 30;
        # scp_b: under-covers, IS 10 (best overall); geocp_atom: 50% unbounded pairs, IS 1 (not judged)
        rows.append(_metrics_row(d, "scp_a", "abs", "krg", 0.90 + 0.01 * (d % 2), 40.0))
        if d != 2:
            rows.append(_metrics_row(d, "omnist", "abs", "krg", 0.91 - 0.01 * (d % 2), 30.0))
        rows.append(_metrics_row(d, "scp_b", "abs", "krg", 0.80, 10.0))
        rows.append(_metrics_row(d, "geocp_atom", "abs", "krg", 0.95, 1.0, inf=0.5))
    pd.DataFrame(rows).to_csv(e7_dir / "metrics.csv", index=False)
    pd.DataFrame({"dataset": DS, "scheme": "cluster", "deploy": np.repeat(deps, 3),
                  "sensor": [0, 1, 2] * len(deps)}).to_csv(e7_dir / "sites.csv", index=False)
    pd.DataFrame({"dataset": DS, "scheme": "cluster", "deploy": deps, "n_test_t": 2000}).to_csv(
        e7_dir / "deploy.csv", index=False)
    hv = [_metrics_row(d, "lscp_jx", "abs", "lr", 0.85, 20.0, times=500.0) for d in (0, 1)]
    hv += [_metrics_row(d, "condconf", "abs", "krg", 0.90, 35.0, times=2000.0) for d in (0, 1)]
    pd.DataFrame(hv).to_csv(hv_dir / "metrics.csv", index=False)
    pd.DataFrame({"dataset": DS, "scheme": "cluster", "deploy": [0, 1], "groups": "x"}).to_csv(
        hv_dir / "deploy.csv", index=False)
    return e11_dir.parent, e7_dir.parent, hv_dir.parent


def _section(text: str, start: str, end: str) -> str:
    """Text between two headings."""
    return text.split(start, 1)[1].split(end, 1)[0]


def test_report_end_to_end(tmp_path: Path) -> None:
    """Report on the synthetic inputs (dev split)."""
    e11_p, e7_p, hv_p = _write_inputs(tmp_path)
    out = tmp_path / "r.md"
    text = vo.write_report([e11_p], [e7_p], [hv_p], "dev", out)
    assert out.read_text() == text
    # target set of deployment 2 differs: named and excluded
    assert "deployments with different target sets: 1: AQI-36 · cluster #2 (E11 only 1, competitor only 1)" in text
    # table 0: identical numbers on deployments 0, 1 -> ratio 1; deployment 2 excluded; 30 outside the split
    t0 = _section(text, "### 0.3", "### 0.4")
    row = next(r for r in t0.splitlines() if "| `g` | `ours_m` |" in r and "KRG" in r)
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[4:11] == ["3", "1", "2", "1.0000", "1.0000", "1.0000", "0.00"]
    # table 1 (KRG): ratio t_gbm / g = 0.5 on 2 paired deployments (no exclusion for E11 rows)
    t1 = _section(text, "## 1.", "## 2.")
    krg = _section(t1, "### AQI-36 · cluster · KRG", "### ")
    g_row = next(r for r in krg.splitlines() if r.startswith("| `g` · abs"))
    assert "0.500 [0.500, 0.500] (3)" in g_row
    # scp_a: t_gbm IS = 0.5 * 27 = 13.5 vs 40 on deployments 0, 1 (2 excluded)
    scp_row = next(r for r in krg.splitlines() if r.startswith("| `scp_a` · abs"))
    assert f"{13.5 / 40:.3f}" in scp_row and "(2, excluded 1)" in scp_row
    # omnist misses deployment 2 of t_gbm
    om_row = [c.strip() for c in next(r for r in krg.splitlines() if r.startswith("| `omnist`")).strip("|").split("|")]
    assert om_row[2:4] == ["2", "1"]
    # KRG has every KRG method; condconf present (2000 times = same as cheap)
    assert "no result: " not in krg
    assert "test times as in the cheap group" in next(r for r in krg.splitlines() if r.startswith("| `condconf`"))
    # LR: only lscp_jx (500 times); the E11 variants are missing and listed
    lr = _section(t1 + "### ", "### AQI-36 · cluster · LR", "### ")
    jx_row = next(r for r in lr.splitlines() if r.startswith("| `lscp_jx`"))
    assert "500 test times" in jx_row
    assert "no result: " in lr and "`t_gbm` · abs" in lr.split("no result: ")[1]
    # table 2 (KRG): best nominal = omnist (IS 30), best overall = scp_b (IS 10), geocp_atom not judged
    t2 = _section(text, "## 2.", "## 3.")
    row2 = next(r for r in t2.splitlines() if "| KRG |" in r)
    c2 = [c.strip() for c in row2.strip("|").split("|")]
    assert c2[5] == "`omnist` · abs" and c2[9] == "`scp_b` · abs" and "`geocp_atom`" in c2[13]
    assert c2[2] == "no"  # t_gbm pooled coverage 0.87 < 0.89
    assert "cells without a nominal competitor: 1" in t2 and "cells with a nominal competitor: 1" in t2 and "cells without a `t_gbm` result: 1" in t2
    # table 3 present with pac_n first
    t3 = text.split("## 3.", 1)[1]
    assert "| `pac_n` · abs | E11 |" in t3


def test_report_split_report(tmp_path: Path) -> None:
    """The report split keeps only deployment 30."""
    e11_p, e7_p, hv_p = _write_inputs(tmp_path)
    text = vo.write_report([e11_p], [e7_p], [hv_p], "report", tmp_path / "r.md")
    krg = _section(text, "### AQI-36 · cluster · KRG", "### ")
    g_row = [c.strip() for c in next(r for r in krg.splitlines() if r.startswith("| `g` · abs")).strip("|").split("|")]
    assert g_row[2] == "1"
    assert "deployments with different target sets: 0" in text
