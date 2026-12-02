"""Tests of code/e27_gaplikeness.py on small synthetic inputs, plus one smoke test on the project's files.

1. Rank correlation: the row-wise Spearman equals scipy.stats.spearmanr (ties included), NaN on a constant vector;
   the bootstrap is deterministic for a seed, counts the dropped resamples, and the pooled version is the Spearman
   correlation of the pooled within-network ranks (unchanged by a monotone transform inside one network).
2. Halves: areas on the median go to the nearer half; means, t intervals, the nominal rule and the Welch interval
   agree with direct formulas; fewer than two areas in a half is refused.
3. analyse: same seed, same numbers; the halves column is written.
4. Self-checks, failure paths: kriging_problems (changed string, missing deployment, repeated line, other n_pairs),
   linear_problems (table cell, table function, frozen_records mean, non-finite coverage, missing cell),
   gap_table (location missing under lr, two log_d1 for one location, repeated row).
5. Formatting: tex_num; haversine_km on a known distance.
6. Smoke (skipped without the run directories): a tampered fig_deploy.csv line and a tampered tab_confirm_lr.tex cell
   make collect() fail.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e27_gaplikeness.py -q
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import e27_gaplikeness as m
from uk_e7_report import t_interval

ROOT = CODE.parent


# ----------------------------------------------------------------------------- 1. rank correlation


def test_spearman_rows_matches_scipy() -> None:
    rng = np.random.default_rng(1)
    x = rng.integers(0, 5, size=(200, 12)).astype(float)  # many ties
    y = rng.normal(size=(200, 12))
    got = m.spearman_rows(x, y)
    for i in range(x.shape[0]):
        if np.ptp(x[i]) == 0:
            assert math.isnan(got[i])
        else:
            assert got[i] == pytest.approx(sps.spearmanr(x[i], y[i]).statistic, abs=1e-12)
            assert got[i] == pytest.approx(m.spearman(x[i], y[i]), abs=1e-12)


def test_spearman_constant_is_nan() -> None:
    assert math.isnan(m.spearman(np.ones(5), np.arange(5.0)))
    assert math.isnan(m.spearman_rows(np.arange(5.0)[None, :], np.full((1, 5), 2.0))[0])


def test_rank_corr_deterministic_and_dropped() -> None:
    cov = np.array([90.0, 85.0, 93.0])
    rem = np.array([10.0, 50.0, 20.0])
    a = m.rank_corr(cov, rem, m.boot_indices(np.random.default_rng(7), 3, 2000))
    b = m.rank_corr(cov, rem, m.boot_indices(np.random.default_rng(7), 3, 2000))
    assert a == b
    idx = m.boot_indices(np.random.default_rng(7), 3, 2000)
    const = (np.ptp(cov[idx], axis=1) == 0) | (np.ptp(rem[idx], axis=1) == 0)
    assert a.n_dropped == int(const.sum()) > 0
    vals = m.spearman_rows(cov[idx], rem[idx])
    lo, hi = np.percentile(vals[np.isfinite(vals)], [2.5, 97.5])
    assert (a.lo, a.hi) == (lo, hi)
    assert a.rho == pytest.approx(sps.spearmanr(cov, rem).statistic)
    assert a.n == 3


def test_pooled_rank_corr() -> None:
    rng = np.random.default_rng(3)
    parts = []
    for n in (8, 5, 6):
        c = rng.normal(90, 3, n)
        r = rng.lognormal(3, 1, n)
        parts.append((c, r, m.boot_indices(rng, n, 500)))
    p = m.pooled_rank_corr(parts)
    cx = np.concatenate([sps.rankdata(c) / c.size for c, _r, _i in parts])
    cy = np.concatenate([sps.rankdata(r) / r.size for _c, r, _i in parts])
    assert p.rho == pytest.approx(sps.spearmanr(cx, cy).statistic, abs=1e-12)
    assert p.n == 19
    # a monotone transform inside one network changes nothing
    c0, r0, i0 = parts[0]
    q = m.pooled_rank_corr([(c0 + 10.0, np.log(r0), i0), *parts[1:]])
    assert q == p
    # deterministic
    assert m.pooled_rank_corr(parts) == p


# ----------------------------------------------------------------------------- 2. halves


def test_split_far_median_goes_near() -> None:
    med, far = m.split_far(np.array([5.0, 1.0, 3.0, 9.0, 7.0]))
    assert med == 5.0
    assert far.tolist() == [False, False, False, True, True]
    med, far = m.split_far(np.array([2.0, 2.0, 2.0, 4.0]))
    assert med == 2.0
    assert far.tolist() == [False, False, False, True]
    med, far = m.split_far(np.array([1.0, 2.0, 3.0, 4.0]))
    assert med == 2.5
    assert far.tolist() == [False, False, True, True]


def test_compare_halves() -> None:
    cov = np.array([88.0, 90.0, 91.0, 85.0, 86.0, 87.5])
    far = np.array([False, False, False, True, True, True])
    h = m.compare_halves(cov, far)
    a, b = cov[far], cov[~far]
    iv_b, iv_a = t_interval(b / 100.0), t_interval(a / 100.0)
    assert (h.near.n, h.far.n) == (3, 3)
    assert h.near.mean == pytest.approx(100.0 * iv_b.mean) and h.near.hi == pytest.approx(100.0 * iv_b.hi)
    assert h.far.lo == pytest.approx(100.0 * iv_a.lo)
    assert h.near.nominal is (iv_b.mean >= 0.89 and iv_b.hi >= 0.90)
    assert h.near.nominal and not h.far.nominal
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    half = sps.t.ppf(0.975, df) * math.sqrt(va + vb)
    d = a.mean() - b.mean()
    assert h.diff == pytest.approx(d)
    assert (h.diff_lo, h.diff_hi) == pytest.approx((d - half, d + half))
    with pytest.raises(ValueError):
        m.compare_halves(cov[:3], np.array([False, False, True]))


def test_nominal_rule_mean_below_89() -> None:
    h = m.half_stats(np.array([88.0, 89.5, 89.0, 88.9]))
    assert h.mean < 89.0 and not h.nominal


# ----------------------------------------------------------------------------- 3. analyse


def _net(name: str, n: int, seed: int) -> m.Network:
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({"network": name, "deploy": np.arange(1000, 1000 + n), "unit": [str(i) for i in range(n)],
                      "gap_km": rng.lognormal(3, 1, n), "n_sites": rng.integers(3, 40, n)})
    for c in m.cov_columns():
        f[c] = rng.normal(90, 3, n)
    return m.Network(name, name.lower(), "states", f, [])


def test_analyse_deterministic() -> None:
    a = m.analyse([_net("A", 10, 1), _net("B", 6, 2), _net("C", 7, 3)], seed=5, n_boot=300)
    nets = [_net("A", 10, 1), _net("B", 6, 2), _net("C", 7, 3)]
    b = m.analyse(nets, seed=5, n_boot=300)
    assert a.corr == b.corr and a.halves == b.halves and a.medians == b.medians
    assert set(nets[0].frame["half"]) == {"near", "far"}
    assert (nets[1].frame["half"] == "near").sum() == 3
    keys = {k[0] for k in a.corr}
    assert keys == {"A", "B", "C", m.POOLED}
    c = m.analyse([_net("A", 10, 1), _net("B", 6, 2), _net("C", 7, 3)], seed=6, n_boot=300)
    assert c.corr != a.corr


# ----------------------------------------------------------------------------- 4. self-checks


def _krig() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = pd.DataFrame({"deploy": [1000, 1001, 1002], "cov": [0.8548357497123, 0.91, 0.932],
                         "n_pairs": [27245.0, 1000.0, 512.0]})
    csv = pd.DataFrame({"deploy": ["1000", "1001", "1002"], "coverage_pct": ["85.48357497", "91", "93.2"],
                        "n_pairs": ["27245", "1000", "512"]})
    return csv, rows


def test_kriging_problems_pass_and_fail() -> None:
    csv, rows = _krig()
    assert m.kriging_problems("x", csv, rows) == []
    bad = csv.copy()
    bad.loc[1, "coverage_pct"] = "91.00000001"
    assert len(m.kriging_problems("x", bad, rows)) == 1
    assert m.kriging_problems("x", csv.iloc[:2], rows)  # a deployment missing
    assert m.kriging_problems("x", pd.concat([csv, csv.iloc[[0]]]), rows)  # repeated line
    bad = csv.copy()
    bad.loc[2, "n_pairs"] = "511"
    assert m.kriging_problems("x", bad, rows)


def test_linear_problems_pass_and_fail() -> None:
    c = np.array([0.90, 0.92, 0.95])
    mean = float(c.mean())  # 92.333...
    assert m.linear_problems("x", c, 3, "92.3", "92.3", mean) == []
    assert m.linear_problems("x", c, 3, "92.4", "92.3", mean)
    assert m.linear_problems("x", c, 3, "92.3", "92.4", mean)
    assert m.linear_problems("x", c, 3, "92.3", "92.3", mean + 1e-9)
    assert m.linear_problems("x", c, 3, None, "92.3", mean)
    assert m.linear_problems("x", c, 4, "92.3", "92.3", mean)
    c2 = np.array([0.90, 0.92, 0.95, np.nan])
    assert m.linear_problems("x", c2, 4, "92.3", "92.3", mean)


def _targets() -> pd.DataFrame:
    rows = []
    d1 = {(1000, 0): 5.0, (1000, 1): 20.0, (1000, 2): 8.0, (1001, 3): 40.0, (1001, 4): 60.0}
    for (dep, s), d in d1.items():
        for base in ("krg", "lr"):
            for var in ("gam_t_global_f01", "hcp_jk"):
                rows.append({"deploy": dep, "sensor": s, "base": base, "variant": var, "log_d1": math.log(d)})
    return pd.DataFrame(rows)


def test_gap_table() -> None:
    t = _targets()
    per, probs = m.gap_table(t, "gam_t_global_f01")
    assert probs == []
    assert per.index.tolist() == [1000, 1001]
    assert per["gap_km"].tolist() == pytest.approx([8.0, 50.0])
    assert per["n_sites"].tolist() == [3, 2]


def test_gap_table_failures() -> None:
    t = _targets()
    drop = t[~((t["base"] == "lr") & (t["sensor"] == 4))]
    assert m.gap_table(drop, "gam_t_global_f01")[1]
    two = t.copy()
    two.loc[(two["variant"] == "hcp_jk") & (two["sensor"] == 0), "log_d1"] += 1e-9
    assert m.gap_table(two, "gam_t_global_f01")[1]
    rep = pd.concat([t, t.iloc[[0]]], ignore_index=True)
    assert m.gap_table(rep, "gam_t_global_f01")[1]
    assert m.gap_table(t, "other")[1]


# ----------------------------------------------------------------------------- 5. formatting


def test_tex_num_and_haversine() -> None:
    assert m.tex_num(-0.123, 2) == "$-0.12$"
    assert m.tex_num(-0.001, 2) == "0.00"
    assert m.tex_num(0.456, 2) == "0.46"
    assert m.tex_num(float("nan"), 1) == "--"
    d = m.haversine_km(np.array([0.0]), np.array([0.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    assert d[0, 0] == pytest.approx(2.0 * math.pi * m.EARTH_RADIUS_KM / 360.0)
    assert d[0, 1] == 0.0


# ----------------------------------------------------------------------------- 6. smoke


@pytest.mark.skipif(not (ROOT / "runs" / "e17_conf" / "aurn2024" / "e17fam").is_dir(),
                    reason="run directories absent")
def test_collect_fails_on_tampered_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv = m.FIG_CSV.read_text(encoding="utf-8").splitlines()
    i = next(j for j, ln in enumerate(csv) if ln.startswith("AURN 2024,GapCal,"))
    parts = csv[i].split(",")
    parts[3] = parts[3] + "1" if "." in parts[3] else parts[3] + ".1"
    csv[i] = ",".join(parts)
    fake_csv = tmp_path / "fig_deploy.csv"
    fake_csv.write_text("\n".join(csv) + "\n", encoding="utf-8")
    tex = m.LR_TABLE.read_text(encoding="utf-8").splitlines()
    j = next(k for k, ln in enumerate(tex) if ln.rstrip().endswith("% hcp_jk abs [e17fam]"))
    cells = tex[j].split(" & ")
    cells[1] = re.sub(r"\d+\.\d", "1.0", cells[1])  # AQS 2024 Cov. of HCP-R
    tex[j] = " & ".join(cells)
    fake_tex = tmp_path / "tab_confirm_lr.tex"
    fake_tex.write_text("\n".join(tex) + "\n", encoding="utf-8")
    monkeypatch.setattr(m, "FIG_CSV", fake_csv)
    monkeypatch.setattr(m, "LR_TABLE", fake_tex)
    with pytest.raises(m.CheckError) as exc:
        m.collect()
    msg = str(exc.value)
    assert "AURN 2024 GapCal krg deployment" in msg
    assert "AQS 2024 HCP-R lr" in msg
