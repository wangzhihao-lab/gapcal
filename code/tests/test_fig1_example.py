"""Tests of code/fig1_example.py (data of Fig. 1). Fast, synthetic data only; no recompute.

1. middle_index: middle of n sorted values, lower middle for even n; n = 0 raises.
2. Rule 1 (select_country): only the krg / scp_b / abs rows count; the middle position of the coverage, ties by
   deployment; a duplicated deployment raises.
3. Rule 2 (select_location): targets below 90% of the test times are left out; lower middle of an even count; ties
   by sensor; no eligible target raises.
4. Rule 3 (map_window, select_monitor, nearest): the window holds every target and at least 60 monitored sensors and
   is 1.06 times the larger requirement; A (select_monitor) is the monitored sensor inside the window whose
   nearest-other distance is closest to the network median, ties to the smaller index, never a sensor outside the
   window. Section 7's coverage rule (select_monitor_by_coverage, recorded, not drawn) is the middle of the
   candidates' coverage among those with at least 90% of the test times as valid pairs, lower middle for an even
   count, ties by sensor index, mismatched lengths or no eligible candidate raise. Network numbers
   (median_nearest_other, median_of_medians): the median nearest-other distance; per-group medians, then their median;
   an empty group or no group raises.
5. Rule 4 (week_starts, covered, select_week): windows start at 00 UTC inside the period and over contiguous hours;
   a window needs at least 80% valid hours at B (134 of 168 is not enough, 135 is), nothing at A; the closest
   coverage wins, ties to the earliest; no eligible window raises; covered counts |e| <= half on valid pairs only.
6. Flow on synthetic hourly data: candidates, choice and the hourly table agree (168 rows, readings NaN where not
   valid, misses = valid and outside, the table's coverage = the chosen window's).

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_fig1_example.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import fig1_example as fe

T0 = np.datetime64("2024-07-01T00:00", "ns").astype(np.int64)


def _metrics(covs: dict[int, float]) -> pd.DataFrame:
    rows = []
    for dep, cov in covs.items():
        for pred, meth in (("krg", "scp_b"), ("krg", "scp_a"), ("lr", "scp_b")):
            rows.append({"deploy": dep, "predictor": pred, "method": meth, "score": "abs",
                         "cov": cov if (pred, meth) == ("krg", "scp_b") else 1.0 - cov, "q_median": 1.0,
                         "width": 2.0, "n_targets": 3, "n_test_pairs": 10})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 1, 2, 3


def test_middle_index() -> None:
    assert [fe.middle_index(n) for n in (1, 2, 3, 12, 23)] == [0, 0, 1, 5, 11]
    with pytest.raises(ValueError):
        fe.middle_index(0)


def test_select_country_middle_and_ties() -> None:
    dep, ranked = fe.select_country(_metrics({1000: 0.9, 1001: 0.5, 1002: 0.7, 1003: 0.6, 1004: 0.8}))
    assert dep == 1002
    assert ranked["deploy"].tolist() == [1001, 1003, 1002, 1004, 1000]
    dep, ranked = fe.select_country(_metrics({1005: 0.7, 1003: 0.7, 1001: 0.2}))  # tie at the middle
    assert ranked["deploy"].tolist() == [1001, 1003, 1005]
    assert dep == 1003
    bad = pd.concat([_metrics({1000: 0.5}), _metrics({1000: 0.6})])
    with pytest.raises(ValueError):
        fe.select_country(bad)


def test_select_location_filter_even_and_ties() -> None:
    sites = pd.DataFrame({"sensor": [10, 11, 12, 13, 14, 15], "d1_km": 1.0,
                          "n_pairs": [2000, 1799, 1800, 1950, 1900, 1990],
                          fe.SITE_COL: [0.80, 0.10, 0.70, 0.75, 0.75, 0.90]})
    b, ranked = fe.select_location(sites, 2000)
    assert 11 not in ranked["sensor"].tolist()  # 1799 < 0.9 * 2000
    assert ranked["sensor"].tolist() == [12, 13, 14, 10, 15]
    assert b == 14
    b2, _ = fe.select_location(sites[sites["sensor"] != 15], 2000)  # even: 12, 13, 14, 10 -> lower middle 13
    assert b2 == 13
    with pytest.raises(ValueError):
        fe.select_location(sites, 3000)


# ----------------------------------------------------------------------------- 4


def _grid(n_side: int, step_deg: float) -> tuple[np.ndarray, np.ndarray]:
    g = np.arange(n_side) * step_deg
    la, lo = np.meshgrid(40.0 + g, -5.0 + g, indexing="ij")
    return la.ravel(), lo.ravel()


def test_map_window_rules() -> None:
    lat, lon = _grid(12, 0.2)
    targets = np.array([65, 66, 77, 78])  # a block in the middle
    observed = np.setdiff1d(np.arange(lat.size), targets)
    win, inside = fe.map_window(lat, lon, targets, observed)
    assert inside.sum() == win.n_observed >= fe.MIN_WINDOW_OBSERVED
    xy_t = fe.project_km(lat[targets], lon[targets], win.lat0, win.lon0)
    assert np.abs(xy_t).max() <= win.half_km
    cheb = np.sort(np.abs(fe.project_km(lat[observed], lon[observed], win.lat0, win.lon0)).max(axis=1))
    need = max(cheb[fe.MIN_WINDOW_OBSERVED - 1], np.abs(xy_t).max())
    assert win.half_km == pytest.approx(fe.WINDOW_MARGIN * need)
    with pytest.raises(ValueError):
        fe.map_window(lat, lon, targets, observed[:10])


def test_select_monitor_median_ties_and_window() -> None:
    # sensors on a line: nearest-other distances 1, 1, 2, 3, 3 -> median 2
    pos = np.array([0.0, 1.0, 3.0, 6.0, 9.0])
    dist = np.abs(pos[:, None] - pos[None, :])
    observed = np.arange(5)
    mon = fe.select_monitor(dist, observed, np.ones(5, dtype=bool))
    assert mon["median_km"] == 2.0
    assert mon["sensor"] == 2 and mon["nearest_km"] == 2.0 and mon["nearest_sensor"] == 1
    inside = np.array([True, True, False, True, True])  # sensor 2 outside: |1-2| = |3-2| -> smaller index 0
    mon = fe.select_monitor(dist, observed, inside)
    assert mon["sensor"] == 0
    with pytest.raises(ValueError):
        fe.select_monitor(dist, observed, np.zeros(5, dtype=bool))
    d, j = fe.nearest(dist, np.array([2]), observed)
    assert d[0] == 2.0 and j[0] == 1  # itself excluded


def test_select_monitor_by_coverage_filter_even_and_ties() -> None:
    cands = np.array([30, 31, 32, 33, 34, 35])
    n_pairs = np.array([2000, 1799, 1800, 1950, 1900, 1990])
    cov = np.array([0.80, 0.10, 0.70, 0.75, 0.75, 0.90])
    a, ranked = fe.select_monitor_by_coverage(cands, n_pairs, cov, 2000)
    assert 31 not in ranked["sensor"].tolist()  # 1799 < 0.9 * 2000
    assert ranked["sensor"].tolist() == [32, 33, 34, 30, 35]  # 33 and 34 tie at 0.75: smaller index first
    assert a == 34
    a2, ranked2 = fe.select_monitor_by_coverage(cands[cands != 35], n_pairs[cands != 35], cov[cands != 35], 2000)
    assert len(ranked2) == 4 and a2 == 33  # even: lower middle
    with pytest.raises(ValueError):
        fe.select_monitor_by_coverage(cands, n_pairs, cov, 3000)
    with pytest.raises(ValueError):
        fe.select_monitor_by_coverage(cands, n_pairs[:-1], cov, 2000)


def test_network_medians() -> None:
    pos = np.array([0.0, 1.0, 3.0, 6.0, 9.0])  # nearest-other distances 1, 1, 2, 3, 3
    assert fe.median_nearest_other(np.abs(pos[:, None] - pos[None, :])) == 2.0
    per, med = fe.median_of_medians({1001: np.array([5.0, 1.0, 3.0]), 1000: np.array([2.0, 4.0]),
                                     1002: np.array([10.0])})
    assert list(per) == [1000, 1001, 1002] and per == {1000: 3.0, 1001: 3.0, 1002: 10.0}
    assert med == 3.0
    with pytest.raises(ValueError):
        fe.median_of_medians({1000: np.array([])})
    with pytest.raises(ValueError):
        fe.median_of_medians({})


# ----------------------------------------------------------------------------- 5


def test_week_starts_midnight_inside_and_contiguous() -> None:
    t = T0 + (5 + np.arange(24 * 20)) * fe.HOUR_NS  # starts at 05:00
    s = fe.week_starts(t, first=0)
    assert s[0] == 19 and all((t[s] % fe.DAY_NS) == 0)
    assert s[-1] + fe.WEEK_HOURS <= t.size
    assert fe.week_starts(t, first=20)[0] == 19 + 24
    t2 = t.copy()
    t2[100:] += fe.HOUR_NS  # one missing hour: windows over it are not contiguous
    s2 = fe.week_starts(t2, first=0)
    assert all(not (h < 100 <= h + fe.WEEK_HOURS - 1) for h in s2)


def test_covered_rule() -> None:
    err = np.array([1.0, 2.0, 2.0000001, np.nan, 0.5])
    keep = np.array([True, True, True, False, False])
    assert fe.covered(err, keep, 2.0).tolist() == [True, True, False, False, False]
    assert fe.covered(err, keep, np.array([0.5, 2.0, 3.0, 9.0, 9.0])).tolist() == [False, True, True, False, False]


def test_select_week_threshold_closest_and_ties() -> None:
    n = 3 * fe.WEEK_HOURS
    keep_b = np.ones(n, dtype=bool)
    cov_b = np.zeros(n, dtype=bool)
    starts = np.array([0, fe.WEEK_HOURS, 2 * fe.WEEK_HOURS])
    cov_b[:84] = True  # week 0: 0.5
    cov_b[168:168 + 84] = True  # week 1: 0.5 (tie with week 0)
    cov_b[336:336 + 160] = True  # week 2: 160 / 168
    start, tab = fe.select_week(starts, keep_b, cov_b, ref=0.5)
    assert start == 0 and tab["eligible"].all()
    assert "n_valid_a" not in tab.columns  # A plays no part in the week (section 8)
    start, _ = fe.select_week(starts, keep_b, cov_b, ref=0.95)
    assert start == 336
    keep_b[168 - 34:168] = False  # week 0: 134 valid hours at B < 0.8 * 168
    start, tab = fe.select_week(starts, keep_b, cov_b & keep_b, ref=0.5)
    assert not tab.loc[0, "eligible"] and start == 168
    keep_b[168 - 34] = True  # 135 valid hours: eligible again
    _, tab = fe.select_week(starts, keep_b, cov_b & keep_b, ref=0.5)
    assert tab.loc[0, "eligible"]
    with pytest.raises(ValueError):
        fe.select_week(starts, np.zeros(n, dtype=bool), cov_b, ref=0.5)


# ----------------------------------------------------------------------------- 6


def test_flow_on_synthetic_hours() -> None:
    rng = np.random.default_rng(7)
    n_all, split = 24 * 40, 24 * 10 + 7
    t_ns = T0 + np.arange(n_all) * fe.HOUR_NS
    hours = np.arange(split, n_all)
    m = hours.size
    pred_b, pred_a = rng.normal(20, 5, m), rng.normal(15, 4, m)
    y_b = pred_b + rng.normal(0, 6, m)
    y_a = pred_a + rng.normal(0, 3, m)
    keep_b, keep_a = rng.random(m) > 0.05, rng.random(m) > 0.05
    keep_b[200:260] = False  # a week with a long outage at B
    q = 5.0
    sigma = np.exp(rng.normal(0, 0.3, m))
    half_gap = 1.4 * sigma * q
    cov_b = fe.covered(np.abs(y_b - pred_b), keep_b, q)
    ref = float(cov_b.sum() / keep_b.sum())
    starts = fe.week_starts(t_ns, split) - split
    assert (t_ns[split + starts] % fe.DAY_NS == 0).all()
    keep_a[:] = False  # A without a single valid hour does not change the week
    start, tab = fe.select_week(starts, keep_b, cov_b, ref)
    full_outage = (tab["start"] <= 200) & (tab["start"] + 168 >= 260)
    assert full_outage.any() and not tab.loc[full_outage, "eligible"].any()
    wk = np.arange(start, start + fe.WEEK_HOURS)
    arr = {"y_b": y_b[wk], "keep_b": keep_b[wk], "pred_b": pred_b[wk], "half_gap_b": half_gap[wk],
           "sigma_b": sigma[wk], "y_a": y_a[wk], "keep_a": keep_a[wk], "pred_a": pred_a[wk]}
    table = fe.hourly_table(t_ns, hours[wk], arr, q, test_times=hours[::3], cal_times=hours[1::3])
    assert len(table) == fe.WEEK_HOURS
    assert table["time_utc"].iloc[0].endswith("T00:00Z")
    assert table["b_reading"].isna().to_numpy().tolist() == (~keep_b[wk]).tolist()
    miss = keep_b[wk] & (np.abs(y_b[wk] - pred_b[wk]) > q)
    assert table["b_missed_scp"].to_numpy().tolist() == miss.tolist()
    nb = int(table["b_valid"].sum())
    chosen = tab.set_index("start").loc[start]
    assert (nb - table["b_missed_scp"].sum()) / nb == pytest.approx(chosen["cov_b"], abs=0)
    assert (table["b_missed_gapcal"] <= table["b_valid"]).all()
    assert table["in_test"].sum() + table["in_cal"].sum() <= len(table)
