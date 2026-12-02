"""Tests of code/paper_tables_rq6.py on small synthetic inputs (no real data, nothing written outside tmp_path).

1. Location share: per deployment, among the targets with a valid pair, the share with time coverage >= 90%
   (targets without a pair are not in the denominator); the cell value is the mean over deployments (not pooled over
   targets); an unbounded target (width inf, every pair covered) counts as reaching 90%.
2. Unbounded targets: their mean share over deployments and pooled count; they are left out of the width.
3. Width ratio: per deployment method / gam_nt_global on common deployments, geometric mean; a deployment whose
   target set differs from --ours is left out of the opponents' pairing.
4. Timing: GapCal stages summed per deployment and the median taken over deployments (not the sum of medians);
   Split CP = sec_pools + sec_method of scp_b KRG; SW = sec_method of sw_snap_global; NaN ignored by the median.
5. Rendering: bold exactly when the unrounded location share is >= 90%; -- without a result; small minutes.
6. e12_check: the location shares agree with e12_report on the same deployments.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_paper_tables_rq6.py -q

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

import paper_tables as pt
import paper_tables_rq6 as rq
import uk_e7_report as er

DS, SCH = "aqi437", "cluster"
D0, D1 = 30, 31  # inside the ablation subset of aqi437


def _target(dep: int, sensor: int, variant: str, cov: float, width: float, n_pairs: int = 10, base: str = "krg",
            isc: float = 1.0) -> dict[str, object]:
    """One targets.csv row."""
    return {"dataset": DS, "scheme": SCH, "deploy": dep, "sensor": sensor, "base": base, "variant": variant,
            "cov": cov if n_pairs else math.nan, "width": width if n_pairs else math.nan,
            "is": (isc if math.isfinite(width) else math.nan) if n_pairs else math.nan, "n_pairs": n_pairs,
            "q0": 1.0, "kappa": 1.0, "mu": math.nan, "log_d1": 0.0, "n_dom": 20, "flag": False,
            "m": math.nan}


def _targets() -> pd.DataFrame:
    rows = []
    # deployment D0: 4 targets with a pair + 1 without; gapcal: 2 of 4 reach 90%; pac_n: 3 of 4 (one unbounded).
    for s, c in enumerate([0.95, 0.92, 0.5, 0.8]):
        rows.append(_target(D0, s, rq.REF, c, 2.0))
    rows.append(_target(D0, 9, rq.REF, 1.0, 2.0, n_pairs=0))
    for s, (c, w) in enumerate([(0.95, 4.0), (0.92, 4.0), (1.0, math.inf), (0.8, 4.0)]):
        rows.append(_target(D0, s, rq.PAC, c, w))
    rows.append(_target(D0, 9, rq.PAC, 1.0, 4.0, n_pairs=0))
    # deployment D1: 2 targets; gapcal: 2 of 2 reach 90%; pac_n: 0 of 2.
    for s in range(2):
        rows.append(_target(D1, s, rq.REF, 0.9, 1.0))
        rows.append(_target(D1, s, rq.PAC, 0.5, 3.0))
    return pd.DataFrame(rows)


def _metrics(method: str, predictor: str, dep: int, share: float, width: float, sec: float) -> dict[str, object]:
    """One metrics.csv row of an opponent."""
    return {"dataset": DS, "scheme": SCH, "deploy": dep, "predictor": predictor, "method": method, "score": "abs",
            "n_targets": 4, "n_test_pairs": 40, "cov": 0.8, "share_loc90": share, "width_finite": width,
            "share_pairs_inf": 0.0, "is_mean": 5.0, "is_finite": 5.0, "sec_method": sec, "n_test_times_used": 100}


def _inputs(sites_differ: bool = False) -> pt.Inputs:
    t = _targets()
    cheap_m = pd.DataFrame([_metrics("scp_b", "krg", D0, 0.25, 1.0, 0.01), _metrics("scp_b", "krg", D1, 0.5, 0.5, 0.03),
                            _metrics("scp_b", "lr", D0, 0.2, 1.0, 0.02), _metrics("scp_b", "lr", D1, 0.4, 0.5, 0.02)])
    heavy_m = pd.DataFrame([_metrics("sw_snap_global", "gp", D0, 0.6, 4.0, 2.0),
                            _metrics("sw_snap_global", "gp", D1, 0.7, 4.0, 4.0)])
    sens = {D0: [0, 1, 2, 3, 9], D1: [0, 1]}
    sites = pd.DataFrame([{"dataset": DS, "scheme": SCH, "deploy": d, "sensor": s} for d, v in sens.items()
                          for s in v])
    if sites_differ:  # the cheap run of D1 has another target set
        sites = pd.concat([sites, pd.DataFrame([{"dataset": DS, "scheme": SCH, "deploy": D1, "sensor": 7}])])
    cheap_d = pd.DataFrame({"dataset": DS, "scheme": SCH, "deploy": [D0, D1], "sec_pools": [1.0, 3.0],
                            "n_test_t": [100, 100]})
    heavy_d = pd.DataFrame({"dataset": DS, "scheme": SCH, "deploy": [D0, D1], "sec_setup_cov_global": [0.5, 0.7]})
    ours_d = pd.DataFrame({"dataset": DS, "scheme": SCH, "deploy": [D0, D1], "n_observed": [400, 400],
                           "n_unobserved": [37, 37]})
    for i, (name, cols) in enumerate(rq.GAPCAL_STAGES.items()):
        for c in cols:
            ours_d[c] = [1.0 * (i + 1), 10.0 * (i + 1)]
    for c in (*rq.NOT_COUNTED, "sec_total", "sec_e12_total"):
        ours_d[c] = 0.0
    return pt.Inputs(t, ours_d, pd.DataFrame(columns=[*pt.KEY, "error"]), (),
                     er.GroupData(kind="cheap", metrics=cheap_m, sites=sites, deploy=cheap_d),
                     er.GroupData(kind="heavy", metrics=heavy_m, sites=sites.iloc[:0], deploy=heavy_d))


def _summary(inp: pt.Inputs) -> pd.DataFrame:
    excl = pt.opponent_exclusions(inp)
    return rq.location_summary(rq.location_frame(inp), inp, excl)


def _row(s: pd.DataFrame, key: str, base: str = "krg") -> pd.Series:
    r = rq._pick(s, DS, SCH, base, key)
    assert r is not None
    return r


# ----------------------------------------------------------------------------- 1, 2 location share, unbounded


def test_location_share_is_deployment_mean_over_targets_with_pairs() -> None:
    s = _summary(_inputs())
    g = _row(s, "gapcal")
    # D0: 2/4 (the target without a pair is not counted), D1: 2/2; mean of deployments = 0.75 (pooled would be 4/6).
    assert g["loc_mean"] == pytest.approx(0.75)
    assert int(g["n_deploy"]) == 2 and int(g["n_targets"]) == 6
    assert not bool(g["loc_ge90"])


def test_unbounded_target_counts_as_covered_and_is_left_out_of_width() -> None:
    s = _summary(_inputs())
    p = _row(s, "gapcal_l")
    assert p["loc_mean"] == pytest.approx((3 / 4 + 0 / 2) / 2)  # the unbounded target reaches 90%
    assert p["inf_targets_mean"] == pytest.approx((1 / 4 + 0) / 2)
    assert int(p["n_inf_targets"]) == 1 and int(p["n_inf_covered_lt90"]) == 0
    # width of D0 over the 3 bounded targets = 4, of D1 = 3; GapCal 2 and 1 -> ratios 2 and 3.
    assert p["width_ratio_gm"] == pytest.approx(math.sqrt(2.0 * 3.0))
    assert int(p["width_ratio_n"]) == 2


def test_opponent_share_is_share_loc90_mean() -> None:
    s = _summary(_inputs())
    assert _row(s, "scp_b")["loc_mean"] == pytest.approx(0.375)
    assert _row(s, "scp_b", "lr")["loc_mean"] == pytest.approx(0.3)
    assert _row(s, "sw")["loc_mean"] == pytest.approx(0.65)  # gp rows under both bases
    assert _row(s, "sw", "lr")["loc_mean"] == pytest.approx(0.65)


# ----------------------------------------------------------------------------- 3 width ratio pairing


def test_width_ratio_is_paired_geometric_mean() -> None:
    s = _summary(_inputs())
    assert _row(s, "gapcal")["width_ratio_gm"] == 1.0
    # scp_b KRG: 1/2 and 0.5/1 -> 0.5; SW: 4/2 and 4/1 -> sqrt(8)
    assert _row(s, "scp_b")["width_ratio_gm"] == pytest.approx(0.5)
    assert _row(s, "sw")["width_ratio_gm"] == pytest.approx(math.sqrt(8.0))


def test_deployment_with_other_target_set_left_out_of_opponent_pairing() -> None:
    s = _summary(_inputs(sites_differ=True))
    sw = _row(s, "sw")
    assert int(sw["width_ratio_n"]) == 1 and int(sw["width_ratio_excluded"]) == 1
    assert sw["width_ratio_gm"] == pytest.approx(2.0)
    assert sw["loc_mean"] == pytest.approx(0.65)  # unpaired numbers keep the deployment
    assert int(_row(s, "gapcal_l")["width_ratio_excluded"]) == 0


# ----------------------------------------------------------------------------- 4 timing


def test_median_or_nan_ignores_non_finite() -> None:
    assert rq.median_or_nan([1.0, math.nan, 3.0, math.inf]) == 2.0
    assert math.isnan(rq.median_or_nan([math.nan]))


def test_cost_medians_of_per_deployment_sums() -> None:
    inp = _inputs()
    od = inp.ours_deploy
    od.loc[:, "sec_gbm"] = [100.0, 0.0]  # stage sums of D0 and D1 cross: the median of totals is not a sum of medians
    cost, problems = rq.cost_summary(inp, {f"ours_{DS}": (2.5, 3)})
    assert not problems
    r = cost[(cost["dataset"] == DS) & (cost["scheme"] == "all")].iloc[0]
    pool = np.array([5 * 1.0, 5 * 10.0])
    scale = np.array([2.0 + 2.0 + 100.0, 20.0 + 20.0 + 0.0])
    quant = np.array([3.0, 30.0])
    tot = pool + scale + quant
    assert r["gapcal_total_sec"] == pytest.approx(np.median(tot))
    assert r["gapcal_scale_sec"] == pytest.approx(np.median(scale))
    assert r["gapcal_total_min"] == pytest.approx(np.median(tot) / 60.0)
    assert r["gapcal_peak_gib"] == 2.5 and int(r["n_sensors"]) == 437
    assert r["splitcp_total_sec"] == pytest.approx(np.median([1.01, 3.03]))
    assert r["sw_method_sec"] == pytest.approx(3.0) and r["sw_setup_cov_global_sec"] == pytest.approx(0.6)
    one = cost[(cost["dataset"] == DS) & (cost["scheme"] == "random")].iloc[0]
    assert int(one["gapcal_n_deploy"]) == 0 and math.isnan(one["gapcal_total_sec"])


def test_cost_missing_column_is_a_problem() -> None:
    inp = _inputs()
    inp.ours_deploy = inp.ours_deploy.drop(columns=["sec_gbm"])
    cost, problems = rq.cost_summary(inp, {})
    assert any("sec_gbm" in p for p in problems)
    r = cost[(cost["dataset"] == DS) & (cost["scheme"] == "all")].iloc[0]
    assert math.isnan(r["gapcal_total_sec"]) and math.isnan(r["gapcal_peak_gib"])
    tex = rq.render_cost(cost)
    assert any(r"AQI-437 & 437 & -- & -- &" in ln for ln in tex.lines)


# ----------------------------------------------------------------------------- 5 rendering


def test_bold_exactly_at_or_above_90() -> None:
    base = {"n_deploy": 50, "loc_ge90": True, "width_ratio_gm": 1.234}
    assert rq._loc_tex(pd.Series({**base, "loc_mean": 0.9})) == r"\textbf{90.0}"
    assert rq._loc_tex(pd.Series({**base, "loc_mean": 0.8996, "loc_ge90": False})) == "90.0"
    assert rq._loc_tex(None) == "--"
    assert rq._ratio_tex(pd.Series({**base, "loc_mean": 0.5})) == "1.23"
    assert rq._num(0.004, 2) == r"$<$0.01" and rq._num(0.0, 2) == "0.00" and rq._num(math.nan, 2) == "--"


def test_render_location_marks_missing_cells() -> None:
    s = _summary(_inputs())
    out = rq.render_location(s, "krg", "tab_location.tex")
    gap = next(ln for ln in out.lines if ln.startswith(r"\GapCal{} &"))
    assert gap.split(" & ")[1:3] == ["75.0", "1.00"]
    assert gap.split(" & ")[3] == "--"  # isolated hold-out has no result
    assert any("AQS" in p for p in out.problems)
    unb = next(ln for ln in out.lines if ln.startswith(r"\quad unbounded"))
    assert r"\multicolumn{2}{c}{12.5}" in unb


# ----------------------------------------------------------------------------- 6 check against e12_report


def test_e12_check_agrees() -> None:
    inp = _inputs()
    excl = pt.opponent_exclusions(inp)
    s = rq.location_summary(rq.location_frame(inp), inp, excl)
    out, lines, bad = rq.e12_check(inp, s, excl, {})
    assert bad == 0 and lines
    have = out[out["n_deploy"] > 0]
    assert set(have["e12_check"]) == {"same"}
