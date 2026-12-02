"""Tests of code/paper_tables.py on small synthetic inputs (no real data, nothing written outside tmp_path).

1. in_subset / restrict: the ablation-subset ranges per dataset (start inclusive, end exclusive, other datasets out).
2. summarize_cells: the ratio is method / gam_nt_global per deployment (geometric mean), deployments excluded from
   the opponents' pairing are left out, the nominal rule and the deployment count against the subset.
3. best_published: smallest mean interval score among the nominal published rows; non-nominal rows, DM-Mask, rows
   with more than 5% unbounded pairs and LR-only rows in a KRG cell are not candidates; no nominal row gives None.
4. cov_tex: bold exactly when nominal; -- without a result.
5. render_grid: the LR-only row carries the mark and the LR numbers in a KRG table, no mark in the LR table, GapCal's
   ratio is 1.00, a missing row is -- and recorded as a problem.
6. render_best: the closing counts of the 20 cells and of the 16 air-quality cells.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_paper_tables.py -q

"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import paper_tables as pt


def _cell_row(**kw: object) -> dict[str, object]:
    """One cells.csv row with neutral defaults."""
    row: dict[str, object] = {c: math.nan for c in pt.CELL_COLUMNS}
    row.update({"dataset": "aqi437", "scheme": "cluster", "base": "krg", "input": "cheap", "source": "e7",
                "kind": "cheap", "score": "abs", "n_deploy": 50, "n_expected": 50, "n_cov_nonfinite": 0,
                "nominal": "yes", "below85": 0.1, "inf_pairs": 0.0, "ratio_n": 50, "ratio_excluded": 0,
                "ratio_verdict": "significantly larger", "fewer_test_times": False, "cov_mean": 0.9, "cov_lo": 0.89,
                "cov_hi": 0.91, "ratio_gm": 1.2, "ratio_lo": 1.1, "ratio_hi": 1.3})
    row.update(kw)
    if "predictor" not in kw:
        row["predictor"] = row["base"]
    return row


def _cells(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=pt.CELL_COLUMNS)


# ----------------------------------------------------------------------------- 1 subset


def test_in_subset_ranges() -> None:
    ds = pd.Series(["aqi36", "aqi36", "aqi36", "aqs_pm25", "aqs_pm25", "aqs_pm25", "metr_la", "metr_la", "other"])
    dep = pd.Series([29, 30, 79, 9, 10, 29, 20, 70, 40])
    got = pt.in_subset(ds, dep).tolist()
    assert got == [False, True, True, False, True, True, True, False, False]


def test_restrict_drops_and_counts() -> None:
    df = pd.DataFrame({"dataset": ["aqi437"] * 4, "scheme": ["cluster"] * 4, "deploy": [10, 30, 79, 80],
                       "x": [1, 2, 3, 4]})
    dropped: dict[str, int] = {}
    out = pt.restrict(df, "cheap metrics.csv", dropped)
    assert out["deploy"].tolist() == [30, 79]
    assert dropped == {"cheap metrics.csv": 2}


# ----------------------------------------------------------------------------- 2 summaries


def _frame_rows(method: str, source: str, deploys: list[int], is_vals: list[float], covs: list[float],
                base: str = "krg", score: str = "abs", predictor: str | None = None,
                inp: str = "cheap") -> list[dict[str, object]]:
    return [{"dataset": "aqi437", "scheme": "cluster", "base": base, "source": source, "method": method,
             "score": score, "predictor": predictor or base, "deploy": d, "cov": c, "loc_all": math.nan,
             "width": 1.0, "inf_pairs": 0.0, "is": v, "is_mean": math.nan, "n_pairs": 100.0, "n_times": math.nan,
             "input": inp} for d, v, c in zip(deploys, is_vals, covs, strict=True)]


def test_summarize_ratio_direction_and_exclusion() -> None:
    deps = [30, 31, 32, 33]
    rows = _frame_rows(pt.REF, "e11", deps, [1.0, 2.0, 1.0, 2.0], [0.91, 0.90, 0.92, 0.91], inp="ours")
    rows += _frame_rows("scp_b", "e7", deps, [2.0, 4.0, 2.0, 100.0], [0.80, 0.82, 0.81, 0.79])
    frame = pd.DataFrame(rows)
    cells = pt.summarize_cells(frame, {}, frozenset({("aqi437", "cluster", 33)}))
    opp = cells[cells["method"] == "scp_b"].iloc[0]
    assert opp["ratio_gm"] == pytest.approx(2.0)
    assert int(opp["ratio_n"]) == 3 and int(opp["ratio_excluded"]) == 1
    assert opp["nominal"] == "no" and int(opp["n_deploy"]) == 4 and int(opp["n_expected"]) == 50
    assert opp["below85"] == pytest.approx(1.0)
    ref = cells[cells["method"] == pt.REF].iloc[0]
    assert ref["ratio_gm"] == pytest.approx(1.0) and ref["nominal"] == "yes"


def test_summarize_e15_rows_use_their_own_exclusions() -> None:
    deps = [30, 31, 32]
    rows = _frame_rows(pt.REF, "e11", deps, [1.0, 1.0, 1.0], [0.9] * 3, inp="ours")
    rows += _frame_rows("loo_nt_sc", "e11", deps, [3.0, 3.0, 9.0], [0.9] * 3, inp="e15")
    cells = pt.summarize_cells(pd.DataFrame(rows), {}, frozenset(), frozenset({("aqi437", "cluster", 32)}))
    r = cells[cells["method"] == "loo_nt_sc"].iloc[0]
    assert r["input"] == "e15" and r["ratio_gm"] == pytest.approx(3.0) and int(r["ratio_n"]) == 2


# ----------------------------------------------------------------------------- 3 best published


def test_best_published_picks_smallest_nominal() -> None:
    cells = _cells([
        _cell_row(method="scp_b", is_mean=100.0, nominal="no"),                       # not nominal
        _cell_row(method="geocp_alg1", is_mean=120.0),                                # candidate
        _cell_row(source="heavy", method="condconf", is_mean=110.0),                  # best
        _cell_row(method="cpmda_radius", is_mean=50.0),                               # DM-Mask: not published
        _cell_row(source="heavy", method="sw_snap_global", predictor="gp", is_mean=60.0, inf_pairs=0.2),  # unbounded
        _cell_row(source="heavy", method="lscp_jx", base="lr", is_mean=40.0),          # LR only
        _cell_row(source="e11", method=pt.REF, is_mean=90.0),
    ])
    best = pt.best_published(cells, "aqi437", "cluster", "krg")
    assert best is not None and best[0].method == "condconf"
    best_lr = pt.best_published(cells, "aqi437", "cluster", "lr")
    assert best_lr is not None and best_lr[0].method == "lscp_jx"


def test_best_published_includes_slscp_and_none() -> None:
    cells = _cells([_cell_row(source="heavy", method="slscp_snap_global", predictor="gp", is_mean=10.0),
                    _cell_row(method="scp_b", is_mean=5.0, nominal="no")])
    best = pt.best_published(cells, "aqi437", "cluster", "krg")
    assert best is not None and best[0].label == "sLSCP"
    assert pt.best_published(cells, "aqi437", "isolated", "krg") is None
    only_bad = _cells([_cell_row(method="scp_b", is_mean=5.0, nominal="no"),
                       _cell_row(method="omnist", is_mean=5.0, nominal="too_few")])
    assert pt.best_published(only_bad, "aqi437", "cluster", "krg") is None


# ----------------------------------------------------------------------------- 4 nominal bold


def test_cov_tex_bold_only_when_nominal() -> None:
    assert pt.cov_tex(pd.Series(_cell_row(cov_mean=0.9077, nominal="yes"))) == r"\textbf{90.8}"
    assert pt.cov_tex(pd.Series(_cell_row(cov_mean=0.9077, nominal="no"))) == "90.8"
    assert pt.cov_tex(pd.Series(_cell_row(cov_mean=0.9077, nominal="too_few"))) == "90.8"
    assert pt.cov_tex(None) == "--"
    assert pt.cov_tex(pd.Series(_cell_row(cov_mean=math.nan))) == "--"


# ----------------------------------------------------------------------------- 5 grid and LR-only rows


def _grid_cells() -> pd.DataFrame:
    rows = []
    for base in ("krg", "lr"):
        rows.append(_cell_row(source="e11", method=pt.REF, base=base, cov_mean=0.908, ratio_gm=1.0))
        rows.append(_cell_row(method="scp_b", base=base, cov_mean=0.734, nominal="no", ratio_gm=1.44))
    rows.append(_cell_row(source="heavy", method="lscp_jx", base="lr", cov_mean=0.707, nominal="no", ratio_gm=1.25))
    return _cells(rows)


def _row_line(r: pt.Rendered, label: str) -> str:
    return next(x for x in r.lines if x.startswith(label + " &"))


def test_render_grid_lr_only_row() -> None:
    cells = _grid_cells()
    krg = pt.render_grid(cells, "krg", ("aqi437",), ("cluster",), "t.tex")
    line = _row_line(krg, "LSCP-QR" + pt.LR_MARK)
    assert "70.7 & 1.25" in line
    assert any("base lr" in e and "| jx |" in e for e in krg.log)
    lr = pt.render_grid(cells, "lr", ("aqi437",), ("cluster",), "t.tex")
    assert any(x.startswith("LSCP-QR &") for x in lr.lines)
    assert not any(pt.LR_MARK in x for x in lr.lines)


def test_render_grid_ref_missing_and_bold() -> None:
    r = pt.render_grid(_grid_cells(), "krg", ("aqi437",), ("cluster",), "t.tex")
    assert r"\GapCal{} & \textbf{90.8} & 1.00" in _row_line(r, r"\GapCal{}")
    assert "73.4 & 1.44" in _row_line(r, "Split CP")
    geo = _row_line(r, "GeoCP")
    assert "-- & --" in geo
    assert any("geocp" in p for p in r.problems)
    assert r.lines[0].startswith(r"\begin{tabular}") and r.lines[-1] == r"\end{tabular}"


# ----------------------------------------------------------------------------- 6 best table counts


def test_render_best_counts() -> None:
    rows = []
    for d in pt.ENV:
        for s in pt.GAP_SCHEMES:
            for b in pt.BASES:
                rows.append(_cell_row(dataset=d, scheme=s, base=b, source="e11", method=pt.REF, is_mean=1.0,
                                      nominal="no" if d == "nrel_al" else "yes", ratio_gm=1.0))
                if d != "aqi36":
                    verdict = "not significant" if d == "nrel_al" else "significantly larger"
                    rows.append(_cell_row(dataset=d, scheme=s, base=b, method="scp_b", is_mean=2.0,
                                          ratio_verdict=verdict))
    r = pt.render_best(_cells(rows))
    all20, aq16 = r.comments
    assert "GapCal nominal in 16/20" in all20
    assert "above 1 (GapCal significantly better) 12" in all20 and "contains 1 4" in all20
    assert "no nominal published approach 4" in all20
    assert "GapCal nominal in 16/16" in aq16 and "above 1 (GapCal significantly better) 12" in aq16
    assert "contains 1 0" in aq16 and "no nominal published approach 4" in aq16
    body = [x for x in r.lines if "% " in x and " best=" in x]
    assert len(body) == 20
    assert sum(1 for x in body if " none " in f" {x.split('&')[3].strip()} ") == 4


# ----------------------------------------------------------------------------- 7 best competitor (all configurations)


def test_best_competitor_takes_every_configuration() -> None:
    cells = _cells([
        _cell_row(method="scp_b", is_mean=100.0, nominal="no"),                                    # not nominal
        _cell_row(source="heavy", method="sw_snap_global", predictor="gp", is_mean=80.0),         # nominal
        _cell_row(source="heavy", method="sw_snap_local", predictor="gp", is_mean=70.0),          # nominal, smaller
        _cell_row(method="cpmda_radius", is_mean=75.0),                                            # adaptation: in
        _cell_row(method="ours_m", is_mean=10.0),                                                  # our own: out
        _cell_row(source="heavy", method="fx_match_gamma", is_mean=10.0),                          # hybrid: out
        _cell_row(source="heavy", method="scp_a_jxsub", is_mean=10.0),                             # control: out
        _cell_row(source="heavy", method="slscp_snap_global", predictor="gp", is_mean=5.0, inf_pairs=0.2),  # unbounded
        _cell_row(source="e11", method=pt.REF, is_mean=90.0),                                      # GapCal itself
        _cell_row(source="e11", method="loo_t_sc", is_mean=1.0),                                   # our variant
    ])
    best = pt.best_competitor(cells, "aqi437", "cluster", "krg")
    assert best is not None and best[0] == "SW (local)" and best[1]["method"] == "sw_snap_local"
    with_adapt = _cells([_cell_row(method="cpmda_radius", is_mean=60.0),
                         _cell_row(source="heavy", method="sw_snap_local", predictor="gp", is_mean=70.0)])
    b2 = pt.best_competitor(with_adapt, "aqi437", "cluster", "krg")
    assert b2 is not None and b2[1]["method"] == "cpmda_radius"
    assert pt.best_competitor(cells, "aqi437", "isolated", "krg") is None


def test_best_competitor_unknown_configuration_raises() -> None:
    cells = _cells([_cell_row(method="brand_new_method", is_mean=1.0)])
    with pytest.raises(KeyError):
        pt.best_competitor(cells, "aqi437", "cluster", "krg")


def test_render_best_all_counts_and_none() -> None:
    rows = [_cell_row(source="e11", method=pt.REF, dataset=d, scheme=s, is_mean=90.0, ratio_gm=1.0)
            for d in pt.ENV for s in pt.GAP_SCHEMES]
    rows.append(_cell_row(source="heavy", method="sw_snap_global", predictor="gp", is_mean=95.0,
                          ratio_verdict="significantly larger"))
    rows.append(_cell_row(method="omnist", scheme="isolated", is_mean=95.0, ratio_verdict="not significant"))
    r = pt.render_best_all(_cells(rows), "krg", "tab_best_all.tex")
    body = "\n".join(r.lines)
    assert body.count("& none &") == 8 and "SW" in body and "OmniST-M" in body
    assert any("GapCal nominal in 10/10" in c and "a competitor is nominal in 2" in c
               and "above 1 (GapCal significantly better) 1" in c and "contains 1 1" in c for c in r.comments)

