"""Tests of code/paper_tables_v3.py on small stand-in inputs (and the read-only evidence csv for the predictions).

1. v3_main_rows / ref_switched: GapCal row on gam_t_global, sLSCP right after GSCP, paper_tables restored afterwards.
2. render_grid under ref_switched: the GapCal row is gam_t_global with ratio 1.00 and sLSCP appears.
3. shares: share of deployments with coverage >= 90% and >= 89%.
4. _cov / _ratio: bold when nominal, the circle when the 95% interval contains 1, 1.00 for GapCal.
5. render_admin: header blocks, LR mark and LR numbers for LSCP-QR in the KRG table, -- for a missing cell.
6. admin_cells: a confirmation number differing from the recomputed one, or a wrong deployment count, stops the build.
7. selection_check: SW / M* compared with the inverse of the selection's M* / SW; a difference above 1e-4 fails.
8. prediction_table: outcomes and numbers of evidence/E17_conf_report.csv, P8 criterion from the frozen file, a
   reading other than confirmation passed fails.
9. Unbounded-interval rule: rule_stats (e11_vs_opponents' inf and judged: 5% is still judged, above is not, no finite
   interval score is not), cov_finite_lookup (targets.csv and metrics.csv groups), render_admin writes -- and
   the double dagger for a line that is not judged and unjudged_notes lists it, conf_cells copies the report columns and
   check_conf_against_report catches a changed value.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_paper_tables_v3.py -q

"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e17_conf_report as cr
import e17_tally as tally
import paper_tables as pt
import paper_tables_v3 as v3

REPORT = ROOT / "evidence" / "E17_conf_report.csv"
FROZEN = ROOT / "evidence" / "E17_frozen.json"


# ----------------------------------------------------------------------------- 1, 2 synthetic rows


def test_v3_main_rows_switch_reference_and_insert_slscp() -> None:
    rows = v3.v3_main_rows(True)
    keys = [r.key for r in rows]
    assert keys.index("slscp") == keys.index("gscp") + 1
    assert next(r for r in rows if r.key == "gapcal").method == "gam_t_global"
    plain = v3.v3_main_rows(False)
    assert len(plain) == len(pt.MAIN_ROWS) and "slscp" not in [r.key for r in plain]
    assert next(r for r in pt.MAIN_ROWS if r.key == "gapcal").method == "gam_nt_global"


def test_ref_switched_restores_on_error() -> None:
    old_ref, old_rows = pt.REF, pt.MAIN_ROWS
    with pytest.raises(RuntimeError), v3.ref_switched(v3.v3_main_rows(True)):
        assert pt.REF == "gam_t_global" and len(pt.MAIN_ROWS) == len(old_rows) + 1
        raise RuntimeError("boom")
    assert pt.REF == old_ref and pt.MAIN_ROWS is old_rows


def _cell(ds: str, scheme: str, base: str, source: str, method: str, score: str, pred: str, cov: float,
          ratio: float) -> dict[str, object]:
    return {"dataset": ds, "scheme": scheme, "base": base, "input": "x", "source": source, "kind": "k",
            "method": method, "score": score, "predictor": pred, "n_deploy": 10, "n_expected": 10,
            "n_cov_nonfinite": 0, "cov_mean": cov, "cov_lo": cov - 0.01, "cov_hi": cov + 0.01,
            "nominal": "yes" if cov >= 0.9 else "no", "below85": 0.1, "width": 1.0, "is_mean": 2.0, "inf_pairs": 0.0,
            "ratio_gm": ratio, "ratio_lo": ratio - 0.02, "ratio_hi": ratio + 0.02, "ratio_n": 10,
            "ratio_excluded": 0, "ratio_verdict": "significantly larger", "n_times_median": 1.0, "fewer_test_times": False}


def test_render_grid_with_v3_rows() -> None:
    cells = pd.DataFrame([_cell("aqi36", "cluster", "krg", "e11", "gam_t_global", "abs", "krg", 0.91, 1.0),
                          _cell("aqi36", "cluster", "krg", "e11", "gam_nt_global", "abs", "krg", 0.92, 0.97),
                          _cell("aqi36", "cluster", "krg", "heavy", "slscp_snap_global", "abs", "gp", 0.93, 1.21),
                          _cell("aqi36", "cluster", "krg", "heavy", "gscp_snap_global", "abs", "gp", 0.92, 1.1)])
    with v3.ref_switched(v3.v3_main_rows(True)):
        t = pt.render_grid(cells, "krg", ("aqi36",), ("cluster",), "tab_main.tex")
    body = [ln for ln in t.lines if "%" in ln]
    gap = next(ln for ln in body if ln.startswith(r"\GapCal{}"))
    assert gap.endswith("% gam_t_global abs") and r"\textbf{91.0} & 1.00" in gap
    i_gscp = next(i for i, ln in enumerate(body) if ln.startswith("GSCP"))
    assert body[i_gscp + 1].startswith("sLSCP & \\textbf{93.0} & 1.21")


# ----------------------------------------------------------------------------- 3, 4 shares and formatting


def test_shares() -> None:
    f = pd.DataFrame({"split": "admin", "base": "krg", "source": "g", "method": "m", "score": "abs",
                      "predictor": "krg", "deploy": [1000, 1001, 1002, 1003, 1004],
                      "cov": [0.95, 0.9, 0.895, 0.88, np.nan]})
    ge90, ge89 = v3.shares(f, "krg", "g", "m", "abs", "krg")
    assert ge90 == pytest.approx(0.5) and ge89 == pytest.approx(0.75)
    assert all(math.isnan(x) for x in v3.shares(f, "lr", "g", "m", "abs", "lr"))


def test_cov_and_ratio_format() -> None:
    r = pd.Series({"cov_mean": 0.9123, "nominal": 1.0, "ratio_gm": 1.034, "ratio_lo": 0.99, "ratio_hi": 1.08})
    assert v3._cov(r) == r"\textbf{91.2}"
    assert v3._ratio(r, False) == r"1.03$^{\circ}$"
    assert v3._ratio(r, True) == "1.00"
    r2 = r.copy()
    r2["nominal"], r2["ratio_lo"] = 0.0, 1.01
    assert v3._cov(r2) == "91.2" and v3._ratio(r2, False) == "1.03"
    assert v3._cov(None) == "--" and v3._ratio(None, False) == "--"


# ----------------------------------------------------------------------------- 5 admin table


def _admin_cells(skip: set[tuple[str, str, str]] | None = None) -> pd.DataFrame:
    rows = []
    skip = skip or set()
    for b in v3.BLOCKS:
        for base in ("krg", "lr"):
            for i, spec in enumerate((*v3.ADMIN_ROWS, *v3.ADMIN_EXTRA)):
                if (spec.pred == "lr" and base != "lr") or (b.key, base, spec.key) in skip:
                    continue
                cov = 0.80 + 0.01 * i + (0.005 if base == "lr" else 0.0)
                rows.append({"block": b.key, "dev": b.dev, "dataset": b.dataset, "year": b.year or "2023",
                             "base": base, "row": spec.key, "in_table": spec.in_table, "group": spec.group,
                             "method": spec.method, "score": spec.score, "predictor": spec.predictor(base),
                             "n_deploy": b.n_expected, "n_expected": b.n_expected, "cov_mean": cov,
                             "cov_lo": cov - 0.01, "cov_hi": cov + 0.01, "nominal": float(cov >= 0.9),
                             "below85": 0.2, "share_ge90": 0.5, "share_ge89": 0.6, "width_mean": 1.0, "is_mean": 2.0,
                             "ratio_gm": 1.0 if spec.key == "gapcal" else 1.1, "ratio_lo": 1.05, "ratio_hi": 1.15,
                             "ratio_n": b.n_expected, "ratio_excluded": 0})
    return pd.DataFrame(rows, columns=v3.ADMIN_COLUMNS)


def test_render_admin_layout_lr_mark_and_missing() -> None:
    cells = _admin_cells({("aqs_2024", "krg", "omnist")})
    t = v3.render_admin(cells, "krg", "tab_admin.tex")
    assert r"\multicolumn{9}{c}{Development data}" in t.lines[2]
    assert r"\multicolumn{9}{c}{Data not used before the method was frozen}" in t.lines[2]
    assert r"\multicolumn{3}{c}{AQS 2024 (46)}" in t.lines[4]
    jx = next(ln for ln in t.lines if ln.startswith("LSCP-QR"))
    assert jx.startswith(r"LSCP-QR$^{\ast}$ & 84.5 & 20 & 1.10")  # LR numbers (cov 0.80 + 0.04 + 0.005)
    om = next(ln for ln in t.lines if ln.startswith("OmniST-M")).split(" & ")
    assert om[10:13] == ["--", "--", "--"] and len(t.problems) == 1
    gap = next(ln for ln in t.lines if ln.startswith(r"\GapCal{}"))
    assert gap.count("1.00") == 6 and gap.endswith("% gam_t_global_f01 abs [e17fam]")
    lr = v3.render_admin(cells, "lr", "tab_admin_lr.tex")
    assert next(ln for ln in lr.lines if ln.startswith("LSCP-QR")).startswith("LSCP-QR & 84.5")
    n_rules = sum(1 for ln in t.lines if ln == r"\midrule")
    assert n_rules == 4  # under the header and between the four groups


# ----------------------------------------------------------------------------- 6 admin_cells checks


def _wide(block: v3.Block, n: int, cov: float) -> pd.DataFrame:
    rows = []
    for base in ("krg", "lr"):
        for spec in v3.ADMIN_ROWS:
            if spec.pred == "lr" and base != "lr":
                continue
            rows.append({"year": block.key, "split": "admin", "base": base, "source": spec.group,
                         "method": spec.method, "score": spec.score, "predictor": spec.predictor(base),
                         "n_deploy": n, "cov_mean": cov, "cov_lo": cov - 0.01, "cov_hi": cov + 0.01, "nominal": 1.0,
                         "below85": 0.1, "width": 1.0, "is": 2.0, "ratio_to_mstar_gm": 1.1, "ratio_lo": 1.0,
                         "ratio_hi": 1.2, "ratio_n": n, "ratio_excluded": 0, "is_mstar": 0.0})
    return pd.DataFrame(rows)


def _yd() -> cr.YearData:
    return cr.YearData({"year": "t", "synth": False}, pd.DataFrame(), {}, pd.DataFrame(columns=["split"]),
                       pd.DataFrame(), set())


def test_admin_cells_checks() -> None:
    b = v3.BLOCKS[3]
    res = v3.admin_cells(b, _yd(), _wide(b, 46, 0.92), _wide(b, 46, 0.92))
    assert len(res.cells) == 2 * (len(v3.ADMIN_ROWS) + len(v3.ADMIN_EXTRA))
    assert res.problems == []  # only the extra rows are absent from the stand-in: logged, not problems
    assert sum("spare row" in ln for ln in res.log) == 2 * len(v3.ADMIN_EXTRA) - 1  # jx_dist: LR only
    with pytest.raises(v3.SelfCheckError, match="csv"):
        v3.admin_cells(b, _yd(), _wide(b, 46, 0.92), _wide(b, 46, 0.92 + 1e-9))
    with pytest.raises(v3.SelfCheckError, match="deployments"):
        v3.admin_cells(b, _yd(), _wide(b, 45, 0.92), None)


# ----------------------------------------------------------------------------- 7 selection check


def test_selection_check_uses_inverse_ratio() -> None:
    cells = _admin_cells()
    sel_rows = []
    for b in (x for x in v3.BLOCKS if x.dev):
        c = cells[cells["block"] == b.key]
        for base in ("krg", "lr"):
            cov = float(c[(c["row"] == "gapcal") & (c["base"] == base)]["cov_mean"].iloc[0])
            sel_rows.append({"entry": v3.MSTAR.label, "source": "fam", "dataset": b.dataset, "base": base,
                             "metric": "cov_mean", "value": cov + 5e-5})
        sel_rows.append({"entry": v3.MSTAR.label, "source": "fam ÷ sw", "dataset": b.dataset, "base": "krg",
                         "metric": "ratio_gm", "value": 1 / 1.1})
    lines, worst = v3.selection_check(cells, pd.DataFrame(sel_rows))
    assert worst == pytest.approx(5e-5) and len(lines) == 9
    sel_rows[0]["value"] += 1e-3
    with pytest.raises(v3.SelfCheckError):
        v3.selection_check(cells, pd.DataFrame(sel_rows))


# ----------------------------------------------------------------------------- 8 predictions


@pytest.mark.skipif(not REPORT.is_file() or not FROZEN.is_file(), reason="evidence files absent")
def test_prediction_table_from_evidence() -> None:
    rep = pd.read_csv(REPORT, low_memory=False, dtype={"year": str})
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    t = v3.prediction_table(rep, frozen)
    body = {ln.split(":")[0]: ln for ln in t.lines if ln[:1] == "P" and ln[1:2].isdigit()}
    assert set(body) == {f"P{i}" for i in range(1, 10)}
    assert " & fails & " in body["P4"] and " & reported & " in body["P7"]
    assert all(" & holds & " in body[k] for k in ("P1", "P2", "P3", "P5", "P6", "P8", "P9"))
    assert r"$\rho\ge0.6$" in body["P8"]
    assert "& 92.1 / 92.2 " in body["P1"]
    bad = rep.copy()
    bad.loc[(bad["entry"] == "reading") & (bad["metric"] == "verdict"), "value"] = "confirmation failed"
    with pytest.raises(v3.SelfCheckError, match="reading"):
        v3.prediction_table(bad, frozen)


def test_wide_table_roundtrip_of_comparison_values() -> None:
    vals = [cr._val("compare", "t", "admin", "krg", m, x, "e17fam", "gam_t_global_f01", "abs", "krg")
            for m, x in (("n_deploy", 3), ("cov_mean", 0.9), ("cov_lo", 0.88), ("cov_hi", 0.92), ("nominal", True),
                         ("below85", 0.0), ("width", 1.0), ("is", 2.0), ("ratio_to_mstar_gm", 1.0),
                         ("ratio_lo", math.nan), ("ratio_hi", math.nan), ("ratio_n", 0), ("ratio_excluded", 0),
                         ("is_mstar", True))]
    w = tally.wide_table(pd.DataFrame(vals))
    assert len(w) == 1 and w.iloc[0]["nominal"] == 1 and w.iloc[0]["is_mstar"] == 1


# ----------------------------------------------------------------------------- 9 unbounded-interval rule


def _frame(inf: list[float], isc: list[float], source: str = "heavy", method: str = "slscp_snap_global",
           pred: str = "gp") -> pd.DataFrame:
    n = len(inf)
    return pd.DataFrame({"dataset": "aqs_pm25", "scheme": "cluster", "base": "krg", "source": source,
                         "method": method, "score": "abs", "predictor": pred, "deploy": np.arange(1000, 1000 + n),
                         "cov": [0.95] * n, "loc_all": np.nan, "width": 1.0, "inf_pairs": inf, "is": isc,
                         "is_mean": np.nan, "n_pairs": 10.0, "n_times": np.nan, "split": "admin"})


def test_rule_stats_threshold_and_score() -> None:
    empty = pd.DataFrame(columns=[*v3.LOOKUP_KEY, "cov_finite", "known"])
    at = v3.rule_stats(_frame([0.05, 0.05], [2.0, 2.0]), empty)
    assert at["inf_share"] == 0.05 and at["judged"] is True  # not above 5%: judged
    above = v3.rule_stats(_frame([0.05, 0.0502], [2.0, 2.0]), empty)
    assert above["inf_share"] > v3.vo.INF_SHARE_MAX and above["judged"] is False
    no_score = v3.rule_stats(_frame([0.0, 0.0], [np.nan, np.nan]), empty)
    assert no_score["inf_share"] == 0.0 and no_score["judged"] is False
    assert math.isnan(at["cov_finite_mean"])  # no lookup: unknown
    none = v3.rule_stats(_frame([], []), empty)
    assert math.isnan(none["inf_share"]) and math.isnan(none["judged"])


def test_cov_finite_lookup_targets_and_metrics() -> None:
    t = pd.DataFrame({"dataset": "aqs_pm25", "scheme": "cluster", "deploy": [1000, 1000, 1000, 1001],
                      "sensor": [1, 2, 3, 1], "base": "krg", "variant": "g", "cov": [1.0, 0.5, 1.0, 0.8],
                      "width": [1.0, 2.0, np.inf, 1.0], "is": 1.0, "n_pairs": [10, 30, 20, 5]})
    opp = _frame([0.0, 0.2], [2.0, 2.0], source="cheap", method="geocp_atom", pred="krg")
    gs = {"ours": cr.GroupRuns("ours", (), targets=t), "cheap": cr.GroupRuns("cheap", (), frame=opp)}
    yd = cr.YearData({"year": "t", "synth": False}, pd.DataFrame(), gs, opp, pd.DataFrame(), set())
    cf = v3.cov_finite_lookup(yd).set_index(["source", "deploy"])
    assert cf.loc[("ours", 1000), "cov_finite"] == pytest.approx((10 * 1.0 + 30 * 0.5) / 40)  # unbounded target out
    assert cf.loc[("ours", 1001), "cov_finite"] == pytest.approx(0.8)
    assert bool(cf.loc[("cheap", 1000), "known"]) and cf.loc[("cheap", 1000), "cov_finite"] == pytest.approx(0.95)
    assert not bool(cf.loc[("cheap", 1001), "known"])  # unbounded pairs, no cov_finite column: unknown
    rs = v3.rule_stats(opp, v3.cov_finite_lookup(yd))
    assert math.isnan(rs["cov_finite_mean"]) and rs["inf_share"] == pytest.approx(0.1)


def test_render_admin_unjudged_line() -> None:
    cells = _admin_cells()
    cells["inf_share"], cells["judged"] = 0.0, True
    hit = (cells["block"] == "aqs_2024") & (cells["row"] == "slscp")
    cells.loc[hit, "inf_share"], cells.loc[hit, "judged"] = 0.42, False
    cells.loc[hit, "nominal"] = 1.0  # nominal by coverage, but not judged: printed without the nominal mark
    t = v3.render_admin(cells, "krg", "tab_admin.tex")
    sl = next(ln for ln in t.lines if ln.startswith("sLSCP")).split(" & ")
    assert "textbf" not in sl[10] and "ddagger" not in sl[10] and sl[12] == "--"  # AQS 2024: Cov., <85, Ratio
    assert sl[1:4] == ["89.0", "20", "1.10"]  # other blocks unchanged
    gs = next(ln for ln in t.lines if ln.startswith("GSCP")).split(" & ")
    assert "ddagger" not in gs[10] and gs[12] == "1.10"
    notes = v3.unjudged_notes(cells, "krg")
    assert notes[-1] == "% not judged: AQS 2024 slscp (slscp_snap_global/abs, base krg): unbounded 42.0%"
    cells.loc[hit, "judged"] = True
    assert v3.unjudged_notes(cells, "krg")[-1] == "% not judged: none"


def test_conf_cells_copy_and_check() -> None:
    vals = []
    for src, meth, pred, ms in (("e17fam", "gam_t_global_f01", "krg", True), ("heavy", "slscp_snap_global", "gp",
                                                                              False)):
        vals += [cr._val("compare", "2024", "admin", "krg", m, x, src, meth, "abs", pred)
                 for m, x in (("n_deploy", 3), ("cov_mean", 0.9 + 0.01 * (not ms)), ("cov_lo", 0.88),
                              ("cov_hi", 0.92), ("nominal", True), ("below85", 0.0), ("width", 1.0), ("is", 2.0),
                              ("ratio_to_mstar_gm", 1.0 if ms else 1.1), ("ratio_lo", math.nan if ms else 1.05),
                              ("ratio_hi", math.nan if ms else 1.15), ("ratio_n", 0 if ms else 3),
                              ("ratio_excluded", 0), ("is_mstar", ms))]
    rep = pd.DataFrame(vals)
    rep["year"] = rep["year"].astype(str)
    f = pd.concat([_frame([0.0] * 3, [2.0] * 3, "e17fam", "gam_t_global_f01", "krg"),
                   _frame([0.3, 0.3, 0.3], [2.0] * 3)], ignore_index=True)
    yd = cr.YearData({"year": "2024", "synth": False}, pd.DataFrame(), {}, f, pd.DataFrame(), set())
    cells, _msg = v3.conf_cells(yd, v3.report_wide(rep, "2024", None), None)
    assert list(cells.columns) == v3.CONF_COLUMNS and len(cells) == 2
    sl = cells[cells["method"] == "slscp_snap_global"].iloc[0]
    assert sl["ratio_gm"] == pytest.approx(1.1) and sl["inf_share"] == pytest.approx(0.3) and not bool(sl["judged"])
    assert sl["share_ge90"] == 1.0
    assert "identical value by value" in v3.check_conf_against_report(cells, rep)
    bad = cells.copy()
    bad.loc[0, "cov_mean"] += 1e-12
    with pytest.raises(v3.SelfCheckError, match="cov_mean"):
        v3.check_conf_against_report(bad, rep)
    mi = v3.mstar_unbounded(pd.DataFrame(columns=v3.ADMIN_COLUMNS), cells)
    assert mi == []
