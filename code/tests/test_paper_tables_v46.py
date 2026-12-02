"""Tests of code/paper_tables_v46.py on small synthetic inputs, plus one smoke test on the project's files.

1. Rows: 16 base rows in the order of ADMIN_ROWS with naive_snap ("Split CP (per time)") before SW and GapCal-RW
   before GapCal; the inserted rows keep every field of ADMIN_EXTRA except label, class and in_table; table 1 has the
   15 of them without loo_t_sc, which are also the 15 rule-R rows; loo_t_sc is still among the computed rows.
2. Table 1: bold only when nominal and judged, -- for a ratio not compared, circle when the interval contains 1,
   GapCal 1.00, LR mark and LR numbers on the LR-only row, no loo_t_sc row and no empty cell, no Roll. column for
   EEA 2025, -- for a row that was run without a result; the head says why loo_t_sc is not there.
3. Table 2: four empty cells when not run, -- without a result, ratio 1.00 on row 10. Compact table 2: the rows,
   row order and midrules of table 2, one label column, Cov. / Ratio cells equal to table 2; check_compact catches a
   changed cell and a changed layout.
4. Table 3: e20_report.render_timeorder with the 15 rows (two panels), minus / plus marks; e20_report.ROWS restored.
5. Checks: a value equal once written %.10g passes, a changed value or NaN against a number fails; cells_admin,
   E20 and E23 lines matched by key (prefixes, E6 / E10 ratio lines, E7 shares); the given numbers compared rounded;
   deployment counts; string comparison with an existing table.
6. build writes the ten outputs when the checks pass; main returns 3 and writes nothing when a check fails.
   Kriging interval (E25): first row of tab_confirm.tex with a midrule after it (not in tab_confirm_lr.tex), first row
   of the kriging panel of tab_eea_rolling.tex, every other line unchanged; tab_krigvar.tex rows, panels and cells;
   add_krig catches a value differing from the evidence csv, a GapCal differing from table 1 and other rule-R
   deployments.
7. Smoke (skipped without the project's run directories): AURN 2024 frozen protocol recomputed from runs/e17_conf
   equals cells_admin.csv; parse_tex_rows reads the existing tab_ablation.tex.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_paper_tables_v46.py -q

"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import fields
from pathlib import Path

import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import e20_report as e20r
import e25_report as e25r
import paper_tables_v3 as v3
import paper_tables_v3b as v3b
import paper_tables_v46 as m

ROOT = CODE.parent
NAN = float("nan")


def rec(cov: float = 0.92, lo: float = 0.90, hi: float = 0.94, nominal: float = 1.0, judged: float = 1.0,
        ratio: float = 1.10, rlo: float = 1.05, rhi: float = 1.15, n: int = 46, below85: float = 0.1,
        share90: float = 0.7, inf: float = 0.0, **extra: float) -> dict[str, float]:
    """A cell record with the keys of e20_report.summarize plus the shares."""
    return {"n_deploy": float(n), "cov_mean": cov, "cov_lo": lo, "cov_hi": hi, "nominal": nominal,
            "below85": below85, "width": 10.0, "is": 50.0, "inf_share": inf, "judged": judged, "ratio_gm": ratio,
            "ratio_lo": rlo, "ratio_hi": rhi, "ratio_n": float(n), "ratio_excluded": 0.0, "n_pairs": 1000.0,
            "cov_pooled": cov, "share_ge90": share90, "share_ge89": share90, **extra}


def full_results() -> m.Results:
    """Results with a record for every cell of the five tables (every data set has its own deployment count)."""
    res = m.Results()
    for ds in m.DATASETS:
        groups = {"ours", "cheap", "heavy", "e17fam"} if ds.source == "e17" else {"cheap", "heavy", "e17fam"}
        res.groups[(ds.key, m.FROZEN)] = frozenset(groups)
        if ds.rolling:
            res.groups[(ds.key, m.ROLL)] = frozenset({"cheap", "heavy", "e17fam"})
        for base in m.BASES:
            for spec in m.FROZEN_ROWS:
                if spec.group not in groups or (spec.pred == "lr" and base != "lr"):
                    continue
                r = rec(n=ds.n_expected)
                if spec.key == m.REF:
                    r |= {"ratio_gm": 1.0, "ratio_lo": NAN, "ratio_hi": NAN, "ratio_n": 0.0}
                res.cells[(ds.key, base, spec.key, m.FROZEN)] = r
                if ds.rolling and spec.group != "ours":
                    res.cells[(ds.key, base, spec.key, m.ROLL)] = dict(r, diff_pp=-0.5, diff_lo_pp=-0.9,
                                                                      diff_hi_pp=-0.1, diff_n=float(ds.n_expected))
            res.cells[(ds.key, base, m.GAPCAL_R, m.FROZEN)] = rec(n=ds.n_expected)
        if ds.rolling:
            an = e20r.Analysis(v3.Block(ds.key, ds.name, "x", ds.year, ds.n_expected, "unit"), m.R_TAGS, m.R_TAGS)
            an.used[m.ROLL] = list(range(ds.n_expected))
            for (k, base, row, p), r in res.cells.items():
                if k == ds.key and row in {s.key for s in m.ROLL_ROWS}:
                    an.cells[(row, base, p)] = r
            res.analyses[ds.key] = an
    for key in m.ABL_SETS:
        for base in m.BASES:
            for spec in v3b.ABL_ROWS:
                if key.startswith("eea") and spec.group == "ours":
                    res.abl_not_run.add((key, spec.no))
                    continue
                res.abl[(key, base, spec.no)] = rec(n=m.DS[key].n_expected)
    return res


def krig_report(res: m.Results) -> e25r.Report:
    """An E25 report whose GapCal equals the cells of res (kriging predictor) and whose rule R pools analyse's
    deployments; the kriging interval: nominal, ratio 1.20 [1.10, 1.30], rule R below the frozen coverage."""
    rep = e25r.Report(e25r.Acceptance({"0a": ["a"], "0b": ["b"], "0c": ["c"], "0d": ["d"]}))
    for s in e25r.SETTINGS:
        n = s.n_expected
        r = rec(n=n, cov=0.93, ratio=1.2, rlo=1.1, rhi=1.3) | {
            "nominal_and_sharper": 0.0, "cov_pooled_lo": 0.90, "cov_pooled_hi": 0.95, "pooled_diff_pp": 1.0,
            "pooled_diff_lo_pp": 0.5, "pooled_diff_hi_pp": 1.5, "boot_b": 100.0, "boot_seed": 7.0}
        g = rec(n=n) | {"ratio_gm": 1.0, "ratio_lo": NAN, "ratio_hi": NAN, "ratio_n": 0.0}
        keep: list[int] = []
        if s.protocol == m.ROLL:
            r |= {"diff_pp": -1.0, "diff_lo_pp": -1.5, "diff_hi_pp": -0.5, "diff_n": float(n)}
            g |= {"diff_pp": -0.5, "diff_lo_pp": -0.9, "diff_hi_pp": -0.1, "diff_n": float(n)}
            keep = list(res.analyses[s.table_set].used[m.ROLL]) if s.table_set in res.analyses else list(range(n))
        if s.split == "admin" and s.table_set in m.DS:
            g = dict(res.cells[(s.table_set, "krg", m.REF, s.protocol)])
        rep.records[s.key], rep.gapcal[s.key], rep.keep[s.key], rep.n_excluded[s.key] = r, g, keep, 0
    rep.checks = ["e25 check line"]
    return rep


def with_krig(res: m.Results, tmp: Path) -> e25r.Report:
    """add_krig with a matching evidence csv; returns the report."""
    rep = krig_report(res)
    csv = tmp / "E25_krigvar.csv"
    e25r.csv_frame(rep).to_csv(csv, index=False, float_format="%.10g")
    m.add_krig(res, rep, csv)
    assert not res.problems, res.problems[:3]
    return rep


def body(lines: list[str], comment: str) -> list[str]:
    """Cells of the table line with the given trailing comment."""
    hit = [x for x in lines if x.endswith(comment)]
    assert len(hit) == 1, comment
    return hit[0].split(" \\\\ % ")[0].split(" & ")


# ----------------------------------------------------------------------------- 1. rows


def test_rows() -> None:
    keys = [r.key for r in m.BASE_ROWS]
    assert keys == ["scp_b", "scp_a_norm", "geocp", "clustercp", "jx", "omnist", "condconf", "naive_snap", "sw", "gscp",
                    "slscp", "cpmda", "hcp", "loo_t_sc", "fam_f01_gw", "gapcal"]
    assert m.TABLE1_LEFT_OUT == frozenset({"loo_t_sc"})
    assert [r.key for r in m.CONFIRM_ROWS] == [k for k in keys if k != "loo_t_sc"]
    assert [r.key for r in m.FROZEN_ROWS][:16] == keys and "loo_t_sc" in m.ROW
    extra = {r.key: r for r in v3.ADMIN_EXTRA}
    row = {r.key: r for r in m.BASE_ROWS}
    for key in ("naive_snap", "fam_f01_gw"):
        for f in fields(v3.AdminRow):
            if f.name not in ("label", "cls", "in_table"):
                assert getattr(row[key], f.name) == getattr(extra[key], f.name)
    assert row["naive_snap"].label == "Split CP (per time)" and row["naive_snap"].cls == row["sw"].cls
    assert row["fam_f01_gw"].label == r"\GapCal{}-RW" and row["fam_f01_gw"].cls == row["gapcal"].cls
    assert [r.key for r in m.ROLL_ROWS] == [k for k in keys if k != "loo_t_sc"]
    assert {"fam_gamma_global", "fam_gam_nt_global"} <= set(m.ROW)


# ----------------------------------------------------------------------------- 2-4. tables


def test_confirm_marks_and_blanks() -> None:
    res = full_results()
    res.cells[("aqs_2024", "krg", "sw", m.FROZEN)] = rec(cov=0.901, nominal=1.0, judged=0.0, inf=0.2)
    res.cells[("aqs_2024", "krg", "gscp", m.FROZEN)] = rec(cov=0.881, nominal=0.0, rlo=0.97, rhi=1.03, ratio=1.004)
    res.cells[("aqs_2022", "lr", "jx", m.FROZEN)] = rec(cov=0.851, nominal=0.0, n=42)
    del res.cells[("aurn_2024", "krg", "omnist", m.FROZEN)]
    lines = m.render_confirm(res, "krg")
    assert lines[0] == r"\begin{tabular}{@{}l*{19}{r}@{}}"
    assert r"\multicolumn{3}{c}{EEA 2025 (23)}" in lines[2] and r"\multicolumn{4}{c}{AQS 2024 (46)}" in lines[2]
    assert lines[3].split()[-1] == r"\cmidrule(lr){18-20}"
    sw = body(lines, "% sw_snap_global abs [heavy]")
    assert len(sw) == 20 and sw[1] == "90.1" and sw[4] == "--"
    gs = body(lines, "% gscp_snap_global abs [heavy]")
    assert gs[1] == "88.1" and gs[4] == r"1.00$^{\circ}$"
    jx = body(lines, "% lscp_jx abs [heavy]")
    assert jx[0] == r"LSCP-QR$^{\ast}$" and jx[5] == "85.1"
    assert not any("loo_t_sc" in x or x.startswith("Split CP, learned scale") for x in lines)
    rows = [x.split(" \\\\ % ")[0].split(" & ") for x in lines if " \\\\ % " in x]
    assert len(rows) == 15 and all("" not in r for r in rows)
    head = m.confirm_head(res, "krg", "t", "cmd")
    assert not any(x.startswith("% empty = not run") for x in head)
    note = next(x for x in head if x.startswith("% not run: "))
    assert "loo_t_sc" in note and "is not in this table" in note and "tab_ablation_conf" in note
    assert "{cheap,heavy,e17fam}, runs/e20_time" in next(x for x in head if x.startswith("% sources: "))
    gap = body(lines, "% gam_t_global_f01 abs [e17fam]")
    assert gap[4] == "1.00" and gap[2] == r"\textbf{92.0}" and gap[19] == "1.00"
    assert body(lines, "% omnist abs [cheap]")[9:13] == ["--", r"\textbf{92.0}", "--", "--"]
    naive = body(lines, "% naive_snap abs [heavy]")
    assert naive[0] == "Split CP (per time)"
    i_naive, i_sw = (lines.index(x) for x in lines if x.startswith(("Split CP (per time)", "SW &")))
    assert i_sw == i_naive + 1
    assert lines.count(r"\midrule") == 4
    i_jx = next(i for i, x in enumerate(lines) if x.startswith("LSCP"))
    assert m.render_confirm(res, "lr")[i_jx].startswith("LSCP-QR & ")


def test_ablation_and_rolling() -> None:
    res = full_results()
    res.abl[("aqs_2024", "krg", 10)] = rec(ratio=1.0, rlo=NAN, rhi=NAN)
    res.abl[("aurn_2024", "krg", 3)] = None
    lines = m.render_ablation_conf(res, "krg")
    assert lines[0] == r"\begin{tabular}{@{}lll*{12}{r}l@{}}"
    assert r"\multicolumn{4}{c}{EEA 2024 (23)}" in lines[2]
    r2 = body(lines, "% 2 loo_t_sc [ours]")
    assert r2[11:15] == ["", "", "", ""] and r2[-1] == "Split CP, learned scale"
    r3 = body(lines, "% 3 gamma_global [ours]")
    assert r3[7:11] == ["--", "--", "--", "--"] and r3[-1] == ""
    r10 = body(lines, "% 10 gam_t_global_f01 [e17fam]")
    assert r10[6] == "1.00" and r10[3:6] == [r"\textbf{92.0}", "10", "70"]
    rows_before = e20r.ROWS
    an = res.analyses["eea2024"]
    an.cells[("sw", "krg", "R")] = rec(diff_pp=1.0, diff_lo_pp=0.2, diff_hi_pp=1.8)
    an.cells[("hcp", "krg", "R")] = rec(diff_pp=-1.0, diff_lo_pp=-1.8, diff_hi_pp=-0.2)
    t3 = m.render_rolling(an, ["% head"])
    assert e20r.ROWS is rows_before
    assert t3[0] == "% head" and r"\multicolumn{3}{c}{EEA 2024 (23)}" in t3[3]
    assert sum(x.startswith(r"\multicolumn{4}{@{}l}{\emph{") for x in t3) == 2
    assert len([x for x in t3 if " \\\\ % " in x]) == 2 * 15
    assert any(x.startswith("SW & ") and r"$^{+}$" in x for x in t3)
    assert any(x.startswith(r"HCP-R$^{\dagger}$ & ") and r"$^{-}$" in x for x in t3)


def test_krig_rows(tmp_path: Path) -> None:
    res = full_results()
    before = m.render_confirm(res, "krg")
    with_krig(res, tmp_path)
    lines = m.render_confirm(res, "krg")
    k = body(lines, "% krig_int abs [krigvar]")
    i = lines.index(next(x for x in lines if x.startswith(m.K_LABEL)))
    assert lines[i - 1] == r"\midrule" and lines[i + 1] == r"\midrule" and lines[i - 2].startswith("Method & ")
    assert k[0] == r"Kriging interval$^{\S}$" and len(k) == 20
    assert k[1:5] == [r"\textbf{93.0}", r"\textbf{93.0}", "10", "1.20"] and k[17:20] == [r"\textbf{93.0}", "10", "1.20"]
    assert [x for n, x in enumerate(lines) if n not in (i, i + 1)] == before  # every other line unchanged
    assert not any("krigvar" in x for x in m.render_confirm(res, "lr"))
    assert m.K_NOTE in m.confirm_head(res, "krg", "t", "c") and m.K_NOTE not in m.confirm_head(res, "lr", "t", "c")
    plain = m.render_rolling(res.analyses["eea2024"], ["% head"])
    t3 = m.with_krig_rolling(res, plain)
    j = t3.index(r"\multicolumn{4}{@{}l}{\emph{Kriging predictor}} \\")
    assert t3[j + 1] == r"Kriging interval$^{\S}$ & \textbf{93.0} & \textbf{93.0}$^{-}$ & 1.20 \\ % krig_int abs [krigvar]"
    assert t3[j + 2] == r"\addlinespace[2pt]" and [x for n, x in enumerate(t3) if n not in (j + 1, j + 2)] == plain
    assert sum("[krigvar]" in x for x in t3) == 1


def test_render_krigvar() -> None:
    res = full_results()
    rep = krig_report(res)
    rep.records["eea2025"] |= {"judged": 0.0, "inf_share": 0.2}
    rep.records["aqs_2024_cluster"] |= {"nominal": 0.0, "cov_mean": 0.875}
    lines = m.render_krigvar(rep)
    rows = [x for x in lines if " \\\\ % " in x]
    assert len(rows) == 17 and lines[0] == r"\begin{tabular}{@{}l*{7}{r}@{}}"
    assert lines[2] == (r"Setting & Deployments & Cov. & 95\% CI & $<$85 & Ratio [95\% CI] & All readings & "
                        r"\GapCal{} Cov. \\")
    assert [x for x in lines if x.startswith(r"\multicolumn")] == [r"\multicolumn{8}{@{}l}{\emph{Frozen protocol}} \\",
                                                                   r"\multicolumn{8}{@{}l}{\emph{Rule R}} \\"]
    assert lines.count(r"\addlinespace[2pt]") == 2 and lines.count(r"\midrule") == 2
    assert body(lines, "% aqs_2024") == ["AQS 2024, states", "46", r"\textbf{93.0}", "[90.0, 94.0]", "10",
                                        "1.20 [1.10, 1.30]", "93.0", r"\textbf{92.0}"]
    assert body(lines, "% eea2025")[2] == "93.0" and body(lines, "% eea2025")[5] == "--"
    assert body(lines, "% aqs_2024_cluster")[2] == "87.5"
    assert body(lines, "% eea2024_R")[0] == "EEA 2024, countries"
    assert set(m.KV_NAME) == {s.key for s in e25r.SETTINGS}


def test_add_krig_checks(tmp_path: Path) -> None:
    res = full_results()
    rep = krig_report(res)
    csv = tmp_path / "E25_krigvar.csv"
    frame = e25r.csv_frame(rep)
    frame.to_csv(csv, index=False, float_format="%.10g")
    m.add_krig(res, rep, csv)
    assert not res.problems and len(res.krig_checks) == 2 and res.krig is rep
    assert res.ran("eea2025", "krigvar", m.FROZEN) and not res.ran("eea2025", "krigvar", m.ROLL)
    assert ("aqs_2024", "krg", m.K_KEY, m.ROLL) in res.cells and ("aqs_2024", "lr", m.K_KEY, m.FROZEN) not in res.cells
    assert not any(k[2] == m.K_KEY and k[0] not in m.DS for k in res.cells)
    frame.loc[3, "cov_mean"] = 0.5
    frame.to_csv(csv, index=False, float_format="%.10g")
    res2 = full_results()
    m.add_krig(res2, krig_report(res2), csv)
    assert len(res2.problems) == 1 and "aqs_2024 cov_mean" in res2.problems[0]
    res3 = full_results()
    rep3 = krig_report(res3)
    e25r.csv_frame(rep3).to_csv(csv, index=False, float_format="%.10g")
    rep3.gapcal["aqs_2022"] = dict(rep3.gapcal["aqs_2022"], cov_mean=0.5)
    rep3.keep["aurn_2024_R"] = [0, 1]
    m.add_krig(res3, rep3, csv)
    assert any("aqs_2022 GapCal cov_mean" in p for p in res3.problems)
    assert any("aurn_2024_R: e25_report pooled 2" in p for p in res3.problems)
    assert m.add_krig(full_results(), rep, tmp_path / "none.csv") is None


# ----------------------------------------------------------------------------- 5. checks


def test_file_check() -> None:
    fc = m.FileCheck("x.csv")
    fc.add("a", 60.79262553134355, 60.79262553, m.CELLS_FMT)
    fc.add("b", NAN, NAN)
    assert not fc.bad and fc.n == 2 and fc.worst < 1e-8
    fc.add("c", 0.5, 0.5001, m.CELLS_FMT)
    fc.add("d", NAN, 0.3)
    fc.add("e", 1.0, "True")
    assert len(fc.bad) == 2


def test_check_cells_admin_and_e20() -> None:
    res = full_results()
    r = res.cells[("aqs_2024", "krg", "sw", m.FROZEN)]
    ca = pd.DataFrame([{"block": "aqs_2024", "base": "krg", "row": "sw", **{c: r.get(k, NAN) for k, c in m.CA_STATS},
                        "judged": True}, {"block": "aqs_2023", "base": "krg", "row": "sw", "n_deploy": 44.0}])
    fc = m.check_cells_admin(res.cells, ca)
    assert not fc.bad and fc.n == len(m.CA_STATS)
    ca.loc[0, "cov_mean"] = 0.5
    assert len(m.check_cells_admin(res.cells, ca).bad) == 1
    rr = res.cells[("aqs_2022", "lr", "hcp", m.ROLL)] | {"cov_pooled_lo": 0.8, "cov_pooled_hi": 0.9}
    res.cells[("aqs_2022", "lr", "hcp", m.ROLL)] = rr
    e20 = pd.DataFrame([{"set": "aqs_2022", "base": "lr", "row": "hcp", "quantity": "R", "status": "ok",
                         **{c: rr.get(k, NAN) for k, c in (*m.E20_STATS, *m.E20_R_STATS)}}])
    fc = m.check_e20(res.cells, e20)
    assert not fc.bad and fc.n == len(m.E20_STATS) + len(m.E20_R_STATS)
    e20.loc[0, "diff_lo_pp"] = -5.0
    assert len(m.check_e20(res.cells, e20).bad) == 1


def test_check_e23() -> None:
    res = full_results()
    res.cells[("eea2024", "krg", "sw", m.FROZEN)]["ratio_gm"] = 1.152
    res.cells[("eea2024", "krg", m.GAPCAL_R, m.FROZEN)] |= {"n_deploy": 23.0, "share_ge90": 22 / 23}
    ln = {"source": "heavy", "method": "sw_snap_global", "score": "abs", "predictor": "gp"}
    rows = [
        {"entry": "compare", "year": "eea2024", "base": "krg", **ln, "metric": "cov_mean", "value": "0.92"},
        {"entry": "E9", "year": "eea2024", "base": "lr", **ln, "metric": "R_diff_pp", "value": "-0.5"},
        {"entry": "E6", "year": "eea2024", "base": "krg", **ln, "metric": "sw_judged", "value": "True"},
        {"entry": "E6", "year": "eea2024", "base": "krg", "source": NAN, "method": NAN, "score": NAN,
         "predictor": NAN, "metric": "ratio_sw_over_gapcal_gm", "value": "1.152"},
        {"entry": "E7", "year": "eea2024", "base": "krg", "source": NAN, "method": NAN, "score": NAN,
         "predictor": NAN, "metric": "n_ge_gapcal_r", "value": "22"},
        {"entry": "E5", "year": "eea2024", "base": "krg", "source": "cheap", "method": "clustercp", "score": "norm",
         "predictor": "krg", "metric": "cov_mean", "value": "0.8"},
        {"entry": "country", "year": "eea2024", "base": "krg", "source": "", "method": "AT", "score": "",
         "predictor": "1000", "metric": "cov|GapCal", "value": "0.9"},
    ]
    fc, other = m.check_e23(res.cells, pd.DataFrame(rows))
    assert fc.n == 5 and not fc.bad and other == 2
    rows[0]["value"] = "0.93"
    fc, _o = m.check_e23(res.cells, pd.DataFrame(rows))
    assert len(fc.bad) == 1 and "compare" in fc.bad[0]


def test_check_expected_and_counts() -> None:
    res = full_results()
    res.cells[("eea2024", "krg", "gapcal", m.FROZEN)]["cov_mean"] = 0.899912
    out = {d: (w, g, ok) for d, w, g, ok in m.check_expected(res.cells)}
    hit = [v for d, v in out.items() if d.startswith("EEA 2024 · GapCal (") and "frozen · cov_mean" in d]
    assert hit == [("89.99", "89.99", True)]
    assert not all(ok for _w, _g, ok in out.values())
    assert m.check_counts(res) == []
    res.cells[("aurn_2024", "lr", "sw", m.ROLL)]["n_deploy"] = 11.0
    del res.cells[("eea2025", "krg", "hcp", m.FROZEN)]
    res.analyses["aqs_2022"].used[m.ROLL] = list(range(41))
    bad = m.check_counts(res)
    assert len(bad) == 3 and any("deployments 11" in b for b in bad) and any("no result" in b for b in bad)


def test_check_tex_ablation(tmp_path: Path) -> None:
    res = full_results()
    lines = m.render_ablation_conf(res, "krg")
    old = []  # an old-layout table: AQI-437, AQS 2024, AURN 2024
    for x in lines:
        if " \\\\ % " in x:
            c = x.split(" \\\\ % ")[0].split(" & ")
            old.append(" & ".join([*c[:3], "1", "2", "3", "4", *c[3:11], c[-1]]) + " \\\\ % " + x.split(" \\\\ % ")[1])
    (tmp_path / "tab_ablation.tex").write_text("\n".join(old) + "\n")
    (tmp_path / "tab_ablation_lr.tex").write_text("\n".join(old) + "\n")
    for name in ("tab_admin.tex", "tab_admin_lr.tex", "tab_eea.tex", "tab_timeorder.tex"):
        (tmp_path / name).write_text("")
    tc = {t.name: t for t in m.check_tex(res, tmp_path)}
    assert tc["tab_ablation.tex"].n == 11 * 2 * 4 and not tc["tab_ablation.tex"].bad
    res.abl[("aurn_2024", "krg", 6)] = rec(cov=0.5, nominal=0.0)
    assert len(m.check_tex(res, tmp_path)[0].bad) == 1


def test_ablation_compact() -> None:
    res = full_results()
    res.abl[("aqs_2024", "krg", 10)] = rec(ratio=1.0, rlo=NAN, rhi=NAN)
    res.abl[("aurn_2024", "krg", 3)] = None
    res.abl[("eea2024", "krg", 6)] = rec(cov=0.88, nominal=0.0, rlo=0.97, rhi=1.03, ratio=1.004, n=23)
    lines = m.render_ablation_compact(res)
    full = m.render_ablation_conf(res, "krg")
    assert lines[0] == r"\begin{tabular}{@{}l*{6}{r}@{}}"
    assert lines[2] == (r" & \multicolumn{2}{c}{AQS 2024 (46)} & \multicolumn{2}{c}{AURN 2024 (12)} & "
                        r"\multicolumn{2}{c}{EEA 2024 (23)} \\")
    assert lines[3] == r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}"
    assert lines[4] == r"Pool, scale, weights & Cov. & Ratio & Cov. & Ratio & Cov. & Ratio \\"
    assert lines.count(r"\midrule") == full.count(r"\midrule") == 3
    rows = [x for x in lines if " \\\\ % " in x]
    assert [x.split(" \\\\ % ")[1] for x in rows] == [x.split(" \\\\ % ")[1] for x in full if " \\\\ % " in x]
    assert [x.split(" & ")[0] for x in rows] == [m.COMPACT_LABELS[s.no] for s in v3b.ABL_ROWS]
    assert rows[0].startswith("sensors, none$^{a}$ & ")
    # rows 2 and 5 (names "Split CP, learned scale", "earlier version") carry no mark
    assert {s.no for s in v3b.ABL_ROWS if s.name and s.no not in (2, 5)} == set(m.COMPACT_MARKS)
    assert body(lines, "% 2 loo_t_sc [ours]")[5:7] == ["", ""]
    assert body(lines, "% 3 gamma_global [ours]")[3:5] == ["--", "--"]
    r10 = body(lines, "% 10 gam_t_global_f01 [e17fam]")
    assert r10[1:3] == [r"\textbf{92.0}", "1.00"] and r10[0] == "regions, learned$^{d}$"
    assert body(lines, "% 6 hcp_jk [e17fam]")[5:7] == ["88.0", r"1.00$^{\circ}$"]
    text, ftext = "\n".join(lines) + "\n", "\n".join(full) + "\n"
    n, bad = m.check_compact(text, ftext)
    assert n == 11 * 3 * 2 and not bad  # empty cells are compared too
    worse = ftext.replace(r"88.0 & ", "88.1 & ", 1)
    assert len(m.check_compact(text, worse)[1]) == 1
    nomid = ftext.replace("\\midrule\nregions", "regions", 1)
    assert any(b.startswith("layout") for b in m.check_compact(text, nomid)[1])
    head = m.compact_head(res, "t", "cmd")
    assert head[0] == "% generated t by: cmd" and "subset of tab_ablation_conf.tex" in head[1]
    marks = next(x for x in head if x.startswith("% label marks"))
    assert "$^{a}$ = Split CP" in marks and r"$^{e}$ = \GapCal{}-R$^{\S}$" in marks


# ----------------------------------------------------------------------------- 6. build and main


def _inputs(tmp: Path, bad_value: bool) -> m.Paths:
    res = full_results()
    r = res.cells[("aqs_2024", "krg", "sw", m.FROZEN)]
    ca = pd.DataFrame([{"block": "aqs_2024", "base": "krg", "row": "sw",
                        **{c: r.get(k, NAN) for k, c in m.CA_STATS}}])
    if bad_value:
        ca.loc[0, "cov_mean"] = 0.1
    ca.to_csv(tmp / "cells_admin.csv", index=False)
    rr = res.cells[("aqs_2024", "krg", "sw", m.ROLL)]
    pd.DataFrame([{"set": "aqs_2024", "base": "krg", "row": "sw", "quantity": "R", "status": "ok",
                   **{c: rr.get(k, NAN) for k, c in (*m.E20_STATS, *m.E20_R_STATS)}}]).to_csv(tmp / "e20.csv",
                                                                                             index=False)
    pd.DataFrame([{"entry": "compare", "year": "eea2024", "split": "admin", "base": "krg", "source": "heavy",
                   "method": "sw_snap_global", "score": "abs", "predictor": "gp", "metric": "cov_mean",
                   "value": "0.92"}]).to_csv(tmp / "e23.csv", index=False)
    tabs = tmp / "tabs"
    tabs.mkdir()
    for name in ("tab_ablation.tex", "tab_ablation_lr.tex", "tab_admin.tex", "tab_admin_lr.tex", "tab_eea.tex",
                 "tab_timeorder.tex"):
        (tabs / name).write_text("")
    return m.Paths(cells_admin=tmp / "cells_admin.csv", e20_csv=tmp / "e20.csv", e23_csv=tmp / "e23.csv",
                   tables=tabs).resolved()


def test_build_writes_when_checks_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    res = full_results()
    for ds, row, proto, stat, val, _nd in m.EXPECTED:
        scale = 1.0 if stat.startswith("ratio") else 100.0
        res.cells[(ds, m.EXPECTED_BASE, row, proto)][stat] = val / scale
    (tmp_path / "e25").mkdir()
    with_krig(res, tmp_path / "e25")
    monkeypatch.setattr(m, "compute", lambda paths, b=0: res)
    out = tmp_path / "out"
    paths = _inputs(tmp_path, bad_value=False)
    assert m.build(paths, out, "test") == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(m.OUTPUTS)
    cells = pd.read_csv(out / "cells_v46.csv")
    assert {"aqs_2024", "eea2025"} <= set(cells["set"]) and set(cells["protocol"]) == {"frozen", "R"}
    loo = cells[cells["row"] == "loo_t_sc"]
    assert len(loo) > 0 and not loo["in_tables"].astype(str).str.contains("tab_confirm").any()
    assert cells[cells["row"] == "gapcal"]["in_tables"].astype(str).str.contains("tab_confirm").all()
    md = (out / "numbers_v46.md").read_text()
    assert "`naive_snap`" in md and "Uncertain" in md and "`loo_t_sc`/abs" in md
    tc = (out / "tab_ablation_conf_compact.tex").read_text()
    assert tc.startswith("% generated ") and "sensors, none$^{a}$ & " in tc
    t1 = (out / "tab_confirm.tex").read_text()
    assert t1.startswith("% generated ") and "Split CP (per time) & " in t1 and "loo_t_sc abs" not in t1
    assert "Kriging interval$^{\\S}$ & " in t1 and "[krigvar]" not in (out / "tab_confirm_lr.tex").read_text()
    assert (out / "tab_eea_rolling.tex").read_text().count("[krigvar]") == 1
    assert (out / "tab_krigvar.tex").read_text().count(" \\\\ % ") == 17
    mc = (out / "numbers_v46c.md").read_text()
    assert "## 5. Settings with nominal_and_sharper true\n\nnone" in mc and "EEA 2025 (countries): 10.00% (2 / 23)" in mc
    assert "krigvar" not in (out / "cells_v46.csv").read_text() and "krig_int" not in md


def test_main_exit3_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    res = full_results()
    monkeypatch.setattr(m, "compute", lambda paths, b=0: res)
    paths = _inputs(tmp_path, bad_value=True)
    out = tmp_path / "out"
    argv = ["build", "--out-dir", str(out)]
    for f in ("cells_admin", "e20_csv", "e23_csv", "tables"):
        argv += [f"--{f.replace('_', '-')}", str(getattr(paths, f))]
    assert m.main(argv) == 3
    assert not out.exists()


def test_main_refuses_underscore_inputs(tmp_path: Path) -> None:
    assert m.main(["build", "--out-dir", str(tmp_path / "o"), "--conf-runs", "runs/_e20_repro_local_20261117"]) == 2
    assert m.main(["build", "--out-dir", str(tmp_path / "o"), "--e23-runs", "runs/e24_eea_lag"]) == 2


# ----------------------------------------------------------------------------- 8. E26 (rows 2-5 on EEA 2024)


def _ours_rows(covs: list[float], key: str, base: str, is_: float = 50.0) -> pd.DataFrame:
    """Per-deployment rows (e20_report.FRAME_COLS) of one line, deployments 1000.."""
    n = len(covs)
    spec = m.ROW[key]
    return pd.DataFrame({"dataset": "aqs_pm25", "scheme": "cluster", "base": base, "source": spec.group,
                         "method": spec.method, "score": "abs", "predictor": base, "deploy": range(1000, 1000 + n),
                         "cov": covs, "loc_all": NAN, "width": 10.0, "inf_pairs": 0.0, "is": is_, "is_mean": NAN,
                         "n_pairs": 100.0, "n_times": NAN, "split": "admin"})[e20r.FRAME_COLS]


def _read(n: int = 23, scpb_cov: float = 0.92) -> m.OursRead:
    """A synthetic E26 reading: S (loo_t_sc) two deployments below 85%, GapCal one; records as frozen_records."""
    rows, recs = {}, {}
    s_cov = [0.80, 0.84] + [0.92] * (n - 2)
    g_cov = [0.83] + [0.93] * (n - 1)
    for base in m.BASES:
        rows[("loo_t_sc", base)] = _ours_rows(s_cov, "loo_t_sc", base)
        rows[(m.REF, base)] = _ours_rows(g_cov, m.REF, base)
        for s in m.E26_ROWS[1:]:
            rows[(s.key, base)] = _ours_rows([0.9] * n, s.key, base)
        for s in m.E26_ROWS:
            recs[(s.key, base)] = rec(n=n, below85=2 / n if s.key == "loo_t_sc" else 0.0,
                                      cov=scpb_cov if s.key == m.SCPB_KEY else 0.91, rlo=0.9, rhi=0.98, ratio=0.95)
    return m.OursRead("runs/e26_eea_ours/eea2024/ours", recs, rows, set(range(1000, 1000 + n)), [])


def _with_e26(res: m.Results) -> m.Results:
    """res with the synthetic E26 cells (as add_e26 stores them) and GapCal's below-85 share of the synthetic rows."""
    rd = _read()
    for base in m.BASES:
        for spec in m.OURS_ABL:
            res.abl_added[("eea2024", base, spec.no)] = m.abl_rec(rd.recs[(spec.admin_row, base)])
        res.abl[("eea2024", base, 10)] = rec(n=23, below85=1 / 23, ratio=1.0, rlo=NAN, rhi=NAN)
    res.e26 = m.E26(rd, {1000 + i: f"C{i}" for i in range(23)}, ["check line"], "evidence/E26_acceptance_checks.txt")
    return res


def test_e26_absent_leaves_rows_empty(tmp_path: Path) -> None:
    res = full_results()
    before = (m.render_ablation_conf(res, "krg"), m.ablation_head(res, "krg", "t", "c"), m.compact_head(res, "t", "c"))
    paths = m.Paths(e26_dir=tmp_path / "absent", e26_accept=tmp_path / "none.txt").resolved()
    m.add_e26(res, paths, {}, None)
    assert res.e26 is None and not res.abl_added
    assert (m.render_ablation_conf(res, "krg"), m.ablation_head(res, "krg", "t", "c"),
            m.compact_head(res, "t", "c")) == before
    assert body(before[0], "% 2 loo_t_sc [ours]")[11:15] == ["", "", "", ""]
    assert before[1][5].endswith("EEA 2024: runs/e23_eea/eea2024 (frozen protocol); empty = not run on EEA (rows of "
                                 "the ours group)")


def test_e26_needs_acceptance(tmp_path: Path) -> None:
    res = full_results()
    (tmp_path / "e26").mkdir()
    acc = tmp_path / "acc.txt"
    paths = m.Paths(e26_dir=tmp_path / "e26", e26_accept=acc).resolved()
    with pytest.raises(m.SelfCheckError, match="ACCEPTANCE: PASS"):
        m.add_e26(res, paths, {}, None)  # no acceptance file
    acc.write_text("recheck: 3 chunks\nACCEPTANCE: FAIL\n")
    with pytest.raises(m.SelfCheckError, match="ACCEPTANCE: PASS"):
        m.add_e26(res, paths, {}, None)
    acc.write_text("recheck: 3 chunks\nACCEPTANCE: PASS\n")
    with pytest.raises(m.SelfCheckError, match="EEA 2024 .* was not read"):
        m.add_e26(res, paths, {}, None)
    assert not res.abl_added


def _add_e26_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aqs_cov: float = 0.91,
                   scpb_cov: float = 0.92) -> tuple[m.Results, m.Paths, object]:
    """full_results with E26 inputs: the existing tables rendered from it, read_ours replaced by synthetic readings
    (AQS 2024 cov aqs_cov; the table's AQS cells are 0.92), the AQS cells set to the reading's numbers."""
    from types import SimpleNamespace
    res = full_results()
    tabs = tmp_path / "tabs"
    tabs.mkdir(parents=True)
    aqs = _read(n=46)
    for base in m.BASES:
        for spec in m.OURS_ABL:
            r = dict(aqs.recs[(spec.admin_row, base)], cov_mean=0.92, nominal=1.0)
            aqs.recs[(spec.admin_row, base)] = dict(r, cov_mean=aqs_cov)
            res.abl[("aqs_2024", base, spec.no)] = m.abl_rec(r)
            res.cells[("aqs_2024", base, spec.admin_row, m.FROZEN)] = dict(r)
        (tabs / m.E26_TABLES[base]).write_text("\n".join(m.render_ablation_conf(res, base)) + "\n")
    eea = _read(scpb_cov=scpb_cov)
    for base in m.BASES:
        res.abl[("eea2024", base, 1)] = rec(n=23, cov=0.92, nominal=1.0)
    monkeypatch.setattr(m, "read_ours", lambda d, y, f: aqs if "e17_conf" in str(d) else eea)
    res.frames = {"aqs_2024": pd.DataFrame(), "eea2024": pd.DataFrame()}
    (tmp_path / "e26").mkdir()
    (tmp_path / "acc.txt").write_text("ACCEPTANCE: PASS\n")
    paths = m.Paths(e26_dir=tmp_path / "e26", e26_accept=tmp_path / "acc.txt", tables=tabs).resolved()
    units = pd.DataFrame({"deploy": [1000, 1001], "unit_id": [59, 60]})
    ey = SimpleNamespace(spec={"year": "eea2024", "countries": {"59": "AT", "60": "BA"}}, yd=SimpleNamespace(units=units))
    return res, paths, ey


def test_add_e26_fills_rows_after_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    res, paths, ey = _add_e26_setup(tmp_path, monkeypatch, aqs_cov=0.92)
    frozen17 = {"years": [{"year": "2024"}]}
    m.add_e26(res, paths, frozen17, ey)  # type: ignore[arg-type]
    assert res.e26 is not None and res.e26.countries == {1000: "AT", 1001: "BA"}
    assert sorted(res.abl_added) == sorted(("eea2024", b, n) for b in m.BASES for n in (2, 3, 4, 5))
    assert ("eea2024", 2) in res.abl_not_run  # abl / abl_not_run untouched (numbers_v46.md does not change)
    assert len(res.e26.checks) == 5 and "character for character the same" in res.e26.checks[0] and "92.0" in res.e26.checks[3]
    lines = m.render_ablation_conf(res, "krg")
    assert body(lines, "% 2 loo_t_sc [ours]")[11:15] == [r"\textbf{91.0}", "9", "70", "0.95"]
    assert body(lines, "% 5 gam_nt_global [ours]")[11:15] == [r"\textbf{91.0}", "0", "70", "0.95"]
    head = m.ablation_head(res, "krg", "t", "c")
    assert not any("empty = not run" in x for x in head)
    assert "rows 2-5 (ours group) from runs/e26_eea_ours/eea2024/ours (code/e12_ours.py run" in head[5]
    assert head[6].startswith("% rows 2-5 of EEA 2024 read as the first confirmation") and len(head) == 8
    ch = m.compact_head(res, "t", "c")
    assert "EEA 2024 rows 2-5 (ours group): runs/e26_eea_ours/eea2024/ours" in ch[-2] and "empty" not in ch[-2]
    compact = "\n".join(m.render_ablation_compact(res)) + "\n"
    n, bad = m.check_compact(compact, "\n".join(lines) + "\n")
    assert n == 66 and not bad
    assert m.check_counts(res) == []
    res.abl_added[("eea2024", "lr", 3)] = dict(res.abl_added[("eea2024", "lr", 3)] or {}, n_deploy=22.0)
    assert any("ablation row 3" in b for b in m.check_counts(res))


def test_add_e26_self_checks_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frozen17 = {"years": [{"year": "2024"}]}
    res, paths, ey = _add_e26_setup(tmp_path, monkeypatch, aqs_cov=0.93)  # check 1: AQS strings differ
    with pytest.raises(m.SelfCheckError, match="self-check 1"):
        m.add_e26(res, paths, frozen17, ey)  # type: ignore[arg-type]
    assert not res.abl_added and res.e26 is None
    res, paths, ey = _add_e26_setup(tmp_path / "b", monkeypatch, aqs_cov=0.92, scpb_cov=0.917)  # 91.7 vs 92.0
    with pytest.raises(m.SelfCheckError, match="self-check 2"):
        m.add_e26(res, paths, frozen17, ey)  # type: ignore[arg-type]
    assert not res.abl_added


def test_e26_evidence() -> None:
    res = _with_e26(full_results())
    p = m.e26_pair(res, "krg")
    assert (p.n_low_s, p.n_low_g, p.n, p.diff.n) == (2, 1, 23, 23)
    assert math.isclose(p.diff.mean, (0.80 - 0.83 + 0.84 - 0.93 + 21 * (0.92 - 0.93)) / 23)
    a = m.e26_table_a(res, "lr")
    assert len([x for x in a if x.startswith("| ")]) == 12 and "| 2 | single sensors / learned / sensors |" in a[5]
    assert "| E26 | 23 | 91.00 | [90.00, 94.00] | yes | 8.70 | 70.00 | 0.950 | [0.900, 0.980] |" in a[5]
    assert "1 (itself)" in a[13] and "| E23 GapCal-R |" in a[14]
    b = m.e26_table_b(res)
    assert any(x.startswith("| kriging | 23 | -1.43 | [") and "| 2 / 23 | 1 / 23 | 0.950 | [0.900, 0.980] |" in x
               for x in b)
    assert sum(x.endswith("| yes | yes |") for x in b) == 6  # rows 3-5, two predictors: ratio CI below 1, judged
    fr = m.e26_frame(res)
    assert len(fr) == 23 * 4 * 2 and list(fr.columns) == m.E26_CSV_COLUMNS
    assert set(fr["row_no"]) == {2, 3, 4, 5} and fr["country"].iloc[0] == "C0"
    md = m.e26_md(res, "code/paper_tables_v46.py e26-report", "t", "E26_eea_ablation.csv", m.Paths().resolved())
    assert "## 1. Table A" in md and "## 2. Table B" in md and "- check line" in md and "nan" not in md
    assert ".venv/bin/python -I code/paper_tables_v46.py e26-report" in md
    res.abl[("eea2024", "krg", 10)] = rec(n=23, below85=2 / 23)  # GapCal's count no longer matches its share
    with pytest.raises(m.SelfCheckError, match="row 10"):
        m.e26_pair(res, "krg")


def test_main_e26_report_without_e26(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "compute", lambda paths, b=0: full_results())
    out = tmp_path / "e26.md"
    assert m.main(["e26-report", "--out-md", str(out), "--out-csv", str(tmp_path / "e26.csv")]) == 3
    assert not out.exists()


# ----------------------------------------------------------------------------- 7. smoke on the project's files


@pytest.mark.skipif(not (ROOT / "runs/e17_conf/aurn2024").is_dir()
                    or not (ROOT / "evidence/E17_frozen.json").is_file(),
                    reason="no confirmation runs, or freeze record not distributed")
def test_smoke_aurn_frozen_equals_cells_admin() -> None:
    frozen = json.loads((ROOT / "evidence/E17_frozen.json").read_text())
    block = next(b for b in v3.BLOCKS if b.key == "aurn_2024")
    y = e20r.year_spec(frozen, block)
    yd = m.cr.load_year(y, tuple(frozen["groups"]), v3.MSTAR, ROOT / "runs/e17_conf", {})
    ex = {int(d) for s, d in yd.excluded if s == "admin"}
    recs = m.frozen_records(yd.frame, ex, v3.cov_finite_lookup(yd), m.FROZEN_ROWS)
    cells = {("aurn_2024", base, key, m.FROZEN): r for (key, base), r in recs.items()}
    ca = pd.read_csv(ROOT / "paper/tables/v3/cells_admin.csv")
    fc = m.check_cells_admin(cells, ca[ca["block"] == "aurn_2024"])
    assert fc.n > 400 and not fc.bad
    assert math.isclose(recs[("gapcal", "krg")]["cov_mean"], 0.906788, abs_tol=1e-6)
    rows = m.parse_tex_rows((ROOT / "paper/tables/v3/tab_ablation.tex").read_text())
    assert len(rows) == 11 and all(len(c) == 3 + 12 + 1 for _p, _c, c in rows)


@pytest.mark.skipif(not (ROOT / "runs/e17_conf/y2024/ours").is_dir()
                    or not (ROOT / "evidence/E17_frozen.json").is_file(),
                    reason="no confirmation runs, or freeze record not distributed")
def test_smoke_read_ours_aqs_2024() -> None:
    """The E26 reading on the first confirmation's ours outputs (AQS 2024): self-check 1 passes against the existing
    tab_ablation_conf*.tex and the frozen cells (the E26 outputs are not read here)."""
    frozen = json.loads((ROOT / "evidence/E17_frozen.json").read_text())
    block = next(b for b in v3.BLOCKS if b.key == "aqs_2024")
    y = e20r.year_spec(frozen, block)
    yd = m.cr.load_year(y, tuple(frozen["groups"]), v3.MSTAR, ROOT / "runs/e17_conf", {})
    ex = {int(d) for s, d in yd.excluded if s == "admin"}
    res = m.Results()
    for (key, base), r in m.frozen_records(yd.frame, ex, v3.cov_finite_lookup(yd), m.FROZEN_ROWS).items():
        res.cells[("aqs_2024", base, key, m.FROZEN)] = r
    rd = m.read_ours(ROOT / "runs/e17_conf/y2024/ours", y, yd.frame)
    assert not rd.problems and rd.deploys == set(range(1000, 1046))
    lines = m.check_read_aqs(rd, res, ROOT / "paper/tables/v3")
    assert len(lines) == 3 and r"\textbf{89.2} / 17 / 52 / 1.00$^{\circ}$" in lines[0]
    assert all(len(rd.rows[(s.key, b)]) == 46 for s in (*m.E26_ROWS, m.ROW[m.REF]) for b in m.BASES)
