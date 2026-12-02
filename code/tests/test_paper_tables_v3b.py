"""Tests of code/paper_tables_v3b.py on small stand-in inputs (and the read-only evidence files where they exist).

1. Formatting: signed numbers, parse_md_table (heading, first table, first_cell).
2. Table A: accounting_frame on stand-in identity rows (passes; a residual, an A != avg_cov or a broken sum fails);
   render_accounting groups and signs; read_k against md, pac_rank and section 5.
3. Table B: e18_row (<85 = 1 - share_ge_085, nominal rule at 0.89 / 0.90, judged rule); ablation_frame writes -- for a
   row absent from cells_admin.csv and lists it, fails when GapCal differs from E18; render_ablation (bold, circle,
   1.00 for GapCal, -- for a line that is not judged).
4. Table C: pool_index_frame and check_pool_index against a stand-in md (a changed digit fails).
5. Table D: alpha_admin and alpha_cov (bold only when nominal and judged, -- when unbounded > 5%).
6. Table E: stage_minutes / timing_frame on a stand-in run directory (stage sums, kind, SUBSET).
7. Table F and table A on the real evidence files (skipped when absent): 16 candidates, 10 admissible, first chosen.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_paper_tables_v3b.py -q

"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import paper_tables_v3b as tb

EVID = ROOT / "evidence"


# ----------------------------------------------------------------------------- stand-ins


def _id_rows(base: str, name: str, lbar: float, eps: float, om: float, resid: float = 0.0,
             avg_shift: float = 0.0) -> list[dict[str, object]]:
    a = lbar - eps + om
    rows = [{"section": 6, "base": base, "quantity": "identity_E", "name": name, "stat": s, "value": v}
            for s, v in (("mixture_at_threshold", lbar), ("eps_bar", eps), ("delta_own", om), ("actual", a),
                         ("residual", resid))]
    rows.append({"section": 2, "base": base, "quantity": "avg_cov", "name": name, "stat": "value",
                 "value": a + avg_shift})
    return rows


def _sec5(base: str, name: str, **kw: float) -> list[dict[str, object]]:
    vals = {"n_deploy": 40, "n_ge_nominal": 35, "share_ge_nominal": 0.875, "share_ge_085": 0.95, "cov_mean": 0.95,
            "cov_lo": 0.93, "cov_hi": 0.97, "inf_share_mean": 0.0, "is_mean": 100.0, "is_ratio_gm": 1.1,
            "is_ratio_lo": 1.05, "is_ratio_hi": 1.15, "is_ratio_n": 40}
    vals.update(kw)
    return [{"section": 5, "base": base, "quantity": "row", "name": name, "stat": s, "value": v}
            for s, v in vals.items()]


def fake_fam(bad: str | None = None, k: int = 39) -> pd.DataFrame:
    """A stand-in E18_family table; bad in (None, residual, avg, sum) breaks gw on KRG."""
    rows: list[dict[str, object]] = []
    for base in ("krg", "lr"):
        for i, name in enumerate(tb.ID_NAMES):
            r = _id_rows(base, name, 0.90 + 0.001 * i, -0.001 * i, 0.0002,
                         resid=1e-6 if (bad == "residual" and base == "krg" and name == "gw") else 0.0,
                         avg_shift=1e-6 if (bad == "avg" and base == "krg" and name == "gw") else 0.0)
            if bad == "sum" and base == "krg" and name == "gw":
                r[3]["value"] = float(r[3]["value"]) + 1e-6  # actual no longer l - eps + omega
                r[5]["value"] = r[3]["value"]
            rows += r
        rows += _sec5(base, "fam_pac_t")
        rows += _sec5(base, "gam_t_global_f01", cov_mean=0.9045, share_ge_nominal=0.70)
        rows.append({"section": 5, "base": base, "quantity": "pac_rank", "name": "fam_pac_t", "stat": f"m=36,K={k}",
                     "value": 0.9})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 1. formatting


def test_sgn_num() -> None:
    assert tb.sgn(0.0787) == "$+7.87$"
    assert tb.sgn(-0.0008) == "$-0.08$"
    assert tb.sgn(0.459, 2, 1.0) == "$+0.46$"
    assert tb.sgn(float("nan")) == "--"
    assert tb.num(0.85028) == "85.03"


def test_parse_md_table() -> None:
    md = "# t\n\n## 1. a\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\n| z | w |\n|---|---|\n| 3 | 4 |\n\n## 2. b\n"
    assert tb.parse_md_table(md, "## 1.") == [["1", "2"]]
    assert tb.parse_md_table(md, "## 1.", first_cell="z") == [["3", "4"]]
    assert tb.parse_md_table(md, "## 9.") == []


# ----------------------------------------------------------------------------- 2. table A


def test_accounting_frame_and_render() -> None:
    fams = {lb.label: fake_fam() for lb in tb.LABELS}
    acc, checks = tb.accounting_frame(fams)
    assert len(acc) == 6 * 2 * 7 and "84 rows" in checks[0]
    lines = tb.render_accounting(acc, {lb.label: 39 for lb in tb.LABELS}, "krg")
    text = "\n".join(lines)
    assert r"\multicolumn{5}{@{}l}{AQI-437 (cities, $K=39$)}" in text
    assert r"AQS 2024 (states, $K=39$)" in text and "AURN 2024 (regions" in text
    gw = next(x for x in lines if x.endswith("aqi437_2023 gw"))
    # gw is ID_NAMES[0]: l = 90.00, eps = -0.00, omega = +0.02, A = 90.02
    assert gw.startswith(r"\GapCal{}-RW & 90.00 & $-0.00$ & $+0.02$ & 90.02")


@pytest.mark.parametrize("bad", ["residual", "avg", "sum"])
def test_accounting_frame_fails(bad: str) -> None:
    fams = {lb.label: fake_fam() for lb in tb.LABELS}
    fams["aqs_pm25_y2024"] = fake_fam(bad)
    with pytest.raises(tb.SelfCheckError):
        tb.accounting_frame(fams)


def test_read_k() -> None:
    fam = fake_fam(k=39)
    assert tb.read_k("Convention. K+1 = 40 administrative units", fam, "x") == 39
    with pytest.raises(tb.SelfCheckError):
        tb.read_k("K+1 = 41", fam, "x")
    with pytest.raises(tb.SelfCheckError):
        tb.read_k("no K here", fam, "x")


# ----------------------------------------------------------------------------- 3. table B


def test_e18_row_rules() -> None:
    fam = pd.DataFrame(_sec5("krg", "a", cov_mean=0.89, cov_hi=0.90, share_ge_085=0.8)
                       + _sec5("krg", "b", cov_mean=0.8899, cov_hi=0.95)
                       + _sec5("krg", "c", inf_share_mean=0.06))
    a, b, c = (tb.e18_row(fam, "krg", n) for n in "abc")
    assert a["nominal"] == 1.0 and a["below85"] == pytest.approx(0.2) and a["judged"]
    assert b["nominal"] == 0.0
    assert c["judged"] is False


def _cells_admin(missing_row: str | None = None, gap_cov: float = 0.9045) -> pd.DataFrame:
    rows = []
    for lb in tb.LABELS:
        for base in ("krg", "lr"):
            for spec in tb.ABL_ROWS:
                if not spec.admin_row or spec.admin_row == missing_row:
                    continue
                is_gap = spec.admin_row == "gapcal"
                rows.append({"block": lb.block, "base": base, "row": spec.admin_row, "n_deploy": lb.n_expected,
                             "cov_mean": gap_cov if is_gap else 0.86, "cov_lo": 0.88, "cov_hi": 0.93,
                             "nominal": 1.0 if is_gap else 0.0, "below85": 0.1, "share_ge90": 0.70,
                             "ratio_gm": 1.0 if is_gap else 0.99, "ratio_lo": np.nan if is_gap else 0.95,
                             "ratio_hi": np.nan if is_gap else 1.02, "ratio_n": np.nan if is_gap else lb.n_expected,
                             "inf_share": 0.08 if spec.admin_row == "hcp" else 0.0,
                             "judged": spec.admin_row != "hcp"})
    return pd.DataFrame(rows)


def test_ablation_frame_and_render() -> None:
    fams = {lb.label: fake_fam() for lb in tb.LABELS}
    full, none_missing, _ = tb.ablation_frame(_cells_admin(), fams)
    assert len(full) == 6 * 2 * 11 and none_missing == []  # every row of the table is in cells_admin
    abl, missing, checks = tb.ablation_frame(_cells_admin(missing_row="ours_gamma_global"), fams)
    assert len(abl) == 6 * 2 * 11
    assert len(missing) == 12 and all("row 3" in m for m in missing)  # a row absent from cells_admin is printed as --
    assert len(checks) == 12
    lines = tb.render_ablation(abl, "krg")
    row3 = next(x for x in lines if "% 3 gamma_global" in x)
    assert row3.count("--") == 12
    row10 = next(x for x in lines if "% 10 gam_t_global_f01" in x)
    assert r"\textbf{90.5}" in row10 and " 1.00 " in row10
    row6 = next(x for x in lines if "% 6 hcp_jk" in x)
    assert "86.0 & 10 & 70 & --" in row6  # not judged: ratio --
    row2 = next(x for x in lines if "% 2 loo_t_sc" in x)
    assert r"0.99$^{\circ}$" in row2
    row11 = next(x for x in lines if "% 11 fam_pac_t" in x)
    assert r"\textbf{95.0} & 5 & 88 & 1.10" in row11 and row11.split(" % ")[0].endswith(r"\GapCal{}-R$^{\S}$ \\")
    assert any("not judged: AQI-437 row 6" in x for x in tb.ablation_notes(abl, "krg"))


def test_ablation_frame_gapcal_check() -> None:
    fams = {lb.label: fake_fam() for lb in tb.LABELS}
    with pytest.raises(tb.SelfCheckError):
        tb.ablation_frame(_cells_admin(gap_cov=0.9047), fams)


# ----------------------------------------------------------------------------- 4. table C


def _pidx() -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(0)
    for lb in tb.LABELS:
        for d in range(lb.n_expected):
            rows.append({"label": lb.pool_label, "dataset": lb.dataset, "base": "krg", "deploy": 1000 + d,
                         "loo_mean": 0.3 + rng.normal(0, 0.1), "geo_mean": rng.normal(0, 0.1),
                         "fam_mean": rng.normal(0, 0.1)})
    return pd.DataFrame(rows)


def _pool_md(pf: pd.DataFrame, tweak: bool = False) -> str:
    lines = ["## 2. Deployment mean index per pool", "", "| label | dataset | base | n_dep | " + " | ".join(
        f"{p} mean [95% CI] | {p} median | {p} min | {p} max | {p} >0 (%)" for p in ("loo", "geo", "fam")) + " |",
        "|" + "---|" * 19]
    for lb in tb.LABELS:
        cells = []
        for pool, _ in tb.POOLS:
            c = pf[(pf["label"] == lb.label) & (pf["pool"] == pool)].iloc[0]
            m = c["mean"] + (0.002 if tweak and lb.label == "aurn_pm25_2023" and pool == "fam" else 0.0)
            cells += [tb._ci3(m, c["lo"], c["hi"]), "0", "0", "0", "50"]
        lines.append(f"| {lb.pool_label} | {lb.dataset} | krg | {lb.n_expected} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def test_pool_index() -> None:
    pf = tb.pool_index_frame(_pidx())
    assert len(pf) == 18 and (pf["n_deploy"] == [lb.n_expected for lb in tb.LABELS for _ in range(3)]).all()
    assert "18 cells" in tb.check_pool_index(pf, _pool_md(pf))[0]
    with pytest.raises(tb.SelfCheckError):
        tb.check_pool_index(pf, _pool_md(pf, tweak=True))
    text = "\n".join(tb.render_poolindex(pf))
    assert r"AQS 2024$^{\ast}$" in text and r"\cmidrule(lr){1-4}" in text and "AQI-437$^{\\ast}$" not in text


# ----------------------------------------------------------------------------- 5. table D


def test_alpha_admin_and_cov() -> None:
    rows = []
    for ds, _, n in tb.ADMIN_NETS:
        for base in ("krg", "lr"):
            for var, inf, nom in (("gam_t_global_f01", 0.0, 1.0), ("hcp_jk", 1.0 if ds == "aurn_pm25" else 0.0, 1.0),
                                  ("gam_t_global_f01_gw", 0.0, 1.0), ("loo_global_sc", 0.0, 0.0)):
                for m, v in (("n_deploy", n), ("cov_mean", 0.953), ("cov_lo", 0.94), ("cov_hi", 0.97),
                             ("nominal", nom), ("low_share", 0.1), ("width_mean", 10.0), ("inf_share", inf),
                             ("is_mean", np.nan if inf == 1.0 else 20.0)):
                    rows.append({"alpha": 0.05, "variant": var, "source": "cell", "dataset": ds, "scheme": "cluster",
                                 "base": base, "metric": m, "value": v})
    a = tb.alpha_admin(pd.DataFrame(rows))
    assert len(a) == 3 * 2 * 4
    g = tb._alpha_cell(a, "admin", "aqi437", "cluster", "krg", "gapcal")
    assert tb.alpha_cov(g) == r"\textbf{95.3}"
    assert tb.alpha_cov(tb._alpha_cell(a, "admin", "aqi437", "cluster", "krg", "splitcp")) == "95.3"
    assert tb.alpha_cov(tb._alpha_cell(a, "admin", "aurn_pm25", "cluster", "krg", "hcp")) == "--"
    assert tb._alpha_cell(a, "admin", "aqi437", "cluster", "krg", "sw") is None
    lines = tb.render_alpha(a, "krg")
    sw = next(x for x in lines if x.startswith("SW &"))
    assert sw.split(" % ")[0].count("--") == 0 and sw.split(" % ")[0].count("&") == 13  # not run: empty cells
    assert any("hcp AURN regions" in x for x in tb.alpha_notes(a, "krg"))


# ----------------------------------------------------------------------------- 6. table E


def test_timing_frame(tmp_path: Path) -> None:
    cols = {c: 1.0 for c in tb.POOL_STAGES}
    cols.update(sec_features=2.0, sec_model=4.0, sec_gbm=8.0, sec_e17_gbm_raw=30.0, sec_e17_variants=6.0,
                sec_total=100.0, sec_e17_total=20.0)
    d = tmp_path / "runs" / "fam" / "aqi437_cluster_1000_1002"
    d.mkdir(parents=True)
    pd.DataFrame([{"dataset": "aqi437", "scheme": "cluster", "deploy": 1000 + i, **cols} for i in range(2)]).to_csv(
        d / "deploy.csv", index=False)
    e = tmp_path / "runs" / "e12" / "aqi437_cluster_10_12"
    e.mkdir(parents=True)
    cols12 = {k.replace("e17", "e12"): v for k, v in cols.items()}
    pd.DataFrame([{"dataset": "aqi437", "scheme": "cluster", "deploy": i, **cols12} for i in (10, 31)]).to_csv(
        e / "deploy.csv", index=False)
    t, log = tb.timing_frame(tmp_path, (("runs/fam", "regions", "e17", False), ("runs/e12", "geometric", "e12", True)))
    assert len(t) == 2 and len(log) == 2
    f = t[t["source"] == "runs/fam"].iloc[0]
    assert f["kind"] == "admin" and f["n_deploy"] == 2
    assert f["gapcal_t_median_min"] == pytest.approx((5 + 2 + 30 + 6) / 60)
    assert f["rq6_median_min"] == pytest.approx((5 + 2 + 4 + 8 + 6) / 60)
    assert f["run_total_median_min"] == pytest.approx(2.0)
    g = t[t["source"] == "runs/e12"].iloc[0]
    assert g["kind"] == "synthetic" and g["n_deploy"] == 1  # deployment 10 is outside SUBSET (30, 80)


# ----------------------------------------------------------------------------- 7. real evidence (read only)


@pytest.mark.skipif(not (EVID / "E17_dev_selection.csv").is_file()
                    or not (EVID / "E17_dev_selection.md").is_file(),
                    reason="the selection report E17_dev_selection.md is not distributed")
def test_selection_real() -> None:
    sel = pd.read_csv(EVID / "E17_dev_selection.csv", low_memory=False)
    sf = tb.selection_frame(sel)
    assert len(sf) == 16 and int((sf["qualified"] == 1).sum()) == 10
    tb.check_selection(sf, sel, (EVID / "E17_dev_selection.md").read_text(encoding="utf-8"))
    lines = tb.render_selection(sf)
    first = next(x for x in lines if x.endswith("(gam_t_global_f01)") and "fam-f01-global" in x)
    assert first.startswith(r"\textbf{regions} & \textbf{none} & \textbf{pooled}")
    bad = sf.copy()
    bad.loc[1, "ratio_mean"] += 0.001
    with pytest.raises(tb.SelfCheckError):
        tb.check_selection(bad, sel, (EVID / "E17_dev_selection.md").read_text(encoding="utf-8"))


@pytest.mark.skipif(not all((EVID / f"E18_family_{lb.label}.csv").is_file()
                            and (EVID / f"E18_family_{lb.label}.md").is_file() for lb in tb.LABELS),
                    reason="the family reports E18_family_<label>.md are not distributed")
def test_accounting_real() -> None:
    fams = tb.load_family(EVID)
    acc, _ = tb.accounting_frame(fams)
    r = acc[(acc["label"] == "aqi437_2023") & (acc["base"] == "krg") & (acc["name"] == "scpb")].iloc[0]
    assert 100 * r["A"] == pytest.approx(85.028, abs=1e-3)
    for lb in tb.LABELS:
        md = (EVID / f"E18_family_{lb.label}.md").read_text(encoding="utf-8")
        assert tb.read_k(md, fams[lb.label], lb.label) + 1 == lb.n_expected
