"""Supplementary tables, third version (plan/supp_v3_spec.md): competitor tally, accounting on all six sets, IGNNK,
time and context parts of the easiness gap (read only; no experiment is run).

Inputs (all read only):

* tab_tally.tex, tally_supp.csv: evidence/E17_conf_tally.csv (code/e17_tally.py). The 21 rows with
  table == "opponents" (one per competitor configuration, over the 16 confirmation settings) give: settings run
  (n_cells), nominal (n_nominal), nominal and comparable on interval score (n_nominal_judged), and among the latter
  the settings in which the competitor's interval score is significantly higher than GapCal's (nom_wider: lower end
  of the 95% interval of the paired ratio above 1), not separable (nom_tie) or significantly lower (nom_sharper);
  lowest mean coverage (min_cov) and largest deployment-mean share of unbounded pairs (max_inf_share). The GapCal row
  comes from the 16 rows with table == "mstar" (cov_mean, nominal, inf_share). Rows keep the order of the csv (nominal
  and comparable settings descending, then significantly higher ascending). Self-checks: 21 distinct names, each with
  a distinct label; n_nominal_judged = sharper + tie + wider + no_ratio; no_ratio = 0; judged <= nominal <= cells;
  every number equals section 2 (resp. section 1) of evidence/E17_conf_tally.md to the printed digits.
* tab_accounting_all.tex: section 6 (identity_E) of the six evidence/E18_family_<label>.csv through
  paper_tables_v3b.accounting_frame (same self-checks); four rules (Split CP, HCP-R, GapCal-RW, GapCal) x six sets,
  KRG and LR side by side, percentage points. Self-checks: every value equals paper/tables/v3/accounting.csv
  (|diff| < 1e-12), and the KRG and LR cells of the three sets of tab_accounting.tex / tab_accounting_lr.tex equal
  the strings printed here.
* tab_deep.tex, deep_supp.csv: evidence/E17_deep_results.csv (code/e17_deep_report.py), IGNNK predictor, seven cells;
  Split CP = loo_global_sc, GapCal = gam_t_global_f01 (geometric pool for the synthetic cells and for the "geometric
  pool" city cell, administrative pool for the "administrative pool" city cell). Coverage = mean deployment coverage
  with its t 95% interval, bold when nominal (the csv flag); <85 = share of deployments below 85%; ratio = paired
  interval-score ratio Split CP / GapCal (geometric mean, 95% interval). Self-checks: GapCal ratio = 1; both city cells
  have the same Split CP rows; every number equals table 1 of evidence/E17_deep_results.md to the printed digits.
* tab_eps_parts.tex, eps_parts.csv: section 1 of the six E18_family csv, name hcp (HCP-R: unscaled scores, regions
  weighted equally, weight 1/(K + 1) at +infinity; the rule of tab_accounting), stat mean over deployments: quantity
  eps_time (time part), eps_context (context part) and eps (their sum), KRG and LR, in percentage points with three
  decimals. Section 1 of code/e18_family_report.py divides the sums over regions by K + 1; the paper's definition of
  the easiness gap divides by K, so every value is multiplied by (K + 1)/K here (changed by the authors on
  2026-11-13 after the proof checks; before, the table gave hcp_noatom divided by K + 1). Self-checks:
  |time + context - eps| < 1e-12; the stored means equal the tables of section 1 of evidence/E18_family_<label>.md
  to six decimals; the rescaled total equals eps_bar of the same rule in the accounting table (section 6) to 1e-9.

Self-checks raise paper_tables_v3b.SelfCheckError (exit 3, nothing written). Outputs go to --out-dir; only the files
of OUTPUTS are written, and no existing table of paper/tables/v3 is touched.

Run (from the project root):
    .venv/bin/python -I code/paper_tables_supp_v3.py build --out-dir paper/tables/v3

"""

from __future__ import annotations

import argparse
import logging
import math
import re
import shlex
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import paper_tables as pt
import paper_tables_v3b as v3b

__all__ = [
    "DEEP_CELLS",
    "OUTPUTS",
    "TALLY_LABELS",
    "build",
    "check_accounting_tex",
    "check_deep_md",
    "check_eps_md",
    "check_tally_md",
    "compute",
    "deep_frame",
    "eps_frame",
    "main",
    "render_accounting_all",
    "render_deep",
    "render_eps",
    "render_tally",
    "tally_frame",
    "tally_label",
]

logger = logging.getLogger(__name__)

SelfCheckError = v3b.SelfCheckError
TOL = 1e-12
N_OPPONENTS = 21
CONF_LABELS = ("aqs_pm25_y2024", "aqs_pm25_y2022", "aurn_pm25_aurn2024")
# Labels of the main-text tables (paper_tables.COMPETITOR_LABELS), made distinct where several configurations share
# one name there: the main tables show scp_b (leave-one-out) as "Split CP" and scp_a/norm as "Split CP (scaled)".
TALLY_OVERRIDES: dict[str, str] = {
    "scp_a/abs": "Split CP, random masks",
    "scp_c/abs": "Split CP, masks of the gap's share",
    "geocp_atom/abs": r"GeoCP, weight at $+\infty$",
    "hcp_jk/abs": "HCP-R" + v3b.DAG,
}
DEEP_CELLS: tuple[tuple[str, str, str], ...] = (
    ("AQI-36 · cluster", "AQI-36", "Cluster"),
    ("AQI-36 · isolated", "AQI-36", "Isolated"),
    ("AQI-36 · random", "AQI-36", "Random"),
    ("AQI-437 · cluster", "AQI-437", "Cluster"),
    ("AQI-437 · random", "AQI-437", "Random"),
    ("AQI-437 · leave-one-city-out · geometric pool", "AQI-437", "Cities, geometric pool"),
    ("AQI-437 · leave-one-city-out · administrative pool", "AQI-437", "Cities, administrative pool"),
)
DEEP_SPLIT, DEEP_GAPCAL = "loo_global_sc", "gam_t_global_f01"


def tally_label(name: str) -> str:
    """Display label of a competitor configuration "method/score" (KeyError when unknown)."""
    if name in TALLY_OVERRIDES:
        return TALLY_OVERRIDES[name]
    method, score = name.split("/")
    return pt.COMPETITOR_LABELS[(method, score)]


TALLY_LABELS = TALLY_OVERRIDES  # exported for the tests


def _pc(x: object, nd: int = 1) -> str:
    v = v3b._f(x)
    return f"{100.0 * v:.{nd}f}" if math.isfinite(v) else "--"


def _int(x: object) -> int:
    return round(float(x))  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- tally


TALLY_COLS = ["name", "label", "n_cells", "n_nominal", "n_nominal_judged", "nom_wider", "nom_tie", "nom_sharper",
              "nom_no_ratio", "min_cov", "max_inf_share"]


def tally_frame(tally: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float], list[str]]:
    """The 21 competitor rows and the GapCal summary.

    Returns:
        (rows, gapcal summary {cells, nominal, min_cov, max_inf_share}, check lines).

    Raises:
        SelfCheckError: A count or a label does not add up.
    """
    opp = tally[tally["table"] == "opponents"].copy()
    if len(opp) != N_OPPONENTS or opp["name"].nunique() != N_OPPONENTS:
        raise SelfCheckError(f"tally: {len(opp)} opponent rows, {opp['name'].nunique()} names (want {N_OPPONENTS})")
    opp["label"] = [tally_label(n) for n in opp["name"]]
    if opp["label"].nunique() != N_OPPONENTS:
        raise SelfCheckError(f"tally: labels not distinct: {sorted(opp['label'])}")
    for _, r in opp.iterrows():
        parts = sum(_int(r[c]) for c in ("nom_sharper", "nom_tie", "nom_wider", "nom_no_ratio"))
        if parts != _int(r["n_nominal_judged"]):
            raise SelfCheckError(f"tally {r['name']}: sharper + tie + wider + no_ratio {parts} != judged")
        if _int(r["nom_no_ratio"]) != 0:
            raise SelfCheckError(f"tally {r['name']}: {r['nom_no_ratio']} settings without a ratio")
        if not _int(r["n_nominal_judged"]) <= _int(r["n_nominal"]) <= _int(r["n_cells"]):
            raise SelfCheckError(f"tally {r['name']}: judged <= nominal <= cells fails")
    ms = tally[tally["table"] == "mstar"]
    if len(ms) != 16:
        raise SelfCheckError(f"tally: {len(ms)} GapCal settings (want 16)")
    gap = {"cells": float(len(ms)), "nominal": float(ms["nominal"].astype(float).sum()),
           "min_cov": float(ms["cov_mean"].min()), "max_inf_share": float(ms["inf_share"].max())}
    checks = [(f"Tally: {N_OPPONENTS} competitor configurations, names and labels all distinct; in every row judged = narrower + "
               f"not separable + wider + no ratio, no ratio all 0; total narrower {int(opp['nom_sharper'].sum())}, not separable "
               f"{int(opp['nom_tie'].sum())}, wider {int(opp['nom_wider'].sum())}; GapCal nominal {int(gap['nominal'])}/16, "
               f"lowest {100 * gap['min_cov']:.1f}, highest unbounded {100 * gap['max_inf_share']:.1f}%")]
    return opp[TALLY_COLS].reset_index(drop=True), gap, checks


def check_tally_md(rows: pd.DataFrame, gap: dict[str, float], md_text: str) -> list[str]:
    """Compare every number with sections 1 and 2 of E17_conf_tally.md (SelfCheckError on a difference)."""
    body = v3b.parse_md_table(md_text, "## 2.")
    md = {r[0]: r for r in body}
    for _, r in rows.iterrows():
        m = md.get(str(r["name"]))
        if m is None:
            raise SelfCheckError(f"tally md: no row {r['name']}")
        want = [str(_int(r[c])) for c in ("n_cells", "n_nominal", "n_nominal_judged")] + \
            [str(_int(r[c])) for c in ("nom_sharper", "nom_tie", "nom_wider", "nom_no_ratio")]
        got = [m[1], m[2], m[3], m[5], m[6], m[7], m[8]]
        if want != got or m[10] != _pc(r["max_inf_share"]) or m[11] != _pc(r["min_cov"]):
            raise SelfCheckError(f"tally md {r['name']}: {got} {m[10]} {m[11]} != {want} "
                                 f"{_pc(r['max_inf_share'])} {_pc(r['min_cov'])}")
    if len(md) != len(rows):
        raise SelfCheckError(f"tally md: {len(md)} rows != {len(rows)}")
    summ = [r for r in v3b.parse_md_table(md_text, "## 1.") if r[0] == "summary"]
    if not summ or f"lowest {100 * gap['min_cov']:.1f}" not in summ[0] or \
            f"{int(gap['nominal'])}/16" not in summ[0]:
        raise SelfCheckError(f"tally md: GapCal summary {summ} disagrees with {gap}")
    return [f"Tally: {len(rows)} rows and the GapCal summary agree number by number with sections 1 and 2 of E17_conf_tally.md"]


def render_tally(rows: pd.DataFrame, gap: dict[str, float]) -> list[str]:
    """Single-column table: configuration x settings, nominal, comparable, higher / tied / lower, min cov, max unb."""
    out = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
           r" & & & & \multicolumn{3}{c}{Interval score} & & \\", r"\cmidrule(lr){5-7}",
           r"Method & Set. & Nom. & Comp. & Higher & Tied & Lower & Min. & Unb. \\", r"\midrule"]
    for _, r in rows.iterrows():
        cells = [str(_int(r[c])) for c in ("n_cells", "n_nominal", "n_nominal_judged", "nom_wider", "nom_tie",
                                           "nom_sharper")]
        out.append(f"{r['label']} & {' & '.join(cells)} & {_pc(r['min_cov'])} & {_pc(r['max_inf_share'])} \\\\"
                   f" % {r['name']}")
    out += [r"\midrule",
            (rf"\GapCal{{}} & {int(gap['cells'])} & {int(gap['nominal'])} & -- & -- & -- & -- & "
             f"{_pc(gap['min_cov'])} & {_pc(gap['max_inf_share'])} \\\\ % mstar rows"),
            r"\bottomrule", r"\end{tabular}"]
    return out


# ----------------------------------------------------------------------------- accounting, six sets


def render_accounting_all(acc: pd.DataFrame, ks: dict[str, int]) -> list[str]:
    """Double-column accounting table: six sets x four rules; KRG and LR blocks of l-bar, eps-bar, omega, A (pp)."""
    out = [r"\begin{tabular}{@{}l*{8}{r}@{}}", r"\toprule",
           r" & \multicolumn{4}{c}{Kriging predictor} & \multicolumn{4}{c}{Linear predictor} \\",
           r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
           r"Rule & $\bar\ell$ & $\bar\varepsilon$ & $\omega$ & $A$ & $\bar\ell$ & $\bar\varepsilon$ & $\omega$ & $A$ \\",
           r"\midrule"]
    for i, lb in enumerate(v3b.LABELS):
        if i:
            out.append(r"\addlinespace")
        star = v3b.AST if lb.new else ""
        out.append(rf"\multicolumn{{9}}{{@{{}}l}}{{{lb.name}{star} ({lb.unit}, $K={ks[lb.label]}$)}} \\")
        for name, label in v3b.ID_ROWS:
            cells: list[str] = []
            for base in ("krg", "lr"):
                r = acc[(acc["label"] == lb.label) & (acc["base"] == base) & (acc["name"] == name)].iloc[0]
                cells += [v3b.num(r["l_bar"]), v3b.sgn(r["eps_bar"]), v3b.sgn(r["omega"]), v3b.num(r["A"])]
            out.append(f"{label} & {' & '.join(cells)} \\\\ % {lb.label} {name}")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def check_accounting_csv(acc: pd.DataFrame, stored: pd.DataFrame) -> list[str]:
    """Recomputed frame equals paper/tables/v3/accounting.csv (SelfCheckError otherwise)."""
    key = ["label", "base", "name"]
    m = acc.merge(stored, on=key, suffixes=("", "_s"), how="outer", indicator=True)
    if (m["_merge"] != "both").any():
        raise SelfCheckError(f"accounting.csv: rows differ: {m[m['_merge'] != 'both'][key].values.tolist()}")
    worst = 0.0
    for c in ("l_bar", "eps_bar", "omega", "A"):
        worst = max(worst, float((m[c].astype(float) - m[c + "_s"].astype(float)).abs().max()))
    if worst >= TOL:
        raise SelfCheckError(f"accounting.csv: largest difference {worst:.3g}")
    return [f"Accounting table: the {len(acc)} recomputed rows agree with paper/tables/v3/accounting.csv (largest difference {worst:.3g})"]


def check_accounting_tex(acc: pd.DataFrame, tex: dict[str, str]) -> list[str]:
    """Cells of tab_accounting(.tex, _lr.tex) equal the strings of this table (SelfCheckError otherwise)."""
    n = 0
    for base, text in tex.items():
        for line in text.splitlines():
            mm = re.search(r"% (\S+) (\S+)$", line)
            if not mm or "&" not in line:
                continue
            label, name = mm.group(1), mm.group(2)
            got = [c.strip() for c in line.split("%")[0].rstrip().rstrip("\\").split("&")[1:]]
            r = acc[(acc["label"] == label) & (acc["base"] == base) & (acc["name"] == name)].iloc[0]
            want = [v3b.num(r["l_bar"]), v3b.sgn(r["eps_bar"]), v3b.sgn(r["omega"]), v3b.num(r["A"])]
            if got != want:
                raise SelfCheckError(f"tab_accounting {base} {label} {name}: {got} != {want}")
            n += 1
    if n != 24:
        raise SelfCheckError(f"tab_accounting: {n} rows compared (want 24)")
    return [f"Accounting table: {n} rows agree cell by cell with the main-text tables tab_accounting.tex, tab_accounting_lr.tex"]


# ----------------------------------------------------------------------------- IGNNK


DEEP_COLS = ["cell", "network", "holdout", "variant", "n", "cov", "cov_lo", "cov_hi", "nominal", "low_share",
             "is_ratio", "is_ratio_lo", "is_ratio_hi", "is_ratio_n"]


def deep_frame(deep: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The 14 rows (seven cells x Split CP, GapCal) of E17_deep_results.csv (SelfCheckError when one is off)."""
    rows: list[dict[str, object]] = []
    for cell, net, hold in DEEP_CELLS:
        for var in (DEEP_SPLIT, DEEP_GAPCAL):
            sel = deep[(deep["cell"] == cell) & (deep["variant"] == var)]
            if len(sel) != 1:
                raise SelfCheckError(f"deep {cell} {var}: {len(sel)} rows")
            r = sel.iloc[0]
            rows.append({"cell": cell, "network": net, "holdout": hold, **{c: r[c] for c in DEEP_COLS[3:]}})
    df = pd.DataFrame(rows)[DEEP_COLS]
    g = df[df["variant"] == DEEP_GAPCAL]
    if not ((g["is_ratio"] == 1.0) & (g["is_ratio_lo"] == 1.0) & (g["is_ratio_hi"] == 1.0)).all():
        raise SelfCheckError("deep: GapCal is not the reference of its own ratio")
    s = df[(df["variant"] == DEEP_SPLIT) & (df["network"] == "AQI-437") & df["holdout"].str.startswith("Cities")]
    if not (s[["n", "cov", "cov_lo", "cov_hi", "low_share"]].nunique() == 1).all():
        raise SelfCheckError("deep: Split CP differs between the two city cells")
    for _, r in df.iterrows():
        if _int(r["is_ratio_n"]) != _int(r["n"]):
            raise SelfCheckError(f"deep {r['cell']} {r['variant']}: {r['is_ratio_n']} pairs != {r['n']} deployments")
    return df, ["IGNNK: seven cells × two rows complete; GapCal ratio = 1; the Split CP rows of the two city cells are identical; pairs per row = deployments"]


def check_deep_md(df: pd.DataFrame, md_text: str) -> list[str]:
    """Compare with table 1 of E17_deep_results.md (coverage, interval, nominal, <85, ratio)."""
    body = v3b.parse_md_table(md_text, "## Table 1")
    md = {(r[0], r[1].strip("`")): r for r in body}
    for _, r in df.iterrows():
        m = md.get((str(r["cell"]), str(r["variant"])))
        if m is None:
            raise SelfCheckError(f"deep md: no row {r['cell']} {r['variant']}")
        want_ci = f"[{100 * r['cov_lo']:.1f}, {100 * r['cov_hi']:.1f}]"
        ok = (m[2] == str(_int(r["n"])) and m[3] == f"{100 * r['cov']:.1f}" and m[4] == want_ci
              and m[5] == ("yes" if bool(r["nominal"]) else "no") and m[6] == f"{100 * r['low_share']:.1f}")
        if r["variant"] == DEEP_SPLIT:
            ok = ok and m[9].startswith(f"{r['is_ratio']:.3f} [{r['is_ratio_lo']:.3f}, {r['is_ratio_hi']:.3f}]")
        if not ok:
            raise SelfCheckError(f"deep md {r['cell']} {r['variant']}: {m}")
    return [f"IGNNK: {len(df)} rows agree number by number with Table 1 of E17_deep_results.md"]


def render_deep(df: pd.DataFrame) -> list[str]:
    """Double-column table: seven cells; Split CP coverage [CI], <85, ratio [CI]; GapCal coverage [CI], <85."""
    def cov(r: pd.Series) -> str:
        c = f"{100 * r['cov']:.1f}"
        c = rf"\textbf{{{c}}}" if bool(r["nominal"]) else c
        return f"{c} [{100 * r['cov_lo']:.1f}, {100 * r['cov_hi']:.1f}]"

    out = [r"\begin{tabular}{@{}llrlrllr@{}}", r"\toprule",
           r" & & & \multicolumn{3}{c}{Split CP} & \multicolumn{2}{c}{\GapCal{}} \\",
           r"\cmidrule(lr){4-6} \cmidrule(lr){7-8}",
           r"Network & Hold-out & Dep. & Cov. [95\% CI] & $<$85 & Ratio [95\% CI] & Cov. [95\% CI] & $<$85 \\",
           r"\midrule"]
    last = ""
    for cell, net, hold in DEEP_CELLS:
        g = df[(df["cell"] == cell) & (df["variant"] == DEEP_GAPCAL)].iloc[0]
        s = df[(df["cell"] == cell) & (df["variant"] == DEEP_SPLIT)].iloc[0]
        if last and net != last:
            out.append(r"\addlinespace[2pt]")
        ratio = f"{s['is_ratio']:.2f} [{s['is_ratio_lo']:.2f}, {s['is_ratio_hi']:.2f}]"
        out.append(f"{net if net != last else ''} & {hold} & {_int(g['n'])} & {cov(s)} & {_pc(s['low_share'], 0)} & "
                   f"{ratio} & {cov(g)} & {_pc(g['low_share'], 0)} \\\\ % {cell}")
        last = net
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


# ----------------------------------------------------------------------------- time and context parts


EPS_Q = (("eps_time", "time"), ("eps_context", "context"), ("eps", "total"))
EPS_NAME = "hcp"  # HCP-R: unscaled scores, regions weighted equally, weight 1/(K + 1) at +infinity


def eps_frame(fams: dict[str, pd.DataFrame], ks: dict[str, int],
              acc: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Per label and base: mean time part, context part and easiness gap of EPS_NAME, normalised by 1/K.

    Section 1 of the E18_family reports divides the sums over regions by K + 1; the stored values are kept in the
    columns *_raw and the columns time, context, total are the stored values times (K + 1)/K, the normalisation of
    the paper. With acc (paper_tables_v3b.accounting_frame), the rescaled total must equal eps_bar of the same rule.

    Raises:
        SelfCheckError: A value is missing, time + context != total, or the total differs from eps_bar.
    """
    rows: list[dict[str, object]] = []
    worst, worst_acc = 0.0, 0.0
    for lb in v3b.LABELS:
        k = ks[lb.label]
        for base in ("krg", "lr"):
            r: dict[str, object] = {"label": lb.label, "base": base, "K": k}
            for q, col in EPS_Q:
                raw = v3b.fam_value(fams[lb.label], 1, base, q, EPS_NAME, "mean")
                r[f"{col}_raw"] = raw
                r[col] = raw * (k + 1) / k
            vals = [v3b._f(r[f"{c}_raw"]) for _, c in EPS_Q]
            if not all(math.isfinite(v) for v in vals):
                raise SelfCheckError(f"eps parts {lb.label} {base}: missing {vals}")
            d = abs(vals[0] + vals[1] - vals[2])
            worst = max(worst, d)
            if d >= TOL:
                raise SelfCheckError(f"eps parts {lb.label} {base}: time + context - eps = {d:.3g}")
            if acc is not None:
                sel = acc[(acc["label"] == lb.label) & (acc["base"] == base) & (acc["name"] == EPS_NAME)]
                if len(sel) != 1:
                    raise SelfCheckError(f"eps parts {lb.label} {base}: {len(sel)} accounting rows for {EPS_NAME}")
                da = abs(v3b._f(r["total"]) - float(sel.iloc[0]["eps_bar"]))
                worst_acc = max(worst_acc, da)
                if da >= 1e-9:
                    raise SelfCheckError(f"eps parts {lb.label} {base}: total - eps_bar = {da:.3g}")
            rows.append(r)
    notes = [f"Two parts of the easiness gap ({EPS_NAME}, normalised by 1/K): 12 rows, largest |time + context − total| {worst:.3g} (tolerance {TOL:g})"]
    if acc is not None:
        notes.append(f"Two parts of the easiness gap: largest difference between the total and the eps_bar of the same rule in the accounting table {worst_acc:.3g} (tolerance 1e-09)")
    return pd.DataFrame(rows), notes


def check_eps_md(eps: pd.DataFrame, md_texts: dict[str, str]) -> list[str]:
    """The stored means equal the section 1 tables of the E18_family md files to six decimals."""
    heads = {"time": "Time part", "context": "Context part", "total": "## 1."}
    for label, text in md_texts.items():
        for col, head in heads.items():
            body = {(r[0], r[1]): r for r in v3b.parse_md_table(text, head)}
            for base in ("krg", "lr"):
                m = body.get((base, EPS_NAME))
                v = float(eps[(eps["label"] == label) & (eps["base"] == base)].iloc[0][f"{col}_raw"])
                if m is None or m[2] != f"{v:.6f}":
                    raise SelfCheckError(f"eps parts md {label} {base} {col}: {m} != {v:.6f}")
    return [f"Two parts of the easiness gap: the means agree number by number with section 1 of the {len(md_texts)} E18_family md files (six decimals, before normalisation)"]


def render_eps(eps: pd.DataFrame) -> list[str]:
    """Single-column table: six sets; KRG and LR time part, context part and total, in percentage points (3 dp)."""
    out = [r"\begin{tabular}{@{}l*{6}{r}@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{Kriging predictor} & \multicolumn{3}{c}{Linear predictor} \\",
           r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
           r"Data & Time & Context & Total & Time & Context & Total \\", r"\midrule"]
    for i, lb in enumerate(v3b.LABELS):
        if i == 3:
            out.append(r"\cmidrule(lr){1-7}")
        cells: list[str] = []
        for base in ("krg", "lr"):
            r = eps[(eps["label"] == lb.label) & (eps["base"] == base)].iloc[0]
            cells += [v3b.sgn(r[c], nd=3) for _, c in EPS_Q]
        star = v3b.AST if lb.new else ""
        out.append(f"{lb.name}{star} & {' & '.join(cells)} \\\\ % {lb.label} {EPS_NAME}, divided by K")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


# ----------------------------------------------------------------------------- build


@dataclass
class Built:
    """Everything computed before writing."""

    files: dict[str, str] = field(default_factory=dict)
    checks: list[str] = field(default_factory=list)


OUTPUTS = ("tab_tally.tex", "tally_supp.csv", "tab_accounting_all.tex", "tab_deep.tex", "deep_supp.csv",
           "tab_eps_parts.tex", "eps_parts.csv", "build_supp_v3.log")


def compute(root: Path, command: str, stamp: str) -> Built:
    """Compute every output in memory and run the self-checks (SelfCheckError on a failure)."""
    ev = root / "evidence"
    tables = root / "paper" / "tables" / "v3"
    b = Built()
    head = [f"% generated {stamp} by: {command}"]
    # tally
    rows, gap, chk = tally_frame(pd.read_csv(ev / "E17_conf_tally.csv"))
    b.checks += chk
    if (ev / "E17_conf_tally.md").is_file():
        b.checks += check_tally_md(rows, gap, (ev / "E17_conf_tally.md").read_text(encoding="utf-8"))
    else:
        b.checks.append("E17_conf_tally.md: not distributed (REPRODUCE.md, Inputs that are not included); the comparison with it is skipped")
    b.files["tally_supp.csv"] = rows.to_csv(index=False, float_format="%.10g")
    b.files["tab_tally.tex"] = v3b._tex(render_tally(rows, gap), [
        *head, ("% E17_conf_tally.csv, table == opponents (21 configurations, 16 confirmation settings) and mstar; "
                "Higher / Tied / Lower: interval score of the competitor against GapCal in the settings where it is "
                "nominal and comparable; Min. = lowest mean coverage (%); Unb. = largest deployment-mean share of "
                "unbounded pairs (%)")])
    # accounting, six sets
    fams = v3b.load_family(ev)
    ks = {lb.label: v3b.read_k(v3b.k_text(ev, lb.label), fams[lb.label],
                               lb.label) for lb in v3b.LABELS}
    acc, chk = v3b.accounting_frame(fams)
    b.checks += chk
    b.checks += check_accounting_csv(acc, pd.read_csv(tables / "accounting.csv"))
    b.checks += check_accounting_tex(acc, {"krg": (tables / "tab_accounting.tex").read_text(encoding="utf-8"),
                                           "lr": (tables / "tab_accounting_lr.tex").read_text(encoding="utf-8")})
    b.files["tab_accounting_all.tex"] = v3b._tex(render_accounting_all(acc, ks), [
        *head, ("% percentage points; A = l-bar - eps-bar + omega (E18_family section 6, identity_E, through "
                "paper_tables_v3b.accounting_frame); $^{\\ast}$ = data not used before the method was frozen")])
    # IGNNK
    deep, chk = deep_frame(pd.read_csv(ev / "E17_deep_results.csv"))
    b.checks += chk
    if (ev / "E17_deep_results.md").is_file():
        b.checks += check_deep_md(deep, (ev / "E17_deep_results.md").read_text(encoding="utf-8"))
    else:
        b.checks.append("E17_deep_results.md: not distributed (REPRODUCE.md, Inputs that are not included); the comparison with it is skipped")
    b.files["deep_supp.csv"] = deep.to_csv(index=False, float_format="%.10g")
    b.files["tab_deep.tex"] = v3b._tex(render_deep(deep), [
        *head, (f"% E17_deep_results.csv; IGNNK; Split CP = {DEEP_SPLIT}, GapCal = {DEEP_GAPCAL}; bold = nominal "
                "(csv flag); <85 = share of deployments (%); ratio = Split CP / GapCal, geometric mean [t 95% CI]")])
    # time and context parts
    eps, chk = eps_frame(fams, ks, acc)
    b.checks += chk
    if all(v3b.family_path(ev, lb.label, ".md").is_file() for lb in v3b.LABELS):
        b.checks += check_eps_md(eps, {lb.label: v3b.family_path(ev, lb.label, ".md").read_text(encoding="utf-8")
                                       for lb in v3b.LABELS})
    else:
        b.checks.append("E18_family_<label>.md: not distributed (REPRODUCE.md, Inputs that are not included); the comparison with it is skipped")
    b.files["eps_parts.csv"] = eps.to_csv(index=False, float_format="%.17g")
    b.files["tab_eps_parts.tex"] = v3b._tex(render_eps(eps), [
        *head, (f"% E18_family section 1, name {EPS_NAME} (HCP-R), stat mean over deployments, times (K + 1)/K so "
                "that the sums over regions are divided by K as in the paper; percentage points; $^{\\ast}$ = data "
                "not used before the method was frozen")])
    b.checks.append("K: " + ", ".join(f"{lb.name} K={ks[lb.label]}" for lb in v3b.LABELS))
    return b


def build(root: Path, out_dir: Path, command: str) -> int:
    """Compute, check, then write OUTPUTS to out_dir. Returns 0."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    b = compute(root, command, stamp)
    b.files["build_supp_v3.log"] = "\n".join([
        f"# paper_tables_supp_v3.py build log ({stamp})", f"command: {command}", "",
        "## Self-checks (all passed; a failure stops the build before anything is written)", "",
        *(f"- {s}" for s in b.checks), "", "## Inputs", "",
        ("- evidence/E17_conf_tally.csv/.md, evidence/E17_deep_results.csv/.md, evidence/E18_family_<label>.csv/.md "
         "(six labels), paper/tables/v3/accounting.csv, tab_accounting.tex, tab_accounting_lr.tex"), ""]) + "\n"
    if set(b.files) != set(OUTPUTS):
        raise SelfCheckError(f"outputs {sorted(b.files)} != {sorted(OUTPUTS)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:
        (out_dir / name).write_text(b.files[name], encoding="utf-8")
    logger.info("wrote %d files to %s", len(OUTPUTS), out_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 2 an input is missing; 3 a self-check failed (nothing written).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="the four supplementary tables, their csv and build_supp_v3.log")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/paper_tables_supp_v3.py", *(argv if argv is not None else sys.argv[1:])])
    if args.out_dir.resolve() == (args.root / "evidence").resolve():
        logger.error("--out-dir %s is read only", args.out_dir)
        return 2
    try:
        return build(args.root, args.out_dir, command)
    except FileNotFoundError as exc:
        logger.error("input missing: %s", exc)
        return 2
    except SelfCheckError as exc:
        logger.error("self-check failed, nothing written: %s", exc)
        return 3


if __name__ == "__main__":
    sys.exit(main())
