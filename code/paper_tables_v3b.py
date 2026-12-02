"""Paper tables, third version, second batch (plan/tables_v3b_spec.md): accounting, ablation, pool index, alpha 0.05,
timing and the 16 development candidates (read only; no experiment is run).

Inputs (all read only):

* Table A (tab_accounting.tex KRG, tab_accounting_lr.tex LR, accounting.csv): section 6 (identity_E) of the six
  evidence/E18_family_<label>.csv (code/e18_family_report.py): A = l-bar - eps-bar + omega (stats
  mixture_at_threshold, eps_bar, delta_own, actual, residual), in percentage points. K is read from the first lines of
  the label's .md ("K+1 = ...") and checked against the pac_rank stat "m=..,K=.." and the deployments of section 5.
  Self-checks: |residual| < 1e-9, A equals section 2 avg_cov of the same name, l-bar - eps-bar + omega - A < 1e-9.
* Table B (tab_ablation.tex, tab_ablation_lr.tex, ablation.csv): rows 1-10 from paper/tables/v3/cells_admin.csv
  (code/paper_tables_v3.py; a row absent there is written -- and logged, never recomputed from runs/); row 11
  (fam_pac_t, GapCal-R, marked $^{\\S}$: computed afterwards on the local machine) from section 5 of E18_family:
  cov_mean, 1 - share_ge_085 (<85), share_ge_nominal (>=90), is_ratio_gm/lo/hi (÷ gam_t_global_f01); nominal =
  e11_dev._nominal's rule (mean >= 0.89 and t 95% upper >= 0.90, 1e-12 slack), judged = inf_share_mean <= 5% and a
  finite mean interval score. Cov., Ratio and the unbounded-interval rule are those of paper_tables_v3 (_cov, _ratio,
  imported). Self-check: GapCal (row 10) of cells_admin.csv (cloud for the confirmation years, local selection run for
  2023) against E18_family gam_t_global_f01 (local): |cov_mean diff| <= 1e-4, |share_ge90 - share_ge_nominal| <= 0.03.
* Table C (tab_poolindex.tex): evidence/E18_pool_index.csv, KRG; per network-year and pool (loo, geo, fam) the mean over
  deployments of the deployment mean index with the t 95% interval (uk_e7_report.t_interval). Self-check: the 18 means
  and their intervals equal, to three decimals, section 2 of evidence/E18_pool_index.md.
* Table D (tab_alpha05.tex KRG, tab_alpha05_lr.tex LR, alpha05.csv): nominal 95%. Synthetic gaps: runs/e13_alpha/ours
  (gam_t_global = GapCal, loo_global_sc = Split CP, loo_t_sc = Split CP with adaptive scale) and runs/e13_alpha/heavy
  (sw_snap_global/abs, own kriging centre = SW), read and summarised by code/e13_alpha_report.py (build_frame,
  summarize; e13_alpha.apply_alpha(0.05) for the read, restored afterwards); report split, five environmental
  networks x {cluster, isolated}. Before GapCal is used, the strings of loo_global_sc and sw_snap_global in every
  cell of evidence/E13_alpha_results.md are reproduced exactly (self-check). Administrative gaps:
  evidence/E17_dev_alpha05.csv (source cell). Nominal (bold) = mean >= 94% and CI upper >= 95%; a cell whose deployment
  mean unbounded share exceeds 5% (or without a finite interval score) is written -- (the table has no ratio column;
  its coverage is in alpha05.csv and the log).
* Table E (timing_v3.csv): stage seconds of deploy.csv, per deployment, for the administrative pool
  (runs/e17_conf/y2024/e17fam, runs/e17_conf/aurn2024/e17fam, runs/e17_dev/fam) and the geometric pool
  (runs/e17_conf/y2024/ours, runs/e12_ours restricted to paper_tables.SUBSET as the cost table of
  code/paper_tables_rq6.py). Two sums: gapcal_t (GapCal = gam_t_global / gam_t_global_f01): pool (rq6 GAPCAL_STAGES
  pool) + sec_features + sec_<drv>_gbm_raw (the raw-score time factor of fit_scale, both bases) + sec_<drv>_variants
  (every variant of the driver and its evaluation: an upper bound); rq6 (the stages the rq6 cost table counted when
  GapCal was gam_nt_global): pool + sec_features + sec_model + sec_gbm + sec_<drv>_variants. <drv> = e12 or e17.
  Predictor training (sec_prep_fit, sec_prep_targets) is in neither. Minutes; median and mean per (source, dataset,
  kind = admin for deployments >= 1000, synthetic otherwise).
* Table F (tab_selection.tex): evidence/E17_dev_selection.csv (never written) for every number; the 16-candidate
  table of evidence/E17_dev_selection.md is parsed only to check order and values. Its sha256 is checked against
  evidence/E17_frozen.json before and after the build.

Self-checks raise SelfCheckError (exit 3, nothing written). The six E18_family csv must all exist (exit 2 otherwise).
Outputs go to --out-dir (only the files of the spec); existing files of paper/tables/v3 are never touched.

Run (from the project root):
    .venv/bin/python -I code/paper_tables_v3b.py build --out-dir paper/tables/v3

"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e10_local as e10
import e11_dev as e11
import e11_vs_opponents as vo
import e13_alpha as e13a
import e13_alpha_report as ar
import paper_tables as pt
import paper_tables_rq6 as rq6
import paper_tables_v3 as v3
import uk_e7_report as er

__all__ = [
    "ABL_ROWS",
    "LABELS",
    "AblRow",
    "Label",
    "SelfCheckError",
    "ablation_frame",
    "accounting_frame",
    "alpha_admin",
    "build",
    "main",
    "parse_md_table",
    "pool_index_frame",
    "render_ablation",
    "render_accounting",
    "render_alpha",
    "render_poolindex",
    "render_selection",
    "selection_frame",
    "timing_frame",
]

logger = logging.getLogger(__name__)

NAN = float("nan")
TOL_ID = 1e-9
TOL_COV = 1e-4
TOL_SHARE = 0.03
SLACK = 1e-12
NOM_MEAN = 0.89  # e11_dev.NOMINAL_MEAN at alpha = 0.1 (asserted at build time, before table D patches the modules)
NOM_UPPER = 0.90
ALPHA05 = 0.05
SECT = r"$^{\S}$"
DAG = r"$^{\dagger}$"
AST = r"$^{\ast}$"


class SelfCheckError(RuntimeError):
    """A self-check failed; nothing is written."""


@dataclass(frozen=True)
class Label:
    """One E18_family label (network-year).

    Attributes:
        label: Label of evidence/E18_family_<label>.csv.
        block: Block key of cells_admin.csv.
        name: Short name (column block of tables B and the numbers).
        group: Group name of table A ("" when not in table A).
        unit: Plural administrative unit.
        n_expected: Deployments (= K + 1) the cells_admin block has.
        pool_label: label column of evidence/E18_pool_index.csv.
        dataset: Dataset name.
        new: Data not used before the method was frozen.
    """

    label: str
    block: str
    name: str
    unit: str
    n_expected: int
    pool_label: str
    dataset: str
    new: bool


LABELS: tuple[Label, ...] = (
    Label("aqi437_2023", "aqi437_2023", "AQI-437", "cities", 40, "2023", "aqi437", False),
    Label("aqs_pm25_2023", "aqs_2023", "AQS 2023", "states", 44, "2023", "aqs_pm25", False),
    Label("aurn_pm25_2023", "aurn_2023", "AURN 2023", "regions", 12, "2023", "aurn_pm25", False),
    Label("aqs_pm25_y2024", "aqs_2024", "AQS 2024", "states", 46, "AQS 2024", "aqs_pm25", True),
    Label("aqs_pm25_y2022", "aqs_2022", "AQS 2022", "states", 42, "AQS 2022", "aqs_pm25", True),
    Label("aurn_pm25_aurn2024", "aurn_2024", "AURN 2024", "regions", 12, "AURN 2024", "aurn_pm25", True),
)
TABLE_LABELS = ("aqi437_2023", "aqs_pm25_y2024", "aurn_pm25_aurn2024")  # the three networks of tables A and B
LABEL_OF = {lb.label: lb for lb in LABELS}
ID_NAMES = ("gw", "gw_noatom", "hcp", "hcp_noatom", "loo_eq", "mstar", "scpb")
ID_ROWS = (("scpb", "Split CP"), ("hcp", "HCP-R" + DAG), ("gw", r"\GapCal{}-RW"), ("mstar", r"\GapCal{}"))
ID_STATS = {"l_bar": "mixture_at_threshold", "eps_bar": "eps_bar", "omega": "delta_own", "A": "actual",
            "residual": "residual"}


# ----------------------------------------------------------------------------- formatting helpers


def _f(x: object) -> float:
    try:
        return float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return NAN


def sgn(x: object, nd: int = 2, scale: float = 100.0) -> str:
    """Signed number in math mode ($+7.87$); -- if not finite."""
    v = _f(x)
    return f"${scale * v:+.{nd}f}$" if math.isfinite(v) else "--"


def num(x: object, nd: int = 2, scale: float = 100.0) -> str:
    """Unsigned number; -- if not finite."""
    v = _f(x)
    return f"{scale * v:.{nd}f}" if math.isfinite(v) else "--"


def _tex(lines: list[str], head: list[str]) -> str:
    return "\n".join([*head, *lines]) + "\n"


# ----------------------------------------------------------------------------- inputs: E18 family


def family_path(evidence: Path, label: str, ext: str = ".csv") -> Path:
    """Path of evidence/E18_family_<label><ext>."""
    return evidence / f"E18_family_{label}{ext}"


def load_family(evidence: Path) -> dict[str, pd.DataFrame]:
    """The six E18_family csv (FileNotFoundError when one is missing)."""
    out: dict[str, pd.DataFrame] = {}
    for lb in LABELS:
        p = family_path(evidence, lb.label)
        if not p.is_file():
            raise FileNotFoundError(p)
        out[lb.label] = pd.read_csv(p)
    return out


def fam_value(fam: pd.DataFrame, section: int, base: str, quantity: str, name: str, stat: str) -> float:
    """One value of an E18_family long table (NaN when absent; ValueError when not unique)."""
    sel = fam[(fam["section"] == section) & (fam["base"] == base) & (fam["quantity"] == quantity)
              & (fam["name"] == name) & (fam["stat"] == stat)]
    if sel.empty:
        return NAN
    if len(sel) > 1:
        raise ValueError(f"{section} {base} {quantity} {name} {stat}: {len(sel)} rows")
    return float(sel.iloc[0]["value"])


K_FILE = "E18_k_plus_1.csv"  # evidence/: K + 1 of every label (the family reports are not distributed)


def k_text(evidence: Path, label: str) -> str:
    """The line "K+1 = n" of a label for read_k: from evidence/E18_k_plus_1.csv, which carries it over from the
    head of evidence/E18_family_<label>.md (not distributed), else from that report.
    """
    table = evidence / K_FILE
    if table.is_file():
        k = pd.read_csv(table).set_index("label")["k_plus_1"]
        if label in k.index:
            return f"K+1 = {int(k[label])}"
    return family_path(evidence, label, ".md").read_text(encoding="utf-8")


def read_k(md_text: str, fam: pd.DataFrame, label: str) -> int:
    """K of a label: "K+1 = n" in the .md head, checked against the pac_rank stat and section 5's deployments.

    Raises:
        SelfCheckError: If the sources disagree or K cannot be read.
    """
    m = re.search(r"K\+1 = (\d+)", md_text)
    if m is None:
        raise SelfCheckError(f"{label}: no 'K+1 = n' in the report md")
    k = int(m.group(1)) - 1
    ranks = fam[(fam["section"] == 5) & (fam["quantity"] == "pac_rank")]["stat"].astype(str).unique()
    for s in ranks:
        mk = re.search(r"K=(\d+)", s)
        if mk is None or int(mk.group(1)) != k:
            raise SelfCheckError(f"{label}: pac_rank stat {s!r} does not give K = {k}")
    nd = fam[(fam["section"] == 5) & (fam["quantity"] == "row") & (fam["stat"] == "n_deploy")]["value"].unique()
    if len(nd) != 1 or int(nd[0]) != k + 1:
        raise SelfCheckError(f"{label}: section 5 n_deploy {list(nd)} != K + 1 = {k + 1}")
    return k


# ----------------------------------------------------------------------------- table A: accounting


def accounting_frame(fams: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """accounting.csv rows (label x base x name; l_bar, eps_bar, omega, A, residual, avg_cov) and the check lines.

    Raises:
        SelfCheckError: |residual| >= 1e-9, A != section 2 avg_cov, or l_bar - eps_bar + omega - A >= 1e-9.
    """
    rows: list[dict[str, object]] = []
    worst = {"residual": 0.0, "avg_cov": 0.0, "sum": 0.0}
    for lb in LABELS:
        fam = fams[lb.label]
        for base in e11.BASES:
            for name in ID_NAMES:
                r: dict[str, object] = {"label": lb.label, "base": base, "name": name}
                for col, stat in ID_STATS.items():
                    r[col] = fam_value(fam, 6, base, "identity_E", name, stat)
                r["avg_cov"] = fam_value(fam, 2, base, "avg_cov", name, "value")
                vals = [_f(r[c]) for c in ("l_bar", "eps_bar", "omega", "A", "residual", "avg_cov")]
                if not all(math.isfinite(x) for x in vals):
                    raise SelfCheckError(f"accounting {lb.label} {base} {name}: missing value {vals}")
                lbar, eps, om, a, res, avg = vals
                d_sum = abs(lbar - eps + om - a)
                worst["residual"] = max(worst["residual"], abs(res))
                worst["avg_cov"] = max(worst["avg_cov"], abs(a - avg))
                worst["sum"] = max(worst["sum"], d_sum)
                if abs(res) >= TOL_ID or abs(a - avg) >= TOL_ID or d_sum >= TOL_ID:
                    raise SelfCheckError(f"accounting {lb.label} {base} {name}: residual {res:.3g}, "
                                         f"A - avg_cov {a - avg:.3g}, l - eps + omega - A {d_sum:.3g}")
                rows.append(r)
    checks = [(f"Table A: {len(rows)} rows (6 label × 2 predictors × 7 name); largest |residual| "
              f"{worst['residual']:.3g}, largest |A − avg_cov of section 2| {worst['avg_cov']:.3g}, "
              f"largest |ℓ̄ − ε̄ + ω − A| {worst['sum']:.3g} (tolerance {TOL_ID:g})")]
    return pd.DataFrame(rows), checks


def render_accounting(acc: pd.DataFrame, ks: dict[str, int], base: str) -> list[str]:
    """Single-column accounting table: three network groups x four rules; columns l-bar, eps-bar, omega, A (pp)."""
    out = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
           r"Rule & $\bar\ell$ & $\bar\varepsilon$ & $\omega$ & $A$ \\", r"\midrule"]
    for i, key in enumerate(TABLE_LABELS):
        lb = LABEL_OF[key]
        if i:
            out.append(r"\addlinespace")
        out.append(rf"\multicolumn{{5}}{{@{{}}l}}{{{lb.name} ({lb.unit}, $K={ks[key]}$)}} \\")
        for name, label in ID_ROWS:
            r = acc[(acc["label"] == key) & (acc["base"] == base) & (acc["name"] == name)].iloc[0]
            out.append(f"{label} & {num(r['l_bar'])} & {sgn(r['eps_bar'])} & {sgn(r['omega'])} & {num(r['A'])} \\\\"
                       f" % {key} {name}")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


# ----------------------------------------------------------------------------- table B: ablation


@dataclass(frozen=True)
class AblRow:
    """One row of the ablation table.

    Attributes:
        no: Row number (1-11).
        pool: Pool column.
        scale: Scale column.
        weights: Weights column.
        variant: Code name.
        group: Output group of the variant (cells_admin.csv) or "e18" (E18_family section 5).
        admin_row: Row key of cells_admin.csv ("" for the E18 row or a variant cells_admin.csv does not hold).
        name: Name at the end of the row ("" none).
    """

    no: int
    pool: str
    scale: str
    weights: str
    variant: str
    group: str
    admin_row: str
    name: str = ""


ABL_ROWS: tuple[AblRow, ...] = (
    AblRow(1, "single sensors", "none", "sensors", "scp_b/abs", "cheap", "scp_b", "Split CP"),
    AblRow(2, "single sensors", "learned", "sensors", "loo_t_sc", "ours", "loo_t_sc", "Split CP, learned scale"),
    AblRow(3, "geometric masks", "none", "sensors", "gamma_global", "ours", "ours_gamma_global"),
    AblRow(4, "geometric masks", "learned", "sensors", "gam_t_global", "ours", "ours_gam_t_global"),
    AblRow(5, "geometric masks", r"location $\times$ learned", "sensors", "gam_nt_global", "ours",
           "ours_gam_nt_global", "earlier version"),
    AblRow(6, "regions", "none", "regions", "hcp_jk", "e17fam", "hcp", "HCP-R" + DAG),
    AblRow(7, "regions", "none", "sensors", "gamma_global", "e17fam", "fam_gamma_global"),
    AblRow(8, "regions", "learned", "regions", "gam_t_global_f01_gw", "e17fam", "fam_f01_gw", r"\GapCal{}-RW"),
    AblRow(9, "regions", r"location $\times$ learned", "sensors", "gam_nt_global", "e17fam", "fam_gam_nt_global"),
    AblRow(10, "regions", "learned", "sensors", "gam_t_global_f01", "e17fam", "gapcal", r"\GapCal{}"),
    AblRow(11, "regions", "learned", "order statistic", "fam_pac_t", "e18", "", r"\GapCal{}-R" + SECT),
)
ABL_COLUMNS = ["block", "label", "base", "no", "pool", "scale", "weights", "variant", "group", "source", "n_deploy",
               "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "share_ge90", "ratio_gm", "ratio_lo", "ratio_hi",
               "ratio_n", "inf_share", "judged"]
ABL_FROM_ADMIN = ["n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "share_ge90", "ratio_gm",
                  "ratio_lo", "ratio_hi", "ratio_n", "inf_share", "judged"]


def _nominal(mean: float, hi: float, n: float) -> float:
    """e11_dev._nominal's rule on a stored mean and upper limit (1.0 / 0.0)."""
    return float(n >= 2 and mean >= NOM_MEAN - SLACK and hi >= NOM_UPPER - SLACK)


def e18_row(fam: pd.DataFrame, base: str, name: str) -> dict[str, object]:
    """Table-B numbers of a section-5 row of E18_family (fam_pac_t, fam_pac, gam_t_global_f01, ...)."""
    def g(stat: str) -> float:
        return fam_value(fam, 5, base, "row", name, stat)
    n, mean, lo, hi = g("n_deploy"), g("cov_mean"), g("cov_lo"), g("cov_hi")
    inf, isc = g("inf_share_mean"), g("is_mean")
    return {"n_deploy": n, "cov_mean": mean, "cov_lo": lo, "cov_hi": hi, "nominal": _nominal(mean, hi, n),
            "below85": 1.0 - g("share_ge_085"), "share_ge90": g("share_ge_nominal"), "ratio_gm": g("is_ratio_gm"),
            "ratio_lo": g("is_ratio_lo"), "ratio_hi": g("is_ratio_hi"), "ratio_n": g("is_ratio_n"), "inf_share": inf,
            "judged": bool(math.isfinite(isc) and math.isfinite(inf) and not inf > vo.INF_SHARE_MAX)}


def ablation_frame(cells: pd.DataFrame, fams: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """ablation.csv (six blocks x two bases x 11 rows), the missing cells and the self-check lines.

    Raises:
        SelfCheckError: GapCal of cells_admin.csv and of E18_family differ beyond the tolerances, or a block of
            cells_admin.csv has another deployment count.
    """
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    checks: list[str] = []
    for lb in LABELS:
        for base in e11.BASES:
            for spec in ABL_ROWS:
                r: dict[str, object] = {"block": lb.block, "label": lb.label, "base": base, "no": spec.no,
                                        "pool": spec.pool, "scale": spec.scale, "weights": spec.weights,
                                        "variant": spec.variant, "group": spec.group}
                if spec.group == "e18":
                    r.update(source=f"E18_family_{lb.label}.csv section 5", **e18_row(fams[lb.label], base,
                                                                                          spec.variant))
                else:
                    sel = cells[(cells["block"] == lb.block) & (cells["base"] == base)
                                & (cells["row"] == spec.admin_row)] if spec.admin_row else cells.iloc[0:0]
                    if sel.empty or not pt._fin(sel.iloc[0]["n_deploy"]):
                        missing.append(f"{lb.name} · {base} · row {spec.no} ({spec.pool}, {spec.variant}, group "
                                       f"{spec.group}): not in cells_admin.csv, written as --")
                        r.update(source="absent", **dict.fromkeys(ABL_FROM_ADMIN, NAN))
                    else:
                        line = sel.iloc[0]
                        if int(line["n_deploy"]) != lb.n_expected:
                            raise SelfCheckError(f"{lb.block} {base} {spec.admin_row}: {line['n_deploy']} deployments "
                                                 f"!= {lb.n_expected}")
                        r.update(source=f"cells_admin.csv row {spec.admin_row}",
                                 **{c: line[c] for c in ABL_FROM_ADMIN})
                rows.append(r)
            # self-check: GapCal of cells_admin (row 10) against E18_family gam_t_global_f01
            ga = next(x for x in rows if x["label"] == lb.label and x["base"] == base and x["no"] == 10)
            ge = e18_row(fams[lb.label], base, "gam_t_global_f01")
            dc = abs(_f(ga["cov_mean"]) - _f(ge["cov_mean"]))
            ds = abs(_f(ga["share_ge90"]) - _f(ge["share_ge90"]))
            checks.append(f"Table B row 10 {lb.name} · {base}: cov_mean cells_admin {_f(ga['cov_mean']):.8f}, "
                          f"E18 {_f(ge['cov_mean']):.8f}, difference {dc:.2e} (tolerance "
                          f"{TOL_COV:g}); share_ge90 {_f(ga['share_ge90']):.4f} vs share_ge_nominal "
                          f"{_f(ge['share_ge90']):.4f}, difference {ds:.4f} (tolerance {TOL_SHARE:g})")
            if not (dc <= TOL_COV and ds <= TOL_SHARE):
                raise SelfCheckError(checks[-1])
    return pd.DataFrame(rows, columns=ABL_COLUMNS), missing, checks


def _abl_line(abl: pd.DataFrame, label: str, base: str, no: int) -> pd.Series | None:
    sel = abl[(abl["label"] == label) & (abl["base"] == base) & (abl["no"] == no)]
    if sel.empty or not pt._fin(sel.iloc[0]["n_deploy"]):
        return None
    return sel.iloc[0]


def render_ablation(abl: pd.DataFrame, base: str) -> list[str]:
    """Full-width ablation table: Pool, Scale, Weights, three blocks x (Cov., <85, >=90, Ratio), name."""
    nb = len(TABLE_LABELS)
    out = [rf"\begin{{tabular}}{{@{{}}lll*{{{4 * nb}}}{{r}}l@{{}}}}", r"\toprule"]
    out.append(" & & & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{LABEL_OF[k].name} ({LABEL_OF[k].n_expected})}}"
                                      for k in TABLE_LABELS) + r" & \\")
    out.append(" ".join(rf"\cmidrule(lr){{{4 + 4 * i}-{7 + 4 * i}}}" for i in range(nb)))
    out += ["Pool & Scale & Weights or rule & " + " & ".join([r"Cov.", r"$<$85", r"$\ge$90", "Ratio"] * nb) + r" & \\",
            r"\midrule"]
    prev = None
    for spec in ABL_ROWS:
        if prev is not None and spec.pool != prev:
            out.append(r"\midrule")
        prev = spec.pool
        vals: list[str] = []
        for key in TABLE_LABELS:
            row = _abl_line(abl, key, base, spec.no)
            vals += [v3._cov(row), pt.pct0(row["below85"]) if row is not None else "--",
                     pt.pct0(row["share_ge90"]) if row is not None else "--", v3._ratio(row, spec.no == 10)]
        out.append(f"{spec.pool} & {spec.scale} & {spec.weights} & " + " & ".join(vals) + f" & {spec.name} \\\\"
                   f" % {spec.no} {spec.variant} [{spec.group}]")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def ablation_notes(abl: pd.DataFrame, base: str) -> list[str]:
    """Head comments: the unbounded-interval rule (v3) and every not-judged cell of the table."""
    hits = []
    for spec in ABL_ROWS:
        for key in TABLE_LABELS:
            row = _abl_line(abl, key, base, spec.no)
            if v3._unjudged(row):
                hits.append(f"{LABEL_OF[key].name} row {spec.no} ({spec.variant}): unbounded "
                            f"{v3._pctf(row['inf_share'])}")  # type: ignore[index]
    return [(f"% not compared on interval score: deployment mean of the share of unbounded pairs > "
             f"{100 * vo.INF_SHARE_MAX:.0f}% or no finite interval score (Ratio --, Cov. not bold)"),
            f"% not judged: {'; '.join(hits) if hits else 'none'}",
            (r"% Ratio = interval-score ratio to \GapCal{} (geometric mean over deployments); $^{\circ}$: 95% interval "
            r"contains 1; row 11 ($^{\S}$) computed afterwards on the local machine (E18_family section 5)")]


# ----------------------------------------------------------------------------- markdown tables


def parse_md_table(text: str, heading: str, first_cell: str | None = None) -> list[list[str]]:
    """Body rows of the first markdown table after the line starting with heading (cells stripped).

    Args:
        text: Markdown text.
        heading: Start of the heading line ("## 2. ...").
        first_cell: If given, the table whose header's first cell equals it (the first such table after the heading).

    Returns:
        The body rows (header and separator dropped); [] if not found.
    """
    lines = text.splitlines()
    try:
        i = next(k for k, ln in enumerate(lines) if ln.startswith(heading))
    except StopIteration:
        return []
    while i < len(lines):
        while i < len(lines) and not lines[i].startswith("|"):
            i += 1
        if i >= len(lines):
            return []
        head = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        j = i + 2
        body: list[list[str]] = []
        while j < len(lines) and lines[j].startswith("|"):
            body.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
            j += 1
        if first_cell is None or (head and head[0] == first_cell):
            return body
        i = j
    return []


# ----------------------------------------------------------------------------- table C: pool index

POOLS = (("loo", "Single sensors"), ("geo", "Geometric masks"), ("fam", "Regions"))


def pool_index_frame(pidx: pd.DataFrame, base: str = "krg") -> pd.DataFrame:
    """Per label and pool: mean over deployments of the deployment mean index, t 95% interval, deployments."""
    rows = []
    for lb in LABELS:
        sub = pidx[(pidx["label"].astype(str) == lb.pool_label) & (pidx["dataset"] == lb.dataset)
                   & (pidx["base"] == base)]
        for pool, _ in POOLS:
            iv = er.t_interval(pd.to_numeric(sub[f"{pool}_mean"], errors="coerce").to_numpy(dtype=float))
            rows.append({"label": lb.label, "name": lb.name, "base": base, "pool": pool, "n_deploy": iv.n,
                         "mean": iv.mean, "lo": iv.lo, "hi": iv.hi})
    return pd.DataFrame(rows)


def _ci3(mean: float, lo: float, hi: float) -> str:
    return f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def check_pool_index(pf: pd.DataFrame, md_text: str) -> list[str]:
    """The 18 KRG cells against section 2 of E18_pool_index.md (three decimals, mean and interval).

    Raises:
        SelfCheckError: A cell differs or is not found.
    """
    body = parse_md_table(md_text, "## 2.")
    md = {(r[0], r[1], r[2]): r for r in body}
    n_ok = 0
    for lb in LABELS:
        r = md.get((lb.pool_label, lb.dataset, "krg"))
        if r is None:
            raise SelfCheckError(f"pool index md: no row {lb.pool_label} {lb.dataset} krg")
        if int(r[3]) != lb.n_expected:
            raise SelfCheckError(f"pool index md {lb.name}: {r[3]} deployments != {lb.n_expected}")
        for k, (pool, _) in enumerate(POOLS):
            c = pf[(pf["label"] == lb.label) & (pf["pool"] == pool)].iloc[0]
            mine = _ci3(float(c["mean"]), float(c["lo"]), float(c["hi"]))
            theirs = r[4 + 5 * k]
            if mine != theirs or int(c["n_deploy"]) != lb.n_expected:
                raise SelfCheckError(f"pool index {lb.name} {pool}: {mine} (n {c['n_deploy']}) vs md {theirs}")
            n_ok += 1
    return [f"Table C: the means and 95% intervals (three decimals) of {n_ok} cells are identical one by one to section 2 of evidence/E18_pool_index.md"]


def render_poolindex(pf: pd.DataFrame) -> list[str]:
    """Single-column pool-index table: six network-years x three pools, mean [95% CI] (two decimals, signed)."""
    out = [r"\begin{tabular}{@{}l" + "r" * len(POOLS) + "@{}}", r"\toprule",
           "Network & " + " & ".join(name for _, name in POOLS) + r" \\", r"\midrule"]
    for i, lb in enumerate(LABELS):
        if lb.new and not LABELS[i - 1].new:
            out.append(rf"\cmidrule(lr){{1-{1 + len(POOLS)}}}")
        vals = []
        for pool, _ in POOLS:
            c = pf[(pf["label"] == lb.label) & (pf["pool"] == pool)].iloc[0]
            vals.append(f"{sgn(c['mean'], 2, 1.0)} [{sgn(c['lo'], 2, 1.0)}, {sgn(c['hi'], 2, 1.0)}]")
        out.append(f"{lb.name}{AST if lb.new else ''} & " + " & ".join(vals) + rf" \\ % {lb.label} n={lb.n_expected}")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


# ----------------------------------------------------------------------------- table F: selection

LB_TEXT = {"f01": "none", "o25": r"25\%", "o50": r"50\%", "o75": r"75\%"}
CAL_TEXT = {"global": "pooled", "match": "matched"}
POOL_TEXT = {"fam": "regions", "geo": "geometric masks"}
SEL_NETS = ("aqi437", "aqs_pm25", "aurn_pm25")
SEL_SOURCE = {"fam": "fam", "geo": "admin"}


def selection_frame(sel: pd.DataFrame) -> pd.DataFrame:
    """The 16 candidates from E17_dev_selection.csv, in selection order.

    Columns: order, entry, variant, pool, lb, cal, min_admin, min_synth, ratio_<net>, ratio_mean, cond_a/b/c, qualified,
    n_admin (admin cells), n_synth (synthetic cells).
    """
    cand = sel[sel["kind"] == "candidate"]
    rows = []
    for entry, g in cand.groupby("entry", sort=False):
        rule = g[g["source"] == "rule"].set_index("metric")["value"]
        pool, lb, cal = str(entry).split("-")
        src = SEL_SOURCE[pool]  # the csv names the geometric pool's administrative runs "admin"
        admin = g[(g["source"] == src) & (g["metric"] == "cov_mean")]["value"].astype(float)
        synth = g[(g["source"] == "synth") & (g["metric"] == "cov_mean")]["value"].astype(float)
        ratio = g[(g["source"] == f"{src} ÷ sw")]
        r: dict[str, object] = {"order": int(float(rule["order"])), "entry": entry, "variant": g["variant"].iloc[0],
                                "pool": pool, "lb": lb, "cal": cal, "min_admin": float(admin.min()),
                                "min_admin_rule": float(rule["min_admin_cov"]), "min_synth": float(synth.min()),
                                "n_admin": int(admin.size), "n_synth": int(synth.size)}
        for net in SEL_NETS:
            v = ratio[(ratio["dataset"] == net) & (ratio["metric"] == "ratio_gm")]["value"].astype(float)
            r[f"ratio_{net}"] = float(v.iloc[0]) if len(v) == 1 else NAN
        v = ratio[ratio["metric"] == "ratio_eq_gm"]["value"].astype(float)
        r["ratio_mean"] = float(v.iloc[0]) if len(v) == 1 else NAN
        for c in ("cond_a", "cond_b", "cond_c", "cond_g", "qualified"):
            r[c] = _f(rule.get(c, NAN))
        rows.append(r)
    return pd.DataFrame(rows).sort_values("order").reset_index(drop=True)


def check_selection(sf: pd.DataFrame, sel: pd.DataFrame, md_text: str) -> list[str]:
    """16 rows, 10 admissible, the first fam-f01-global and admissible and chosen; every value equals the md table.

    Raises:
        SelfCheckError: On any difference.
    """
    if len(sf) != 16 or int((sf["qualified"] == 1).sum()) != 10:
        raise SelfCheckError(f"selection: {len(sf)} rows, {int((sf['qualified'] == 1).sum())} admissible (16, 10)")
    first = sf.iloc[0]
    chosen = sel[(sel["entry"] == "selection") & (sel["metric"] == "chosen")]["value"].astype(str).tolist()
    if first["entry"] != "fam-f01-global" or first["qualified"] != 1 or chosen != ["fam-f01-global"]:
        raise SelfCheckError(f"selection: first row {first['entry']} qualified {first['qualified']}, chosen {chosen}")
    if (sf["n_admin"] != 6).any() or (sf["n_synth"] != 16).any():
        raise SelfCheckError("selection: a candidate without 6 administrative or 16 synthetic cells")
    if (abs(sf["min_admin"] - sf["min_admin_rule"]) > 1e-15).any():
        raise SelfCheckError("selection: min of the six administrative cells != min_admin_cov")
    body = parse_md_table(md_text, "## 16 candidates")
    if len(body) != 16:
        raise SelfCheckError(f"selection md: {len(body)} candidate rows")
    yes = {"pass": 1.0, "**fail**": 0.0}
    for r, (_, c) in zip(body, sf.iterrows(), strict=True):
        mine = [str(c["order"]), f"`{c['entry']}`", f"`{c['variant']}`", SEL_SOURCE[c["pool"]],
                f"{100 * c['min_admin']:.1f}", f"{100 * c['min_synth']:.1f}",
                *(f"{c[f'ratio_{n}']:.3f}" for n in SEL_NETS), f"{c['ratio_mean']:.3f}"]
        theirs = [r[0], r[1], r[2], r[3], r[4], r[5], r[6].split(" ")[0], r[7].split(" ")[0], r[8].split(" ")[0], r[9]]
        conds = [yes.get(r[10]), yes.get(r[11]), yes.get(r[12])]
        q = {"**yes**": 1.0, "no": 0.0}.get(r[14])
        if mine != theirs or conds != [c["cond_a"], c["cond_b"], c["cond_c"]] or q != c["qualified"]:
            raise SelfCheckError(f"selection md row {r[0]}: csv {mine} {[c['cond_a'], c['cond_b'], c['cond_c']]} "
                                 f"{c['qualified']} vs md {theirs} {conds} {q}")
    return [("Table F: 16 rows, 10 qualified, the first row fam-f01-global "
            "qualified and M*; the order, candidate, variant, pool, the two "
            "lowest coverages, the three network ratios and the three-network "
            "equal weight, (a)(b)(c) and qualified derived from the csv equal the "
            "md table cell by cell (the lowest of the 6 administrative cells in "
            "the csv equals min_admin_cov)")]


def render_selection(sf: pd.DataFrame) -> list[str]:
    """Full-width table of the 16 development candidates in selection order; the chosen one in bold."""
    out = [r"\begin{tabular}{@{}lllrrrrrrcccl@{}}", r"\toprule",
           r" & & & \multicolumn{2}{c}{Min. cov.} & \multicolumn{4}{c}{Ratio to SW} & & & & \\",
           r"\cmidrule(lr){4-5} \cmidrule(lr){6-9}",
           (r"Pool & Lower bound & Calibration & Regions & Synthetic & AQI-437 & AQS & AURN & Mean & (a) & (b) & (c)"
           r" & Admissible \\"), r"\midrule"]
    mark = {1.0: r"\checkmark", 0.0: r"$\times$"}
    for i, c in sf.iterrows():
        cells = [POOL_TEXT[c["pool"]], LB_TEXT[c["lb"]], CAL_TEXT[c["cal"]], f"{100 * c['min_admin']:.1f}",
                 f"{100 * c['min_synth']:.1f}", *(f"{c[f'ratio_{n}']:.3f}" for n in SEL_NETS),
                 f"{c['ratio_mean']:.3f}", *(mark[float(c[k])] for k in ("cond_a", "cond_b", "cond_c")),
                 "yes" if c["qualified"] == 1 else "no"]
        if i == 0:
            cells = [rf"\textbf{{{x}}}" for x in cells]
        out.append(" & ".join(cells) + rf" \\ % {c['order']} {c['entry']} ({c['variant']})")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def file_sha256(path: Path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_sha(frozen: dict[str, Any], name: str) -> str | None:
    """sha256 recorded in E17_frozen.json for a path ending in name (searched recursively)."""
    hits: list[str] = []

    def walk(o: object) -> None:
        if isinstance(o, dict):
            p = o.get("path")
            if isinstance(p, str) and p.endswith(name) and isinstance(o.get("sha256"), str):
                hits.append(o["sha256"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(frozen)
    return hits[0] if hits else None


# ----------------------------------------------------------------------------- table D: nominal 95%

SYN_NETS = ("aqi36", "aqi437", "aqs_pm25", "aurn_pm25", "nrel_al")
SYN_SCHEMES = ("cluster", "isolated")
ADMIN_NETS = (("aqi437", "AQI-437", 40), ("aqs_pm25", "AQS", 44), ("aurn_pm25", "AURN", 12))
SYN_VARIANTS = ("gam_t_global", "loo_global_sc", "loo_t_sc")
CHECK_METHODS = (("e11", "loo_global_sc"), ("heavy", "sw_snap_global"))


@dataclass(frozen=True)
class AlphaRow:
    """A row of table D: synthetic (source, method) and administrative variant (None: not run there)."""

    key: str
    label: str
    synth: tuple[str, str] | None
    admin: str | None


ALPHA_ROWS: tuple[AlphaRow, ...] = (
    AlphaRow("splitcp", "Split CP", ("e11", "loo_global_sc"), "loo_global_sc"),
    AlphaRow("loo_t_sc", "Split CP, learned scale", ("e11", "loo_t_sc"), None),
    AlphaRow("sw", "SW", ("heavy", "sw_snap_global"), None),
    AlphaRow("hcp", "HCP-R" + DAG, None, "hcp_jk"),
    AlphaRow("gw", r"\GapCal{}-RW", None, "gam_t_global_f01_gw"),
    AlphaRow("gapcal", r"\GapCal{}", ("e11", "gam_t_global"), "gam_t_global_f01"),
)
ALPHA_COLUMNS = ["part", "dataset", "scheme", "base", "row", "source", "variant", "n_deploy", "cov_mean", "cov_lo",
                 "cov_hi", "nominal", "low_share", "width_mean", "inf_share", "is_mean", "judged"]


def _method_in(cell: pd.DataFrame, source: str, method: str, base: str) -> vo.Method | None:
    """The abs-score method of a cell (own centre gp for the heavy group, predictor = base for ours)."""
    pred = vo.SNAP_PREDICTOR if source == "heavy" else base
    m = vo.Method(source, method, "abs", pred)
    return m if len(vo.rows_of(cell, m)) else None


def _summary_row(s: ar.AlphaSummary, part: str, cell: tuple[str, str, str], key: str) -> dict[str, object]:
    judged = bool(s.n >= 1 and math.isfinite(s.isc) and not s.inf > vo.INF_SHARE_MAX)
    return {"part": part, "dataset": cell[0], "scheme": cell[1], "base": cell[2], "row": key,
            "source": s.method.source, "variant": s.method.method, "n_deploy": s.n, "cov_mean": s.cov.mean,
            "cov_lo": s.cov.lo, "cov_hi": s.cov.hi, "nominal": float(s.nominal), "low_share": s.low,
            "width_mean": s.width, "inf_share": s.inf, "is_mean": s.isc, "judged": judged}


def check_alpha_md(frame: pd.DataFrame, md_text: str) -> list[str]:
    """Reproduce every md row of loo_global_sc and sw_snap_global in E13_alpha_results.md (string by string).

    Raises:
        SelfCheckError: A row differs or a cell of the frame has no md row.
    """
    n = 0
    for cell in vo._cells(frame):
        sub = vo._cell_frame(frame, *cell)
        head = f"## {e10._cell(cell[0], cell[1])} · {e10.BASE_NAMES.get(cell[2], cell[2])}"
        body = parse_md_table(md_text, head)
        md = {r[0]: r for r in body}
        for source, method in CHECK_METHODS:
            m = _method_in(sub, source, method, cell[2])
            if m is None:
                continue
            s = ar.summarize(vo.rows_of(sub, m), m, ALPHA05)
            mine = [m.label(), ar._kind_label(m), str(s.n), e10._pct(s.cov.mean), e10._ci(s.cov),
                    "yes" if s.nominal else ("too few deployments" if s.cov.n < 2 else "no"), e10._pct(s.low), e10._g(s.width),
                    e10._pct(s.inf), e10._g(s.isc)]
            theirs = md.get(m.label())
            if theirs != mine:
                raise SelfCheckError(f"E13_alpha_results.md {head} {m.label()}: mine {mine} vs md {theirs}")
            n += 1
    if n == 0:
        raise SelfCheckError("E13_alpha_results.md: nothing compared")
    return [(f"Table D: the {n} rows (cell × predictor) of loo_global_sc, sw_snap_global in E13_alpha_results.md are reproduced character for "
            f"character by the reading of this script (deployments, coverage, interval, nominal, low coverage, width, unbounded, interval score)")]


def alpha_synth(ours: Sequence[Path], heavy: Sequence[Path], md_text: str) -> tuple[pd.DataFrame, list[str]]:
    """Synthetic part of table D (both bases) and the reproduction-check lines; modules patched only meanwhile."""
    if not math.isclose(e11.NOMINAL_MEAN, NOM_MEAN) or not math.isclose(e11.NOMINAL_UPPER, NOM_UPPER):
        raise SelfCheckError("e11_dev nominal constants are not those of alpha = 0.1 before table D")
    patch = e13a.apply_alpha(ALPHA05)
    try:
        frame = ar.build_frame(list(ours), [], list(heavy), "report", SYN_VARIANTS)
        checks = check_alpha_md(frame, md_text)
        rows: list[dict[str, object]] = []
        for ds in SYN_NETS:
            for scheme in SYN_SCHEMES:
                for base in e11.BASES:
                    cell = (ds, scheme, base)
                    sub = vo._cell_frame(frame, *cell)
                    for spec in ALPHA_ROWS:
                        if spec.synth is None:
                            continue
                        m = _method_in(sub, spec.synth[0], spec.synth[1], base)
                        if m is None:
                            rows.append({"part": "synthetic", "dataset": ds, "scheme": scheme, "base": base,
                                         "row": spec.key, "source": spec.synth[0], "variant": spec.synth[1],
                                         "n_deploy": 0})
                            continue
                        rows.append(_summary_row(ar.summarize(vo.rows_of(sub, m), m, ALPHA05), "synthetic", cell,
                                                 spec.key))
    finally:
        patch.restore()
    if not math.isclose(e11.NOMINAL_MEAN, NOM_MEAN):
        raise SelfCheckError("e11_dev was not restored after table D")
    return pd.DataFrame(rows, columns=ALPHA_COLUMNS), checks


def alpha_admin(dev05: pd.DataFrame) -> pd.DataFrame:
    """Administrative part of table D from E17_dev_alpha05.csv (source cell)."""
    c = dev05[dev05["source"] == "cell"]
    rows = []
    for ds, _, _ in ADMIN_NETS:
        for base in e11.BASES:
            for spec in ALPHA_ROWS:
                if spec.admin is None:
                    continue
                g = c[(c["variant"] == spec.admin) & (c["dataset"] == ds) & (c["base"] == base)]
                v = g.set_index("metric")["value"].astype(float) if len(g) else pd.Series(dtype=float)
                inf, isc = v.get("inf_share", NAN), v.get("is_mean", NAN)
                rows.append({"part": "admin", "dataset": ds, "scheme": "cluster", "base": base, "row": spec.key,
                             "source": "E17_dev_alpha05", "variant": spec.admin, "n_deploy": v.get("n_deploy", 0),
                             "cov_mean": v.get("cov_mean", NAN), "cov_lo": v.get("cov_lo", NAN),
                             "cov_hi": v.get("cov_hi", NAN), "nominal": v.get("nominal", NAN),
                             "low_share": v.get("low_share", NAN), "width_mean": v.get("width_mean", NAN),
                             "inf_share": inf, "is_mean": isc,
                             "judged": bool(math.isfinite(isc) and math.isfinite(inf) and not inf > vo.INF_SHARE_MAX)})
    return pd.DataFrame(rows, columns=ALPHA_COLUMNS)


def _alpha_cell(a: pd.DataFrame, part: str, ds: str, scheme: str, base: str, key: str) -> pd.Series | None:
    sel = a[(a["part"] == part) & (a["dataset"] == ds) & (a["scheme"] == scheme) & (a["base"] == base)
            & (a["row"] == key)]
    if sel.empty or not (_f(sel.iloc[0]["n_deploy"]) >= 1):
        return None
    return sel.iloc[0]


def alpha_cov(row: pd.Series | None) -> str:
    """Coverage %, bold when nominal; empty when not run; -- when not judged (unbounded share > 5%) or not finite.

    Not run and unbounded were both written -- until 2026-11-13; the two cases are now told apart.
    """
    if row is None:
        return ""
    if not bool(row["judged"]) or not pt._fin(row["cov_mean"]):
        return "--"
    s = f"{100.0 * float(row['cov_mean']):.1f}"
    return rf"\textbf{{{s}}}" if float(row["nominal"]) == 1.0 else s


def render_alpha(a: pd.DataFrame, base: str) -> list[str]:
    """Full-width table D: methods x (five networks x {cluster, isolated} + three administrative blocks), Cov."""
    ns, na = 2 * len(SYN_NETS), len(ADMIN_NETS)
    out = [rf"\begin{{tabular}}{{@{{}}l*{{{ns + na}}}{{r}}@{{}}}}", r"\toprule",
           rf" & \multicolumn{{{ns}}}{{c}}{{Synthetic gaps}} & \multicolumn{{{na}}}{{c}}{{Regions held out}} \\",
           rf"\cmidrule(lr){{2-{1 + ns}}} \cmidrule(lr){{{2 + ns}-{1 + ns + na}}}",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{pt.DS_NAMES[d]}}}" for d in SYN_NETS) + " & "
           + " & ".join(name for _, name, _ in ADMIN_NETS) + r" \\",
           " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(SYN_NETS)))
           + rf" \cmidrule(lr){{{2 + ns}-{1 + ns + na}}}",
           "Method & " + " & ".join(["Clust.", "Isol."] * len(SYN_NETS)) + " & "
           + " & ".join(f"({n})" for _, _, n in ADMIN_NETS) + r" \\", r"\midrule"]
    for spec in ALPHA_ROWS:
        vals = [alpha_cov(_alpha_cell(a, "synthetic", d, s, base, spec.key)) for d in SYN_NETS for s in SYN_SCHEMES]
        vals += [alpha_cov(_alpha_cell(a, "admin", d, "cluster", base, spec.key)) for d, _, _ in ADMIN_NETS]
        out.append(f"{spec.label} & " + " & ".join(vals) + rf" \\ % synthetic {spec.synth}, regions {spec.admin}")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def alpha_notes(a: pd.DataFrame, base: str) -> list[str]:
    """Head comments of table D: rule, cells written -- because not judged, cells without a run."""
    unj, absent = [], []
    for spec in ALPHA_ROWS:
        for part, cells in (("synthetic", [(d, s) for d in SYN_NETS for s in SYN_SCHEMES]),
                            ("admin", [(d, "cluster") for d, _, _ in ADMIN_NETS])):
            for d, s in cells:
                r = _alpha_cell(a, part, d, s, base, spec.key)
                where = f"{spec.key} {pt.DS_NAMES[d]} {s if part == 'synthetic' else 'regions'}"
                if r is None:
                    if (part == "synthetic" and spec.synth) or (part == "admin" and spec.admin):
                        absent.append(where)
                elif not bool(r["judged"]):
                    unj.append(f"{where} (cov {v3._pctf(r['cov_mean'])}, unbounded {v3._pctf(r['inf_share'])})")
    return [(r"% nominal 95%: bold = mean >= 94% and t 95% upper >= 95%; empty = not run; -- = deployment-mean "
            f"unbounded share > {100 * vo.INF_SHARE_MAX:.0f}% / no finite interval score"),
            f"% written -- (not judged): {'; '.join(unj) if unj else 'none'}",
            f"% expected but absent: {'; '.join(absent) if absent else 'none'}"]


# ----------------------------------------------------------------------------- table E: timing

POOL_STAGES = rq6.GAPCAL_STAGES["pool"]
RQ6_SCALE = rq6.GAPCAL_STAGES["scale"]  # sec_features, sec_model, sec_gbm (gam_nt_global's scale)
TIMING_SOURCES: tuple[tuple[str, str, str, bool], ...] = (
    # (run directory, family, driver prefix, restrict to paper_tables.SUBSET)
    ("runs/e17_conf/y2024/e17fam", "regions", "e17", False),
    ("runs/e17_conf/aurn2024/e17fam", "regions", "e17", False),
    ("runs/e17_dev/fam", "regions", "e17", False),
    ("runs/e17_conf/y2024/ours", "geometric", "e12", False),
    ("runs/e12_ours", "geometric", "e12", True),
)
TIMING_COLUMNS = ["source", "family", "dataset", "kind", "n_deploy", "gapcal_t_median_min", "gapcal_t_mean_min",
                  "pool_median_sec", "features_median_sec", "gbm_raw_median_sec", "variants_median_sec",
                  "rq6_median_min", "rq6_mean_min", "run_total_median_min", "platforms", "threads"]


def stage_minutes(d: pd.DataFrame, drv: str) -> pd.DataFrame:
    """Per-deployment stage sums (seconds; gapcal_t and rq6 in minutes). KeyError when a stage column is missing."""
    def s(cols: Sequence[str]) -> np.ndarray:
        return np.sum([pd.to_numeric(d[c], errors="raise").to_numpy(dtype=float) for c in cols], axis=0)
    out = d[["dataset", "scheme", "deploy"]].copy()
    out["pool"] = s(POOL_STAGES)
    out["features"] = s(("sec_features",))
    out["gbm_raw"] = s((f"sec_{drv}_gbm_raw",))
    out["variants"] = s((f"sec_{drv}_variants",))
    out["gapcal_t_min"] = (out["pool"] + out["features"] + out["gbm_raw"] + out["variants"]) / 60.0
    out["rq6_min"] = (out["pool"] + s(RQ6_SCALE) + out["variants"]) / 60.0
    out["run_total_min"] = s(("sec_total", f"sec_{drv}_total")) / 60.0
    return out


def _platform(dirs: Sequence[Path]) -> tuple[str, str]:
    plats, threads = set(), set()
    for d in dirs:
        p = d / "config.json"
        if not p.is_file():
            continue
        env = json.loads(p.read_text(encoding="utf-8")).get("environment", {})
        plats.add(str(env.get("platform", "?")))
        threads.add(str(env.get("thread_pools", "?")))
    return "; ".join(sorted(plats)), "; ".join(sorted(threads))


def timing_frame(root: Path, sources: Sequence[tuple[str, str, str, bool]] = TIMING_SOURCES
                 ) -> tuple[pd.DataFrame, list[str]]:
    """timing_v3.csv rows (source x dataset x kind) and log lines; a missing source directory is a problem line."""
    rows: list[dict[str, object]] = []
    log: list[str] = []
    for rel, fam, drv, subset in sources:
        base = root / rel
        dirs = sorted(p.parent for p in base.glob("*/deploy.csv"))
        if not dirs:
            log.append(f"!!! {rel}: no deploy.csv")
            continue
        d = pd.concat([pd.read_csv(p / "deploy.csv") for p in dirs], ignore_index=True)
        n_all = len(d)
        d = d.drop_duplicates(["dataset", "scheme", "deploy"], keep="last")
        if subset:
            d = d[pt.in_subset(d["dataset"], d["deploy"])]
        st = stage_minutes(d, drv)
        st["kind"] = np.where(st["deploy"] >= 1000, "admin", "synthetic")
        plat, thr = _platform(dirs)
        log.append(f"{rel}: {len(dirs)} block directories, deploy.csv rows {n_all}, after deduplication{', restricted to SUBSET' if subset else ''} {len(d)}")
        for (ds, kind), g in st.groupby(["dataset", "kind"], sort=True):
            rows.append({"source": rel, "family": fam, "dataset": ds, "kind": kind, "n_deploy": len(g),
                         "gapcal_t_median_min": float(g["gapcal_t_min"].median()),
                         "gapcal_t_mean_min": float(g["gapcal_t_min"].mean()),
                         "pool_median_sec": float(g["pool"].median()),
                         "features_median_sec": float(g["features"].median()),
                         "gbm_raw_median_sec": float(g["gbm_raw"].median()),
                         "variants_median_sec": float(g["variants"].median()),
                         "rq6_median_min": float(g["rq6_min"].median()), "rq6_mean_min": float(g["rq6_min"].mean()),
                         "run_total_median_min": float(g["run_total_min"].median()), "platforms": plat,
                         "threads": thr})
    return pd.DataFrame(rows, columns=TIMING_COLUMNS), log


TIMING_TEXT = [
    "- gapcal_t (the reading of GapCal = gam_t_global / gam_t_global_f01) = pool (pool stages of rq6: "
    + " + ".join(POOL_STAGES) + ") + sec_features (target and pseudo-unit features) + sec_<drv>_gbm_raw (time "
    "factor on raw scores, e12_ours.fit_scale, both predictors together) + "
    "sec_<drv>_variants (half-widths and evaluation of all variants of this driver: "
    "upper bound). <drv> = e12 (geometric pool, e12_ours.py) or e17 (administrative "
    "pool, e17_dev.py).",
    "- rq6 (convention of the cost table of code/paper_tables_rq6.py at the time, copied; then GapCal was gam_nt_global) = pool + "
    + " + ".join(RQ6_SCALE) + " + sec_<drv>_variants. sec_model, sec_gbm are the location model and the "
    "time factor of gam_nt_global / t_gbm, not used by gam_t_global; rq6 lists "
    "sec_e12_gbm_raw as not counted, yet it is exactly the time factor of "
    "gam_t_global.",
    ("- Neither convention includes predictor training and target prediction "
    "(sec_prep_fit, sec_prep_targets), nor sec_prep_dominance, sec_match, sec_level, "
    "sec_variants (the E11 variants of run_deployment), the leave-one-out pool "
    "(sec_<drv>_loo_*), sec_e12_gbm_loo."),
    ("- One deployment = both predictors (KRG, LR) computed "
    "together; there are no seconds for a single predictor. One "
    "run of the geometric pool computes 23 variants, of the "
    "administrative pool 20, and sec_<drv>_variants is the total "
    "over all variants, so the time of a single GapCal can only "
    "be given as an upper bound."),
    ("- runs/e12_ours is limited to paper_tables.SUBSET (the deployment "
    "range of the rq6 cost table, three hold-outs together); the other "
    "directories take all deployments. kind: deploy ≥ 1000 is an "
    "administrative deployment, the others are synthetic-gap deployments."),
]


# ----------------------------------------------------------------------------- numbers_v3b.md


def _pc(x: object, nd: int = 1) -> str:
    v = _f(x)
    return f"{100 * v:.{nd}f}" if math.isfinite(v) else "--"


def _covci(r: pd.Series | dict[str, Any] | None) -> str:
    if r is None or not math.isfinite(_f(r["cov_mean"])):
        return "--"
    nom = " (nominal)" if _f(r["nominal"]) == 1.0 and not v3._unjudged(r) else ""
    return f"{_pc(r['cov_mean'])} [{_pc(r['cov_lo'])}, {_pc(r['cov_hi'])}]{nom}"


def _ratci(r: pd.Series | dict[str, Any] | None, is_ref: bool = False) -> str:
    if r is None:
        return "--"
    if is_ref:
        return "1 (reference)"
    if v3._unjudged(r):
        return "-- (not judged)"
    g, lo, hi = _f(r["ratio_gm"]), _f(r["ratio_lo"]), _f(r["ratio_hi"])
    if not math.isfinite(g):
        return "--"
    return f"{g:.3f} [{lo:.3f}, {hi:.3f}]" + (", contains 1" if lo <= 1.0 <= hi else "")


def _abl(abl: pd.DataFrame, label: str, base: str, no: int) -> pd.Series | None:
    return _abl_line(abl, label, base, no)


def numbers_md(acc: pd.DataFrame, abl: pd.DataFrame, fams: dict[str, pd.DataFrame], pf: pd.DataFrame,
               alpha: pd.DataFrame, timing: pd.DataFrame, sf: pd.DataFrame, command: str, stamp: str) -> str:
    """The numbers the text quotes, with table, cell and source."""
    L: list[str] = [f"# List of the numbers of the third-version paper tables (continued) ({stamp})", "", f"Command: `{command}`", "",
                    ("Convention as in `plan/tables_v3b_spec.md`; coverage = mean over "
                    "deployments of the deployment-level pooled coverage [t 95% CI]; ratio = "
                    "geometric mean of the per-deployment interval-score ratios (÷ GapCal) "
                    "[t 95% CI]; <85, ≥90 = share of deployments with coverage below 85%, "
                    "reaching 90%."), ""]
    L += ["## 1. Table A: accounting A = ℓ̄ − ε̄ + ω (percentage points; accounting.csv has seven names, not rounded)", "",
          "| network | predictor | rule | ℓ̄ | ε̄ | ω | A |", "|---|---|---|---|---|---|---|"]
    for lb in LABELS:
        for base in e11.BASES:
            for name, label in ID_ROWS:
                r = acc[(acc["label"] == lb.label) & (acc["base"] == base) & (acc["name"] == name)].iloc[0]
                L.append(f"| {lb.name} | {base} | {name} | {100 * r['l_bar']:.2f} | {100 * r['eps_bar']:+.2f} | "
                         f"{100 * r['omega']:+.2f} | {100 * r['A']:.2f} |")
    L += ["", "## 2. Table B: four quantities of each row in the six blocks (the table uses the three blocks AQI-437, AQS 2024, AURN 2024)", ""]
    for base in e11.BASES:
        L += [f"### {base}", "", "| row | variant | block | Cov. | <85 | ≥90 | Ratio |", "|---|---|---|---|---|---|---|"]
        for spec in ABL_ROWS:
            for lb in LABELS:
                r = _abl(abl, lb.label, base, spec.no)
                L.append(f"| {spec.no} | `{spec.variant}` [{spec.group}] | {lb.name} | {_covci(r)} | "
                         f"{pt.pct0(r['below85']) if r is not None else '--'} | "
                         f"{pt.pct0(r['share_ge90']) if r is not None else '--'} | {_ratci(r, spec.no == 10)} |")
        L.append("")
    L += ["## 3. Contrasts of Table B (KRG; source: ablation.csv, rows 1–10 from cells_admin.csv, row 11 from section 5 of E18_family)",
          ""]

    def pair_table(title: str, a: int, b: int, cols: Sequence[str]) -> None:
        nonlocal L
        L += [f"### {title}", "", "| block | " + " | ".join(f"row {a} {c}" for c in cols) + " | "
              + " | ".join(f"row {b} {c}" for c in cols) + " |", "|---" * (1 + 2 * len(cols)) + "|"]
        for lb in LABELS:
            vals = []
            for no in (a, b):
                r = _abl(abl, lb.label, "krg", no)
                for c in cols:
                    vals.append({"Cov.": _covci(r), "<85": pt.pct0(r["below85"]) if r is not None else "--",
                                 "≥90": pt.pct0(r["share_ge90"]) if r is not None else "--",
                                 "Ratio": _ratci(r, no == 10)}[c])
            L.append(f"| {lb.name} | " + " | ".join(vals) + " |")
        L.append("")

    pair_table("Contrast 1: same scale, pool changed (row 2 leave-one-out pool vs row 10 administrative pool)", 2, 10, ("Cov.", "<85", "Ratio"))
    for a, b, t in ((6, 8, "Contrast 2a: administrative pool, administrative weights, with and without scale (row 6 vs row 8)"),
                    (7, 10, "Contrast 2b: administrative pool, sensor weights, with and without scale (row 7 vs row 10)")):
        L += [f"### {t}", "", ("When both rows are paired on all deployments of the block "
               "(ratio_n = deployments), ratio of the geometric means of the two "
               "rows = geometric mean of row a ÷ row b deployment by deployment; "
               "point estimate only, no interval; otherwise written --."), "",
              f"| block | row {a} ÷ GapCal | row {b} ÷ GapCal | row {a} ÷ row {b} (point estimate) |", "|---|---|---|---|"]
        for lb in LABELS:
            ra, rb = _abl(abl, lb.label, "krg", a), _abl(abl, lb.label, "krg", b)
            q = NAN
            if ra is not None and rb is not None and not v3._unjudged(ra) and not v3._unjudged(rb):
                n_b = _f(rb["n_deploy"]) if b == 10 else _f(rb["ratio_n"])  # the reference pairs every deployment
                if _f(ra["ratio_n"]) == n_b == lb.n_expected:  # both paired on every deployment of the block
                    q = _f(ra["ratio_gm"]) / (1.0 if b == 10 else _f(rb["ratio_gm"]))
            qs = f"{q:.3f}" if math.isfinite(q) else "--"
            L.append(f"| {lb.name} | {_ratci(ra)} | {_ratci(rb, b == 10)} | {qs} |")
        L.append("")
    pair_table("Contrast 3: geometric pool vs administrative pool, both with scale (row 4 vs row 10)", 4, 10, ("Cov.", "<85", "≥90", "Ratio"))
    pair_table("Contrast 4: location factor (row 9 vs row 10)", 9, 10, ("Cov.", "Ratio"))
    pair_table("Contrast 5: weights (row 8 vs row 10)", 8, 10, ("≥90", "Ratio"))
    L += ["### Contrast 6: per region (row 11 fam_pac_t and fam_pac without scale; section 5 of E18_family; deficit = max(0, 0.9 − G_k(r)))",
          "", "| block | predictor | variant | ≥90 % | Ratio ÷ GapCal | deficit max | p99 | mean |", "|---|---|---|---|---|---|---|---|"]
    for lb in LABELS:
        for base in e11.BASES:
            for name in ("fam_pac_t", "fam_pac"):
                r = e18_row(fams[lb.label], base, name)
                sh = [fam_value(fams[lb.label], 5, base, "shortfall", name, s) for s in ("max", "p99", "mean")]
                L.append(f"| {lb.name} | {base} | `{name}` | {_pc(r['share_ge90'])} | {_ratci(r)} | "
                         + " | ".join(f"{x:.4f}" for x in sh) + " |")
    L += ["", "## 4. Table C: pool indices (KRG; mean over deployments of the per-deployment mean indices [t 95% CI])", "",
          "| network | deployment | " + " | ".join(n for _, n in POOLS) + " |", "|---|---|---|---|---|"]
    for lb in LABELS:
        cs = [pf[(pf["label"] == lb.label) & (pf["pool"] == p)].iloc[0] for p, _ in POOLS]
        L.append(f"| {lb.name} | {lb.n_expected} | " + " | ".join(_ci3(c["mean"], c["lo"], c["hi"]) for c in cs) + " |")
    L += ["", "## 5. Table D: nominal 95% (nominal = mean ≥ 94% and upper end ≥ 95%)", ""]
    for base in e11.BASES:
        for key, name in (("gapcal", "GapCal (synthetic gam_t_global, administrative gam_t_global_f01)"),
                          ("splitcp", "Split CP (loo_global_sc)")):
            syn = [_alpha_cell(alpha, "synthetic", d, s, base, key) for d in SYN_NETS for s in SYN_SCHEMES]
            adm = [_alpha_cell(alpha, "admin", d, "cluster", base, key) for d, _, _ in ADMIN_NETS]
            nom = lambda rs: sum(1 for r in rs if r is not None and bool(r["judged"]) and r["nominal"] == 1.0)
            L += [f"### {name} · {base}: synthetic {nom(syn)}/10 cells nominal, administrative {nom(adm)}/3 cells nominal", "",
                  "| cell | coverage [95% CI] | deployments below 90% % | unbounded % | nominal |", "|---|---|---|---|---|"]
            cells = [(f"{pt.DS_NAMES[d]} {s}", r) for (d, s), r in
                     zip([(d, s) for d in SYN_NETS for s in SYN_SCHEMES], syn, strict=True)]
            cells += [(f"{n} regions", r) for (_, n, _), r in zip(ADMIN_NETS, adm, strict=True)]
            for where, r in cells:
                if r is None:
                    L.append(f"| {where} | -- | -- | -- | -- |")
                    continue
                L.append(f"| {where} | {_pc(r['cov_mean'])} [{_pc(r['cov_lo'])}, {_pc(r['cov_hi'])}] | "
                         f"{_pc(r['low_share'])} | {_pc(r['inf_share'])} | "
                         f"{'yes' if r['nominal'] == 1.0 else 'no'}{'' if bool(r['judged']) else ' (unbounded > 5%, written -- in the table)'} |")
            L.append("")
    L += ["## 6. Time (timing_v3.csv; minutes; both predictors computed together in each deployment)", "", *TIMING_TEXT, "",
          "| directory | pool | dataset | deployment type | deployments | gapcal_t median | gapcal_t mean | rq6 median | rq6 mean | whole-run median |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in timing.itertuples(index=False):
        L.append(f"| `{r.source}` | {r.family} | {r.dataset} | {r.kind} | {r.n_deploy} | {r.gapcal_t_median_min:.2f} | "
                 f"{r.gapcal_t_mean_min:.2f} | {r.rq6_median_min:.2f} | {r.rq6_mean_min:.2f} | "
                 f"{r.run_total_median_min:.2f} |")
    plats = sorted({p for p in timing["platforms"]}) if len(timing) else []
    L += ["", f"Run platforms (config.json): {'; '.join(plats) or '--'}; threads: {'; '.join(sorted(set(timing['threads'])))}"
          if len(timing) else "", ""]
    L += ["## 7. Table F: the 16 candidates of the development stage (E17_dev_selection.csv)", "",
          (f"Qualified: {int((sf['qualified'] == 1).sum())}; the one selected is no. 1, `{sf.iloc[0]['entry']}` (lowest "
          f"over the 6 administrative cells {100 * sf.iloc[0]['min_admin']:.1f}%, lowest over the 16 synthetic cells "
          f"{100 * sf.iloc[0]['min_synth']:.1f}%, three networks equal weight vs SW {sf.iloc[0]['ratio_mean']:.3f})."), ""]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- build


@dataclass(frozen=True)
class Paths:
    """Inputs of the build (relative paths are under root)."""

    root: Path = ROOT
    evidence: Path = Path("evidence")
    cells_admin: Path = Path("paper/tables/v3/cells_admin.csv")
    alpha_ours: tuple[Path, ...] = (Path("runs/e13_alpha/ours"),)
    alpha_heavy: tuple[Path, ...] = (Path("runs/e13_alpha/heavy"),)
    skip_runs: bool = False

    def ev(self, name: str) -> Path:
        """Path of an evidence file."""
        return self.root / self.evidence / name


@dataclass
class Built:
    """Everything computed before writing."""

    files: dict[str, str] = field(default_factory=dict)
    checks: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)


def compute(paths: Paths, command: str, stamp: str) -> Built:
    """Compute every output in memory and run the self-checks.

    Raises:
        SelfCheckError: A self-check failed.
        FileNotFoundError: An E18_family csv is missing.
    """
    if not (math.isclose(e11.NOMINAL_MEAN, NOM_MEAN) and math.isclose(e11.NOMINAL_UPPER, NOM_UPPER)):
        raise SelfCheckError(f"e11_dev nominal {e11.NOMINAL_MEAN}/{e11.NOMINAL_UPPER} != {NOM_MEAN}/{NOM_UPPER}")
    b = Built()
    head = [f"% generated {stamp} by: {command}"]
    fams = load_family(paths.root / paths.evidence)
    ks = {lb.label: read_k(family_path(paths.root / paths.evidence, lb.label, ".md").read_text(encoding="utf-8"),
                           fams[lb.label], lb.label) for lb in LABELS}
    for lb in LABELS:
        if ks[lb.label] + 1 != lb.n_expected:
            raise SelfCheckError(f"{lb.label}: K + 1 = {ks[lb.label] + 1} != {lb.n_expected}")
    b.checks.append("K (first md row, pac_rank and section 5 deployments agree): " + ", ".join(f"{lb.name} K={ks[lb.label]}" for lb in LABELS))
    # A
    acc, chk = accounting_frame(fams)
    b.checks += chk
    b.files["accounting.csv"] = acc.to_csv(index=False, float_format="%.17g")
    for base, name in (("krg", "tab_accounting.tex"), ("lr", "tab_accounting_lr.tex")):
        b.files[name] = _tex(render_accounting(acc, ks, base), [
            *head, f"% base {base}; percentage points; A = l-bar - eps-bar + omega (E18_family section 6, identity_E)"])
    # B
    cells = pd.read_csv(paths.root / paths.cells_admin)
    abl, missing, chk = ablation_frame(cells, fams)
    b.checks += chk
    b.missing += missing
    b.files["ablation.csv"] = abl.to_csv(index=False, float_format="%.10g")
    for base, name in (("krg", "tab_ablation.tex"), ("lr", "tab_ablation_lr.tex")):
        b.files[name] = _tex(render_ablation(abl, base), [*head, *ablation_notes(abl, base)])
    # C
    pidx = pd.read_csv(paths.ev("E18_pool_index.csv"), dtype={"label": str})
    pf = pool_index_frame(pidx)
    b.checks += check_pool_index(pf, paths.ev("E18_pool_index.md").read_text(encoding="utf-8"))
    b.files["tab_poolindex.tex"] = _tex(render_poolindex(pf), [
        *head, ("% KRG; mean over deployments of the deployment mean index [t 95% CI]; $^{\\ast}$ = data not used "
        "before the method was frozen")])
    # F
    sel_csv, sel_md = paths.ev("E17_dev_selection.csv"), paths.ev("E17_dev_selection.md")
    for _record in (paths.ev("E17_frozen.json"),):
        if not _record.is_file():
            raise FileNotFoundError(
                f"freeze record not distributed: {_record.name} is not in this repository (README.md, Frozen records)")
    frozen = json.loads(paths.ev("E17_frozen.json").read_text(encoding="utf-8"))
    sha_before = {p.name: file_sha256(p) for p in (sel_csv, sel_md)}
    for p in (sel_csv, sel_md):
        want = frozen_sha(frozen, p.name)
        if want != sha_before[p.name]:
            raise SelfCheckError(f"{p.name}: sha256 {sha_before[p.name]} != frozen {want}")
    sel = pd.read_csv(sel_csv, low_memory=False)
    sf = selection_frame(sel)
    b.checks += check_selection(sf, sel, sel_md.read_text(encoding="utf-8"))
    b.checks.append("Source of Table F: all numbers taken from E17_dev_selection.csv (order rule/order; "
                    "the two lowest-coverage columns = smallest cov_mean of the 6 administrative cells "
                    "and of the 16 synthetic cells; ratio_gm and ratio_eq_gm of the ratio '<pool> ÷ sw'; "
                    "conditions cond_a/b/c; qualified); the md is used only for checking; the 'geo "
                    "extra' (cond_g) of the md table has no column in the design and is not in the table")
    b.files["tab_selection.tex"] = _tex(render_selection(sf), [
        *head, ("% E17_dev_selection.csv; ratio = candidate / SW interval score (KRG), geometric mean; Mean = three "
        "networks weighted equally; first row (bold) = the chosen candidate")])
    # D
    adm = alpha_admin(pd.read_csv(paths.ev("E17_dev_alpha05.csv")))
    if paths.skip_runs:
        syn = pd.DataFrame(columns=ALPHA_COLUMNS)
        b.missing.append("Table D synthetic gaps: --skip-runs, run directories not read")
    else:
        syn, chk = alpha_synth([paths.root / p for p in paths.alpha_ours], [paths.root / p for p in paths.alpha_heavy],
                               paths.ev("E13_alpha_results.md").read_text(encoding="utf-8"))
        b.checks += chk
    alpha = pd.concat([syn, adm], ignore_index=True)[ALPHA_COLUMNS]
    b.files["alpha05.csv"] = alpha.to_csv(index=False, float_format="%.10g")
    for base, name in (("krg", "tab_alpha05.tex"), ("lr", "tab_alpha05_lr.tex")):
        b.files[name] = _tex(render_alpha(alpha, base), [*head, f"% base {base}", *alpha_notes(alpha, base)])
    # E
    if paths.skip_runs:
        timing = pd.DataFrame(columns=TIMING_COLUMNS)
        b.missing.append("Table E: --skip-runs, run directories not read")
    else:
        timing, tlog = timing_frame(paths.root)
        b.log += tlog
        b.missing += [x for x in tlog if x.startswith("!!!")]
    b.files["timing_v3.csv"] = timing.to_csv(index=False, float_format="%.6g")
    b.files["numbers_v3b.md"] = numbers_md(acc, abl, fams, pf, alpha, timing, sf, command, stamp)
    sha_after = {p.name: file_sha256(p) for p in (sel_csv, sel_md)}
    if sha_after != sha_before:
        raise SelfCheckError("E17_dev_selection changed during the build")
    b.checks.append("the sha256 of E17_dev_selection.csv/.md agree with E17_frozen.json before and after the build")
    return b


OUTPUTS = ("tab_accounting.tex", "tab_accounting_lr.tex", "accounting.csv", "tab_ablation.tex", "tab_ablation_lr.tex",
           "ablation.csv", "tab_poolindex.tex", "tab_alpha05.tex", "tab_alpha05_lr.tex", "alpha05.csv",
           "timing_v3.csv", "tab_selection.tex", "numbers_v3b.md", "build_v3b.log")


def build(paths: Paths, out_dir: Path, command: str) -> int:
    """Compute, check, then write the outputs (only the files of OUTPUTS).

    Returns:
        0 complete; 1 written with missing cells (listed first in build_v3b.log).

    Raises:
        SelfCheckError: A self-check failed (nothing written).
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    b = compute(paths, command, stamp)
    lines = [f"# paper_tables_v3b.py build log ({stamp})", f"command: {command}", "",
             f"## Missing cells / problems: {len(b.missing)}" + ("" if b.missing else " (none)"), "",
             *(f"{i + 1}. {s}" for i, s in enumerate(b.missing)), "",
             "## Self-checks (all passed; a failure stops the build before anything is written)", "",
             *(f"- {s}" for s in b.checks), "", "## Run directories read (tables D, E)", "", *(f"- {s}" for s in b.log),
             "", "## Inputs", "",
             (f"- Tables A, B, C, F: {paths.evidence}/E18_family_<label>.csv/.md ({', '.join(lb.label for lb in LABELS)}), "
             f"{paths.cells_admin}, E18_pool_index.csv/.md, E17_dev_selection.csv/.md, E17_frozen.json"),
             (f"- Table D: {', '.join(map(str, paths.alpha_ours))}, {', '.join(map(str, paths.alpha_heavy))}, "
             "E13_alpha_results.md (reproduction check), E17_dev_alpha05.csv"),
             "- Table E: " + ", ".join(s[0] for s in TIMING_SOURCES), ""]
    b.files["build_v3b.log"] = "\n".join(lines) + "\n"
    if set(b.files) != set(OUTPUTS):
        raise SelfCheckError(f"outputs {sorted(b.files)} != {sorted(OUTPUTS)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:
        (out_dir / name).write_text(b.files[name], encoding="utf-8")
    logger.info("wrote %d files to %s (%d missing cells)", len(OUTPUTS), out_dir, len(b.missing))
    return 1 if b.missing else 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 complete; 1 written with missing cells; 2 an input is missing; 3 a self-check failed (nothing written).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="tables A-F, their csv, numbers_v3b.md and build_v3b.log")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cells-admin", type=Path, default=Paths.cells_admin)
    p.add_argument("--alpha-ours", type=Path, nargs="+", default=list(Paths.alpha_ours))
    p.add_argument("--alpha-heavy", type=Path, nargs="+", default=list(Paths.alpha_heavy))
    p.add_argument("--skip-runs", action="store_true", help="tables D (synthetic part) and E left empty (testing)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/paper_tables_v3b.py", *(argv if argv is not None else sys.argv[1:])])
    if args.out_dir.resolve() == (ROOT / "evidence").resolve():
        logger.error("--out-dir %s is read only", args.out_dir)
        return 2
    paths = Paths(cells_admin=args.cells_admin, alpha_ours=tuple(args.alpha_ours),
                  alpha_heavy=tuple(args.alpha_heavy), skip_runs=args.skip_runs)
    try:
        return build(paths, args.out_dir, command)
    except FileNotFoundError as exc:
        logger.error("input missing: %s", exc)
        return 2
    except SelfCheckError as exc:
        logger.error("self-check failed, nothing written: %s", exc)
        return 3


if __name__ == "__main__":
    sys.exit(main())
