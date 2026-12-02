"""Accounting tables on eight network-years and the numbers of paper version 4.6b (read only; nothing is run).

Data: the six network-years of code/paper_tables_w.py (paper_tables_v3b.LABELS: AQI-437, AQS 2023, AURN 2023 of the
development; AQS 2024, AQS 2022, AURN 2024 of the first confirmation) and the two years of the European network
(EEA 2024, EEA 2025: the second confirmation), all read from evidence/E18_family_<label>.csv/.md. The EEA files were
written by the authors with the frozen code/e18_family_report.py on runs/e23_eea_family; their terms were
computed after the second confirmation. K is read with paper_tables_v3b.read_k and must equal (deployments - 1).

Subcommand build (outputs in --out-dir, default paper/tables/v3; only these three files are written, none of the
existing tab_accounting*.tex or accounting*.csv):

* tab_accounting_w_all8.tex: the table of tab_accounting_w_all.tex on the eight network-years (rows
  paper_tables_w.ROWS: Split CP and GapCal weighted by readings, section 8, identity_W, <rule>@pairs; HCP-R and
  GapCal-RW weighted by regions, section 6, identity_E), kriging and linear predictors side by side.
* tab_accounting_all8.tex: the table of tab_accounting_all.tex (code/paper_tables_supp_v3.py, through
  paper_tables_v3b.accounting_frame: section 6, identity_E, rows paper_tables_v3b.ID_ROWS, equal region weights) on
  the eight network-years.
* accounting_w8.csv: every number of the two tables, long: label, base, rule, weights, section, quantity, name, stat
  (l_bar, eps_bar, omega, A, residual), value, tables (w8, all8 or w8;all8).

Group marks: $^{\\ast}$ = data not used before the method was frozen (the five confirmation network-years);
$^{\\ddagger}$ = EEA 2024 and EEA 2025, the second confirmation, all terms computed after it; the three groups with
$^{\\ast}$ alone are the first confirmation.

Self-checks (exit 3, nothing written):
1. The checks of paper_tables_w.frame and paper_tables_v3b.accounting_frame, on all eight network-years (finite
   values, |residual| and |A - (l - eps + omega)| below their tolerances, rounded terms adding up to A, A equal to the
   section 2 avg_cov) and K = deployments - 1.
2. On the six network-years the recomputed frames equal paper_tables_w.frame and paper_tables_v3b.accounting_frame
   exactly, and the stored paper/tables/v3/accounting_w.csv and accounting.csv within 1e-12.
3. The first six groups of each new table (heading and four rule rows each) equal the body lines of
   tab_accounting_w_all.tex and tab_accounting_all.tex string by string, line for line.

Subcommand numbers (output --out, default paper/tables/v3/numbers_v46b.md): the numbers asked for version 4.6b, in
percentage points with two decimals: the stated six-set ranges of the easiness-gap paragraph reproduced (with the
csv section, quantity, name and stat of every number), the same quantities on eight sets and on EEA alone, the EEA
2024 kriging example, and the GapCal-RW rows of tab_eea_months.tex (code/paper_tables_e24.py column_stats), each
compared with the numbers the authors read by another route (GIVEN_*).

Run (from the project root):
    .venv/bin/python -I code/paper_tables_w_eea.py build --out-dir paper/tables/v3
    .venv/bin/python -I code/paper_tables_w_eea.py numbers --out paper/tables/v3/numbers_v46b.md


"""

from __future__ import annotations

import argparse
import logging
import math
import shlex
import sys
import time
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import paper_tables_v3b as v3b
import paper_tables_w as pw

__all__ = ["EEA_LABELS", "LABELS8", "OUTPUTS", "SelfCheckError", "build", "check_six", "frame_e", "frame_w", "load8",
           "main", "render_all8", "render_w8"]

logger = logging.getLogger(__name__)

SelfCheckError = v3b.SelfCheckError
BASES = pw.BASES  # krg, lr
EEA_LABELS: tuple[v3b.Label, ...] = (
    v3b.Label("eea2024", "eea2024", "EEA 2024", "countries", 23, "EEA 2024", "eea", True),
    v3b.Label("eea2025", "eea2025", "EEA 2025", "countries", 23, "EEA 2025", "eea", True),
)
LABELS8: tuple[v3b.Label, ...] = (*v3b.LABELS, *EEA_LABELS)
SECOND = {lb.label for lb in EEA_LABELS}
MARK_SECOND = r"$^{\ast\ddagger}$"
TOL_STORED = 1e-12
OUTPUTS = ("tab_accounting_w_all8.tex", "tab_accounting_all8.tex", "accounting_w8.csv")
OLD_TEX = {"tab_accounting_w_all8.tex": "tab_accounting_w_all.tex", "tab_accounting_all8.tex": "tab_accounting_all.tex"}
NOTE_MARKS = ("% $^{\\ast}$ = data not used before the method was frozen; $^{\\ddagger}$ = EEA 2024 and EEA 2025, the "
              "second confirmation (European network), every term computed after that confirmation; AQS 2024, AQS "
              "2022 and AURN 2024 ($^{\\ast}$ alone) = the first confirmation")


def mark(lb: v3b.Label) -> str:
    """Superscript of a group heading: asterisk-dagger for EEA, asterisk for the other new data, nothing otherwise."""
    if lb.label in SECOND:
        return MARK_SECOND
    return v3b.AST if lb.new else ""


def load8(evidence: Path) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """The eight E18_family csv and K of each (read_k on the .md; K + 1 must equal n_expected).

    Raises:
        FileNotFoundError: A csv or md is missing.
        SelfCheckError: K cannot be read or disagrees with n_expected.
    """
    fams: dict[str, pd.DataFrame] = {}
    ks: dict[str, int] = {}
    for lb in LABELS8:
        csv_p = v3b.family_path(evidence, lb.label)
        if not csv_p.is_file():
            raise FileNotFoundError(csv_p)
        fams[lb.label] = pd.read_csv(csv_p)
        ks[lb.label] = v3b.read_k(v3b.k_text(evidence, lb.label), fams[lb.label], lb.label)
        if ks[lb.label] + 1 != lb.n_expected:
            raise SelfCheckError(f"{lb.label}: K + 1 = {ks[lb.label] + 1}, expected {lb.n_expected} deployments")
    return fams, ks


def frame_w(fams: dict[str, pd.DataFrame], labels: tuple[v3b.Label, ...]) -> tuple[pd.DataFrame, list[str]]:
    """paper_tables_w.frame on the given labels (same rows, columns, order and checks).

    Raises:
        SelfCheckError: A value is missing, a residual is too large, or the rounded terms do not add up.
    """
    rows: list[dict[str, object]] = []
    worst = {"res": 0.0, "sum": 0.0, "round": 0.0}
    for lb in labels:
        fam = fams[lb.label]
        for base in BASES:
            for r in pw.ROWS:
                vals = [v3b.fam_value(fam, r.section, base, r.quantity, r.name, s) for s in r.stats]
                where = f"{lb.label} {base} {r.name}"
                if not all(math.isfinite(x) for x in vals):
                    raise SelfCheckError(f"{where}: missing or non-finite value {vals}")
                lbar, eps, om, a, res = vals
                d_sum = abs(a - (lbar - eps + om))
                d_round = abs(round(100 * lbar, 2) - round(100 * eps, 2) + round(100 * om, 2) - 100 * a)
                worst = {"res": max(worst["res"], abs(res)), "sum": max(worst["sum"], d_sum),
                         "round": max(worst["round"], d_round)}
                if abs(res) >= pw.TOL_RES or d_sum >= pw.TOL_RES:
                    raise SelfCheckError(f"{where}: residual {res:.3g}, |A - (l - eps + omega)| {d_sum:.3g}")
                if d_round > pw.TOL_ROUND + pw.SLACK:
                    raise SelfCheckError(f"{where}: rounded terms differ from A by {d_round:.4f} pp")
                for stat, v in zip((*pw.STATS, "residual"), vals, strict=True):
                    rows.append({"label": lb.label, "base": base, "rule": r.rule, "weights": r.weights,
                                 "section": r.section, "quantity": r.quantity, "name": r.name, "stat": stat,
                                 "value": v})
    checks = [(f"weighted table: {len(rows) // 5} rule rows ({len(labels)} labels x 2 bases x {len(pw.ROWS)}); "
               f"max |residual| {worst['res']:.3g}, max |A - (l - eps + omega)| {worst['sum']:.3g} (tol "
               f"{pw.TOL_RES:g}); max |rounded sum - A| {worst['round']:.4f} pp (tol {pw.TOL_ROUND})")]
    return pd.DataFrame(rows), checks


def frame_e(fams: dict[str, pd.DataFrame], labels: tuple[v3b.Label, ...]) -> tuple[pd.DataFrame, list[str]]:
    """paper_tables_v3b.accounting_frame on the given labels (section 6, identity_E, the seven ID_NAMES; same checks).

    Raises:
        SelfCheckError: A value is missing, |residual| >= 1e-9, A != section 2 avg_cov, or the sum is off.
    """
    rows: list[dict[str, object]] = []
    worst = {"residual": 0.0, "avg_cov": 0.0, "sum": 0.0}
    for lb in labels:
        fam = fams[lb.label]
        for base in BASES:
            for name in v3b.ID_NAMES:
                r: dict[str, object] = {"label": lb.label, "base": base, "name": name}
                for col, stat in v3b.ID_STATS.items():
                    r[col] = v3b.fam_value(fam, 6, base, "identity_E", name, stat)
                r["avg_cov"] = v3b.fam_value(fam, 2, base, "avg_cov", name, "value")
                vals = [float(r[c]) for c in ("l_bar", "eps_bar", "omega", "A", "residual", "avg_cov")]  # type: ignore[arg-type]
                if not all(math.isfinite(x) for x in vals):
                    raise SelfCheckError(f"accounting {lb.label} {base} {name}: missing value {vals}")
                lbar, eps, om, a, res, avg = vals
                d_sum = abs(lbar - eps + om - a)
                worst = {"residual": max(worst["residual"], abs(res)), "avg_cov": max(worst["avg_cov"], abs(a - avg)),
                         "sum": max(worst["sum"], d_sum)}
                if abs(res) >= v3b.TOL_ID or abs(a - avg) >= v3b.TOL_ID or d_sum >= v3b.TOL_ID:
                    raise SelfCheckError(f"accounting {lb.label} {base} {name}: residual {res:.3g}, "
                                         f"A - avg_cov {a - avg:.3g}, l - eps + omega - A {d_sum:.3g}")
                rows.append(r)
    checks = [(f"equal-weight table: {len(rows)} rows ({len(labels)} labels x 2 bases x {len(v3b.ID_NAMES)} names); "
               f"max |residual| {worst['residual']:.3g}, max |A - section 2 avg_cov| {worst['avg_cov']:.3g}, "
               f"max |l - eps + omega - A| {worst['sum']:.3g} (tol {v3b.TOL_ID:g})")]
    return pd.DataFrame(rows), checks


def check_six(fams: dict[str, pd.DataFrame], acc_w: pd.DataFrame, acc_e: pd.DataFrame, tables: Path) -> list[str]:
    """Check 2: on the six network-years, the frames equal those of the two existing scripts and the stored csv.

    Raises:
        SelfCheckError: A difference.
        FileNotFoundError: A stored csv is missing.
    """
    six = {lb.label for lb in v3b.LABELS}
    w6 = acc_w[acc_w["label"].isin(six)].reset_index(drop=True)
    e6 = acc_e[acc_e["label"].isin(six)].reset_index(drop=True)
    if not w6.equals(pw.frame(fams)[0]):
        raise SelfCheckError("six network-years: the weighted frame differs from paper_tables_w.frame")
    if not e6.equals(v3b.accounting_frame(fams)[0]):
        raise SelfCheckError("six network-years: the equal-weight frame differs from paper_tables_v3b.accounting_frame")
    out = []
    for name, frame, key, cols in (("accounting_w.csv", w6, ["label", "base", "name", "stat"], ["value"]),
                                   ("accounting.csv", e6, ["label", "base", "name"],
                                    ["l_bar", "eps_bar", "omega", "A", "residual", "avg_cov"])):
        stored = pd.read_csv(tables / name)
        m = frame.merge(stored, on=key, suffixes=("", "_s"), how="outer", indicator=True)
        if (m["_merge"] != "both").any() or len(m) != len(frame):
            raise SelfCheckError(f"{name}: rows differ from the recomputed six network-years")
        worst = max(float((m[c].astype(float) - m[c + "_s"].astype(float)).abs().max()) for c in cols)
        if not worst < TOL_STORED:
            raise SelfCheckError(f"{name}: largest difference {worst:.3g}")
        out.append(f"six network-years: {len(frame)} rows x {len(cols)} values equal the stored {name} "
                   f"(largest difference {worst:.3g}, tol {TOL_STORED:g})")
    return ["six network-years: both frames equal paper_tables_w.frame and paper_tables_v3b.accounting_frame exactly",
            *out]


def _heading(lb: v3b.Label, k: int, ncol: int) -> str:
    return rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{{lb.name}{mark(lb)} ({lb.unit}, $K={k}$)}} \\"


def render_w8(acc: pd.DataFrame, ks: dict[str, int]) -> list[str]:
    """The table of paper_tables_w.render_all on LABELS8 (group marks by mark())."""
    out = [r"\begin{tabular}{@{}ll*{8}{r}@{}}", r"\toprule",
           r" & & \multicolumn{4}{c}{Kriging predictor} & \multicolumn{4}{c}{Linear predictor} \\",
           r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}",
           (r"Rule & Weights & $\bar\ell$ & $\bar\varepsilon$ & $\omega$ & $A^{\pi}$ & $\bar\ell$ & $\bar\varepsilon$ & "
            r"$\omega$ & $A^{\pi}$ \\"), r"\midrule"]
    for i, lb in enumerate(LABELS8):
        if i:
            out.append(r"\addlinespace")
        out.append(_heading(lb, ks[lb.label], 10))
        for r in pw.ROWS:
            cells = [*pw._cells(acc, lb.label, "krg", r), *pw._cells(acc, lb.label, "lr", r)]
            out.append(" & ".join([r.rule, r.weights, *cells]) + f" \\\\ % {lb.label} {r.name}")
    return [*out, r"\bottomrule", r"\end{tabular}"]


def render_all8(acc: pd.DataFrame, ks: dict[str, int]) -> list[str]:
    """The table of paper_tables_supp_v3.render_accounting_all on LABELS8 (group marks by mark())."""
    out = [r"\begin{tabular}{@{}l*{8}{r}@{}}", r"\toprule",
           r" & \multicolumn{4}{c}{Kriging predictor} & \multicolumn{4}{c}{Linear predictor} \\",
           r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
           r"Rule & $\bar\ell$ & $\bar\varepsilon$ & $\omega$ & $A$ & $\bar\ell$ & $\bar\varepsilon$ & $\omega$ & $A$ \\",
           r"\midrule"]
    for i, lb in enumerate(LABELS8):
        if i:
            out.append(r"\addlinespace")
        out.append(_heading(lb, ks[lb.label], 9))
        for name, label in v3b.ID_ROWS:
            cells: list[str] = []
            for base in BASES:
                r = acc[(acc["label"] == lb.label) & (acc["base"] == base) & (acc["name"] == name)].iloc[0]
                cells += [v3b.num(r["l_bar"]), v3b.sgn(r["eps_bar"]), v3b.sgn(r["omega"]), v3b.num(r["A"])]
            out.append(f"{label} & {' & '.join(cells)} \\\\ % {lb.label} {name}")
    return [*out, r"\bottomrule", r"\end{tabular}"]


def tabular(text: str) -> list[str]:
    """Lines from \\begin{tabular} up to (not including) \\bottomrule."""
    lines = text.splitlines()
    start = lines.index(next(x for x in lines if x.startswith(r"\begin{tabular}")))
    return lines[start:lines.index(r"\bottomrule")]


def check_tex(new: dict[str, list[str]], tables: Path) -> list[str]:
    """Check 3: the first six groups of each new table equal the existing six-group table line for line.

    Raises:
        SelfCheckError: A line differs, or the new table does not continue with the EEA groups.
    """
    out = []
    for name, old_name in OLD_TEX.items():
        old = tabular((tables / old_name).read_text(encoding="utf-8"))
        mine = tabular("\n".join(new[name]))
        if mine[:len(old)] != old:
            bad = next(i for i, (a, b) in enumerate(zip(mine, old, strict=False)) if a != b)
            raise SelfCheckError(f"{name} line {bad}: {mine[bad]!r} != {old_name}: {old[bad]!r}")
        if mine[len(old)] != r"\addlinespace" or "EEA 2024" not in mine[len(old) + 1]:
            raise SelfCheckError(f"{name}: the EEA groups do not follow the six groups of {old_name}")
        rows = [x for x in old if " % " in x and "&" in x]
        cells = sum(len(x.split(" \\\\ % ")[0].split(" & ")) for x in rows)
        heads = sum(x.startswith(r"\multicolumn") and "$K=" in x for x in old)
        out.append(f"{name}: the {len(old)} tabular lines of {old_name} (six headings, {len(rows)} rule rows, "
                   f"{cells} cells) equal the first {len(old)} lines string by string; then EEA 2024 and EEA 2025"
                   f" ({heads} headings compared)")
    return out


def csv_frame(acc_w: pd.DataFrame, acc_e: pd.DataFrame) -> pd.DataFrame:
    """accounting_w8.csv: the long rows of both tables; a row of both carries tables "w8;all8".

    Raises:
        SelfCheckError: A rule row of both tables has different values in the two frames.
    """
    w = acc_w.assign(tables="w8")
    rule_of = dict(v3b.ID_ROWS)
    rows: list[dict[str, object]] = []
    for _i, r in acc_e[acc_e["name"].isin(rule_of)].iterrows():
        for stat in (*pw.STATS, "residual"):
            rows.append({"label": r["label"], "base": r["base"], "rule": rule_of[r["name"]], "weights": "regions",
                         "section": 6, "quantity": "identity_E", "name": r["name"], "stat": stat,
                         "value": r[stat], "tables": "all8"})
    e = pd.DataFrame(rows)
    key = ["label", "base", "name", "stat"]
    both = w.merge(e, on=key, suffixes=("", "_e"))
    if not (both["value"] == both["value_e"]).all() or not (both["rule"] == both["rule_e"]).all():
        raise SelfCheckError("a rule row of both tables differs between the two frames")
    shared = set(map(tuple, both[key].values.tolist()))
    w.loc[[tuple(x) in shared for x in w[key].values.tolist()], "tables"] = "w8;all8"
    e = e[[tuple(x) not in shared for x in e[key].values.tolist()]]
    return pd.concat([w, e], ignore_index=True)


def build(evidence: Path, tables: Path, out_dir: Path, command: str) -> list[str]:
    """Read, check, then write OUTPUTS to out_dir.

    Args:
        evidence: Directory of the E18_family csv and md.
        tables: Directory of the existing tables and csv compared in checks 2 and 3.
        out_dir: Output directory.
        command: Command line written into the table heads.

    Returns:
        The check lines.

    Raises:
        SelfCheckError: A self-check failed (nothing written).
        FileNotFoundError: An input is missing.
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    fams, ks = load8(evidence)
    acc_w, checks = frame_w(fams, LABELS8)
    acc_e, chk = frame_e(fams, LABELS8)
    checks += chk + check_six(fams, acc_w, acc_e, tables)
    gen = f"% generated {stamp} by: {command}"
    files_tex = {
        "tab_accounting_w_all8.tex": [
            gen, ("% percentage points; A = l-bar - eps-bar + omega; readings = units weighted by their valid pairs "
                  "(E18_family section 8, identity_W, <rule>@pairs), regions = equal unit weights (section 6, "
                  "identity_E)"), NOTE_MARKS,
            "% first six groups = tab_accounting_w_all.tex (code/paper_tables_w.py) line for line (checked when built)",
            *render_w8(acc_w, ks)],
        "tab_accounting_all8.tex": [
            gen, ("% percentage points; A = l-bar - eps-bar + omega (E18_family section 6, identity_E, as "
                  "paper_tables_v3b.accounting_frame)"), NOTE_MARKS,
            ("% first six groups = tab_accounting_all.tex (code/paper_tables_supp_v3.py) line for line (checked when "
             "built)"), *render_all8(acc_e, ks)],
    }
    checks += check_tex(files_tex, tables)
    checks.append("K: " + ", ".join(f"{lb.name} {ks[lb.label]}" for lb in LABELS8))
    files = {name: "\n".join(lines) + "\n" for name, lines in files_tex.items()}
    files["accounting_w8.csv"] = csv_frame(acc_w, acc_e).to_csv(index=False, float_format="%.17g")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:
        (out_dir / name).write_text(files[name], encoding="utf-8")
    logger.info("wrote %s to %s", ", ".join(OUTPUTS), out_dir)
    return checks


# ----------------------------------------------------------------------------- numbers_v46b.md, part A1

LEVEL = 0.9  # 1 - alpha
# key -> (section, quantity, name, stat) of evidence/E18_family_<label>.csv; values in percentage points except pi_min
SRC: dict[str, tuple[int, str, str, str]] = {
    "scpb_eps": (8, "identity_W", "scpb@pairs", "eps_bar"), "scpb_l": (8, "identity_W", "scpb@pairs", "l_bar"),
    "scpb_omega": (8, "identity_W", "scpb@pairs", "omega"), "scpb_A": (8, "identity_W", "scpb@pairs", "actual"),
    "eps_hcp": (6, "identity_E", "hcp", "eps_bar"), "eps_gw": (6, "identity_E", "gw", "eps_bar"),
    "eps_mstar": (8, "identity_W", "mstar@pairs", "eps_bar"), "eps_mstar_E": (6, "identity_E", "mstar", "eps_bar"),
    "omega_hcp": (6, "identity_E", "hcp", "delta_own"), "omega_gw": (6, "identity_E", "gw", "delta_own"),
    "omega_mstar": (8, "identity_W", "mstar@pairs", "omega"), "omega_mstar_E": (6, "identity_E", "mstar", "delta_own"),
    "A_mstar": (8, "identity_W", "mstar@pairs", "actual"), "l_mstar": (8, "identity_W", "mstar@pairs", "l_bar"),
    **{f"c1a_{s}_{n}": (7, "sharp", n, s) for n in ("hcp", "gw")
       for s in ("margin", "eps_min", "tolerance", "lower_sharp", "actual")},
    **{f"c1b_{s}": (8, "bound_W", "mstar@pairs", s) for s in ("pi_min", "g_min", "eps_min", "lower", "actual")},
}
RAW = {"c1b_pi_min"}  # kept as a weight, not scaled to percentage points


def theory_values(fams: dict[str, pd.DataFrame], labels: tuple[v3b.Label, ...]) -> pd.DataFrame:
    """One row per (label, base): the SRC values (pp) and the derived terms of Corollary 1.

    Derived: c1a_gap_<n> = actual - lower_sharp; c1b_term1 = pi_min (LEVEL - g_min); c1b_term2 = (1 - pi_min)
    eps_min; c1b_gap = actual - lower; c1b_lower_cor = LEVEL - term1 - term2 (the bound as Corollary 1(b) writes
    it, level 1 - alpha); c1b_gap_cor = actual - lower_cor.

    Raises:
        SelfCheckError: A value is missing.
    """
    rows = []
    for lb in labels:
        for base in BASES:
            r: dict[str, object] = {"label": lb.label, "name": lb.name, "base": base}
            for key, (sec, q, name, stat) in SRC.items():
                x = v3b.fam_value(fams[lb.label], sec, base, q, name, stat)
                if not math.isfinite(x):
                    raise SelfCheckError(f"{lb.label} {base} {key}: no value ({sec} {q} {name} {stat})")
                r[key] = x if key in RAW else 100 * x
            for n in ("hcp", "gw"):
                r[f"c1a_gap_{n}"] = float(r[f"c1a_actual_{n}"]) - float(r[f"c1a_lower_sharp_{n}"])  # type: ignore[arg-type]
            pi = float(r["c1b_pi_min"])  # type: ignore[arg-type]
            r["c1b_term1"] = pi * (100 * LEVEL - float(r["c1b_g_min"]))  # type: ignore[arg-type]
            r["c1b_term2"] = (1 - pi) * float(r["c1b_eps_min"])  # type: ignore[arg-type]
            r["c1b_gap"] = float(r["c1b_actual"]) - float(r["c1b_lower"])  # type: ignore[arg-type]
            r["c1b_lower_cor"] = 100 * LEVEL - float(r["c1b_term1"]) - float(r["c1b_term2"])  # type: ignore[arg-type]
            r["c1b_gap_cor"] = float(r["c1b_actual"]) - float(r["c1b_lower_cor"])  # type: ignore[arg-type]
            rows.append(r)
    return pd.DataFrame(rows)


def _src(*keys: str) -> str:
    return "; ".join(f"section {SRC[k][0]} {SRC[k][1]} / `{SRC[k][2]}` / {SRC[k][3]}" for k in keys)


def _lo_hi(d: pd.DataFrame, keys: tuple[str, ...]) -> tuple[float, float, str, str]:
    """Smallest and largest value over the rows of d and the keys, with where they are."""
    long = d.melt(id_vars=["name", "base"], value_vars=list(keys))
    lo, hi = long.loc[long["value"].idxmin()], long.loc[long["value"].idxmax()]

    def where(x: pd.Series) -> str:
        return f"{x['name']} {x['base']} {x['variable']}"

    return float(lo["value"]), float(hi["value"]), where(lo), where(hi)


EPS3 = ("eps_hcp", "eps_gw", "eps_mstar")
OMEGA3 = ("omega_hcp", "omega_gw", "omega_mstar")


def claims(d: pd.DataFrame) -> list[tuple[str, str, str, str, bool]]:
    """The statements of the easiness-gap paragraph on the rows d: (id, statement, source, computed, holds).

    holds: the statement, rounded as it is written, is what d gives (ranges: both ends; bounds: the bound holds and
    the extreme rounds to the stated digit).
    """
    out: list[tuple[str, str, str, str, bool]] = []
    krg = d[d["base"] == "krg"].set_index("label")
    want = {"aqi437_2023": "9.6", "aqs_pm25_y2024": "4.7", "aurn_pm25_aurn2024": "3.4"}
    have = {k: f"{krg.loc[k, 'scpb_eps']:.1f}" for k in want if k in krg.index}
    out.append(("1", "Split CP mean easiness gap 9.6, 4.7, 3.4 (AQI-437, AQS 2024, AURN 2024, kriging)", _src("scpb_eps"),
                ", ".join(f"{krg.loc[k, 'scpb_eps']:.2f}" for k in have), have == want))
    lo, hi, wlo, whi = _lo_hi(d, EPS3)
    out.append(("2", "the three whole-region rules, each with its own weights: mean easiness gap from −0.5 to +0.1", _src(*EPS3),
                f"{lo:+.2f} ({wlo}) to {hi:+.2f} ({whi})", (f"{lo:+.1f}", f"{hi:+.1f}") == ("-0.5", "+0.1")))
    lo_e, hi_e, wlo_e, whi_e = _lo_hi(d, ("eps_hcp", "eps_gw", "eps_mstar_E"))
    out.append(("2′", "(contrast: all three rules with the equal weights of section 6, i.e. the v4.3 convention)", _src("eps_hcp", "eps_gw", "eps_mstar_E"),
                f"{lo_e:+.2f} ({wlo_e}) to {hi_e:+.2f} ({whi_e})",
                (f"{lo_e:+.1f}", f"{hi_e:+.1f}") == ("-0.5", "+0.1")))
    lo, hi, wlo, whi = _lo_hi(d, OMEGA3)
    big = max(abs(lo), abs(hi))
    out.append(("3", "|ω| not above 0.2 (the same three rules, each with its own weights)", _src(*OMEGA3),
                f"{lo:+.2f} ({wlo}) to {hi:+.2f} ({whi}), largest |ω| {big:.2f}", big <= 0.2 and f"{big:.1f}" == "0.2"))
    for key, text, want_r in (("A_mstar", "coverage of GapCal over all readings 90.2 to 91.7", ("90.2", "91.7")),
                              ("l_mstar", "level of GapCal 90.1 to 91.4", ("90.1", "91.4"))):
        lo, hi, wlo, whi = _lo_hi(d, (key,))
        out.append(("4" if key == "A_mstar" else "5", text, _src(key), f"{lo:.2f} ({wlo}) to {hi:.2f} ({whi})",
                    (f"{lo:.1f}", f"{hi:.1f}") == want_r))
    keys_m = ("c1a_margin_hcp", "c1a_margin_gw")
    n_ok = int(sum((d[k] >= 0).sum() for k in keys_m))
    n_all = len(d) * len(keys_m)
    _l, e_hi, _w, we = _lo_hi(d, ("c1a_eps_min_hcp", "c1a_eps_min_gw"))
    t_lo, _h, wt, _w2 = _lo_hi(d, ("c1a_tolerance_hcp", "c1a_tolerance_gw"))
    _l2, g_hi, _w3, wg = _lo_hi(d, ("c1a_gap_hcp", "c1a_gap_gw"))
    out.append(("6", "Corollary 1(a) (HCP-R, GapCal-RW) holds everywhere; at the deployment with the smallest multiplier the easiness gap is at most 0.6, the tolerance at least 1.5, and the lower bound within 1 point of the mean coverage",
                _src("c1a_margin_hcp", "c1a_eps_min_hcp", "c1a_tolerance_hcp", "c1a_lower_sharp_hcp",
                     "c1a_actual_hcp") + " (same for gw); lower bound to coverage = actual − lower_sharp",
                (f"margin ≥ 0: {n_ok}/{n_all} cells; largest eps_min {e_hi:.2f} ({we}); smallest tolerance {t_lo:.2f} "
                 f"({wt}); largest actual − lower_sharp {g_hi:.2f} ({wg})"),
                n_ok == n_all and e_hi <= 0.6 and f"{e_hi:.1f}" == "0.6" and f"{t_lo:.1f}" == "1.5" and t_lo >= 1.5
                and g_hi < 1))
    _a, t1, _b, w1 = _lo_hi(d, ("c1b_term1",))
    _c, t2, _d, w2 = _lo_hi(d, ("c1b_term2",))
    lo, hi, wlo, whi = _lo_hi(d, ("c1b_lower",))
    _e, gap, _f, wgap = _lo_hi(d, ("c1b_gap",))
    lo_c, hi_c, _g, _h2 = _lo_hi(d, ("c1b_lower_cor",))
    _i, gap_c, _j, _k = _lo_hi(d, ("c1b_gap_cor",))
    top = max(t1, t2)
    out.append(("7", "Corollary 1(b) (GapCal, reading weights): both terms at most 1.9, lower bound 89.4 to 90.6, within 2 points of the coverage",
                _src("c1b_pi_min", "c1b_g_min", "c1b_eps_min", "c1b_lower", "c1b_actual")
                + "; the two terms = pi_min (0.9 − g_min), (1 − pi_min) eps_min",
                (f"largest first term {t1:.2f} ({w1}), largest second term {t2:.2f} ({w2}); lower {lo:.2f} ({wlo}) to "
                 f"{hi:.2f} ({whi}); largest actual − lower {gap:.2f} ({wgap}). Written as in the corollary, 0.9 − "
                 f"both terms: {lo_c:.2f} to {hi_c:.2f}, largest distance from the coverage {gap_c:.2f}"),
                top <= 1.9 and f"{top:.1f}" == "1.9" and (f"{lo:.1f}", f"{hi:.1f}") == ("89.4", "90.6") and gap < 2))
    return out


# (statement, keys, kind): kind "range" compares both ends, "max" / "min" one end, "absmax" the largest |value|
METRICS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("Split CP mean easiness gap (scpb@pairs)", ("scpb_eps",), "range"),
    ("mean easiness gap of the three whole-region rules (each with its own weights)", EPS3, "range"),
    ("|ω| (three whole-region rules)", OMEGA3, "absmax"),
    ("GapCal coverage pooled over readings A^π", ("A_mstar",), "range"),
    ("GapCal level ℓ̄", ("l_mstar",), "range"),
    ("Corollary 1(a) easiness gap at the deployment with the smallest multiplier eps_min", ("c1a_eps_min_hcp", "c1a_eps_min_gw"), "max"),
    ("Corollary 1(a) tolerance", ("c1a_tolerance_hcp", "c1a_tolerance_gw"), "min"),
    ("Corollary 1(a) actual − lower_sharp", ("c1a_gap_hcp", "c1a_gap_gw"), "max"),
    ("Corollary 1(b) two terms (pi_min (0.9 − g_min), (1 − pi_min) eps_min)", ("c1b_term1", "c1b_term2"), "max"),
    ("Corollary 1(b) lower bound lower", ("c1b_lower",), "range"),
    ("Corollary 1(b) actual − lower", ("c1b_gap",), "max"),
)
GIVEN_EXAMPLE = {"scpb@pairs": "81.37 = 90.02 − 9.16 + 0.51", "mstar@pairs": "90.50 = 90.19 + 0.31 − 0.00"}
# kriging GapCal-RW of tab_eea_months.tex as the authors read it: header -> (mean, lower, upper, nominal)
GIVEN_MONTHS_KRG: dict[str, tuple[float, float | None, float | None, bool]] = {
    "Aug.": (94.32, None, None, True), "Sep.": (93.35, None, None, True), "Oct.": (92.46, None, None, True),
    "Nov.": (89.53, 85.69, 93.37, True), "Dec.": (93.44, None, None, True), "3 mo.": (90.13, None, None, True),
    "5 mo.": (79.35, None, None, False)}


def identity_text(a: float, lbar: float, eps: float, om: float) -> str:
    """'A = l - eps + omega' with the signs written out, two decimals (pp)."""
    return f"{a:.2f} = {lbar:.2f} {'−' if eps >= 0 else '+'} {abs(eps):.2f} {'+' if om >= 0 else '−'} {abs(om):.2f}"


def _range_text(d: pd.DataFrame, keys: tuple[str, ...], kind: str) -> tuple[str, float, float]:
    lo, hi, wlo, whi = _lo_hi(d, keys)
    if kind == "absmax":
        return f"{max(abs(lo), abs(hi)):.2f} ({lo:+.2f} to {hi:+.2f})", lo, hi
    if kind == "max":
        return f"at most {hi:.2f} ({whi})", lo, hi
    if kind == "min":
        return f"at least {lo:.2f} ({wlo})", lo, hi
    if any(k.startswith(("eps", "scpb_eps", "omega")) for k in keys):
        return f"{lo:+.2f} ({wlo}) to {hi:+.2f} ({whi})", lo, hi
    return f"{lo:.2f} ({wlo}) to {hi:.2f} ({whi})", lo, hi


def theory_md(fams: dict[str, pd.DataFrame]) -> list[str]:
    """Part A1 of numbers_v46b.md."""
    d8 = theory_values(fams, LABELS8)
    six = {lb.label for lb in v3b.LABELS}
    d6, de = d8[d8["label"].isin(six)], d8[d8["label"].isin(SECOND)]
    L = ["## A1. Theoretical accounting table with the two European years added (evidence/E18_family_<label>.csv)", "",
         "### 1. Reproduction of the current statements of the main text (six groups × two predictors; the paragraph 'Easiness gap.' of 07_experiments.tex and its % Sources comment)", "",
         "| # | statement in the main text | source (section quantity / name / stat) | computed on six groups | reproduced |", "|---|---|---|---|---|"]
    for cid, text, src, got, ok in claims(d6):
        L.append(f"| {cid} | {text} | {src} | {got} | {'yes' if ok else 'no'} |")
    L += ["", "### 2. The same quantities on eight groups, and on the two European years only", "",
          "| # | statement in the main text | computed on eight groups | does the statement hold as written on eight groups |", "|---|---|---|---|"]
    for cid, text, _src, got, ok in claims(d8):
        L.append(f"| {cid} | {text} | {got} | {'yes' if ok else 'no'} |")
    L += ["", "Ranges compared item by item (six groups / eight groups / two European years only; 'beyond' = an end point of the eight groups lies beyond that of the six groups):", "",
          "| quantity | six groups | eight groups | two European years | beyond the six-group range |", "|---|---|---|---|---|"]
    for text, keys, kind in METRICS:
        s6, lo6, hi6 = _range_text(d6, keys, kind)
        s8, lo8, hi8 = _range_text(d8, keys, kind)
        se, _loe, _hie = _range_text(de, keys, kind)
        if kind == "absmax":
            beyond = max(abs(lo8), abs(hi8)) > max(abs(lo6), abs(hi6))
        else:
            beyond = (kind in ("range", "min") and lo8 < lo6) or (kind in ("range", "max") and hi8 > hi6)
        L.append(f"| {text} | {s6} | {s8} | {se} | {'**beyond**' if beyond else 'no'} |")
    margin = int(sum((de[k] >= 0).sum() for k in ("c1a_margin_hcp", "c1a_margin_gw")))
    eea_scpb = ", ".join(f"{r['name']} {r['scpb_eps']:.2f} (one decimal {r['scpb_eps']:.1f})"
                        for _i, r in de[de["base"] == "krg"].iterrows())
    L += ["", f"Corollary 1(a) on the two European years: cells with margin ≥ 0 {margin}/{2 * len(de)}.", "",
          f"Mean easiness gap of Split CP on the two European years (kriging, `scpb@pairs` eps_bar): {eea_scpb}.", "",
          "Two European years by year and by predictor (percentage points):", "",
          ("| data | predictor | Split CP ε̄ | HCP-R ε̄ | GapCal-RW ε̄ | GapCal ε̄ (readings) | ω HCP-R | ω "
           "GapCal-RW | ω GapCal | GapCal A^π | GapCal ℓ̄ |"), "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _i, r in de.iterrows():
        vals = [f"{r[k]:+.2f}" for k in ("scpb_eps", *EPS3, *OMEGA3)] + [f"{r['A_mstar']:.2f}", f"{r['l_mstar']:.2f}"]
        L.append(f"| {r['name']} | {r['base']} | " + " | ".join(vals) + " |")
    L += ["", ("| data | predictor | 1(a) margin HCP-R / GapCal-RW | eps_min | tolerance | actual − "
               "lower_sharp | 1(b) first term | second term | lower | actual − lower |"), "|---|---|---|---|---|---|---:|---:|---:|---:|"]
    for _i, r in de.iterrows():
        pair = [" / ".join(f"{r[f'c1a_{s}_{n}']:+.2f}" if s == "margin" else f"{r[f'c1a_{s}_{n}']:.2f}"
                           for n in ("hcp", "gw")) for s in ("margin", "eps_min", "tolerance", "gap")]
        L.append(f"| {r['name']} | {r['base']} | " + " | ".join(pair) + " | "
                 + " | ".join(f"{r[k]:.2f}" for k in ("c1b_term1", "c1b_term2", "c1b_lower", "c1b_gap")) + " |")
    e24k = d8[(d8["label"] == "eea2024") & (d8["base"] == "krg")].iloc[0]
    L += ["", "### 3. Worked example for EEA 2024, kriging (identity_W of section 8, reading weights)", "",
          "| rule | name | A | l_bar | eps_bar | omega | A = l − ε̄ + ω | as read by the authors | agree |", "|---|---|---:|---:|---:|---:|---|---|---|"]
    for rule, name, pre in (("Split CP", "scpb@pairs", "scpb"), ("GapCal", "mstar@pairs", "mstar")):
        if pre == "scpb":
            a, lb_, eps, om = e24k["scpb_A"], e24k["scpb_l"], e24k["scpb_eps"], e24k["scpb_omega"]
        else:
            a, lb_, eps, om = e24k["A_mstar"], e24k["l_mstar"], e24k["eps_mstar"], e24k["omega_mstar"]
        text = identity_text(a, lb_, eps, om)
        L.append(f"| {rule} | `{name}` | {a:.4f} | {lb_:.4f} | {eps:+.4f} | {om:+.4f} | {text} | "
                 f"{GIVEN_EXAMPLE[name]} | {'yes' if text == GIVEN_EXAMPLE[name] else 'no'} |")
    return [*L, ""]


# ----------------------------------------------------------------------------- numbers_v46b.md, part A2


def months_rows(runs_root: Path, lag_root: Path) -> tuple[list[dict[str, object]], bool]:
    """GapCal-RW (paper_tables_e24.GW_VARIANT) of every column of tab_eea_months.tex, both predictors.

    Returns:
        (rows with base, header, mean, lo, hi in %, nominal, cell string), whether the lag columns are present.

    Raises:
        SelfCheckError: As paper_tables_e24.column_stats.
    """
    import paper_tables_e24 as e24

    cols, with_lag = e24.months_columns(runs_root, lag_root)
    rows: list[dict[str, object]] = []
    for c in cols:
        stats = e24.column_stats(c, e24.N_COUNTRIES)
        for base, _label in e24.BASES:
            mean, lo, hi = stats[(base, e24.GW_VARIANT)]
            rows.append({"base": base, "header": c.header, "rule": c.rule, "block": c.block, "mean": 100 * mean,
                         "lo": 100 * lo, "hi": 100 * hi, "nominal": e24.is_nominal(mean, hi),
                         "cell": e24.fmt_cov(mean, hi)})
    return rows, with_lag


def table_cells(months_tex: str, comment: str) -> dict[str, list[str]]:
    """Panel (Kriging predictor / Linear predictor) -> cells of the row with the trailing comment."""
    out: dict[str, list[str]] = {}
    panel = ""
    for ln in months_tex.splitlines():
        if ln.startswith(r"\multicolumn") and r"\emph{" in ln:
            panel = ln.split(r"\emph{")[1].split("}")[0]
        elif ln.endswith(f"% {comment}"):
            out[panel] = ln.split(" \\\\ % ")[0].split(" & ")[1:]
    return out


def months_md(runs_root: Path, lag_root: Path, months_tex: str) -> tuple[list[str], list[str]]:
    """Part A2 of numbers_v46b.md and its check lines.

    Raises:
        SelfCheckError: The GapCal-RW rows of tab_eea_months.tex differ from the recomputed cells.
    """
    import paper_tables_e24 as e24

    rows, with_lag = months_rows(runs_root, lag_root)
    in_tab = table_cells(months_tex, e24.GW_VARIANT)
    panel = dict(e24.BASES)
    n = 0
    for base, _p in e24.BASES:
        mine = [str(r["cell"]) for r in rows if r["base"] == base]
        if in_tab.get(panel[base]) != mine:
            raise SelfCheckError(f"tab_eea_months.tex {base} GapCal-RW: {in_tab.get(panel[base])} != {mine}")
        n += len(mine)
    L = ["## A2. GapCal-RW of the European monthly table (`gam_t_global_f01_gw`, group e17fam; tab_eea_months.tex)", "",
         ("EEA 2024, each of the 23 countries held out once; reading as in code/paper_tables_e24.py (read_variants, t 95% interval, nominal = "
          f"mean ≥ 89 and upper end ≥ 90). Month columns = segments 2–6 of rule R ({runs_root}/R_b2..R_b6); 3 mo., 5 mo. = rule L, calibrated "
          f"in July (segment 1), tested on segments 4 and 6 ({lag_root}/L_b4, L_b6)" + ("." if with_lag else "; the two columns of rule L did not finish and are not in the table.")), "",
         "| predictor | column | coverage % | t 95% interval | nominal | cell in the table | as read by the authors | agree |", "|---|---|---:|---|---|---|---|---|"]
    for r in rows:
        given, same = "", ""
        if r["base"] == "krg" and r["header"] in GIVEN_MONTHS_KRG:
            g_mean, g_lo, g_hi, g_nom = GIVEN_MONTHS_KRG[str(r["header"])]
            given = f"{g_mean:.2f}" + (f" [{g_lo:.2f}, {g_hi:.2f}]" if g_lo is not None else "") + (
                ", nominal" if g_nom else ", not reached")
            ok = f"{r['mean']:.2f}" == f"{g_mean:.2f}" and bool(r["nominal"]) == g_nom
            if g_lo is not None and g_hi is not None:
                ok = ok and f"{r['lo']:.2f}" == f"{g_lo:.2f}" and f"{r['hi']:.2f}" == f"{g_hi:.2f}"
            same = "yes" if ok else "no"
        L.append(f"| {r['base']} | {r['header']} | {r['mean']:.2f} | [{r['lo']:.2f}, {r['hi']:.2f}] | "
                 f"{'yes' if r['nominal'] else 'no'} | {r['cell']} | {given} | {same} |")
    return [*L, ""], [f"tab_eea_months.tex: the {n} GapCal-RW cells equal the recomputed ones"]


def numbers_md(evidence: Path, runs_root: Path, lag_root: Path, months_tex: Path, command: str) -> str:
    """The text of numbers_v46b.md.

    Raises:
        SelfCheckError: A check failed.
        FileNotFoundError: An input is missing.
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    fams, ks = load8(evidence)
    _w, chk_w = frame_w(fams, LABELS8)
    _e, chk_e = frame_e(fams, LABELS8)
    a2, chk_m = months_md(runs_root, lag_root, months_tex.read_text(encoding="utf-8"))
    head = ["# Number list of version 4.6b (" + stamp + ")", "",
            (f"Generating command: `{command}` (code/paper_tables_w_eea.py). Unit: percentage points, two decimals (unless noted otherwise); "
             "'six groups' = AQI-437, AQS 2023, AURN 2023, AQS 2024, AQS 2022, AURN 2024, 'eight groups' adds EEA 2024 and EEA 2025; two "
             "predictors per group (krg kriging, lr linear). The bracket after a range gives the cell at which the end point is reached."), "",
            ("The three whole-region rules 'each with its own weights': HCP-R and GapCal-RW "
             "use equal region weights (identity_E of section 6, `hcp`, `gw`), GapCal uses "
             "reading weights (identity_W of section 8, `mstar@pairs`), the same as the "
             "weight column of tab_accounting_w_all.tex."), ""]
    tail = ["## Checks", "", *(f"- {s}" for s in (*chk_w, *chk_e, *chk_m)),
            "- K: " + ", ".join(f"{lb.name} {ks[lb.label]}" for lb in LABELS8), ""]
    return "\n".join([*head, *theory_md(fams), *a2, *tail])


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 2 an input is missing or --out-dir is the evidence directory; 3 a self-check failed (nothing
        written).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help=", ".join(OUTPUTS))
    p.add_argument("--out-dir", type=Path, default=ROOT / "paper/tables/v3")
    q = sub.add_parser("numbers", help="numbers_v46b.md")
    q.add_argument("--out", type=Path, default=ROOT / "paper/tables/v3/numbers_v46b.md")
    q.add_argument("--runs-root", type=Path, default=Path("runs/e23_eea"))
    q.add_argument("--lag-root", type=Path, default=Path("runs/e24_eea_lag"))
    for x in (p, q):
        x.add_argument("--evidence", type=Path, default=ROOT / "evidence")
        x.add_argument("--tables", type=Path, default=ROOT / "paper/tables/v3", help="existing tables (read only)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/paper_tables_w_eea.py", *(argv if argv is not None else sys.argv[1:])])
    target = args.out_dir if args.cmd == "build" else args.out.parent
    if target.resolve() == args.evidence.resolve():
        logger.error("%s is read only", target)
        return 2
    try:
        if args.cmd == "build":
            for line in build(args.evidence, args.tables, args.out_dir, command):
                logger.info("check: %s", line)
        else:
            text = numbers_md(args.evidence, args.runs_root, args.lag_root, args.tables / "tab_eea_months.tex",
                              command)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
            logger.info("wrote %s", args.out)
    except FileNotFoundError as exc:
        logger.error("input missing: %s", exc)
        return 2
    except SelfCheckError as exc:
        logger.error("self-check failed, nothing written: %s", exc)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
