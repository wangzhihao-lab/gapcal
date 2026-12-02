"""Weighted accounting tables (read only; no experiment is run): readings-weighted and region-weighted rules side by side.

Inputs: the six evidence/E18_family_<label>.csv (code/e18_family_report.py) and their .md (for K). Each table group
has four rows, columns l-bar, eps-bar, omega, A in percentage points:

* Split CP, weights "readings": section 8, identity_W, name scpb@pairs (stats l_bar, eps_bar, omega, actual).
* GapCal, weights "readings": section 8, identity_W, name mstar@pairs.
* HCP-R (dagger), weights "regions": section 6, identity_E, name hcp (stats mixture_at_threshold, eps_bar,
  delta_own, actual).
* GapCal-RW, weights "regions": section 6, identity_E, name gw.

K is read with paper_tables_v3b.read_k ("K+1 = n" of the .md head, checked against the pac_rank stats and the
deployments of section 5), never written by hand.

Outputs (--out-dir, default paper/tables/v3; no other file is written):

* tab_accounting_w.tex: main text, kriging predictor (base krg), AQI-437 (aqi437_2023), AQS 2024 (aqs_pm25_y2024),
  AURN 2024 (aurn_pm25_aurn2024).
* tab_accounting_w_all.tex: supplement, the six network-years, kriging and linear predictors side by side ($^{\\ast}$
  = data not used before the method was frozen, as in tab_accounting_all.tex).
* accounting_w.csv: every number of the two tables (long: label, base, rule, weights, section, quantity, name,
  stat, value; stats l_bar, eps_bar, omega, A, residual).

Self-checks (exit 3, nothing written): every value present and finite; the stored residual and
|A - (l_bar - eps_bar + omega)| below 5e-10; the three rounded terms (pp, two decimals) add up to A within 0.015 pp.
Exit 2 when an input is missing.

Run (from the project root):
    .venv/bin/python -I code/paper_tables_w.py build --out-dir paper/tables/v3

"""

from __future__ import annotations

import argparse
import logging
import math
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import paper_tables_v3b as v3b

__all__ = ["ROWS", "SelfCheckError", "WRow", "build", "frame", "main", "render_all", "render_main"]

logger = logging.getLogger(__name__)

TOL_RES = 5e-10
TOL_ROUND = 0.015
SLACK = 1e-9
BASES = ("krg", "lr")
MAIN_LABELS = ("aqi437_2023", "aqs_pm25_y2024", "aurn_pm25_aurn2024")
STATS = ("l_bar", "eps_bar", "omega", "A")
OUTPUTS = ("tab_accounting_w.tex", "tab_accounting_w_all.tex", "accounting_w.csv")
SelfCheckError = v3b.SelfCheckError


@dataclass(frozen=True)
class WRow:
    """One rule row of the weighted accounting tables.

    Attributes:
        rule: LaTeX text of the Rule column.
        weights: Weights column ("readings" or "regions").
        section: Section of the E18_family report.
        quantity: Quantity of the long table.
        name: Name of the long table.
        stats: Report stat of l_bar, eps_bar, omega, A, residual (in that order).
    """

    rule: str
    weights: str
    section: int
    quantity: str
    name: str
    stats: tuple[str, str, str, str, str]


_W8 = ("l_bar", "eps_bar", "omega", "actual", "residual")
_E6 = ("mixture_at_threshold", "eps_bar", "delta_own", "actual", "residual")
ROWS: tuple[WRow, ...] = (
    WRow("Split CP", "readings", 8, "identity_W", "scpb@pairs", _W8),
    WRow(r"\GapCal{}", "readings", 8, "identity_W", "mstar@pairs", _W8),
    WRow("HCP-R" + v3b.DAG, "regions", 6, "identity_E", "hcp", _E6),
    WRow(r"\GapCal{}-RW", "regions", 6, "identity_E", "gw", _E6),
)


def frame(fams: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Long table of every number of the two tables, after the self-checks.

    Args:
        fams: {label: E18_family long table}.

    Returns:
        (long table, check lines).

    Raises:
        SelfCheckError: A value is missing, a residual is too large, or the rounded terms do not add up.
    """
    rows: list[dict[str, object]] = []
    worst = {"res": 0.0, "sum": 0.0, "round": 0.0}
    for lb in v3b.LABELS:
        fam = fams[lb.label]
        for base in BASES:
            for r in ROWS:
                vals = [v3b.fam_value(fam, r.section, base, r.quantity, r.name, s) for s in r.stats]
                where = f"{lb.label} {base} {r.name}"
                if not all(math.isfinite(x) for x in vals):
                    raise SelfCheckError(f"{where}: missing or non-finite value {vals}")
                lbar, eps, om, a, res = vals
                d_sum = abs(a - (lbar - eps + om))
                d_round = abs(round(100 * lbar, 2) - round(100 * eps, 2) + round(100 * om, 2) - 100 * a)
                worst = {"res": max(worst["res"], abs(res)), "sum": max(worst["sum"], d_sum),
                         "round": max(worst["round"], d_round)}
                if abs(res) >= TOL_RES or d_sum >= TOL_RES:
                    raise SelfCheckError(f"{where}: residual {res:.3g}, |A - (l - eps + omega)| {d_sum:.3g}")
                if d_round > TOL_ROUND + SLACK:
                    raise SelfCheckError(f"{where}: rounded terms differ from A by {d_round:.4f} pp")
                for stat, v in zip((*STATS, "residual"), vals, strict=True):
                    rows.append({"label": lb.label, "base": base, "rule": r.rule, "weights": r.weights,
                                 "section": r.section, "quantity": r.quantity, "name": r.name, "stat": stat,
                                 "value": v})
    checks = [(f"{len(rows) // 5} rule rows (6 labels x 2 bases x {len(ROWS)}); max |residual| {worst['res']:.3g}, "
               f"max |A - (l - eps + omega)| {worst['sum']:.3g} (tol {TOL_RES:g}); max |rounded sum - A| "
               f"{worst['round']:.4f} pp (tol {TOL_ROUND})")]
    return pd.DataFrame(rows), checks


def _cells(acc: pd.DataFrame, label: str, base: str, r: WRow) -> list[str]:
    sel = acc[(acc["label"] == label) & (acc["base"] == base) & (acc["name"] == r.name)].set_index("stat")["value"]
    return [v3b.num(sel["l_bar"]), v3b.sgn(sel["eps_bar"]), v3b.sgn(sel["omega"]), v3b.num(sel["A"])]


def _group(lb: v3b.Label, k: int, star: bool) -> str:
    return f"{lb.name}{v3b.AST if star and lb.new else ''} ({lb.unit}, $K={k}$)"


def render_main(acc: pd.DataFrame, ks: dict[str, int], base: str = "krg") -> list[str]:
    """Main-text table: the three networks of MAIN_LABELS x four rules, one predictor."""
    out = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
           r"Rule & Weights & $\bar\ell$ & $\bar\varepsilon$ & $\omega$ & $A^{\pi}$ \\", r"\midrule"]
    for i, key in enumerate(MAIN_LABELS):
        if i:
            out.append(r"\addlinespace")
        out.append(rf"\multicolumn{{6}}{{@{{}}l}}{{{_group(v3b.LABEL_OF[key], ks[key], star=False)}}} \\")
        for r in ROWS:
            out.append(" & ".join([r.rule, r.weights, *_cells(acc, key, base, r)]) + f" \\\\ % {key} {r.name}")
    return [*out, r"\bottomrule", r"\end{tabular}"]


def render_all(acc: pd.DataFrame, ks: dict[str, int]) -> list[str]:
    """Supplement table: six network-years x four rules, kriging and linear predictors side by side."""
    out = [r"\begin{tabular}{@{}ll*{8}{r}@{}}", r"\toprule",
           r" & & \multicolumn{4}{c}{Kriging predictor} & \multicolumn{4}{c}{Linear predictor} \\",
           r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}",
           (r"Rule & Weights & $\bar\ell$ & $\bar\varepsilon$ & $\omega$ & $A^{\pi}$ & $\bar\ell$ & $\bar\varepsilon$ & "
            r"$\omega$ & $A^{\pi}$ \\"), r"\midrule"]
    for i, lb in enumerate(v3b.LABELS):
        if i:
            out.append(r"\addlinespace")
        out.append(rf"\multicolumn{{10}}{{@{{}}l}}{{{_group(lb, ks[lb.label], star=True)}}} \\")
        for r in ROWS:
            cells = [*_cells(acc, lb.label, "krg", r), *_cells(acc, lb.label, "lr", r)]
            out.append(" & ".join([r.rule, r.weights, *cells]) + f" \\\\ % {lb.label} {r.name}")
    return [*out, r"\bottomrule", r"\end{tabular}"]


def build(evidence: Path, out_dir: Path, command: str) -> list[str]:
    """Read, check, then write the three outputs.

    Returns:
        The check lines.

    Raises:
        SelfCheckError: A self-check failed (nothing written).
        FileNotFoundError: An E18_family csv or md is missing.
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    fams = v3b.load_family(evidence)
    ks = {lb.label: v3b.read_k(v3b.k_text(evidence, lb.label),
                               fams[lb.label], lb.label) for lb in v3b.LABELS}
    acc, checks = frame(fams)
    checks.append("K: " + ", ".join(f"{lb.name} {ks[lb.label]}" for lb in v3b.LABELS))
    src = ("% percentage points; A = l-bar - eps-bar + omega; readings = units weighted by their valid pairs (E18_family "
           "section 8, identity_W, <rule>@pairs), regions = equal unit weights (section 6, identity_E)")
    head = [f"% generated {stamp} by: {command}", src]
    files = {
        "tab_accounting_w.tex": "\n".join([*head[:1], "% base krg", *head[1:], *render_main(acc, ks)]) + "\n",
        "tab_accounting_w_all.tex": "\n".join([*head, "% $^{\\ast}$ = data not used before the method was frozen",
                                               *render_all(acc, ks)]) + "\n",
        "accounting_w.csv": acc.to_csv(index=False, float_format="%.17g"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:
        (out_dir / name).write_text(files[name], encoding="utf-8")
    logger.info("wrote %s to %s", ", ".join(OUTPUTS), out_dir)
    return checks


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 2 an input is missing; 3 a self-check failed (nothing written).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="tab_accounting_w.tex, tab_accounting_w_all.tex, accounting_w.csv")
    p.add_argument("--out-dir", type=Path, default=ROOT / "paper/tables/v3")
    p.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/paper_tables_w.py", *(argv if argv is not None else sys.argv[1:])])
    if args.out_dir.resolve() == args.evidence.resolve():
        logger.error("--out-dir %s is read only", args.out_dir)
        return 2
    try:
        for line in build(args.evidence, args.out_dir, command):
            logger.info("check: %s", line)
    except FileNotFoundError as exc:
        logger.error("input missing: %s", exc)
        return 2
    except SelfCheckError as exc:
        logger.error("self-check failed, nothing written: %s", exc)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
