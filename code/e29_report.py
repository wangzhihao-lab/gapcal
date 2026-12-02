"""E29 report: IGNNK with the competitors that calibrate the predictor's residuals (plan/E28_E30_design.md 2).

Read only; nothing is run. Added after the confirmation (post hoc). Numbers only, plus the branch of the reading that
was written before the run (design 2, items 1-3), quoted from the design file (checked verbatim).

Inputs:
* --runs-root (default runs/e29_ignnk_opp): <year>/<block>/ of code/e29_ignnk_opp.py run (year y2024 = AQS 2024
  whole-state hold-outs, aurn2024 = AURN 2024 whole-region hold-outs; one deployment per block).
* --e22-root (default runs/e22_deep): E22's outputs of the same blocks (the reproduction gate is re-checked on every
  deployment: rows of e29_ignnk_opp.GATE_VARIANTS, cov, width and is with a relative difference <= 1e-9, n_pairs
  equal).
* Expected deployments from the split directories (cloud/make_jobs_e22.cell_range).

Completeness (all must hold, else exit 1 and nothing written; --allow-incomplete writes what is present, marked
incomplete, and is refused with exit 2 under evidence/ or paper/): every expected deployment once, failures.csv empty,
every variant of e29_ignnk_opp.OUTPUT_VARIANTS with n_unobserved rows, the graph record of every config*.json
(code/e22_deep_conf.graph_problems), and the gate on every deployment.

Numbers per set and row, with the functions of the paper's administrative tables (as code/e22_report.py): per
deployment code/e11_vs_opponents.e11_frame (pooled coverage; unbounded intervals count as covering; unbounded share =
share of the valid pairs on targets with an infinite width; width and interval score over the bounded targets), then
code/e20_report.summarize: deployment-mean coverage with t 95% interval, nominal (e11_dev._nominal: mean >= 89% and
upper end >= 90%), comparable (unbounded share <= e11_vs_opponents.INF_SHARE_MAX and a finite interval score), the
paired interval-score ratio row / GapCal (geometric mean, exp of the t 95% interval of the log ratios). Lower =
ratio upper end < 1, higher = lower end > 1, else tied (code/e17_tally.py). The verdict counts the 15 competitors
(Split CP = loo_global_sc and e29_ignnk_opp.OPP_VARIANTS); GapCal-RW and GapCal-R are shown, not counted.

Outputs: --out-dir/E29_ignnk_opp.md, .csv (one line per set x row) and .sha256 (of the two).

Run after the 58 jobs (from the project root):
    .venv/bin/python -I code/e29_report.py

"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_vs_opponents as vo
import e13_deep_report as r13
import e20_report as e20r
import e22_report as r22
import e29_ignnk_opp as e29
import make_jobs_e22 as mj

__all__ = ["OPPONENTS", "READING", "SetOut", "analyse", "gate_check", "main", "verdict"]

logger = logging.getLogger(__name__)

OUT_STEM = "E29_ignnk_opp"
REF = "gam_t_global_f01"
OPPONENTS: tuple[str, ...] = ("loo_global_sc", *e29.OPP_VARIANTS)
SHOWN: tuple[str, ...] = (REF, *OPPONENTS, *e29.GAPCAL_VARIANTS)
DESIGN = ROOT / "plan" / "E28_E30_design.md"
# the reading of design section 2, written before the run (checked verbatim against DESIGN)
READING: dict[int, str] = {
    1: ("On neither data set is a competitor 'nominal, comparable, interval "
        "score significantly lower than GapCal' → Section VII-G gets one "
        "sentence: with the IGNNK predictor, none of the competitors that "
        "calibrate the predictor's residuals is nominal, comparable and "
        "significantly lower in interval score (post hoc; supplementary "
        "material). The IGNNK table of the supplementary material is "
        "extended to the full table."),
    2: "There is one → which, on which data set and by how much is written as it is into Section VII-G and the supplementary material, for the authors to decide (it concerns the statements on the advantage of GapCal).",
    3: "The coverage of GapCal itself was settled by E22 and is not read again here; 'for any predictor' is not changed by this item.",
}
NAN = float("nan")


@dataclass
class SetOut:
    """One set: expected deployments, problems, gate summary and the numbers per row."""

    spec: r22.SetSpec
    expected: list[int]
    problems: list[str]
    gate: list[str]
    cells: dict[str, dict[str, Any]]


def gate_check(t29: pd.DataFrame, t22: pd.DataFrame, deploys: Sequence[int]) -> tuple[list[str], list[str]]:
    """The reproduction gate on every deployment of a set.

    Returns:
        (problems, summary lines with the largest relative difference per variant and column).
    """
    key = e29.TARGET_KEY
    a = t29[t29["variant"].isin(e29.GATE_VARIANTS)]
    b = t22[t22["variant"].isin(e29.GATE_VARIANTS) & t22["deploy"].isin(list(deploys))]
    m = a.merge(b, on=key, how="outer", suffixes=("_new", "_old"), indicator=True)
    probs: list[str] = []
    lines: list[str] = []
    if (m["_merge"] != "both").any():
        probs.append(f"Gate: {int((m['_merge'] != 'both').sum())} rows do not match (E29 {len(a)} rows, E22 {len(b)} rows)")
        return probs, lines
    if not (m["n_pairs_new"] == m["n_pairs_old"]).all():
        probs.append("Gate: n_pairs differ")
    for var in e29.GATE_VARIANTS:
        sel = m[m["variant"] == var]
        parts = []
        for col in e29.GATE_COLUMNS:
            rd = e29._rel_diff(sel[f"{col}_new"].to_numpy(), sel[f"{col}_old"].to_numpy())
            mx = float(rd.max()) if rd.size else 0.0
            if mx > e29.REL_TOL:
                probs.append(f"Gate: {var} {col} largest relative difference {mx:.3g} > {e29.REL_TOL:g}")
            parts.append(f"{col} {mx:.3g}")
        lines.append(f"`{var}`: {sel['deploy'].nunique()} deployments, {len(sel)} rows, largest relative difference {', '.join(parts)}")
    return probs, lines


def completeness(ld: r13.Loaded, dirs: Sequence[Path], sp: r22.SetSpec, expected: Sequence[int]) -> list[str]:
    """Every way the outputs of one set fall short (empty: complete), the gate excluded."""
    import e22_deep_conf as edc

    name, ds = sp.block.name, sp.block.dataset
    probs = list(ld.problems)
    have = {int(r.deploy) for r in ld.deploy.itertuples()} if len(ld.deploy) else set()
    miss = sorted(set(expected) - have)
    if miss:
        probs.append(f"{name}: deployments missing {r13._ranges(miss)} ({len(miss)})")
    probs += [f"{name}: extra deployment #{d}" for d in sorted(have - set(expected))]
    for cd in dirs:
        probs += [f"{name}: block {cd.name} graph rule: {p}" for p in edc.graph_problems(cd, ds)]
    probs += [f"{name}: failures.csv #{r.deploy}: {str(r.error)[:200]}" for r in ld.failures.itertuples()]
    t = ld.targets
    counts = t.groupby(["deploy", "variant"]).size() if len(t) else pd.Series(dtype=int)
    for r in ld.deploy.itertuples() if len(ld.deploy) else []:
        if str(r.fold_by) != e29.FOLD_BY or str(r.base) != e29.BASE:
            probs.append(f"{name} #{int(r.deploy)}: fold_by {r.fold_by}, base {r.base}")
        for v in e29.OUTPUT_VARIANTS:
            if int(counts.get((int(r.deploy), v), 0)) != int(r.n_unobserved):
                probs.append(f"{name} #{int(r.deploy)}: variant {v} {int(counts.get((int(r.deploy), v), 0))} rows, "
                             f"n_unobserved {int(r.n_unobserved)}")
    return probs


def _sig(lo: float, hi: float) -> str:
    """lower / tied / higher of the ratio interval (e17_tally), "" without one."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return ""
    return "lower" if hi < 1.0 else "higher" if lo > 1.0 else "tied"


def analyse(t: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Numbers of every SHOWN row of one set (e20_report.summarize on e11_vs_opponents.e11_frame rows)."""
    if t.empty:
        return {}
    frame = vo.e11_frame(t.drop(columns=[c for c in ("split", "chunk") if c in t]), list(SHOWN))
    ref = frame[frame["method"] == REF]
    out: dict[str, dict[str, Any]] = {}
    for var in SHOWN:
        rows = frame[frame["method"] == var]
        rec: dict[str, Any] = dict(e20r.summarize(rows, ref, var == REF, set()))
        rec["reached"] = r22._reached(rec)
        rec["sig"] = "" if var == REF else _sig(float(rec["ratio_lo"]), float(rec["ratio_hi"]))
        out[var] = rec
    return out


def verdict(results: Sequence[SetOut]) -> tuple[int, list[str]]:
    """Branch of the reading: 1 when no competitor is nominal, comparable and significantly lower on either set."""
    hits = [(r.spec.block.name, v, r.cells[v]) for r in results for v in OPPONENTS
            if v in r.cells and r.cells[v].get("reached") == 1.0 and r.cells[v].get("sig") == "lower"]
    lines = [f"{s}: {e29.LABELS[v][0]} (`{v}`) interval-score ratio {c['ratio_gm']:.3f} [{c['ratio_lo']:.3f}, "
             f"{c['ratio_hi']:.3f}], mean coverage {100 * c['cov_mean']:.2f}%" for s, v, c in hits]
    return (2 if hits else 1), lines


def _pc(x: object) -> str:
    v = float(x)  # type: ignore[arg-type]
    return "—" if not math.isfinite(v) else f"{100 * v:.2f}"


def _yn(x: object) -> str:
    v = float(x)  # type: ignore[arg-type]
    return "—" if not math.isfinite(v) else ("yes" if v == 1.0 else "no")


def render_md(results: Sequence[SetOut], branch: int, hits: list[str], command: str, stamp: str,
              reading_ok: dict[int, bool], incomplete: bool) -> list[str]:
    """Markdown report (numbers and the branch only)."""
    md = [f"# E29: IGNNK predictor with the full set of competitors (AQS 2024 whole states, AURN 2024 whole regions, nominal 90%){' (incomplete)' if incomplete else ''}", "",
          f"Generated {stamp}. Command: `{command}`", "", "## Completeness and reproduction gate", ""]
    for r in results:
        md.append(f"- {r22.set_title(r.spec)}: {len(r.expected)} deployments expected; {len(r.problems)} problems.")
        md += [f"  - {p}" for p in r.problems[:20]]
        md += [f"  - Reproduction gate (row by row against `runs/e22_deep`): {g}" for g in r.gate]
    md += ["", "## Convention", "",
           "- Added after the confirmation (post hoc); not a confirmation. Settings as in `plan/E28_E30_design.md` section 2; driver `code/e29_ignnk_opp.py`.",
           ("- Per deployment `e11_vs_opponents.e11_frame`, per data set and row "
            "`e20_report.summarize`: nominal = deployment mean coverage ≥ 89% and upper end of the t "
            "95% interval ≥ 90%; comparable = share of unbounded intervals ≤ 5% and a finite interval "
            "score; interval-score ratio = the row ÷ GapCal, paired by deployment, geometric mean and "
            "the exponential of the t 95% interval of the logs; significantly lower = upper end of the "
            "interval < 1. Unbounded intervals count as covering."),
           "- The reading counts only the 15 competitors (Split CP and the rows with the role competitor below); GapCal-RW and GapCal-R are listed with their numbers only.", ""]
    head = ("| Data | Method (code name) | Role | Deployments | Mean coverage "
            "% [t 95%] | Nominal | Unbounded share % | Comparable | "
            "Interval-score ratio ÷ GapCal [95%] | Against GapCal |")
    for r in results:
        md += [f"## {r22.set_title(r.spec)}", "", head, "|:--|:--|:--|--:|--:|:--|--:|:--|--:|:--|"]
        for v in SHOWN:
            c = r.cells.get(v)
            if c is None:
                continue
            role = "reference" if v == REF else "competitor" if v in OPPONENTS else "GapCal variant"
            gm, lo, hi = (float(c[k]) for k in ("ratio_gm", "ratio_lo", "ratio_hi"))
            ratio = ("1" if v == REF else "—" if not math.isfinite(gm) else f"{gm:.3f} ({int(c['ratio_n'])})"
                     if not (math.isfinite(lo) and math.isfinite(hi)) else
                     f"{gm:.3f} [{lo:.3f}, {hi:.3f}] ({int(c['ratio_n'])})")
            md.append(f"| {r.spec.block.name} | {e29.LABELS[v][0]} (`{v}`) | {role} | {int(c['n_deploy'])} | "
                      f"{_pc(c['cov_mean'])} [{_pc(c['cov_lo'])}, {_pc(c['cov_hi'])}] | {_yn(c['nominal'])} | "
                      f"{_pc(c['inf_share'])} | {_yn(c['judged'])} | {ratio} | {c.get('sig') or '—'} |")
        md.append("")
    md += ["## Which item of the reading written beforehand the numbers fall under", ""]
    md.append(f"- The numbers fall under item {branch}. Wording: “{READING[branch]}”")
    md += [f"  - {h}" for h in hits]
    md.append(f"- Wording of item 3: “{READING[3]}”")
    bad = [k for k, ok in reading_ok.items() if not ok]
    if bad:
        md.append(f"- Note: the quotation of item {bad} is not found verbatim in `{DESIGN.relative_to(ROOT)}`.")
    return md


CSV_COLUMNS = ["set", "set_name", "dataset", "variant", "label", "code_name", "role", "n_deploy", "cov_mean", "cov_lo",
               "cov_hi", "nominal", "below85", "inf_share", "judged", "reached", "is", "width", "ratio_gm", "ratio_lo",
               "ratio_hi", "ratio_n", "sig", "complete"]


def long_table(results: Sequence[SetOut]) -> pd.DataFrame:
    """One line per set x row."""
    rows = []
    for r in results:
        for v in SHOWN:
            c = r.cells.get(v)
            if c is None:
                continue
            rows.append({"set": r.spec.year, "set_name": r.spec.block.name, "dataset": r.spec.block.dataset,
                         "variant": v, "label": e29.LABELS[v][0], "code_name": e29.LABELS[v][1],
                         "role": "reference" if v == REF else "opponent" if v in OPPONENTS else "gapcal_variant",
                         **{k: c.get(k, NAN) for k in CSV_COLUMNS[7:-1]}, "complete": not r.problems})
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def run(args: argparse.Namespace) -> int:
    """Load, check, compute and write."""
    results: list[SetOut] = []
    for sp in r22.SETS:
        expected = list(range(*mj.cell_range(sp.year)))
        ld, dirs = r22.load_set(args.runs_root, sp)
        probs = completeness(ld, dirs, sp, expected)
        old = r13.load_runs([args.e22_root / sp.year], sp.year)
        have = sorted({int(d) for d in ld.deploy["deploy"]}) if len(ld.deploy) else []
        g_probs, g_lines = gate_check(ld.targets, old.targets, have) if len(ld.targets) else (["Gate: no rows"], [])
        results.append(SetOut(sp, expected, probs + g_probs, g_lines, analyse(ld.targets)))
    problems = [p for r in results for p in r.problems]
    for p in problems:
        logger.error("%s", p)
    if problems and not args.allow_incomplete:
        logger.error("%d problems: nothing written (--allow-incomplete writes the report marked incomplete)", len(problems))
        return 1
    guarded = (ROOT / "evidence", ROOT / "paper")
    if problems and r22._under(args.out_dir, *guarded):
        logger.error("incomplete input: --allow-incomplete may not write under evidence/ or paper/; nothing written")
        return 2
    design = DESIGN.read_text(encoding="utf-8")
    reading_ok = {k: v in design for k, v in READING.items()}
    branch, hits = verdict(results)
    command = shlex.join([Path(sys.argv[0]).name if sys.argv else "e29_report.py", *args.argv])
    md = render_md(results, branch, hits, command, time.strftime("%Y-%m-%d %H:%M:%S"), reading_ok, bool(problems))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_md, p_csv = args.out_dir / f"{OUT_STEM}.md", args.out_dir / f"{OUT_STEM}.csv"
    p_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    long_table(results).to_csv(p_csv, index=False, float_format="%.10g")
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in (p_md, p_csv)]
    (args.out_dir / f"{OUT_STEM}.sha256").write_text("\n".join(sums) + "\n", encoding="utf-8")
    logger.info("wrote %s/%s.{md,csv,sha256}; branch %d; %d problems", args.out_dir, OUT_STEM, branch, len(problems))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0 written; 1 incomplete (nothing written); 2 incomplete output refused under evidence/ or paper/.
    """
    logging.basicConfig(level=logging.INFO, format="e29_report: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs" / "e29_ignnk_opp")
    p.add_argument("--e22-root", type=Path, default=ROOT / "runs" / "e22_deep")
    p.add_argument("--out-dir", type=Path, default=ROOT / "evidence")
    p.add_argument("--allow-incomplete", action="store_true")
    args = p.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
