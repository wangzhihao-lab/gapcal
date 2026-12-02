"""E30 report: KITS as the predictor on the AURN 2024 whole-region deployments (plan/E28_E30_design.md section 3).

Read only, nothing is run. Post hoc (added after the confirmation; the paper marks it so). The reading rule is design
3 items 1-3, written before the run; this script states which branch the numbers fall in and interprets nothing else.

Inputs: --runs-root (default runs/e30_kits/aurn2024): one block per deployment, aurn_pm25_cluster_<d>_<d+1>/, of
code/e30_kits_conf.py run (cloud job list cloud_status/jobs_e30_kits.txt); expected deployments --deploy-start ..
--deploy-end - 1 (default 1000-1011, splits/e17_conf_aurn2024_fam/meta.json).

Completeness (all must hold, else exit 1 and nothing written): every expected deployment in its own block, no other
block or deployment; every block passes code/e30_kits_conf.check_dir (failures.csv without rows, deploy.csv base kits,
fold_by mask, the official 300 epochs and 5120 windows per epoch, every output variant with n_unobserved rows, the
graph record of config.json equal to the rule recomputed from --data-dir, official KITS files at commit 957e201);
one virtual rule and one N rule over all blocks (both reported; their choice is not this script's).
--allow-incomplete writes over what is present, marked incomplete (dry runs, with --allow-override for shortened training);
both are refused (exit 2) when an output would go under evidence/ or paper/.

Rows (code/e30_kits_conf.METHODS): GapCal = gam_t_global_f01, GapCal-RW = gam_t_global_f01_gw, GapCal-R = fam_pac_t,
Split CP = loo_global_sc, Split CP (scaled) = loo_t_sc ("Split CP, learned scale" of the IGNNK table), HCP-R =
hcp_jk. Numbers per row through the functions of code/e22_report.py (nothing re-implemented): per deployment
e11_vs_opponents.e11_frame, then e20_report.summarize (deployment-mean coverage with t 95% interval, nominal =
e11_dev._nominal: mean >= 89% and upper end >= 90%, share below 85%, unbounded share, judged = at most 5% unbounded,
interval score over bounded targets, paired interval-score ratio row / GapCal with its t 95% interval of the logs),
and e20_report.pooled_interval (reading-weighted coverage, deployment bootstrap, seed crc32("e30|aurn2024|kits|
cov_pooled") % 2**32). "Reaches nominal" = nominal and judged (paper_tables_v3._cov).

Reading (design 3, before the run):
  item 1: GapCal reaches nominal and Split CP is not nominal;
  item 2: GapCal does not reach nominal;
  neither: GapCal reaches nominal and Split CP is nominal too (not written beforehand: reported, not read);
  item 3 = E29 items 1-2 on the opponents Split CP, Split CP (scaled), HCP-R: E29-1 when none is nominal, judged and
  has an interval-score ratio to GapCal with upper end < 1 (significantly lower); E29-2 otherwise (which, by how
  much). GapCal-RW and GapCal-R are variants of GapCal: their numbers are reported, they are not opponents here.
Fewer than two deployments with a result: no verdict.

Outputs: --out-dir/<stem>.md, <stem>.csv (one line per row) and <stem>.sha256 (sha256sum lines of the two).

Run after all jobs are pulled back and checked (from the project root):
    .venv/bin/python -I code/e30_report.py

"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import shlex
import sys
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e11_vs_opponents as vo
import e13_deep_report as r13
import e19_weighted_coverage as e19
import e20_report as e20r

__all__ = ["LINES", "OPPONENTS", "Line", "analyse", "completeness", "main", "readings", "render_md"]

logger = logging.getLogger(__name__)

NAN = float("nan")
SET_KEY = "aurn2024"
BASE = "kits"
DATASET = "aurn_pm25"
SCHEME = "cluster"
B_DEFAULT = 10000
REF = "GapCal"
OUT_STEM = "E30_kits_conf"
PROTECTED = ("evidence", "paper")


@dataclass(frozen=True)
class Line:
    """One row: label and variant of code/e30_kits_conf.py."""

    label: str
    variant: str


LINES: tuple[Line, ...] = (
    Line("GapCal", "gam_t_global_f01"), Line("GapCal-RW", "gam_t_global_f01_gw"), Line("GapCal-R", "fam_pac_t"),
    Line("Split CP", "loo_global_sc"), Line("Split CP (scaled)", "loo_t_sc"), Line("HCP-R", "hcp_jk"),
)
OPPONENTS: tuple[str, ...] = ("Split CP", "Split CP (scaled)", "HCP-R")


def _driver() -> Any:
    """code/e30_kits_conf (imported here: it loads torch)."""
    import e30_kits_conf as e30

    return e30


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------- loading and completeness


def completeness(runs_root: Path, data_dir: Path, expected: Sequence[int], allow_override: bool
                 ) -> tuple[r13.Loaded, list[str], dict[str, str]]:
    """Rows of every block and every way they fall short (empty list = complete).

    Returns:
        (loaded rows, problems, {"virtual_rule": ..., "n_total_rule": ...} as found, "?" when mixed or absent).
    """
    e30 = _driver()
    ld = r13.load_runs([runs_root], SET_KEY)
    probs = list(ld.problems)
    dirs = r13._chunk_dirs(runs_root) if runs_root.is_dir() else []
    dep = ld.deploy
    rules: dict[str, str] = {}
    for col in ("virtual_rule", "n_total_rule"):
        vals = sorted(set(dep[col].astype(str))) if len(dep) and col in dep else []
        rules[col] = vals[0] if len(vals) == 1 else "?"
        if len(vals) != 1:
            probs.append(f"deploy.csv {col}: {vals or 'none'} (must be exactly one)")
    have = {int(r.deploy) for r in dep.itertuples()} if len(dep) else set()
    miss = sorted(set(expected) - have)
    if miss:
        probs.append(f"deployments missing {r13._ranges(miss)} ({len(miss)})")
    probs += [f"extra deployment #{d}" for d in sorted(have - set(expected))]
    names = {f"{DATASET}_{SCHEME}_{d}_{d + 1}": d for d in expected}
    for cd in dirs:
        d = names.get(cd.name)
        if d is None:
            probs.append(f"extra block directory {cd.name}")
            continue
        found = sorted(set(pd.read_csv(cd / "deploy.csv")["deploy"].astype(int))) if (cd / "deploy.csv").exists() else []
        start, end = (d, d + 1) if found in ([d], []) else (min(found), max(found) + 1)
        probs += [f"block {cd.name}: {p}" for p in e30.check_dir(cd, start, end, data_dir, rules["virtual_rule"],
                                                             rules["n_total_rule"], allow_override)]
    return ld, probs, rules


# ----------------------------------------------------------------------------- numbers and readings


def boot_seed() -> int:
    """Seed of the deployment bootstrap (crc32, never Python hash())."""
    return zlib.crc32(f"e30|{SET_KEY}|{BASE}|cov_pooled".encode()) % 2**32


def _reached(rec: Mapping[str, Any]) -> float:
    """1.0 when nominal and judged, 0.0 when either is 0, NaN without a verdict (code/e22_report._reached)."""
    nom, jud = float(rec.get("nominal", NAN)), float(rec.get("judged", NAN))
    if nom == 0.0 or jud == 0.0:
        return 0.0
    return 1.0 if nom == 1.0 and jud == 1.0 else NAN


def analyse(t: pd.DataFrame, b: int) -> dict[str, dict[str, Any]]:
    """Numbers of every row (label -> e20_report.summarize plus the pooled interval, reached, deployments)."""
    t = t.drop(columns=[c for c in ("split", "chunk") if c in t])
    frame = vo.e11_frame(t, [ln.variant for ln in LINES]) if len(t) else pd.DataFrame(columns=vo.COLUMNS)

    def rows_of(var: str) -> pd.DataFrame:
        return frame[frame["method"] == var] if len(frame) else frame

    ref = rows_of(LINES[0].variant)
    idx = sorted(int(d) for d in ref["deploy"].unique()) if len(ref) else []
    w = e19.boot_weights(len(idx), b, boot_seed()) if idx else None
    out: dict[str, dict[str, Any]] = {}
    for ln in LINES:
        rows = rows_of(ln.variant)
        rec: dict[str, Any] = dict(e20r.summarize(rows, ref, ln.label == REF, set()))
        lo, hi = e20r.pooled_interval(rows, idx, w)
        rec.update(variant=ln.variant, cov_pooled_lo=lo, cov_pooled_hi=hi, reached=_reached(rec),
                   deployments=r13._ranges([int(d) for d in rows["deploy"]]) if len(rows) else "")
        out[ln.label] = rec
    return out


def _sig_lower(rec: Mapping[str, Any]) -> float:
    """1.0 when nominal, judged and the ratio's upper end < 1; 0.0 when one fails; NaN when undecidable."""
    r = _reached(rec)
    hi = float(rec.get("ratio_hi", NAN))
    if r == 0.0:
        return 0.0
    if math.isnan(r) or math.isnan(hi):
        return NAN
    return 1.0 if hi < 1.0 else 0.0


def readings(cells: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Branch of design 3 items 1-2 and of item 3 (E29 items 1-2), one sentence each."""
    gap, scp = cells["GapCal"], cells["Split CP"]
    g, s = _reached(gap), float(scp.get("nominal", NAN))
    if math.isnan(g) or (g == 1.0 and math.isnan(s)):
        main_branch = "no verdict: fewer than two deployments with a result, or no nominal verdict"
    elif g == 0.0:
        main_branch = "item 2: GapCal is not nominal (written as it is; the scope of that sentence is for the authors to decide)"
    elif s == 0.0:
        main_branch = "item 1: GapCal nominal, Split CP not nominal"
    else:
        main_branch = "neither item 1 nor item 2: GapCal nominal and Split CP nominal too (the reading did not provide for this case; for the authors to decide)"
    flags = {k: _sig_lower(cells[k]) for k in OPPONENTS}
    hit = [k for k, v in flags.items() if v == 1.0]
    if hit:
        opp = ("E29 item 2: " + "; ".join(
            f"{k} nominal, comparable, interval-score ratio {cells[k]['ratio_gm']:.3f} [{cells[k]['ratio_lo']:.3f}, "
            f"{cells[k]['ratio_hi']:.3f}]" for k in hit) + " (for the authors to decide)")
    elif any(math.isnan(v) for v in flags.values()):
        opp = "no verdict: a competitor lacks a nominal verdict or a ratio interval (" + ", ".join(k for k, v in flags.items() if math.isnan(v)) + ")"
    else:
        opp = "E29 item 1: none of Split CP, Split CP (scaled) and HCP-R is nominal, comparable and significantly lower in interval score than GapCal"
    return {"items_1_2": main_branch, "item_3": opp}


# ----------------------------------------------------------------------------- outputs


def _pct(v: float) -> str:
    return "—" if not math.isfinite(v) else f"{100 * v:.1f}"


def _num(v: float, d: int = 3) -> str:
    return "—" if not math.isfinite(v) else f"{v:.{d}f}"


def _yn(v: float) -> str:
    return "—" if math.isnan(v) else ("yes" if v == 1.0 else "no")


def long_table(cells: Mapping[str, Mapping[str, Any]], rules: Mapping[str, str], complete: bool) -> pd.DataFrame:
    """One line per row for the csv."""
    keys = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "judged", "reached", "below85", "inf_share",
            "width", "is", "ratio_gm", "ratio_lo", "ratio_hi", "ratio_n", "n_pairs", "cov_pooled", "cov_pooled_lo",
            "cov_pooled_hi", "deployments")
    rows = [{"set": SET_KEY, "base": BASE, "method": k, "variant": c["variant"], **{x: c.get(x) for x in keys},
             "virtual_rule": rules.get("virtual_rule"), "n_total_rule": rules.get("n_total_rule"),
             "complete": complete} for k, c in cells.items()]
    return pd.DataFrame(rows)


def render_md(cells: Mapping[str, Mapping[str, Any]], read: Mapping[str, str], probs: Sequence[str],
              rules: Mapping[str, str], ld: r13.Loaded, inputs: Mapping[str, str], b: int, command: str) -> str:
    """The report, as the other evidence files."""
    complete = not probs
    lines = [f"# E30: KITS predictor on the AURN 2024 whole-region deployments (added post hoc{'' if complete else ', incomplete'})", "",
             f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}, `{command}`. Design and reading written beforehand: `plan/E28_E30_design.md` section 3.", "",
             (f"- Virtual-node rule: `{rules.get('virtual_rule')}`; rule of N: `{rules.get('n_total_rule')}`"
              " (`official` and `o_plus_t` are the official formula and the N = |O| + |T| of E5; for the other values see the docstring of `code/e30_kits_conf.py`)."),
             f"- Deployment bootstrap with {b} draws, seed {boot_seed()}."]
    dep = ld.deploy
    if len(dep):
        th = sorted({round(float(x), 6) for x in dep["theta_km"]}) if "theta_km" in dep else []
        lines.append(f"- Graph: θ = {th} km (standard deviation of the distance matrix of all stations), weights < 0.1 set to 0.")
        for col in ("device", "epochs_max", "samples_per_epoch"):
            if col in dep:
                lines.append(f"- {col}: {sorted(set(dep[col].astype(str)))}")
    if probs:
        lines += ["", "## What is incomplete", "", *[f"- {p}" for p in probs]]
    lines += ["", "## Rows", "",
              "| Method | Deployments | Coverage % [95% CI] | Nominal | Comparable | Share below 85% | Unbounded share | Interval score | Ratio to GapCal [95% CI] | Readings-weighted coverage % [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in cells.items():
        ratio = "1" if k == REF else f"{_num(c['ratio_gm'])} [{_num(c['ratio_lo'])}, {_num(c['ratio_hi'])}]"
        lines.append(f"| {k} (`{c['variant']}`) | {int(c['n_deploy'])} | {_pct(c['cov_mean'])} [{_pct(c['cov_lo'])}, "
                     f"{_pct(c['cov_hi'])}] | {_yn(c['nominal'])} | {_yn(c['judged'])} | {_num(c['below85'], 2)} | "
                     f"{_num(c['inf_share'], 3)} | {_num(c['is'], 2)} | {ratio} | {_pct(c['cov_pooled'])} "
                     f"[{_pct(c['cov_pooled_lo'])}, {_pct(c['cov_pooled_hi'])}] |")
    lines += ["", "## Which branch of the reading written beforehand the numbers fall in", "", f"- Items 1 and 2: {read['items_1_2']}", f"- Item 3 (as E29 items 1 and 2): {read['item_3']}",
              "- GapCal-RW and GapCal-R are variants of GapCal: their numbers are reported, they are not competitors.", ""]
    if len(dep):
        cols = [c for c in ("deploy", "n_unobserved", "n_observed", "n_total", "epochs_run", "best_epoch", "stop_reason",
                            "virtual_min1_steps", "best_val_mae", "mae_target", "sec_train", "sec_total",
                            "neighbour_cache_rebuilds", "neighbour_cache_steps", "known_min", "known_max") if c in dep]
        lines += ["## Training per deployment", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in dep.sort_values("deploy")[cols].itertuples(index=False):
            lines.append("| " + " | ".join(_num(v, 3) if isinstance(v, float) else str(v) for v in r) + " |")
        if "neighbour_cache_rebuilds" in dep:
            reb = dep["neighbour_cache_rebuilds"].astype(int)
            lines.append(f"\nNeighbour cache (design section 3, 'neighbour cache'): rebuilt in {int((reb > 0).sum())} of {len(dep)} deployments, "
                         f"{int(reb.sum())} rebuilds in all ({int(reb.min())} to {int(reb.max())} per deployment).")
        if "sec_train" in dep:
            st = dep["sec_train"].astype(float) / 60.0
            lines.append(f"Training time: median {st.median():.1f} min, shortest {st.min():.1f}, longest {st.max():.1f}.")
        lines.append("")
    lines += ["## sha256 of the input files", "", *[f"- `{p}` {h}" for p, h in inputs.items()], ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, check, compute, write.

    Returns:
        0 written; 1 incomplete (nothing written); 2 refused (incomplete or shortened outputs into evidence/ or paper/).
    """
    logging.basicConfig(level=logging.INFO, format="e30_report: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs/e30_kits/aurn2024")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data_e17/aurn2024")
    p.add_argument("--out-dir", type=Path, default=ROOT / "evidence")
    p.add_argument("--stem", default=OUT_STEM)
    p.add_argument("--deploy-start", type=int, default=1000)
    p.add_argument("--deploy-end", type=int, default=1012)
    p.add_argument("-B", type=int, default=B_DEFAULT)
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--allow-override", action="store_true", help="accept shortened training (dry runs)")
    args = p.parse_args(argv)
    protected = any(_rel(args.out_dir).split("/")[0] == d for d in PROTECTED)
    if (args.allow_incomplete or args.allow_override) and protected:
        logger.error("--allow-incomplete / --allow-override: refused for %s", args.out_dir)
        return 2
    expected = list(range(args.deploy_start, args.deploy_end))
    ld, probs, rules = completeness(args.runs_root, args.data_dir, expected, args.allow_override)
    for pr in probs:
        logger.warning("%s", pr)
    if probs and not args.allow_incomplete:
        logger.error("%d problems; nothing written (--allow-incomplete for a marked partial report)", len(probs))
        return 1
    cells = analyse(ld.targets, args.B)
    read = readings(cells)
    inputs = {_rel(f): _sha256(f) for cd in (r13._chunk_dirs(args.runs_root) if args.runs_root.is_dir() else [])
              for f in sorted(cd.glob("*")) if f.suffix in (".csv", ".json")}
    command = " ".join(shlex.quote(a) for a in [Path(sys.executable).name, "-I", *sys.argv])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    md, csv = args.out_dir / f"{args.stem}.md", args.out_dir / f"{args.stem}.csv"
    md.write_text(render_md(cells, read, probs, rules, ld, inputs, args.B, command))
    long_table(cells, rules, not probs).to_csv(csv, index=False)
    (args.out_dir / f"{args.stem}.sha256").write_text("".join(f"{_sha256(f)}  {_rel(f)}\n" for f in (md, csv)))
    logger.info("%s; %s -> %s", read["items_1_2"], read["item_3"], md)
    sys.stdout.write(json.dumps(read, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
