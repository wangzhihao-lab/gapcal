"""Supplementary table: the frozen variant (t_gbm, with matching) on every reporting deployment (read only).

Input: --full, the code/e11_dev.py output of E11 on the reporting deployments (runs/e11_full: one directory per block
<dataset>_<scheme>_<start>_<end> with targets.csv, deploy.csv, failures.csv), or several such paths. The reporting
deployments are cloud/make_jobs.py FULL_RANGES (aqi36 30-299, aqi437 30-199, aurn_pm25 and nrel_al 30-149, aqs_pm25
10-49, metr_la and pems_bay 20-149; three hold-outs) and the expected blocks are make_jobs.make_jobs(FULL_RANGES).

Every statistic comes from the existing implementations, imported (same footing as code/paper_tables.py): reading
by e12_report.load_ours (report split, variant t_gbm only); per-deployment rows by e11_vs_opponents.e11_frame
(through e11_dev.per_deploy_metrics); per cell paper_tables.summarize_cells (deployments with a finite coverage,
share below 85% = e11_dev.LOW_DEPLOY, pair-weighted width and interval score through
e11_vs_opponents.summarize_method; nominal by e12_report._nominal_or_none = e11_dev._nominal: mean >= 89% and t 95%
CI upper >= 90%); formatting by paper_tables.cov_tex, pct0, DS_NAMES, SCHEME_NAMES, Rendered, _tex_head.

Outputs (in --out-dir):
* frozen.csv: one row per dataset x hold-out x base (KRG, LR): deployments, expected deployments, mean coverage and
  its t 95% CI, nominal, share of deployments below 85%, mean width, mean interval score.
* tab_frozen.tex: a bare booktabs tabular, 7 datasets x 3 hold-outs; columns deployments, then coverage (%, bold when
  nominal) and share below 85% (%) for KRG and for LR. Closing comment lines give the deployment total (each dataset x
  hold-out counted once, not per base) and the nominal cell counts. The first comment line flags an incomplete input.
* numbers.md: the two numbers cited in the text and their definitions.
* build.log: completeness problems first (missing blocks, missing deployments, failures.csv rows, cells short of
  deployments), then the blocks read and the deployments per cell.

Run (from the project root; reads 450 block directories, about 470 MB):
    .venv/bin/python -I code/paper_tables_frozen.py build --full runs/e11_full \
    --out-dir runs/_paper_frozen_dev_$(date +%Y%m%d_%H%M%S)

"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_vs_opponents as vo
import e12_report as e12r
import paper_tables as pt
from make_jobs import FULL_RANGES, make_jobs

__all__ = [
    "FROZEN",
    "FROZEN_COLUMNS",
    "FrozenInputs",
    "block_lines",
    "build",
    "completeness",
    "deploy_counts",
    "expected_blocks",
    "load_frozen",
    "main",
    "nominal_counts",
    "numbers_md",
    "render_frozen",
    "summarize_frozen",
]

logger = logging.getLogger(__name__)

FROZEN = vo.FROZEN_M  # "t_gbm"
DATASETS, ENV, SCHEMES, BASES, GAP_SCHEMES = pt.DATASETS, pt.ENV, pt.SCHEMES, pt.BASES, pt.GAP_SCHEMES
EXPECTED_TOTAL = sum((b - a) * len(SCHEMES) for a, b in FULL_RANGES.values())  # 2,940
FROZEN_COLUMNS = ["dataset", "scheme", "base", "n_deploy", "n_expected", "n_cov_nonfinite", "cov_mean", "cov_lo",
                  "cov_hi", "nominal", "below85", "width", "is_mean"]


@dataclass(frozen=True)
class FrozenInputs:
    """t_gbm rows of the reporting deployments, the deploy.csv keys, the directories read and the raw failures."""

    targets: pd.DataFrame
    deploy: pd.DataFrame
    dirs: tuple[Path, ...]
    failures: pd.DataFrame
    roots: tuple[str, ...]


def load_frozen(paths: Sequence[Path]) -> FrozenInputs:
    """Read the --full directories through e12_report.load_ours (report split, t_gbm only).

    failures.csv is read again directly from every directory read, so that a failure row is listed even when the
    deployment later has a result (e10.load_runs keeps only failures without a result).

    Args:
        paths: Block directories or their parents.

    Returns:
        The inputs.
    """
    od = e12r.load_ours([Path(p) for p in paths], [FROZEN])
    fails = []
    for d in od.dirs:
        f = Path(d) / "failures.csv"
        if f.is_file():
            df = pd.read_csv(f)
            if len(df):
                fails.append(df.assign(block=Path(d).name))
    failures = pd.concat(fails, ignore_index=True) if fails else pd.DataFrame(columns=[*pt.KEY, "error", "block"])
    return FrozenInputs(od.targets, od.deploy, tuple(od.dirs), failures, tuple(map(str, paths)))


def summarize_frozen(targets: pd.DataFrame, ranges: dict[str, tuple[int, int]] = FULL_RANGES) -> pd.DataFrame:
    """One row per dataset x hold-out x base (FROZEN_COLUMNS) by paper_tables.summarize_cells.

    Args:
        targets: targets.csv rows (only variant t_gbm is used).
        ranges: Expected deployments [start, end) per dataset (n_expected).

    Returns:
        The summary; nominal is yes / no / too_few (fewer than 2 deployments).
    """
    frame = vo.e11_frame(targets, [FROZEN]) if len(targets) else pd.DataFrame(columns=vo.COLUMNS)
    cells = pt.summarize_cells(frame.assign(input="e11_full"))
    if cells.empty:
        return pd.DataFrame(columns=FROZEN_COLUMNS)
    cells = cells[cells["method"] == FROZEN].copy()
    cells["n_expected"] = [(ranges[d][1] - ranges[d][0]) if d in ranges else 0 for d in cells["dataset"]]
    return cells[FROZEN_COLUMNS].reset_index(drop=True)


def _row(cells: pd.DataFrame, ds: str, scheme: str, base: str) -> pd.Series | None:
    sel = cells[(cells["dataset"] == ds) & (cells["scheme"] == scheme) & (cells["base"] == base)]
    return None if sel.empty else sel.iloc[0]


def deploy_counts(targets: pd.DataFrame) -> dict[tuple[str, str], int]:
    """Deployments with a t_gbm row per dataset x hold-out, union over the bases (a deployment counts once)."""
    t = targets[targets["variant"] == FROZEN] if len(targets) else targets
    if t is None or t.empty:
        return {}
    u = t[["dataset", "scheme", "deploy"]].drop_duplicates()
    return {(str(d), str(s)): int(n) for (d, s), n in u.groupby(["dataset", "scheme"]).size().items()}


def nominal_counts(cells: pd.DataFrame, datasets: Sequence[str], schemes: Sequence[str], base: str
                   ) -> tuple[int, int, list[str]]:
    """(nominal cells, cells with a result, labels of the cells without the nominal verdict) of one base."""
    k, n, off = 0, 0, []
    for d in datasets:
        for s in schemes:
            r = _row(cells, d, s, base)
            if r is None:
                off.append(f"{pt.DS_NAMES.get(d, d)} {s} {pt.BASE_NAMES[base]} (no result)")
                continue
            n += 1
            if r["nominal"] == "yes":
                k += 1
            else:
                off.append(f"{pt.DS_NAMES.get(d, d)} {s} {pt.BASE_NAMES[base]} ({100 * float(r['cov_mean']):.1f}, "
                           f"CI upper {100 * float(r['cov_hi']):.1f}, {r['nominal']})")
    return k, n, off


def render_frozen(cells: pd.DataFrame, counts: dict[tuple[str, str], int],
                  ranges: dict[str, tuple[int, int]] = FULL_RANGES) -> pt.Rendered:
    """tab_frozen.tex: 7 datasets x 3 hold-outs; deployments, then KRG and LR coverage and share below 85%."""
    out = pt.Rendered([r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
                       r" & & & \multicolumn{2}{c}{KRG} & \multicolumn{2}{c}{LR} \\",
                       r"\cmidrule(lr){4-5} \cmidrule(lr){6-7}",
                       r"Network & Hold-out & Dep. & Cov. & $<$85\% & Cov. & $<$85\% \\", r"\midrule"])
    total, n_exp = 0, 0
    for i, d in enumerate(DATASETS):
        if i:
            out.lines.append(r"\midrule" if d == pt.TRAFFIC[0] else r"\addlinespace[2pt]")
        for j, s in enumerate(SCHEMES):
            n = counts.get((d, s), 0)
            total += n
            n_exp += (ranges[d][1] - ranges[d][0]) if d in ranges else 0
            cols = []
            per_base = []
            for b in BASES:
                r = _row(cells, d, s, b)
                cols += [pt.cov_tex(r), pt.pct0(r["below85"]) if r is not None else "--"]
                per_base.append(int(r["n_deploy"]) if r is not None else 0)
                if r is None and d in ranges:
                    out.problems.append(f"tab_frozen.tex: {pt.DS_NAMES.get(d, d)} {s} · {b} has no t_gbm result, written as --")
            if len(set(per_base)) > 1 or (per_base and per_base[0] != n):
                out.problems.append(f"tab_frozen.tex: {pt.DS_NAMES.get(d, d)} {s}: deployments differ between predictors ("
                                    + ", ".join(f"{pt.BASE_NAMES[b]} {k}" for b, k in zip(BASES, per_base,
                                                                                         strict=True))
                                    + f"; deployments with results in the table: {n})")
            out.lines.append(f"{pt.DS_NAMES.get(d, d) if j == 0 else ''} & {pt.SCHEME_NAMES[s]} & {n} & "
                             + " & ".join(cols) + rf" \\ % {d} {s}")
    out.lines += [r"\bottomrule", r"\end{tabular}"]
    out.comments.append(f"% deployments in total: {total} (sum of the Dep. column: each dataset x hold-out counted "
                        f"once, not per base; expected {n_exp})")
    parts = []
    for b in BASES:
        k21, n21, _ = nominal_counts(cells, DATASETS, SCHEMES, b)
        k15, n15, _ = nominal_counts(cells, ENV, SCHEMES, b)
        k10, n10, _ = nominal_counts(cells, ENV, GAP_SCHEMES, b)
        parts.append((pt.BASE_NAMES[b], k21, n21, k15, n15, k10, n10))
    out.comments.append("% nominal cells (mean >= 89% and t 95% CI upper >= 90%), all 21 cells: "
                        + ", ".join(f"{p[0]} {p[1]}/{p[2]}" for p in parts))
    out.comments.append("% nominal cells, the 15 cells of the five environmental networks: "
                        + ", ".join(f"{p[0]} {p[3]}/{p[4]}" for p in parts))
    out.comments.append("% nominal cells, the gap hold-outs (cluster, isolated) of the five environmental networks: "
                        + ", ".join(f"{p[0]} {p[5]}/{p[6]}" for p in parts)
                        + f" (together {sum(p[5] for p in parts)}/{sum(p[6] for p in parts)})")
    return out


# ----------------------------------------------------------------------------- completeness


def expected_blocks(ranges: dict[str, tuple[int, int]] = FULL_RANGES) -> list[str]:
    """Block names of the reporting run (cloud/make_jobs.make_jobs with the default chunking)."""
    return sorted(j.name for j in make_jobs(ranges, SCHEMES, "runs/e11_full", "e11_full"))


def block_lines(dirs: Sequence[Path]) -> list[str]:
    """Blocks read per dataset x hold-out (from the directory names <dataset>_<scheme>_<start>_<end>)."""
    per: dict[tuple[str, str], list[str]] = {}
    other: list[str] = []
    for p in dirs:
        m = pt.BLOCK_RE.match(Path(p).name)
        if m:
            per.setdefault((m["ds"], m["scheme"]), []).append(Path(p).name)
        else:
            other.append(str(p))
    order = {d: i for i, d in enumerate(DATASETS)}
    lines = [f"[{d} {s}] {len(v)} blocks: {', '.join(sorted(v, key=lambda x: int(x.split('_')[-2])))}"
             for (d, s), v in sorted(per.items(), key=lambda kv: (order.get(kv[0][0], 99), SCHEMES.index(kv[0][1])))]
    if other:
        lines.append(f"directories whose name is not <dataset>_<scheme>_<start>_<end>: {', '.join(other)}")
    return lines


def completeness(inp: FrozenInputs, cells: pd.DataFrame, ranges: dict[str, tuple[int, int]] = FULL_RANGES
                 ) -> tuple[list[str], list[str]]:
    """Completeness problems (one line each; empty: complete) and notes.

    Problems: expected blocks not read; expected deployments without a deploy.csv row; deploy.csv deployments without
    a t_gbm target row; every failures.csv row; cells with fewer deployments than expected or a non-finite deployment
    coverage. Notes: directories read that are not expected blocks.
    """
    issues: list[str] = []
    notes: list[str] = []
    have_blocks = {Path(d).name for d in inp.dirs}
    want_blocks = expected_blocks(ranges)
    miss = [b for b in want_blocks if b not in have_blocks]
    if miss:
        issues.append(f"missing blocks {len(miss)}/{len(want_blocks)}: " + ", ".join(miss))
    extra = sorted(have_blocks - set(want_blocks))
    if extra:
        notes.append(f"- Directories read that are not in the job list: {len(extra)} (rows outside the reporting range removed by load_ours): "
                     + ", ".join(extra))
    want = {(d, s, i) for d, (a, b) in ranges.items() for s in SCHEMES for i in range(a, b)}
    have = e12r._keys(inp.deploy)
    issues += pt._missing_lines("e11_full deploy.csv", have, want)
    with_t = e12r._keys(inp.targets[inp.targets["variant"] == FROZEN]) if len(inp.targets) else set()
    no_t = sorted(have - with_t)
    if no_t:
        per: dict[tuple[str, str], list[int]] = {}
        for d, s, i in no_t:
            per.setdefault((d, s), []).append(i)
        issues += [f"`e11_full` · {pt.DS_NAMES.get(d, d)} {s}: deployments in deploy.csv without t_gbm "
                   f"rows in targets.csv: {len(v)} ({e12r._ranges(v)})" for (d, s), v in sorted(per.items())]
    for r in inp.failures.itertuples(index=False):
        k = (str(r.dataset), str(r.scheme), int(r.deploy))
        issues.append(f"failures.csv ({r.block}): {pt.DS_NAMES.get(k[0], k[0])} {k[1]} No. {k[2]}: "
                      f"{getattr(r, 'error', '')}; {'result came later' if k in have else 'no result'}")
    if len(cells):
        short = cells[(cells["n_deploy"] < cells["n_expected"]) | (cells["n_cov_nonfinite"] > 0)]
        for r in short.itertuples(index=False):
            txt = f"{pt.BASE_NAMES.get(r.base, r.base)} {r.n_deploy}/{r.n_expected}"
            if r.n_cov_nonfinite:
                txt += f" (coverage non-finite {r.n_cov_nonfinite} times)"
            issues.append(f"fewer deployments than expected: {pt.DS_NAMES.get(r.dataset, r.dataset)} {r.scheme} t_gbm: {txt}")
    return issues, notes


# ----------------------------------------------------------------------------- outputs


def numbers_md(cells: pd.DataFrame, counts: dict[tuple[str, str], int], n_problems: int, command: str, stamp: str,
               ranges: dict[str, tuple[int, int]] = FULL_RANGES) -> str:
    """numbers.md: the deployment total and the nominal gap cells of t_gbm, with definitions."""
    total = sum(counts.values())
    exp_total = sum((b - a) * len(SCHEMES) for a, b in ranges.values())
    lines = ["# Two numbers quoted in the main text: the frozen `t_gbm` (with matching) on all reported deployments", "",
             f"Generated: {stamp}, command `{command}`", ""]
    if n_problems:
        lines += [f"**input incomplete: {n_problems} completeness problem(s), see the start of build.log.**", ""]
    head = (f"**{total:,}**" if total == exp_total else
            f"**counted {total:,}, expected {exp_total:,} (mismatch, difference {exp_total - total:,})**")
    lines += ["## 1. Total of all reported deployments", "", head, "",
              ("Definition: over the reported deployments of the seven datasets × "
              "three hold-outs (random, cluster, isolated) (cloud/make_jobs.py "
              "FULL_RANGES, not overlapping the development deployments), the sum "
              "of the numbers of deployments with a `t_gbm` result; each "
              "(dataset, hold-out) is counted once, not again for each of the two "
              "predictors KRG and LR."),
              "", "Distribution over cells (with result / expected):", ""]
    for d in (x for x in DATASETS if x in ranges):
        a, b = ranges[d]
        lines.append(f"- {pt.DS_NAMES.get(d, d)} (Nos. {a}–{b - 1}): "
                     + ", ".join(f"{pt.SCHEME_NAMES[s]} {counts.get((d, s), 0)}/{b - a}" for s in SCHEMES))
    noms = [nominal_counts(cells, ENV, GAP_SCHEMES, b) for b in BASES]
    k, n = sum(x[0] for x in noms), sum(x[1] for x in noms)
    off = [o for x in noms for o in x[2]]
    lines += ["", "## 2. Number of gap cells of the five environmental networks in which `t_gbm` is nominal", "",
              f"**{k}/{len(ENV) * len(GAP_SCHEMES) * len(BASES)}**" + ("" if n == 20 else f" (cells with results: {n})"), "",
              "Definition: five environmental networks (" + ", ".join(pt.DS_NAMES[d] for d in ENV) + ") × two gap hold-outs (cluster, isolated) × two predictors (KRG, "
              "LR), 20 cells; a cell is nominal = mean over all reported "
              "deployments of the cell of the deployment-level pooled coverage ≥ "
              "89% and upper end of the t 95% interval ≥ 90% (e11_dev._nominal).",
              "", "By predictor: " + ", ".join(f"{pt.BASE_NAMES[b]} {x[0]}/{x[1]}" for b, x in zip(BASES, noms, strict=True)),
              "", "Cells not nominal: " + ("; ".join(off) if off else "none"), ""]
    return "\n".join(lines)


def build(inp: FrozenInputs, out_dir: Path, command: str, ranges: dict[str, tuple[int, int]] = FULL_RANGES) -> int:
    """Write frozen.csv, tab_frozen.tex, numbers.md and build.log.

    Args:
        inp: The inputs.
        out_dir: Output directory (created).
        command: Command line recorded in the files.
        ranges: Expected deployments per dataset (FULL_RANGES; tests pass small ranges).

    Returns:
        0 complete; 1 written with completeness problems; 2 no result at all.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    cells = summarize_frozen(inp.targets, ranges)
    cells.to_csv(out_dir / "frozen.csv", index=False, float_format="%.6g")
    counts = deploy_counts(inp.targets)
    tab = render_frozen(cells, counts, ranges)
    problems, notes = completeness(inp, cells, ranges)
    problems += tab.problems
    (out_dir / "tab_frozen.tex").write_text("\n".join([*pt._tex_head(len(problems), command, stamp), *tab.lines,
                                                       *tab.comments]) + "\n")
    (out_dir / "numbers.md").write_text(numbers_md(cells, counts, len(problems), command, stamp, ranges))
    lines = [f"# paper_tables_frozen.py build log ({stamp})", f"command: {command}", "",
             f"## Completeness problems: {len(problems)}" + ("" if problems else " (complete)"), "",
             *(f"{i + 1}. {s}" for i, s in enumerate(problems)), "", "## Notes", "", *(notes or ["- none"]), "",
             "## Input", "",
             (f"- roots: {', '.join(inp.roots)}; {len(inp.dirs)} block directories read "
             f"(expected {len(expected_blocks(ranges))}); deploy.csv deployments in the report split "
             f"{len(e12r._keys(inp.deploy))}; failures.csv rows {len(inp.failures)}"), "",
             "## Blocks per dataset and hold-out", "", *block_lines(inp.dirs), "",
             ("## Deployments per cell (dataset | hold-out | base | deployments / expected | coverage % [CI] | nominal "
             "| <85% | width | interval score)"), ""]
    for r in cells.itertuples(index=False):
        lines.append(f"{pt.DS_NAMES.get(r.dataset, r.dataset)} | {r.scheme} | {pt.BASE_NAMES.get(r.base, r.base)} | "
                     f"{r.n_deploy}/{r.n_expected} | {100 * r.cov_mean:.2f} [{100 * r.cov_lo:.2f}, "
                     f"{100 * r.cov_hi:.2f}] | {r.nominal} | {100 * r.below85:.1f} | {r.width:.4g} | {r.is_mean:.4g}")
    lines += ["", "## Table comments", "", *tab.comments, ""]
    (out_dir / "build.log").write_text("\n".join(lines) + "\n")
    logger.info("wrote %s (%d frozen.csv rows, %d problems)", out_dir, len(cells), len(problems))
    if cells.empty:
        return 2
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        The exit code of build (0 complete, 1 written with problems, 2 no result).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="frozen.csv, tab_frozen.tex, numbers.md and build.log")
    p.add_argument("--full", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/paper_tables_frozen.py", *(argv if argv is not None else sys.argv[1:])])
    return build(load_frozen(args.full), args.out_dir, command)


if __name__ == "__main__":
    sys.exit(main())
