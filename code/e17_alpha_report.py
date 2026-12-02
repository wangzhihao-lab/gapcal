"""E17 at another level alpha: six rows on the six 2023 administrative cells of a fam root written by code/e17_alpha.py.

Report only; it selects nothing and runs no experiment. Reads one or more --fam roots (block directories with
targets.csv, deploy.csv, failures.csv and e17_alpha.json, as written by `code/e17_alpha.py run --alpha A` on the
administrative fam pool) and reports, at the level alpha recorded in e17_alpha.json (every block must name the same
alpha; a block without e17_alpha.json, or whose config.json names another level, is an error), the rows

  gam_t_global_f01 (M*), gam_t_global_f01_gw, hcp_jk, gamma_global, gam_nt_global, loo_global_sc
  (code/e17_hcp_report.ROWS)

on AQI-437, AQS, AURN x KRG, LR (hold-out cluster, deployments >= 1000). Numbers per row and cell, with imported
functions: per-deployment rows from e17_select.load_pool (e11_vs_opponents.e11_frame over e11_dev.per_deploy_metrics:
pooled coverage, pair-weighted mean width and interval score of the finite targets, unbounded share);
e13_alpha_report.summarize at alpha: mean coverage with the t 95% interval and the number of deployments, nominal =
mean >= 1 - alpha - 0.01 and CI upper >= 1 - alpha (at least 2 deployments), share of deployments below
1 - alpha - 0.05, mean width, unbounded share, mean interval score (the "is" column of targets.csv, written with
2/alpha of the run's level). The thresholds of e11_dev._nominal and e17_select.cov_stats (89%, 90%, 85%, written for
alpha = 0.1) are not used. Under KRG: the paired per-deployment interval-score ratio row / M* (same run, same targets,
nothing left out; e17_select.ratio_stats: geometric mean and t 95% interval of the logs, e13_admin_report.geo_interval),
per network and equal-weight (arithmetic mean of the three networks' log means). No comparison with SW: SW was not
run at this level on these deployments (stated in the report).

Completeness (exit 1, nothing written, unless --allow-incomplete): the fam deployments equal those of
admin_units.csv (40, 44, 12 = 96), each with the six rows on both bases and n_targets sensors; no failures.csv row;
every e17_alpha.json has status "done". With --allow-incomplete the first line says incomplete and the output may not
be written under evidence/.

Outputs: --out (default evidence/E17_dev_alpha<XX>.md, XX = 100 alpha as two digits) and the same stem .csv (long
table: alpha, variant, source, dataset, scheme, base, metric, value). An existing --out is not overwritten without
--overwrite.

Exit: 0 written; 1 incomplete (nothing written); 2 bad arguments, no or inconsistent alpha, refused output path.

Run once the 96 fam blocks are complete (from the project root):
    .venv/bin/python -I code/e17_alpha_report.py --fam runs/e17_alpha05/fam

"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_vs_opponents as vo
import e12_report as e12r
import e13_admin_report as e13r
import e13_alpha_report as rep13
import e17_alpha as a17
import e17_hcp_report as hcp
import e17_select as e17s

__all__ = ["LONG_COLUMNS", "ROWS", "RowNumbers", "alpha_tag", "completeness", "default_out", "main", "read_alpha",
           "row_numbers"]

logger = logging.getLogger(__name__)

NAN = float("nan")
TOL = 1e-12
ROWS = hcp.ROWS
MSTAR = hcp.MSTAR
NETS = e17s.NETS
KRG = e17s.KRG
ADMIN_CELLS = e17s.ADMIN_CELLS
LONG_COLUMNS = ["alpha", "variant", "source", "dataset", "scheme", "base", "metric", "value"]


class AlphaError(ValueError):
    """The level of the input cannot be determined or is not the same everywhere."""


def alpha_tag(alpha: float) -> str:
    """Two-digit tag of a level: 0.05 -> "05", 0.1 -> "10", 0.15 -> "15"."""
    pct = round(100 * alpha)
    if not (0 < pct < 100) or not math.isclose(100 * alpha, pct, abs_tol=1e-9):
        raise ValueError(f"alpha {alpha} is not a whole percentage")
    return f"{pct:02d}"


def default_out(alpha: float) -> Path:
    """evidence/E17_dev_alpha<XX>.md (relative to the project root)."""
    return Path("evidence") / f"E17_dev_alpha{alpha_tag(alpha)}.md"


def read_alpha(dirs: Sequence[Path]) -> tuple[float, list[str]]:
    """The level recorded in every block directory.

    Args:
        dirs: Block directories (with deploy.csv).

    Returns:
        (alpha, block directories whose e17_alpha.json status is not "done").

    Raises:
        AlphaError: If there is no block, a block has no e17_alpha.json, or the recorded levels differ (e17_alpha*.json
            and config*.json "e17"."alpha" of every block).
    """
    if not dirs:
        raise AlphaError("no block directory")
    levels: dict[str, list[str]] = {}
    not_done: list[str] = []
    for d in dirs:
        info = Path(d) / a17.INFO_NAME
        if not info.is_file():
            raise AlphaError(f"{d}: no {a17.INFO_NAME} (not written by code/e17_alpha.py)")
        for p, a in a17._recorded_alphas(Path(d)):
            levels.setdefault(f"{a:.10g}", []).append(str(p))
        last = max(Path(d).glob("e17_alpha*.json"), key=lambda p: p.stat().st_mtime)  # the latest run (resume)
        if json.loads(last.read_text()).get("status") != "done":
            not_done.append(str(d))
    if len(levels) != 1:
        raise AlphaError("levels differ: " + "; ".join(f"alpha {k}: {len(v)} files (e.g. {v[0]})"
                                                       for k, v in sorted(levels.items())))
    return float(next(iter(levels))), not_done


# ----------------------------------------------------------------------------- completeness


def completeness(pool: e17s.PoolData, units: pd.DataFrame, not_done: Sequence[str]) -> list[str]:
    """Missing items of the fam pool against admin_units.csv (lines of text; empty when complete)."""
    fatal: list[str] = []
    if units.empty:
        fatal.append("no `admin_units.csv` (or no units of the three networks in it)")
    exp: dict[tuple[str, str], list[int]] = {}
    n_t: dict[tuple[str, int], int] = {}
    for net in NETS:
        u = units[units["dataset"] == net] if len(units) else units
        if len(u) != e17s.NET_EXPECTED[net]:
            fatal.append(f"`{net}`: `admin_units.csv` has {len(u)} units, {e17s.NET_EXPECTED[net]} expected")
        exp[(net, e13r.ADMIN_SCHEME)] = sorted(u["deploy"].astype(int)) if len(u) else []
        n_t.update({(net, int(d)): int(k) for d, k in zip(u.get("deploy", []), u.get("n_targets", []), strict=True)})
    dep = pool.deploy
    for (net, _sch), want in exp.items():
        have = set(dep.loc[dep["dataset"] == net, "deploy"].astype(int)) if len(dep) else set()
        if set(want) - have:
            fatal.append(f"`fam` · `{net}`: {len(set(want) - have)} deployment(s) missing "
                         f"({e12r._ranges(sorted(set(want) - have))}), {len(want)} expected")
        if have - set(want):
            fatal.append(f"`fam` · `{net}`: deployments not in `admin_units.csv`: {e12r._ranges(sorted(have - set(want)))}")
    fatal += e17s._combo_lines(pool, exp, ROWS, n_t)
    for r in pool.failures.itertuples(index=False):
        fatal.append(f"`fam` failures.csv: `{r.dataset}` {r.scheme} No. {int(r.deploy)}")
    for d in not_done:
        fatal.append(f"`{e17s._rel(Path(d))}`: e17_alpha.json status is not done (run unfinished or failed)")
    return fatal


# ----------------------------------------------------------------------------- numbers


@dataclass(frozen=True)
class RowNumbers:
    """The numbers of one row on the six administrative cells at one level."""

    variant: str
    cells: dict[tuple[str, str], rep13.AlphaSummary]
    ratio_m: dict[str, dict[str, float]]
    ratio_m_eq: float


def row_numbers(pool: e17s.PoolData, variant: str, alpha: float) -> RowNumbers:
    """Coverage, nominal, low share, width, unbounded share, interval score and the ratio to M* of one row.

    Args:
        pool: The fam rows (e17_select.load_pool with e13_admin_report.admin_mask).
        variant: Row.
        alpha: Level of the input (thresholds of e13_alpha_report.alpha_criteria).

    Returns:
        RowNumbers.
    """
    frame = pool.frame
    cells = {(n, b): rep13.summarize(e17s._rows(frame, n, e13r.ADMIN_SCHEME, b, variant),
                                     vo.Method("e11", variant, "abs", b), alpha) for n, b in ADMIN_CELLS}
    ratio = {n: e17s.ratio_stats(e17s._rows(frame, n, e13r.ADMIN_SCHEME, KRG, variant),
                                 e17s._rows(frame, n, e13r.ADMIN_SCHEME, KRG, MSTAR), frozenset()) for n in NETS}
    logs = [ratio[n]["ratio_logmean"] for n in NETS]
    eq = float(np.mean(logs)) if all(math.isfinite(v) for v in logs) else NAN
    return RowNumbers(variant, cells, ratio, eq)


def _cell_stats(s: rep13.AlphaSummary) -> dict[str, float]:
    return {"n_deploy": float(s.cov.n), "cov_mean": s.cov.mean, "cov_lo": s.cov.lo, "cov_hi": s.cov.hi,
            "nominal": float(s.nominal), "low_share": s.low, "width_mean": s.width, "inf_share": s.inf,
            "is_mean": s.isc}


def long_rows(nums: Sequence[RowNumbers], alpha: float) -> pd.DataFrame:
    """Long table (LONG_COLUMNS) of every row."""
    out: list[dict[str, object]] = []

    def add(variant: str, source: str, cell: tuple[str, str, str], stats: dict[str, float]) -> None:
        out.extend({"alpha": alpha, "variant": variant, "source": source, "dataset": cell[0], "scheme": cell[1],
                    "base": cell[2], "metric": k, "value": v} for k, v in stats.items())

    for r in nums:
        for n, b in ADMIN_CELLS:
            add(r.variant, "cell", (n, e13r.ADMIN_SCHEME, b), _cell_stats(r.cells[(n, b)]))
        for n in NETS:
            add(r.variant, "÷ M*", (n, e13r.ADMIN_SCHEME, KRG), r.ratio_m[n])
        add(r.variant, "÷ M*", ("", "", KRG), {"ratio_eq_logmean": r.ratio_m_eq,
                                               "ratio_eq_gm": math.exp(r.ratio_m_eq) if math.isfinite(r.ratio_m_eq)
                                               else NAN})
    return pd.DataFrame(out, columns=LONG_COLUMNS)


# ----------------------------------------------------------------------------- outputs


def _num(v: float, digits: int = 4) -> str:
    return "—" if not math.isfinite(v) else f"{v:.{digits}g}"


def _cov(s: rep13.AlphaSummary) -> str:
    iv = s.cov
    if not math.isfinite(iv.mean):
        return "—"
    ci = f" [{e17s._pct(iv.lo)}, {e17s._pct(iv.hi)}]" if math.isfinite(iv.lo) else ""
    return f"{e17s._pct(iv.mean)}{ci} ({iv.n})" + (" ✓" if s.nominal else "")


def report_lines(pool: e17s.PoolData, nums: Sequence[RowNumbers], alpha: float, fatal: Sequence[str], command: str,
                 units_path: Path, n_units: int) -> list[str]:
    """Markdown of the report."""
    c = rep13.alpha_criteria(alpha)
    lines: list[str] = []
    if fatal:
        lines += [f"**INCOMPLETE: {len(fatal)} item(s) missing (output of `--allow-incomplete`; the numbers below cover only the deployments present).**", ""]
    lines += [(f"# E17 development stage at α = {alpha:g} (nominal coverage {100 * (1 - alpha):g}%): the six "
               "rows (generated by `code/e17_alpha_report.py`, report only, no selection)"), "",
              f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; command: `{command}`.",
              f"- `fam`: {len(pool.dirs)} block directories, {len(pool.deploy)} deployments, {len(pool.targets)} rows of "
              "targets.csv; α taken from the `e17_alpha.json` of each block (identical across blocks). Directories: "
              + (", ".join(sorted({f'`{e17s._rel(d.parent)}`' for d in pool.dirs})) or "none"),
              f"- `admin_units.csv`: `{e17s._rel(units_path)}`, {n_units} units.",
              "- No comparison with SW: SW was not run at this level on these deployments.", "", "## Completeness", ""]
    lines += [f"{i + 1}. {s}" for i, s in enumerate(fatal)] if fatal else \
        ["Complete: the administrative deployments of the fam pool match `admin_units.csv` one to one, the six rows × both predictors are all present with the same numbers of targets; no failure records; all block runs have finished."]
    lines += ["", ("Convention: coverage = mean over deployments of the deployment-level pooled coverage [t 95% CI] (deployments); ✓ = nominal = mean ≥ "
                   f"{100 * c['nominal_mean']:g}% and CI upper end ≥ {100 * c['nominal_upper']:g}% (at least 2 deployments, `e13_alpha_report.summarize`); low "
                   f"coverage = share of deployments with coverage below {100 * c['low']:g}%; width, interval score = mean over deployments of the "
                   "deployment-level values (targets with finite width weighted by their numbers of valid pairs); the interval score was written at run time "
                   f"with 2/α = {2 / alpha:g}; unbounded % = mean over deployments of the share of unbounded targets (unbounded targets enter neither the width "
                   "nor the interval score); ratio = deployment-by-deployment ratio of interval scores (KRG), geometric mean (exp of the mean log) [t 95% CI] "
                   "(pairs); ÷ M* is the same run and the same targets; three networks, equal weight = arithmetic mean of the mean logs of the three networks."), ""]
    head = ["row", *(e17s._admin_name(cell) for cell in ADMIN_CELLS)]
    lines += ["## Mean deployment coverage % [95% CI] (deployments); ✓ = nominal", ""]
    lines += e17s._table(head, [[f"`{r.variant}`", *(_cov(r.cells[cell]) for cell in ADMIN_CELLS)] for r in nums])
    lines += [f"## Share of deployments with coverage below {100 * c['low']:g}% %", ""]
    lines += e17s._table(head, [[f"`{r.variant}`", *(e17s._pct(r.cells[cell].low) for cell in ADMIN_CELLS)]
                                for r in nums])
    lines += ["## Mean width", ""]
    lines += e17s._table(head, [[f"`{r.variant}`", *(_num(r.cells[cell].width) for cell in ADMIN_CELLS)] for r in nums])
    lines += ["## Share of unbounded targets %", ""]
    lines += e17s._table(head, [[f"`{r.variant}`", *(e17s._pct(r.cells[cell].inf) for cell in ADMIN_CELLS)]
                                for r in nums])
    lines += ["## Mean interval score", ""]
    lines += e17s._table(head, [[f"`{r.variant}`", *(_num(r.cells[cell].isc) for cell in ADMIN_CELLS)] for r in nums])
    lines += [f"## Interval-score ratio ÷ M* (`{MSTAR}`, KRG)", ""]
    rh = ["row", *(e13r.NETWORKS[n][2].split(" ")[0] for n in NETS), "three networks, equal weight"]
    lines += e17s._table(rh, [[f"`{r.variant}`", *(e17s._ratio_ci(r.ratio_m[n]) for n in NETS),
                               f"{e17s._r(math.exp(r.ratio_m_eq))} (log {e17s._r(r.ratio_m_eq)})"
                               if math.isfinite(r.ratio_m_eq) else "—"] for r in nums])
    return lines


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 1 incomplete (nothing written); 2 bad arguments, alpha problem or refused output path.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--fam", type=Path, nargs="+", required=True, help="fam root(s): block directories or parents")
    ap.add_argument("--admin-units", type=Path, default=Path("splits/admin_20261111/admin_units.csv"))
    ap.add_argument("--out", type=Path, default=None, help="default evidence/E17_dev_alpha<XX>.md")
    ap.add_argument("--allow-incomplete", action="store_true", help="dry run; output marked incomplete")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing an existing --out")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/e17_alpha_report.py", *(argv if argv is not None else sys.argv[1:])])
    pool = e17s.load_pool("fam", args.fam, e13r.admin_mask)
    try:
        alpha, not_done = read_alpha(list(pool.dirs))
    except AlphaError as exc:
        logger.error("alpha: %s", exc)
        return 2
    out = (args.out if args.out is not None else ROOT / default_out(alpha)).resolve()
    if args.allow_incomplete and out.is_relative_to((ROOT / "evidence").resolve()):
        logger.error("--allow-incomplete outputs may not be written under evidence/ (%s)", out)
        return 2
    if (out.exists() or out.with_suffix(".csv").exists()) and not args.overwrite:
        logger.error("%s (or its .csv) exists; pass --overwrite to replace it", out)
        return 2
    units = e17s.read_units(args.admin_units)
    fatal = completeness(pool, units, not_done)
    if fatal and not args.allow_incomplete:
        for s in fatal:
            logger.error("missing: %s", s)
        logger.error("incomplete (%d items): nothing written", len(fatal))
        return 1
    nums = [row_numbers(pool, v, alpha) for v in ROWS]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report_lines(pool, nums, alpha, fatal, command, args.admin_units, len(units))) + "\n")
    long_rows(nums, alpha).to_csv(out.with_suffix(".csv"), index=False)
    logger.info("alpha %g: written %s and %s%s", alpha, out, out.with_suffix(".csv"),
                " (incomplete)" if fatal else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
