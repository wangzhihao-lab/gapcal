"""E17 development stage: report of the mask-weighted (HCP) rows next to the selected method on the 2023 fam pool.

Report only; it selects nothing and runs no experiment. Reads one --fam root (code/e17_dev.py run on the
administrative pool, --fold-by mask: targets.csv, deploy.csv, failures.csv per block directory) and the stored heavy
group of E13-B (--sw), and reports six rows on the six administrative cells (AQI-437, AQS, AURN x KRG, LR; hold-out
cluster, deployments >= 1000):

  gam_t_global_f01 (M*, the method selected in evidence/E17_dev_selection.md), gam_t_global_f01_gw (M* with the
  mask-weighted quantile), hcp_jk (mask-weighted quantile of the raw scores, constant half-width), gamma_global,
  gam_nt_global, loo_global_sc.

Numbers, with the functions of code/e17_select.py imported (no statistic of its own): per-deployment rows from
e17_select.load_inputs / load_pool (e11_vs_opponents.e11_frame, e11_dev.per_deploy_metrics); coverage of a cell =
e17_select.cov_stats (mean of the per-deployment pooled coverages, t 95% interval, share below 85%); nominal =
e11_dev._nominal (mean >= 89% and CI upper >= 90%); mean width and mean interval score = e10_local._mean of the
per-deployment values (as e11_vs_opponents.summarize_method); paired interval-score ratios under KRG by
e17_select.ratio_stats (e11_vs_opponents.paired_ratio, e13_admin_report.geo_interval: geometric mean and t 95% interval
of the per-deployment logs): row / SW (sw_snap_global, abs, own kriging centre; e17_select.admin_numbers, with the
deployments whose target set differs from the SW run left out, as in the selection) and row / M* (same run, same
targets, nothing left out); equal-weight = arithmetic mean of the three networks' log means.

Completeness (exit 1, nothing written, unless --allow-incomplete): the fam deployments equal those of
admin_units.csv (40, 44, 12), each with the six rows on both bases and n_targets sensors; SW has a finite positive
interval score on every administrative deployment (KRG); no failures.csv row. With --allow-incomplete the output is
marked incomplete and may not be written under evidence/.

Self-check: the six coverage cells (n_deploy, cov_mean, cov_lo, cov_hi) and the ratios to SW (per network ratio_n,
ratio_logmean, ratio_gm, ratio_lo, ratio_hi; ratio_eq_logmean) of the M* row must equal, as floats, the entry
fam-f01-global of --selection-csv (evidence/E17_dev_selection.csv, read only). On a complete input a mismatch is an
error (exit 3, nothing written); on an incomplete input the check is still run and its result printed, but it is not
binding (the M* numbers of a partial run need not equal the full ones).

Outputs: --out (markdown) and the same stem .csv (long table, columns of e17_select.LONG_COLUMNS).

Run once the fam rows are complete (from the project root):
    .venv/bin/python -I code/e17_hcp_report.py --fam runs/e17_dev_local/fam

"""

from __future__ import annotations

import argparse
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

import e10_local as e10
import e11_dev as e11
import e12_report as e12r
import e13_admin_report as e13r
import e17_select as e17s

__all__ = ["MSTAR", "ROWS", "RowNumbers", "completeness", "main", "row_numbers", "self_check"]

logger = logging.getLogger(__name__)

NAN = float("nan")
MSTAR = "gam_t_global_f01"
MSTAR_ENTRY = "fam-f01-global"
ROWS: tuple[str, ...] = (MSTAR, "gam_t_global_f01_gw", "hcp_jk", "gamma_global", "gam_nt_global", "loo_global_sc")
NETS = e17s.NETS
KRG = e17s.KRG
ADMIN_CELLS = e17s.ADMIN_CELLS
CHECK_COV = ("n_deploy", "cov_mean", "cov_lo", "cov_hi")
CHECK_RATIO = ("ratio_n", "ratio_logmean", "ratio_gm", "ratio_lo", "ratio_hi")


@dataclass(frozen=True)
class RowNumbers:
    """The numbers of one row on the six administrative cells."""

    variant: str
    cells: dict[tuple[str, str], dict[str, float]]
    nominal: dict[tuple[str, str], bool]
    width: dict[tuple[str, str], float]
    isc: dict[tuple[str, str], float]
    ratio_sw: dict[str, dict[str, float]]
    ratio_sw_eq: float
    ratio_m: dict[str, dict[str, float]]
    ratio_m_eq: float


def _eq(ratio: dict[str, dict[str, float]]) -> float:
    """Equal-weight mean of the three networks' log means (as e17_select.admin_numbers)."""
    logs = [ratio[n]["ratio_logmean"] for n in NETS]
    return float(np.mean(logs)) if all(math.isfinite(v) for v in logs) else NAN


def row_numbers(inp: e17s.Inputs, variant: str) -> RowNumbers:
    """Coverage, nominal, width, interval score, ratios to SW and to M* of one row on the fam pool."""
    cells, ratio_sw, eq_sw = e17s.admin_numbers(inp, "fam", variant)
    frame = inp.fam.frame
    nominal, width, isc = {}, {}, {}
    for n, b in ADMIN_CELLS:
        rows = e17s._rows(frame, n, e13r.ADMIN_SCHEME, b, variant)
        covs = rows["cov"].to_numpy(dtype=np.float64) if len(rows) else np.array([])
        nominal[(n, b)] = e11._nominal(covs[np.isfinite(covs)])[0]
        width[(n, b)] = e10._mean(rows["width"]) if len(rows) else NAN
        isc[(n, b)] = e10._mean(rows["is"]) if len(rows) else NAN
    ratio_m = {n: e17s.ratio_stats(e17s._rows(frame, n, e13r.ADMIN_SCHEME, KRG, variant),
                                   e17s._rows(frame, n, e13r.ADMIN_SCHEME, KRG, MSTAR), frozenset())
               for n in NETS}
    return RowNumbers(variant, cells, nominal, width, isc, ratio_sw, eq_sw, ratio_m, _eq(ratio_m))


# ----------------------------------------------------------------------------- completeness and self-check


def completeness(inp: e17s.Inputs) -> list[str]:
    """Missing items of the fam pool, SW and admin_units.csv (lines of text; empty when complete)."""
    fatal: list[str] = []
    units = inp.units
    if units.empty:
        fatal.append("no `admin_units.csv` (or no units of the three networks in it)")
    exp: dict[tuple[str, str], list[int]] = {}
    n_t: dict[tuple[str, int], int] = {}
    for net in NETS:
        u = units[units["dataset"] == net] if len(units) else units
        if len(u) != e17s.NET_EXPECTED[net]:
            fatal.append(f"`{net}`: `admin_units.csv` has {len(u)} units, expected {e17s.NET_EXPECTED[net]}")
        exp[(net, e13r.ADMIN_SCHEME)] = sorted(u["deploy"].astype(int)) if len(u) else []
        n_t.update({(net, int(d)): int(k) for d, k in zip(u.get("deploy", []), u.get("n_targets", []), strict=True)})
    dep = inp.fam.deploy
    for (net, _sch), want in exp.items():
        have = set(dep.loc[dep["dataset"] == net, "deploy"].astype(int)) if len(dep) else set()
        if set(want) - have:
            fatal.append(f"`fam` · `{net}`: {len(set(want) - have)} deployment(s) missing "
                         f"({e12r._ranges(sorted(set(want) - have))}), expected {len(want)}")
        if have - set(want):
            fatal.append(f"`fam` · `{net}`: deployments not in `admin_units.csv`: {e12r._ranges(sorted(have - set(want)))}")
    fatal += e17s._combo_lines(inp.fam, exp, ROWS, n_t)
    k = inp.sw[inp.sw["base"] == KRG] if len(inp.sw) else inp.sw
    for net in NETS:
        want_s = set(exp[(net, e13r.ADMIN_SCHEME)])
        sub = k[k["dataset"] == net] if len(k) else k
        have_s = set(sub["deploy"].astype(int)) if len(sub) else set()
        if want_s - have_s:
            fatal.append(f"`sw` · `{net}`: `{e17s.SW}` (KRG): {len(want_s - have_s)} deployment(s) missing")
        isc = sub["is"].to_numpy(dtype=np.float64) if len(sub) else np.array([])
        if len(sub) and not (np.isfinite(isc) & (isc > 0)).all():
            fatal.append(f"`sw` · `{net}`: interval scores of `{e17s.SW}` include values that are not finite positive numbers")
    for r in inp.fam.failures.itertuples(index=False):
        fatal.append(f"`fam` failures.csv: `{r.dataset}` {r.scheme} No. {int(r.deploy)}")
    return fatal


def self_check(m: RowNumbers, selection_csv: Path) -> list[str]:
    """Differences between the M* numbers and the entry fam-f01-global of the selection csv (empty when equal).

    Raises:
        FileNotFoundError: If the selection csv does not exist.
    """
    sel = pd.read_csv(selection_csv, dtype=str, keep_default_na=False)
    sel = sel[sel["entry"] == MSTAR_ENTRY]
    if sel.empty:
        return [f"{selection_csv} has no `{MSTAR_ENTRY}`"]
    want: dict[tuple[str, str, str, str], str] = {
        (r.source, r.dataset, r.base, r.metric): r.value for r in sel.itertuples(index=False)}
    got: dict[tuple[str, str, str, str], float] = {}
    for (n, b), s in m.cells.items():
        got.update({("fam", n, b, k): s[k] for k in CHECK_COV})
    for n, s in m.ratio_sw.items():
        got.update({("fam ÷ sw", n, KRG, k): s[k] for k in CHECK_RATIO})
    got[("fam ÷ sw", "", KRG, "ratio_eq_logmean")] = m.ratio_sw_eq
    out: list[str] = []
    for key, v in got.items():
        if key not in want:
            out.append(f"{key}: not in the selection table")
            continue
        w = float(want[key])
        if not (v == w or (math.isnan(v) and math.isnan(w))):
            out.append(f"{key}: this report {v!r}, selection table {want[key]}")
    return out


# ----------------------------------------------------------------------------- outputs


def _num(v: float, digits: int = 4) -> str:
    return "—" if not math.isfinite(v) else f"{v:.{digits}g}"


def _ratio_table(nums: Sequence[RowNumbers], which: str) -> list[str]:
    head = ["row", *(f"{e13r.NETWORKS[n][2].split(' ')[0]}" for n in NETS), "three networks, equal weight"]
    rows = []
    for r in nums:
        ratio, eq = (r.ratio_sw, r.ratio_sw_eq) if which == "sw" else (r.ratio_m, r.ratio_m_eq)
        rows.append([f"`{r.variant}`", *(e17s._ratio_ci(ratio[n]) for n in NETS),
                     f"{e17s._r(math.exp(eq))} (log {e17s._r(eq)})" if math.isfinite(eq) else "—"])
    return e17s._table(head, rows)


def long_rows(nums: Sequence[RowNumbers]) -> pd.DataFrame:
    """Long table (e17_select.LONG_COLUMNS) of every row."""
    out: list[dict[str, object]] = []
    for r in nums:
        e, v = f"fam:{r.variant}", r.variant
        for c in ADMIN_CELLS:
            out += e17s._long(e, "hcp_report", "fam", v, "fam", (c[0], e13r.ADMIN_SCHEME, c[1]),
                              {**r.cells[c], "nominal": int(r.nominal[c]), "width_mean": r.width[c],
                               "is_mean": r.isc[c]})
        for src, ratio, eq in (("fam ÷ sw", r.ratio_sw, r.ratio_sw_eq), ("fam ÷ M*", r.ratio_m, r.ratio_m_eq)):
            for n in NETS:
                out += e17s._long(e, "hcp_report", "fam", v, src, (n, e13r.ADMIN_SCHEME, KRG), ratio[n])
            out += e17s._long(e, "hcp_report", "fam", v, src, ("", "", KRG),
                              {"ratio_eq_logmean": eq, "ratio_eq_gm": math.exp(eq) if math.isfinite(eq) else NAN})
    return pd.DataFrame(out, columns=e17s.LONG_COLUMNS)


def write_outputs(inp: e17s.Inputs, nums: Sequence[RowNumbers], fatal: Sequence[str], check: list[str],
                  out: Path, command: str, units_path: Path) -> None:
    """Write the markdown and the long csv.

    Args:
        inp: The inputs.
        nums: Numbers of the six rows.
        fatal: Missing items (non-empty only with --allow-incomplete).
        check: Self-check differences (binding only when fatal is empty).
        out: Markdown path (the csv beside it, same stem).
        command: Command line.
        units_path: admin_units.csv read.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# E17 development stage: the two rows with equal weights per mask (HCP) beside the chosen method (generated by `code/e17_hcp_report.py`, report only, no selection)", ""]
    if fatal:
        lines += [f"**INCOMPLETE: {len(fatal)} item(s) missing (`--allow-incomplete` output; the numbers below represent only the deployments present).**", ""]
    lines += [f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; command: `{command}`.",
              f"- `fam`: {len(inp.fam.dirs)} block directories, {len(inp.fam.deploy)} deployments, targets.csv rows "
              f"{len(inp.fam.targets)}. Dirs: " + (", ".join(sorted({f'`{e17s._rel(d.parent)}`' for d in inp.fam.dirs}))
                                                 or "none"),
              (f"- `sw`: {len(inp.heavy_dirs)} block directories; deployment rows of `{e17s.SW}` (KRG) "
               f"{int((inp.sw['base'] == KRG).sum()) if len(inp.sw) else 0}."),
              f"- `admin_units.csv`: `{e17s._rel(units_path)}`, {len(inp.units)} units.", "", "## Completeness", ""]
    lines += [f"{i + 1}. {s}" for i, s in enumerate(fatal)] if fatal else \
        ["Complete: the administrative deployments of the fam pool match `admin_units.csv` one to one, the six rows × both predictors are all present with the same numbers of targets; SW is present on all administrative deployments; no failure records."]
    exc = sorted(inp.excluded.get("fam", frozenset()))
    lines += ["", "Deployments excluded from the pairing with SW (target sets differ): " + (", ".join(f"{a} #{d}" for a, d in exc) or "none") + ".", ""]
    lines += [("Convention (as in `code/e17_select.py`, functions imported directly): coverage = mean over deployments of the deployment pooled "
               "coverage [t 95% CI] (deployments), nominal = mean ≥ 89% and CI upper end ≥ 90% (`e11_dev._nominal`); width, interval score = "
               "means of the deployment-level values; ratio = per-deployment ratio of interval scores (KRG), geometric mean of the log means [t "
               f"95% CI] (pairs); the SW of ÷ SW is `{e17s.SW}` (abs, own kriging center); ÷ M* is the same run with the same targets, nothing "
               f"excluded; three networks, equal weight = arithmetic mean of the log means of the three networks; α = {e17s.ALPHA}."), ""]
    cell_head = ["row", *(e17s._admin_name(c) for c in ADMIN_CELLS)]
    lines += ["## Mean deployment coverage % [95% CI] (deployments); ✓ = nominal", ""]
    lines += e17s._table(cell_head, [[f"`{r.variant}`", *(e17s._cov_ci(r.cells[c]) + (" ✓" if r.nominal[c] else "")
                                                         for c in ADMIN_CELLS)] for r in nums])
    lines += ["## Share of deployments with coverage below 85% %", ""]
    lines += e17s._table(cell_head, [[f"`{r.variant}`", *(e17s._pct(r.cells[c]["below85"]) for c in ADMIN_CELLS)]
                                     for r in nums])
    lines += ["## Mean width", ""]
    lines += e17s._table(cell_head, [[f"`{r.variant}`", *(_num(r.width[c]) for c in ADMIN_CELLS)] for r in nums])
    lines += ["## Mean interval score", ""]
    lines += e17s._table(cell_head, [[f"`{r.variant}`", *(_num(r.isc[c]) for c in ADMIN_CELLS)] for r in nums])
    lines += ["## Interval-score ratio ÷ SW (KRG)", ""] + _ratio_table(nums, "sw")
    lines += ["## Interval-score ratio ÷ M* (`gam_t_global_f01`, KRG)", ""] + _ratio_table(nums, "m")
    lines += ["## Self-check", ""]
    if fatal:
        lines.append(f"Not counted: input incomplete, the numbers of the M* row need not equal the full numbers of `{MSTAR_ENTRY}`; result of computing anyway: "
                     + (f"{len(check)} item(s) differ." if check else "All items identical."))
    else:
        lines.append(f"The six coverage cells ({', '.join(CHECK_COV)}) and the ÷ SW ratios ({', '.join(CHECK_RATIO)}, three networks, equal-weight log "
                     f"mean) of the M* row are identical item by item to `{MSTAR_ENTRY}` of `evidence/E17_dev_selection.csv` (floating-point equality).")
    out.write_text("\n".join(lines) + "\n")
    long_rows(nums).to_csv(out.with_suffix(".csv"), index=False)


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 1 incomplete (nothing written); 2 bad arguments; 3 self-check failed (nothing written).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--fam", type=Path, nargs="+", required=True, help="fam root(s): block directories or parents")
    ap.add_argument("--sw", type=Path, nargs="+", default=[Path("runs/e13_admin/heavy")])
    ap.add_argument("--admin-units", type=Path, default=Path("splits/admin_20261111/admin_units.csv"))
    ap.add_argument("--selection-csv", type=Path, default=Path("evidence/E17_dev_selection.csv"))
    ap.add_argument("--out", type=Path, default=Path("evidence/E17_dev_hcp.md"))
    ap.add_argument("--allow-incomplete", action="store_true", help="dry run; output marked incomplete")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/e17_hcp_report.py", *(argv if argv is not None else sys.argv[1:])])
    evidence = (ROOT / "evidence").resolve()
    out = args.out.resolve()
    if args.allow_incomplete and out.is_relative_to(evidence):
        logger.error("--allow-incomplete outputs may not be written under %s", evidence)
        return 2
    protected = {args.selection_csv.resolve(), args.selection_csv.resolve().with_suffix(".md")}
    if out in protected or out.with_suffix(".csv") in protected:
        logger.error("--out %s would overwrite the selection files", args.out)
        return 2
    inp = e17s.load_inputs([], args.fam, [], args.sw, args.admin_units, {})
    fatal = completeness(inp)
    if fatal and not args.allow_incomplete:
        for s in fatal:
            logger.error("missing: %s", s)
        logger.error("incomplete (%d items): nothing written", len(fatal))
        return 1
    nums = [row_numbers(inp, v) for v in ROWS]
    check = self_check(nums[0], args.selection_csv)
    for s in check:
        (logger.warning if fatal else logger.error)("self-check: %s", s)
    if check and not fatal:
        logger.error("M* numbers differ from %s: nothing written", args.selection_csv)
        return 3
    logger.info("self-check against %s: %s%s", args.selection_csv, f"{len(check)} differences" if check else "equal",
                " (not binding, input incomplete)" if fatal else "")
    write_outputs(inp, nums, fatal, check, args.out, command, args.admin_units)
    logger.info("written %s and %s", args.out, args.out.with_suffix(".csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
