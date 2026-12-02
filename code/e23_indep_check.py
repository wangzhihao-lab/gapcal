"""Independent recomputation of the headline statistics of the e17fam outputs, straight from targets.csv.

Written to check the report scripts by a second route: nothing of the project is imported, only the csv files are
read. For every directory given (one group of one data set, with one sub-directory per deployment block) and every
predictor it prints, for GapCal (gam_t_global_f01), split conformal prediction (loo_global_sc) and HCP-R (hcp_jk):
the number of deployments, the mean deployment coverage with its 95% t interval, whether the mean is nominal (mean
>= 89% and upper end >= 90%), the mean share of unbounded pairs, the share of deployments below 85% and at or above
90%, the coverage of all pairs pooled, and the geometric mean of the per-deployment interval-score ratio to GapCal
with the 95% t interval of the logs.

Coverage of a deployment = sum(n_pairs * cov) / sum(n_pairs) over its hidden sensors. Interval score of a deployment
= the same weighted mean over the sensors with a finite width. A deployment enters a ratio when both methods have a
finite interval score there.

Run: python code/e23_indep_check.py runs/e23_eea/eea2024/e17fam runs/e23_eea/eea2025/e17fam
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

from scipy import stats

VARIANTS = ("gam_t_global_f01", "loo_global_sc", "hcp_jk")
REF = "gam_t_global_f01"
NOMINAL_MEAN, NOMINAL_UPPER = 0.89, 0.90
SLACK = 1e-12


def t_interval(xs: list[float]) -> tuple[float, float, float]:
    """Mean and 95% t interval of a list with at least two values."""
    n = len(xs)
    m = sum(xs) / n
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = float(stats.t.ppf(0.975, n - 1)) * s / math.sqrt(n)
    return m, m - h, m + h


def read_group(root: Path) -> dict[tuple[str, str], dict[int, dict[str, float]]]:
    """(base, variant) -> deployment -> n, cov, inf (share of unbounded pairs), is.

    Raises:
        ValueError: A deployment appears in two blocks.
    """
    out: dict[tuple[str, str], dict[int, dict[str, float]]] = {}
    for f in sorted(root.glob("*/targets.csv")):
        acc: dict[tuple[str, str, int], list[float]] = {}
        with f.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["variant"] not in VARIANTS:
                    continue
                n = float(r["n_pairs"] or 0)
                if n <= 0 or r["cov"] == "":
                    continue  # a sensor without a valid test pair in this block (rule R, L): no coverage to count
                a = acc.setdefault((r["base"], r["variant"], int(r["deploy"])), [0.0, 0.0, 0.0, 0.0, 0.0])
                w = float(r["width"]) if r["width"] != "" else math.nan
                a[0] += n
                a[1] += n * float(r["cov"])
                if math.isinf(w):
                    a[2] += n
                elif math.isfinite(w) and r["is"] != "":
                    a[3] += n
                    a[4] += n * float(r["is"])
        for (base, variant, d), a in acc.items():
            cell = out.setdefault((base, variant), {})
            if d in cell:
                raise ValueError(f"deployment {d} twice under {root}")
            cell[d] = {"n": a[0], "cov": a[1] / a[0], "inf": a[2] / a[0], "is": a[4] / a[3] if a[3] else math.nan}
    return out


def report(root: Path) -> None:
    """Print the statistics of one group directory."""
    data = read_group(root)
    sys.stdout.write(f"== {root}: {len(list(root.glob('*/targets.csv')))} blocks\n")
    for base in sorted({b for b, _v in data}):
        ref = data.get((base, REF), {})
        for v in VARIANTS:
            cell = data.get((base, v), {})
            ds = sorted(cell)
            if len(ds) < 2:
                sys.stdout.write(f"  {base} {v}: {len(ds)} deployments\n")
                continue
            cov = [cell[d]["cov"] for d in ds]
            m, lo, hi = t_interval(cov)
            nominal = m >= NOMINAL_MEAN - SLACK and hi >= NOMINAL_UPPER - SLACK
            inf = sum(cell[d]["inf"] for d in ds) / len(ds)
            below = sum(c < 0.85 for c in cov) / len(ds)
            ge90 = sum(c >= 0.90 - SLACK for c in cov) / len(ds)
            pooled = sum(cell[d]["n"] * cell[d]["cov"] for d in ds) / sum(cell[d]["n"] for d in ds)
            ratio = "1"
            if v != REF:
                logs = [math.log(cell[d]["is"] / ref[d]["is"]) for d in ds
                        if d in ref and math.isfinite(cell[d]["is"]) and math.isfinite(ref[d]["is"])]
                if len(logs) >= 2:
                    rm, rlo, rhi = t_interval(logs)
                    ratio = f"{math.exp(rm):.3f} [{math.exp(rlo):.3f}, {math.exp(rhi):.3f}] (n={len(logs)})"
                else:
                    ratio = "n/a"
            sys.stdout.write(
                f"  {base:3s} {v:17s} n={len(ds):2d} cov {100 * m:.2f} [{100 * lo:.2f}, {100 * hi:.2f}] "
                f"nominal={nominal} unbounded%={100 * inf:.2f} below85%={100 * below:.1f} ge90%={100 * ge90:.1f} "
                f"pooled={100 * pooled:.2f} ratio/GapCal={ratio}\n")


def main(argv: list[str]) -> int:
    """Command line: one or more group directories."""
    if not argv:
        sys.stderr.write(__doc__ or "")
        return 2
    for a in argv:
        report(Path(a))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
