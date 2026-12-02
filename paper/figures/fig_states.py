"""State-level figure of the GapCal paper: empirical distribution of the coverage of the held-out states (AQS).

Two panels, (a) AQS 2024 (46 states) and (b) AQS 2022 (42 states), leave-one-state-out at the nominal 90%, kriging
base. Each panel draws, for Split CP, SW, sLSCP and GapCal, the empirical distribution function of the deployment-level
coverage of the held-out states: the share of states whose coverage is at most the value on the horizontal axis.
Deployment-level coverage is the share of all valid (location, test time) pairs of the deployment covered by the
interval (e11_dev.per_deploy_metrics), read as code/e17_conf_report.py reads it (frozen file evidence/E17_frozen.json,
outputs runs/e17_conf/y<year>/<group>):

* Split CP: leave-one-out pool, no scale, ``loo_global_sc`` of the ``ours`` group;
* SW: ``sw_snap_global`` / abs (own centre, predictor gp) of the ``heavy`` group;
* sLSCP: ``slscp_snap_global`` / abs (predictor gp) of the ``heavy`` group;
* GapCal: ``gam_t_global_f01`` of the ``e17fam`` group (the frozen M* on the administrative gaps).

Thin vertical lines mark 85% (dotted) and the nominal 90% (dashed). The horizontal axis is cut at 70%; states below it
are counted in the curve (it starts above 0) and listed in the log.

The log (``paper/figures/out/fig_states.log``) gives per method and year the number of states, the mean coverage, the
share of states below 85%, the share at or above 90% and the three lowest states. Self-check (exit 1 on failure): the
share below 85% of GapCal and SW equals the P7 rows of ``evidence/E17_conf_report.csv`` (``mstar_below85``,
``sw_below85``, krg) and the mean coverage of every method equals its ``compare`` row (``cov_mean``, admin, krg).

Run:
    uv run --offline --no-project --python .venv/bin/python --with matplotlib \
        python -I paper/figures/fig_states.py

"""

from __future__ import annotations

import csv
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "code"))
import e17_conf_report as ecr
import figstyle

logger = logging.getLogger(__name__)

FROZEN = ROOT / "evidence" / "E17_frozen.json"
REPORT_CSV = ROOT / "evidence" / "E17_conf_report.csv"
RUNS = ROOT / "runs" / "e17_conf"
OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig_states"

BASE = "krg"
YEARS: tuple[tuple[str, str], ...] = (("2024", "(a) AQS 2024"), ("2022", "(b) AQS 2022"))
GROUPS: tuple[str, ...] = ("ours", "heavy", "e17fam")
LOW, NOMINAL = 0.85, 0.90
X_LO = 70.0
TOL = 5e-6  # the report csv keeps about six significant digits

# FIPS state codes of admin_units.csv -> postal abbreviations (for the log only).
FIPS: dict[str, str] = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE", "11": "DC",
    "12": "FL", "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY",
    "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT",
    "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH",
    "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT",
    "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI", "56": "WY", "72": "PR",
}


@dataclass(frozen=True)
class Method:
    """One curve: label, where its rows are (group, method, score, predictor), P7 metric name, style."""

    label: str
    group: str
    method: str
    predictor: str | None
    p7_metric: str | None
    color: str
    ls: str
    lw: float


# Colours follow the palette order (GapCal takes the first, indigo); the fourth slot uses wine instead of the light
# blue, which is too pale for a thin dotted line.
METHODS: tuple[Method, ...] = (
    Method("Split CP", "ours", "loo_global_sc", None, None, figstyle.PALETTE["teal"], "--", 1.0),
    Method("SW", "heavy", "sw_snap_global", "gp", "sw_below85", figstyle.PALETTE["wine"], "-.", 1.0),
    Method("sLSCP", "heavy", "slscp_snap_global", "gp", None, figstyle.PALETTE["rose"], ":", 1.1),
    Method("GapCal", "e17fam", "gam_t_global_f01", None, "mstar_below85", figstyle.PALETTE["indigo"], "-", 1.6),
)


def load_years() -> dict[str, tuple[ecr.YearData, pd.DataFrame]]:
    """Read the confirmation outputs of the two AQS years as e17_conf_report does.

    Returns:
        ``{year: (YearData, admin_units rows)}``.
    """
    for _record in (FROZEN,):
        if not _record.is_file():
            raise SystemExit(
                f"freeze record not distributed: {_record.name} is not in this repository (README.md, Frozen records)")
    frozen = json.loads(FROZEN.read_text())
    m = ecr.MStar(**{k: frozen["mstar"][k] for k in ("pool", "variant", "synth_variant", "synth_source")})
    if m.variant != "gam_t_global_f01" or m.admin_group != "e17fam":
        raise RuntimeError(f"frozen M* is {m}, the figure expects gam_t_global_f01 of e17fam")
    fy = {y["year"]: y for y in frozen["years"]}
    out = {}
    for year, _ in YEARS:
        yd = ecr.load_year(fy[year], list(GROUPS), m, RUNS, {})
        out[year] = (yd, yd.units)
    return out


def coverage(yd: ecr.YearData, me: Method) -> pd.DataFrame:
    """Per held-out state: deploy and coverage (fraction) of one method, kriging base, finite values only."""
    r = ecr.rows_of(yd.frame, "admin", BASE, me.group, me.method, "abs", me.predictor)
    r = r[np.isfinite(r["cov"].to_numpy(dtype=np.float64))]
    return r[["deploy", "cov"]].reset_index(drop=True)


def report_values() -> dict[tuple[str, str, str, str, str], float]:
    """P7 and compare rows of the report csv: ``{(entry, year, source, method, metric): value}`` (admin, krg)."""
    out: dict[tuple[str, str, str, str, str], float] = {}
    with REPORT_CSV.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] != "admin" or r["base"] != BASE:
                continue
            if r["entry"] == "P7" or (r["entry"] == "compare" and r["metric"] == "cov_mean"):
                out[(r["entry"], r["year"], r["source"], r["method"], r["metric"])] = float(r["value"])
    return out


def ecdf_draw(ax: Axes, cov_pct: np.ndarray, me: Method) -> None:
    """Step curve of the empirical distribution function, from the left edge of the axis to 100%."""
    x = np.sort(cov_pct)
    n = x.size
    xs = np.concatenate([[min(X_LO - 1.0, x[0] - 1.0)], x, [101.0]])
    ys = np.concatenate([[0.0], np.arange(1, n + 1) / n, [1.0]])
    ax.step(xs, ys, where="post", color=me.color, ls=me.ls, lw=me.lw, label=me.label,
            zorder=4 if me.label == "GapCal" else 3)


def main() -> int:
    """Build the figure, write SVG, PDF, PNG and the log; return 1 when the self-check fails."""
    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(),
                                       logging.FileHandler(OUT_STEM.with_suffix(".log"), mode="w")]
    for name in (__name__, "figstyle"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        for hnd in handlers:
            hnd.setFormatter(fmt)
            lg.addHandler(hnd)

    data = load_years()
    ref = report_values()
    figstyle.apply()
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.COL1, 2.1), sharey=True)
    failures: list[str] = []
    for ax, (year, title) in zip(axes, YEARS, strict=True):
        yd, units = data[year]
        names = {int(d): str(u) for d, u in zip(units["deploy"], units["unit_id"], strict=True)}
        for me in METHODS:
            c = coverage(yd, me)
            cov = c["cov"].to_numpy(dtype=np.float64)
            below = float(np.mean(cov < LOW))
            at90 = float(np.mean(cov >= NOMINAL))
            low3 = c.sort_values("cov").head(3)
            low3_txt = ", ".join(f"{FIPS.get(names[int(d)], names[int(d)])} {100 * v:.1f}"
                                 for d, v in zip(low3["deploy"], low3["cov"], strict=True))
            n_cut = int(np.sum(100.0 * cov < X_LO))
            logger.info("AQS %s %-8s: %d states; mean coverage %.2f%%; below 85%%: %.4f; at or above 90%%: %.4f; "
                        "lowest three: %s; below the axis (%.0f%%): %d", year, me.label, cov.size, 100 * cov.mean(),
                        below, at90, low3_txt, X_LO, n_cut)
            if len(units) != cov.size:
                failures.append(f"{year} {me.label}: {cov.size} states, admin_units.csv has {len(units)}")
            want_mean = ref.get(("compare", year, me.group, me.method, "cov_mean"))
            if want_mean is None or abs(want_mean - float(cov.mean())) > TOL:
                failures.append(f"{year} {me.label}: mean {cov.mean():.6f}, report csv compare cov_mean {want_mean}")
            if me.p7_metric is not None:
                src, meth = ("", "") if me.p7_metric == "mstar_below85" else (me.group, me.method)
                want = ref.get(("P7", year, src, meth, me.p7_metric))
                if want is None or abs(want - below) > TOL:
                    failures.append(f"{year} {me.label}: below 85% {below:.6f}, report csv P7 {me.p7_metric} {want}")
                else:
                    logger.info("  self-check %s %s: below 85%% %.4f = P7 %s %.4f", year, me.label, below,
                                me.p7_metric, want)
            if want_mean is not None and abs(want_mean - float(cov.mean())) <= TOL:
                logger.info("  self-check %s %s: mean %.4f = compare cov_mean %.4f", year, me.label, cov.mean(),
                            want_mean)
            ecdf_draw(ax, 100.0 * cov, me)
        for x, ls, tag in ((85.0, ":", "85%"), (90.0, "--", "90%")):
            ax.axvline(x, color=figstyle.GREY, lw=0.6, ls=ls, zorder=1)
            ax.text(x - 0.6, 0.98, tag, ha="right", va="top", fontsize=7, color=figstyle.GREY)
        ax.set_xlim(X_LO, 100.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xticks([70, 80, 90, 100])
        ax.set_title(title, fontsize=8, pad=2)
    axes[0].set_ylabel("Share of states")
    fig.supxlabel("Coverage of the held-out state (%)", fontsize=8, y=0.0, va="bottom")
    handles = [Line2D([], [], color=me.color, ls=me.ls, lw=me.lw) for me in METHODS]
    fig.legend(handles, [me.label for me in METHODS], loc="upper center", ncol=4, bbox_to_anchor=(0.54, 1.0),
               handlelength=2.2, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1, fontsize=7.5)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.165, top=0.82, wspace=0.2)
    if failures:
        for f in failures:
            logger.error("SELF-CHECK FAILED: %s", f)
        return 1
    logger.info("self-check passed: P7 below-85%% shares (GapCal, SW) and compare cov_mean of all four methods, both "
                "years (tolerance %.0e)", TOL)
    figstyle.save(fig, OUT_STEM)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    return 0


if __name__ == "__main__":
    sys.exit(main())
