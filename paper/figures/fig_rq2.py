"""RQ2 figures of the GapCal paper: the density deficit against the coverage of calibration methods.

Main figure (``paper/figures/out/fig_rq2.pdf``, double column, panels (a) to (c)).

Panel (a): coverage at nominal 90% against the density deficit of the unmonitored location, in ten equal-sized
groups of locations pooled over the five environmental networks and three hold-outs (kriging predictor), for split
conformal prediction on the leave-one-out pool, the same pool with the adaptive scale, and GapCal. The thin curve is
the relative-scale identity for exponential-tailed scores, 1 - alpha^{exp(-Delta)}, with the density deficit put in
place of the log scale ratio; it has no fitted parameter. GapCal is ``gam_t_global`` (the v3 main method on the
synthetic gaps). Source: ``evidence/E12_deficit_index_deciles_v3.csv`` (rows ``index == "delta_loo"``,
``base == "krg"``; written by ``code/e12_deficit_deciles_v3.py`` with the frozen functions of
``code/e12_deficit_index.py``; its Split CP columns are asserted equal to ``evidence/E12_deficit_index_deciles.csv``).

Panel (b): coverage of each class of methods against the density deficit of the cell, one point per network and
hold-out (21 cells; kriging predictor), the mean over the methods of the class. The shaded wedge is the first-order
form of the identity, 90 - 100 kappa Delta, for kappa between its values for Student-t (3 d.f.) and half-normal
scores (``KAPPA_RANGE``; constants from ``code/theory_checks_v3/P_constants.py``). GapCal is ``gam_t_global``.
Source: ``evidence/E12_deficit_opponents_cells_v3.csv`` (the stored ``evidence/E12_deficit_opponents_cells.csv`` with
the ``gam_t_global`` rows added by ``code/e12_deficit_deciles_v3.py``; the class points are asserted equal to those of
the stored table).

Panel (c): the prospective test on the AQS leave-one-state-out hold-outs, three years. For every held-out state, the
coverage of split conformal prediction (``loo_global_sc``) predicted from the density deficit before the runs against
the realized coverage, kriging predictor. 2023 (the development year): ``evidence/E13_admin_compare.csv`` (rows
``dataset == "aqs_pm25"``, ``variant == "loo_global_sc"``, ``version == "network"``; predictions of
``evidence/E13_admin_predictions.csv``). 2024 and 2022 (confirmation): predictions ``pred_loo_global_sc`` of
``evidence/E17_conf_predictions_y<year>.csv`` against the deployment coverage of ``loo_global_sc`` in
``runs/e17_conf/y<year>/ours``, joined as ``code/e17_conf_report.py`` (``load_year``, ``pred_vs_actual``) joins them.
The legend gives the year and the Spearman rank correlation (legend title "year (rank corr.)", v4.23; the
legend of (a) names the curve "predicted (Prop. 1)" and the shaded band of (b) carries the label "Prop. 1"). Self-check (exit 1): rho, mean prediction and mean
realized coverage of 2024 and 2022 equal the P8 rows of ``evidence/E17_conf_report.csv`` (krg); those of 2023 round
to 0.76, 85.2 and 86.3.

Second figure, for the supplement (``paper/figures/out/fig_rq2_level95.pdf``, single column, no panel letter; it
was panel (d) of the main figure up to version 4.6): the second level. Coverage of split conformal prediction at the
nominal 95% in ten groups of locations (measured), the prediction obtained by shifting the 90% curve by gamma
(Proposition 1; groups 3 to 10, the first two would need extrapolation), and the prediction that assumes the same
loss in points at both levels. Source: ``evidence/E13_alpha_predcheck.csv`` (rows ``item == "D1"``,
``base == "krg"``).

Every number drawn in both figures is computed here and written to one log (``paper/figures/out/fig_rq2.log``; the
lines of the supplement figure keep their prefix ``(d)``), with the rank correlation and the least-squares slope of
every class.

The previous version (old main method gam_nt_global in (a) and (b); AQI-437, AQS and AURN in (c)) is kept in
``paper/figures/old_v1/fig_rq2.py`` with its outputs in ``paper/figures/out/old_v1/``. Version 4.6 (2026-11-18)
changed only the colours to the paper-wide method colours (Split CP teal, learned scale light blue, GapCal indigo;
classes I-III teal, sand, purple; years 2023, 2024, 2022 grey, green, wine); version 4.5 is kept in
``paper/figures/old_v1/fig_rq2_v45.py`` with its outputs in ``paper/figures/out/old_v45/``. The four-panel version
4.6 (before panel (d) moved to the supplement, 2026-11-19) is kept in ``paper/figures/old_v1/fig_rq2_v46d.py`` with
its outputs in ``paper/figures/out/old_v46d/``.

Run:
    uv run --offline --no-project --python .venv/bin/python --with matplotlib \
        python -I paper/figures/fig_rq2.py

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
from matplotlib.axes import Axes
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "code"))
import e17_conf_report as ecr
import figstyle

logger = logging.getLogger(__name__)

DECILES_CSV = ROOT / "evidence" / "E12_deficit_index_deciles_v3.csv"
DECILES_OLD = ROOT / "evidence" / "E12_deficit_index_deciles.csv"
CELLS_CSV = ROOT / "evidence" / "E12_deficit_opponents_cells_v3.csv"
CELLS_OLD = ROOT / "evidence" / "E12_deficit_opponents_cells.csv"
# The traffic networks are only a contrast in the paper (Section VII-B); panel (b) keeps the 15 cells of the five
# environmental networks and three synthetic hold-outs that the text describes (an earlier version had
# 21 cells, the text 15).
TRAFFIC = frozenset({"metr_la", "pems_bay"})
ADMIN_CSV = ROOT / "evidence" / "E13_admin_compare.csv"
FROZEN = ROOT / "evidence" / "E17_frozen.json"
REPORT_CSV = ROOT / "evidence" / "E17_conf_report.csv"
RUNS = ROOT / "runs" / "e17_conf"
SHIFT_CSV = ROOT / "evidence" / "E13_alpha_predcheck.csv"
OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig_rq2"
OUT_STEM_95 = ROOT / "paper" / "figures" / "out" / "fig_rq2_level95"

ALPHA = 0.1
KAPPA_RANGE = (0.2136, 0.3393)  # kappa_0.1 for |t_3| and half-normal scores (P_constants.py)
BASE = "krg"


@dataclass(frozen=True)
class Series:
    """One class of methods in panel (b): its label, marker, colour and the (method, score) pairs it averages."""

    label: str
    marker: str
    color: str
    members: tuple[tuple[str, str], ...]


CLASSES: tuple[Series, ...] = (
    Series("Class I", "o", figstyle.PALETTE["teal"],
           (("scp_a", "abs"), ("scp_b", "abs"), ("scp_c", "abs"), ("geocp_alg1", "abs"), ("clustercp", "abs"))),
    Series("Class II", "s", figstyle.PALETTE["sand"], (("omnist", "abs"), ("condconf", "abs"))),
    Series("Class III", "^", figstyle.PALETTE["purple"],
           (("sw_snap_global", "abs"), ("gscp_snap_global", "abs"), ("cpmda_radius", "abs"))),
    Series("GapCal", "D", figstyle.PALETTE["indigo"], (("gam_t_global", "abs"),)),
)
# Panel (c): (year, marker, colour); 2023 is the development year (E13), 2024 and 2022 the confirmation years (E17).
ADMIN_YEARS: tuple[tuple[str, str, str], ...] = (
    ("2023", "o", figstyle.GREY),
    ("2024", "s", figstyle.PALETTE["green"]),
    ("2022", "^", figstyle.PALETTE["wine"]),
)
DEV_2023 = (0.76, 85.2, 86.3)  # rho, mean predicted, mean realized of AQS in the previous fig_rq2.log
P8_TOL = 5e-6
SCP_B = "loo_global_sc"
DECILE_LINES: tuple[tuple[str, str, str, str], ...] = (
    ("cov_loo_global_sc", "Split CP", "o", figstyle.PALETTE["teal"]),
    ("cov_loo_t_sc", "Split CP, learned scale", "v", figstyle.PALETTE["lightblue"]),
    ("cov_gam_t_global", "GapCal", "D", figstyle.PALETTE["indigo"]),
)
UNCHANGED_DECILE_COLS: tuple[str, ...] = ("mean", "cov_loo_global_sc", "cov_loo_t_sc")


def _decile_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["index"] == "delta_loo" and r["base"] == BASE]
    if len(rows) != 10:
        raise RuntimeError(f"expected 10 decile rows in {path.name}, got {len(rows)}")
    return sorted(rows, key=lambda r: int(r["decile"]))


def read_deciles() -> dict[str, np.ndarray]:
    """The ten delta_loo rows of the v3 decile table for the kriging predictor.

    Returns:
        Arrays of length 10: ``x`` (mean density deficit of the group) and one coverage column per line, in %.

    Raises:
        RuntimeError: If the table does not hold exactly ten such rows, or if the group means or the two Split CP
            columns differ from the stored table of the previous version.
    """
    rows = _decile_rows(DECILES_CSV)
    old = _decile_rows(DECILES_OLD)
    for col in UNCHANGED_DECILE_COLS:
        a = np.array([float(r[col]) for r in rows])
        b = np.array([float(r[col]) for r in old])
        if not np.array_equal(a, b):
            raise RuntimeError(f"{col} of {DECILES_CSV.name} differs from {DECILES_OLD.name}")
    logger.info("(a) check: %s of %s equal %s value by value", ", ".join(UNCHANGED_DECILE_COLS), DECILES_CSV.name,
                DECILES_OLD.name)
    out = {"x": np.array([float(r["mean"]) for r in rows])}
    for col, _, _, _ in DECILE_LINES:
        out[col] = 100.0 * np.array([float(r[col]) for r in rows])
    return out


def read_cells(path: Path = CELLS_CSV) -> dict[tuple[str, str], dict[tuple[str, str], tuple[float, float]]]:
    """Cell-level density deficit and coverage of every method for the kriging predictor.

    Args:
        path: Cell table (default the v3 table).

    Returns:
        ``{(method, score): {(dataset, scheme): (delta, coverage in %)}}``.
    """
    out: dict[tuple[str, str], dict[tuple[str, str], tuple[float, float]]] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["base"] != BASE:
                continue
            if r["dataset"] in TRAFFIC:  # v4.23h: panel (b) uses the 15 cells the text describes
                continue
            key = (r["method"], r["score"])
            out.setdefault(key, {})[(r["dataset"], r["scheme"])] = (float(r["delta"]), 100.0 * float(r["cov"]))
    return out


def identity_curve(delta: np.ndarray) -> np.ndarray:
    """Coverage in % given by the relative-scale identity for exponential-tailed scores."""
    return 100.0 * (1.0 - ALPHA ** np.exp(-delta))


def draw_deciles(ax: Axes, d: dict[str, np.ndarray]) -> None:
    """Panel (a): coverage of three calibrations against the density deficit, in ten groups of locations."""
    grid = np.linspace(float(d["x"].min()), float(d["x"].max()), 200)
    ax.plot(grid, identity_curve(grid), color=figstyle.GREY, lw=0.8, ls="-", zorder=1, label="predicted (Prop. 1)")
    ax.axhline(100.0 * (1.0 - ALPHA), color=figstyle.LIGHT_GREY, lw=0.7, ls="--", zorder=0)
    for col, label, marker, color in DECILE_LINES:
        ax.plot(d["x"], d[col], marker=marker, ms=3.0, lw=1.0, color=color, label=label, zorder=3)
        logger.info("(a) %s: %s", label, " ".join(f"{v:.1f}" for v in d[col]))
    pred = identity_curve(d["x"])
    err = d["cov_loo_global_sc"] - pred
    logger.info("(a) density deficit (group means): %s", " ".join(f"{v:.3f}" for v in d["x"]))
    logger.info("(a) identity curve at the group means: %s", " ".join(f"{v:.1f}" for v in pred))
    logger.info("(a) Split CP minus identity: %s; mean absolute difference, groups 1-9: %.2f; group 10: %.1f",
                " ".join(f"{v:+.1f}" for v in err), float(np.abs(err[:9]).mean()), float(err[9]))
    ax.set_xlabel(r"Density deficit $\Delta$ of the location")
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(62.0, 96.0)
    ax.legend(loc="lower left", handlelength=1.6, borderaxespad=0.3, labelspacing=0.2, fontsize=7.0)


def class_points(cells: dict[tuple[str, str], dict[tuple[str, str], tuple[float, float]]],
                 s: Series) -> tuple[np.ndarray, np.ndarray]:
    """Mean coverage of the members of a class in every cell where all members have a value.

    Args:
        cells: Output of read_cells.
        s: The class.

    Returns:
        The density deficit and the mean coverage in %, one entry per cell, ordered by cell key.

    Raises:
        RuntimeError: If a member is missing from the table.
    """
    for m in s.members:
        if m not in cells:
            raise RuntimeError(f"{m} not in {CELLS_CSV.name}")
    keys = sorted(set.intersection(*[set(cells[m]) for m in s.members]))
    x = np.array([cells[s.members[0]][k][0] for k in keys])
    y = np.array([np.mean([cells[m][k][1] for m in s.members]) for k in keys])
    return x, y


def draw_cells(ax: Axes, cells: dict[tuple[str, str], dict[tuple[str, str], tuple[float, float]]]) -> None:
    """Panel (b): coverage of each class of methods against the density deficit of the cell."""
    xs = np.linspace(0.0, 0.75, 50)
    ax.fill_between(xs, 90.0 - 100.0 * KAPPA_RANGE[1] * xs, 90.0 - 100.0 * KAPPA_RANGE[0] * xs,
                    color=figstyle.LIGHT_GREY, alpha=0.45, lw=0, zorder=0)
    # v4.23: the shaded band is named in the figure, below the Class I fit, inside the band
    ax.text(0.625, 72.3, "Prop. 1", ha="center", va="center", fontsize=7.0, color=figstyle.GREY, zorder=1)
    ax.axhline(100.0 * (1.0 - ALPHA), color=figstyle.LIGHT_GREY, lw=0.7, ls="--", zorder=0)
    old = read_cells(CELLS_OLD)
    for s in CLASSES:
        x, y = class_points(cells, s)
        if s.label != "GapCal":
            xo, yo = class_points(old, s)
            if not (np.array_equal(x, xo) and np.array_equal(y, yo)):
                raise RuntimeError(f"{s.label} points of {CELLS_CSV.name} differ from {CELLS_OLD.name}")
        rho = float(spearmanr(x, 90.0 - y).statistic)
        slope, icpt = np.polyfit(x, y, 1)
        logger.info("(b) %s: %d cells, %d methods; Spearman(deficit, 90 - coverage) = %.2f; least-squares slope "
                    "%.1f points per unit, intercept %.1f; coverage range %.1f-%.1f", s.label, x.size,
                    len(s.members), rho, float(slope), float(icpt), float(y.min()), float(y.max()))
        ax.scatter(x, y, s=11, marker=s.marker, facecolors="white" if s.label != "GapCal" else s.color,
                   edgecolors=s.color, linewidths=0.8, label=s.label, zorder=3)
        ax.plot(xs, icpt + slope * xs, color=s.color, lw=0.8, zorder=2)
    ax.set_xlabel(r"Density deficit $\Delta$ of the cell")
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(62.0, 96.0)
    ax.set_xlim(-0.04, 0.75)
    ax.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.3, labelspacing=0.2, fontsize=7.0)


def admin_points() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Predicted and realized coverage (%) of split conformal prediction per held-out AQS state, per year.

    Returns:
        ``{year: (predicted, realized)}`` for 2023, 2024 and 2022.

    Raises:
        RuntimeError: If a year has no rows.
    """
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with ADMIN_CSV.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["dataset"] == "aqs_pm25" and r["base"] == BASE
                and r["variant"] == SCP_B and r["version"] == "network"]
    out["2023"] = (100.0 * np.array([float(r["pred"]) for r in rows]),
                   100.0 * np.array([float(r["actual"]) for r in rows]))
    for _record in (FROZEN,):
        if not _record.is_file():
            raise SystemExit(
                f"freeze record not distributed: {_record.name} is not in this repository (README.md, Frozen records)")
    frozen = json.loads(FROZEN.read_text())
    m = ecr.MStar(**{k: frozen["mstar"][k] for k in ("pool", "variant", "synth_variant", "synth_source")})
    fy = {y["year"]: y for y in frozen["years"]}
    for year in ("2024", "2022"):
        yd = ecr.load_year(fy[year], ["ours"], m, RUNS, {})
        j, _rho, _n, _diff = ecr.pred_vs_actual(yd, BASE, "pred_" + SCP_B, {"group": "ours", "variant": SCP_B})
        out[year] = (100.0 * j["pred"].to_numpy(dtype=np.float64), 100.0 * j["cov"].to_numpy(dtype=np.float64))
    for year, (x, _y) in out.items():
        if x.size == 0:
            raise RuntimeError(f"no AQS hold-outs for {year}")
    return out


def p8_values() -> dict[tuple[str, str], float]:
    """P8 rows of the E17 report csv for the kriging base: ``{(year, metric): value}``."""
    with REPORT_CSV.open(newline="") as fh:
        return {(r["year"], r["metric"]): float(r["value"]) for r in csv.DictReader(fh)
                if r["entry"] == "P8" and r["base"] == BASE and r["metric"] in ("n", "rho", "pred_mean", "actual_mean")}


def draw_admin(ax: Axes) -> list[str]:
    """Panel (c): predicted against realized coverage of split conformal prediction per held-out AQS state.

    Returns:
        Self-check failures (empty when every year matches its reference numbers).
    """
    pts = admin_points()
    ref = p8_values()
    failures: list[str] = []
    lo, hi = 55.0, 100.0
    ax.plot([lo, hi], [lo, hi], color=figstyle.LIGHT_GREY, lw=0.7, ls="--", zorder=0)
    for year, marker, color in ADMIN_YEARS:
        x, y = pts[year]
        rho = float(spearmanr(x, y).statistic)
        logger.info("(c) AQS %s: %d states; Spearman(predicted, realized) = %.4f; mean predicted %.2f, realized %.2f; "
                    "mean absolute error %.1f points; realized below the axis (%.0f%%): %d", year, x.size, rho,
                    float(x.mean()), float(y.mean()), float(np.abs(x - y).mean()), lo, int(np.sum(y < lo)))
        if year == "2023":
            got = (round(rho, 2), round(float(x.mean()), 1), round(float(y.mean()), 1))
            if got != DEV_2023:
                failures.append(f"2023: (rho, pred mean, realized mean) rounded {got}, previous log {DEV_2023}")
            else:
                logger.info("(c) check 2023: rounded (%.2f, %.1f, %.1f) = previous log", *got)
        else:
            want = (ref.get((year, "rho")), ref.get((year, "pred_mean")), ref.get((year, "actual_mean")))
            have = (rho, float(x.mean()) / 100.0, float(y.mean()) / 100.0)
            if any(w is None or abs(w - h) > P8_TOL for w, h in zip(want, have, strict=True)):
                failures.append(f"{year}: (rho, pred mean, actual mean) {have}, P8 {want}")
            else:
                logger.info("(c) check %s: rho %.4f, pred mean %.4f, actual mean %.4f = P8 (krg)", year, *have)
        ax.scatter(x, y, s=9, marker=marker, facecolors="white", edgecolors=color, linewidths=0.7,
                   label=f"{year} ({rho:.2f})", zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted coverage (%)")
    ax.set_ylabel("Realized coverage (%)")
    ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.3, labelspacing=0.2, fontsize=7.0,
              title="year (rank corr.)", title_fontsize=7.0, alignment="left")
    return failures


def draw_shift(ax: Axes) -> None:
    """Supplement figure (old panel (d)): coverage at the nominal 95%, measured, and predicted from the 90% curve by the shift relation."""
    with SHIFT_CSV.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["item"] == "D1" and r["base"] == BASE]
    if len(rows) != 10:
        raise RuntimeError(f"expected 10 D1 rows for {BASE}, got {len(rows)}")
    rows.sort(key=lambda r: float(r["decile"]))
    x = np.array([float(r["delta_mean"]) for r in rows])
    meas = 100.0 * np.array([float(r["cov95"]) for r in rows])
    naive = 100.0 * np.array([float(r["pred_naive"]) for r in rows])
    counted = np.array([r["counted"] == "True" for r in rows])
    shift = 100.0 * np.array([float(r["pred_shift"]) if c else np.nan for r, c in zip(rows, counted)])
    err = shift[counted] - meas[counted]
    logger.info("(d) gamma = %.4f; measured 95%% coverage: %s", float(rows[0]["gamma"]),
                " ".join(f"{v:.1f}" for v in meas))
    logger.info("(d) shift prediction (groups counted: %s): %s", " ".join(str(i + 1) for i in np.flatnonzero(counted)),
                " ".join(f"{v:.1f}" for v in shift[counted]))
    logger.info("(d) shift minus measured: %s; mean absolute error %.2f, signed %.2f; without the last group %.2f; "
                "same-loss prediction mean absolute error on the same groups %.2f",
                " ".join(f"{v:+.1f}" for v in err), float(np.abs(err).mean()), float(err.mean()),
                float(np.abs(err[:-1]).mean()), float(np.abs(naive[counted] - meas[counted]).mean()))
    ax.axhline(95.0, color=figstyle.LIGHT_GREY, lw=0.7, ls="--", zorder=0)
    ax.plot(x, meas, marker="o", ms=3.0, lw=1.0, color=figstyle.PALETTE["teal"], label="measured", zorder=3)
    ax.plot(x[counted], shift[counted], marker="x", ms=3.5, lw=0.9, color=figstyle.PALETTE["rose"],
            label="shifted 90% curve", zorder=4)
    ax.plot(x, naive, lw=0.8, ls=":", color=figstyle.GREY, label="same loss in points", zorder=2)
    ax.set_xlabel(r"Density deficit $\Delta$ of the location")
    ax.set_ylabel("Coverage at 95% (%)")
    ax.set_ylim(74.0, 100.0)
    ax.legend(loc="lower left", handlelength=1.6, borderaxespad=0.3, labelspacing=0.2, fontsize=7.0)


def main() -> int:
    """Build the RQ2 main figure and the supplement figure (SVG, PDF, PNG) and the log.

    Returns:
        1 when a self-check of panel (c) fails (nothing is saved then), else 0.
    """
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

    figstyle.apply()
    fig, axes = plt.subplots(1, 3, figsize=(figstyle.COL2, 1.62))
    draw_deciles(axes[0], read_deciles())
    draw_cells(axes[1], read_cells())
    failures = draw_admin(axes[2])
    for ax, tag in zip(axes, "abc"):
        ax.set_title(f"({tag})", loc="left", fontsize=8, pad=2)
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.22, top=0.91, wspace=0.26)

    # Canvas a little larger than 3.40 x 1.55 in so that the tight bounding box of the saved file is about that size.
    fig95, ax95 = plt.subplots(1, 1, figsize=(3.51, 1.59))
    draw_shift(ax95)
    fig95.subplots_adjust(left=0.14, right=0.99, bottom=0.24, top=0.97)
    if failures:
        for f in failures:
            logger.error("SELF-CHECK FAILED: %s", f)
        return 1
    for f, stem in ((fig, OUT_STEM), (fig95, OUT_STEM_95)):
        figstyle.save(f, stem)
        f.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    return 0


if __name__ == "__main__":
    sys.exit(main())
