"""Hyperparameter sensitivity of GapCal (kriging predictor) on the three development data sets, single column.

A 2 x 5 grid of small panels. v4.23 (2026-11-30): the axis titles name each hyperparameter in full, so the caption
needs no list of abbreviations; the figure is 0.10 in taller for the two-line titles. Columns are the five factors varied in E21 (calibration times, share of regions used in
the family, boosting rounds, leaves per tree, neighbours); each column shows the three values of the factor, equally
spaced, with the frozen setting among them. Rows:

top     mean deployment coverage (%) of GapCal under the administrative hold-out; dashed grey line at 90%.
bottom  interval-score ratio of the setting to the frozen setting (geometric mean over deployments, ``ratio_gm``);
        grey line at 1.00 and a light grey band 0.95-1.05.

Three lines, all GapCal indigo, one per data set: AQI-437 (circles, solid), AQS 2023 (squares, dashed), AURN 2023
(triangles, dotted). The frozen setting is a filled marker, the other settings open. AURN 2023 has no quarter-family
run (by design), so that point is missing. No error bars (the intervals are in the supplementary table).

The only input is ``evidence/E21_sens.csv`` (written by ``code/e21_report.py``); only the rows with ``base == krg``
are used. Self-checks (exit 1, nothing written, when one fails): every frozen row has ``ratio_gm == 1`` and status
``ok``; every changed setting has status ``ok`` except AURN 2023 ``fam025`` (``not run``); after drawing, every y value
of every plotted line equals the value of its csv row. Every value drawn is written to
``paper/figures/out/fig_sens.log``.

Run:
    uv run --offline --no-project --python .venv/bin/python --with matplotlib \
        python -I paper/figures/fig_sens.py

"""

from __future__ import annotations

import csv
import logging
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle

logger = logging.getLogger(__name__)

CSV_PATH = ROOT / "evidence" / "E21_sens.csv"
OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig_sens"
BASE = "krg"  # kriging predictor only

# Data sets: (block in csv, legend label, marker, line style, horizontal offset in tick units)
DATASETS: list[tuple[str, str, str, str, float]] = [
    ("aqi437_2023", "AQI-437", "o", "-", -0.15),
    ("aqs_2023", "AQS 2023", "s", "--", 0.0),
    ("aurn_2023", "AURN 2023", "^", ":", 0.15),
]
# Factors (columns): (x-axis title, three settings in display order, three tick labels)
FACTORS: list[tuple[str, list[str], list[str]]] = [
    ("calibration\ntimes", ["cal025", "cal050", "frozen"], ["250", "500", "1000"]),
    ("share of\nother regions", ["fam025", "fam050", "frozen"], ["1/4", "1/2", "1"]),
    ("boosting\nrounds", ["iter050", "frozen", "iter200"], ["100", "200", "400"]),
    ("leaves\nper tree", ["depthm1", "frozen", "depthp1"], ["7", "15", "31"]),
    ("nearest\nsensors", ["nbr050", "frozen", "nbr200"], ["3", "5", "10"]),
]
NOT_RUN = {("aurn_2023", "fam025")}  # by design (E21 design 2.1, item 1)

COLOR = figstyle.PALETTE["indigo"]  # GapCal throughout the paper
FS = 7.0  # every text in the figure
ROWS: tuple[int, ...] = (0,)  # rows drawn: 0 = coverage, 1 = interval-score ratio ((0, 1) draws both)
FIG_W = 3.40  # inches; saved at exactly this size (no tight bounding box)
FIG_H = 1.60 if len(ROWS) == 2 else 1.08
LEFT, RIGHT, BOTTOM, TOP = 0.42, 0.02, 0.37, 0.16  # margins in inches (two-line axis titles, v4.23)
GAP_X, GAP_Y = 0.045, 0.05  # gaps between panels in inches
COV_LIM, COV_TICKS = (89.0, 94.0), [90, 92, 94]
RAT_LIM, RAT_TICKS = (0.93, 1.07), [0.95, 1.00, 1.05]
XLIM = (-0.38, 2.38)


class CheckError(RuntimeError):
    """A self-check of the figure data failed."""


Cell = tuple[float, float]  # (coverage %, interval-score ratio); NaN when not run


def read_cells(path: Path = CSV_PATH) -> dict[tuple[str, str], Cell]:
    """Read the kriging rows of the E21 csv and check them.

    Args:
        path: The csv written by ``code/e21_report.py``.

    Returns:
        ``(block, setting) -> (coverage in %, interval-score ratio)``; NaN for the settings that were not run.

    Raises:
        CheckError: A row is missing or duplicated, a frozen ratio is not 1, or a status is not the expected one.
    """
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["base"] == BASE]
    cells: dict[tuple[str, str], Cell] = {}
    for r in rows:
        key = (r["block"], r["setting"])
        if key in cells:
            raise CheckError(f"duplicate csv row {key}")
        if key in NOT_RUN:
            if r["status"] != "not run" or r["cov_mean"] or r["ratio_gm"]:
                raise CheckError(f"{key} should be 'not run' with no values, got status {r['status']!r}")
            cells[key] = (math.nan, math.nan)
            continue
        if r["status"] != "ok":
            raise CheckError(f"{key} has status {r['status']!r}")
        cov, ratio = 100.0 * float(r["cov_mean"]), float(r["ratio_gm"])
        if r["setting"] == "frozen" and ratio != 1.0:
            raise CheckError(f"{key}: frozen interval-score ratio is {ratio!r}, not 1")
        cells[key] = (cov, ratio)
    needed = {(b, s) for b, *_ in DATASETS for _t, settings, _l in FACTORS for s in settings}
    missing = needed - set(cells)
    if missing:
        raise CheckError(f"csv rows missing: {sorted(missing)}")
    return cells


def series(cells: dict[tuple[str, str], Cell], block: str, settings: list[str], which: int) -> np.ndarray:
    """The three y values of one data set in one column (``which`` 0 = coverage, 1 = ratio)."""
    return np.array([cells[(block, s)][which] for s in settings])


def draw(cells: dict[tuple[str, str], Cell]) -> tuple[plt.Figure, list[tuple[Line2D, str, str, int]]]:
    """Draw the 2 x 5 grid; return the figure and every plotted line with its (block, factor index, row)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    pw = (FIG_W - LEFT - RIGHT - 4 * GAP_X) / 5
    ph = (FIG_H - BOTTOM - TOP - (len(ROWS) - 1) * GAP_Y) / len(ROWS)
    drawn: list[tuple[Line2D, str, str, int]] = []
    axes: dict[int, list[plt.Axes]] = {row: [] for row in ROWS}
    x = np.arange(3, dtype=float)
    for j, (title, settings, ticks) in enumerate(FACTORS):
        for k, row in enumerate(ROWS):
            bottom = BOTTOM + (len(ROWS) - 1 - k) * (ph + GAP_Y)
            ax = fig.add_axes(((LEFT + j * (pw + GAP_X)) / FIG_W, bottom / FIG_H, pw / FIG_W, ph / FIG_H))
            axes[row].append(ax)
            if row == 0:
                ax.axhline(90.0, color=figstyle.LIGHT_GREY, lw=0.7, ls="--", zorder=0)
            else:
                for level in (0.95, 1.05):  # the band named in the text: within 5% of the frozen setting
                    ax.axhline(level, color=figstyle.LIGHT_GREY, lw=0.6, ls=":", zorder=0)
                ax.axhline(1.0, color=figstyle.LIGHT_GREY, lw=0.6, zorder=1)
            for block, _label, marker, ls, dx in DATASETS:
                y = series(cells, block, settings, row)
                (line,) = ax.plot(x + dx, y, color=COLOR, lw=0.9, ls=ls, zorder=2)
                drawn.append((line, block, settings[0] + ".." + settings[2], row))
                for xi, yi, s in zip(x + dx, y, settings, strict=True):
                    if math.isnan(yi):
                        continue
                    ax.plot([xi], [yi], ls="none", marker=marker, ms=3.4, mew=0.8, color=COLOR,
                            markerfacecolor=COLOR if s == "frozen" else "white", zorder=3)
            ax.set_xlim(*XLIM)
            ax.set_xticks(x, ticks)
            ax.tick_params(axis="both", labelsize=FS, length=2.0, pad=1.5)
            ax.set_ylim(*(COV_LIM if row == 0 else RAT_LIM))
            ax.set_yticks(COV_TICKS if row == 0 else RAT_TICKS)
            if row != ROWS[-1]:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel(title, fontsize=FS, labelpad=1.5, linespacing=0.95)
            if j > 0:
                ax.tick_params(axis="y", labelleft=False)
    if 0 in axes:
        axes[0][0].set_ylabel("Coverage (%)", fontsize=FS, labelpad=2.0)
    if 1 in axes:
        axes[1][0].set_yticks(RAT_TICKS, [f"{t:.2f}" for t in RAT_TICKS])
        axes[1][0].set_ylabel("IS ratio", fontsize=FS, labelpad=2.0)
    fig.align_ylabels([axes[row][0] for row in ROWS])

    handles = [Line2D([], [], color=COLOR, lw=0.9, ls=ls, marker=marker, ms=3.4, mew=0.8, markerfacecolor="white",
                      label=label) for _b, label, marker, ls, _dx in DATASETS]
    # One row; the counts of deployments and the meaning of the filled marker are in the caption.
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=((LEFT + (FIG_W - RIGHT)) / 2 / FIG_W, (FIG_H - TOP) / FIG_H), ncol=3,
               fontsize=FS, handlelength=2.0, handletextpad=0.3, columnspacing=1.4, borderaxespad=0.1,
               borderpad=0.1, labelspacing=0.25)
    return fig, drawn


def check_drawn(cells: dict[tuple[str, str], Cell], drawn: list[tuple[Line2D, str, str, int]]) -> int:
    """Check that every plotted y value equals its csv value; return the number of values checked."""
    n = 0
    lookup = {settings[0] + ".." + settings[2]: settings for _t, settings, _l in FACTORS}
    for line, block, tag, row in drawn:
        want = series(cells, block, lookup[tag], row)
        got = np.asarray(line.get_ydata(), dtype=float)
        if not np.array_equal(got, want, equal_nan=True):
            raise CheckError(f"plotted {block} {tag} row {row}: {got} != csv {want}")
        n += int(np.sum(~np.isnan(got)))
    if len(drawn) != len(ROWS) * len(FACTORS) * len(DATASETS):
        raise CheckError(f"{len(drawn)} lines drawn, expected {len(ROWS) * len(FACTORS) * len(DATASETS)}")
    return n


def check_layout(fig: plt.Figure) -> None:
    """Stop when the legend or any text falls outside the figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox
    for txt in fig.findobj(match=lambda a: hasattr(a, "get_text") and a.get_visible()):
        if not txt.get_text():
            continue
        bb = txt.get_window_extent(renderer)
        if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
            raise CheckError(f"text {txt.get_text()!r} outside the figure: {bb.bounds}")
    # the axis titles are written out in full (v4.23), so neighbouring ones must not touch
    titles = [ax.xaxis.label for ax in fig.axes if ax.xaxis.label.get_text()]
    boxes = [t.get_window_extent(renderer) for t in titles]
    for (ta, ba), (tb, bb) in zip(zip(titles, boxes), zip(titles[1:], boxes[1:])):
        if ba.x1 + 2.0 > bb.x0:
            raise CheckError(f"axis titles {ta.get_text()!r} and {tb.get_text()!r} touch")


def log_values(cells: dict[tuple[str, str], Cell]) -> None:
    """Write every drawn value, then the extremes of each row."""
    logger.info("E21 hyperparameter sensitivity, GapCal, kriging predictor; source %s", CSV_PATH.relative_to(ROOT))
    logger.info("values: coverage = 100 * cov_mean (percent); ratio = ratio_gm (interval-score ratio to frozen)")
    for title, settings, ticks in FACTORS:
        logger.info("[%s]", title.replace("\n", " "))
        for block, label, *_ in DATASETS:
            parts = []
            for s, t in zip(settings, ticks, strict=True):
                cov, rat = cells[(block, s)]
                parts.append(f"{t} ({s}): not run" if math.isnan(cov) else f"{t} ({s}): cov {cov:.4f} ratio {rat:.6f}")
            logger.info("  %s: %s", label, "; ".join(parts))
    for which, name in ((0, "coverage (%)"), (1, "IS ratio")):
        vals = [(v[which], b, s) for (b, s), v in cells.items()
                if not math.isnan(v[which]) and any(s in f[1] for f in FACTORS)]
        lo, hi = min(vals), max(vals)
        logger.info("%s min %.6f (%s, %s); max %.6f (%s, %s)", name, lo[0], lo[1], lo[2], hi[0], hi[1], hi[2])


def main() -> int:
    """Read, check, draw and write SVG, PDF and the log; 1 when a check fails."""
    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(), logging.FileHandler(OUT_STEM.with_suffix(".log"),
                                                                                    mode="w")]
    logger.setLevel(logging.INFO)
    for hnd in handlers:
        hnd.setFormatter(fmt)
        logger.addHandler(hnd)
    try:
        cells = read_cells()
        log_values(cells)
        figstyle.apply()
        fig, drawn = draw(cells)
        n = check_drawn(cells, drawn)
        logger.info("check: %d plotted values equal their csv rows; frozen ratio = 1 in all %d data sets", n,
                    len(DATASETS))
        check_layout(fig)
        logger.info("check: all text inside the %.2f x %.2f in figure", FIG_W, FIG_H)
    except CheckError as exc:
        logger.error("CHECK FAILED, nothing written: %s", exc)
        return 1
    for ext in (".svg", ".pdf"):
        fig.savefig(OUT_STEM.with_suffix(ext))
        logger.info("wrote %s", OUT_STEM.with_suffix(ext).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
