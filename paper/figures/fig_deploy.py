"""Coverage of every held-out area under four methods on three data sets (kriging predictor), single column.

Three stacked panels with one shared horizontal axis (coverage of the held-out area, 50-100%): (a) AQS 2024, 46
states; (b) AURN 2024, 12 regions; (c) EEA 2024, 23 countries; frozen protocol (calibration and test times
interleaved), the setting of the Cov. column of table III (paper/tables/v3/tab_confirm.tex). Each panel has four rows,
top to bottom Split CP, SW, HCP-R, GapCal. In each row: one small translucent dot per held-out area (offset up or down
by a fixed rule so that close dots do not overlap: dots are placed in order of coverage, each on the first of the
levels 0, +1, -1, +2, -2 (times DOT_STEP) that has no dot within DOT_DX points, else on the level with the most room;
no random numbers), the mean over the
areas (larger marker, black edge) and its t 95% interval (black line with end caps). Vertical lines: 85% (grey,
dotted) and the nominal 90% (grey, dashed). Right of the axes, aligned with each row: the share of areas below 85%
and the interval-score ratio to GapCal, the <85 and Ratio columns of table III (strings from the json). An area below
50% would be drawn at 50 as a left-pointing triangle and listed in the log (there is none in the current data).

Method colours and markers are the paper-wide ones: Split CP teal circle, SW wine down-triangle, HCP-R purple
up-triangle, GapCal indigo diamond (the markers are those of the mean; the per-area dots are circles).

Inputs (only these): paper/figures/data/fig_deploy.csv and fig_deploy.json, written by code/fig_deploy_data.py, which
checks them against table III. Checked here (exit 1, nothing written): every data set x method of the json has its
number of areas in the csv, and the csv mean equals the json mean within 1e-6 points.

Outputs: paper/figures/out/fig_deploy.{svg,pdf,png}; the numbers drawn are appended to paper/figures/out/fig_deploy.log
(the section of a previous run of this script is replaced; the section of fig_deploy_data.py is kept).

Run (after code/fig_deploy_data.py):
    uv run --offline --no-project --python .venv/bin/python --with matplotlib \
        python -I paper/figures/fig_deploy.py

"""

from __future__ import annotations

import csv
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle

logger = logging.getLogger(__name__)

DATA_CSV = ROOT / "paper" / "figures" / "data" / "fig_deploy.csv"
DATA_JSON = ROOT / "paper" / "figures" / "data" / "fig_deploy.json"
OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig_deploy"
LOG_MARK = "== paper/figures/fig_deploy.py =="

FIG_W, FIG_H = 3.40, 2.00  # inches; saved at exactly this size (no tight bounding box)
LABEL_W = 0.19  # room for the rotated panel label (two lines) left of the method names
LEFT = 0.47 + LABEL_W  # method names plus the panel label
COL_W = (0.30, 0.38)  # widths of the two text columns right of the axes (right-aligned in each)
RIGHT_PAD = 0.03
AX_W = FIG_W - LEFT - sum(COL_W) - RIGHT_PAD
BOTTOM, TOP_PAD, GAP = 0.31, 0.12, 0.025  # inches
PANEL_H = (FIG_H - BOTTOM - TOP_PAD - 2 * GAP) / 3
FS = 7.0  # panel titles, right-hand columns and their headings

X_MIN, X_MAX = 50.0, 100.0
LOW, NOMINAL = 85.0, 90.0
LINE_GREY = "#8C8C8C"  # the 85% and 90% lines
Y_LO, Y_HI = -0.52, 3.52  # rows at 3, 2, 1, 0; the panel label is rotated, left of the method names
DOT_STEP, DOT_DX = 0.15, 0.75  # vertical step of the dot levels (rows) and the x distance (points) that counts as close
DOT_LEVELS = (0, 1, -1, 2, -2)
DOT_MS, DOT_ALPHA = 2.3, 0.5
MEAN_MS = 4.6


@dataclass(frozen=True)
class Style:
    """Colour and marker of one method (paper-wide mapping)."""

    name: str
    color: str
    marker: str


STYLES: tuple[Style, ...] = (
    Style("Split CP", figstyle.PALETTE["teal"], "o"),
    Style("SW", figstyle.PALETTE["wine"], "v"),
    Style("HCP-R", figstyle.PALETTE["purple"], "^"),
    Style("GapCal", figstyle.PALETTE["indigo"], "D"),
)
ROW_Y = {s.name: float(len(STYLES) - 1 - i) for i, s in enumerate(STYLES)}  # top to bottom


class CheckError(RuntimeError):
    """The csv and the json do not agree; nothing is written."""


def read() -> tuple[dict[str, Any], dict[tuple[str, str], np.ndarray]]:
    """Read the json and the csv and check that they agree.

    Returns:
        (json, (data set, method) -> per-area coverage in % in deployment order).

    Raises:
        CheckError: A count or a mean differs, or a method of the json is not drawn here.
    """
    meta = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    with DATA_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vals[(r["dataset"], r["method"])].append(float(r["coverage_pct"]))
    out = {k: np.asarray(v, dtype=np.float64) for k, v in vals.items()}
    if [s.name for s in STYLES] != list(meta["methods"]):
        raise CheckError(f"methods of the json {meta['methods']} are not {[s.name for s in STYLES]}")
    for c in meta["cells"]:
        x = out.get((c["dataset"], c["method"]))
        if x is None or x.size != int(c["n_deploy"]):
            raise CheckError(f"{c['dataset']} {c['method']}: {0 if x is None else x.size} areas in the csv, "
                             f"{c['n_deploy']} in the json")
        if abs(float(x.mean()) - float(c["cov_mean_pct"])) > 1e-6:
            raise CheckError(f"{c['dataset']} {c['method']}: csv mean {x.mean()!r}, json {c['cov_mean_pct']!r}")
    if set(out) != {(c["dataset"], c["method"]) for c in meta["cells"]}:
        raise CheckError("the csv and the json hold different data set x method pairs")
    return meta, out


def dot_offsets(x: np.ndarray) -> np.ndarray:
    """Vertical offsets (rows) of the dots, deterministic.

    In order of x (ties in input order), each dot takes the first of DOT_LEVELS with no dot within DOT_DX points; when
    every level has one, the level whose nearest dot is farthest (first in DOT_LEVELS on ties).
    """
    off = np.zeros(x.size)
    placed: dict[int, list[float]] = {lv: [] for lv in DOT_LEVELS}

    def room(lv: int, xi: float) -> float:
        return min([DOT_DX, *(abs(xi - p) for p in placed[lv])])

    for i in np.argsort(x, kind="stable"):
        xi = float(x[i])
        best = min(DOT_LEVELS, key=lambda lv: (-room(lv, xi), DOT_LEVELS.index(lv)))
        placed[best].append(xi)
        off[i] = best * DOT_STEP
    return off


def draw_panel(ax: Axes, meta: dict[str, Any], data: dict[tuple[str, str], np.ndarray], ds: dict[str, Any],
               tag: str, top: bool) -> list[str]:
    """One panel: dots, means, intervals, reference lines, title and the two text columns.

    Returns:
        Log lines (numbers drawn).
    """
    lines: list[str] = []
    cells = {(c["dataset"], c["method"]): c for c in meta["cells"]}
    ax.axvline(LOW, color=LINE_GREY, lw=0.7, ls=(0, (1, 1.6)), zorder=0)
    ax.axvline(NOMINAL, color=LINE_GREY, lw=0.7, ls=(0, (3.5, 2)), zorder=0)
    xt = blended_transform_factory(ax.transAxes, ax.transData)
    c1 = 1.0 + COL_W[0] / AX_W
    c2 = c1 + COL_W[1] / AX_W
    for st in STYLES:
        y = ROW_Y[st.name]
        x = data[(ds["name"], st.name)]
        c = cells[(ds["name"], st.name)]
        off = dot_offsets(np.maximum(x, X_MIN))
        inside = x >= X_MIN
        ax.plot(x[inside], y + off[inside], ls="none", marker="o", ms=DOT_MS, mew=0, color=st.color,
                alpha=DOT_ALPHA, zorder=2, clip_on=False)
        if (~inside).any():
            ax.plot(np.full((~inside).sum(), X_MIN), y + off[~inside], ls="none", marker="<", ms=DOT_MS + 0.8,
                    mew=0, color=st.color, zorder=2, clip_on=False)
        m, lo, hi = float(c["cov_mean_pct"]), float(c["cov_lo_pct"]), float(c["cov_hi_pct"])
        ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="none", ecolor="black", elinewidth=0.8, capsize=1.8,
                    capthick=0.8, zorder=3)
        ax.plot([m], [y], ls="none", marker=st.marker, ms=MEAN_MS, mfc=st.color, mec="black", mew=0.6, zorder=4)
        b85, ratio = f"{c['b85_str']}%", c["ratio_str"]
        ax.text(c1, y, b85, transform=xt, ha="right", va="center", fontsize=FS, clip_on=False)
        ax.text(c2, y, ratio, transform=xt, ha="right", va="center", fontsize=FS, clip_on=False)
        below = sorted(float(v) for v in x[~inside])
        lines.append(f"{ds['name']} | {st.name} | {x.size} areas, min {x.min():.2f}, max {x.max():.2f} | mean "
                     f"{m:.2f} [{lo:.2f}, {hi:.2f}] | <85 {b85} | IS ratio {ratio} | below {X_MIN:.0f}: "
                     f"{', '.join(f'{v:.2f}' for v in below) if below else 'none'}")
    if top:
        yh = Y_HI + 0.08
        ax.text(c1, yh, "<85%", transform=xt, ha="right", va="bottom", fontsize=FS, clip_on=False)
        ax.text(c2, yh, "IS ratio", transform=xt, ha="right", va="bottom", fontsize=FS, clip_on=False)
    network = str(ds["name"]).split()[0]  # the year (2024 for all panels) is in the caption
    ax.text(-(LEFT - 0.5 * LABEL_W - 0.01) / AX_W, 0.5, f"{tag} {network}\n$n$ = {ds['n_deploy']}",
            transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=FS, fontweight="bold",
            linespacing=1.05, clip_on=False, zorder=5)
    ax.set_yticks([ROW_Y[s.name] for s in STYLES], [s.name for s in STYLES])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(Y_LO, Y_HI)
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    return lines


def draw(meta: dict[str, Any], data: dict[tuple[str, str], np.ndarray]) -> tuple[Figure, list[str]]:
    """The three-panel figure; returns it with the log lines."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    axes: list[Axes] = []
    lines: list[str] = []
    for i, (ds, tag) in enumerate(zip(meta["datasets"], ("(a)", "(b)", "(c)"), strict=True)):
        bottom = BOTTOM + (2 - i) * (PANEL_H + GAP)
        ax = fig.add_axes((LEFT / FIG_W, bottom / FIG_H, AX_W / FIG_W, PANEL_H / FIG_H),
                          sharex=axes[0] if axes else None)
        lines += draw_panel(ax, meta, data, ds, tag, top=i == 0)
        if i < 2:
            ax.tick_params(axis="x", labelbottom=False)
        axes.append(ax)
    axes[-1].set_xlabel("Coverage of the held-out area (%)", labelpad=2)
    return fig, lines


def start_log() -> None:
    """Keep the fig_deploy_data.py section of the log, drop this script's previous section, log to both."""
    log_path = OUT_STEM.with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    old = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    keep = old.split(LOG_MARK, 1)[0]
    log_path.write_text(keep if not keep or keep.endswith("\n") else keep + "\n", encoding="utf-8")
    fmt = logging.Formatter("%(message)s")
    logger.setLevel(logging.INFO)
    for h in (logging.StreamHandler(), logging.FileHandler(log_path, mode="a", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)


def main() -> int:
    """Read, check, draw and write SVG, PDF, PNG and the log; 1 when a check fails."""
    start_log()
    logger.info(LOG_MARK)
    try:
        meta, data = read()
    except (CheckError, OSError, KeyError, ValueError) as exc:
        logger.error("CHECK FAILED, nothing written: %s", exc)
        return 1
    logger.info("read %s (%d areas) and %s; csv and json agree (counts, means within 1e-6)", DATA_CSV.name,
                sum(v.size for v in data.values()), DATA_JSON.name)
    figstyle.apply()
    fig, lines = draw(meta, data)
    for line in lines:
        logger.info("  %s", line)
    logger.info("figure %.2f x %.2f in; axes %.3f in wide, panels %.3f in high", FIG_W, FIG_H, AX_W, PANEL_H)
    for ext, dpi in ((".svg", None), (".pdf", None), (".png", 300)):
        fig.savefig(OUT_STEM.with_suffix(ext), dpi=dpi or "figure")
        logger.info("wrote %s", OUT_STEM.with_suffix(ext).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
