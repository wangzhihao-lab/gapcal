"""Coverage by month (a) and mean easiness gap (b) of four calibration rules, kriging predictor, single column.

One single-column figure in two stacked panels that share one legend row (Split CP, HCP-R, GapCal-RW, GapCal):

(a) the content of ``fig_months.py``: EEA 2024, rule R (calibration on the block before), the mean deployment
    coverage over the 23 held-out countries for the five test blocks August to December; filled marker = nominal by
    the rule of the paper, open marker = not nominal; dashed grey line at 90%.
(b) the content of ``fig_easiness.py``: the mean easiness gap (points) of the four rules on the eight data sets,
    grouped bars; faint vertical lines split the data sets into development, first and second confirmation.

The numbers are read with the functions of the two original scripts (imported, not copied), and checked the same
way: (a) against the first five columns of the kriging half of ``paper/tables/v3/tab_eea_months.tex`` (one decimal,
bold = filled marker), (b) against the epsilon-bar column of the kriging half of
``paper/tables/v3/tab_accounting_w_all8.tex`` (two decimals). A mismatch stops the script (exit 1, nothing written).
The two original scripts and their outputs are left as they are.

Every number drawn is written to ``paper/figures/out/fig_rules.log``.

Run:
    uv run --offline --no-project --python .venv/bin/python --with matplotlib \
        python -I paper/figures/fig_rules.py

"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_easiness as fe
import fig_months as fm
import figstyle

logger = logging.getLogger(__name__)

OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig_rules"
FIG_W, FIG_H = 3.40, 2.22  # inches; saved at exactly this size (no tight bounding box)
# Axes boxes in inches from the lower-left corner: (left, bottom, width, height)
LEFT, RIGHT = 0.47, 0.03
BOX_A = (LEFT, 1.35, FIG_W - LEFT - RIGHT, 0.66)
BOX_B = (LEFT, 0.39, FIG_W - LEFT - RIGHT, 0.72)
FS = 7.0  # small text (legend, stage labels, panel tags)


def _axes(fig: plt.Figure, box: tuple[float, float, float, float]) -> plt.Axes:
    left, bottom, width, height = box
    return fig.add_axes((left / FIG_W, bottom / FIG_H, width / FIG_W, height / FIG_H))


def draw_months(ax: plt.Axes, headers: list[str], data: dict[str, list[tuple[float, float, float, bool]]]) -> None:
    """Panel (a): coverage by month, filled marker = nominal."""
    x = np.arange(len(headers), dtype=float)
    ax.axhline(90.0, color=figstyle.LIGHT_GREY, lw=0.7, ls="--", zorder=0)
    for variant, _label, _row, marker, color, dx in fm.SERIES:
        y = np.array([r[0] for r in data[variant]])
        nom = [r[3] for r in data[variant]]
        ax.plot(x + dx, y, color=color, lw=1.0, zorder=2)
        for xi, yi, ok in zip(x + dx, y, nom, strict=True):
            ax.plot([xi], [yi], marker=marker, ms=4.0, mew=0.9, color=color,
                    markerfacecolor=color if ok else "white", zorder=3)
    # v4.23: what the filled markers mean is said in the figure, in the empty lower left
    # v4.23h: "nominal" (the criterion of Section VII-A), not "keeps the target level": GapCal-RW in November 2024 is
    # nominal at 89.5%, below the dashed line
    ax.text(-0.65, 57.0, "filled: nominal", ha="left", va="bottom", fontsize=FS,
            color=figstyle.GREY, zorder=4)
    ax.set_xticks(x, [fm.MONTH_LABELS[h] for h in headers])
    ax.set_xlim(-0.8, len(headers) - 0.6)  # room on the left for the panel tag
    ax.set_ylim(55.0, 100.0)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_ylabel("Coverage (%)")


def draw_gaps(ax: plt.Axes, gaps: dict[str, np.ndarray]) -> None:
    """Panel (b): grouped bars of the mean easiness gap, three stages."""
    x = np.arange(len(fe.DATASETS), dtype=float)
    w = 0.2
    for i, (name, _label, color) in enumerate(fe.RULES):
        ax.bar(x + (i - 1.5) * w, gaps[name], width=w, color=color, lw=0, zorder=2)
    ax.axhline(0.0, color=figstyle.GREY, lw=0.5, zorder=1)
    for _label, first, _last in fe.STAGES[1:]:
        ax.axvline(first - 0.5, color="#DDDDDD", lw=0.6, zorder=0)
    for label, first, last in fe.STAGES:
        ax.text((first + last) / 2, 0.97, label.replace(" ", "\n"), ha="center", va="top", fontsize=FS,
                color=figstyle.GREY, linespacing=1.0, transform=ax.get_xaxis_transform())
    ax.set_xticks(x, [d for _k, d in fe.DATASETS], rotation=30, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(fe.DATASETS) - 0.45)
    ax.set_ylim(-1.2, 15.0)
    ax.set_yticks([0, 5, 10])
    ax.set_ylabel("Easiness gap\n(points)", linespacing=1.0)


def draw(headers: list[str], months: dict[str, list[tuple[float, float, float, bool]]],
         gaps: dict[str, np.ndarray]) -> plt.Figure:
    """The two-panel single-column figure with one shared legend row on top."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax_a, ax_b = _axes(fig, BOX_A), _axes(fig, BOX_B)
    draw_months(ax_a, headers, months)
    draw_gaps(ax_b, gaps)
    fig.align_ylabels([ax_a, ax_b])
    for ax, tag in ((ax_a, "(a)"), (ax_b, "(b)")):
        ax.text(0.015, 0.97, tag, transform=ax.transAxes, ha="left", va="top", fontsize=FS,
                fontweight="bold", zorder=5)
    handles = [Line2D([], [], color=color, lw=1.0, marker=marker, ms=4.0, mew=0.9, label=label)
               for _v, label, _row, marker, color, _dx in fm.SERIES]
    if [h.get_label() for h in handles] != [lab for _n, lab, _c in fe.RULES] or \
            [h.get_color() for h in handles] != [c for _n, _lab, c in fe.RULES]:
        raise RuntimeError("the two panels do not use the same rule order and colours")
    top_a = (BOX_A[1] + BOX_A[3]) / FIG_H
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5 + (LEFT - RIGHT) / FIG_W / 2, top_a),
               ncol=4, handlelength=1.8, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.15, fontsize=FS)
    return fig


def main() -> int:
    """Read, check, draw and write SVG, PDF, PNG and the log; 1 when a check fails."""
    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    log_path = OUT_STEM.with_suffix(".log")
    fmt = logging.Formatter("%(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(), logging.FileHandler(log_path, mode="w")]
    lg = logging.getLogger(__name__)
    lg.setLevel(logging.INFO)
    for hnd in handlers:
        hnd.setFormatter(fmt)
        lg.addHandler(hnd)

    try:
        headers, months = fm.read_months()
        logger.info("(a) EEA 2024, kriging predictor, rule R (calibration on the block before), %d countries held "
                    "out; mean deployment coverage %% [95%% t interval], N = nominal (filled marker)",
                    fm.pte.N_COUNTRIES)
        for variant, label, _row, *_ in fm.SERIES:
            cells = [f"{h} {m:.2f} [{lo:.2f}, {hi:.2f}]{' N' if ok else ''}"
                     for h, (m, lo, hi, ok) in zip(headers, months[variant], strict=True)]
            logger.info("%s (%s): %s", label, variant, "; ".join(cells))
        n_a = fm.check(months)
        logger.info("(a) check: %d of %d cells equal the kriging half of %s (one decimal, bold = nominal)", n_a,
                    len(fm.SERIES) * len(headers), fm.TABLE.name)

        gaps = fe.read_gaps()
        logger.info("(b) mean easiness gap (points), kriging predictor; %s", ", ".join(d for _k, d in fe.DATASETS))
        for name, label, _color in fe.RULES:
            logger.info("%s (%s): %s", label, name, " ".join(f"{v:+.4f}" for v in gaps[name]))
        n_b = fe.check(gaps)
        logger.info("(b) check: %d of %d values equal the epsilon-bar column (kriging) of %s to two decimals", n_b,
                    len(fe.RULES) * len(fe.DATASETS), fe.TABLE.name)
    except (fm.CheckError, fe.CheckError) as exc:
        logger.error("CHECK FAILED, nothing written: %s", exc)
        return 1

    figstyle.apply()
    fig = draw(headers, months, gaps)
    for ext, dpi in ((".svg", None), (".pdf", None), (".png", 300)):
        fig.savefig(OUT_STEM.with_suffix(ext), dpi=dpi or "figure")
        logger.info("wrote %s", OUT_STEM.with_suffix(ext))
    return 0


if __name__ == "__main__":
    sys.exit(main())
