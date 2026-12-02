"""Shared figure style for the GapCal paper: palette, Times New Roman, IEEE column widths, SVG + PDF export.

Every figure script of the paper imports this module and calls ``apply()`` before drawing and ``save()`` to write
the figure. Text stays editable in the SVG (``svg.fonttype = "none"``) and is embedded as TrueType in the PDF
(``pdf.fonttype = 42``). Check after regenerating: ``pdffonts <fig>.pdf`` lists only TimesNewRomanPSMT (and
STIXGeneral for mathematics).

Run (self-check, writes nothing):
    .venv/bin/python -I paper/figures/figstyle.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.figure import Figure

__all__ = ["COL1", "COL2", "FONT", "PALETTE", "apply", "save"]

logger = logging.getLogger(__name__)

PALETTE: dict[str, str] = {
    "indigo": "#332288",
    "green": "#117733",
    "teal": "#44AA99",
    "lightblue": "#88CCEE",
    "sand": "#DDCC77",
    "rose": "#CC6677",
    "purple": "#AA4499",
    "wine": "#882255",
}
GREY = "#555555"
LIGHT_GREY = "#BBBBBB"

COL1 = 3.5  # IEEE single-column width in inches
COL2 = 7.16  # IEEE double-column width in inches

FONT: dict[str, object] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
}

SIZES: dict[str, object] = {
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "lines.markersize": 4.0,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 600,
}


def apply() -> None:
    """Set the paper's matplotlib defaults (font, sizes, colour cycle, export font types)."""
    plt.rcParams.update(
        {
            **FONT,
            **SIZES,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.prop_cycle": cycler(color=list(PALETTE.values())),
        }
    )


def save(fig: Figure, stem: str | Path) -> tuple[Path, Path]:
    """Write ``<stem>.svg`` and ``<stem>.pdf`` and return both paths.

    Args:
        fig: The figure to export.
        stem: Output path without extension; parent directories are created.

    Returns:
        The SVG path and the PDF path.
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    svg, pdf = stem.with_suffix(".svg"), stem.with_suffix(".pdf")
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    logger.info("wrote %s and %s", svg, pdf)
    return svg, pdf


def _self_check() -> None:
    apply()
    family = matplotlib.font_manager.FontProperties(family="serif")
    path = matplotlib.font_manager.findfont(family)
    logger.info("serif resolves to %s", path)
    if "Times New Roman" not in path:
        raise RuntimeError(f"Times New Roman not found; serif resolves to {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _self_check()
