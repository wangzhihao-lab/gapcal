"""Mean easiness gap of four calibration rules on eight data sets (kriging predictor), single column.

The easiness gap of a region is how much easier the region is to cover when it is hidden for calibration than when
it is the gap (the accounting proposition of the paper); the figure draws its mean over the regions, in percentage
points, for split conformal prediction (leave-one-out residuals grouped by region, reading weights; ``scpb@pairs``),
HCP-R and GapCal-RW (equal region weights; ``hcp``, ``gw``) and GapCal (reading weights; ``mstar@pairs``). Source:
the ``eps_bar`` rows of ``paper/tables/v3/accounting_w8.csv`` with ``base == "krg"`` whose ``tables`` field lists
``w8`` (written by ``code/paper_tables_w_eea.py``). The drawn values must equal the epsilon-bar column of the kriging
half of ``paper/tables/v3/tab_accounting_w_all8.tex`` to two decimals, otherwise the script stops (exit 1, nothing
written).

The eight data sets fall into three stages, separated by faint vertical lines: development (AQI-437, AQS 2023,
AURN 2023), first confirmation (AQS 2024, AQS 2022, AURN 2024) and second confirmation (EEA 2024, EEA 2025).

Every number drawn is written to ``paper/figures/out/fig_easiness.log``.

Run:
    uv run --offline --no-project --python .venv/bin/python --with matplotlib \
        python -I paper/figures/fig_easiness.py

"""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle

logger = logging.getLogger(__name__)

CSV_PATH = ROOT / "paper" / "tables" / "v3" / "accounting_w8.csv"
TABLE = ROOT / "paper" / "tables" / "v3" / "tab_accounting_w_all8.tex"
OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig_easiness"
BASE = "krg"
DATASETS: tuple[tuple[str, str], ...] = (
    ("aqi437_2023", "AQI-437"), ("aqs_pm25_2023", "AQS 2023"), ("aurn_pm25_2023", "AURN 2023"),
    ("aqs_pm25_y2024", "AQS 2024"), ("aqs_pm25_y2022", "AQS 2022"), ("aurn_pm25_aurn2024", "AURN 2024"),
    ("eea2024", "EEA 2024"), ("eea2025", "EEA 2025"),
)
STAGES: tuple[tuple[str, int, int], ...] = (  # label, first and last index of the data sets
    ("development", 0, 2), ("first confirmation", 3, 5), ("second confirmation", 6, 7),
)
# (name in the csv, legend label, colour)
RULES: tuple[tuple[str, str, str], ...] = (
    ("scpb@pairs", "Split CP", figstyle.PALETTE["teal"]),
    ("hcp", "HCP-R", figstyle.PALETTE["purple"]),
    ("gw", "GapCal-RW", figstyle.PALETTE["green"]),
    ("mstar@pairs", "GapCal", figstyle.PALETTE["indigo"]),
)


class CheckError(RuntimeError):
    """An input is missing or the figure numbers do not match the table."""


def read_gaps() -> dict[str, np.ndarray]:
    """Mean easiness gap in points: ``{rule name: array over DATASETS}``.

    Raises:
        CheckError: A (data set, rule) pair has no row or more than one.
    """
    found: dict[tuple[str, str], list[float]] = {}
    with CSV_PATH.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["base"] != BASE or r["stat"] != "eps_bar" or "w8" not in r["tables"].split(";"):
                continue
            found.setdefault((r["label"], r["name"]), []).append(100.0 * float(r["value"]))
    out: dict[str, np.ndarray] = {}
    for name, _label, _color in RULES:
        vals = []
        for key, _disp in DATASETS:
            v = found.get((key, name), [])
            if len(v) != 1:
                raise CheckError(f"{CSV_PATH.name}: {len(v)} eps_bar rows for {key} {name}")
            vals.append(v[0])
        out[name] = np.array(vals)
    return out


def read_table_eps() -> dict[tuple[str, str], str]:
    """``{(data-set key, rule name): epsilon-bar text}`` of the kriging half of the table, e.g. ``"$+9.64$"``."""
    out: dict[tuple[str, str], str] = {}
    for ln in TABLE.read_text(encoding="utf-8").splitlines():
        if r"\\ %" not in ln:
            continue
        body, comment = ln.split(r"\\ %", 1)
        key, name = comment.split()
        fields = [f.strip() for f in body.split("&")]
        out[(key, name)] = fields[3]
    return out


def check(gaps: dict[str, np.ndarray]) -> int:
    """Compare the drawn values with the table to two decimals; return the number of values matched.

    Raises:
        CheckError: A value is missing from the table or differs.
    """
    table = read_table_eps()
    n = 0
    for name, _label, _color in RULES:
        for (key, _disp), v in zip(DATASETS, gaps[name], strict=True):
            want = table.get((key, name))
            have = f"${v:+.2f}$"
            if want != have:
                raise CheckError(f"{key} {name}: figure {have}, table {want}")
            n += 1
    return n


def draw(gaps: dict[str, np.ndarray]) -> plt.Figure:
    """The single-column grouped bar chart."""
    fig, ax = plt.subplots(figsize=(3.44, 1.52))
    x = np.arange(len(DATASETS), dtype=float)
    w = 0.2
    for i, (name, _label, color) in enumerate(RULES):
        ax.bar(x + (i - 1.5) * w, gaps[name], width=w, color=color, lw=0, zorder=2)
    ax.axhline(0.0, color=figstyle.GREY, lw=0.5, zorder=1)
    for _label, first, _last in STAGES[1:]:
        ax.axvline(first - 0.5, color="#DDDDDD", lw=0.6, zorder=0)
    for label, first, last in STAGES:
        ax.text((first + last) / 2, 1.015, label, ha="center", va="bottom", fontsize=7.0, color=figstyle.GREY,
                transform=ax.get_xaxis_transform())
    ax.set_xticks(x, [d for _k, d in DATASETS], rotation=30, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(DATASETS) - 0.45)
    ax.set_ylim(-1.0, 11.0)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_ylabel("Mean easiness gap\n(points)", linespacing=1.0)
    handles = [Patch(facecolor=c, lw=0, label=lab) for _n, lab, c in RULES]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=4, handlelength=1.2,
              handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1, fontsize=7.0)
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.27, top=0.80)
    return fig


def main() -> int:
    """Build the figure, check it against the table, write SVG, PDF, PNG and the log; 1 when the check fails."""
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

    try:
        gaps = read_gaps()
        logger.info("mean easiness gap (points), kriging predictor; %s", ", ".join(d for _k, d in DATASETS))
        for name, label, _color in RULES:
            logger.info("%s (%s): %s", label, name, " ".join(f"{v:+.4f}" for v in gaps[name]))
        n = check(gaps)
    except CheckError as exc:
        logger.error("CHECK FAILED, nothing written: %s", exc)
        return 1
    logger.info("check: %d of %d values equal the epsilon-bar column (kriging) of %s to two decimals", n,
                len(RULES) * len(DATASETS), TABLE.name)
    figstyle.apply()
    fig = draw(gaps)
    figstyle.save(fig, OUT_STEM)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    return 0


if __name__ == "__main__":
    sys.exit(main())
