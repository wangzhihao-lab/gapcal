"""Month-by-month coverage on the European network (EEA 2024, kriging predictor), single column.

For the five test blocks 2 to 6 of rule R (calibration on the block before, about August to December), the mean
deployment coverage over the 23 held-out countries of split conformal prediction (``loo_global_sc``), HCP-R
(``hcp_jk``), GapCal-RW (``gam_t_global_f01_gw``) and GapCal (``gam_t_global_f01``), all of the e17fam group. A filled
marker means nominal by the rule of the paper (mean at least 89% and upper end of the 95% t interval at least 90%), an
open marker means not nominal. The numbers are read with the functions that write ``tab_eea_months.tex``
(``months_columns`` and ``column_stats`` of ``code/paper_tables_e24.py``, imported, not copied); the five rule-R
columns of the kriging half of ``paper/tables/v3/tab_eea_months.tex`` must match the drawn means to one decimal and
the bold cells must be the nominal ones, otherwise the script stops (exit 1, nothing written).

The four series are shifted sideways by a few hundredths of a month (``DODGE``) so that markers of nearly equal
coverage do not hide each other; the shift is drawing only.

Every number drawn (mean, interval ends, nominal flag) is written to ``paper/figures/out/fig_months.log``.

Run:
    uv run --offline --no-project --python .venv/bin/python --with matplotlib \
        python -I paper/figures/fig_months.py

"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "code"))
import figstyle
import paper_tables_e24 as pte

logger = logging.getLogger(__name__)

RUNS_ROOT = ROOT / "runs" / "e23_eea"
LAG_ROOT = ROOT / "runs" / "e24_eea_lag"
TABLE = ROOT / "paper" / "tables" / "v3" / "tab_eea_months.tex"
OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig_months"
BASE = "krg"
MONTH_LABELS = {"Aug.": "Aug", "Sep.": "Sep", "Oct.": "Oct", "Nov.": "Nov", "Dec.": "Dec"}
# (variant, legend label, row name in the table, marker, colour, sideways shift in months)
SERIES: tuple[tuple[str, str, str, str, str, float], ...] = (
    ("loo_global_sc", "Split CP", "Split CP", "o", figstyle.PALETTE["teal"], 0.0),
    ("hcp_jk", "HCP-R", r"HCP-R$^{\dagger}$", "^", figstyle.PALETTE["purple"], -0.08),
    (pte.GW_VARIANT, "GapCal-RW", r"\GapCal{}-RW", "s", figstyle.PALETTE["green"], 0.08),
    ("gam_t_global_f01", "GapCal", r"\GapCal{}", "D", figstyle.PALETTE["indigo"], 0.0),
)


class CheckError(RuntimeError):
    """The figure numbers do not match the table."""


def read_months() -> tuple[list[str], dict[str, list[tuple[float, float, float, bool]]]]:
    """Mean coverage, 95% t interval and nominal flag of every series in the five rule-R columns (kriging).

    Returns:
        The column headers of the table (Aug. ... Dec.) and ``{variant: [(mean, lo, hi, nominal), ...]}`` in %.
    """
    cols, _with_lag = pte.months_columns(RUNS_ROOT, LAG_ROOT, pte.N_COUNTRIES)
    cols = [c for c in cols if c.rule == "R"]
    if [c.header for c in cols] != [h for _b, h, _m in pte.MONTHS]:
        raise CheckError(f"rule-R columns {[c.header for c in cols]}")
    out: dict[str, list[tuple[float, float, float, bool]]] = {v: [] for v, *_ in SERIES}
    for c in cols:
        stats = pte.column_stats(c, pte.N_COUNTRIES)
        for variant, *_ in SERIES:
            mean, lo, hi = stats[(BASE, variant)]
            out[variant].append((100 * mean, 100 * lo, 100 * hi, pte.is_nominal(mean, hi)))
    return [c.header for c in cols], out


def read_table_kriging() -> dict[str, list[tuple[str, bool]]]:
    """Row name -> first five cells (value text, bold) of the kriging half of tab_eea_months.tex."""
    lines = TABLE.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if "Kriging predictor" in ln)
    out: dict[str, list[tuple[str, bool]]] = {}
    for ln in lines[start + 1:]:
        if ln.startswith((r"\midrule", r"\bottomrule")):
            break
        body = ln.split(r"\\")[0]
        fields = [f.strip() for f in body.split("&")]
        cells = []
        for f in fields[1:6]:
            m = re.fullmatch(r"\\textbf\{([0-9.]+)\}", f)
            cells.append((m.group(1), True) if m else (f, False))
        out[fields[0]] = cells
    return out


def check(data: dict[str, list[tuple[float, float, float, bool]]]) -> int:
    """Compare the drawn means and nominal flags with the table; return the number of cells matched.

    Raises:
        CheckError: A value or a bold flag differs.
    """
    table = read_table_kriging()
    n = 0
    for variant, _label, row, *_ in SERIES:
        if row not in table:
            raise CheckError(f"row {row} not in the kriging half of {TABLE.name}")
        for (mean, _lo, _hi, nom), (txt, bold) in zip(data[variant], table[row], strict=True):
            if f"{mean:.1f}" != txt or nom != bold:
                raise CheckError(f"{variant}: figure {mean:.1f} nominal={nom}, table {txt} bold={bold}")
            n += 1
    return n


def draw(headers: list[str], data: dict[str, list[tuple[float, float, float, bool]]]) -> plt.Figure:
    """The single-column figure."""
    fig, ax = plt.subplots(figsize=(3.43, 1.50))
    x = np.arange(len(headers), dtype=float)
    ax.axhline(90.0, color=figstyle.LIGHT_GREY, lw=0.7, ls="--", zorder=0)
    handles: list[Line2D] = []
    for variant, label, _row, marker, color, dx in SERIES:
        y = np.array([r[0] for r in data[variant]])
        nom = [r[3] for r in data[variant]]
        ax.plot(x + dx, y, color=color, lw=1.0, zorder=2)
        for xi, yi, ok in zip(x + dx, y, nom, strict=True):
            ax.plot([xi], [yi], marker=marker, ms=4.0, mew=0.9, color=color,
                    markerfacecolor=color if ok else "white", zorder=3)
        handles.append(Line2D([], [], color=color, lw=1.0, marker=marker, ms=4.0, mew=0.9, label=label))
    handles.append(Line2D([], [], ls="", marker="o", ms=3.5, color=figstyle.GREY, label="nominal"))
    ax.set_xticks(x, [MONTH_LABELS[h] for h in headers])
    ax.set_xlim(-0.4, len(headers) - 0.6)
    ax.set_ylim(55.0, 100.0)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_ylabel("Coverage (%)")
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=5, handlelength=1.6,
              handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1, fontsize=7.0)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.15, top=0.86)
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

    headers, data = read_months()
    logger.info("EEA 2024, kriging predictor, rule R (calibration on the block before), %d countries held out; "
                "mean deployment coverage %% [95%% t interval], N = nominal", pte.N_COUNTRIES)
    for variant, label, _row, *_ in SERIES:
        cells = [f"{h} {m:.2f} [{lo:.2f}, {hi:.2f}]{' N' if ok else ''}"
                 for h, (m, lo, hi, ok) in zip(headers, data[variant], strict=True)]
        logger.info("%s (%s): %s", label, variant, "; ".join(cells))
    try:
        n = check(data)
    except CheckError as exc:
        logger.error("CHECK FAILED, nothing written: %s", exc)
        return 1
    logger.info("check: %d of %d cells equal the kriging half of %s (one decimal, bold = nominal)", n,
                len(SERIES) * len(headers), TABLE.name)
    figstyle.apply()
    fig = draw(headers, data)
    figstyle.save(fig, OUT_STEM)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    return 0


if __name__ == "__main__":
    sys.exit(main())
