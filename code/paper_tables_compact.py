"""Single-column version of the datasets table: a column subset of the generated paper/tables/datasets/tab_datasets.tex.

No number is computed here. The script reads the tabular written by code/paper_datasets.py, keeps the columns
Dataset, Sensors, Step, Period, NN dist. and Gap dist. (variable and source are given in the text of the paper), and
writes paper/tables/v3/tab_datasets_compact.tex with a comment line that names its source and the sha256 of the
source file. It fails if the source does not have the expected eight columns or header.

Run (from the project root):
    .venv/bin/python -I code/paper_tables_compact.py
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from pathlib import Path

__all__ = ["KEEP", "compact", "main"]

logger = logging.getLogger(__name__)

HEADER = ["Dataset", "Variable", "Sensors", "Step", "Period", "NN dist. (km)", "Gap dist. (km)", "Source"]
KEEP = (0, 2, 3, 4, 5, 6)
NEW_HEADER = ["Dataset", "Sensors", "Step", "Period", "NN (km)", "Gap (km)"]
COLSPEC = "@{}lrllrr@{}"


def compact(source: str) -> list[str]:
    """Rows of the compact tabular from the text of tab_datasets.tex.

    Args:
        source: Content of the generated table.

    Returns:
        The lines of the new tabular (without the provenance comment).

    Raises:
        ValueError: If the header or a row does not have the expected columns.
    """
    lines = [ln for ln in source.splitlines() if ln.strip() and not ln.lstrip().startswith("%")]
    body = [ln for ln in lines if "&" in ln]
    head = [c.strip() for c in body[0].rstrip("\\ ").split("&")]
    if head != HEADER:
        raise ValueError(f"unexpected header {head}")
    out = [rf"\begin{{tabular}}{{{COLSPEC}}}", r"\toprule", " & ".join(NEW_HEADER) + r" \\", r"\midrule"]
    for ln in body[1:]:
        cells = [c.strip() for c in ln.rstrip().removesuffix(r"\\").split("&")]
        if len(cells) != len(HEADER):
            raise ValueError(f"row with {len(cells)} cells: {ln!r}")
        out.append(" & ".join(cells[i] for i in KEEP) + r" \\")
    return [*out, r"\bottomrule", r"\end{tabular}"]


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 1 unexpected source.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--source", type=Path, default=Path("paper/tables/datasets/tab_datasets.tex"))
    ap.add_argument("--out", type=Path, default=Path("paper/tables/v3/tab_datasets_compact.tex"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    raw = args.source.read_bytes()
    try:
        rows = compact(raw.decode("utf-8"))
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    head = (f"% generated {time.strftime('%Y-%m-%d %H:%M:%S')} by code/paper_tables_compact.py from {args.source} "
            f"(sha256 {hashlib.sha256(raw).hexdigest()}): columns Dataset, Sensors, Step, Period, NN dist., Gap dist.")
    args.out.write_text("\n".join([head, *rows]) + "\n", encoding="utf-8")
    logger.info("written %s (%d data rows)", args.out, len(rows) - 6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
