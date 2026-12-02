"""Correct one row label in three generated tables of the supplement.

The frozen generators (code/paper_tables_v3.py, code/e19_weighted_coverage.py) label the row of the method
`naive_snap` "Kriging interval". The method is not a kriging interval: `e7_opponents.naive_snapshot` is split
conformal prediction at one time, with the mean of the fitting set as the centre of every target and the conformal
quantile of the absolute calibration residuals as the half-width (the naive baseline of Sen and Saha). The frozen
files cannot be edited, so this script rewrites the label in their output and records the change in a comment line
after the generator's header. Numbers are not touched. Run it again whenever one of the three tables is regenerated.

Checks (exit 3, nothing written): every file has exactly one row that starts with the old label and that row ends
with a comment naming `naive_snap`; a file that already carries the new label and the note is left as it is.

Run (from the project root):
    .venv/bin/python -I code/paper_tables_relabel.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

OLD, NEW = "Kriging interval", "Split CP (per time)"
FILES = ("tab_tally.tex", "tab_weighted.tex", "tab_weighted_lr.tex")
NOTE = (f"% row label corrected by code/paper_tables_relabel.py: '{OLD}' -> '{NEW}' (naive_snap is split conformal"
        " prediction at every test time around the mean of the fitting set, not a kriging interval)")


class RelabelError(RuntimeError):
    """A table does not have the expected shape; nothing is written."""


def relabel(text: str, name: str) -> tuple[str, bool]:
    """Return the corrected text of one table and whether anything changed.

    Raises:
        RelabelError: The row of `naive_snap` is missing, duplicated or labelled in an unexpected way.
    """
    lines = text.split("\n")
    old_rows = [i for i, ln in enumerate(lines) if ln.startswith(OLD + " &")]
    new_rows = [i for i, ln in enumerate(lines) if ln.startswith(NEW + " &")]
    if not old_rows and len(new_rows) == 1 and NOTE in lines:
        return text, False
    if len(old_rows) != 1 or new_rows:
        raise RelabelError(f"{name}: {len(old_rows)} rows labelled '{OLD}', {len(new_rows)} labelled '{NEW}'")
    i = old_rows[0]
    if "naive_snap" not in lines[i].split("%")[-1]:
        raise RelabelError(f"{name}: the row labelled '{OLD}' is not the row of naive_snap")
    lines[i] = NEW + lines[i][len(OLD):]
    if not lines[0].startswith("% generated "):
        raise RelabelError(f"{name}: no generator header in the first line")
    lines.insert(1, NOTE)
    return "\n".join(lines), True


def main(argv: list[str] | None = None) -> int:
    """Command line; returns 0, or 3 after a failed check (nothing written)."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--tables-dir", type=Path, default=Path("paper/tables/v3"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        out = {name: relabel((args.tables_dir / name).read_text(encoding="utf-8"), name) for name in FILES}
    except RelabelError as exc:
        logger.error("nothing written: %s", exc)
        return 3
    for name, (text, changed) in out.items():
        if changed:
            (args.tables_dir / name).write_text(text, encoding="utf-8")
        logger.info("%s: %s", name, "label corrected" if changed else "already corrected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
