"""Write the copies of eleven generated tables that the paper prints; their numbers are those of the generated tables.

The table scripts write their tables under ``paper/tables/`` (``REPRODUCE.md``). For eleven of them the paper prints a
copy that differs only in presentation. This script writes these copies from the generated tables:

- Table II, ``v3/tab_datasets_compact_marked.tex`` from ``tab_datasets_compact.tex``: the mark of NREL-AL is a, so
  that it is not confused with the asterisk of Table IV.
- Table IV, ``v3/tab_confirm_v411_shaded.tex`` from ``tab_confirm_v411.tex``: the row of GapCal on a grey background
  (colour ``ourrow`` of the paper), the row of HCP-R with scaled scores (``v3/e35_row_confirm.tex``, written by
  ``code/e35_table.py``) after the row of HCP-R, and the post hoc mark on the Roll. columns of the first four data
  sets (on EEA 2025, Roll. is the third test fixed in advance).
- Table V, ``v3/tab_ablation_conf_compact_shaded.tex`` from ``tab_ablation_conf_compact.tex``: the row of GapCal on a
  grey background, the row with the kriging standard error and the weights of GapCal (``v3/e35_rows_ablation.tex``,
  written by ``code/e35_table.py``) after the row "regions, none", and the post hoc mark on the coverage of the cells
  computed after a freeze (``MARKS``).
- Tables SXXV to SXXVIII, ``v3/tab_ablation_conf_pairs.tex``, ``tab_ablation_pairs.tex``, ``tab_ablation_lr_pairs.tex``
  and ``tab_ablation_conf_lr_pairs.tex``: the weights of the two single-sensor rows read "sensor--time pairs" (these
  rows pool all valid (sensor, time) scores with equal weight; the table scripts label them "sensors").
- Tables SVIII, SXLIV, SXLIX and SLIV, ``v3/tab_eea_predictions_lbl.tex``, ``v3/tab_krigvar_lbl.tex``,
  ``e16/tab_center_lbl.tex`` and ``frozen/tab_frozen_lbl.tex``: the labels of the outputs ("Frozen protocol", "Rule R",
  "KRG", "LR", "opponent") replaced by the terms of the paper (``LABELS``).

Each copy starts with a comment that names its source. Every text to be replaced or marked must occur exactly once;
otherwise the script stops with exit status 1 and writes nothing. Run it again after regenerating one of the source
tables.

Run: python code/paper_tables_printed.py [--tables paper/tables] [--out paper/tables]
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "paper" / "tables"
TOOL = "code/paper_tables_printed.py"

# Tables IV and V: (source in v3/, start of the row of GapCal)
SHADED = (("tab_confirm_v411.tex", "\\GapCal{} & "), ("tab_ablation_conf_compact.tex", "regions, learned$^{d}$ & "))
# rows with scores scaled by the kriging standard error (code/e35_table.py), inserted after the row that starts with
# the given text: source -> (start, file)
INSERTS = {"tab_confirm_v411.tex": ("HCP-R$^{\\dagger}$ & ", "e35_row_confirm.tex"),
           "tab_ablation_conf_compact.tex": ("regions, none & ", "e35_rows_ablation.tex")}
# Table IV: the post hoc mark on the header of the Roll. columns of the first four of its five data sets
HEADER_MARKS = {"tab_confirm_v411.tex": 4}
HEADER_START = "Method & Cov. & Roll. & "
# Table V: row label -> numbers of the cells that get the post hoc mark (1 = AQS Cov., 3 = AURN Cov., 5 = EEA Cov.)
MARKS = {"tab_ablation_conf_compact.tex": {
    "regions, learned, order stat.$^{e}$": (1, 3),
    "sensors, learned": (5,),
    "masks, none": (5,),
    "masks, learned": (5,),
    "masks, loc.\\,$\\times$\\,learned": (5,),
}}
MARK = "$^{\\S}$"

# Tables SXXV to SXXVIII: the weights of the single-sensor rows
PAIRS = ("tab_ablation_conf.tex", "tab_ablation.tex", "tab_ablation_lr.tex", "tab_ablation_conf_lr.tex")
PAIR_ROWS = (("single sensors & none & sensors & ", "single sensors & none & sensor--time pairs & "),
             ("single sensors & learned & sensors & ", "single sensors & learned & sensor--time pairs & "))

# Tables SVIII, SXLIV, SXLIX, SLIV: (source relative to paper/tables, ((old, new), ...))
LABELS = (
    ("v3/tab_krigvar.tex", (("\\emph{Frozen protocol}", "\\emph{Interleaved times}"),
                            ("\\emph{Rule R}", "\\emph{Each month calibrated on the month before (Roll.)}"))),
    ("e16/tab_center.tex", (("$n$ & SW & KRG & LR & SW / KRG & SW / LR \\\\",
                             "$n$ & SW & Kriging & Linear & SW / Kriging & SW / Linear \\\\"),)),
    ("frozen/tab_frozen.tex", (("\\multicolumn{2}{c}{KRG} & \\multicolumn{2}{c}{LR}",
                                "\\multicolumn{2}{c}{Kriging} & \\multicolumn{2}{c}{Linear}"),)),
    ("v3/tab_eea_predictions.tex", (("E5: No opponent nominal", "E5: No competitor nominal"),)),
)

# Table II: the mark of NREL-AL
MARKED = ("v3/tab_datasets_compact.tex", "NREL-AL$^{\\ast}$", "NREL-AL$^{a}$")


class TableError(ValueError):
    """A text to be replaced or marked does not occur exactly once."""


def _once(text: str, old: str, where: str) -> None:
    """Require one occurrence of a text.

    Args:
        text: Text of the table.
        old: The text that must occur once.
        where: Name of the table, for the message.

    Raises:
        TableError: If ``old`` does not occur exactly once.
    """
    if text.count(old) != 1:
        raise TableError(f"{where}: {old!r} found {text.count(old)} times")


def _row(lines: list[str], start: str, where: str) -> int:
    """The index of the only line that starts with a text.

    Args:
        lines: Lines of the table.
        start: Start of the line.
        where: Name of the table, for the message.

    Returns:
        The index of the line.

    Raises:
        TableError: If no line or more than one line starts with ``start``.
    """
    hits = [i for i, ln in enumerate(lines) if ln.startswith(start)]
    if len(hits) != 1:
        raise TableError(f"{where}: row {start!r} found {len(hits)} times")
    return hits[0]


def shaded(v3: Path, name: str, start: str) -> str:
    """The printed copy of Table IV or V.

    Args:
        v3: Directory of the generated tables (``paper/tables/v3``).
        name: File name of the generated table.
        start: Start of the row of GapCal.

    Returns:
        The text of the copy.

    Raises:
        TableError: If a row to shade, mark or insert after is not found exactly once.
    """
    lines = (v3 / name).read_text(encoding="utf-8").split("\n")
    ours = _row(lines, start, name)
    lines[ours] = "\\rowcolor{ourrow}" + lines[ours]
    marked = 0
    for label, cells in MARKS.get(name, {}).items():
        i = _row(lines, label + " & ", name)
        parts = lines[i].split(" & ")
        for c in cells:
            parts[c] += MARK
            marked += 1
        lines[i] = " & ".join(parts)
    after, rows_file = INSERTS[name]
    pos = _row(lines, after, name)
    new = [ln for ln in (v3 / rows_file).read_text(encoding="utf-8").split("\n") if ln and not ln.startswith("%")]
    lines[pos + 1:pos + 1] = new
    heads = HEADER_MARKS.get(name, 0)
    if heads:
        i = _row(lines, HEADER_START, name)
        parts = lines[i].split(" & Roll. & ")
        if len(parts) != 6:
            raise TableError(f"{name}: {len(parts) - 1} Roll. columns, expected 5")
        lines[i] = "".join(part + (" & Roll." + MARK + " & " if k < heads else " & Roll. & ")
                           for k, part in enumerate(parts[:-1])) + parts[-1]
        marked += heads
    what = f"shaded copy of {name} with the E35 rows of {rows_file}"
    what += f" with {marked} post hoc marks {MARK}" if marked else ""
    return f"% {what} made by {TOOL}; edit the generator, not this file\n" + "\n".join(lines)


def pairs(v3: Path, name: str) -> str:
    """The printed copy of one of Tables SXXV to SXXVIII.

    Args:
        v3: Directory of the generated tables.
        name: File name of the generated table.

    Returns:
        The text of the copy.

    Raises:
        TableError: If a single-sensor row is not found exactly once.
    """
    text = (v3 / name).read_text(encoding="utf-8")
    for old, new in PAIR_ROWS:
        _once(text, old, name)
        text = text.replace(old, new)
    return (f"% copy of {name} made by {TOOL}: the two single-sensor rows pool all\n"
            "% valid (sensor, time) scores, so their weights read sensor--time pairs; edit the generator, not this "
            "file\n" + text)


def relabelled(tables: Path, rel: str, replacements: Sequence[tuple[str, str]]) -> str:
    """The printed copy of one of Tables SVIII, SXLIV, SXLIX and SLIV.

    Args:
        tables: Directory ``paper/tables``.
        rel: Path of the generated table relative to ``tables``.
        replacements: Pairs (label of the outputs, term of the paper).

    Returns:
        The text of the copy.

    Raises:
        TableError: If a label is not found exactly once.
    """
    text = (tables / rel).read_text(encoding="utf-8")
    for old, new in replacements:
        _once(text, old, rel)
        text = text.replace(old, new)
    return (f"% copy of {Path(rel).name} made by {TOOL}: internal labels replaced by the\n"
            "% terms of the paper; edit the generator, not this file\n" + text)


def marked_datasets(tables: Path) -> str:
    """The printed copy of Table II.

    Args:
        tables: Directory ``paper/tables``.

    Returns:
        The text of the copy.

    Raises:
        TableError: If the mark of NREL-AL is not found exactly once.
    """
    rel, old, new = MARKED
    text = (tables / rel).read_text(encoding="utf-8")
    _once(text, old, rel)
    return (f"% marked copy of {Path(rel).name} made by {TOOL}: the mark of NREL-AL is a, not the asterisk of "
            "Table IV\n" + text.replace(old, new))


def printed_copies(tables: Path) -> dict[str, str]:
    """All printed copies.

    Args:
        tables: Directory ``paper/tables`` with the generated tables.

    Returns:
        Path relative to ``tables`` -> text of the copy.

    Raises:
        TableError: If a text to be replaced or marked does not occur exactly once.
    """
    v3 = tables / "v3"
    out: dict[str, str] = {}
    out["v3/" + MARKED[0].split("/")[-1].replace(".tex", "_marked.tex")] = marked_datasets(tables)
    for name, start in SHADED:
        out["v3/" + name.replace(".tex", "_shaded.tex")] = shaded(v3, name, start)
    for name in PAIRS:
        out["v3/" + name.replace(".tex", "_pairs.tex")] = pairs(v3, name)
    for rel, replacements in LABELS:
        out[rel.replace(".tex", "_lbl.tex")] = relabelled(tables, rel, replacements)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Write the printed copies.

    Args:
        argv: Command-line arguments (default: ``sys.argv[1:]``).

    Returns:
        Exit status: 0 when every copy is written, 1 when a text is not found exactly once (nothing written).
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--tables", type=Path, default=TABLES, help="directory of the generated tables")
    ap.add_argument("--out", type=Path, default=None, help="where to write the copies (default: --tables)")
    args = ap.parse_args(argv)
    out = args.out if args.out is not None else args.tables
    try:
        copies = printed_copies(args.tables)
    except TableError as exc:
        logger.error("%s; nothing written", exc)
        return 1
    for rel, text in copies.items():
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
