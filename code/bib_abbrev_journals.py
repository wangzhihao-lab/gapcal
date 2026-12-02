"""Write the journal names of a .bib file in the abbreviated form of the IEEE reference style.

Only the field `journal` is touched, and only when its value is one of the full names of JOURNALS. Every
abbreviation keeps the order of the words and shortens each kept word to a prefix with a period; articles,
prepositions and conjunctions are dropped. Nothing else of an entry changes, so the bibliographic content stays the
one that was checked against the official records (refs/reference_check/). The file is rewritten in place only with
--write; a backup next to it must be made by the caller.

Run (from the project root):
    .venv/bin/python -I code/bib_abbrev_journals.py paper/refs.bib --write
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

JOURNALS: dict[str, str] = {
    "{ACM} Journal of Data Science": "{ACM} J. Data Sci.",
    "Annals of the American Association of Geographers": "Ann. Amer. Assoc. Geogr.",
    "Communications for Statistical Applications and Methods": "Commun. Statist. Appl. Methods",
    "Discover Geoscience": "Discover Geosci.",
    "IEEE Transactions on Knowledge and Data Engineering": "{IEEE} Trans. Knowl. Data Eng.",
    "International Journal of Data Science and Analytics": "Int. J. Data Sci. Anal.",
    "Journal of the American Statistical Association": "J. Amer. Statist. Assoc.",
    "Journal of the Royal Statistical Society Series B: Statistical Methodology":
        "J. Roy. Statist. Soc. Ser. B: Statist. Methodol.",
    "Methods in Ecology and Evolution": "Methods Ecol. Evol.",
    "Natural Resources Research": "Nat. Resour. Res.",
    "The Annals of Statistics": "Ann. Statist.",
    "Statistical Science": "Statist. Sci.",
}
FIELD_RE = re.compile(r"(^[ \t]*journal[ \t]*=[ \t]*)\{(.*)\}(?=,[ \t]*$)", re.MULTILINE)


def abbreviate(text: str) -> tuple[str, dict[str, int]]:
    """Return the text with abbreviated journal fields and the number of replacements per full name."""
    counts: dict[str, int] = {}

    def sub(m: re.Match[str]) -> str:
        full = m.group(2)
        if full not in JOURNALS:
            return m.group(0)
        counts[full] = counts.get(full, 0) + 1
        return f"{m.group(1)}{{{JOURNALS[full]}}}"

    return FIELD_RE.sub(sub, text), counts


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("bib", type=Path)
    ap.add_argument("--write", action="store_true", help="rewrite the file in place (default: report only)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    new, counts = abbreviate(args.bib.read_text(encoding="utf-8"))
    for full, n in sorted(counts.items()):
        logger.info("%d x %s -> %s", n, full, JOURNALS[full])
    logger.info("%d fields in all", sum(counts.values()))
    if args.write:
        args.bib.write_text(new, encoding="utf-8")
        logger.info("rewrote %s", args.bib)
    return 0


if __name__ == "__main__":
    sys.exit(main())
