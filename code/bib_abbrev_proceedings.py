"""Abbreviate the proceedings titles (``booktitle`` fields) of a BibTeX file in the IEEE reference style.

IEEE references print conference proceedings as "in Proc. ... Int. Conf. ...". The journal titles of this project
are abbreviated by code/bib_abbrev_journals.py; this script does the same for the ``booktitle`` fields, with an
explicit table: a title that is not in the table is left unchanged and reported, nothing is guessed. Every
abbreviated word is a prefix of the official word followed by a period; articles and prepositions are dropped,
as in the abbreviated journal titles. Titles already abbreviated are left as they are, so the script can be run
again.

Run (from the project root):
    .venv/bin/python -I code/bib_abbrev_proceedings.py paper/refs.bib [--check]
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["TABLE", "abbreviate", "main"]

TABLE: dict[str, str] = {
    "Proceedings of the {AAAI} Conference on Artificial Intelligence": "Proc. {AAAI} Conf. Artif. Intell.",
    "Proceedings of the {ACM} Web Conference 2023": "Proc. {ACM} Web Conf. 2023",
    "International Conference on Learning Representations": "Int. Conf. Learn. Represent.",
    "The Twelfth International Conference on Learning Representations": "Twelfth Int. Conf. Learn. Represent.",
    "The Thirteenth International Conference on Learning Representations": "Thirteenth Int. Conf. Learn. Represent.",
    "Advances in Neural Information Processing Systems": "Adv. Neural Inf. Process. Syst.",
    "Advances in Neural Information Processing Systems 38": "Adv. Neural Inf. Process. Syst. 38",
    "Proceedings of the 40th International Conference on Machine Learning": "Proc. 40th Int. Conf. Mach. Learn.",
    "Proceedings of the 42nd International Conference on Machine Learning": "Proc. 42nd Int. Conf. Mach. Learn.",
    "Proceedings of the 43rd International Conference on Machine Learning": "Proc. 43rd Int. Conf. Mach. Learn.",
    "Proceedings of the Asian Conference on Machine Learning": "Proc. Asian Conf. Mach. Learn.",
    "Proceedings of the Fifteenth Symposium on Conformal and Probabilistic Prediction with Applications":
        "Proc. Fifteenth Symp. Conformal Probab. Predict. Appl.",
    "Proceedings of The 28th International Conference on Artificial Intelligence and Statistics":
        "Proc. 28th Int. Conf. Artif. Intell. Statist.",
    "Proceedings of the 21th {ACM} {SIGKDD} International Conference on Knowledge Discovery and Data Mining":
        "Proc. 21th {ACM} {SIGKDD} Int. Conf. Knowl. Discov. Data Min.",
    "Proceedings of the Twenty-Fifth International Joint Conference on Artificial Intelligence, {IJCAI-16}":
        "Proc. Twenty-Fifth Int. Joint Conf. Artif. Intell., {IJCAI-16}",
    "2023 {IEEE} International Conference on Data Mining ({ICDM})": "2023 {IEEE} Int. Conf. Data Min. ({ICDM})",
}
FIELD_RE = re.compile(r"(^[ \t]*booktitle[ \t]*=[ \t]*)\{(.*)\}(?=,?[ \t]*$)", re.MULTILINE)


def abbreviate(text: str) -> tuple[str, dict[str, int], list[str]]:
    """Replace the ``booktitle`` values that are keys of TABLE.

    Args:
        text: Contents of a BibTeX file.

    Returns:
        (new text, number of replacements per original title, titles left unchanged that are not abbreviations).
    """
    counts: dict[str, int] = {}
    left: list[str] = []
    done = set(TABLE.values())

    def sub(m: re.Match[str]) -> str:
        title = m.group(2)
        if title in TABLE:
            counts[title] = counts.get(title, 0) + 1
            return f"{m.group(1)}{{{TABLE[title]}}}"
        if title not in done and title not in left:
            left.append(title)
        return m.group(0)

    return FIELD_RE.sub(sub, text), counts, left


def main(argv: list[str] | None = None) -> int:
    """Abbreviate in place (or only report with --check); exit 1 with --check when something would change."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("bib", type=Path)
    ap.add_argument("--check", action="store_true", help="report only, do not write")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    text = args.bib.read_text(encoding="utf-8")
    new, counts, left = abbreviate(text)
    for title, n in sorted(counts.items()):
        logger.info("%d x %s -> %s", n, title, TABLE[title])
    for title in left:
        logger.info("left unchanged (not in the table): %s", title)
    if args.check:
        return 1 if counts else 0
    if counts:
        args.bib.write_text(new, encoding="utf-8")
    logger.info("%d fields abbreviated in %s", sum(counts.values()), args.bib)
    return 0


if __name__ == "__main__":
    sys.exit(main())
