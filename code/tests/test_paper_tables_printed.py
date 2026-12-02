"""Tests of code/paper_tables_printed.py: the copies it makes from the generated tables of this repository equal the
printed copies stored beside them byte for byte, and a missing text stops it before anything is written.

Run: .venv/bin/python -m pytest -q code/tests/test_paper_tables_printed.py
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import paper_tables_printed as pp

TABLES = CODE_DIR.parent / "paper" / "tables"
SOURCES = sorted({"v3/tab_datasets_compact.tex", *(f"v3/{n}" for n, _ in pp.SHADED),
                  *(f"v3/{f}" for _, f in pp.INSERTS.values()), *(f"v3/{n}" for n in pp.PAIRS),
                  *(rel for rel, _ in pp.LABELS)})


def test_eleven_copies_equal_the_stored_ones() -> None:
    copies = pp.printed_copies(TABLES)
    assert len(copies) == 11
    for rel, text in copies.items():
        assert (TABLES / rel).read_text(encoding="utf-8") == text, rel


def _numbers(text: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:\.\d+)?", text))


def test_copies_keep_the_numbers() -> None:
    copies = pp.printed_copies(TABLES)
    for rel, text in copies.items():
        head = 1 if rel.endswith(("_shaded.tex", "_marked.tex")) else 2
        body = "\n".join(text.split("\n")[head:])
        name = Path(rel).name.rsplit("_", 1)[0] + ".tex"
        source = (TABLES / Path(rel).parent / name).read_text(encoding="utf-8")
        if rel.endswith("_shaded.tex"):
            rows = (TABLES / "v3" / pp.INSERTS[name][1]).read_text(encoding="utf-8").split("\n")
            source += "\n" + "\n".join(ln for ln in rows if ln and not ln.startswith("%"))
        assert _numbers(body) == _numbers(source), rel
    shaded = copies["v3/tab_confirm_v411_shaded.tex"]
    assert shaded.count("\\rowcolor{ourrow}") == 1 and shaded.count("Roll.$^{\\S}$") == 4
    assert "HCP-R (scaled)" in shaded


def _copy_sources(tmp_path: Path) -> Path:
    for rel in SOURCES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TABLES / rel, tmp_path / rel)
    return tmp_path


def test_main_writes_into_out(tmp_path: Path) -> None:
    tables = _copy_sources(tmp_path / "tables")
    assert pp.main(["--tables", str(tables), "--out", str(tmp_path / "out")]) == 0
    for rel in pp.printed_copies(TABLES):
        assert (tmp_path / "out" / rel).read_bytes() == (TABLES / rel).read_bytes(), rel


def test_missing_label_writes_nothing(tmp_path: Path) -> None:
    tables = _copy_sources(tmp_path / "tables")
    path = tables / "e16/tab_center.tex"
    path.write_text(path.read_text(encoding="utf-8").replace("SW / KRG", "SW/KRG"), encoding="utf-8")
    with pytest.raises(pp.TableError, match="found 0 times"):
        pp.printed_copies(tables)
    assert pp.main(["--tables", str(tables), "--out", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()
