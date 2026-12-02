"""Tests of code/paper_tables_relabel.py.

Run: .venv/bin/python -I -m pytest -q code/tests/test_paper_tables_relabel.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paper_tables_relabel as rl

TABLE_LINES = (
    "% generated 2026-01-01 00:00:00 by: some generator",
    r"\begin{tabular}{@{}lr@{}}",
    r"SW & 90.1 \\ % sw_snap_global abs [heavy]",
    r"Kriging interval & 89.2 \\ % naive_snap abs [heavy]",
    r"\end{tabular}",
    "",
)
TABLE = "\n".join(TABLE_LINES)


def test_relabel_changes_only_the_label() -> None:
    text, changed = rl.relabel(TABLE, "t.tex")
    assert changed
    lines = text.split("\n")
    assert lines[0] == TABLE.split("\n")[0]
    assert lines[1] == rl.NOTE
    assert r"Split CP (per time) & 89.2 \\ % naive_snap abs [heavy]" in lines
    assert not any(ln.startswith("Kriging interval") for ln in lines)
    assert [ln for ln in lines if ln != rl.NOTE and not ln.startswith("Split CP (per time)")] == \
        [ln for ln in TABLE.split("\n") if not ln.startswith("Kriging interval")]


def test_relabel_is_idempotent() -> None:
    once, _ = rl.relabel(TABLE, "t.tex")
    twice, changed = rl.relabel(once, "t.tex")
    assert not changed and twice == once


def test_relabel_refuses_unexpected_tables() -> None:
    with pytest.raises(rl.RelabelError):
        rl.relabel(TABLE.replace("Kriging interval & 89.2", "Something else & 89.2"), "t.tex")
    with pytest.raises(rl.RelabelError):
        rl.relabel(TABLE.replace("% naive_snap abs", "% other_method abs"), "t.tex")
    with pytest.raises(rl.RelabelError):
        rl.relabel(TABLE.replace("% generated", "% made"), "t.tex")
    doubled = TABLE.replace(r"\end{tabular}", "Kriging interval & 1.0 \\\\ % naive_snap abs [heavy]\n\\end{tabular}")
    with pytest.raises(rl.RelabelError):
        rl.relabel(doubled, "t.tex")


def test_main_writes_nothing_on_failure(tmp_path: Path) -> None:
    for name in rl.FILES:
        (tmp_path / name).write_text(TABLE, encoding="utf-8")
    (tmp_path / rl.FILES[-1]).write_text(TABLE.replace("Kriging interval", "Other"), encoding="utf-8")
    assert rl.main(["--tables-dir", str(tmp_path)]) == 3
    assert (tmp_path / rl.FILES[0]).read_text(encoding="utf-8") == TABLE
    (tmp_path / rl.FILES[-1]).write_text(TABLE, encoding="utf-8")
    assert rl.main(["--tables-dir", str(tmp_path)]) == 0
    assert all(rl.NOTE in (tmp_path / n).read_text(encoding="utf-8") for n in rl.FILES)
    assert rl.main(["--tables-dir", str(tmp_path)]) == 0
