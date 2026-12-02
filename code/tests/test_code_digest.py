"""Tests of code/code_digest.py.

Run: .venv/bin/python -I -m pytest code/tests/test_code_digest.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import code_digest as cd

BASE = '''"""Module docstring.

Run: python x.py --a 1
"""
import math

LIMIT = 0.89  # the criterion


class Box:
    """A box."""

    size: int = 3

    def area(self, w: float, h: float = 2.0) -> float:
        """Area."""
        return w * h + self.size


def f(xs, k=5):
    """Sum of the first k."""
    total = 0
    for x in xs[:k]:
        total += x
    "not a docstring"
    return math.sqrt(total) if total >= LIMIT else None
'''


def test_documentation_changes_keep_the_digest() -> None:
    other = BASE
    other = other.replace('"""Module docstring.\n\nRun: python x.py --a 1\n"""', '"""Another text.\n\nRun: python tools/x.py\n"""')
    other = other.replace('"""A box."""', '"""A container with a size (rewritten)."""')
    other = other.replace('"""Area."""', "'''Area of the box, plus its size.'''")
    other = other.replace('"""Sum of the first k."""', "")  # docstring removed altogether
    other = other.replace("LIMIT = 0.89  # the criterion", "LIMIT = 0.89")
    other = other.replace("    total = 0\n", "    # start at zero\n\n    total = 0\n")
    other = other.replace("return w * h + self.size", "return (w * h\n                + self.size)")
    other = other.replace('"not a docstring"', "'not a docstring'")  # quote style is layout
    assert other != BASE
    assert cd.source_sha256(other) == cd.source_sha256(BASE)


@pytest.mark.parametrize(("old", "new"), [
    ("LIMIT = 0.89", "LIMIT = 0.88"),
    ("LIMIT = 0.89", "LIMIT = 0.890001"),
    ("size: int = 3", "size: int = 4"),
    ("h: float = 2.0", "h: float = 2"),
    ("def f(xs, k=5):", "def f(xs, k=6):"),
    ("def f(xs, k=5):", "def g(xs, k=5):"),
    ("total += x", "total -= x"),
    ("total += x", "total += abs(x)"),
    ("total >= LIMIT", "total > LIMIT"),
    ("xs[:k]", "xs[k:]"),
    ('"not a docstring"', '"not a docstring."'),
    ("return w * h + self.size", "return w * h"),
    ("import math", "import math\nimport os"),
    ("else None", "else 0"),
    ("    total = 0\n", "    total = 0\n    k = k\n"),
])
def test_code_changes_change_the_digest(old: str, new: str) -> None:
    assert old in BASE
    assert cd.source_sha256(BASE.replace(old, new)) != cd.source_sha256(BASE)


def test_statement_order_matters() -> None:
    a = "x = 1\ny = 2\n"
    b = "y = 2\nx = 1\n"
    assert cd.source_sha256(a) != cd.source_sha256(b)


def test_only_the_first_string_is_a_docstring() -> None:
    a = 'def f():\n    """doc"""\n    "second"\n    return 1\n'
    b = 'def f():\n    """other doc"""\n    "second"\n    return 1\n'
    c = 'def f():\n    """doc"""\n    "changed"\n    return 1\n'
    assert cd.source_sha256(a) == cd.source_sha256(b)
    assert cd.source_sha256(a) != cd.source_sha256(c)
    # an f-string or a bytes literal in first position is not a docstring
    assert cd.source_sha256('def f():\n    f"a{1}"\n') != cd.source_sha256('def f():\n    f"b{1}"\n')
    assert cd.source_sha256('def f():\n    b"a"\n') != cd.source_sha256('def f():\n    b"b"\n')
    # a function that is only a docstring
    assert cd.source_sha256('def f():\n    """a"""\n') == cd.source_sha256('def f():\n    """b"""\n')


def test_none_true_and_numbers_are_told_apart() -> None:
    texts = ["x = None\n", "x = 0\n", "x = False\n", "x = 0.0\n", "x = ''\n", "x = b''\n", "x = ...\n", "x = []\n",
             "x = ()\n", "x = 'None'\n", "x = 1\n", "x = True\n", "x = 1.0\n", "x = 1j\n"]
    digests = [cd.source_sha256(t) for t in texts]
    assert len(set(digests)) == len(texts)


def test_canonical_text_is_pinned() -> None:
    src = '"""doc"""\nx = f(1, k="a")  # c\n'
    want = ("(Module body=[(Assign targets=[(Name id=str:'x' ctx=(Store)),] value=(Call func=(Name id=str:'f' "
            "ctx=(Load)) args=[(Constant value=int:1),] keywords=[(keyword arg=str:'k' value=(Constant "
            "value=str:'a')),])),])")
    assert cd.canonical_text(src) == want
    assert cd.source_sha256(src) == "595c219d5dfb3b99414101e802e0468913691f9e5b73ed59ed2957d6c5e00fbd"


def test_block_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = tmp_path / "code"
    code.mkdir()
    (code / "a.py").write_text(BASE, encoding="utf-8")
    (code / "b.py").write_text("y = 2\n", encoding="utf-8")
    block = cd.block([code / "a.py", code / "b.py"], rel=lambda p: p.resolve().relative_to(tmp_path.resolve()).as_posix()
                     if p.resolve().is_relative_to(tmp_path.resolve()) else p.name)
    assert block["schema"] == cd.SCHEMA
    assert set(block["files"]) == {"code/a.py", "code/b.py"}
    assert block["tool"]["path"] == "code_digest.py"
    assert block["tool"]["ast_sha256"] == cd.ast_sha256(cd.__file__)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"code_ast": block}), encoding="utf-8")

    assert cd.main(["verify", str(frozen), "--root", str(tmp_path)]) == 0
    # a published copy with a rewritten docstring still verifies
    (code / "a.py").write_text(BASE.replace("Run: python x.py --a 1", "Run: python code/x.py"), encoding="utf-8")
    assert cd.main(["verify", str(frozen), "--root", str(tmp_path)]) == 0
    # a changed statement does not
    (code / "b.py").write_text("y = 3\n", encoding="utf-8")
    assert cd.main(["verify", str(frozen), "--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "DIFFERS  code/b.py" in out
    # a missing file does not
    (code / "b.py").unlink()
    same, differ = cd.verify_block(block, tmp_path)
    assert [s.split(":")[0] for s in same] == ["code/a.py"]
    assert differ == ["code/b.py: missing"]
    # no block
    frozen.write_text("{}", encoding="utf-8")
    assert cd.main(["verify", str(frozen), "--root", str(tmp_path)]) == 2


def test_digest_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "a.py"
    p.write_text("x = 1\n", encoding="utf-8")
    assert cd.main(["digest", str(p)]) == 0
    assert capsys.readouterr().out.strip() == f"{cd.source_sha256('x = 1' + chr(10))}  {p}"
