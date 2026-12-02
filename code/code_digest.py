"""Digest of a Python source file that stays the same when only its documentation changes.

The digest is the SHA-256 of a canonical text of the file's abstract syntax tree: the type of every node and its
non-empty fields in grammar order, constants written by ``repr``, no line or column positions, and the docstrings of
the module, of every class and of every function left out. Comments and layout are not part of the tree. Two files
get the same digest exactly when they consist of the same statements: a changed number, name, operator, default
value or string constant changes it; a rewritten docstring, comment or line break does not.

Use: a record made when an analysis is frozen stores this digest beside the SHA-256 of the bytes. A copy of the
script published later, with the usage lines of its docstrings rewritten for readers, can then still be checked
against the record.

Fields that are ``None`` or an empty list are skipped, so that an optional field added to the grammar by a later
Python version does not change the digest of code that does not use it. The Python version that computed a digest
is stored with it; ``verify`` says so when it runs under another version.

Run: python code/code_digest.py digest FILE [FILE ...]
     python code/code_digest.py verify FROZEN.json [--root DIR]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import platform
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

__all__ = ["DEFINITION", "SCHEMA", "ast_sha256", "block", "canonical_text", "source_sha256", "verify_block"]

logger = logging.getLogger(__name__)

SCHEMA = "code_ast/1"
DEFINITION = (
    "sha256 of the UTF-8 canonical text of ast.parse(source): '(' + node type + for each field of node._fields that "
    "is neither None nor an empty list ' ' + field name + '=' + value + ')'; a list is '[' + items, each followed "
    "by ',' + ']'; any other value is its type name + ':' + repr(value); before that, the first statement of the "
    "module, of every class and of every function is removed when it is a string constant (the docstring)"
)
_DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, _DOC_OWNERS) or not node.body:
            continue
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            del node.body[0]


def _emit(node: object, out: list[str]) -> None:
    if isinstance(node, ast.AST):
        out.append("(" + type(node).__name__)
        for name in node._fields:
            value = getattr(node, name, None)
            if value is None or (isinstance(value, list) and not value):
                continue
            out.append(" " + name + "=")
            _emit(value, out)
        out.append(")")
    elif isinstance(node, list):
        out.append("[")
        for item in node:
            _emit(item, out)
            out.append(",")
        out.append("]")
    else:
        out.append(type(node).__name__ + ":" + repr(node))


def canonical_text(source: str) -> str:
    """The canonical text of a module's syntax tree without docstrings.

    Args:
        source: Python source text.

    Returns:
        The text whose SHA-256 is the digest.

    Raises:
        SyntaxError: The source does not parse.
        RecursionError: An expression is nested deeper than the interpreter's recursion limit.
    """
    tree = ast.parse(source)
    _strip_docstrings(tree)
    out: list[str] = []
    _emit(tree, out)
    return "".join(out)


def source_sha256(source: str) -> str:
    """The digest of a source text (see the module docstring)."""
    return hashlib.sha256(canonical_text(source).encode("utf-8")).hexdigest()


def ast_sha256(path: Path | str) -> str:
    """The digest of a Python file.

    Args:
        path: The file (read as UTF-8).

    Returns:
        Hex digest.

    Raises:
        OSError: The file cannot be read.
        SyntaxError: The file does not parse.
    """
    return source_sha256(Path(path).read_text(encoding="utf-8"))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def block(paths: Iterable[Path], rel: Callable[[Path], str]) -> dict[str, Any]:
    """The digests of several files, ready to be stored in a frozen record.

    Args:
        paths: The Python files.
        rel: Path -> the name under which the file is recorded (relative to the project).

    Returns:
        {"schema", "definition", "python", "tool": {"path", "sha256"}, "files": {name: digest}}.

    Raises:
        OSError: A file cannot be read.
        SyntaxError: A file does not parse.
    """
    me = Path(__file__).resolve()
    return {
        "schema": SCHEMA,
        "definition": DEFINITION,
        "python": platform.python_version(),
        "tool": {"path": rel(me), "sha256": _file_sha256(me), "ast_sha256": ast_sha256(me)},
        "files": {rel(Path(p)): ast_sha256(p) for p in paths},
    }


def verify_block(recorded: dict[str, Any], root: Path) -> tuple[list[str], list[str]]:
    """Compare the files under a directory with a recorded block.

    Args:
        recorded: A block made by ``block``.
        root: Directory under which the recorded names are looked up.

    Returns:
        (lines for the files whose digest is the recorded one, lines for the files that are missing or differ).
    """
    same: list[str] = []
    differ: list[str] = []
    for name, want in recorded["files"].items():
        p = root / name
        if not p.is_file():
            differ.append(f"{name}: missing")
            continue
        try:
            got = ast_sha256(p)
        except SyntaxError as exc:
            differ.append(f"{name}: does not parse ({exc.msg}, line {exc.lineno})")
            continue
        (same if got == want else differ).append(f"{name}: {got[:16]}" + ("" if got == want else f" != {want[:16]}"))
    return same, differ


def _run_digest(files: Sequence[Path]) -> int:
    for p in files:
        sys.stdout.write(f"{ast_sha256(p)}  {p}\n")
    return 0


def _run_verify(frozen: Path, root: Path, key: str) -> int:
    record = json.loads(frozen.read_text(encoding="utf-8"))
    if key not in record:
        logger.error("%s has no '%s' block", frozen, key)
        return 2
    rec = record[key]
    if rec.get("python") != platform.python_version():
        logger.warning("digests were computed under Python %s, this is Python %s", rec.get("python"),
                       platform.python_version())
    same, differ = verify_block(rec, root)
    raw = {e["path"]: e["sha256"] for kind in ("code",) for e in record.get("files", {}).get(kind, [])}
    raw.update({e["path"]: e["sha256"] for e in record.get("imports", [])})
    n_bytes = sum(1 for name in rec["files"] if (root / name).is_file() and raw.get(name) == _file_sha256(root / name))
    for line in differ:
        sys.stdout.write(f"DIFFERS  {line}\n")
    sys.stdout.write(f"{len(same)} of {len(rec['files'])} files have the recorded statements; {n_bytes} of them are "
                     f"also byte for byte the recorded files; {len(differ)} missing or different\n")
    return 0 if not differ else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Command line.

    Returns:
        digest: 0. verify: 0 every file has the recorded statements, 1 some differ or are missing, 2 no block.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("digest", help="print the digest of each file")
    d.add_argument("files", nargs="+", type=Path)
    v = sub.add_parser("verify", help="compare the files under --root with the block of a frozen record")
    v.add_argument("frozen", type=Path)
    v.add_argument("--root", type=Path, default=Path.cwd())
    v.add_argument("--key", default="code_ast", help="name of the block in the record")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(levelname)s %(message)s")
    if args.cmd == "digest":
        return _run_digest(args.files)
    return _run_verify(args.frozen, args.root, args.key)


if __name__ == "__main__":
    sys.exit(main())
