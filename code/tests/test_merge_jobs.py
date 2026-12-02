"""Tests of cloud/merge_jobs.py (order of the merged job list; nothing is lost, duplicated or altered).

Run:
    .venv/bin/python -I -m pytest code/tests/test_merge_jobs.py -q
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cloud"))

import merge_jobs as mj


def _list(prefix: str, classes: list[str]) -> list[mj.Job]:
    return [(f"{prefix}{i}", cls, f"{prefix}{i}\t{cls}\tcmd {prefix} {i}") for i, cls in enumerate(classes)]


def test_probes_first_then_round_robin() -> None:
    a = _list("a", ["x", "x", "x", "y", "y", "y", "x"])
    b = _list("b", ["z", "z", "z", "z"])
    out = mj.merge([a, b], probe=2)
    names = [j[0] for j in out]
    # first probes of x, y, z, then second probes of x, y, z
    assert names[:6] == ["a0", "a3", "b0", "a1", "a4", "b1"]
    # the rest: round-robin over the two lists, each in its own order
    assert names[6:] == ["a2", "b2", "a5", "b3", "a6"]
    assert Counter(j[2] for j in out) == Counter(j[2] for j in a + b)


def test_every_class_has_its_probes_before_any_non_probe() -> None:
    a = _list("a", ["x"] * 5 + ["y"] * 1)
    b = _list("b", ["z"] * 3)
    out = mj.merge([a, b], probe=2)
    front = out[:5]  # x: 2, y: 1, z: 2
    assert Counter(j[1] for j in front) == Counter({"x": 2, "y": 1, "z": 2})


def test_probe_zero_is_plain_round_robin() -> None:
    a, b = _list("a", ["x", "x"]), _list("b", ["y", "y", "y"])
    assert [j[0] for j in mj.merge([a, b], probe=0)] == ["a0", "b0", "a1", "b1", "b2"]


def test_duplicate_names_and_bad_probe_are_rejected() -> None:
    a = _list("a", ["x", "x"])
    with pytest.raises(ValueError, match="duplicate job names"):
        mj.merge([a, a])
    with pytest.raises(ValueError, match="probe"):
        mj.merge([a], probe=-1)


def test_read_jobs_and_main(tmp_path: Path) -> None:
    p1, p2, out = tmp_path / "one.txt", tmp_path / "two.txt", tmp_path / "sub" / "merged.txt"
    p1.write_text("# comment\n\nj1\tc1\tpython a.py --x 1\nj2\tc1\tpython a.py --x 2\nj3\tc1\tpython a.py\twith tab\n",
                  encoding="utf-8")
    p2.write_text("k1\tc2\tbash b.sh\n", encoding="utf-8")
    jobs = mj.read_jobs(p1)
    assert [j[0] for j in jobs] == ["j1", "j2", "j3"]
    assert jobs[2][2].endswith("python a.py\twith tab")  # tabs inside the command are kept
    assert mj.main([str(p1), str(p2), "--out", str(out)]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [ln.split("\t")[0] for ln in lines] == ["j1", "k1", "j2", "j3"]
    assert sorted(lines) == sorted(j[2] for j in jobs + mj.read_jobs(p2))


def test_main_reports_bad_lines(tmp_path: Path) -> None:
    bad = tmp_path / "bad.txt"
    bad.write_text("only-two\tcolumns\n", encoding="utf-8")
    assert mj.main([str(bad), "--out", str(tmp_path / "o.txt")]) == 2
    assert not (tmp_path / "o.txt").exists()
