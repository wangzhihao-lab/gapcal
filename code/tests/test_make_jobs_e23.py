"""Tests of cloud/make_jobs_e23.py and code/e23_precheck.py (job layout, order, pre-check gating; no data is read).

Run:
    .venv/bin/python -I -m pytest code/tests/test_make_jobs_e23.py -q
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "cloud", ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e23_precheck as p23
import make_jobs_e20 as mj20
import make_jobs_e23 as mk

SESSION = ROOT / mj20.SESSION_LIST
needs_session = pytest.mark.skipif(not SESSION.is_file(), reason=f"{mj20.SESSION_LIST} not here")
DEPLOYS = [1000, 1001, 1002, 1003, 1004]


def _jobs(ok_false: tuple[tuple[int, int], ...] = ()) -> list[mj20.NewJob]:
    ok = {(i, b): (i, b) not in ok_false for i in DEPLOYS for b in mk.R_BLOCKS}
    return mk.make_e23(mk.templates(SESSION), {y: DEPLOYS for y in mk.YEARS}, ok)


def _opt(tokens: list[str], name: str) -> str:
    return tokens[tokens.index(name) + 1]


@needs_session
def test_counts_classes_and_probes_first() -> None:
    jobs = _jobs()
    n_frozen = len(mk.YEARS) * len(mk.GROUPS) * len(DEPLOYS)
    n_r = len(mk.R_BLOCKS) * len(mk.GROUPS) * len(DEPLOYS)
    assert len(jobs) == n_frozen + n_r
    assert len({j.id for j in jobs}) == len(jobs)
    classes = {j.cls for j in jobs}
    assert classes == {f"e23{g}_{y}" for g in mk.GROUPS for y in mk.YEARS} | {f"e23r{g}_eea2024" for g in mk.GROUPS}
    n_probe = 2 * len(classes)
    assert all(j.probe for j in jobs[:n_probe]) and not any(j.probe for j in jobs[n_probe:])
    rest = [j.est_sec for j in jobs[n_probe:]]
    assert rest == sorted(rest, reverse=True)
    assert all(j.start in (1000, 1001) for j in jobs[:n_probe])
    assert all(j.label in ("frozen", "R_b2") for j in jobs[:n_probe])


@needs_session
def test_lines_are_the_aqs_lines_with_only_the_named_options_replaced() -> None:
    tmpl = mk.templates(SESSION)
    replaced = {"--splits-dir", "--data-dir", "--out-dir", "--log-file", "--deploy-start", "--deploy-end"}
    for j in _jobs():
        parts = j.cmd.split(" && ")
        rule_r = j.label != "frozen"
        assert len(parts) == (3 if rule_r else 2)
        run = shlex.split(parts[0].replace(mk.RESUME, ""))
        assert parts[0].endswith(f" {mk.RESUME}")
        if rule_r:
            blk = j.label.removeprefix("R_b")
            assert run[:9] == [mk.PY, "-I", "code/e20_timeorder.py", "run", "--rule", "R", "--block", blk, "--"]
            chk20 = shlex.split(parts[2])
            assert chk20[:7] == [mk.PY, "-I", "cloud/check_chunk_e20.py", "--rule", "R", "--block", blk]
            assert _opt(chk20, "--out-dir") == _opt(run, "--out-dir")
            entry = run[9:]
        else:
            assert run[:2] == [mk.PY, "-I"]
            entry = run[2:]
        t = tmpl[j.group]
        assert len(entry) == len(t.run) - 2
        diff = {t.run[2 + k - 1] for k, (a, b) in enumerate(zip(entry, t.run[2:], strict=True)) if a != b}
        assert diff <= replaced, diff
        year = j.tag
        kind = "fam" if j.group == "e17fam" else "admin"
        assert _opt(entry, "--splits-dir") == f"splits/e23_{year}_{kind}"
        assert _opt(entry, "--data-dir") == f"data_e23/{year}"
        block = f"aqs_pm25_cluster_{j.start}_{j.end}"
        out = (f"runs/e23_eea/{year}/{j.group}/{block}" if not rule_r else
               f"runs/e23_eea/{j.label}/{year}/{j.group}/{block}")
        assert _opt(entry, "--out-dir") == out
        assert _opt(entry, "--log-file").startswith("logs/e23_eea_")
        check = shlex.split(parts[1])
        assert check[:3] == [mk.PY, "-I", "cloud/check_chunk.py"]
        assert (_opt(check, "--out-dir"), _opt(check, "--deploy-start"), _opt(check, "--deploy-end")) == (
            out, str(j.start), str(j.end))
        assert ("--fold-by" in entry) == (j.group == "e17fam")


@needs_session
def test_precheck_leaves_out_rule_r_jobs_that_cannot_run() -> None:
    jobs = _jobs(ok_false=((1002, 6),))
    ids = {j.id for j in jobs}
    for g in mk.GROUPS:
        assert f"e23_R_b6_eea2024_{g}_aqs_pm25_cluster_1002_1003" not in ids
        assert f"e23_R_b5_eea2024_{g}_aqs_pm25_cluster_1002_1003" in ids
        assert f"e23_eea2024_{g}_aqs_pm25_cluster_1002_1003" in ids
    assert len(jobs) == len(_jobs()) - len(mk.GROUPS)


def test_estimates_below_the_job_length_aimed_at() -> None:
    assert max(mk.est_sec(g, r) for g in mk.GROUPS for r in (False, True)) <= 15 * 60
    assert all(mk.est_sec(g, True) < mk.est_sec(g, False) for g in mk.GROUPS)
    assert max(mk.est_mem_gb(g) for g in mk.GROUPS) <= 2.4  # RUNBOOK 21: --default-mem-gb 2.4


@needs_session
def test_written_list_matches_the_generator_when_present() -> None:
    path = ROOT / mk.OUT_LIST
    if not path.is_file() or not (ROOT / mk.PRECHECK_CSV).is_file():
        pytest.skip("list or pre-check not here")
    deploys, ok, problems = mk._precheck(skip_data=True)
    assert not problems
    jobs = mk.make_e23(mk.templates(SESSION), deploys, ok)
    assert path.read_text() == "".join(j.line() + "\n" for j in jobs)


def test_precheck_cells() -> None:
    cs = p23.cells({"eea2024": "data_e23/dry2024"})
    assert [(c.tag, c.data_dir, c.admin_dir, c.fam_dir, c.dataset) for c in cs] == [
        ("eea2024", "data_e23/dry2024", "splits/e23_eea2024_admin", "splits/e23_eea2024_fam", "aqs_pm25"),
        ("eea2025", "data_e23/eea2025", "splits/e23_eea2025_admin", "splits/e23_eea2025_fam", "aqs_pm25")]
    with pytest.raises(ValueError):
        p23.cells({"eea2023": "x"})
