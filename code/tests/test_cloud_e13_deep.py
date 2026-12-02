"""Tests of the cloud tools for E13-C (IGNNK base): cloud/make_jobs.py --phase e13_deep and cloud/check_chunk.py
--kind deep. Fast, standard library only (no torch, numpy or data files; the admin_units.csv test is skipped when
splits/admin_20261111/ is absent).

1. make_e13_deep_jobs: cells, chunk sizes, probe chunks (first, interleaved, aqi437 first), classes, ids, commands
   (driver, splits directory per split, output and log paths, the chunk check), the summary line; filters
   (--only-datasets, --schemes, --limit-per-cell) and errors.
2. main --phase e13_deep: writes the list (three columns), checks the admin range against admin_units.csv, refuses
   the options of the custom phase.
3. check_e13_deep_admin on synthetic admin_units.csv files.
4. expected_deep reads BASE and VARIANTS of code/e13_deep.py without importing it; check_chunk --kind deep passes on
   a complete synthetic chunk and fails on each kind of defect (missing deployment, missing variant, other base,
   failure row, missing config.json, IGNNK sha256 not the pinned one, more than one torch thread); a threadpoolctl
   pool above one thread is only a note.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_cloud_e13_deep.py -q
"""

from __future__ import annotations

import csv
import json
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "cloud") not in sys.path:
    sys.path.insert(0, str(ROOT / "cloud"))

import check_chunk as cc
import make_jobs as mj

SIX = ("loo_global_sc", "loo_t_sc", "gamma_global", "g", "gam_nt_global", "t_gbm")  # plan/E13_design.md 8, item 4
PINNED = "a" * 64
ADMIN_CSV = ROOT / mj.E13_ADMIN_SPLITS_DIR / "admin_units.csv"


# ----------------------------------------------------------------------------- 1 job list


def _cover(jobs: list[mj.E13DeepJob], split: str, ds: str, scheme: str) -> list[int]:
    return sorted(d for j in jobs if (j.split, j.dataset, j.scheme) == (split, ds, scheme)
                  for d in range(j.start, j.end))


def test_make_jobs_e13_deep_default() -> None:
    jobs = mj.make_e13_deep_jobs()
    assert len(jobs) == 72 and sum(j.end - j.start for j in jobs) == 140
    assert len({j.name for j in jobs}) == len(jobs) and all(j.name.startswith("deep_") for j in jobs)
    for split, ds, scheme, a, b in mj.E13_DEEP_CELLS:
        assert _cover(jobs, split, ds, scheme) == list(range(a, b)), (split, ds, scheme)
    assert _cover(jobs, "admin", "aqi437", "cluster") == list(range(1000, 1040))
    assert {j.cls for j in jobs} == {"deep_aqi437", "deep_aqi36"}
    assert all(j.end - j.start <= 2 for j in jobs)
    probes = [j for j in jobs if j.probe]
    assert [(j.dataset, j.split, j.scheme, j.start, j.end) for j in jobs[:4]] == [
        ("aqi437", "frozen", "cluster", 30, 31), ("aqi36", "frozen", "cluster", 30, 31),
        ("aqi437", "frozen", "cluster", 31, 32), ("aqi36", "frozen", "cluster", 31, 32)]
    assert len(probes) == 4 and all(j.probe for j in jobs[:4])
    rest = jobs[4:]
    assert [j.est_sec for j in rest] == sorted((j.est_sec for j in rest), reverse=True)
    assert {j.est_sec for j in jobs if j.dataset == "aqi437" and not j.probe} == {720.0}
    assert {j.est_sec for j in jobs if j.dataset == "aqi36" and not j.probe} == {180.0}
    summ = mj.e13_deep_summary(jobs)
    assert "total: classes 2, chunks 72, deployments 140, CPU hours 9.50; probe chunks 4" in summ
    assert "deep_aqi437 admin: chunks 20, deployments 40, CPU hours 4.00" in summ
    assert "deep_aqi36 total: chunks 31, deployments 60, CPU hours 1.50" in summ


def test_make_jobs_e13_deep_commands() -> None:
    for j in mj.make_e13_deep_jobs():
        jid, cls, cmd = j.line().split("\t")
        assert jid == j.name == f"deep_{j.split}_{j.dataset}_{j.scheme}_{j.start}_{j.end}" and cls == j.cls
        run_part, check_part = cmd.split(" && ", 1)
        assert run_part.endswith(" ${POOL_RESUME:-}")
        run = shlex.split(run_part.replace("${POOL_RESUME:-}", ""))
        assert run[:4] == [".venv/bin/python", "-I", "code/e13_deep.py", "run"]
        opt = {run[k]: run[k + 1] for k in range(4, len(run), 2)}
        assert opt == {
            "--splits-dir": "splits/admin_20261111" if j.split == "admin" else "splits/cloud_c9i_20261111",
            "--data-dir": "data", "--out-dir": f"runs/e13_deep/{j.split}/{j.block}",
            "--log-file": f"logs/e13_deep_{j.split}_{j.block}.log", "--datasets": j.dataset, "--schemes": j.scheme,
            "--deploy-start": str(j.start), "--deploy-end": str(j.end)}
        chk = shlex.split(check_part)
        assert chk[:5] == [".venv/bin/python", "-I", "cloud/check_chunk.py", "--kind", "deep"]
        copt = {chk[k]: chk[k + 1] for k in range(5, len(chk), 2)}
        assert copt == {"--out-dir": opt["--out-dir"], "--dataset": j.dataset, "--scheme": j.scheme,
                        "--deploy-start": str(j.start), "--deploy-end": str(j.end)}


def test_make_jobs_e13_deep_filters() -> None:
    small = mj.make_e13_deep_jobs(["aqi36"])
    assert len(small) == 31 and {j.dataset for j in small} == {"aqi36"}
    iso = mj.make_e13_deep_jobs(schemes=["isolated"])
    # probe cell falls back to the first cell left: 2 probes + 9 chunks of 2
    assert len(iso) == 11 and sum(j.probe for j in iso) == 2 and _cover(iso, "frozen", "aqi36", "isolated") == list(
        range(30, 50))
    lim = mj.make_e13_deep_jobs(limit_per_cell=3)
    assert sum(j.end - j.start for j in lim) == 6 * 3
    assert _cover(lim, "admin", "aqi437", "cluster") == [1000, 1001, 1002]
    root = mj.make_e13_deep_jobs(["aqi36"], limit_per_cell=2, out_root="runs/_x/", log_stem="dry")
    assert all(j.out_dir.startswith(f"runs/_x/{j.split}/") and j.log_file.startswith(f"logs/dry_{j.split}_")
               for j in root)
    for bad in ({"datasets": ["metr_la"]}, {"schemes": ["nope"]}, {"limit_per_cell": 0}):
        with pytest.raises(ValueError):
            mj.make_e13_deep_jobs(**bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mj.make_e13_deep_jobs(["aqi437"], schemes=["isolated"])  # no cell left


# ----------------------------------------------------------------------------- 2 main


@pytest.mark.skipif(not ADMIN_CSV.exists(), reason="splits/admin_20261111/admin_units.csv not present")
def test_main_e13_deep(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "jobs.txt"
    assert mj.main(["--phase", "e13_deep", "--out", str(out)]) == 0
    lines = out.read_text().splitlines()
    assert len(lines) == 72 and all(len(ln.split("\t")) == 3 for ln in lines)
    assert "total: classes 2, chunks 72, deployments 140, CPU hours 9.50; probe chunks 4" in capsys.readouterr().out
    assert mj.main(["--phase", "e13_deep", "--out", str(out), "--only-datasets", "aqi36", "--limit-per-cell",
                    "2"]) == 0
    assert len(out.read_text().splitlines()) == 4  # cluster: 2 probes; isolated, random: one chunk of 2 each
    assert mj.main(["--phase", "e13_deep", "--out", str(out), "--datasets", "aqi36"]) == 2
    assert mj.main(["--phase", "e13_deep", "--out", str(out), "--only-datasets", "aurn_pm25"]) == 2


# ----------------------------------------------------------------------------- 3 admin range


def _admin_csv(path: Path, deps: list[int]) -> Path:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "deploy", "unit"])
        w.writerows(["aqi437", d, f"c{d}"] for d in deps)
    return path


def test_check_e13_deep_admin(tmp_path: Path) -> None:
    cells = list(mj.E13_DEEP_CELLS)
    assert mj.check_e13_deep_admin(_admin_csv(tmp_path / "ok.csv", list(range(1000, 1040))), cells) == []
    probs = mj.check_e13_deep_admin(_admin_csv(tmp_path / "short.csv", list(range(1000, 1039))), cells)
    assert len(probs) == 1 and "1000-1040" in probs[0] and "1000-1039" in probs[0]
    assert "missing" in mj.check_e13_deep_admin(tmp_path / "none.csv", cells)[0]
    frozen_only = [c for c in cells if c[0] == "frozen"]
    assert mj.check_e13_deep_admin(tmp_path / "none.csv", frozen_only) == []


# ----------------------------------------------------------------------------- 4 check_chunk --kind deep


def _write(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _chunk(d: Path, deps: list[int], *, variants: tuple[str, ...] = SIX, base: str = "ignnk",
           extra_base: str | None = None, failures: list[list[object]] | None = None,
           sha: str = PINNED, threads: int = 1, pools: str = "openblas:1, openmp:1") -> Path:
    d.mkdir(parents=True)
    _write(d / "deploy.csv", ["dataset", "scheme", "deploy", "base"], [["aqi36", "cluster", i, "ignnk"] for i in deps])
    rows = [["aqi36", "cluster", i, s, base, v, 0.9] for i in deps for s in (3, 7) for v in variants]
    if extra_base:
        rows.append(["aqi36", "cluster", deps[0], 3, extra_base, variants[0], 0.9])
    _write(d / "targets.csv", ["dataset", "scheme", "deploy", "sensor", "base", "variant", "cov"], rows)
    _write(d / "failures.csv", ["dataset", "scheme", "deploy", "error"], failures or [])
    cfg = {"e13c": {"external": {"file": "external/IGNNK/basic_structure.py", "sha256": sha, "sha256_pinned": PINNED}},
           "environment": {"torch_threads": threads, "thread_pools": pools}}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def _args(d: Path, a: int = 30, b: int = 32) -> list[str]:
    return ["--kind", "deep", "--out-dir", str(d), "--dataset", "aqi36", "--scheme", "cluster", "--deploy-start",
            str(a), "--deploy-end", str(b)]


def test_expected_deep_reads_driver(tmp_path: Path) -> None:
    base, variants = cc.expected_deep()
    assert base == "ignnk" and variants == SIX
    src = tmp_path / "fake.py"
    src.write_text('BASE = "ignnk"\n')
    with pytest.raises(ValueError):
        cc.expected_deep(src)
    assert "deep" in cc.KINDS


def test_check_chunk_deep_pass(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    d = _chunk(tmp_path / "ok", [30, 31])
    with caplog.at_level("INFO"):
        assert cc.main(_args(d)) == 0
    assert f"{d} complete (2 deployments)" in caplog.text
    assert cc.check_e12("deep", d, "aqi36", "cluster", 30, 32) == ([], [])
    (d / "config.resume_20261112_010000.json").write_text((d / "config.json").read_text())
    assert cc.check_deep(d, "aqi36", "cluster", 30, 32)[0] == []


@pytest.mark.parametrize(("kw", "start_end", "needle"), [
    ({}, (30, 33), "deployments missing from deploy.csv: 32"),
    ({"variants": SIX[:-1]}, (30, 32), "lacks 1 of 6 variants: t_gbm"),
    ({"variants": (*SIX, "pac_n")}, (30, 32), "unexpected variants"),
    ({"base": "krg"}, (30, 32), "base ignnk lacks 6 of 6"),
    ({"extra_base": "krg"}, (30, 32), "unexpected bases"),
    ({"failures": [["aqi36", "cluster", 32, "RuntimeError('x')"]]}, (30, 32), "failures.csv has 1 rows"),
    ({"sha": "b" * 64}, (30, 32), "!= pinned"),
    ({"sha": None}, (30, 32), "!= pinned"),
    ({"threads": 4}, (30, 32), "torch threads 4"),
])
def test_check_chunk_deep_fail(tmp_path: Path, kw: dict[str, object], start_end: tuple[int, int],
                               needle: str) -> None:
    d = _chunk(tmp_path / "bad", [30, 31], **kw)  # type: ignore[arg-type]
    assert cc.main(_args(d, *start_end)) == 1
    probs, _ = cc.check_deep(d, "aqi36", "cluster", *start_end)
    assert any(needle in p for p in probs), probs


def test_check_chunk_deep_pool_note(tmp_path: Path) -> None:
    d = _chunk(tmp_path / "pools", [30, 31], pools="openblas:1, openmp:64")
    probs, notes = cc.check_deep(d, "aqi36", "cluster", 30, 32)
    assert probs == [] and notes == ["config.json: thread pools not limited to 1: openmp:64"]
    assert cc.main(_args(d)) == 0


def test_check_chunk_deep_config_missing(tmp_path: Path) -> None:
    d = _chunk(tmp_path / "nocfg", [30, 31])
    (d / "config.json").unlink()
    probs, _ = cc.check_deep(d, "aqi36", "cluster", 30, 32)
    assert probs == [f"{d}/config.json missing"]
    d2 = _chunk(tmp_path / "badresume", [30, 31])
    (d2 / "config.resume_x.json").write_text("{not json")
    probs, _ = cc.check_deep(d2, "aqi36", "cluster", 30, 32)
    assert len(probs) == 1 and probs[0].startswith("config.resume_x.json unreadable")
