"""Tests of the cloud tools: cloud/make_jobs.py (chunks, list order), cloud/check_chunk.py, cloud/run_pool.sh (fake jobs).

run_pool.sh is run with fake jobs (sleep, true, false) in a temporary directory: parallelism, status files, the
wall-clock cap, the failure marker and the rerun that skips successful jobs and passes --resume to the others.

Run (from the project root):
    .venv/bin/python -I -m pytest code/tests/test_cloud_tools.py -q
"""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
sys.path.insert(0, str(ROOT / "code"))
import check_chunk
import make_jobs as mj

POOL = ROOT / "cloud" / "run_pool.sh"


# ----------------------------------------------------------------------------- make_jobs


def test_constants_match_e10() -> None:
    """Dataset names, schemes and development counts agree with code/e10_local.py and plan/E11_design.md."""
    import e10_local as e10

    assert set(mj.SEC_PER_DEPLOY) == set(e10.DATASETS)
    assert tuple(mj.SCHEMES) == tuple(e10.SCHEMES)
    assert {k: v[1] for k, v in mj.DEV_RANGES.items()} == e10.PLAN_DEPLOYS
    assert all(v[0] == 0 for v in mj.DEV_RANGES.values())


@pytest.mark.parametrize("start,end,sec,per", [(0, 30, 60.0, None), (0, 30, 215.0, None), (0, 10, 310.0, None),
                                               (30, 300, 60.0, None), (0, 2, 60.0, 1), (5, 6, 1000.0, None),
                                               (0, 7, 90.0, 3)])
def test_chunk_ranges_cover_once(start: int, end: int, sec: float, per: int | None) -> None:
    """Chunks are consecutive, cover [start, end) exactly once and respect the size limit."""
    chunks = mj.chunk_ranges(start, end, sec, per_chunk=per)
    covered = [i for a, b in chunks for i in range(a, b)]
    assert covered == list(range(start, end))
    cap = per if per is not None else max(1, int(mj.CHUNK_MAX_SEC // sec))
    assert all(1 <= b - a <= cap for a, b in chunks)
    sizes = [b - a for a, b in chunks]
    assert max(sizes) - min(sizes) <= 1


def test_chunk_ranges_errors() -> None:
    """Empty ranges and non-positive sizes are refused."""
    with pytest.raises(ValueError):
        mj.chunk_ranges(3, 3, 60.0)
    with pytest.raises(ValueError):
        mj.chunk_ranges(0, 3, 0.0)
    with pytest.raises(ValueError):
        mj.chunk_ranges(0, 3, 60.0, per_chunk=0)


def test_dev_jobs() -> None:
    """The dev list covers every development deployment once, with distinct directories, longest first."""
    jobs = mj.make_jobs(mj.DEV_RANGES, mj.SCHEMES, "runs/e11_dev", "e11_dev")
    for ds, (start, end) in mj.DEV_RANGES.items():
        for scheme in mj.SCHEMES:
            got = sorted(i for j in jobs if j.dataset == ds and j.scheme == scheme for i in range(j.start, j.end))
            assert got == list(range(start, end)), (ds, scheme)
    assert len({j.out_dir for j in jobs}) == len(jobs)
    assert len({j.log_file for j in jobs}) == len(jobs)
    assert len({j.name for j in jobs}) == len(jobs)
    est = [j.est_sec for j in jobs]
    assert est == sorted(est, reverse=True)
    assert all(600.0 <= j.est_sec <= mj.CHUNK_MAX_SEC for j in jobs)
    j = jobs[0]
    assert j.out_dir == f"runs/e11_dev/{j.dataset}_{j.scheme}_{j.start}_{j.end}"
    assert j.log_file == f"logs/e11_dev_{j.dataset}_{j.scheme}_{j.start}_{j.end}.log"
    cmd = j.command()
    assert f"--deploy-start {j.start} --deploy-end {j.end}" in cmd and "${POOL_RESUME:-}" in cmd
    assert "cloud/check_chunk.py" in cmd and j.line().split("\t", 1)[0] == j.name


def test_full_jobs(tmp_path: Path) -> None:
    """--phase full covers every reporting deployment once, is disjoint from dev and writes to its own directories."""
    want = {"aqi36": (30, 300), "aqi437": (30, 200), "aurn_pm25": (30, 150), "nrel_al": (30, 150),
            "aqs_pm25": (10, 50), "metr_la": (20, 150), "pems_bay": (20, 150)}  # plan/E11_design.md section 1
    assert mj.FULL_RANGES == want
    out = tmp_path / "full.txt"
    assert mj.main(["--phase", "full", "--out", str(out)]) == 0
    lines = out.read_text().splitlines()
    jobs = mj.make_jobs(mj.FULL_RANGES, mj.SCHEMES, "runs/e11_full", "e11_full")
    assert lines == [j.line() for j in jobs]
    dev = mj.make_jobs(mj.DEV_RANGES, mj.SCHEMES, "runs/e11_dev", "e11_dev")
    for ds, (start, end) in want.items():
        d0, d1 = mj.DEV_RANGES[ds]
        assert d1 <= start, ds  # reporting set after the development set
        for scheme in mj.SCHEMES:
            got = sorted(i for j in jobs if j.dataset == ds and j.scheme == scheme for i in range(j.start, j.end))
            assert got == list(range(start, end)), (ds, scheme)
            dev_got = {i for j in dev if j.dataset == ds and j.scheme == scheme for i in range(j.start, j.end)}
            assert dev_got == set(range(d0, d1)) and not dev_got & set(got), (ds, scheme)
    assert {j.dataset for j in jobs} == set(want) and {j.scheme for j in jobs} == set(mj.SCHEMES)
    for attr in ("name", "out_dir", "log_file"):
        full_vals = {getattr(j, attr) for j in jobs}
        assert len(full_vals) == len(jobs) and not full_vals & {getattr(j, attr) for j in dev}, attr
    assert all(j.out_dir == f"runs/e11_full/{j.name}" and j.log_file == f"logs/e11_full_{j.name}.log" for j in jobs)
    est = [j.est_sec for j in jobs]
    assert est == sorted(est, reverse=True) and max(est) <= mj.CHUNK_MAX_SEC
    for j in jobs:
        cmd = j.command()
        assert f"--out-dir {j.out_dir} " in cmd and f"--deploy-start {j.start} --deploy-end {j.end}" in cmd
        assert "${POOL_RESUME:-}" in cmd and cmd.endswith(f"--deploy-start {j.start} --deploy-end {j.end}")
        assert cmd.count("cloud/check_chunk.py") == 1
    # same list as the custom phase with the ranges of plan/E11_design.md
    custom = tmp_path / "custom.txt"
    assert mj.main(["--phase", "custom", "--out", str(custom), "--ranges",
                    *(f"{ds}:{a}:{b}" for ds, (a, b) in want.items()),
                    "--out-root", "runs/e11_full", "--log-stem", "e11_full"]) == 0
    assert custom.read_text() == out.read_text()
    assert len(jobs) == 450 and sum(j.end - j.start for j in jobs) == 2940


def test_main_custom(tmp_path: Path) -> None:
    """The custom phase writes one line per chunk; --ranges gives one range per dataset."""
    out = tmp_path / "jobs.txt"
    assert mj.main(["--phase", "custom", "--out", str(out), "--datasets", "aqi36", "--schemes", "cluster",
                    "--deploy-start", "0", "--deploy-end", "2", "--out-root", "runs/x", "--log-stem", "x",
                    "--per-chunk", "1"]) == 0
    lines = out.read_text().splitlines()
    assert [ln.split("\t")[0] for ln in lines] == ["aqi36_cluster_0_1", "aqi36_cluster_1_2"]
    assert mj.main(["--phase", "custom", "--out", str(out), "--ranges", "aqi36:30:300", "aqs_pm25:10:50",
                    "--out-root", "runs/e11_full", "--log-stem", "e11_full"]) == 0
    names = [ln.split("\t")[0] for ln in out.read_text().splitlines()]
    assert names[0].startswith("aqi36_") and names[-1].startswith("aqs_pm25_") and len(names) == len(set(names))
    assert mj.main(["--phase", "custom", "--out", str(out), "--datasets", "aqi36"]) == 2


# ----------------------------------------------------------------------------- check_chunk


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def test_check_chunk(tmp_path: Path) -> None:
    """A chunk is complete only with every deployment, targets.csv and no failures."""
    assert check_chunk.check_chunk(tmp_path, "aqi36", "cluster", 0, 2)
    _write_csv(tmp_path / "deploy.csv", ["dataset", "scheme", "deploy"], [["aqi36", "cluster", 0]])
    _write_csv(tmp_path / "targets.csv", ["dataset"], [["aqi36"]])
    _write_csv(tmp_path / "failures.csv", ["dataset", "scheme", "deploy", "error"], [["aqi36", "cluster", 1, "x"]])
    problems = check_chunk.check_chunk(tmp_path, "aqi36", "cluster", 0, 2)
    assert any("[1]" in p for p in problems) and any("failures.csv" in p for p in problems)
    _write_csv(tmp_path / "deploy.csv", ["dataset", "scheme", "deploy"], [["aqi36", "cluster", 0], ["aqi36", "cluster", 1]])
    _write_csv(tmp_path / "failures.csv", ["dataset", "scheme", "deploy", "error"], [])
    assert check_chunk.check_chunk(tmp_path, "aqi36", "cluster", 0, 2) == []
    assert check_chunk.main(["--out-dir", str(tmp_path), "--dataset", "aqi36", "--scheme", "cluster",
                             "--deploy-start", "0", "--deploy-end", "2"]) == 0


# ----------------------------------------------------------------------------- run_pool.sh with fake jobs


def _pool(cwd: Path, jobs: list[str], parallel: int, cap_min: str) -> subprocess.CompletedProcess[str]:
    lst = cwd / "jobs.txt"
    lst.write_text("".join(j + "\n" for j in jobs))
    return subprocess.run(["bash", str(POOL), str(lst), str(parallel), cap_min], cwd=cwd, capture_output=True,
                          text=True, timeout=120, check=False)


def _rows(cwd: Path) -> list[dict[str, str]]:
    with (cwd / "cloud_status" / "jobs.tsv").open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def test_pool_parallel_and_status(tmp_path: Path) -> None:
    """Four 1-second jobs with 4 workers overlap; every job gets a start and an end row; ALL_DONE, no failures."""
    t0 = time.monotonic()
    res = _pool(tmp_path, [f"j{i}\tsleep 1; echo $OMP_NUM_THREADS $PYTHONHASHSEED" for i in range(4)], 4, "5")
    wall = time.monotonic() - t0
    assert res.returncode == 0, res.stderr
    assert wall < 3.5, wall
    rows = _rows(tmp_path)
    assert sorted(r["job_id"] for r in rows if r["event"] == "start") == ["j0", "j1", "j2", "j3"]
    ends = [r for r in rows if r["event"] == "end"]
    assert len(ends) == 4 and all(r["exit"] == "0" and r["attempt"] == "1" for r in ends)
    starts = sorted(int(r["epoch"]) for r in rows if r["event"] == "start")
    assert starts[-1] - starts[0] <= 1
    st = tmp_path / "cloud_status"
    assert (st / "ALL_DONE").exists() and not (st / "HAS_FAILURES").exists() and not (st / "CAP_REACHED").exists()
    assert not (st / "pool.pid").exists() and list((st / "running").iterdir()) == []
    assert (tmp_path / "logs" / "pool" / "j0.out").read_text().strip() == "1 0"
    status = subprocess.run(["bash", str(ROOT / "cloud" / "status.sh")], cwd=tmp_path, capture_output=True,
                            text=True, timeout=30, check=False)
    assert status.returncode == 0, status.stderr
    assert "jobs 4 | done 4 | failed 0 | running 0 | interrupted 0 | not started 0" in status.stdout


def test_pool_failures_and_rerun(tmp_path: Path) -> None:
    """A failing job gives HAS_FAILURES; the rerun skips the successful jobs and passes --resume to the failed one."""
    marker = tmp_path / "fixed"
    jobs = ["ok1\ttrue", "bad\techo resume=[$POOL_RESUME]; test -e fixed", "ok2\techo first=[${POOL_RESUME:-}]"]
    res = _pool(tmp_path, jobs, 2, "5")
    assert res.returncode == 0, res.stderr
    st = tmp_path / "cloud_status"
    assert (st / "ALL_DONE").exists()
    assert "bad\texit 1" in (st / "HAS_FAILURES").read_text()
    assert (tmp_path / "logs" / "pool" / "ok2.out").read_text().strip() == "first=[]"
    status = subprocess.run(["bash", str(ROOT / "cloud" / "status.sh")], cwd=tmp_path, capture_output=True,
                            text=True, timeout=30, check=False)
    assert "failed 1" in status.stdout and "--- failed bad (exit 1)" in status.stdout
    marker.write_text("")
    res = _pool(tmp_path, jobs, 2, "5")
    assert res.returncode == 0, res.stderr
    rows = _rows(tmp_path)
    starts = [r["job_id"] for r in rows if r["event"] == "start"]
    assert starts.count("ok1") == 1 and starts.count("ok2") == 1 and starts.count("bad") == 2
    last_bad = [r for r in rows if r["job_id"] == "bad" and r["event"] == "end"][-1]
    assert last_bad["exit"] == "0" and last_bad["attempt"] == "2"
    assert "resume=[--resume]" in (tmp_path / "logs" / "pool" / "bad.out").read_text()
    assert (st / "ALL_DONE").exists() and not (st / "HAS_FAILURES").exists()
    assert any((st / "history").iterdir())  # markers of the first run kept


def test_pool_cap(tmp_path: Path) -> None:
    """After the cap no job is started: CAP_REACHED, not_started.txt, no ALL_DONE; a rerun finishes the rest."""
    jobs = [f"s{i}\tsleep 3" for i in range(4)]
    # cap 6 s, whole-second clock: s0 starts at 0 s, s1 at about 3 s (< 6), s2 at about 6 s (>= 6, not started)
    res = _pool(tmp_path, jobs, 1, "0.1")
    assert res.returncode == 0, res.stderr
    st = tmp_path / "cloud_status"
    assert (st / "CAP_REACHED").exists() and not (st / "ALL_DONE").exists()
    started = [r["job_id"] for r in _rows(tmp_path) if r["event"] == "start"]
    assert started == ["s0", "s1"]
    assert (st / "not_started.txt").read_text().split() == ["s2", "s3"]
    res = _pool(tmp_path, jobs, 2, "5")
    assert res.returncode == 0, res.stderr
    started = [r["job_id"] for r in _rows(tmp_path) if r["event"] == "start"]
    assert sorted(started) == ["s0", "s1", "s2", "s3"]
    assert (st / "ALL_DONE").exists() and not (st / "CAP_REACHED").exists()


def test_pool_bad_input(tmp_path: Path) -> None:
    """Missing arguments, duplicate ids and lines without a TAB are refused before anything runs."""
    r = subprocess.run(["bash", str(POOL)], cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False)
    assert r.returncode == 2 and "usage" in r.stderr
    assert _pool(tmp_path, ["a\ttrue", "a\ttrue"], 1, "1").returncode == 2
    assert _pool(tmp_path, ["no tab here"], 1, "1").returncode == 2
    assert _pool(tmp_path, ["a\ttrue"], 0, "1").returncode == 2
    assert not (tmp_path / "cloud_status" / "jobs.tsv").exists()
