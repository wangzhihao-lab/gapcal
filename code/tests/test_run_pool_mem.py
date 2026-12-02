"""Tests of cloud/run_pool_mem.py: peak parsing, admission by memory, order, rerun, cap, status.sh compatibility.

Fake jobs only (sleep, true/false, python3 -c allocating a bytearray), each in its own temporary directory; no project
data and no experiment code. The admission rule is also checked by a deterministic simulation of Admission.

Run (from the project root):
    .venv/bin/python -I -m pytest code/tests/test_run_pool_mem.py -q
"""

from __future__ import annotations

import csv
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
import run_pool_mem as rpm

POOL = ROOT / "cloud" / "run_pool_mem.py"
STATUS = ROOT / "cloud" / "status.sh"
START_RE = re.compile(r"start (\S+) class (\S+) attempt \d+ est ([0-9.]+) GB(, unknown class)?; "
                      r"running (\d+) est ([0-9.]+) of budget ([0-9.]+) GB")

LINUX_V = """\tCommand being timed: "bash -c python3 run.py"
\tUser time (seconds): 12.31
\tSystem time (seconds): 0.84
\tPercent of CPU this job got: 99%
\tElapsed (wall clock) time (h:mm:ss or m:ss): 0:13.21
\tAverage shared text size (kbytes): 0
\tAverage unshared data size (kbytes): 0
\tAverage stack size (kbytes): 0
\tAverage total size (kbytes): 0
\tMaximum resident set size (kbytes): 3460300
\tAverage resident set size (kbytes): 0
\tMajor (requiring I/O) page faults: 3
\tMinor (reclaiming a frame) page faults: 812345
\tExit status: 0
"""
MACOS_L = """        0.40 real         0.04 user         0.04 sys
           224804864  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
               14390  page reclaims
           217219696  peak memory footprint
"""


def _alloc(mb: int, sleep: float) -> str:
    return f"python3 -c 'b = bytearray({mb} * 2**20); import time; time.sleep({sleep})'"


def _pool(cwd: Path, jobs: list[str], *opts: str, timeout: float = 60) -> subprocess.CompletedProcess[str]:
    lst = cwd / "jobs.txt"
    lst.write_text("".join(j + "\n" for j in jobs))
    return subprocess.run([sys.executable, str(POOL), str(lst), *opts], cwd=cwd, capture_output=True, text=True,
                          timeout=timeout, check=False)


def _rows(cwd: Path, name: str = "jobs.tsv") -> list[dict[str, str]]:
    with (cwd / "cloud_status" / name).open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _starts(stdout: str) -> list[tuple[str, str, float, bool, int, float, float]]:
    out = []
    for m in START_RE.finditer(stdout):
        out.append((m.group(1), m.group(2), float(m.group(3)), m.group(4) is not None, int(m.group(5)),
                    float(m.group(6)), float(m.group(7))))
    return out


def _status(cwd: Path) -> str:
    res = subprocess.run(["bash", str(STATUS)], cwd=cwd, capture_output=True, text=True, timeout=30, check=False)
    assert res.returncode == 0, res.stderr
    return res.stdout


# ----------------------------------------------------------------------------- parsing


def test_parse_time_output_samples() -> None:
    """GNU time -v reports kbytes, macOS time -l reports bytes; both give MB; no peak line gives None."""
    assert rpm.parse_time_output(LINUX_V) == 3460300 / 1024
    assert abs(rpm.parse_time_output(LINUX_V) - 3379.2) < 0.1  # type: ignore[operator]
    assert rpm.parse_time_output(MACOS_L) == 224804864 / 2**20
    assert rpm.parse_time_output("Command terminated by signal 9\n") is None


def test_parse_list() -> None:
    """Three columns give a class, two give 'default'; bad ids, missing commands and duplicates are refused."""
    jobs = rpm.parse_list(["a\tbig\techo 1\tand a tab", "b\ttrue"])
    assert jobs == [rpm.Job("a", "big", "echo 1\tand a tab"), rpm.Job("b", "default", "true")]
    for bad in (["no tab"], ["a b\ttrue"], ["a\tc l\ttrue"], ["a\tcls\t"], ["a\ttrue", "a\tfalse"]):
        try:
            rpm.parse_list(bad)
        except rpm.ListError:
            continue
        raise AssertionError(bad)


def test_peak_measured_here(tmp_path: Path) -> None:
    """A job allocating 200 MB has a measured peak of 200-400 MB in mem.tsv and a time file."""
    res = _pool(tmp_path, [f"m1\tprobe\t{_alloc(200, 0.3)}"], "--parallel", "1", "--cap-min", "5")
    assert res.returncode == 0, res.stderr
    rows = _rows(tmp_path, "mem.tsv")
    assert [(r["job_id"], r["class"], r["exit"]) for r in rows] == [("m1", "probe", "0")]
    assert 200.0 <= float(rows[0]["max_rss_mb"]) <= 400.0, rows
    assert (tmp_path / "cloud_status" / "time" / "m1.time").exists()


def test_peak_from_rusage_when_time_output_unparsable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    """A time wrapper whose output has no peak line (here a fake /usr/bin/time that writes a line without one and
    runs the command as its child): the peak comes from the rusage of wait4(), mem.tsv has it and the end line of the
    log names the source. Without a wrapper the end line names rusage too."""
    fake = tmp_path / "fake_time.sh"
    fake.write_text('#!/bin/bash\nout="$3"; shift 3\necho "Command terminated by signal 9" > "$out"\n"$@"\n')
    fake.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rpm, "time_wrapper", lambda _d: ([str(fake), "-v", "-o"], "fake time"))
    (tmp_path / "jobs.txt").write_text(f"m1\tprobe\t{_alloc(200, 0.3)}\n")
    assert rpm.main(["jobs.txt", "--parallel", "1", "--cap-min", "5"]) == 0
    out = capsys.readouterr().out
    rows = _rows(tmp_path, "mem.tsv")
    assert [(r["job_id"], r["exit"]) for r in rows] == [("m1", "0")]
    assert 200.0 <= float(rows[0]["max_rss_mb"]) <= 400.0, rows
    assert "Command terminated" in (tmp_path / "cloud_status" / "time" / "m1.time").read_text()
    end = [ln for ln in out.splitlines() if " m1 attempt 1 exit 0 " in ln]
    assert len(end) == 1 and re.search(r"peak [0-9.]+ MB \(from rusage of wait4: no peak line in the time file\)",
                                       end[0]), out
    # no wrapper at all
    monkeypatch.setattr(rpm, "time_wrapper", lambda _d: (None, "no /usr/bin/time here"))
    (tmp_path / "jobs.txt").write_text(f"m2\tprobe\t{_alloc(200, 0.3)}\n")
    assert rpm.main(["jobs.txt", "--parallel", "1", "--cap-min", "5"]) == 0
    out = capsys.readouterr().out
    assert "peaks: no /usr/bin/time here; jobs run unwrapped" in out
    assert re.search(r"m2 attempt 1 exit 0 \(\d+ s\), peak [0-9.]+ MB \(from rusage of wait4: /usr/bin/time not used\)",
                     out), out
    assert 200.0 <= float(_rows(tmp_path, "mem.tsv")[-1]["max_rss_mb"]) <= 400.0


def test_measured_peak_sources(tmp_path: Path) -> None:
    """measured_peak: the time file first; rusage when the file is missing or unparsable; None when neither."""
    args = rpm.build_parser().parse_args(["x", "--parallel", "1", "--cap-min", "1", "--mem-budget-gb", "1"])
    pool = rpm.Pool(args, [], tmp_path, tmp_path)
    tf = tmp_path / "a.time"
    pool.wrapper = ["/usr/bin/time", "-v", "-o"]
    tf.write_text(LINUX_V)
    assert pool.measured_peak(tf, 1) == (3460300 / 1024, "")
    tf.write_text("garbage\n")
    kb = 512 * 1024
    want = kb / 2**20 if sys.platform == "darwin" else kb / 1024
    assert pool.measured_peak(tf, kb) == (want, "from rusage of wait4: no peak line in the time file")
    tf.unlink()
    assert pool.measured_peak(tf, kb) == (want, "from rusage of wait4: no time file")
    assert pool.measured_peak(tf, 0) == (None, "no time file; rusage of wait4 has no peak")
    pool.wrapper = None
    assert pool.measured_peak(tf, kb)[1] == "from rusage of wait4: /usr/bin/time not used"


# ----------------------------------------------------------------------------- admission with real jobs


def test_budget_probe_and_opening(tmp_path: Path) -> None:
    """Unknown class: at most --probe-jobs at once; after a peak, parallelism opens up to the budget, never beyond."""
    jobs = [f"a{i}\tA\t{_alloc(100, 1.5)}" for i in range(8)]
    res = _pool(tmp_path, jobs, "--parallel", "8", "--cap-min", "5", "--mem-budget-gb", "0.5",
                "--default-mem-gb", "0.2", "--probe-jobs", "2")
    assert res.returncode == 0, res.stderr
    starts = _starts(res.stdout)
    assert len(starts) == 8
    assert all(s[5] <= s[6] + 1e-9 for s in starts), starts  # estimated sum within the budget at every start
    assert all(s[4] <= 2 for s in starts if s[3]), starts  # unknown class: at most two running
    known = [s for s in starts if not s[3]]
    assert known and max(s[4] for s in known) >= 3, starts  # opened up after the first peak
    est = known[0][2]
    assert max(s[4] for s in known) <= int(0.5 / est), (est, starts)
    assert "class A: estimate 0.20 ->" in res.stdout
    assert len(_rows(tmp_path, "mem.tsv")) == 8


def test_order_backfill_without_starving(tmp_path: Path) -> None:
    """With estimates from an earlier mem.tsv: small jobs behind a big one that does not fit start first; the big job
    starts once the running small jobs end, before the small jobs listed after it that had not started."""
    st = tmp_path / "cloud_status"
    st.mkdir()
    (st / "mem.tsv").write_text(rpm.MEM_HEADER + "old1\tbig\t819.2\t10\t0\nold2\tsmall\t150.0\t10\t0\n")
    jobs = ["s0\tsmall\tsleep 1", "B\tbig\tsleep 1"] + [f"s{i}\tsmall\tsleep 1" for i in range(1, 9)]
    res = _pool(tmp_path, jobs, "--parallel", "8", "--cap-min", "5", "--mem-budget-gb", "1.1")
    assert res.returncode == 0, res.stderr
    assert "class big: estimate 1.00 GB from 1 earlier measurement(s)" in res.stdout
    order = [s[0] for s in _starts(res.stdout)]
    assert sorted(order) == sorted(j.split("\t")[0] for j in jobs)
    b = order.index("B")
    assert {"s1", "s2"} <= set(order[:b]), order  # backfilled while B did not fit
    assert {"s6", "s7", "s8"} <= set(order[b + 1:]), order  # B not starved by the rest
    assert all(s[5] <= s[6] + 1e-9 for s in _starts(res.stdout))
    assert "does not fit" in res.stdout


# ----------------------------------------------------------------------------- admission logic, simulated


def _est(**peaks_gb: float) -> rpm.Estimates:
    est = rpm.Estimates(safety=1.0, default_gb=6.0)
    for cls, gb in peaks_gb.items():
        est.add(cls, gb * 1024.0, True)
    return est


def test_admission_simulated_hold() -> None:
    """Budget 10, small 2, big 8: s3, s4 overtake B; memory freed afterwards is held for B, so B starts before s5."""
    est = _est(small=2.0, big=8.0)
    adm = rpm.Admission(parallel=10, budget_gb=10.0, probe_jobs=2, low_mem_gb=0.0)
    pending = [rpm.Job(f"s{i}", "small", "") for i in range(3)] + [rpm.Job("B", "big", "")] + \
        [rpm.Job(f"s{i}", "small", "") for i in range(3, 10)]
    running: list[rpm.Job] = []
    order: list[str] = []
    finished = 0
    while pending or running:
        while True:
            job, _ = adm.choose(pending, running, est, None, finished)
            if job is None:
                break
            pending.remove(job)
            running.append(job)
            order.append(job.id)
            assert sum(est.est_gb(j.cls) for j in running) <= 10.0 + 1e-9
        running.pop(0)  # the oldest job ends
        finished += 1
    assert order[:6] == ["s0", "s1", "s2", "s3", "s4", "B"], order


def test_admission_limits() -> None:
    """Parallel limit, low MemAvailable, the probe limit and the over-budget job that starts alone."""
    est = _est(a=1.0)
    adm = rpm.Admission(parallel=2, budget_gb=4.0, probe_jobs=1, low_mem_gb=6.0)
    a = [rpm.Job(f"a{i}", "a", "") for i in range(3)]
    assert adm.choose(a, a[:2], est, None, 0) == (None, [])
    job, msgs = adm.choose(a, [], est, 5.0, 0)
    assert job is None and msgs[0][0] == "low-mem"
    assert adm.choose(a, [], est, 7.0, 0)[0] == a[0]
    u = [rpm.Job(f"u{i}", "u", "") for i in range(3)]  # unknown class, 6 GB each
    adm = rpm.Admission(parallel=8, budget_gb=20.0, probe_jobs=1, low_mem_gb=0.0)
    assert adm.choose(u[1:], u[:1], est, None, 0)[0] is None  # probe limit
    adm = rpm.Admission(parallel=8, budget_gb=4.0, probe_jobs=2, low_mem_gb=0.0)
    job, msgs = adm.choose(u, [], est, None, 0)
    assert job == u[0] and msgs[0][0] == "over-budget"


def test_estimates_failed_peaks() -> None:
    """A failed attempt raises the estimate but does not make the class known; a success does."""
    est = rpm.Estimates(safety=1.25, default_gb=1.0)
    assert est.add("c", 100.0, False) == (1.0, 1.0) and not est.is_known("c")
    assert est.add("c", 2048.0, False) == (1.0, 2.5) and not est.is_known("c")
    assert est.add("c", 512.0, True) == (2.5, 2.5) and est.is_known("c")
    assert est.add("d", None, True)[1] == 1.0 and not est.is_known("d")


# ----------------------------------------------------------------------------- run_pool.sh behaviour


def test_two_columns_status_and_env(tmp_path: Path) -> None:
    """An old two-column list runs (class 'default'); job env as run_pool.sh; status.sh counts the jobs."""
    jobs = [f"j{i}\tsleep 1; echo $OMP_NUM_THREADS $PYTHONHASHSEED [$POOL_RESUME]" for i in range(4)]
    t0 = time.monotonic()
    res = _pool(tmp_path, jobs, "--parallel", "4", "--cap-min", "5")
    assert res.returncode == 0, res.stderr
    assert time.monotonic() - t0 < 6.0
    rows = _rows(tmp_path)
    assert list(rows[0]) == ["job_id", "attempt", "event", "time", "epoch", "exit", "secs", "run_id"]
    assert sorted(r["job_id"] for r in rows if r["event"] == "start") == ["j0", "j1", "j2", "j3"]
    assert all(r["exit"] == "0" and r["attempt"] == "1" for r in rows if r["event"] == "end")
    assert {r["class"] for r in _rows(tmp_path, "mem.tsv")} == {"default"}
    st = tmp_path / "cloud_status"
    assert (st / "ALL_DONE").exists() and not (st / "HAS_FAILURES").exists() and not (st / "CAP_REACHED").exists()
    assert not (st / "pool.pid").exists() and list((st / "running").iterdir()) == []
    for name in ("pool_start", "pool_cap_sec", "pool_parallel", "pool_end", "current_jobs.txt"):
        assert (st / name).exists(), name
    assert (st / "pool_parallel").read_text().strip() == "4" and (st / "pool_cap_sec").read_text().strip() == "300"
    assert (st / "current_jobs.txt").read_text().splitlines() == jobs
    assert (tmp_path / "logs" / "pool" / "j0.out").read_text().strip() == "1 0 []"
    assert res.stdout.rstrip().splitlines()[-1].endswith("total 4 succeeded 4 failed 0 not finished 0")
    assert "jobs 4 | done 4 | failed 0 | running 0 | interrupted 0 | not started 0" in _status(tmp_path)


def test_failures_and_rerun(tmp_path: Path) -> None:
    """A failing job gives HAS_FAILURES; the rerun skips successes and passes POOL_RESUME=--resume to the failed one."""
    jobs = ["ok1\tc\ttrue", "bad\tc\techo resume=[$POOL_RESUME]; test -e fixed", "ok2\techo first=[${POOL_RESUME:-}]"]
    res = _pool(tmp_path, jobs, "--parallel", "2", "--cap-min", "5")
    assert res.returncode == 0, res.stderr
    st = tmp_path / "cloud_status"
    assert (st / "ALL_DONE").exists()
    assert "bad\texit 1\tlogs/pool/bad.out" in (st / "HAS_FAILURES").read_text()
    assert (tmp_path / "logs" / "pool" / "ok2.out").read_text().strip() == "first=[]"
    out = _status(tmp_path)
    assert "jobs 3 | done 2 | failed 1" in out and "--- failed bad (exit 1)" in out
    (tmp_path / "fixed").write_text("")
    time.sleep(1.1)  # run_id has one-second resolution; a rerun within the first run's second would reuse it
    res = _pool(tmp_path, jobs, "--parallel", "2", "--cap-min", "5")
    assert res.returncode == 0, res.stderr
    assert "3 jobs in " in res.stdout and ", 2 already succeeded (skipped), 1 to run;" in res.stdout
    rows = _rows(tmp_path)
    starts = [r["job_id"] for r in rows if r["event"] == "start"]
    assert starts.count("ok1") == 1 and starts.count("ok2") == 1 and starts.count("bad") == 2
    last_bad = [r for r in rows if r["job_id"] == "bad" and r["event"] == "end"][-1]
    assert last_bad["exit"] == "0" and last_bad["attempt"] == "2"
    assert "resume=[--resume]" in (tmp_path / "logs" / "pool" / "bad.out").read_text()
    assert (st / "ALL_DONE").exists() and not (st / "HAS_FAILURES").exists()
    hist = list((st / "history").iterdir())
    assert len(hist) == 1 and (hist[0] / "HAS_FAILURES").exists() and (hist[0] / "ALL_DONE").exists()
    assert len({r["run_id"] for r in rows}) == 2


def test_cap(tmp_path: Path) -> None:
    """After the cap no job starts: CAP_REACHED, not_started.txt, no ALL_DONE; a rerun finishes the rest.

    Load-insensitive: which jobs start before the cap depends on how fast the machine is, so the test asserts the
    rule, not the set. Cap 4 s, parallel 1, each job sleeps 2.5 s: s0 starts at once (unless the pool's setup takes
    over 3 s; pool_start is the epoch rounded down), s2 cannot start before 5 s because the sleeps can only take longer,
    so s2 and s3 are never started and s1 may or may not be.
    """
    ids = [f"s{i}" for i in range(4)]
    jobs = [f"{j}\tsleep 2.5" for j in ids]
    res = _pool(tmp_path, jobs, "--parallel", "1", "--cap-min", "0.07")  # int(0.07 * 60) = 4 s
    assert res.returncode == 0, res.stderr
    st = tmp_path / "cloud_status"
    cap_sec = int((st / "pool_cap_sec").read_text())
    pool_start = int((st / "pool_start").read_text())
    assert cap_sec == 4
    assert (st / "CAP_REACHED").exists() and not (st / "ALL_DONE").exists()
    rows = _rows(tmp_path)
    started = [r["job_id"] for r in rows if r["event"] == "start"]
    not_started = (st / "not_started.txt").read_text().split()
    # started: a non-empty prefix of the list, each once; not started: the rest, in order; together all jobs
    assert 1 <= len(started) <= 2 and started == ids[:len(started)], started
    assert not_started == ids[len(started):], (started, not_started)
    # every start before the cap (epochs are whole seconds, so <=), and no start logged after the cap line
    assert all(int(r["epoch"]) - pool_start <= cap_sec for r in rows if r["event"] == "start"), rows
    out = res.stdout.splitlines()
    cap_line = [i for i, ln in enumerate(out) if f"cap of {cap_sec} s reached" in ln]
    assert cap_line, res.stdout
    assert not [ln for ln in out[cap_line[0]:] if START_RE.search(ln)], res.stdout
    # the started jobs ran to the end; the counts agree with not_started.txt
    assert sorted(r["job_id"] for r in rows if r["event"] == "end" and r["exit"] == "0") == started
    totals = [ln for ln in out if re.search(r" total \d+ succeeded \d+ failed \d+ not finished \d+$", ln)]
    assert len(totals) == 1 and totals[0].endswith(
        f"total 4 succeeded {len(started)} failed 0 not finished {len(not_started)}"), res.stdout
    assert f"not started {len(not_started)}" in _status(tmp_path)
    # the rerun runs only the jobs that had not started, and all end
    res = _pool(tmp_path, jobs, "--parallel", "2", "--cap-min", "5")
    assert res.returncode == 0, res.stderr
    rows = _rows(tmp_path)
    assert sorted(r["job_id"] for r in rows if r["event"] == "start") == ids
    assert sorted(r["job_id"] for r in rows if r["event"] == "end" and r["exit"] == "0") == ids
    assert (st / "ALL_DONE").exists() and not (st / "CAP_REACHED").exists()
    assert res.stdout.rstrip().splitlines()[-1].endswith("total 4 succeeded 4 failed 0 not finished 0")


def test_second_pool_refused(tmp_path: Path) -> None:
    """While a pool runs, a second one (same status directory) exits 3 and starts nothing."""
    (tmp_path / "first.txt").write_text("long\tsleep 3\n")
    first = subprocess.Popen([sys.executable, str(POOL), "first.txt", "--parallel", "1", "--cap-min", "5"],
                             cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        pid_file = tmp_path / "cloud_status" / "pool.pid"
        deadline = time.monotonic() + 10
        while not (pid_file.exists() and (tmp_path / "cloud_status" / "running" / "long").exists()):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        res = _pool(tmp_path, ["other\ttrue"], "--parallel", "1", "--cap-min", "5")
        assert res.returncode == 3 and "a pool is already running" in res.stderr
    finally:
        _, err = first.communicate(timeout=30)
    assert first.returncode == 0, err
    assert "other" not in (tmp_path / "cloud_status" / "jobs.tsv").read_text()


def test_bad_input(tmp_path: Path) -> None:
    """Missing arguments, a missing list, bad numbers, duplicate ids and lines without a TAB are refused (exit 2)."""
    r = subprocess.run([sys.executable, str(POOL)], cwd=tmp_path, capture_output=True, text=True, timeout=30,
                       check=False)
    assert r.returncode == 2 and "usage" in r.stderr
    r = subprocess.run([sys.executable, str(POOL), "nope.txt", "--parallel", "1", "--cap-min", "1"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=30, check=False)
    assert r.returncode == 2 and "not found" in r.stderr
    assert _pool(tmp_path, ["a\ttrue", "a\ttrue"], "--parallel", "1", "--cap-min", "1").returncode == 2
    assert _pool(tmp_path, ["no tab here"], "--parallel", "1", "--cap-min", "1").returncode == 2
    assert _pool(tmp_path, ["a\ttrue"], "--parallel", "0", "--cap-min", "1").returncode == 2
    assert _pool(tmp_path, ["a\ttrue"], "--parallel", "1", "--cap-min", "x").returncode == 2
    assert _pool(tmp_path, ["a\ttrue"], "--parallel", "1", "--cap-min", "1", "--mem-frac", "1.5").returncode == 2
    assert not (tmp_path / "cloud_status" / "jobs.tsv").exists()
