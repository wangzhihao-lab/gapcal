"""Memory-aware job pool: cloud/run_pool.sh with admission by estimated memory, and a per-job memory record.

Same status files as cloud/run_pool.sh, so cloud/status.sh, cloud/pull.sh and outside wait loops work unchanged:
  jobs.tsv (job_id attempt event time epoch exit secs run_id), running/<id>, pool.pid, pool_start, pool_cap_sec,
  pool_parallel, current_jobs.txt, pool_end, ALL_DONE, HAS_FAILURES, CAP_REACHED, not_started.txt, history/<stamp>/.
New files: mem.tsv (job_id class max_rss_mb secs exit, one row per finished attempt), time/<id>.time (the output of
/usr/bin/time for the last attempt), pool_mem_budget_gb.

Job list: one job per line, "<id><TAB><class><TAB><command>", or "<id><TAB><command>" (class "default"); blank lines
and lines starting with # are ignored; ids and classes match [A-Za-z0-9._-]+ and ids are unique. A line with three
or more TAB-separated fields is read as id, class, command (the command may contain further TABs).
Every job runs as `/usr/bin/time -v|-l -o cloud_status/time/<id>.time bash -c <command>` from the current directory
with stdin /dev/null, OMP/OPENBLAS/MKL/VECLIB threads = 1, PYTHONHASHSEED=0, POOL_RESUME ("--resume" when the job
was started before), POOL_START, POOL_CAP_SEC, POOL_RUN_ID, STATUS_DIR, OUT_DIR; stdout and stderr are appended to
$POOL_OUT_DIR/<id>.out (default logs/pool). Without a working /usr/bin/time the command runs unwrapped and the peak
is taken from the rusage that wait4() returns for the job (same quantity: the largest RSS of the job's processes).
With /usr/bin/time, an attempt whose time file is missing or has no peak line (e.g. time itself was killed) also
gets the rusage peak; the end line of the log then says "(from rusage of wait4: <reason>)".

Admission. A pending job starts when (a) fewer than --parallel jobs run, (b) the estimated memory of the running jobs
plus its own is within the budget (--mem-budget-gb, else --mem-frac x total memory), and (c) MemAvailable (Linux,
/proc/meminfo; skipped on macOS) is at least --low-mem-gb. Estimate of a class: --safety x the largest peak measured
for it, once a job of the class has succeeded; before that the class is unknown: each job counts --default-mem-gb
(or --safety x a larger peak of a failed job of the class) and at most --probe-jobs jobs of the class run at once.
Peaks recorded in mem.tsv by earlier runs count. Order: list order; when the first job that is blocked by the budget
(the head) does not fit, later jobs that fit start; once a job has finished since the head became blocked, the
memory the head needs is held for it (later jobs start only if they fit beside it), so the head is not starved.
When nothing runs, the first pending job starts even if its estimate exceeds the budget (logged).
Cap: after --cap-min minutes no job starts; CAP_REACHED and not_started.txt are written, running jobs finish.
Rerun of the same list: jobs with a successful attempt in jobs.tsv are skipped; jobs started before get
POOL_RESUME=--resume. Markers of the previous run move to history/<stamp>/. A second pool is refused (exit 3) while
the pid in pool.pid is alive. The script never stops or releases the machine and never kills a job.

Log: this is a command-line tool whose standard output is its log (redirect it to logs/pool_<name>.out); every line is
printed with flush. One line per start, per end (with the peak), per estimate change, and per memory wait (each
reason at most once a minute); the last line is "<time> total T succeeded S failed F not finished U".
"GB" and "MB" are GiB and MiB throughout.

Run (from the project root; ~/gapcal on the cloud machine):
    nohup python3 cloud/run_pool_mem.py cloud_status/jobs_x.txt --parallel $(nproc) --cap-min 300 \
        > logs/pool_x.out 2>&1 < /dev/null &
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ID_RE = re.compile(r"[A-Za-z0-9._-]+")
CAP_RE = re.compile(r"[0-9]*\.?[0-9]+")
MIB = 1024**2
GIB = 1024**3
TICK_SEC = 0.25
BLOCK_LOG_SEC = 60.0
EPS_GB = 1e-9
TIME_BIN = "/usr/bin/time"
MARKERS = ("CAP_REACHED", "ALL_DONE", "HAS_FAILURES", "not_started.txt", "pool_end")
JOBS_HEADER = "job_id\tattempt\tevent\ttime\tepoch\texit\tsecs\trun_id\n"
MEM_HEADER = "job_id\tclass\tmax_rss_mb\tsecs\texit\n"
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "VECLIB_MAXIMUM_THREADS": "1", "PYTHONHASHSEED": "0"}


class ListError(ValueError):
    """The job list is malformed (bad line or duplicate id)."""


@dataclass(frozen=True)
class Job:
    """One line of the job list."""

    id: str
    cls: str
    cmd: str


def log(msg: str) -> None:
    """Print one log line to standard output (the pool's log) and flush it."""
    print(msg, flush=True)


def iso_now() -> str:
    """Local time as run_pool.sh writes it: 2026-11-11T10:00:00+0800."""
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def hms_now() -> str:
    """Local time of day, HH:MM:SS."""
    return time.strftime("%H:%M:%S")


def filtered_lines(text: str) -> list[str]:
    """Lines of the list without blank lines and lines starting with # (as run_pool.sh's grep -v)."""
    return [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def parse_list(lines: list[str]) -> list[Job]:
    """Parse the filtered job-list lines.

    Args:
        lines: lines from filtered_lines().

    Returns:
        The jobs in list order.

    Raises:
        ListError: a line without id and command, a bad id or class, or duplicate ids.
    """
    jobs: list[Job] = []
    bad: list[str] = []
    for n, line in enumerate(lines, 1):
        parts = line.split("\t")
        if len(parts) == 2:
            jid, cls, cmd = parts[0], "default", parts[1]
        elif len(parts) >= 3:
            jid, cls, cmd = parts[0], parts[1], "\t".join(parts[2:])
        else:
            bad.append(str(n))
            continue
        if not ID_RE.fullmatch(jid) or not ID_RE.fullmatch(cls) or cmd == "":
            bad.append(str(n))
            continue
        jobs.append(Job(jid, cls, cmd))
    if bad:
        raise ListError("malformed job lines (no id<TAB>[class<TAB>]command): " + " ".join(bad[:5]))
    dup = sorted(k for k, v in Counter(j.id for j in jobs).items() if v > 1)
    if dup:
        raise ListError("duplicate job ids: " + " ".join(dup[:5]))
    return jobs


def parse_time_output(text: str) -> float | None:
    """Peak resident set size in MB from the output of /usr/bin/time.

    Args:
        text: output of GNU time -v ("Maximum resident set size (kbytes): N") or BSD/macOS time -l
            ("N  maximum resident set size", in bytes).

    Returns:
        The peak in MB, or None when the text has no such line.
    """
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    if m:
        return int(m.group(1)) / 1024.0
    m = re.search(r"^\s*(\d+)\s+maximum resident set size\s*$", text, re.MULTILINE)
    if m:
        return int(m.group(1)) / MIB
    return None


def rusage_peak_mb(maxrss: int) -> float:
    """Convert ru_maxrss to MB: kilobytes on Linux, bytes on macOS."""
    return maxrss / MIB if sys.platform == "darwin" else maxrss / 1024.0


def time_wrapper(probe_dir: Path) -> tuple[list[str] | None, str]:
    """Find a working /usr/bin/time and its flag for this system.

    Args:
        probe_dir: directory for a probe output file (removed afterwards).

    Returns:
        (argv prefix without the output file, e.g. ["/usr/bin/time", "-v", "-o"], or None; a note for the log).
    """
    flag = {"Linux": "-v", "Darwin": "-l"}.get(platform.system())
    if flag is None:
        return None, f"no /usr/bin/time flag known for {platform.system()}"
    if not os.access(TIME_BIN, os.X_OK):
        return None, f"{TIME_BIN} not found"
    probe = probe_dir / ".probe.time"
    try:
        res = subprocess.run([TIME_BIN, flag, "-o", str(probe), "bash", "-c", "true"], capture_output=True,
                             timeout=30, check=False)
        text = probe.read_text(errors="replace") if probe.exists() else ""
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"{TIME_BIN} {flag} failed to run ({exc})"
    finally:
        probe.unlink(missing_ok=True)
    if res.returncode != 0 or parse_time_output(text) is None:
        return None, f"{TIME_BIN} {flag} -o gave exit {res.returncode} and no peak line"
    return [TIME_BIN, flag, "-o"], f"{TIME_BIN} {flag}"


def total_mem_gb() -> float:
    """Physical memory of the machine in GB."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / GIB


def mem_available_gb() -> float | None:
    """MemAvailable from /proc/meminfo in GB; None where there is no /proc/meminfo (macOS)."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def pid_alive(pid_file: Path) -> int | None:
    """The pid in pid_file if that process exists (as `kill -0`), else None."""
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        return pid
    except OSError:
        return None
    return pid


@dataclass
class Estimates:
    """Memory estimate per class, from measured peaks.

    A class is known once a job of it has succeeded with a measured peak; its estimate is safety x the largest peak
    measured for it (failed attempts included). An unknown class counts default_gb per job, or safety x the largest
    peak of its failed attempts when that is larger.
    """

    safety: float
    default_gb: float
    peak_mb: dict[str, float] = field(default_factory=dict)
    known: set[str] = field(default_factory=set)

    def is_known(self, cls: str) -> bool:
        """Whether a job of the class has succeeded with a measured peak."""
        return cls in self.known

    def est_gb(self, cls: str) -> float:
        """Estimated memory of one job of the class in GB."""
        measured = self.safety * self.peak_mb.get(cls, 0.0) / 1024.0
        return measured if cls in self.known else max(self.default_gb, measured)

    def add(self, cls: str, peak_mb: float | None, ok: bool) -> tuple[float, float]:
        """Record one measured attempt.

        Args:
            cls: class of the job.
            peak_mb: measured peak in MB, or None when nothing was measured.
            ok: whether the attempt succeeded (exit 0).

        Returns:
            (estimate before, estimate after) in GB.
        """
        before = self.est_gb(cls)
        if peak_mb is not None:
            self.peak_mb[cls] = max(self.peak_mb.get(cls, 0.0), peak_mb)
            if ok:
                self.known.add(cls)
        return before, self.est_gb(cls)


@dataclass
class Admission:
    """Which pending job may start now (pure logic; the pool calls choose() until it returns no job)."""

    parallel: int
    budget_gb: float
    probe_jobs: int
    low_mem_gb: float
    head_id: str | None = None
    head_mark: int = 0

    def choose(self, pending: list[Job], running: list[Job], est: Estimates, mem_avail_gb: float | None,
               finished: int) -> tuple[Job | None, list[tuple[str, str]]]:
        """Pick the job to start next.

        Args:
            pending: jobs not started yet, in list order.
            running: jobs running now.
            est: class estimates.
            mem_avail_gb: MemAvailable in GB, or None where it is not checked.
            finished: number of attempts finished so far in this run (for the head's memory hold).

        Returns:
            (the job to start or None, wait messages as (reason, text)).
        """
        if len(running) >= self.parallel or not pending:
            return None, []
        if mem_avail_gb is not None and mem_avail_gb < self.low_mem_gb:
            text = (f"waiting: MemAvailable {mem_avail_gb:.1f} GB < --low-mem-gb {self.low_mem_gb:g}; "
                    "no job is started")
            return None, [("low-mem", text)]
        msgs: list[tuple[str, str]] = []
        if not running:
            job = pending[0]
            if est.est_gb(job.cls) > self.budget_gb + EPS_GB:
                text = (f"{job.id}: estimate {est.est_gb(job.cls):.2f} GB exceeds the budget "
                        f"{self.budget_gb:.2f} GB; started alone because nothing runs")
                msgs.append(("over-budget", text))
            self.head_id = None
            return job, msgs
        used = sum(est.est_gb(j.cls) for j in running)
        per_class = Counter(j.cls for j in running)
        head: Job | None = None
        hold = 0.0
        for job in pending:
            need = est.est_gb(job.cls)
            if not est.is_known(job.cls) and per_class[job.cls] >= self.probe_jobs:
                continue
            if head is None:
                if used + need <= self.budget_gb + EPS_GB:
                    return job, msgs
                head = job
                if self.head_id != job.id:
                    self.head_id, self.head_mark = job.id, finished
                holding = finished > self.head_mark
                hold = need if holding else 0.0
                msgs.append(("budget", f"waiting: {job.id} (class {job.cls}, est {need:.2f} GB) does not fit: "
                                       f"running est {used:.2f} + {need:.2f} > budget {self.budget_gb:.2f} GB"
                                       + ("; freed memory is held for it" if holding else
                                          "; later jobs that fit may start")))
                continue
            if used + need + hold <= self.budget_gb + EPS_GB:
                return job, msgs
        if head is None:
            self.head_id = None
        return None, msgs


@dataclass
class Running:
    """A started attempt."""

    job: Job
    attempt: int
    proc: subprocess.Popen[bytes]
    t0: int
    time_file: Path


class Pool:
    """One run of the pool over a job list (state files under status_dir)."""

    def __init__(self, args: argparse.Namespace, jobs: list[Job], status_dir: Path, out_dir: Path) -> None:
        self.args = args
        self.jobs = jobs
        self.st = status_dir
        self.out = out_dir
        self.run_id = time.strftime("%Y%m%d_%H%M%S")
        self.cap_sec = int(float(args.cap_min) * 60)
        self.budget_gb = args.mem_budget_gb if args.mem_budget_gb is not None else args.mem_frac * total_mem_gb()
        self.est = Estimates(args.safety, args.default_mem_gb)
        self.adm = Admission(args.parallel, self.budget_gb, args.probe_jobs, args.low_mem_gb)
        self.starts: Counter[str] = Counter()
        self.running: list[Running] = []
        self.finished = 0
        self.last_block: dict[str, float] = {}
        self.wrapper: list[str] | None = None
        self.start_epoch = 0
        self.env: dict[str, str] = {}

    # ------------------------------------------------------------------ records

    def record(self, jid: str, attempt: int, event: str, rc: str, secs: str) -> None:
        """Append one row to jobs.tsv (format of run_pool.sh)."""
        with (self.st / "jobs.tsv").open("a") as fh:
            fh.write(f"{jid}\t{attempt}\t{event}\t{iso_now()}\t{int(time.time())}\t{rc}\t{secs}\t{self.run_id}\n")

    def record_mem(self, job: Job, peak_mb: float | None, secs: int, rc: int) -> None:
        """Append one row to mem.tsv."""
        peak = "" if peak_mb is None else f"{peak_mb:.1f}"
        with (self.st / "mem.tsv").open("a") as fh:
            fh.write(f"{job.id}\t{job.cls}\t{peak}\t{secs}\t{rc}\n")

    def seed_estimates(self) -> None:
        """Feed the peaks of earlier runs (mem.tsv) for the classes of this list into the estimates."""
        classes = {j.cls for j in self.jobs}
        n: Counter[str] = Counter()
        for line in (self.st / "mem.tsv").read_text().splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 5 or parts[1] not in classes or parts[2] == "":
                continue
            try:
                peak = float(parts[2])
            except ValueError:
                continue
            self.est.add(parts[1], peak, parts[4] == "0")
            n[parts[1]] += 1
        for cls in sorted(n):
            state = "known" if self.est.is_known(cls) else "unknown (failed attempts only)"
            log(f"{hms_now()} class {cls}: estimate {self.est.est_gb(cls):.2f} GB from {n[cls]} earlier "
                f"measurement(s) in mem.tsv, {state}")

    # ------------------------------------------------------------------ start and reap

    def start(self, job: Job) -> None:
        """Start one attempt of the job (as run_pool.sh's worker does)."""
        previous = self.starts[job.id]
        attempt = previous + 1
        self.starts[job.id] = attempt
        resume = "--resume" if previous > 0 else ""
        (self.st / "running" / job.id).touch()
        self.record(job.id, attempt, "start", "-", "-")
        t0 = int(time.time())
        time_file = self.st / "time" / f"{job.id}.time"
        time_file.unlink(missing_ok=True)
        argv = ["bash", "-c", job.cmd]
        if self.wrapper is not None:
            argv = [*self.wrapper, str(time_file), *argv]
        used = sum(self.est.est_gb(r.job.cls) for r in self.running)
        need = self.est.est_gb(job.cls)
        env = {**self.env, "POOL_RESUME": resume}
        with (self.out / f"{job.id}.out").open("ab") as out:
            try:
                proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                        env=env)
            except OSError as exc:
                out.write(f"run_pool_mem: could not start: {exc}\n".encode())
                self.record(job.id, attempt, "end", "127", "0")
                (self.st / "running" / job.id).unlink(missing_ok=True)
                self.finished += 1
                log(f"{hms_now()} {job.id} attempt {attempt} exit 127 (0 s); could not start: {exc}")
                return
        self.running.append(Running(job, attempt, proc, t0, time_file))
        known = "" if self.est.is_known(job.cls) else ", unknown class"
        log(f"{hms_now()} start {job.id} class {job.cls} attempt {attempt} est {need:.2f} GB{known}; "
            f"running {len(self.running)} est {used + need:.2f} of budget {self.budget_gb:.2f} GB")

    def reap(self) -> None:
        """Record every attempt that has ended: jobs.tsv, mem.tsv, running/, estimates."""
        still: list[Running] = []
        for r in self.running:
            pid, status, ru = os.wait4(r.proc.pid, os.WNOHANG)
            if pid == 0:
                still.append(r)
                continue
            rc = os.waitstatus_to_exitcode(status)
            if rc < 0:
                rc = 128 - rc  # killed by a signal: report it as bash does (137 for SIGKILL)
            r.proc.returncode = rc
            secs = int(time.time()) - r.t0
            self.record(r.job.id, r.attempt, "end", str(rc), str(secs))
            (self.st / "running" / r.job.id).unlink(missing_ok=True)
            peak, why = self.measured_peak(r.time_file, ru.ru_maxrss)
            self.record_mem(r.job, peak, secs, rc)
            self.finished += 1
            peak_txt = "peak not measured" if peak is None else f"peak {peak:.1f} MB"
            if why:
                peak_txt += f" ({why})"
            log(f"{hms_now()} {r.job.id} attempt {r.attempt} exit {rc} ({secs} s), {peak_txt}")
            before, after = self.est.add(r.job.cls, peak, rc == 0)
            if abs(after - before) > 0.005:
                log(f"{hms_now()} class {r.job.cls}: estimate {before:.2f} -> {after:.2f} GB "
                    f"({self.args.safety:g} x largest peak {self.est.peak_mb[r.job.cls]:.1f} MB"
                    f"{'' if self.est.is_known(r.job.cls) else ', still unknown: no success yet'})")
        self.running = still

    def measured_peak(self, time_file: Path, ru_maxrss: int) -> tuple[float | None, str]:
        """Peak of one finished attempt: the /usr/bin/time file, else the rusage that wait4() returned.

        Args:
            time_file: the attempt's /usr/bin/time output file.
            ru_maxrss: ru_maxrss of the rusage from wait4() for the job's process (0 when not reported).

        Returns:
            (peak in MB or None, note for the log: empty when the peak comes from the time file, else where it came
            from and why the time file was not used).
        """
        reason = "/usr/bin/time not used"
        if self.wrapper is not None:
            if not time_file.exists():
                reason = "no time file"
            else:
                peak = parse_time_output(time_file.read_text(errors="replace"))
                if peak is not None:
                    return peak, ""
                reason = "no peak line in the time file"
        if ru_maxrss > 0:
            return rusage_peak_mb(ru_maxrss), f"from rusage of wait4: {reason}"
        return None, f"{reason}; rusage of wait4 has no peak"

    def log_block(self, msgs: list[tuple[str, str]]) -> None:
        """Log wait messages, each reason at most once every BLOCK_LOG_SEC seconds."""
        now = time.monotonic()
        for reason, text in msgs:
            if now - self.last_block.get(reason, -1e9) >= BLOCK_LOG_SEC or reason == "over-budget":
                self.last_block[reason] = now
                log(f"{hms_now()} {text}")

    # ------------------------------------------------------------------ the run

    def prepare(self, list_path: Path, lines: list[str]) -> list[Job]:
        """Status files before the first start (as run_pool.sh); returns the jobs still to run."""
        stamp_dir = self.st / "history" / self.run_id
        for name in MARKERS:
            if (self.st / name).exists():
                stamp_dir.mkdir(parents=True, exist_ok=True)
                (self.st / name).rename(stamp_dir / name)
        for f in (self.st / "running").iterdir():
            f.unlink()
        (self.st / "time").mkdir(exist_ok=True)
        if not (self.st / "jobs.tsv").exists():
            (self.st / "jobs.tsv").write_text(JOBS_HEADER)
        if not (self.st / "mem.tsv").exists():
            (self.st / "mem.tsv").write_text(MEM_HEADER)
        (self.st / "current_jobs.txt").write_text("".join(ln + "\n" for ln in lines))
        ok: set[str] = set()
        for row in (self.st / "jobs.tsv").read_text().splitlines()[1:]:
            parts = row.split("\t")
            if len(parts) >= 6:
                if parts[2] == "start":
                    self.starts[parts[0]] += 1
                elif parts[2] == "end" and parts[5] == "0":
                    ok.add(parts[0])
        pending = [j for j in self.jobs if j.id not in ok]
        self.start_epoch = int(time.time())
        (self.st / "pool_start").write_text(f"{self.start_epoch}\n")
        (self.st / "pool_cap_sec").write_text(f"{self.cap_sec}\n")
        (self.st / "pool_parallel").write_text(f"{self.args.parallel}\n")
        (self.st / "pool_mem_budget_gb").write_text(f"{self.budget_gb:.2f}\n")
        self.env = {**os.environ, **THREAD_ENV, "POOL_START": str(self.start_epoch), "POOL_CAP_SEC": str(self.cap_sec),
                    "POOL_RUN_ID": self.run_id, "STATUS_DIR": str(self.st), "OUT_DIR": str(self.out)}
        self.wrapper, note = time_wrapper(self.st / "time")
        log(f"{iso_now()} pool {self.run_id}: {len(self.jobs)} jobs in {list_path}, {len(self.jobs) - len(pending)} "
            f"already succeeded (skipped), {len(pending)} to run; parallel {self.args.parallel}; cap "
            f"{self.args.cap_min} min ({self.cap_sec} s); pid {os.getpid()}")
        src = "--mem-budget-gb" if self.args.mem_budget_gb is not None else \
            f"--mem-frac {self.args.mem_frac:g} x total {total_mem_gb():.1f} GB"
        avail = mem_available_gb()
        log(f"{iso_now()} memory budget {self.budget_gb:.2f} GB ({src}); unknown class {self.args.default_mem_gb:g} GB "
            f"per job, at most {self.args.probe_jobs} at once; safety {self.args.safety:g}; low-mem stop "
            + (f"{self.args.low_mem_gb:g} GB (MemAvailable now {avail:.1f} GB)" if avail is not None
               else "not checked (no /proc/meminfo)"))
        if self.wrapper is None:
            log(f"{iso_now()} peaks: {note}; jobs run unwrapped and the peak comes from the rusage of wait4()")
        else:
            log(f"{iso_now()} peaks: {note}, output in {self.st / 'time'}/<id>.time")
        self.seed_estimates()
        return pending

    def loop(self, pending: list[Job]) -> None:
        """Start jobs under the admission rule until all have ended or the cap stops new starts."""
        while pending or self.running:
            self.reap()
            if pending and time.time() - self.start_epoch >= self.cap_sec:
                if not (self.st / "CAP_REACHED").exists():
                    (self.st / "CAP_REACHED").write_text(
                        f"cap of {self.cap_sec} s reached at {iso_now()}; no new job is started\n")
                with (self.st / "not_started.txt").open("a") as fh:
                    fh.write("".join(j.id + "\n" for j in pending))
                log(f"{hms_now()} cap of {self.cap_sec} s reached: {len(pending)} jobs not started, "
                    f"{len(self.running)} running jobs finish")
                pending = []
            while pending:
                job, msgs = self.adm.choose(pending, [r.job for r in self.running], self.est, mem_available_gb(),
                                            self.finished)
                self.log_block(msgs)
                if job is None:
                    break
                pending.remove(job)
                self.start(job)
            if pending or self.running:
                time.sleep(TICK_SEC)

    def summary(self) -> None:
        """pool_end, ALL_DONE, HAS_FAILURES over the whole list (this run and earlier runs), as run_pool.sh."""
        last: dict[str, str] = {}
        ok: set[str] = set()
        for row in (self.st / "jobs.tsv").read_text().splitlines()[1:]:
            parts = row.split("\t")
            if len(parts) < 6:
                continue
            if parts[2] == "end":
                last[parts[0]] = parts[5]
                if parts[5] == "0":
                    ok.add(parts[0])
            elif parts[2] == "start":
                last[parts[0]] = "start"
        n_ok = n_fail = n_open = 0
        fail_lines: list[str] = []
        for j in self.jobs:
            if j.id in ok:
                n_ok += 1
            elif j.id in last and last[j.id] != "start":
                n_fail += 1
                fail_lines.append(f"{j.id}\texit {last[j.id]}\t{self.out}/{j.id}.out")
            else:
                n_open += 1
        now = iso_now()
        total = len(self.jobs)
        if n_fail > 0:
            (self.st / "HAS_FAILURES").write_text(
                f"{now}: {n_fail} of {total} jobs failed on their last attempt (id, exit code, log):\n"
                + "".join(ln + "\n" for ln in fail_lines))
        if n_open == 0:
            (self.st / "ALL_DONE").write_text(f"{now}: all {total} jobs finished: {n_ok} succeeded, {n_fail} failed\n")
        end_line = f"{now} total {total} succeeded {n_ok} failed {n_fail} not finished {n_open}"
        (self.st / "pool_end").write_text(end_line + "\n")
        log(end_line)
        if (self.st / "CAP_REACHED").exists():
            log((self.st / "CAP_REACHED").read_text().rstrip("\n"))


def build_parser() -> argparse.ArgumentParser:
    """Command-line arguments."""
    p = argparse.ArgumentParser(prog="python3 cloud/run_pool_mem.py",
                                description="Memory-aware job pool (status files as cloud/run_pool.sh). Run from "
                                            "the project root; env POOL_STATUS_DIR (cloud_status), POOL_OUT_DIR "
                                            "(logs/pool).")
    p.add_argument("jobs", help="job list: <id><TAB>[<class><TAB>]<command> per line")
    p.add_argument("--parallel", type=int, required=True, help="most jobs at once")
    p.add_argument("--cap-min", required=True, help="no job starts after this many minutes")
    p.add_argument("--mem-frac", type=float, default=0.85, help="budget = this x total memory (default 0.85)")
    p.add_argument("--mem-budget-gb", type=float, default=None, help="budget in GB (overrides --mem-frac)")
    p.add_argument("--default-mem-gb", type=float, default=6.0, help="estimate of a job of an unknown class")
    p.add_argument("--probe-jobs", type=int, default=2, help="most running jobs of one unknown class")
    p.add_argument("--safety", type=float, default=1.25, help="estimate = this x largest measured peak")
    p.add_argument("--low-mem-gb", type=float, default=6.0, help="no start while MemAvailable is lower (Linux)")
    return p


def check_args(args: argparse.Namespace) -> str | None:
    """Return an error message for out-of-range arguments, else None."""
    if args.parallel < 1:
        return "parallel must be >= 1"
    if not CAP_RE.fullmatch(args.cap_min) or int(float(args.cap_min) * 60) < 1:
        return "cap minutes must be a positive number"
    if not 0.0 < args.mem_frac <= 1.0:
        return "--mem-frac must be in (0, 1]"
    if args.mem_budget_gb is not None and args.mem_budget_gb <= 0:
        return "--mem-budget-gb must be positive"
    if args.default_mem_gb <= 0 or args.safety <= 0 or args.low_mem_gb < 0 or args.probe_jobs < 1:
        return "--default-mem-gb and --safety must be positive, --low-mem-gb >= 0, --probe-jobs >= 1"
    return None


def main(argv: list[str] | None = None) -> int:
    """Run the pool.

    Args:
        argv: command-line arguments (default sys.argv[1:]).

    Returns:
        0 when the pool ran; 2 for bad arguments or a malformed list; 3 when another pool is running.
    """
    args = build_parser().parse_args(argv)
    err = check_args(args)
    if err:
        print(err, file=sys.stderr)
        return 2
    list_path = Path(args.jobs)
    if not list_path.is_file():
        print(f"job list {list_path} not found", file=sys.stderr)
        return 2
    status_dir = Path(os.environ.get("POOL_STATUS_DIR", "cloud_status"))
    out_dir = Path(os.environ.get("POOL_OUT_DIR", "logs/pool"))
    (status_dir / "running").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = filtered_lines(list_path.read_text())
    try:
        jobs = parse_list(lines)
    except ListError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    other = pid_alive(status_dir / "pool.pid")
    if other is not None:
        print(f"a pool is already running (pid {other}); not starting another", file=sys.stderr)
        return 3
    (status_dir / "pool.pid").write_text(f"{os.getpid()}\n")
    pool = Pool(args, jobs, status_dir, out_dir)
    pending = pool.prepare(list_path, lines)
    pool.loop(pending)
    pool.summary()
    (status_dir / "pool.pid").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
