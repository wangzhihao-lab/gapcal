"""E12: the cheap and heavy opponents of E7 on the frozen splits, on all seven datasets (plan/E12_design.md 2.1-2.2).

Two thin entry points over the existing drivers; no existing file is changed.

  * cheap: e12_splits.install(--splits-dir), uk_e6.register() (the three E6 datasets), then uk_e7.main(argv). Same
    methods, parameters, seeds and outputs as code/uk_e7.py / code/uk_e6.py; only T, O and Gamma come from the files.
  * heavy: e12_splits.install(--splits-dir), uk_e6.register(), then in uk_e7_heavy of this process only:
    the E6 datasets are added to DATASETS; GROUP_CAPS of snap, condconf, jx and jx_dist become the planned
    deployments of every dataset (E12_DEPLOYS), sw_pool and fx those of aqi36 and aqi437; HeavyConfig is replaced by
    functools.partial(HeavyConfig, jx_n_test_times=2000), so LSCP-JX (and its paired scp_a_jxsub, ours_m_jxsub)
    uses every test time. Then uk_e7_heavy.main() runs with sys.argv set to the remaining arguments. Without
    --deploy-end, --deploy-end 300 is passed (every group then stops at its cap; uk_e7_heavy's own default is 100).

Both write e12_splits.json into --out-dir (at the first output write and again at the end; with --resume a second
file e12_splits.resume_<time>.json): the splits directory, the sha256 of each of its files and of their list,
sha256 of this file, of e12_splits.py and of the code files the drivers import, and what was changed in the driver
modules. uk_e7's / uk_e7_heavy's config.json is left as the drivers write it. A --resume run refuses an --out-dir
whose e12_splits.json names a different splits list.

Test-only: heavy --jx-n-test-times N (hidden) sets LSCP-JX's test times to N (500 = the E7 setting, used to check
that heavy reproduces uk_e7_heavy.py).

Run (from the project root; one process, BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e12_opponents.py cheap --splits-dir splits/cloud_c9i_20261111 --data-dir data \
    --out-dir runs/_e12_opp_dryrun_$STAMP/cheap --log-file runs/_e12_opp_dryrun_$STAMP/cheap.log \
    --datasets aqi36 --schemes cluster --deploy-start 37 --deploy-end 38
    (heavy: same environment, `code/e12_opponents.py heavy --splits-dir ... --data-dir data --out-dir ...
    --log-file ... --datasets aurn_pm25 --schemes cluster --deploy-start 30 --deploy-end 31
    --method-set snap condconf jx jx_dist`)
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import json
import logging
import os
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e12_splits
import uk_e6
import uk_e7
import uk_e7_heavy

__all__ = ["E12_DEPLOYS", "JX_N_TEST_TIMES", "configure_heavy", "heavy_caps", "main", "run_cheap", "run_heavy",
           "splits_summary"]

logger = logging.getLogger(__name__)

# Planned deployments per scheme (plan/E12_design.md 1: report set aqi36 30-299, aqi437 30-199, ...).
E12_DEPLOYS: dict[str, int] = {"aqi36": 300, "aqi437": 200, "metr_la": 150, "pems_bay": 150, "aurn_pm25": 150,
                               "nrel_al": 150, "aqs_pm25": 50}
E6_DATASETS = tuple(uk_e6.E6_TRAIN_FRAC)
OPEN_ALL = ("snap", "condconf", "jx", "jx_dist")  # opened on all seven datasets
OPEN_AQI = ("sw_pool", "fx")  # opened on the AQI networks only (as in E7)
AQI = ("aqi36", "aqi437")
JX_N_TEST_TIMES = 2000
HEAVY_DEPLOY_END_DEFAULT = max(E12_DEPLOYS.values())
INFO_NAME = "e12_splits.json"
# Code the drivers import (sha256 recorded next to this file's and e12_splits.py's).
DRIVER_CODE = ("uk_e6.py", "uk_e7.py", "uk_e7_heavy.py", "e7_common.py", "e7_ours.py", "e7_opponents.py",
               "uk_core.py", "uk_gate1.py", "e10_local.py")


# ----------------------------------------------------------------------------- argument helpers


def _pop_option(argv: list[str], name: str) -> tuple[str | None, list[str]]:
    """Remove `name value` or `name=value` from argv.

    Args:
        argv: Arguments.
        name: Option name (e.g. "--splits-dir").

    Returns:
        (value or None, remaining arguments).

    Raises:
        ValueError: If the option is given twice or has no value.
    """
    value: str | None = None
    rest: list[str] = []
    k = 0
    while k < len(argv):
        a = argv[k]
        if a == name or a.startswith(name + "="):
            if value is not None:
                raise ValueError(f"{name} given twice")
            if a == name:
                if k + 1 >= len(argv) or argv[k + 1].startswith("--"):
                    raise ValueError(f"{name} needs a value")
                value, k = argv[k + 1], k + 2
            else:
                value, k = a.split("=", 1)[1], k + 1
            continue
        rest.append(a)
        k += 1
    return value, rest


def _get_option(argv: list[str], name: str) -> str | None:
    """Value of `name value` / `name=value` in argv (last occurrence), without removing it."""
    out = None
    for k, a in enumerate(argv):
        if a == name and k + 1 < len(argv):
            out = argv[k + 1]
        elif a.startswith(name + "="):
            out = a.split("=", 1)[1]
    return out


# ----------------------------------------------------------------------------- provenance


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def splits_summary(splits_dir: Path) -> dict[str, Any]:
    """sha256 of every regular file (not hidden) at the top of the splits directory, and of their list.

    The list digest is the sha256 of the lines "<name>\\t<sha256>\\n" in name order.

    Args:
        splits_dir: Splits directory.

    Returns:
        {"splits_dir", "n_files", "files_sha256": {name: sha256}, "list_sha256"}.
    """
    root = Path(splits_dir).resolve()
    files = {p.name: _sha256(p) for p in sorted(root.iterdir()) if p.is_file() and not p.name.startswith(".")}
    listing = "".join(f"{n}\t{h}\n" for n, h in files.items())
    return {"splits_dir": str(root), "n_files": len(files), "files_sha256": files,
            "list_sha256": hashlib.sha256(listing.encode()).hexdigest()}


def _info(cmd: str, argv: list[str], splits_dir: Path, changes: dict[str, Any]) -> dict[str, Any]:
    """Content of e12_splits.json."""
    code = {"e12_opponents.py": _sha256(Path(__file__).resolve()),
            "e12_splits.py": _sha256(_CODE_DIR / "e12_splits.py"),
            **{f: _sha256(_CODE_DIR / f) for f in DRIVER_CODE if (_CODE_DIR / f).exists()}}
    return {"subcommand": cmd, "argv": [sys.executable, "-I", str(Path(__file__).resolve()), *argv],
            "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "platform": platform.platform(), "machine": platform.machine(), "pid": os.getpid(),
            **splits_summary(splits_dir), "code_sha256": code, "driver_changes": changes}


class _InfoWriter:
    """Writes e12_splits.json into the output directory once it exists (first output write, and at the end)."""

    def __init__(self, out_dir: Path, info: dict[str, Any], resume: bool) -> None:
        self.out_dir, self.info, self.resume = out_dir, info, resume
        self.path: Path | None = None

    def check_resume(self) -> None:
        """Refuse to resume into an output directory made with a different splits list.

        Raises:
            RuntimeError: If out_dir/e12_splits.json names another list_sha256.
        """
        old = self.out_dir / INFO_NAME
        if not old.exists():
            return
        prev = json.loads(old.read_text())
        if prev.get("list_sha256") != self.info["list_sha256"]:
            raise RuntimeError(f"{old} was written with splits list {prev.get('list_sha256')} "
                               f"({prev.get('splits_dir')}); this run uses {self.info['list_sha256']}")

    def write(self) -> None:
        """Write (or rewrite) this run's file; a resumed run into a directory that has one gets its own name."""
        if not self.out_dir.is_dir():
            return
        if self.path is None:
            self.path = self.out_dir / INFO_NAME
            if self.path.exists():
                self.path = self.out_dir / f"e12_splits.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.info, indent=1, default=str))
        os.replace(tmp, self.path)

    def hook(self, module: ModuleType) -> None:
        """Wrap module.write_outputs so that the file is written before the first output write."""
        orig: Callable[..., None] = module.write_outputs

        @functools.wraps(orig)
        def wrapped(*args: Any, **kwargs: Any) -> None:
            if self.path is None:
                self.write()
            orig(*args, **kwargs)

        module.write_outputs = wrapped


def _start(cmd: str, argv: list[str], changes: dict[str, Any], splits_dir: str | None) -> _InfoWriter:
    """Common start: check the arguments, install the splits, prepare the e12_splits.json writer."""
    if splits_dir is None:
        raise SystemExit(f"e12_opponents.py {cmd}: --splits-dir is required")
    out_dir = _get_option(argv, "--out-dir")
    if out_dir is None:
        raise SystemExit(f"e12_opponents.py {cmd}: --out-dir is required")
    writer = _InfoWriter(Path(out_dir), _info(cmd, argv, Path(splits_dir), changes), "--resume" in argv)
    if writer.resume:
        writer.check_resume()
    e12_splits.install(splits_dir)
    return writer


# ----------------------------------------------------------------------------- cheap


def run_cheap(argv: list[str]) -> None:
    """The cheap opponents (uk_e7) on the frozen splits; E6 datasets registered.

    Args:
        argv: --splits-dir plus the arguments of code/uk_e7.py.
    """
    splits_dir, rest = _pop_option(argv, "--splits-dir")
    writer = _start("cheap", argv, {"uk_e6.register": True}, splits_dir)
    uk_e6.register()
    writer.hook(uk_e7)
    uk_e7.main(rest)
    writer.write()
    logger.info("e12: %s written (splits list %s)", writer.path, writer.info["list_sha256"])


# ----------------------------------------------------------------------------- heavy


def heavy_caps() -> dict[str, dict[str, int]]:
    """GROUP_CAPS of the E12 heavy run (groups not opened keep their E7 caps)."""
    caps = {g: dict(c) for g, c in uk_e7_heavy.GROUP_CAPS.items()}
    for g in OPEN_ALL:
        caps[g] = dict(E12_DEPLOYS)
    for g in OPEN_AQI:
        caps[g] = {d: E12_DEPLOYS[d] for d in AQI}
    return caps


def configure_heavy(jx_n_test_times: int = JX_N_TEST_TIMES) -> dict[str, Any]:
    """Change uk_e7_heavy of this process: datasets, group caps, LSCP-JX test times (call once, before main).

    Args:
        jx_n_test_times: HeavyConfig.jx_n_test_times of the run.

    Returns:
        The changes (for e12_splits.json).

    Raises:
        RuntimeError: If uk_e7_heavy already has the E6 datasets.
        TypeError: If uk_e7_heavy.HeavyConfig was already replaced.
    """
    if any(d in uk_e7_heavy.DATASETS for d in E6_DATASETS):
        raise RuntimeError("uk_e7_heavy already has the E6 datasets")
    caps_e7 = {g: dict(c) for g, c in uk_e7_heavy.GROUP_CAPS.items()}
    caps = heavy_caps()
    uk_e7_heavy.DATASETS = (*uk_e7_heavy.DATASETS, *E6_DATASETS)
    for g, c in caps.items():  # in place: active_groups and the config snapshot read the module dict
        uk_e7_heavy.GROUP_CAPS[g] = c
    hc_cls = uk_e7_heavy.HeavyConfig
    if not isinstance(hc_cls, type):
        raise TypeError("uk_e7_heavy.HeavyConfig was already replaced")
    uk_e7_heavy.HeavyConfig = functools.partial(hc_cls, jx_n_test_times=jx_n_test_times)  # type: ignore[misc]
    return {"datasets": list(uk_e7_heavy.DATASETS), "group_caps_e7": caps_e7, "group_caps": caps,
            "jx_n_test_times": jx_n_test_times, "jx_n_test_times_e7": hc_cls().jx_n_test_times}


def run_heavy(argv: list[str]) -> None:
    """The heavy opponents (uk_e7_heavy) on the frozen splits, all seven datasets.

    Args:
        argv: --splits-dir plus the arguments of code/uk_e7_heavy.py (and the test-only --jx-n-test-times).
    """
    splits_dir, rest = _pop_option(argv, "--splits-dir")
    n_jx, rest = _pop_option(rest, "--jx-n-test-times")
    if "--retime" in rest:
        raise SystemExit("e12_opponents.py heavy: use code/uk_e7_heavy.py --retime directly")
    added_end = _get_option(rest, "--deploy-end") is None
    if added_end:
        rest = [*rest, "--deploy-end", str(HEAVY_DEPLOY_END_DEFAULT)]
    uk_e6.register()
    changes = configure_heavy(JX_N_TEST_TIMES if n_jx is None else int(n_jx))
    changes.update({"uk_e6.register": True, "deploy_end_added": HEAVY_DEPLOY_END_DEFAULT if added_end else None})
    writer = _start("heavy", argv, changes, splits_dir)
    writer.hook(uk_e7_heavy)
    old_argv = sys.argv
    sys.argv = [str(Path(__file__).resolve()), *rest]
    try:
        uk_e7_heavy.main()
    finally:
        sys.argv = old_argv
    writer.write()
    logger.info("e12: %s written (splits list %s)", writer.path, writer.info["list_sha256"])


# ----------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    """`cheap ...` or `heavy ...` (see the module docstring).

    Logging is configured by the driver (uk_e7_heavy.main does not force it, so it is not configured here).

    Args:
        argv: Arguments (default sys.argv[1:]).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("cheap", "heavy") or args[0] in ("-h", "--help"):
        sys.stdout.write((__doc__ or "") + "\n")
        raise SystemExit(0 if args and args[0] in ("-h", "--help") else 2)
    (run_cheap if args[0] == "cheap" else run_heavy)(args[1:])


if __name__ == "__main__":
    main()
