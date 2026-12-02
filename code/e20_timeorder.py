"""E20: calibration times before test times (plan/E20_design.md section 1.2), a thin wrapper around the entries.

No existing file is changed (the pattern of code/e14_sens.py): in this process only, after import, e7_common.times is
replaced, then the original entry runs unchanged. Every time draw of the five entries goes through e7_common.times
(module attribute, looked up at call time):

    e7_assumptions.prepare_deployment (e7_assumptions.py:635)  <- e11_dev.run_deployment <- e12_ours run, e17_dev run
    e11_dev._test_times (e11_dev.py:647)                       <- e11_dev.run_deployment (same two entries)
    uk_e7.run_deployment (uk_e7.py:494)                        <- e12_opponents cheap
    uk_e7_heavy.DeployContext.__init__ (uk_e7_heavy.py:572)    <- e12_opponents heavy, e13_admin heavy
    (hcp_jk is a row of e17_dev run; e17_dev.py itself only reads prep.kept.ts_cal.)

Usage (from the project root; everything after `--` is the original command without the interpreter):

    e20_timeorder.py run [--rule frozen|F|R|L] [--block B] -- <entry> <subcommand> <the entry's arguments>
        entry / subcommand: code/e17_dev.py run | code/e12_ours.py run | code/e13_admin.py heavy |
        code/e12_opponents.py cheap | code/e12_opponents.py heavy
        --rule frozen (default): nothing is replaced; the outputs are those of the entry run directly.
        --rule F: one cut (block 0 in the seed; --block not allowed).  --rule R --block B, B in 2..6.
        --rule L --block B, B in 3..6 (calibrated once on block 1, tested on block B).
    e20_timeorder.py compare --new DIR --old DIR [--out FILE]
        CSV outputs value by value as text (timing columns sec_*, load1* left out; the old directory restricted to the
        deployments of the new one). Exit 0 IDENTICAL, 1 SAME FORMAT (same files, columns and row keys, values
        differ), 2 FORMAT DIFFERS.
    e20_timeorder.py check DIR [DIR ...] [--out FILE]
        Output directories of one rule and block (one per entry): same rule and block in every e20_time.json, every
        order check passed, the same calibration, validation and test times (sha256) per deployment in every
        directory, deploy.csv n_cal / n_test equal to the recorded counts, and the same number of valid test pairs
        (targets.csv: sum of n_pairs per base and variant; metrics.csv / deploy.csv: n_test_pairs). Exit 0 / 1.
        A DIR without e20_time.json stands for its chunk subdirectories (one entry of a job list, e.g.
        runs/e20_time/R_b2/y2024/heavy): their records are merged, each deployment in one chunk only.

The rules (the wrapper first calls the original e7_common.times, so ts_train and the frozen counts come from the
frozen draw itself, with its own generator stable_seed("gate1-run", ...): nothing of that stream is used or moved):

* E: the eligible times of the evaluation window, ascending, exactly as uk_gate1.sample_times (uk_gate1.py:226-230):
  split = floor(TRAIN_FRAC[dataset] n_steps), eligible = mean over O of valid >= min_valid_frac, E = eligible times
  >= split. n_cal, n_val, n_test = the sizes the frozen draw returned (checked against the frozen scaling and
  against E: every frozen calibration, validation and test time must lie in E, every train time before split).
* F: p = round(|E| (n_cal + n_val) / (n_cal + n_val + n_test)) (exact fraction, Python round: half to even);
  rng.choice(E[:p], n_cal + n_val, replace=False): the first n_cal are the calibration times, the rest validation
  (the cut of `pick` in sample_times); then rng.choice(E[p:], n_test, replace=False) the test times.
* R, block b in 2..6 (design 1.2 as revised on 2026-11-13, item 1): the evaluation window [split, n_steps) cut by
  time index into 6 blocks, edges split + floor(k (n_steps - split) / 6), k = 0..6; block j = [edge_{j-1},
  edge_j). The calibration block is c = b - 1, the test block b. E_c, E_b: the eligible times of the two blocks.
  n_cal_b = min(n_cal, |E_c|) (every eligible time of block c when |E_c| <= n_cal), n_val_b = min(n_val, |E_c| -
  n_cal_b) (0 when block c is used up; the five entries discard the validation times), n_test_b = min(floor(n_test
  / 5), |E_b|). rng.choice(E_c, n_cal_b + n_val_b, replace=False): the first n_cal_b calibration, the rest
  validation; then rng.choice(E_b, n_test_b, replace=False) the test times. An empty calibration or test set raises
  ValueError (e11_dev and uk_e7 record a failed deployment; uk_e7_heavy stops the process).
* L, block b in 3..6 (design 1.2, revision item 2): as R with calibration block c = 1 and test block b (the same
  count rules); L with b = 2 would be R block 2 and is not allowed.
* Generator: default_rng(stable_seed("e20-time", rule, block, dataset, scheme, deployment)), block 0 for F, rule
  "L" for L; one generator per call, so every call for a deployment returns the same times (checked: a redraw that
  differs raises).
* Order check: max(calibration and validation times) < min(test times), else TimeOrderError (an AssertionError, which
  no entry catches: the run stops, after e20_time.json is written).

With F, R and L also e7_assumptions.q0_half_columns is wrapped: prepare_deployment draws a fixed subset of
N_Q0_HALF = 1000 test times for the noise-aligned Q_0 and raises ValueError with fewer test times (R, L: 400). The
wrapper keeps every test time when there are fewer than 1000 (size capped at n_test); with >= 1000 it calls the
original unchanged. Q_0-half (prep.q_targets_half, n_pairs_half) is not written by e11_dev / e12_ours / e17_dev
(only e7_assumptions' own Q1 rows read it), so no output of these entries depends on the cap.

e20_time.json (in --out-dir; written at every output write of the entry, at the end and when the run stops on an
error; a --resume run into a directory with one must have the same rule and block, and merges): rule, block, the
rule text, seed rule, replaced attributes, entry and subcommand, sha256 of this file, of the design file, of the
entry and of the modules on its time path, the check of the 7 frozen code files against evidence/E17_frozen.json
(when present), every command line with its wall seconds and exit status, and per deployment: |E|, split, the frozen
counts, the rule details (p, or the block edges, the calibration and test blocks and their eligible counts), per
kind of time (train, cal, val, test) the count, first and last index, the sha256 of the int64 array and the first
and last time (UTC, from t_ns of the data file when it has one), the order check, the number of calls, and the
Q_0-half cap if used.

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e20_timeorder.py run --rule R --block 2 -- code/e17_dev.py run \
    --splits-dir splits/e17_conf_aurn2024_fam --data-dir data_e17/aurn2024 --fold-by mask \
    --out-dir runs/_e20_try_$STAMP/e17fam --log-file runs/_e20_try_$STAMP/e17fam.log \
    --datasets aurn_pm25 --schemes cluster --deploy-start 1000 --deploy-end 1001
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import importlib
import json
import logging
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_assumptions as ea
import e7_common as ec
import uk_gate1
from uk_gate1 import stable_seed

__all__ = ["ENTRIES", "INFO_NAME", "L_BLOCKS", "L_CAL_BLOCK", "N_BLOCKS", "RULES", "R_BLOCKS", "SEED_TAG", "Draw",
           "EvalPool", "TimeOrderError", "TimePatch", "apply_timeorder", "block_edges", "cal_test_blocks", "check_dirs",
           "check_order", "compare_dirs", "draw_blocks", "draw_f", "draw_l", "draw_r", "e20_seed", "eval_pool", "f_cut",
           "frozen_counts", "main", "ordered_times", "parse_run", "r_counts", "summarize_times"]

logger = logging.getLogger(__name__)

RULES = ("frozen", "F", "R", "L")
N_BLOCKS = 6
R_BLOCKS = tuple(range(2, N_BLOCKS + 1))
L_CAL_BLOCK = 1
L_BLOCKS = tuple(range(3, N_BLOCKS + 1))
F_BLOCK = 0
SEED_TAG = "e20-time"
INFO_NAME = "e20_time.json"
SCHEMA = "e20_time/1"
DESIGN = "plan/E20_design.md"
FROZEN_JSON = "evidence/E17_frozen.json"
# entry file -> allowed subcommands
ENTRIES: dict[str, tuple[str, ...]] = {"e17_dev.py": ("run",), "e12_ours.py": ("run",), "e13_admin.py": ("heavy",),
                                       "e12_opponents.py": ("cheap", "heavy")}
# (entry, subcommand) -> module whose write_outputs the entry calls (e20_time.json follows every write)
WRITERS: dict[tuple[str, str], str] = {("e17_dev.py", "run"): "e10_local", ("e12_ours.py", "run"): "e10_local",
                                       ("e12_opponents.py", "cheap"): "uk_e7",
                                       ("e12_opponents.py", "heavy"): "uk_e7_heavy",
                                       ("e13_admin.py", "heavy"): "uk_e7_heavy"}
# code on the time path of the entries (sha256 recorded)
PATH_CODE = ("e7_common.py", "uk_gate1.py", "e7_assumptions.py", "e11_dev.py", "e12_ours.py", "e17_dev.py",
             "e12_opponents.py", "e13_admin.py", "uk_e7.py", "uk_e7_heavy.py", "e12_splits.py", "e10_local.py",
             "uk_e6.py", "e7_ours.py", "e7_opponents.py", "uk_core.py")
ENV_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
               "PYTHONHASHSEED")
TIME_KINDS = ("train", "cal", "val", "test")
RULE_TEXT = {
    "frozen": "nothing replaced: the frozen interleaved draw of uk_gate1.sample_times",
    "F": ("one cut: p = round(|E| (n_cal + n_val) / (n_cal + n_val + n_test)); calibration and validation drawn "
          "without replacement from E[:p] (first n_cal calibration), test from E[p:]; counts of the frozen draw"),
    "R": ("blocks: evaluation window cut by time index into 6 blocks; calibration: min(n_cal, |E_{b-1}|) eligible "
          "times of block b-1 (all of them when |E_{b-1}| <= n_cal), validation: the rest of block b-1, at most "
          "n_val (may be 0); test: min(floor(n_test / 5), |E_b|) drawn from block b"),
    "L": ("blocks as R; calibration and validation from block 1 (count rules of R), test: min(floor(n_test / 5), "
          "|E_b|) drawn from block b (3..6)"),
}
SEED_RULE = 'stable_seed("e20-time", rule, block, dataset, scheme, deployment); block 0 for F; rule "L" for L'
Q0_RULE = ("e7_assumptions.q0_half_columns: size capped at n_test when n_test < N_Q0_HALF (1000); not written by "
           "e11_dev / e12_ours / e17_dev")
# CSV outputs compared by `compare`, with their row keys
FILE_KEYS: dict[str, list[str]] = {
    "targets.csv": ["dataset", "scheme", "deploy", "sensor", "base", "variant"],
    "deploy.csv": ["dataset", "scheme", "deploy"],
    "metrics.csv": ["dataset", "scheme", "deploy", "predictor", "method", "score"],
    "sites.csv": ["dataset", "scheme", "deploy", "sensor"],
    "failures.csv": ["dataset", "scheme", "deploy"],
}
DEPLOY_KEY = ["dataset", "scheme", "deploy"]
TIMING_PREFIX = ("sec_", "load1")
_PATCHED_FLAG = "_e20_timeorder_patched"


class TimeOrderError(AssertionError):
    """A calibration or validation time is not before every test time (no entry catches it: the run stops)."""


# ----------------------------------------------------------------------------- the rules (pure)


@dataclass(frozen=True)
class EvalPool:
    """The evaluation window of a deployment as uk_gate1.sample_times sees it.

    Attributes:
        n_steps: Number of time steps of the dataset.
        split: First step of the evaluation window.
        eligible: E, the eligible steps >= split, ascending (int64).
    """

    n_steps: int
    split: int
    eligible: np.ndarray


@dataclass(frozen=True)
class Draw:
    """Calibration, validation and test times of one rule (sorted int64) and the rule's details."""

    cal: np.ndarray
    val: np.ndarray
    test: np.ndarray
    info: dict[str, Any]


def eval_pool(ds: Any, obs: np.ndarray, gcfg: uk_gate1.Gate1Config) -> EvalPool:
    """E of a deployment, the lines of uk_gate1.sample_times (uk_gate1.py:226-230).

    Args:
        ds: Dataset (name, values, valid).
        obs: Observed sensors O.
        gcfg: Gate-1 settings (min_valid_frac).

    Returns:
        EvalPool.

    Raises:
        KeyError: If the dataset has no TRAIN_FRAC.
    """
    n_t = int(ds.values.shape[0])
    split = int(np.floor(uk_gate1.TRAIN_FRAC[ds.name] * n_t))
    eligible = ds.valid[:, obs].mean(axis=1) >= gcfg.min_valid_frac
    return EvalPool(n_steps=n_t, split=split, eligible=(split + np.flatnonzero(eligible[split:])).astype(np.int64))


def frozen_counts(n_eval: int, gcfg: uk_gate1.Gate1Config) -> tuple[int, int, int]:
    """(n_cal, n_val, n_test) of the frozen rule for |E| = n_eval (the scaling of uk_gate1.sample_times)."""
    need = gcfg.n_cal_t + gcfg.n_val_t + gcfg.n_test_t
    scale = min(1.0, n_eval / need)
    return int(gcfg.n_cal_t * scale), int(gcfg.n_val_t * scale), int(gcfg.n_test_t * scale)


def f_cut(n_eval: int, n_cal: int, n_val: int, n_test: int) -> int:
    """p of rule F: round(n_eval (n_cal + n_val) / (n_cal + n_val + n_test)), exact fraction, half to even.

    Raises:
        ValueError: If n_cal + n_val + n_test <= 0.
    """
    tot = n_cal + n_val + n_test
    if tot <= 0:
        raise ValueError("rule F needs n_cal + n_val + n_test > 0")
    return round(Fraction(n_eval * (n_cal + n_val), tot))


def block_edges(split: int, n_steps: int, n_blocks: int = N_BLOCKS) -> np.ndarray:
    """Edges of the blocks of rule R: split + floor(k (n_steps - split) / n_blocks), k = 0..n_blocks.

    Raises:
        ValueError: If the evaluation window has fewer steps than blocks.
    """
    length = n_steps - split
    if length < n_blocks:
        raise ValueError(f"evaluation window of {length} steps < {n_blocks} blocks")
    return (split + (np.arange(n_blocks + 1, dtype=np.int64) * length) // n_blocks).astype(np.int64)


def r_counts(n_e_cal: int, n_e_b: int, n_cal: int, n_val: int, n_test: int,
             n_blocks: int = N_BLOCKS) -> tuple[int, int, int]:
    """(n_cal_b, n_val_b, n_test_b) of rules R and L for a calibration block with n_e_cal eligible times.

    n_cal_b = min(n_cal, n_e_cal); n_val_b = min(n_val, n_e_cal - n_cal_b); n_test_b = min(floor(n_test /
    (n_blocks - 1)), n_e_b).

    Raises:
        ValueError: If a count is negative.
    """
    if min(n_e_cal, n_e_b, n_cal, n_val, n_test) < 0:
        raise ValueError("counts must be >= 0")
    n_cal_b = min(n_cal, n_e_cal)
    return n_cal_b, min(n_val, n_e_cal - n_cal_b), min(n_test // (n_blocks - 1), n_e_b)


def cal_test_blocks(rule: str, block: int, n_blocks: int = N_BLOCKS) -> tuple[int, int]:
    """(calibration block, test block) of rule R (b - 1, b; b in 2..n_blocks) or L (1, b; b in 3..n_blocks).

    Raises:
        ValueError: For another rule or a block outside the rule's range.
    """
    if rule == "R" and 2 <= block <= n_blocks:
        return block - 1, block
    if rule == "L" and L_CAL_BLOCK + 2 <= block <= n_blocks:
        return L_CAL_BLOCK, block
    raise ValueError(f"rule {rule!r} block {block}: not a block rule or block outside its range")


def draw_f(e: np.ndarray, n_cal: int, n_val: int, n_test: int, rng: np.random.Generator) -> Draw:
    """Rule F on E (ascending): see the module docstring.

    Raises:
        ValueError: If a segment is shorter than its draw (cannot happen when n_cal + n_val + n_test <= |E|).
    """
    e = np.asarray(e, dtype=np.int64)
    p = f_cut(e.size, n_cal, n_val, n_test)
    front, back = e[:p], e[p:]
    if front.size < n_cal + n_val or back.size < n_test:
        raise ValueError(f"rule F: segments {front.size} / {back.size} < draws {n_cal + n_val} / {n_test}")
    pick = rng.choice(front, size=n_cal + n_val, replace=False)
    test = rng.choice(back, size=n_test, replace=False)
    info = {"p": int(p), "n_front": int(front.size), "n_back": int(back.size),
            "front_last": int(front[-1]) if front.size else None, "back_first": int(back[0]) if back.size else None}
    return Draw(cal=np.sort(pick[:n_cal]), val=np.sort(pick[n_cal:]), test=np.sort(test), info=info)


def draw_blocks(e: np.ndarray, edges: np.ndarray, cal_block: int, test_block: int, n_cal: int, n_val: int,
                n_test: int, rng: np.random.Generator) -> Draw:
    """Calibration and validation from block cal_block, test from block test_block (blocks 1..len(edges)-1).

    Counts by r_counts; one rng.choice for calibration plus validation (the first n_cal_b calibration), then one for
    the test times. The validation array may be empty.

    Raises:
        ValueError: For blocks outside 1..n_blocks or cal_block >= test_block, or an empty calibration or test set.
    """
    e = np.asarray(e, dtype=np.int64)
    n_blocks = len(edges) - 1
    if not 1 <= cal_block < test_block <= n_blocks:
        raise ValueError(f"blocks {cal_block} / {test_block}: need 1 <= calibration block < test block <= {n_blocks}")
    lo_c, hi_c = int(edges[cal_block - 1]), int(edges[cal_block])
    lo_t, hi_t = int(edges[test_block - 1]), int(edges[test_block])
    e_c = e[(e >= lo_c) & (e < hi_c)]
    e_b = e[(e >= lo_t) & (e < hi_t)]
    n_cal_b, n_val_b, n_test_b = r_counts(e_c.size, e_b.size, n_cal, n_val, n_test, n_blocks)
    info = {"edges": [int(x) for x in edges], "cal_block_index": int(cal_block), "test_block_index": int(test_block),
            "cal_block": [lo_c, hi_c], "test_block": [lo_t, hi_t],
            "n_eligible_cal_block": int(e_c.size), "n_eligible_test_block": int(e_b.size),
            "n_cal_b": int(n_cal_b), "n_val_b": int(n_val_b), "n_test_b": int(n_test_b)}
    if n_cal_b <= 0 or n_test_b <= 0:
        raise ValueError(f"blocks {cal_block} -> {test_block}: {n_cal_b} calibration and {n_test_b} test times "
                         f"({info})")
    pick = rng.choice(e_c, size=n_cal_b + n_val_b, replace=False)
    test = rng.choice(e_b, size=n_test_b, replace=False)
    return Draw(cal=np.sort(pick[:n_cal_b]), val=np.sort(pick[n_cal_b:]), test=np.sort(test), info=info)


def draw_r(e: np.ndarray, edges: np.ndarray, block: int, n_cal: int, n_val: int, n_test: int,
           rng: np.random.Generator) -> Draw:
    """Rule R, block b (2..len(edges)-1), on E (ascending): calibration block b - 1, test block b.

    Raises:
        ValueError: For a block outside 2..n_blocks, or an empty calibration or test set.
    """
    c, b = cal_test_blocks("R", block, len(edges) - 1)
    return draw_blocks(e, edges, c, b, n_cal, n_val, n_test, rng)


def draw_l(e: np.ndarray, edges: np.ndarray, block: int, n_cal: int, n_val: int, n_test: int,
           rng: np.random.Generator) -> Draw:
    """Rule L, block b (3..len(edges)-1), on E (ascending): calibration block 1, test block b.

    Raises:
        ValueError: For a block outside 3..n_blocks, or an empty calibration or test set.
    """
    c, b = cal_test_blocks("L", block, len(edges) - 1)
    return draw_blocks(e, edges, c, b, n_cal, n_val, n_test, rng)


def check_order(cal: np.ndarray, val: np.ndarray, test: np.ndarray, *, raise_error: bool = True) -> dict[str, Any]:
    """max(calibration and validation times) < min(test times); the three sets disjoint.

    Returns:
        {"max_cal_val", "min_test", "disjoint", "ok"}.

    Raises:
        TimeOrderError: If not ok and raise_error.
    """
    cv = np.concatenate([np.asarray(cal), np.asarray(val)])
    test = np.asarray(test)
    max_cv = int(cv.max()) if cv.size else None
    min_t = int(test.min()) if test.size else None
    disjoint = (np.unique(np.concatenate([cv, test])).size == cv.size + test.size)
    ok = bool(max_cv is not None and min_t is not None and max_cv < min_t and disjoint)
    out = {"max_cal_val": max_cv, "min_test": min_t, "disjoint": bool(disjoint), "ok": ok}
    if not ok and raise_error:
        raise TimeOrderError(f"calibration / validation times not all before the test times: {out}")
    return out


def e20_seed(rule: str, block: int, dataset: str, scheme: str, deploy: int) -> int:
    """stable_seed("e20-time", rule, block, dataset, scheme, deployment)."""
    return stable_seed(SEED_TAG, rule, int(block), dataset, scheme, int(deploy))


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.int64)).tobytes()).hexdigest()


def summarize_times(a: np.ndarray) -> dict[str, Any]:
    """Count, first and last index and sha256 (int64 bytes) of a sorted time array."""
    a = np.asarray(a, dtype=np.int64)
    return {"n": int(a.size), "first": int(a[0]) if a.size else None, "last": int(a[-1]) if a.size else None,
            "sha256": _sha(a)}


def ordered_times(ds: Any, obs: np.ndarray, scheme: str, i: int, cfg: ec.E7Config, rule: str, block: int,
                  frozen: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
                  ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict[str, Any]]:
    """The times of rule F, R or L for one deployment, from the frozen draw of the same deployment.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings (cfg.gate1 is used, as e7_common.times).
        rule: "F", "R" or "L".
        block: 0 for F, 2..6 for R, 3..6 for L.
        frozen: (ts_train, ts_cal, ts_val, ts_test) returned by the original e7_common.times.

    Returns:
        ((ts_train, ts_cal, ts_val, ts_test), record); ts_train is the frozen array itself. The record's
        order["ok"] is False when the order check fails (the caller raises).

    Raises:
        RuntimeError: If the frozen draw does not match E (counts, membership, train before split).
        ValueError: For an unknown rule or an empty calibration / test set.
    """
    gcfg = cfg.gate1
    pool = eval_pool(ds, obs, gcfg)
    e = pool.eligible
    ts_train, f_cal, f_val, f_test = (np.asarray(a) for a in frozen)
    n_cal, n_val, n_test = int(f_cal.size), int(f_val.size), int(f_test.size)
    key = f"{ds.name}|{scheme}|{int(i)}"
    if (n_cal, n_val, n_test) != frozen_counts(e.size, gcfg):
        raise RuntimeError(f"{key}: frozen counts {(n_cal, n_val, n_test)} != scaling of |E| = {e.size}")
    if not all(np.isin(a, e).all() for a in (f_cal, f_val, f_test)):
        raise RuntimeError(f"{key}: a frozen calibration / validation / test time is not in E")
    if ts_train.size and int(ts_train.max()) >= pool.split:
        raise RuntimeError(f"{key}: a frozen train time is in the evaluation window")
    seed = e20_seed(rule, block, ds.name, scheme, i)
    rng = np.random.default_rng(seed)
    if rule == "F":
        d = draw_f(e, n_cal, n_val, n_test, rng)
    elif rule == "R":
        d = draw_r(e, block_edges(pool.split, pool.n_steps), block, n_cal, n_val, n_test, rng)
    elif rule == "L":
        d = draw_l(e, block_edges(pool.split, pool.n_steps), block, n_cal, n_val, n_test, rng)
    else:
        raise ValueError(f"rule must be F, R or L here, got {rule!r}")
    order = check_order(d.cal, d.val, d.test, raise_error=False)
    record = {
        "dataset": ds.name, "scheme": scheme, "deploy": int(i), "rule": rule, "block": int(block),
        "seed_parts": [SEED_TAG, rule, int(block), ds.name, scheme, int(i)], "seed": int(seed),
        "n_steps": pool.n_steps, "split": pool.split, "n_eval_eligible": int(e.size),
        "frozen_counts": {"cal": n_cal, "val": n_val, "test": n_test},
        "frozen_times": {k: summarize_times(a) for k, a in zip(TIME_KINDS, (ts_train, f_cal, f_val, f_test),
                                                               strict=True)},
        "rule_detail": d.info,
        "times": {k: summarize_times(a) for k, a in zip(TIME_KINDS, (ts_train, d.cal, d.val, d.test), strict=True)},
        "order": order,
    }
    return (ts_train, d.cal, d.val, d.test), record


# ----------------------------------------------------------------------------- the patch


@dataclass
class TimePatch:
    """The replacements made by apply_timeorder, what they saw, and how to undo them.

    Attributes:
        rule: "frozen", "F", "R" or "L".
        block: None (frozen), 0 (F), 2..6 (R) or 3..6 (L).
        changes: Replaced attributes (module.attribute and what they do).
        seen: {"<dataset>|<scheme>|<i>": record of ordered_times plus "calls" (and "q0_half" if capped)}.
        errors: {"<dataset>|<scheme>|<i>": error text} of draws that raised.
    """

    rule: str
    block: int | None
    changes: list[str] = field(default_factory=list)
    seen: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    _undo: list[Callable[[], None]] = field(default_factory=list)

    def restore(self) -> None:
        """Undo every replacement, last first (a second call does nothing)."""
        while self._undo:
            self._undo.pop()()


def _key(name: object, scheme: object, i: object) -> str:
    return f"{name}|{scheme}|{int(i)}"  # type: ignore[call-overload]


def _check_rule(rule: str, block: int | None) -> int | None:
    """The block to use for a rule (None for frozen, 0 for F), or ValueError."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if rule == "frozen":
        if block is not None:
            raise ValueError("--block is only for rule R")
        return None
    if rule == "F":
        if block not in (None, F_BLOCK):
            raise ValueError("rule F has no block")
        return F_BLOCK
    allowed = R_BLOCKS if rule == "R" else L_BLOCKS
    if block not in allowed:
        raise ValueError(f"rule {rule} needs --block in {allowed}, got {block}")
    return int(block)


def _is_original(obj: Any, module: str) -> bool:
    return getattr(obj, "__module__", None) == module and not hasattr(obj, "__wrapped__")


def apply_timeorder(rule: str, block: int | None = None) -> TimePatch:
    """Replace e7_common.times (and e7_assumptions.q0_half_columns) for rule F, R or L; nothing for "frozen".

    Args:
        rule: One of RULES.
        block: R: 2..6; L: 3..6; F: None or 0; frozen: None.

    Returns:
        TimePatch.

    Raises:
        ValueError: For an unknown rule or a wrong block.
        RuntimeError: If e7_common.times or e7_assumptions.q0_half_columns is already replaced.
    """
    blk = _check_rule(rule, block)
    if hasattr(ec, _PATCHED_FLAG):
        raise RuntimeError("e20_timeorder: already applied in this process")
    for obj, mod in ((ec.times, "e7_common"), (ea.q0_half_columns, "e7_assumptions")):
        if not _is_original(obj, mod):
            raise RuntimeError(f"e20_timeorder guard: {mod}.{getattr(obj, '__name__', obj)} is already replaced")
    patch = TimePatch(rule=rule, block=blk)
    if rule == "frozen" or blk is None:
        return patch
    setattr(ec, _PATCHED_FLAG, True)
    patch._undo.append(lambda: delattr(ec, _PATCHED_FLAG))
    orig_times = ec.times
    orig_q0 = ea.q0_half_columns

    @functools.wraps(orig_times)
    def times(ds: Any, obs: np.ndarray, scheme: str, i: int, cfg: ec.E7Config | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        frozen = orig_times(ds, obs, scheme, i, cfg)
        key = _key(ds.name, scheme, i)
        try:
            out, rec = ordered_times(ds, obs, scheme, i, cfg or ec.E7Config(), rule, blk, frozen)
        except (ValueError, RuntimeError) as exc:
            patch.errors[key] = repr(exc)
            raise
        old = patch.seen.get(key)
        if old is not None and "times" in old:
            if old["times"] != rec["times"]:
                raise RuntimeError(f"{key}: a second draw of the times differs from the first")
            old["calls"] += 1
        else:
            rec["calls"] = 1
            patch.seen.setdefault(key, {}).update(rec)
        if not rec["order"]["ok"]:
            raise TimeOrderError(f"{key}: {rec['order']}")
        return out

    @functools.wraps(orig_q0)
    def q0_half_columns(n_test: int, parts: tuple[object, ...], size: int = ea.N_Q0_HALF) -> np.ndarray:
        if n_test >= size:
            return orig_q0(n_test, parts, size)
        patch.seen.setdefault(_key(*parts), {})["q0_half"] = {"n_test": int(n_test), "size_frozen": int(size),
                                                              "size_used": int(n_test)}
        return orig_q0(n_test, parts, int(n_test))

    ec.times = times
    patch._undo.append(lambda: setattr(ec, "times", orig_times))
    patch.changes.append(f"e7_common.times -> rule {rule}, block {blk} (ordered_times)")
    ea.q0_half_columns = q0_half_columns
    patch._undo.append(lambda: setattr(ea, "q0_half_columns", orig_q0))
    patch.changes.append(Q0_RULE)
    return patch


# ----------------------------------------------------------------------------- provenance


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_code_check(root: Path = _ROOT) -> dict[str, Any]:
    """sha256 of the code files listed in evidence/E17_frozen.json against the files now (if the record exists)."""
    path = root / FROZEN_JSON
    if not path.exists():
        return {"available": False}
    rec = json.loads(path.read_text())
    files = {f["path"]: f["sha256"] for f in rec.get("files", {}).get("code", [])}
    match = {p: (root / p).exists() and _sha256_file(root / p) == h for p, h in files.items()}
    return {"available": True, "frozen_json_sha256": _sha256_file(path), "match": match,
            "all_match": bool(match) and all(match.values())}


def _iso(t_ns: np.ndarray | None, idx: int | None) -> str | None:
    if t_ns is None or idx is None or not 0 <= idx < t_ns.size:
        return None
    return str(np.datetime64(int(t_ns[idx]), "ns").astype("datetime64[m]")) + "Z"


class InfoWriter:
    """Keeps e20_time.json up to date (every output write of the entry, the end, a stop on an error)."""

    def __init__(self, out_dir: Path, patch: TimePatch, entry: str, sub: str, data_dir: str | None,
                 run_info: dict[str, Any]) -> None:
        self.out_dir, self.patch, self.entry, self.sub = out_dir, patch, entry, sub
        self.data_dir = Path(data_dir) if data_dir else None
        self.path = out_dir / INFO_NAME
        old = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.old_deployments: dict[str, dict[str, Any]] = dict(old.get("deployments", {}))
        self.runs: list[dict[str, Any]] = [*old.get("runs", []), run_info]
        self._t_ns: dict[str, np.ndarray | None] = {}
        self._frozen = frozen_code_check()

    def _times_of(self, name: str) -> np.ndarray | None:
        if name not in self._t_ns:
            self._t_ns[name] = None
            f = self.data_dir / "clean" / f"{name}.npz" if self.data_dir else None
            if f is not None and f.exists():
                with np.load(f, allow_pickle=False) as z:
                    self._t_ns[name] = np.asarray(z["t_ns"]) if "t_ns" in z.files else None
        return self._t_ns[name]

    def deployments(self) -> dict[str, dict[str, Any]]:
        """Merged per-deployment records (earlier runs first, this run's on top), with UTC dates."""
        out = dict(self.old_deployments)
        for key, rec in self.patch.seen.items():
            r = dict(rec)
            t_ns = self._times_of(str(r.get("dataset", key.split("|")[0])))
            if t_ns is not None and "times" in r:
                r["dates_utc"] = {k: [_iso(t_ns, v["first"]), _iso(t_ns, v["last"])] for k, v in r["times"].items()}
            out[key] = r
        for key, err in self.patch.errors.items():
            out.setdefault(key, {})["error"] = err
        return dict(sorted(out.items()))

    def write(self) -> None:
        """Write the file atomically (nothing before the entry has made --out-dir)."""
        if not self.out_dir.is_dir():
            return
        p = self.patch
        deps = self.deployments()
        code = {n: _sha256_file(_CODE_DIR / n) for n in ("e20_timeorder.py", *PATH_CODE) if (_CODE_DIR / n).exists()}
        design = _ROOT / DESIGN
        info = {
            "schema": SCHEMA, "design": f"{DESIGN} section 1.2",
            "design_sha256": _sha256_file(design) if design.exists() else None,
            "rule": p.rule, "block": p.block, "rule_text": RULE_TEXT[p.rule],
            "seed_rule": SEED_RULE if p.rule != "frozen" else None,
            "changed": bool(p.changes), "changes": p.changes, "entry": self.entry, "subcommand": self.sub,
            "entry_sha256": code.get(self.entry), "code_sha256": code, "frozen_code_check": self._frozen,
            "n_deployments": len(deps),
            "order_all_ok": all(d.get("order", {}).get("ok", False) for d in deps.values()) if deps else None,
            "runs": self.runs, "deployments": deps,
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(info, indent=1, default=str))
        os.replace(tmp, self.path)

    def hook(self, module: ModuleType) -> Callable[[], None]:
        """Wrap module.write_outputs so that the file follows every output write; returns the undo."""
        orig: Callable[..., Any] = module.write_outputs

        @functools.wraps(orig)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            res = orig(*args, **kwargs)
            self.write()
            return res

        module.write_outputs = wrapped  # type: ignore[attr-defined]
        return lambda: setattr(module, "write_outputs", orig)


def check_resume(out_dir: Path, rule: str, block: int | None, resume: bool) -> None:
    """Refuse an --out-dir whose e20_time.json holds another rule or block (or any one without --resume).

    Raises:
        RuntimeError: On a different setting or an existing file without --resume.
    """
    old = out_dir / INFO_NAME
    if not old.exists():
        return
    prev = json.loads(old.read_text())
    if prev.get("rule") != rule or prev.get("block") != block:
        raise RuntimeError(f"{old} has rule {prev.get('rule')} block {prev.get('block')}; this run {rule} {block}")
    if not resume:
        raise RuntimeError(f"{old} exists; use --resume")


# ----------------------------------------------------------------------------- run


def _get_option(argv: Sequence[str], name: str) -> str | None:
    """Value of `name value` / `name=value` in argv (last occurrence)."""
    out = None
    for k, a in enumerate(argv):
        if a == name and k + 1 < len(argv):
            out = argv[k + 1]
        elif a.startswith(name + "="):
            out = a.split("=", 1)[1]
    return out


@dataclass(frozen=True)
class RunArgs:
    """Parsed `run` arguments: rule, block, entry file name, subcommand, the entry's other arguments."""

    rule: str
    block: int | None
    entry: str
    sub: str
    entry_args: list[str]


def parse_run(argv: Sequence[str]) -> RunArgs:
    """Parse `[--rule R] [--block B] -- <entry> <subcommand> <arguments>`.

    Raises:
        ValueError: Without `--`, for an unknown entry or subcommand, an entry path that is not this project's file,
            or a wrong rule / block.
    """
    argv = list(argv)
    if "--" not in argv:
        raise ValueError("need `--` before the entry and its arguments")
    k = argv.index("--")
    p = argparse.ArgumentParser(prog="e20_timeorder.py run", add_help=False)
    p.add_argument("--rule", choices=list(RULES), default="frozen")
    p.add_argument("--block", type=int, default=None)
    try:
        ns = p.parse_args(argv[:k])
    except SystemExit as exc:
        raise ValueError(f"bad options {argv[:k]}") from exc
    cmd = argv[k + 1:]
    if len(cmd) < 2:
        raise ValueError("need `<entry> <subcommand>` after `--`")
    path, name = Path(cmd[0]), Path(cmd[0]).name
    if name not in ENTRIES:
        raise ValueError(f"entry {cmd[0]!r} is not one of {sorted(ENTRIES)}")
    if len(path.parts) > 1 and path.resolve() != (_CODE_DIR / name).resolve():
        raise ValueError(f"entry {cmd[0]} is not {_CODE_DIR / name}")
    if cmd[1] not in ENTRIES[name]:
        raise ValueError(f"{name}: subcommand {cmd[1]!r} is not one of {ENTRIES[name]}")
    block = _check_rule(ns.rule, ns.block)
    return RunArgs(rule=ns.rule, block=block, entry=name, sub=cmd[1], entry_args=cmd[2:])


def _run_entry(entry: str, sub: str, args: list[str]) -> int:
    """Call the entry's main with [sub, *args]; its exit status (0 for the mains that return None)."""
    mod = importlib.import_module(Path(entry).stem)
    res = mod.main([sub, *args])
    return int(res) if isinstance(res, int) else 0


def _cmd_run(argv: list[str]) -> int:
    try:
        ra = parse_run(argv)
    except ValueError as exc:
        raise SystemExit(f"e20_timeorder.py run: {exc}") from exc
    out_dir = _get_option(ra.entry_args, "--out-dir")
    if out_dir is None:
        raise SystemExit("e20_timeorder.py run: the entry's --out-dir is required")
    check_resume(Path(out_dir), ra.rule, ra.block, "--resume" in ra.entry_args)
    patch = apply_timeorder(ra.rule, ra.block)
    full = [sys.executable, "-I", str(Path(__file__).resolve()), "run", *argv]
    env = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    run_info: dict[str, Any] = {"argv": full, "command": f"{env} {' '.join(full)}".strip(), "pid": os.getpid(),
                                "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                                "platform": platform.platform(), "python": platform.python_version()}
    writer = InfoWriter(Path(out_dir), patch, ra.entry, ra.sub, _get_option(ra.entry_args, "--data-dir"), run_info)
    undo: list[Callable[[], None]] = []
    if patch.changes:
        undo.append(writer.hook(importlib.import_module(WRITERS[(ra.entry, ra.sub)])))
    t0 = time.perf_counter()
    status: int | str = "error"
    try:
        status = _run_entry(ra.entry, ra.sub, ra.entry_args)
    except SystemExit as exc:
        status = exc.code if isinstance(exc.code, int) else str(exc.code)
        raise
    except BaseException as exc:
        status = f"error: {exc!r}"
        raise
    finally:
        run_info.update({"sec_wall": round(time.perf_counter() - t0, 3), "status": status,
                         "finished": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")})
        writer.write()
        for u in reversed(undo):
            u()
        patch.restore()
    logger.info("e20_timeorder %s %s rule %s block %s: %d deployments recorded, %.1f s", ra.entry, ra.sub, ra.rule,
                ra.block, len(patch.seen), run_info["sec_wall"])
    return int(status) if isinstance(status, int) else 1


# ----------------------------------------------------------------------------- compare and check


def _read_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _deploy_set(df: pd.DataFrame) -> set[tuple[str, ...]]:
    return set(map(tuple, df[DEPLOY_KEY].to_numpy().tolist())) if set(DEPLOY_KEY) <= set(df.columns) else set()


def compare_dirs(new: Path, old: Path) -> dict[str, dict[str, Any]]:
    """Compare the CSV outputs (FILE_KEYS) of two output directories as written (text).

    The old directory is restricted to the deployments of the new one (from new deploy.csv); timing columns
    (TIMING_PREFIX) are left out; rows are sorted by the file's key.

    Returns:
        {file: present_new, present_old, rows_new, rows_old, cols_only_new, cols_only_old, keys_equal, rows_diff,
        cells_diff, cols_diff, max_rel (largest relative difference of the differing finite numeric cells whose old
        value is not 0)}.
    """
    deps: set[tuple[str, ...]] = set()
    if (new / "deploy.csv").exists():
        deps = _deploy_set(_read_text(new / "deploy.csv"))
    out: dict[str, dict[str, Any]] = {}
    for name, key in FILE_KEYS.items():
        pa, pb = new / name, old / name
        res: dict[str, Any] = {"present_new": pa.exists(), "present_old": pb.exists()}
        out[name] = res
        if not (pa.exists() and pb.exists()):
            continue
        a, b = _read_text(pa), _read_text(pb)
        if deps and set(DEPLOY_KEY) <= set(b.columns):  # a boolean mask (an empty list would select no column)
            b = b.loc[np.array([tuple(r) in deps for r in b[DEPLOY_KEY].to_numpy().tolist()], dtype=bool)]
        ca = [c for c in a.columns if not c.startswith(TIMING_PREFIX)]
        cb = [c for c in b.columns if not c.startswith(TIMING_PREFIX)]
        cols = [c for c in ca if c in set(cb)]
        res.update({"rows_new": len(a), "rows_old": len(b), "cols_only_new": sorted(set(ca) - set(cb)),
                    "cols_only_old": sorted(set(cb) - set(ca)), "keys_equal": False, "rows_diff": -1,
                    "cells_diff": -1, "cols_diff": {}, "max_rel": 0.0})
        k = [c for c in key if c in cols]
        a = (a.sort_values(k, kind="stable") if k else a).reset_index(drop=True)[cols]
        b = (b.sort_values(k, kind="stable") if k else b).reset_index(drop=True)[cols]
        if len(a) != len(b) or (k and not a[k].equals(b[k])):
            continue
        res["keys_equal"] = True
        ne = a.to_numpy() != b.to_numpy()
        res["rows_diff"] = int(ne.any(axis=1).sum())
        res["cells_diff"] = int(ne.sum())
        res["cols_diff"] = {c: int(n) for c, n in zip(cols, ne.sum(axis=0), strict=True) if n}
        rel = 0.0
        for r, c in zip(*np.nonzero(ne), strict=True):
            try:
                x, y = float(a.iat[r, c]), float(b.iat[r, c])
            except ValueError:
                continue
            if np.isfinite(x) and np.isfinite(y) and y != 0.0:
                rel = max(rel, abs(x - y) / abs(y))
        res["max_rel"] = rel
    return out


def compare_verdict(res: dict[str, dict[str, Any]]) -> str:
    """IDENTICAL, SAME FORMAT or FORMAT DIFFERS (see the module docstring)."""
    present = [r for r in res.values() if r["present_new"] or r["present_old"]]
    fmt = bool(present) and all(r["present_new"] and r["present_old"] and r["keys_equal"] and not r["cols_only_new"]
                                and not r["cols_only_old"] for r in present)
    if not fmt:
        return "FORMAT DIFFERS"
    return "IDENTICAL" if all(r["rows_diff"] == 0 for r in present) else "SAME FORMAT"


def _pairs_count(d: Path) -> dict[str, int]:
    """Valid test pairs per deployment, from targets.csv (one value over every base and variant) or deploy.csv."""
    out: dict[str, int] = {}
    if (d / "targets.csv").exists():
        t = pd.read_csv(d / "targets.csv")
        for (n, s, i), g in t.groupby(DEPLOY_KEY):
            vals = g.groupby(["base", "variant"])["n_pairs"].sum().unique()
            out[_key(n, s, i)] = int(vals[0]) if vals.size == 1 else -1
    elif (d / "deploy.csv").exists():
        dep = pd.read_csv(d / "deploy.csv")
        if "n_test_pairs" in dep.columns:
            for r in dep.itertuples():
                out[_key(r.dataset, r.scheme, r.deploy)] = int(r.n_test_pairs)
    return out


def _chunk_dirs(d: Path) -> list[Path]:
    """The output directories a check argument stands for: itself when it holds e20_time.json, else its immediate
    subdirectories that do (the chunks of one entry in a job list, runs/e20_time/<rule_block>/<set>/<group>/)."""
    if (d / INFO_NAME).exists():
        return [d]
    return sorted(f.parent for f in d.glob(f"*/{INFO_NAME}"))


def check_dirs(dirs: Sequence[Path]) -> dict[str, Any]:
    """Cross-entry check of output directories of one rule and block (see the module docstring).

    An argument is either one output directory or a directory of chunk directories of one entry (each with its
    e20_time.json); the records of the chunks are merged, a deployment may then appear in one chunk only.

    Returns:
        {"ok", "rule", "block", "problems": [...], "deployments": {key: {arg: {n_cal, n_val, n_test, test_sha256,
        pairs}}}}.
    """
    problems: list[str] = []
    groups: dict[str, list[Path]] = {}
    for d in dirs:
        chunks = _chunk_dirs(Path(d))
        if not chunks:
            problems.append(f"{d}: no {INFO_NAME} (neither in it nor in a subdirectory)")
            continue
        groups[str(d)] = chunks
    settings: set[tuple[Any, Any]] = set()
    deps: dict[str, dict[str, Any]] = {}
    for g, chunks in groups.items():
        seen: dict[str, Path] = {}
        for c in chunks:
            info = json.loads((c / INFO_NAME).read_text())
            settings.add((info.get("rule"), info.get("block")))
            if info.get("rule") == "frozen":
                problems.append(f"{c}: rule frozen (nothing recorded)")
            pairs = _pairs_count(c)
            dep_csv = c / "deploy.csv"
            dep = pd.read_csv(dep_csv) if dep_csv.exists() else pd.DataFrame(columns=DEPLOY_KEY)
            rows = {_key(r["dataset"], r["scheme"], r["deploy"]): r for r in dep.to_dict("records")}
            for key, rec in info.get("deployments", {}).items():
                if key in seen:
                    problems.append(f"{key}: recorded in two chunks of {g}: {seen[key]} and {c}")
                    continue
                seen[key] = c
                if "times" not in rec:
                    problems.append(f"{c} {key}: no times recorded ({rec.get('error', '')})")
                    continue
                if not rec.get("order", {}).get("ok", False):
                    problems.append(f"{c} {key}: order check failed {rec.get('order')}")
                t = rec["times"]
                row = rows.get(key)
                if row is None:
                    problems.append(f"{c} {key}: not in deploy.csv")
                else:
                    n_cal = row.get("n_cal", row.get("n_cal_t"))
                    n_test = row.get("n_test", row.get("n_test_t"))
                    if int(n_cal) != t["cal"]["n"] or int(n_test) != t["test"]["n"]:
                        problems.append(f"{c} {key}: deploy.csv n_cal {n_cal} / n_test {n_test} != recorded "
                                        f"{t['cal']['n']} / {t['test']['n']}")
                deps.setdefault(key, {})[g] = {"n_cal": t["cal"]["n"], "n_val": t["val"]["n"], "n_test": t["test"]["n"],
                                               "test_first": t["test"]["first"], "test_last": t["test"]["last"],
                                               "cal_sha256": t["cal"]["sha256"], "val_sha256": t["val"]["sha256"],
                                               "test_sha256": t["test"]["sha256"],
                                               "train_sha256": t["train"]["sha256"], "pairs": pairs.get(key)}
    if len(settings) > 1:
        problems.append(f"rule / block differ: {sorted(map(str, settings))}")
    for key, per in deps.items():
        if len(per) != len(groups):
            problems.append(f"{key}: recorded in {len(per)} of {len(groups)} directories")
        for fld in ("train_sha256", "cal_sha256", "val_sha256", "test_sha256", "pairs"):
            vals = {v[fld] for v in per.values()}
            if len(vals) != 1 or None in vals or -1 in vals:
                problems.append(f"{key}: {fld} differs or missing across directories: {sorted(map(str, vals))}")
    rule, block = next(iter(settings)) if len(settings) == 1 else (None, None)
    return {"ok": not problems and bool(deps), "rule": rule, "block": block, "problems": problems,
            "deployments": deps}


# ----------------------------------------------------------------------------- CLI


def _emit(text: str, out: Path | None) -> None:
    sys.stdout.write(text)
    if out is not None:
        with out.open("a") as fh:
            fh.write(text)


def _cmd_compare(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="e20_timeorder.py compare")
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = compare_dirs(a.new, a.old)
    lines = [f"new {a.new}", f"old {a.old}"]
    for name, r in res.items():
        if not (r["present_new"] or r["present_old"]):
            continue
        if not (r["present_new"] and r["present_old"]):
            lines.append(f"{name}: present new {r['present_new']}, old {r['present_old']}")
            continue
        lines.append(f"{name}: rows new {r['rows_new']}, old {r['rows_old']}, keys equal {r['keys_equal']}, "
                     f"differing rows {r['rows_diff']}, cells {r['cells_diff']}, max rel {r['max_rel']:.3g}")
        if r["cols_only_new"] or r["cols_only_old"]:
            lines.append(f"  columns only new {r['cols_only_new']}, only old {r['cols_only_old']}")
    verdict = compare_verdict(res)
    lines.append(verdict)
    _emit("\n".join(lines) + "\n", a.out)
    return {"IDENTICAL": 0, "SAME FORMAT": 1}.get(verdict, 2)


def _cmd_check(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="e20_timeorder.py check")
    p.add_argument("dirs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = check_dirs(a.dirs)
    lines = [f"rule {res['rule']} block {res['block']}: {len(a.dirs)} directories"]
    for key, per in sorted(res["deployments"].items()):
        one = next(iter(per.values()))
        lines.append(f"{key}: n_cal {one['n_cal']}, n_val {one['n_val']}, n_test {one['n_test']} "
                     f"[{one['test_first']}, {one['test_last']}], test sha256 {one['test_sha256'][:12]}, valid pairs "
                     + ", ".join(f"{Path(d).name}={v['pairs']}" for d, v in per.items()))
    lines.extend(f"PROBLEM {x}" for x in res["problems"])
    lines.append("OK" if res["ok"] else "FAILED")
    _emit("\n".join(lines) + "\n", a.out)
    return 0 if res["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    """`run | compare | check ...` (see the module docstring).

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("run", "compare", "check"):
        sys.stdout.write((__doc__ or "") + "\n")
        return 0 if args and args[0] in ("-h", "--help") else 2
    if args[0] == "compare":
        return _cmd_compare(args[1:])
    if args[0] == "check":
        return _cmd_check(args[1:])
    return _cmd_run(args[1:])


if __name__ == "__main__":
    sys.exit(main())
