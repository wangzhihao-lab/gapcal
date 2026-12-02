"""E5 blocks, and the simple bases (E7 cheap driver: IDW, kNN, LR, KRG) rerun on them.

Specification: plan/E5_design.md sections 2.2, 6.1 and 6.2. The blocks depend only on the dataset, the hold-out scheme
and the deployment, never on the base, so the simple bases here and the deep backbones of code/e5_run.py are calibrated
and tested on the same steps and pair one to one (their numbers are compared inside E5 only, not with E7's):

* evaluation window [split, steps), split = floor(TRAIN_FRAC x steps) (uk_gate1.TRAIN_FRAC, the split of
  uk_gate1.sample_times), tiled from split with non-overlapping blocks of h = 24 steps (the window of IGNNK and KITS);
  a step is usable when at least half of O reports, a block when at least half of its steps are usable (decided on O
  only; the rule of e5_ignnk._eval_blocks and e5_kits._eval_blocks, i.e. of gate check 2);
* 42 calibration and 84 test blocks (about 1,000 and 2,000 steps), disjoint, drawn without replacement from the usable
  blocks with the generator stable_seed("e5-blocks", dataset, scheme, deployment) (the first 42 draws calibrate, the
  next 84 test); with fewer than 126 usable blocks both counts shrink in proportion, as in uk_gate1.sample_times
  (int(42 s) and int(84 s), s = usable / 126).

e5_block_times has the signature of e7_common.times and returns E7's train times (the same draw, so LR, the
semivariograms, the sigma floor and every fit of a deployment are E7's), the steps of the calibration blocks, no
validation times and the steps of the test blocks, block after block.

Run as a script, this file replaces e7_common.times by e5_block_times in its own process only (the pattern of
code/uk_e9.py: every E7 driver calls it as ec.times), adds its sha256 to the code hashes of config.json and runs
uk_e7.main with the Gamma-without-own-mechanism variants off (--variants-upto 0) and without the gate-1 identity check
(--gate1-csv with no file: gate check 1 used E7's times, not the blocks); both options are forced after the given
arguments. The outputs are E7's (metrics.csv, sites.csv, deploy.csv, timing.md, config.json; IDW, kNN, LR, KRG and
every cheap method of E7, CP-MDA-radius included). The only difference from E7 is the times. In particular the masks of
SCP-a and SCP-c stay per time step, as in E7 (a fresh random mask at every calibration step), whereas code/e5_run.py
draws one mask per calibration block for the deep backbones (they predict whole 24-step windows), so pools a and c are
built differently by the two drivers; pool b, Gamma and the targets are built alike.

Run (from the project root; one worker, BLAS 1 thread; the arguments are those of code/uk_e7.py):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/uk_e5_simple.py --data-dir data --out-dir runs/e5_simple_$STAMP \
    --log-file logs/e5_simple_$STAMP.log --datasets aqi36 --deploy-start 0 --deploy-end 30 \
    > logs/e5_simple_$STAMP.out 2>&1 &
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7_common as ec
import uk_e7
from uk_gate1 import TRAIN_FRAC, Dataset, stable_seed

__all__ = [
    "BLOCK_H",
    "BLOCK_MIN_STEPS",
    "FORCED_ARGS",
    "N_CAL_BLOCKS",
    "N_TEST_BLOCKS",
    "STEP_MIN_VALID",
    "block_steps",
    "e5_block_times",
    "e5_blocks",
    "e7_train_times",
    "eligible_blocks",
    "eval_split",
    "main",
    "register",
]

BLOCK_H = 24  # window of the official IGNNK and KITS (plan/E5_design.md 2.2)
N_CAL_BLOCKS = 42  # about 1,000 calibration steps
N_TEST_BLOCKS = 84  # about 2,000 test steps
STEP_MIN_VALID = 0.5  # a step is usable when at least this share of O reports (e5_ignnk._eval_blocks)
BLOCK_MIN_STEPS = 0.5  # a block is usable when at least this share of its steps is usable (e5_ignnk._eval_blocks)
FORCED_ARGS = ("--variants-upto", "0", "--gate1-csv")  # appended to the uk_e7 arguments (the last value wins)

_E7_TIMES = ec.times


def eval_split(ds: Dataset) -> int:
    """First step of the evaluation window, floor(TRAIN_FRAC x steps) (the split of uk_gate1.sample_times).

    Args:
        ds: Dataset (its name selects TRAIN_FRAC).

    Returns:
        The split step; the train window is [0, split).

    Raises:
        KeyError: If the dataset has no TRAIN_FRAC.
    """
    return int(np.floor(TRAIN_FRAC[ds.name] * ds.values.shape[0]))


def block_steps(starts: np.ndarray, h: int = BLOCK_H) -> np.ndarray:
    """Steps of h-step blocks.

    Args:
        starts: (n_blocks,) first steps.
        h: Block length.

    Returns:
        (n_blocks, h) int64 steps, one row per block.
    """
    return np.asarray(starts, dtype=np.int64).reshape(-1)[:, None] + np.arange(h, dtype=np.int64)[None, :]


def eligible_blocks(ds: Dataset, obs: np.ndarray, h: int = BLOCK_H) -> np.ndarray:
    """Usable blocks of the evaluation window: tiled from the split, at least half of their steps usable.

    A step is usable when at least STEP_MIN_VALID of O reports; only O's validity is read.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        h: Block length.

    Returns:
        Sorted starts of the usable blocks (a last partial block is never used).
    """
    split = eval_split(ds)
    n_t = ds.values.shape[0]
    step_ok = ds.valid[:, np.asarray(obs, dtype=int)].mean(axis=1) >= STEP_MIN_VALID
    starts = split + h * np.arange((n_t - split) // h, dtype=np.int64)
    if starts.size == 0:
        return starts
    return starts[step_ok[block_steps(starts, h)].mean(axis=1) >= BLOCK_MIN_STEPS]


def e5_blocks(ds: Dataset, obs: np.ndarray, scheme: str, i: int) -> tuple[np.ndarray, np.ndarray]:
    """Calibration and test blocks of deployment i (the same for every base).

    Args:
        ds: Dataset.
        obs: Observed sensors O of the deployment.
        scheme: Hold-out scheme.
        i: Deployment index.

    Returns:
        (cal_starts, test_starts), each sorted, disjoint: 42 and 84 blocks, or int(42 s) and int(84 s) with
        s = usable / 126 when fewer than 126 blocks are usable.

    Raises:
        ValueError: If too few blocks are usable for one calibration and one test block.
    """
    eligible = eligible_blocks(ds, obs)
    scale = min(1.0, eligible.size / (N_CAL_BLOCKS + N_TEST_BLOCKS))
    n_cal, n_test = int(N_CAL_BLOCKS * scale), int(N_TEST_BLOCKS * scale)
    if n_cal < 1 or n_test < 1:
        raise ValueError(f"{ds.name} {scheme} #{i}: {eligible.size} usable blocks of {BLOCK_H} steps are too few "
                         "for one calibration and one test block")
    rng = np.random.default_rng(stable_seed("e5-blocks", ds.name, scheme, i))
    pick = rng.choice(eligible, size=n_cal + n_test, replace=False)
    return np.sort(pick[:n_cal]), np.sort(pick[n_cal:])


def e7_train_times(ds: Dataset, obs: np.ndarray, scheme: str, i: int, cfg: ec.E7Config | None = None) -> np.ndarray:
    """E7's train times of deployment i (the first draw of e7_common.times, captured when this module was imported).

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings (default E7Config()).

    Returns:
        Sorted train times.
    """
    return _E7_TIMES(ds, obs, scheme, i, cfg or ec.E7Config())[0]


def e5_block_times(
    ds: Dataset, obs: np.ndarray, scheme: str, i: int, cfg: ec.E7Config | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """E7's train times with the steps of the E5 blocks (the signature of e7_common.times).

    Args:
        ds: Dataset.
        obs: Observed sensors O of the deployment.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings (default E7Config()).

    Returns:
        (ts_train, ts_cal, ts_val, ts_test): E7's train times; the steps of the calibration blocks; no validation
        times (empty); the steps of the test blocks. Each sorted (the blocks are sorted and do not overlap).

    Raises:
        ValueError: If too few blocks are usable (e5_blocks).
    """
    cal, test = e5_blocks(ds, obs, scheme, i)
    ts_train = e7_train_times(ds, obs, scheme, i, cfg)
    return ts_train, block_steps(cal).ravel(), np.zeros(0, dtype=np.int64), block_steps(test).ravel()


def register() -> None:
    """Use the block times in this process (e7_common.times) and hash this file with the code of config.json."""
    ec.times = e5_block_times
    name = Path(__file__).name
    if name not in uk_e7.CODE_FILES:
        uk_e7.CODE_FILES = (*uk_e7.CODE_FILES, name)


def main(argv: list[str] | None = None) -> None:
    """Switch to the block times, then run the E7 cheap driver with variants off and without the gate-1 check.

    Args:
        argv: Arguments of code/uk_e7.py (default sys.argv[1:]); FORCED_ARGS are appended.
    """
    register()
    args = list(sys.argv[1:] if argv is None else argv)
    uk_e7.main([*args, *FORCED_ARGS])


if __name__ == "__main__":
    main()
