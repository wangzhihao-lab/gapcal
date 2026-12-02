"""Data check of the theory assumptions A1 and M on the E7 deployments and pseudo-units (W4), design v1.

Specification: plan/assumption_check_design.md section 1 (questions Q1-Q4, readings fixed before the results) and
section 1.1 (v1: sensor-level Q2/Q3, the new Q2', the noise-aligned Q1); theory in
plan/theory_P1-P3.md section 3.1 (A1, M) and Theorems 1.1, 1.1', 3.3. Every deployment repeats the cheap E7 group
(code/uk_e7.py, run_deployment) with the same functions and seeds: deployment and times of gate check 1, LR, the
local semivariogram of KRG, the floor eps of sigma_hat, Gamma (250 static masks), the pseudo-units, the standardised
configurations, the matching (Ours-M: the k_u = 100 nearest pseudo-units; Ours-PAC: the nearest pseudo-unit of each
sensor, up to m = 50), the dominance count n_dom and flag = n_dom < 9. The residuals of the pseudo-units E7 uses come
from one ec.unit_residuals call on exactly E7's unit set; the other pseudo-units of Gamma (needed by Q2-Q4) come
from further calls (a unit's residuals depend only on its sensor, its mask and the times).

Bases KRG and LR, score abs, alpha in {0.05, 0.10, 0.15}; needed half-widths with e7_ours.needed_halfwidth,
pseudo-units on the calibration times, targets on the test times (as E7).

* Q1 (A1): randomised PIT U_0 = (#{Q_u < Q_0} + V (#{Q_u = Q_0} + 1)) / (k + 1), V ~ U(0, 1), of the target's
  Q_0 among the Q_u of its k_u = 100 Ours-M units, and the same among its Ours-PAC units (k = valid units); the
  matching distances h, D_1+ (e7_ours.onesided_dk), the Ours-PAC half-width q_hat (r-th smallest Q_u,
  r = ceil((1 - delta)(m + 1))) and pac_fail = Q_0 > q_hat (equivalent to an E7 location coverage below 1 - alpha).
  Two versions of Q_0 (design 1.1 item 4): the full one on all 2,000 test times (q0, pit_m, pit_pac, pac_fail; the
  check against E7's Ours-PAC) and the noise-aligned one on a fixed subset of 1,000 test times, as many as the
  calibration times of Q_u (q0_half, pit_m_half, pit_pac_half, pac_fail_half; the reading of Q1 uses it). Both
  versions use the same V draws.
* Q2' (design 1.1 item 3, Theorem 3.3(a)): per target the pseudo-units u with Phi(u) >= Phi_0 in sparse order (the
  rule and the raw coordinates of uk_e7.dominance_count, so their distinct sensors number exactly n_dom); of every
  sensor the one nearest to the target in the standardised space of the matching: m_dom units (m_dom = n_dom,
  checked in every deployment), k_dom of them with a valid Q_u. U_dom is the randomised PIT of Q_0 among their Q_u;
  q_dom the r-th smallest, r = ceil((1 - delta)(k_dom + 1)), delta = 0.1 (e7_ours.ours_pac_batch; +inf if
  r > k_dom, in particular m_dom < 9), and dom_fail = Q_0 > q_dom; pit_dom_half and dom_fail_half use q0_half.
* Q2, Q3 (M, Lipschitz): in every deployment each sparse-order component z = (log d1, log d5, -n_r) of the
  pseudo-units is cut at its 1/3 and 2/3 quantiles over the deployment's pseudo-units (a unit on a boundary goes
  to the lower bin; coinciding boundaries merge bins), giving at most 27 cells; cells with at least 30 units with a
  valid Q_u and at least 8 distinct sensors take part (design 1.1 item 1). Two levels, side by side in pairs.csv:
  the unit level (columns n_a, n_b, V, K, V_perm95, K_perm95: one value per unit, as in v0; a control) and the
  sensor level (columns sens_*: one value per distinct sensor of the cell, the median Q_u of its units there; the
  reading of Q2 and the L-hat of Q3 use it). For every pair of such cells K = sup_q |G_c - G_c'| (empirical CDFs);
  for comparable pairs c < c' (c' in no lower bin in every component and in a higher bin in one) the violation
  V = sup_q (G_c'(q) - G_c(q))_+; at alpha = 0.10 the 95% quantiles of V and K over 200 random relabellings of the
  pooled values of the pair (units, or sensor values); the distance of the cell centres (l2 norm of the difference
  of the cells' unit means of the configurations standardised as in the matching; shared by the two levels).
* Q4 (remark 1.4): inter-quartile range of Q_u(0.10) in the cells with at least 30 units (no sensor condition),
  from all calibration times and from a fixed random half of them.

Seeds: stable_seed (crc32, never hash()); new names start with "e7-assump-": "e7-assump-pit" (dataset, scheme,
deployment, base, alpha, m | pac | dom), "e7-assump-perm" (unit level) and "e7-assump-perm-sensor" (sensor level)
(dataset, scheme, deployment, base, cell_a, cell_b), "e7-assump-half" and "e7-assump-q0half" (dataset, scheme,
deployment).

Subcommands:
* run: writes in --out-dir, rewritten after every dataset x scheme block (--resume skips the deployments already in
  deploy.csv): targets.csv (deployment x target x base x alpha), cells.csv (deployment x base x alpha x non-empty
  cell; n_units, n_sensors, used), pairs.csv (deployment x base x alpha x pair of cells that take part; for a
  comparable pair cell_a is the denser), iqr.csv (deployment x base x cell with at least 30 units), deploy.csv (one
  row per deployment: sizes, seconds per step), config.json, timing.md, and failures.csv if a deployment failed.
* report: reads one or more run directories (a deployment found twice keeps the first) and writes the markdown
  tables of Q1, Q2, Q2', Q3, Q4 by dataset x scheme x base with the readings fixed in the design.

Run (from the project root; one process, BLAS 1 thread; --deploy-end is exclusive, default the design's count):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/e7_assumptions.py run --data-dir data --out-dir runs/e7_assump_$STAMP \
    --log-file logs/e7_assump_$STAMP.log --datasets aqi36 aqi437 metr_la pems_bay \
    > logs/e7_assump_$STAMP.out 2>&1 &
Report (from the project root; one or more run directories):
    .venv/bin/python -I code/e7_assumptions.py report \
    --runs runs/e7_assump_<stamp> --out evidence/E7_assumptions.md
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import platform
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7_common as ec
import e7_ours as eo
import uk_e7 as drv
from uk_gate1 import Dataset, stable_seed

__all__ = [
    "ALPHAS",
    "BASES",
    "PLAN_DEPLOYS",
    "DebugArrays",
    "DeploymentOutput",
    "KeptScores",
    "Prepared",
    "cell_bins",
    "cell_precedes",
    "deployment_cells",
    "dominance_units",
    "half_columns",
    "ks_pair",
    "ks_permutation",
    "ks_uniform",
    "load_runs",
    "main",
    "pair_stats",
    "prepare_deployment",
    "q0_half_columns",
    "randomized_pit",
    "run_deployment",
    "sensor_values",
    "target_rows",
    "tertile_bins",
    "write_outputs",
    "write_report",
    "write_timing",
]

logger = logging.getLogger(__name__)

ALPHAS = (0.05, 0.10, 0.15)
ALPHA_MAIN = 0.10  # level of the permutation test, of Q3 and Q4 (design 1)
BASES = ("krg", "lr")
SCORE = "abs"
K_U_PIT = drv.K_U_MAIN  # 100: the Ours-M units of the PIT
K_U_MATCH = max(drv.K_U_GRID)  # 200: the matching depth of E7 (first 100 are Ours-M)
N_PERM = 200
PERM_QUANTILE = 0.95
MIN_CELL_UNITS = 30
MIN_CELL_SENSORS = 8  # design 1.1 item 1: a cell of Q2/Q3 also needs this many distinct sensors
N_BINS = 3
PIT_TAIL = 0.9  # 1 - delta of the design
DELTA = 0.1
HALF_FRAC = 0.5
N_Q0_HALF = 1000  # test times of the noise-aligned Q_0 (design 1.1 item 4; = the calibration times of Q_u)
M_DOM_MIN = 9  # Q2' counts targets with m_dom >= 9 = ceil(1/delta) - 1 (design 1.1 item 3; = E7Config.m_min)
REST_CHUNK = 2000  # pseudo-units outside E7's set per unit_residuals call
SCHEMES = drv.SCHEMES
PLAN_DEPLOYS = {"aqi36": 100, "aqi437": 30, "metr_la": 20, "pems_bay": 20}  # per scheme (design 2)
KEY = ["dataset", "scheme", "deploy"]
COMPONENTS = ("d1", "d5", "nr")
TABLES = ("targets", "cells", "pairs", "iqr", "deploy")
STAGES = ("fit", "gamma_match", "dominance", "unit_residuals_e7", "unit_residuals_rest", "halfwidths", "targets",
          "target_rows", "cells", "total")
CODE_FILES = ("e7_assumptions.py", *drv.CODE_FILES)
ENV_THREADS = drv.ENV_THREADS
FAILURES = (ValueError, RuntimeError, IndexError, np.linalg.LinAlgError)


def alpha_tag(alpha: float) -> str:
    """Two-decimal label of a level (dictionary keys and seeds)."""
    return f"{alpha:.2f}"


# ----------------------------------------------------------------------------- statistics


def randomized_pit(q0: np.ndarray, q_units: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Randomised PIT of each target's needed half-width among the needed half-widths of its units.

    U_0 = (#{Q_u < Q_0} + V (#{Q_u = Q_0} + 1)) / (k + 1) with k the number of finite Q_u. If Q_0 and the k values
    are exchangeable, U_0 ~ U(0, 1) exactly, ties included.

    Args:
        q0: (n,) Q_0 of the targets (NaN: no valid test pair).
        q_units: (n, k_max) Q_u of the matched units (NaN: padding or a unit without valid residuals).
        v: (n,) independent U(0, 1) draws.

    Returns:
        (pit, k): (n,) U_0, NaN where Q_0 is NaN or k = 0, and (n,) k.

    Raises:
        ValueError: If the shapes do not agree.
    """
    q0 = np.asarray(q0, dtype=np.float64)
    qu = np.asarray(q_units, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if qu.ndim != 2 or qu.shape[0] != q0.size or v.shape != q0.shape:
        raise ValueError(f"shapes q0 {q0.shape}, q_units {qu.shape}, v {v.shape} do not agree")
    ok = np.isfinite(qu)
    k = ok.sum(axis=1)
    less = (ok & (qu < q0[:, None])).sum(axis=1)
    equal = (ok & (qu == q0[:, None])).sum(axis=1)
    pit = (less + v * (equal + 1)) / (k + 1)
    return np.where(np.isfinite(q0) & (k > 0), pit, np.nan), k


def ks_uniform(u: np.ndarray) -> float:
    """sup_u |F_hat(u) - u| of finite values in [0, 1] (NaN if there is none)."""
    x = np.sort(np.asarray(u, dtype=np.float64)[np.isfinite(u)])
    n = x.size
    if n == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - x), np.max(x - (i - 1) / n)))


def _pooled_labels(dense: np.ndarray, sparse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Labels (True: sparse cell) of the pooled values in sorted order and the ends of runs of tied values."""
    pooled = np.concatenate([np.asarray(dense, dtype=np.float64), np.asarray(sparse, dtype=np.float64)])
    order = np.argsort(pooled, kind="stable")
    s = pooled[order]
    last = np.r_[s[1:] != s[:-1], True]
    lab = np.zeros(pooled.size, dtype=bool)
    lab[np.asarray(dense).size :] = True
    return lab[order], last


def _ks_core(lab_sorted: np.ndarray, last: np.ndarray, n_sparse: int) -> tuple[np.ndarray, np.ndarray]:
    """V and K from labels in sorted order (last axis); the CDFs are compared at every distinct value."""
    n = lab_sorted.shape[-1]
    c_sparse = np.cumsum(lab_sorted, axis=-1, dtype=np.int64)[..., last]
    c_all = np.arange(1, n + 1)[last]
    diff = c_sparse / n_sparse - (c_all - c_sparse) / (n - n_sparse)
    return np.maximum(diff.max(axis=-1), 0.0), np.abs(diff).max(axis=-1)


def ks_pair(dense: np.ndarray, sparse: np.ndarray) -> tuple[float, float]:
    """Violation V = sup_q (G_sparse(q) - G_dense(q))_+ and distance K = sup_q |G_dense(q) - G_sparse(q)|.

    G are the empirical CDFs; with ties the CDFs are compared after all tied values (at the distinct values).

    Args:
        dense: Q_u of the denser cell c (non-empty, finite).
        sparse: Q_u of the sparser cell c' (non-empty, finite).

    Returns:
        (V, K).

    Raises:
        ValueError: If a sample is empty.
    """
    if np.asarray(dense).size == 0 or np.asarray(sparse).size == 0:
        raise ValueError("both samples must be non-empty")
    lab, last = _pooled_labels(dense, sparse)
    v, k = _ks_core(lab, last, np.asarray(sparse).size)
    return float(v), float(k)


def ks_permutation(
    dense: np.ndarray, sparse: np.ndarray, n_perm: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """V and K of n_perm random relabellings of the pooled units (group sizes kept).

    Args:
        dense: Q_u of the denser cell.
        sparse: Q_u of the sparser cell.
        n_perm: Number of permutations.
        rng: Generator.

    Returns:
        (V, K), each (n_perm,).

    Raises:
        ValueError: If a sample is empty or n_perm < 1.
    """
    if np.asarray(dense).size == 0 or np.asarray(sparse).size == 0 or n_perm < 1:
        raise ValueError("both samples must be non-empty and n_perm >= 1")
    lab, last = _pooled_labels(dense, sparse)
    perm = rng.permuted(np.tile(lab, (n_perm, 1)), axis=1)
    return _ks_core(perm, last, np.asarray(sparse).size)


def pair_stats(
    dense: np.ndarray, sparse: np.ndarray, comparable: bool, rng: np.random.Generator | None, n_perm: int = N_PERM
) -> tuple[float, float, float, float]:
    """V, K and their permutation 95% quantiles of one pair of cells (one level: units or sensor values).

    Args:
        dense: Values of cell_a (the denser cell of a comparable pair), non-empty and finite.
        sparse: Values of cell_b.
        comparable: Whether cell_a precedes cell_b; V and its threshold are NaN otherwise.
        rng: Generator of the n_perm relabellings of the pooled values, or None for no permutation test.
        n_perm: Number of permutations.

    Returns:
        (V, K, V_perm95, K_perm95); the thresholds are NaN without a generator.

    Raises:
        ValueError: If a sample is empty.
    """
    nan = float("nan")
    v, k = ks_pair(dense, sparse)
    v95 = k95 = nan
    if rng is not None:
        vp, kp = ks_permutation(dense, sparse, n_perm, rng)
        k95 = float(np.quantile(kp, PERM_QUANTILE))
        v95 = float(np.quantile(vp, PERM_QUANTILE)) if comparable else nan
    return (v if comparable else nan), k, v95, k95


def sensor_values(q: np.ndarray, sensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sensor-level values of one cell: the median Q_u of the units of every distinct sensor (design 1.1 item 1).

    The median follows np.median (the mean of the two middle values for an even count).

    Args:
        q: (n,) finite Q_u of the cell's units.
        sensor: (n,) own sensor of every unit.

    Returns:
        (values, sensors): one median per distinct sensor and the sensors, in increasing sensor order.

    Raises:
        ValueError: If q and sensor are not 1-D of one length or a value is not finite.
    """
    q = np.asarray(q, dtype=np.float64)
    s = np.asarray(sensor)
    if q.ndim != 1 or q.shape != s.shape:
        raise ValueError(f"q {q.shape} and sensor {s.shape} must be 1-D of one length")
    if not np.all(np.isfinite(q)):
        raise ValueError("sensor values need finite Q_u")
    if q.size == 0:
        return np.zeros(0), s[:0]
    order = np.lexsort((q, s))  # by sensor, then by Q_u
    qs, ss = q[order], s[order]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    counts = np.diff(np.r_[starts, ss.size])
    return 0.5 * (qs[starts + (counts - 1) // 2] + qs[starts + counts // 2]), ss[starts]


def tertile_bins(z: np.ndarray, n_bins: int = N_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Bins of one sparse-order component at its 1/n, ..., (n - 1)/n quantiles; coinciding boundaries merge.

    A value on a boundary goes to the lower bin; empty bins are dropped and the others renumbered 0, 1, ... in
    increasing order, so a higher bin is sparser.

    Args:
        z: (N,) values of the component over the deployment's pseudo-units.
        n_bins: Bins before merging.

    Returns:
        (labels, edges): (N,) bin of every value and the boundaries between consecutive non-empty bins.

    Raises:
        ValueError: If z is empty or not finite.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("tertile bins need finite values")
    edges = np.unique(np.quantile(z, np.arange(1, n_bins) / n_bins))
    raw = np.searchsorted(edges, z, side="left")
    present, labels = np.unique(raw, return_inverse=True)
    return labels.astype(int), edges[present[1:] - 1]


def cell_bins(z_sparse: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Tertile bins of the three sparse-order components (log d1, log d5, -n_r).

    Args:
        z_sparse: (N, 3) sparse-order coordinates of the pseudo-units (raw, not standardised).

    Returns:
        (labels, edges): (N, 3) bins and the boundaries of every component.

    Raises:
        ValueError: If z_sparse is not (N, 3).
    """
    z = np.asarray(z_sparse, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 3:
        raise ValueError(f"expected (N, 3) sparse-order coordinates, got {z.shape}")
    out = [tertile_bins(z[:, j]) for j in range(3)]
    return np.column_stack([lab for lab, _e in out]), tuple(e for _lab, e in out)


def _cell_id(labels: np.ndarray) -> np.ndarray:
    """Cell number 9 b_d1 + 3 b_d5 + b_nr of bin triples (N, 3)."""
    return labels[:, 0] * 9 + labels[:, 1] * 3 + labels[:, 2]


def _bins_of(cell: int) -> np.ndarray:
    """Bin triple of a cell number."""
    return np.array([cell // 9, (cell // 3) % 3, cell % 3])


def cell_precedes(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether cell a precedes cell b in sparse order: b in no lower bin in every component, higher in one.

    Args:
        a: (3,) bins of cell a.
        b: (3,) bins of cell b.

    Returns:
        True if a < b (b sparser).
    """
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.all(b >= a) and np.any(b > a))


def half_columns(n_cal: int, parts: tuple[object, ...], frac: float = HALF_FRAC) -> np.ndarray:
    """Fixed random half of the calibration times (column positions), seed stable_seed("e7-assump-half", *parts).

    Args:
        n_cal: Number of calibration times.
        parts: (dataset, scheme, deployment).
        frac: Share kept.

    Returns:
        Sorted column positions.
    """
    rng = np.random.default_rng(stable_seed("e7-assump-half", *parts))
    return np.sort(rng.choice(n_cal, size=round(frac * n_cal), replace=False))


def q0_half_columns(n_test: int, parts: tuple[object, ...], size: int = N_Q0_HALF) -> np.ndarray:
    """Fixed random subset of the test times for the noise-aligned Q_0 (design 1.1 item 4).

    Seed stable_seed("e7-assump-q0half", *parts); the subset depends only on the dataset, the scheme and the
    deployment (the same for both bases and every level).

    Args:
        n_test: Number of test times.
        parts: (dataset, scheme, deployment).
        size: Test times kept (N_Q0_HALF = 1,000, as many as the calibration times of Q_u).

    Returns:
        Sorted column positions into the test times, size distinct values.

    Raises:
        ValueError: If there are fewer than size test times.
    """
    if n_test < size:
        raise ValueError(f"{n_test} test times, the noise-aligned Q_0 needs {size}")
    rng = np.random.default_rng(stable_seed("e7-assump-q0half", *parts))
    return np.sort(rng.choice(n_test, size=size, replace=False))


def dominance_units(
    phi_t: np.ndarray, phi_u: np.ndarray, z_t: np.ndarray, z_u: np.ndarray, sensor: np.ndarray, chunk: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """Per target, the nearest dominating pseudo-unit of every sensor (Q2', design 1.1 item 3).

    u dominates the target v when Phi(u) >= Phi_0 in sparse order: the raw configurations (log d1, log d5, n_r)
    times uk_e7.SPARSE_SIGN satisfy z_u >= z_v in every component (ties count). This is the rule and the coordinates
    of uk_e7.dominance_count, so the number of distinct sensors among the dominating units, m_dom, equals n_dom. Of
    every such sensor the dominating unit nearest to v in the standardised configuration space of the matching
    (Euclidean, as e7_ours.match_targets; ties by pool order) is kept, whether or not its Q_u is valid.

    Args:
        phi_t: (n_t, 3) raw configurations of the targets.
        phi_u: (N_u, 3) raw configurations of the pseudo-units.
        z_t: (n_t, 3) configurations of the targets standardised as in the matching.
        z_u: (N_u, 3) configurations of the pseudo-units standardised as in the matching.
        sensor: (N_u,) own sensor of every pseudo-unit.
        chunk: Targets per block.

    Returns:
        (dom_idx, m_dom): (n_t, w) the selected units by increasing distance, -1 padded (w = max(1, max m_dom)),
        and (n_t,) int m_dom.

    Raises:
        ValueError: If the shapes do not agree.
    """
    zt = np.asarray(phi_t, dtype=np.float64) * drv.SPARSE_SIGN
    zp = np.asarray(phi_u, dtype=np.float64) * drv.SPARSE_SIGN
    sensor = np.asarray(sensor)
    if (zt.ndim != 2 or zp.ndim != 2 or zt.shape[1] != 3 or zp.shape[1] != 3 or np.shape(z_t) != zt.shape
            or np.shape(z_u) != zp.shape or sensor.shape != (zp.shape[0],)):
        raise ValueError(f"shapes phi_t {zt.shape}, phi_u {zp.shape}, z_t {np.shape(z_t)}, z_u {np.shape(z_u)}, "
                         f"sensor {sensor.shape} do not agree")
    nt = zt.shape[0]
    rows: list[np.ndarray] = []
    for c0 in range(0, nt, chunk):
        dom = np.all(zp[None, :, :] >= zt[c0 : c0 + chunk, None, :], axis=2)
        dmat = cdist(np.asarray(z_t, dtype=np.float64)[c0 : c0 + chunk], np.asarray(z_u, dtype=np.float64))
        for r in range(dom.shape[0]):
            cand = np.flatnonzero(dom[r])
            o = cand[np.argsort(dmat[r, cand], kind="stable")]
            _, first = np.unique(sensor[o], return_index=True)
            rows.append(o[np.sort(first)])
    m_dom = np.array([x.size for x in rows], dtype=int)
    dom_idx = np.full((nt, max(1, int(m_dom.max(initial=0)))), -1, dtype=int)
    for v, x in enumerate(rows):
        dom_idx[v, : x.size] = x
    return dom_idx, m_dom


# ----------------------------------------------------------------------------- one deployment, as E7


@dataclass(frozen=True)
class DebugArrays:
    """Arrays kept for the consistency tests (prepare_deployment(..., keep_arrays=True)).

    Attributes:
        abs_err: {base: (n_test, n_t) absolute test errors, NaN where keep is False}.
        keep: (n_test, n_t) valid test pairs (reading present and a valid neighbour, as E7).
        unit_res: Residuals of E7's unit set, rows in the order of Prepared.need.
    """

    abs_err: dict[str, np.ndarray]
    keep: np.ndarray
    unit_res: ec.UnitResiduals


@dataclass(frozen=True)
class KeptScores:
    """Arrays kept only for code/e8_predict.py (prepare_deployment(..., keep_scores=True); off by default).

    Attributes:
        scores: {base: (N_u, n_cal) float32 abs scores of every pseudo-unit on the calibration times}, rows in
            pseudo-unit id order (the order of Prepared.phi_u), NaN where a residual is invalid; the values the
            needed half-widths q_units are computed from.
        ts_cal: (n_cal,) calibration times.
        beta: LR coefficients of the deployment.
        cov: KRG covariance parameters (local scope).
        eps: Floor of sigma_hat.
    """

    scores: dict[str, np.ndarray]
    ts_cal: np.ndarray
    beta: np.ndarray
    cov: ec.CovParams
    eps: float


@dataclass(frozen=True)
class Prepared:
    """One deployment rebuilt as in E7, with the needed half-widths the checks use.

    Attributes:
        key: (dataset, scheme, deployment).
        unobs: (n_t,) targets T.
        obs: Observed sensors O.
        n_cal: Calibration times.
        n_test: Test times.
        phi_t: (n_t, 3) raw configurations (log d1, log d5, n_r) of the targets.
        phi_u: (N_u, 3) raw configurations of the pseudo-units.
        z_u: (N_u, 3) configurations of the pseudo-units standardised as in the matching.
        unit_sensor: (N_u,) own sensor of every pseudo-unit.
        m_idx: (n_t, <= 100) Ours-M units (nearest first).
        m_dist: (n_t, <= 100) their standardised distances.
        pac_idx: (n_t, m_max) Ours-PAC units, -1 padded.
        pac_dist: (n_t, m_max) their distances, NaN padded.
        m: (n_t,) number of Ours-PAC units.
        n_dom: (n_t,) dominance count.
        flag: (n_t,) n_dom < m_min.
        dom_idx: (n_t, w) the nearest dominating pseudo-unit of every sensor, by distance, -1 padded (Q2').
        m_dom: (n_t,) number of those units (= n_dom).
        d1_plus: (n_t,) one-sided distance D_1+ to the pool.
        need: Unit ids whose residuals E7 computes (one call, as E7).
        q_units: {(base, alpha tag): (N_u,) Q_u on the calibration times} (NaN: no valid residual).
        q_half: {base: (N_u,) Q_u(0.10) on the fixed half of the calibration times}.
        q_targets: {(base, alpha tag): (n_t,) Q_0 on all test times} (NaN: no valid pair).
        q_targets_half: {(base, alpha tag): (n_t,) Q_0 on the fixed 1,000 test times of q0_half_columns}.
        n_pairs: (n_t,) valid test pairs.
        n_pairs_half: (n_t,) valid test pairs among the fixed 1,000 test times.
        seconds: Seconds per step.
        debug: Arrays for the tests or None.
        kept: Arrays for code/e8_predict.py or None (KeptScores).
    """

    key: tuple[str, str, int]
    unobs: np.ndarray
    obs: np.ndarray
    n_cal: int
    n_test: int
    phi_t: np.ndarray
    phi_u: np.ndarray
    z_u: np.ndarray
    unit_sensor: np.ndarray
    m_idx: np.ndarray
    m_dist: np.ndarray
    pac_idx: np.ndarray
    pac_dist: np.ndarray
    m: np.ndarray
    n_dom: np.ndarray
    flag: np.ndarray
    dom_idx: np.ndarray
    m_dom: np.ndarray
    d1_plus: np.ndarray
    need: np.ndarray
    q_units: dict[tuple[str, str], np.ndarray]
    q_half: dict[str, np.ndarray]
    q_targets: dict[tuple[str, str], np.ndarray]
    q_targets_half: dict[tuple[str, str], np.ndarray]
    n_pairs: np.ndarray
    n_pairs_half: np.ndarray
    seconds: dict[str, float]
    debug: DebugArrays | None = None
    kept: KeptScores | None = None


def _fill_halfwidths(
    q_units: dict[tuple[str, str], np.ndarray], q_half: dict[str, np.ndarray], ids: np.ndarray,
    ur: ec.UnitResiduals, half: np.ndarray, scores_out: dict[str, np.ndarray] | None = None,
) -> None:
    """Write Q_u (all levels, all calibration times) and Q_u(0.10) on the half into the arrays at rows ids (and the
    scores into scores_out at rows ids when it is given)."""
    for base in BASES:
        res = ur.scores(base, SCORE)
        if scores_out is not None:
            scores_out[base][ids] = res
        s = np.sort(res, axis=1)  # as E7: sorted rows, NaN last; same Q
        for alpha in ALPHAS:
            q_units[(base, alpha_tag(alpha))][ids] = eo.needed_halfwidth(s, alpha)
        q_half[base][ids] = eo.needed_halfwidth(res[:, half], ALPHA_MAIN)


def prepare_deployment(
    ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, *, keep_arrays: bool = False, rest_chunk: int = REST_CHUNK,
    keep_scores: bool = False,
) -> Prepared:
    """Rebuild deployment i as in code/uk_e7.run_deployment and compute every needed half-width.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings with k_u = 100 (as the E7 driver).
        keep_arrays: Keep the test errors and E7's unit residuals (DebugArrays).
        rest_chunk: Pseudo-units outside E7's set per unit_residuals call.
        keep_scores: Keep the abs scores of every pseudo-unit on the calibration times and the fits (KeptScores;
            used only by code/e8_predict.py; nothing else changes).

    Returns:
        Prepared.

    Raises:
        RuntimeError: If the dominating sensors of a target do not number n_dom (they must, by construction).
        ValueError: If there are fewer than N_Q0_HALF test times.
    """
    sec: dict[str, float] = {}
    t0 = time.perf_counter()
    unobs, obs, _frac, _kc = ec.deployment(ds, scheme, i, cfg)
    ts_train, ts_cal, _ts_val, ts_test = ec.times(ds, obs, scheme, i, cfg)
    parts = (ds.name, scheme, i)
    beta = ec.train_lr(ds, obs, ts_train, cfg, parts)
    cov = ec.fit_semivariogram(ec.empirical_variogram(ds, obs, ts_train, cfg, "local"), ds.name)
    eps = ec.sigma_floor(ds, obs, ts_train, cfg)
    sec["fit"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    masks = ec.gamma_masks(ds, obs, cfg, parts)
    units = ec.pseudo_units(ds, obs, masks, cfg)
    tg = ec.target_geometry(ds, obs, unobs, cfg)
    st = eo.Standardizer.fit(units.phi_sph)
    z_pool, z_t = st.transform(units.phi_sph), st.transform(tg.phi_sph)
    mt = eo.match_targets(z_t, z_pool, units.sensor, dataclasses.replace(cfg, k_u=K_U_MATCH))
    sep_idx, _m_sep = eo.separated_pac(mt, units.sensor, unobs, ds.dist, ds.r_sph, cfg.m_max)
    n_dom = drv.dominance_count(tg.phi_sph, units.phi_sph, units.sensor)
    d1_plus, _dk_plus = eo.onesided_dk(z_t, z_pool, cfg.k_u)
    sec["gamma_match"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    dom_idx, m_dom = dominance_units(tg.phi_sph, units.phi_sph, z_t, z_pool, units.sensor)
    if not np.array_equal(m_dom, n_dom):
        raise RuntimeError(f"{parts}: dominating sensors {m_dom.tolist()} differ from n_dom {n_dom.tolist()}")
    sec["dominance"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    need = np.unique(np.concatenate([mt.m_idx.ravel(), mt.pac_idx[mt.pac_idx >= 0], sep_idx[sep_idx >= 0]]))
    ur = ec.unit_residuals(ds, obs, masks, need, ts_cal, cfg, beta, cov, eps=eps)
    sec["unit_residuals_e7"] = time.perf_counter() - t0

    n_u = len(units)
    half = half_columns(ts_cal.size, parts)
    q_units = {(b, alpha_tag(a)): np.full(n_u, np.nan) for b in BASES for a in ALPHAS}
    q_half = {b: np.full(n_u, np.nan) for b in BASES}
    scores_out = ({b: np.full((n_u, ts_cal.size), np.nan, dtype=np.float32) for b in BASES} if keep_scores
                  else None)
    t0 = time.perf_counter()
    _fill_halfwidths(q_units, q_half, need, ur, half, scores_out)
    t_hw = time.perf_counter() - t0
    rest = np.setdiff1d(np.arange(n_u), need, assume_unique=True)
    t_rest = 0.0
    for c0 in range(0, rest.size, rest_chunk):
        ids = rest[c0 : c0 + rest_chunk]
        t0 = time.perf_counter()
        ur_rest = ec.unit_residuals(ds, obs, masks, ids, ts_cal, cfg, beta, cov, eps=eps)
        t1 = time.perf_counter()
        _fill_halfwidths(q_units, q_half, ids, ur_rest, half, scores_out)
        t_rest += t1 - t0
        t_hw += time.perf_counter() - t1
    sec["unit_residuals_rest"] = t_rest
    sec["halfwidths"] = t_hw

    t0 = time.perf_counter()
    sp = ec.predict_static(ds, unobs, obs, ts_test, cfg, beta, cov, eps=eps)
    keep = sp.ok & ds.valid[ts_test][:, unobs]
    y_t = ds.values[ts_test][:, unobs]
    abs_err = {b: np.where(keep, np.abs(y_t - sp.preds[b]), np.nan) for b in BASES}
    q_targets = {(b, alpha_tag(a)): np.asarray(eo.needed_halfwidth(abs_err[b].T, a), dtype=np.float64)
                 for b in BASES for a in ALPHAS}
    cols = q0_half_columns(ts_test.size, parts)
    if ts_cal.size != cols.size:
        logger.warning("%s %s #%d: %d calibration times, the noise-aligned Q_0 uses %d test times", *parts,
                       ts_cal.size, cols.size)
    q_targets_half = {(b, alpha_tag(a)): np.asarray(eo.needed_halfwidth(abs_err[b][cols].T, a), dtype=np.float64)
                      for b in BASES for a in ALPHAS}
    sec["targets"] = time.perf_counter() - t0

    k_m = min(K_U_PIT, mt.m_idx.shape[1])
    debug = DebugArrays(abs_err=abs_err, keep=keep, unit_res=ur) if keep_arrays else None
    kept = (KeptScores(scores=scores_out, ts_cal=ts_cal, beta=beta, cov=cov, eps=eps)
            if scores_out is not None else None)
    return Prepared(
        key=parts, unobs=unobs, obs=obs, n_cal=int(ts_cal.size), n_test=int(ts_test.size), phi_t=tg.phi_sph,
        phi_u=units.phi_sph, z_u=z_pool, unit_sensor=units.sensor, m_idx=mt.m_idx[:, :k_m].copy(),
        m_dist=mt.m_dist[:, :k_m].copy(), pac_idx=mt.pac_idx, pac_dist=mt.pac_dist, m=mt.m, n_dom=n_dom,
        flag=n_dom < cfg.m_min, dom_idx=dom_idx, m_dom=m_dom, d1_plus=d1_plus, need=need, q_units=q_units,
        q_half=q_half, q_targets=q_targets, q_targets_half=q_targets_half, n_pairs=keep.sum(axis=0),
        n_pairs_half=keep[cols].sum(axis=0), seconds=sec, debug=debug, kept=kept,
    )


def _key_cols(key: tuple[str, str, int]) -> dict[str, object]:
    """Key columns of a deployment."""
    return {"dataset": key[0], "scheme": key[1], "deploy": key[2]}


def target_rows(prep: Prepared, cfg: ec.E7Config) -> pd.DataFrame:
    """Q1 and Q2' rows: one per target x base x alpha.

    Q1: configuration, Q_0 (all test times and the noise-aligned 1,000), the PITs among the Ours-M and the Ours-PAC
    units, h, n_dom, flag, the Ours-PAC half-width q_hat and pac_fail. Q2': m_dom, k_dom, the PIT among the
    dominating units, q_dom and dom_fail. The half versions use the same V draws as the full ones.

    Args:
        prep: Prepared deployment.
        cfg: E7 settings (delta, m_min).

    Returns:
        DataFrame (columns: key, sensor, base, alpha, log_d1, log_d5, n_r, n_pairs, n_pairs_half, q0, q0_half,
        pit_m, pit_m_half, k_m, pit_pac, pit_pac_half, k_pac, m, h_m, h_pac_max, h_pac_median, d1_plus, n_dom, flag,
        q_pac, pac_fail, pac_fail_half, m_dom, k_dom, pit_dom, pit_dom_half, q_dom, dom_fail, dom_fail_half).
    """
    name, scheme, i = prep.key
    nt = prep.unobs.size
    h_m = prep.m_dist[:, K_U_PIT - 1] if prep.m_dist.shape[1] >= K_U_PIT else np.full(nt, np.inf)
    h_max = np.full(nt, np.nan)
    h_med = np.full(nt, np.nan)
    for v in range(nt):
        d = prep.pac_dist[v][prep.pac_idx[v] >= 0]
        if d.size:
            h_max[v], h_med[v] = float(d.max()), float(np.median(d))
    frames: list[pd.DataFrame] = []
    for base in BASES:
        for alpha in ALPHAS:
            at = alpha_tag(alpha)
            q0 = prep.q_targets[(base, at)]
            q0h = prep.q_targets_half[(base, at)]
            qu = prep.q_units[(base, at)]
            q_m_units = qu[prep.m_idx]
            q_pac_units = np.where(prep.pac_idx >= 0, qu[np.maximum(prep.pac_idx, 0)], np.nan)
            q_dom_units = np.where(prep.dom_idx >= 0, qu[np.maximum(prep.dom_idx, 0)], np.nan)
            v_m = np.random.default_rng(stable_seed("e7-assump-pit", name, scheme, i, base, at, "m")).random(nt)
            v_p = np.random.default_rng(stable_seed("e7-assump-pit", name, scheme, i, base, at, "pac")).random(nt)
            v_d = np.random.default_rng(stable_seed("e7-assump-pit", name, scheme, i, base, at, "dom")).random(nt)
            pit_m, k_m = randomized_pit(q0, q_m_units, v_m)
            pit_p, k_p = randomized_pit(q0, q_pac_units, v_p)
            pit_d, k_d = randomized_pit(q0, q_dom_units, v_d)
            pit_m_h, _ = randomized_pit(q0h, q_m_units, v_m)
            pit_p_h, _ = randomized_pit(q0h, q_pac_units, v_p)
            pit_d_h, _ = randomized_pit(q0h, q_dom_units, v_d)
            q_hat = eo.ours_pac_batch(qu, prep.pac_idx, cfg.delta)
            q_dom = eo.ours_pac_batch(qu, prep.dom_idx, cfg.delta)
            frames.append(pd.DataFrame({
                **_key_cols(prep.key), "sensor": prep.unobs, "base": base, "alpha": alpha,
                "log_d1": prep.phi_t[:, 0], "log_d5": prep.phi_t[:, 1], "n_r": prep.phi_t[:, 2],
                "n_pairs": prep.n_pairs, "n_pairs_half": prep.n_pairs_half, "q0": q0, "q0_half": q0h,
                "pit_m": pit_m, "pit_m_half": pit_m_h, "k_m": k_m, "pit_pac": pit_p, "pit_pac_half": pit_p_h,
                "k_pac": k_p, "m": prep.m, "h_m": h_m, "h_pac_max": h_max, "h_pac_median": h_med,
                "d1_plus": prep.d1_plus, "n_dom": prep.n_dom, "flag": prep.flag, "q_pac": q_hat,
                "pac_fail": np.isfinite(q0) & (q0 > q_hat), "pac_fail_half": np.isfinite(q0h) & (q0h > q_hat),
                "m_dom": prep.m_dom, "k_dom": k_d, "pit_dom": pit_d, "pit_dom_half": pit_d_h, "q_dom": q_dom,
                "dom_fail": np.isfinite(q0) & (q0 > q_dom), "dom_fail_half": np.isfinite(q0h) & (q0h > q_dom),
            }))
    return pd.concat(frames, ignore_index=True)


def _iqr(x: np.ndarray) -> float:
    """Inter-quartile range (linear quantiles)."""
    q25, q75 = np.quantile(x, [0.25, 0.75])
    return float(q75 - q25)


def deployment_cells(
    key: tuple[str, str, int], phi_u: np.ndarray, z_u: np.ndarray, sensor: np.ndarray,
    q_units: dict[tuple[str, str], np.ndarray], q_half: dict[str, np.ndarray], *, n_perm: int = N_PERM,
    min_units: int = MIN_CELL_UNITS, min_sensors: int = MIN_CELL_SENSORS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Q2-Q4 of one deployment: the cells of the pseudo-units, every pair of cells that take part, the IQRs.

    A cell takes part in Q2/Q3 (column used) if it has at least min_units units with a valid Q_u and at least
    min_sensors distinct sensors among them; a pair row holds the unit level (n_a, n_b, V, K, V_perm95, K_perm95)
    and the sensor level (sens_n_a, sens_n_b, sens_V, sens_K, sens_V_perm95, sens_K_perm95: one value per sensor,
    sensor_values) side by side. Q4 (iqr) keeps the v0 condition: at least min_units units, no sensor condition.

    Args:
        key: (dataset, scheme, deployment) (also part of the permutation seeds).
        phi_u: (N_u, 3) raw configurations (log d1, log d5, n_r) of the pseudo-units.
        z_u: (N_u, 3) the same standardised as in the matching (cell centres).
        sensor: (N_u,) own sensor of every pseudo-unit.
        q_units: {(base, alpha tag): (N_u,) Q_u} for BASES x ALPHAS.
        q_half: {base: (N_u,) Q_u(0.10) on the half of the calibration times}.
        n_perm: Permutations per pair and level at alpha = 0.10.
        min_units: Cells with fewer units with a valid Q_u take no part.
        min_sensors: Cells with fewer distinct sensors among those units take no part in Q2/Q3.

    Returns:
        (cells, pairs, iqr) DataFrames.
    """
    name, scheme, i = key
    kc = _key_cols(key)
    labels, edges = cell_bins(np.asarray(phi_u, dtype=np.float64) * drv.SPARSE_SIGN)
    cell = _cell_id(labels)
    ids = np.unique(cell)
    extra = {**{f"edges_{c}": ";".join(f"{x:.6g}" for x in e) for c, e in zip(COMPONENTS, edges, strict=True)},
             **{f"n_bins_{c}": int(labels[:, j].max()) + 1 for j, c in enumerate(COMPONENTS)}}
    cell_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    iqr_rows: list[dict[str, object]] = []
    nan = float("nan")
    for base in BASES:
        for alpha in ALPHAS:
            q = q_units[(base, alpha_tag(alpha))]
            members = {int(c): np.flatnonzero((cell == c) & np.isfinite(q)) for c in ids}
            sens = {c: sensor_values(q[mem], sensor[mem])[0] for c, mem in members.items()}
            used = [c for c, mem in members.items() if mem.size >= min_units and sens[c].size >= min_sensors]
            for c, mem in members.items():
                qc = q[mem]
                qs = np.quantile(qc, [0.1, 0.25, 0.5, 0.75, 0.9]) if mem.size else np.full(5, np.nan)
                ctr = z_u[mem].mean(axis=0) if mem.size else np.full(3, np.nan)
                b = _bins_of(c)
                cell_rows.append({
                    **kc, "base": base, "alpha": alpha, "cell": c, "bin_d1": int(b[0]), "bin_d5": int(b[1]),
                    "bin_nr": int(b[2]), "n_units": int(mem.size), "n_sensors": int(sens[c].size),
                    "used": c in used, "z_log_d1": ctr[0], "z_log_d5": ctr[1], "z_n_r": ctr[2],
                    "q10": qs[0], "q25": qs[1], "q50": qs[2], "q75": qs[3], "q90": qs[4], **extra,
                })
            main = math.isclose(alpha, ALPHA_MAIN)
            for pos, c1 in enumerate(used):
                for c2 in used[pos + 1 :]:
                    # a comparable pair is stored as (denser, sparser); an incomparable one in cell order
                    ca, cb = (c2, c1) if cell_precedes(_bins_of(c2), _bins_of(c1)) else (c1, c2)
                    comparable = cell_precedes(_bins_of(ca), _bins_of(cb))
                    xa, xb = q[members[ca]], q[members[cb]]
                    rng_u = rng_s = None
                    if main:
                        rng_u = np.random.default_rng(stable_seed("e7-assump-perm", name, scheme, i, base, ca, cb))
                        rng_s = np.random.default_rng(stable_seed("e7-assump-perm-sensor", name, scheme, i, base,
                                                                  ca, cb))
                    v, k, v95, k95 = pair_stats(xa, xb, comparable, rng_u, n_perm)
                    sv, sk, sv95, sk95 = pair_stats(sens[ca], sens[cb], comparable, rng_s, n_perm)
                    pair_rows.append({
                        **kc, "base": base, "alpha": alpha, "cell_a": ca, "cell_b": cb, "comparable": comparable,
                        "n_a": int(xa.size), "n_b": int(xb.size), "V": v, "K": k, "V_perm95": v95, "K_perm95": k95,
                        "sens_n_a": int(sens[ca].size), "sens_n_b": int(sens[cb].size), "sens_V": sv, "sens_K": sk,
                        "sens_V_perm95": sv95, "sens_K_perm95": sk95,
                        "center_dist": float(np.linalg.norm(z_u[members[ca]].mean(axis=0)
                                                            - z_u[members[cb]].mean(axis=0))),
                    })
        qf, qh = q_units[(base, alpha_tag(ALPHA_MAIN))], q_half[base]
        ok = np.isfinite(qf) & np.isfinite(qh)
        for c in ids:
            mem = np.flatnonzero((cell == c) & ok)
            if mem.size < min_units:
                continue
            i_full, i_half = _iqr(qf[mem]), _iqr(qh[mem])
            b = _bins_of(int(c))
            iqr_rows.append({**kc, "base": base, "cell": int(c), "bin_d1": int(b[0]), "bin_d5": int(b[1]),
                             "bin_nr": int(b[2]), "n_units": int(mem.size), "iqr_full": i_full, "iqr_half": i_half,
                             "ratio": i_full / i_half if i_half > 0 else nan})
    return pd.DataFrame(cell_rows), pd.DataFrame(pair_rows), pd.DataFrame(iqr_rows)


@dataclass(frozen=True)
class DeploymentOutput:
    """Rows of one deployment.

    Attributes:
        targets: targets.csv rows.
        cells: cells.csv rows.
        pairs: pairs.csv rows.
        iqr: iqr.csv rows.
        deploy: deploy.csv row.
    """

    targets: pd.DataFrame
    cells: pd.DataFrame
    pairs: pd.DataFrame
    iqr: pd.DataFrame
    deploy: dict[str, object]


def run_deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config) -> DeploymentOutput:
    """One deployment: rebuild it as E7, then the Q1 rows, the cells, the pairs and the IQRs (timed).

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings with k_u = 100.

    Returns:
        DeploymentOutput.
    """
    t_all = time.perf_counter()
    load1 = os.getloadavg()[0]
    prep = prepare_deployment(ds, scheme, i, cfg)
    sec = dict(prep.seconds)
    t0 = time.perf_counter()
    targets = target_rows(prep, cfg)
    sec["target_rows"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cells, pairs, iqr = deployment_cells(prep.key, prep.phi_u, prep.z_u, prep.unit_sensor, prep.q_units, prep.q_half)
    sec["cells"] = time.perf_counter() - t0
    sec["total"] = time.perf_counter() - t_all
    n_used = n_cmp = 0
    if len(cells):
        n_used = int(cells.loc[(cells["base"] == "krg") & np.isclose(cells["alpha"], ALPHA_MAIN), "used"].sum())
    if len(pairs):
        n_cmp = int(pairs.loc[(pairs["base"] == "krg") & np.isclose(pairs["alpha"], ALPHA_MAIN), "comparable"].sum())
    deploy = {**_key_cols(prep.key), "n_unobserved": int(prep.unobs.size), "n_observed": int(prep.obs.size),
              "n_units": int(prep.phi_u.shape[0]), "n_units_e7": int(prep.need.size), "n_cal_t": prep.n_cal,
              "n_test_t": prep.n_test, "n_cells_used_krg": n_used, "n_pairs_comparable_krg": n_cmp,
              "load1_start": load1, **{f"sec_{k}": sec.get(k, 0.0) for k in STAGES}}
    t = targets[(targets["base"] == "krg") & np.isclose(targets["alpha"], ALPHA_MAIN)]
    t_dom = t[t["m_dom"] >= M_DOM_MIN]
    logger.info("%s %s #%d |T|=%d N_u=%d (E7 %d) cells %d comparable pairs %d | KRG a=0.10 Pr(U>0.9) M %.3f "
                "(aligned %.3f) PAC %.3f, PAC fail %.3f (aligned %.3f), dom_fail %.3f over %d | %.1fs (residuals "
                "%.1f + %.1f, cells %.1f)", *prep.key, prep.unobs.size, prep.phi_u.shape[0], prep.need.size, n_used,
                n_cmp, float(np.mean(t["pit_m"] > PIT_TAIL)), float(np.mean(t["pit_m_half"] > PIT_TAIL)),
                float(np.mean(t["pit_pac"] > PIT_TAIL)), float(t["pac_fail"].mean()), float(t["pac_fail_half"].mean()),
                _share(t_dom["dom_fail"]), len(t_dom), sec["total"], sec["unit_residuals_e7"],
                sec["unit_residuals_rest"], sec["cells"])
    return DeploymentOutput(targets=targets, cells=cells, pairs=pairs, iqr=iqr, deploy=deploy)


# ----------------------------------------------------------------------------- outputs and timing


def write_outputs(out_dir: Path, frames: dict[str, list[pd.DataFrame]], failures: list[dict[str, object]]) -> None:
    """Rewrite targets.csv, cells.csv, pairs.csv, iqr.csv, deploy.csv (and failures.csv) from all frames so far.

    Args:
        out_dir: Output directory.
        frames: {table: frames} for TABLES.
        failures: One dict per failed deployment not done since.
    """
    for name in TABLES:
        parts = [f for f in frames[name] if len(f)]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(out_dir / f"{name}.csv", index=False, float_format="%.10g")
    if failures:
        pd.DataFrame(failures).to_csv(out_dir / "failures.csv", index=False)


def _md(x: float | np.floating | np.integer | None, digits: int = 1) -> str:
    """Number cell (– for missing or not finite)."""
    if x is None:
        return "–"
    v = float(x)
    return f"{v:.{digits}f}" if np.isfinite(v) else "–"


def write_timing(out_dir: Path, dep: pd.DataFrame) -> None:
    """timing.md: seconds per step of every deployment, means per dataset x scheme, projection to the design's run.

    Args:
        out_dir: Output directory.
        dep: Deployment table (deploy.csv).
    """
    lab = {"fit": "fit", "gamma_match": "Γ, matching, n_dom, D1+", "dominance": "dominant unit (Q2′)",
           "unit_residuals_e7": "pseudo-unit residuals (same batch as E7)",
           "unit_residuals_rest": "other pseudo-unit residuals", "halfwidths": "required half-widths", "targets": "target predictions and Q_0",
           "target_rows": "PIT", "cells": "cells, V/K, permutations", "total": "total"}
    lines = ["# E7 assumption checks: seconds per deployment and projection to the full run (generated by the script)", "",
             f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; one process, BLAS 1 thread; `load1` is the 1-minute load when the deployment started.",
             "", "## 1. Seconds per step of each deployment", "",
             "| dataset | hold-out | deployment | \\|T\\| | \\|O\\| | pseudo-units | used by E7 | load1 | "
             + " | ".join(lab[s] for s in STAGES) + " |", "|" + "---|" * (8 + len(STAGES))]
    for _, r in dep.iterrows():
        lines.append(f"| {r['dataset']} | {r['scheme']} | {r['deploy']} | {r['n_unobserved']} | {r['n_observed']} | "
                     f"{r['n_units']} | {r['n_units_e7']} | {_md(r['load1_start'], 2)} | "
                     + " | ".join(_md(r[f"sec_{s}"], 2) for s in STAGES) + " |")
    lines += ["", "## 2. Mean of each dataset × hold-out", "", "| dataset | hold-out | runs | mean pseudo-units | s/run | s/1000 pseudo-units |",
              "|---|---|---|---|---|---|"]
    per: dict[str, list[float]] = {}
    for (name, scheme), g in dep.groupby(["dataset", "scheme"], sort=False):
        per.setdefault(str(name), []).append(float(g["sec_total"].mean()))
        lines.append(f"| {name} | {scheme} | {len(g)} | {_md(g['n_units'].mean(), 0)} | {_md(g['sec_total'].mean())} "
                     f"| {_md(1000.0 * (g['sec_total'] / g['n_units']).mean(), 2)} |")
    lines += ["", "## 3. Projection to the full run (deployments per hold-out as in design section 2; datasets measured on some hold-outs only use the mean of the measured hold-outs)", "",
              "| dataset | deployments per hold-out | CPU hours |", "|---|---|---|"]
    tot = 0.0
    for name, secs in per.items():
        n_dep = PLAN_DEPLOYS.get(name, 0)
        hours = float(np.mean(secs)) * len(SCHEMES) * n_dep / 3600.0
        tot += hours
        lines.append(f"| {name} | {n_dep} | {_md(hours, 2)} |")
    lines += [f"| total | | {_md(tot, 2)} |", ""]
    (out_dir / "timing.md").write_text("\n".join(lines) + "\n")


def _sha256(path: Path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment(data_dir: Path, names: list[str]) -> dict[str, object]:
    """Versions, thread variables and sha256 of the inputs and of the code."""
    inputs = {}
    for name in names:
        for path in (data_dir / "clean" / f"{name}.npz", data_dir / "clean" / f"{name}_road.npz"):
            if path.exists():
                inputs[path.name] = _sha256(path)
    code_dir = Path(__file__).resolve().parent
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__,
        "env": {k: os.environ.get(k) for k in ENV_THREADS}, "input_sha256": inputs,
        "code_sha256": {f: _sha256(code_dir / f) for f in CODE_FILES if (code_dir / f).exists()},
    }


def _cmd_run(args: argparse.Namespace) -> None:
    """The run subcommand."""
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    cfg = dataclasses.replace(ec.E7Config(), k_u=K_U_PIT)
    frames: dict[str, list[pd.DataFrame]] = {name: [] for name in TABLES}
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        for name in TABLES:
            path = args.out_dir / f"{name}.csv"
            if path.exists():
                frames[name].append(pd.read_csv(path))
        done = {(str(r.dataset), str(r.scheme), int(r.deploy)) for r in frames["deploy"][0].itertuples()}
        if (args.out_dir / "failures.csv").exists():
            failures = [r for r in pd.read_csv(args.out_dir / "failures.csv").to_dict("records")
                        if (str(r["dataset"]), str(r["scheme"]), int(r["deploy"])) not in done]
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    command = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    snapshot = {
        "config": dataclasses.asdict(cfg),
        "check": {"design": "plan/assumption_check_design.md v1 (section 1.1)", "alphas": list(ALPHAS),
                  "alpha_main": ALPHA_MAIN, "bases": list(BASES), "score": SCORE,
                  "k_u_pit": K_U_PIT, "k_u_match": K_U_MATCH, "m_max_pac": cfg.m_max, "delta": cfg.delta,
                  "n_dom_min": cfg.m_min, "m_dom_min": M_DOM_MIN, "n_perm": N_PERM, "perm_quantile": PERM_QUANTILE,
                  "min_cell_units": MIN_CELL_UNITS, "min_cell_sensors": MIN_CELL_SENSORS,
                  "sensor_value": "median Q_u of the sensor's units in the cell", "n_bins": N_BINS,
                  "pit_tail": PIT_TAIL, "half_frac": HALF_FRAC, "n_q0_half": N_Q0_HALF,
                  "plan_deploys": PLAN_DEPLOYS, "cell_units": "all pseudo-units of Gamma",
                  "seeds": ["e7-assump-pit (m, pac, dom)", "e7-assump-perm", "e7-assump-perm-sensor",
                            "e7-assump-half", "e7-assump-q0half"]},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": command, "environment": _environment(args.data_dir, args.datasets),
    }
    (args.out_dir / "config.json").write_text(json.dumps(snapshot, indent=2, default=str))
    logger.info("E7 assumption check -> %s; datasets %s; schemes %s; deployments %d..%s", args.out_dir,
                args.datasets, args.schemes, args.deploy_start, "plan" if args.deploy_end is None else args.deploy_end - 1)
    for name in args.datasets:
        ds = ec.load(args.data_dir, name, cfg)
        end = PLAN_DEPLOYS[name] if args.deploy_end is None else args.deploy_end
        for scheme in args.schemes:
            for i in range(args.deploy_start, end):
                if (name, scheme, i) in done:
                    continue
                try:
                    out = run_deployment(ds, scheme, i, cfg)
                except FAILURES as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "error": repr(exc)})
                    continue
                for tab in ("targets", "cells", "pairs", "iqr"):
                    frames[tab].append(getattr(out, tab))
                frames["deploy"].append(pd.DataFrame([out.deploy]))
                done.add((name, scheme, i))
            failures = [f for f in failures if (str(f["dataset"]), str(f["scheme"]), int(f["deploy"])) not in done]
            write_outputs(args.out_dir, frames, failures)
            if frames["deploy"]:
                write_timing(args.out_dir, pd.concat(frames["deploy"], ignore_index=True))
        del ds
    logger.info("done: %d deployments, %d failures -> %s", len(done), len(failures), args.out_dir)


# ----------------------------------------------------------------------------- report


def load_runs(run_dirs: list[Path]) -> dict[str, pd.DataFrame]:
    """Concatenate the tables of several run directories; a deployment found in more than one keeps the first.

    Args:
        run_dirs: Run directories (each with targets.csv, cells.csv, pairs.csv, iqr.csv).

    Returns:
        {table: DataFrame} for targets, cells, pairs, iqr (empty frames for missing files).

    Raises:
        FileNotFoundError: If no run directory has a targets.csv.
    """
    owner: dict[tuple[str, str, int], int] = {}
    loaded: list[dict[str, pd.DataFrame]] = []
    for r, d in enumerate(run_dirs):
        tabs = {name: pd.read_csv(d / f"{name}.csv") if (d / f"{name}.csv").exists() else pd.DataFrame()
                for name in ("targets", "cells", "pairs", "iqr")}
        loaded.append(tabs)
        if tabs["targets"].empty:
            continue
        for key in tabs["targets"][KEY].drop_duplicates().itertuples(index=False):
            k = (str(key[0]), str(key[1]), int(key[2]))
            if k in owner:
                logger.warning("%s %s #%d is in %s and %s; keeping the first", *k, run_dirs[owner[k]], d)
            else:
                owner[k] = r
    if not owner:
        raise FileNotFoundError(f"no targets.csv in {[str(d) for d in run_dirs]}")
    out: dict[str, pd.DataFrame] = {}
    for name in ("targets", "cells", "pairs", "iqr"):
        parts = []
        for r, tabs in enumerate(loaded):
            f = tabs[name]
            if f.empty:
                continue
            own = [owner.get((str(a), str(b), int(c))) == r for a, b, c in zip(f["dataset"], f["scheme"], f["deploy"],
                                                                                 strict=True)]
            parts.append(f[np.asarray(own, dtype=bool)])
        out[name] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out


def _ordered(values: pd.Series, order: tuple[str, ...]) -> list[str]:
    """Distinct values in the given order, unknown ones sorted at the end."""
    present = set(values.astype(str))
    return [v for v in order if v in present] + sorted(present - set(order))


def _groups(t: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(dataset, scheme, base) present in a targets table, in the report order."""
    out = []
    for name in _ordered(t["dataset"], tuple(PLAN_DEPLOYS)):
        sub = t[t["dataset"] == name]
        for scheme in _ordered(sub["scheme"], SCHEMES):
            for base in _ordered(sub[sub["scheme"] == scheme]["base"], BASES):
                out.append((name, scheme, base))
    return out


def _sel(df: pd.DataFrame, name: str, scheme: str, base: str, alpha: float | None = None) -> pd.DataFrame:
    """Rows of one dataset x scheme x base (and level)."""
    if df.empty:
        return df
    m = (df["dataset"] == name) & (df["scheme"] == scheme) & (df["base"] == base)
    if alpha is not None:
        m &= np.isclose(df["alpha"], alpha)
    return df[m]


def _share(x: pd.Series | np.ndarray) -> float:
    """Share of True (NaN if empty)."""
    a = np.asarray(x, dtype=bool)
    return float(a.mean()) if a.size else float("nan")


def _tail(pit: pd.Series) -> float:
    """Pr(U > 0.9) over finite PITs."""
    u = np.asarray(pit, dtype=np.float64)
    u = u[np.isfinite(u)]
    return float(np.mean(u > PIT_TAIL)) if u.size else float("nan")


def _q1_reading(p: float) -> str:
    """Reading of Q1 fixed in design 1 (applied to the noise-aligned version, design 1.1 item 4)."""
    if not np.isfinite(p):
        return "–"
    if p <= 0.12:
        return "≤ 0.12: theory written as is, report this number"
    if p <= 0.20:
        return "0.12–0.20: theory unchanged, report the slack"
    return "> 0.20: the PAC guarantee fails in this cell; unfreeze the theory, for the authors to decide"


def _q2_reading(share: float, excess: float) -> str:
    """Reading of Q2 fixed in design 1.1 item 2 (sensor level): share <= 0.10 and max (V - V_95)_+ <= 0.1."""
    if not (np.isfinite(share) and np.isfinite(excess)):
        return "–"
    return "compatible" if share <= 0.10 and excess <= 0.1 else "exceeds"


def _dom_reading(p: float) -> str:
    """Reading of Q2' fixed in design 1.1 item 3 (dom_fail rate of the targets with m_dom >= 9)."""
    if not np.isfinite(p):
        return "–"
    if p <= 0.12:
        return "≤ 0.12: compatible with the corollary of M; Theorem 3.3(a) and the n_dom rule used as they are"
    if p <= 0.20:
        return "0.12–0.20: the main text reports the measured slack"
    return "> 0.20: the basis of n_dom fails, for the authors to decide"


def _thirds(h: np.ndarray, pit: np.ndarray) -> list[str]:
    """Pr(U_0 > 0.9) in the three equal-count thirds of h (stable order), with the h range of each third."""
    ok = np.isfinite(h) & np.isfinite(pit)
    h, pit = h[ok], pit[ok]
    if h.size < 3:
        return ["–"] * 3
    out = []
    for part in np.array_split(np.argsort(h, kind="stable"), 3):
        out.append(f"{_md(np.mean(pit[part] > PIT_TAIL), 3)} ({_md(h[part].min(), 2)}–{_md(h[part].max(), 2)})")
    return out


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Markdown table lines."""
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(r) + " |" for r in rows)]


def _violations(p: pd.DataFrame, prefix: str) -> tuple[int, float, float, float, float]:
    """Comparable pairs at one level ("" units, "sens_" sensors): count, share V > V_95, max V, max (V - V_95)_+, and
    the median V_95 (NaN without comparable pairs)."""
    nan = float("nan")
    if p.empty:
        return 0, nan, nan, nan, nan
    cmp_ = p[p["comparable"].astype(bool)]
    v = np.asarray(cmp_[f"{prefix}V"], dtype=np.float64)
    v95 = np.asarray(cmp_[f"{prefix}V_perm95"], dtype=np.float64)
    if not v.size:
        return 0, nan, nan, nan, nan
    return (int(v.size), float(np.mean(v > v95)), float(v.max()), float(np.max(np.maximum(v - v95, 0.0))),
            float(np.median(v95)))


def _lipschitz(p: pd.DataFrame, prefix: str) -> tuple[float, int]:
    """L-hat at one level: 90% quantile of (K - K_95)_+ / centre distance over the pairs, and the number of pairs."""
    if p.empty:
        return float("nan"), 0
    ok = np.isfinite(p[f"{prefix}K_perm95"]) & (p["center_dist"] > 1e-12)
    ratio = np.maximum(p.loc[ok, f"{prefix}K"] - p.loc[ok, f"{prefix}K_perm95"], 0.0) / p.loc[ok, "center_dist"]
    return (float(np.quantile(ratio, 0.9)) if len(ratio) else float("nan")), int(ok.sum())


def _dom_stats(g: pd.DataFrame, sfx: str) -> tuple[int, float, float, float, float]:
    """Q2' numbers of the targets with m_dom >= 9 of a selection (sfx "" or "_half"): count, median m_dom,
    dom_fail rate, Pr(U_dom > 0.9) and the Ours-PAC failure rate of the same targets (NaN without targets)."""
    nan = float("nan")
    d = g[g["m_dom"] >= M_DOM_MIN] if len(g) else g
    if not len(d):
        return 0, nan, nan, nan, nan
    return (len(d), float(np.median(d["m_dom"])), _share(d[f"dom_fail{sfx}"]), _tail(d[f"pit_dom{sfx}"]),
            _share(d[f"pac_fail{sfx}"]))


def _dom_width_ratio(g: pd.DataFrame) -> float:
    """Median over the targets with m_dom >= 9 of q_dom / q_pac (the width cost of the one-sided certified half-width
    against Ours-PAC; NaN without such targets). Neither half-width depends on Q_0, so there is no "_half" version."""
    d = g[g["m_dom"] >= M_DOM_MIN] if len(g) else g
    if not len(d):
        return float("nan")
    qd, qp = np.asarray(d["q_dom"], dtype=np.float64), np.asarray(d["q_pac"], dtype=np.float64)
    ok = np.isfinite(qd) & np.isfinite(qp) & (qp > 0)
    return float(np.median(qd[ok] / qp[ok])) if ok.any() else float("nan")


def _dom_cols(g: pd.DataFrame, sfx: str) -> list[str]:
    """Formatted _dom_stats, the difference dom_fail rate - Ours-PAC failure rate, and the median q_dom / q_pac."""
    n, m_med, p_dom, tail, p_pac = _dom_stats(g, sfx)
    return [str(n), _md(m_med, 0), _md(p_dom, 3), _md(tail, 3), _md(p_pac, 3), _md(p_dom - p_pac, 3),
            _md(_dom_width_ratio(g), 2)]


def write_report(run_dirs: list[Path], out_path: Path) -> str:
    """Markdown tables of Q1, Q2, Q2', Q3, Q4 by dataset x scheme x base, with the readings fixed in the design.

    Args:
        run_dirs: Run directories of the run subcommand.
        out_path: Markdown file to write (its directory is created).

    Returns:
        The markdown text.
    """
    tabs = load_runs(run_dirs)
    t, pairs, iqr = tabs["targets"], tabs["pairs"], tabs["iqr"]
    cells = tabs["cells"]
    at_main = np.isclose(t["alpha"], ALPHA_MAIN)
    t_main = t[at_main & np.isfinite(t["q0"])]
    t_half = t[at_main & np.isfinite(t["q0_half"])]
    groups = _groups(t)
    nan = float("nan")
    versions = ((t_half, "_half", "aligned"), (t_main, "", "original"))

    def n_dep(name: str, scheme: str) -> str:
        return str(t.loc[(t["dataset"] == name) & (t["scheme"] == scheme), "deploy"].nunique())

    def counts(name: str, scheme: str, base: str, tt: pd.DataFrame = t_main) -> list[str]:
        return [n_dep(name, scheme), str(len(_sel(tt, name, scheme, base)))]

    n_dep_all = t[KEY].drop_duplicates().groupby(["dataset", "scheme"], sort=False).size()
    lines = ["# E7 data checks of the theoretical assumptions A1 and M (generated by the script `code/e7_assumptions.py`, design v1)", "",
             f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; source " + ", ".join(f"`{d}`" for d in run_dirs) + ".",
             ("- Questions and readings in section 1 and section 1.1 (changes of v1) of "
              "`plan/assumption_check_design.md`; the readings were fixed before the "
              "results were seen; this file only reports the numbers and these readings."),
             ("- Deployments, times, predictors, Γ, pseudo-units, matching and n_dom as in the "
              "E7 cheap group (the T of the i-th deployment is the same as in the i-th of E7). "
              "Predictors KRG, LR, score abs; Q_u of the pseudo-units uses 1,000 calibration "
              "times, Q₀ of the targets uses the test times (`e7_ours.needed_halfwidth`): the "
              "original version all 2,000, the aligned version a fixed 1,000 of them."),
             ("- 'Deployments' of each row is the number of deployments "
              "of this dataset × hold-out; 'targets' is the number of "
              "targets with valid test pairs for this predictor at α = "
              "0.10 (rows of the aligned version computed on those 1,000 "
              "test times)."),
             "- Deployments: " + "; ".join(f"{a} {b} {c}" for (a, b), c in n_dep_all.items()) + ".", ""]

    # Q1
    lines += ["## Q1 Are the required half-widths of the targets and of pseudo-units of the same configuration identically distributed (A1)", "",
              ("U₀ = (#{Q_u < Q₀} + V(#{Q_u = Q₀} + 1))/(k + 1), V ~ U(0, 1); M: the k_u = 100 Ours-M "
               "units of the target; PAC: the m units of Ours-PAC (the nearest one per sensor, at most "
               "50). Nominal Pr(U₀ > 0.9) = 0.1. PAC failure rate = share of targets with Q₀ > q̂ (q̂ "
               "the Ours-PAC half-width). Two versions of Q₀ (design 1.1, item 4): the aligned version "
               "uses a fixed 1,000 of the test times (seed label e7-assump-q0half), aligned with the "
               "sampling noise of the 1,000 calibration times of the pseudo-unit Q_u; the original "
               "version uses all 2,000 test times, and its PAC failure rate is the share of targets "
               "with Ours-PAC location coverage < 90% in E7, kept as a check. Both versions use the "
               "same V. The reading uses Pr(U₀ > 0.9) of M in the aligned version: ≤ 0.12 theory "
               "written as is; 0.12–0.20 report the slack; > 0.20 unfreeze the theory, for the authors "
               "to decide."), ""]
    head_q1 = ["dataset", "hold-out", "predictor", "deployments", "targets", "Pr(U₀>0.9) M", "sup\\|F̂−u\\| M", "Pr(U₀>0.9) PAC",
               "sup\\|F̂−u\\| PAC", "PAC failure rate", "unflagged targets", "unflagged Pr(U₀>0.9) M"]

    def q1_row(name: str, scheme: str, base: str, tt: pd.DataFrame, sfx: str) -> list[str]:
        g = _sel(tt, name, scheme, base)
        cal = g[~g["flag"].astype(bool)]
        return [name, scheme, base, *counts(name, scheme, base, tt), _md(_tail(g[f"pit_m{sfx}"]), 3),
                _md(ks_uniform(g[f"pit_m{sfx}"]), 3), _md(_tail(g[f"pit_pac{sfx}"]), 3),
                _md(ks_uniform(g[f"pit_pac{sfx}"]), 3), _md(_share(g[f"pac_fail{sfx}"]), 3), str(len(cal)),
                _md(_tail(cal[f"pit_m{sfx}"]), 3)]

    lines += ["### Q1.1 α = 0.10, aligned version (for the reading)", ""]
    rows = [[*q1_row(n, s, b, t_half, "_half"), _q1_reading(_tail(_sel(t_half, n, s, b)["pit_m_half"]))]
            for n, s, b in groups]
    lines += _table([*head_q1, "reading (M)"], rows)
    lines += ["", "### Q1.2 α = 0.10, original version (Q₀ on all 2,000 test times; check of E7, no reading)", ""]
    lines += _table(head_q1, [q1_row(n, s, b, t_main, "") for n, s, b in groups])
    lines += ["", "### Q1.3 α = 0.05, 0.15", ""]
    rows = []
    for name, scheme, base in groups:
        for alpha in (a for a in ALPHAS if not math.isclose(a, ALPHA_MAIN)):
            g = _sel(t, name, scheme, base, alpha)
            gh, gf = g[np.isfinite(g["q0_half"])], g[np.isfinite(g["q0"])]
            rows.append([name, scheme, base, _md(alpha, 2), n_dep(name, scheme), str(len(gh)),
                         _md(_tail(gh["pit_m_half"]), 3), _md(_tail(gh["pit_pac_half"]), 3),
                         _md(_share(gh["pac_fail_half"]), 3), str(len(gf)), _md(_tail(gf["pit_m"]), 3),
                         _md(_tail(gf["pit_pac"]), 3), _md(_share(gf["pac_fail"]), 3)])
    lines += _table(["dataset", "hold-out", "predictor", "α", "deployments", "targets (aligned)", "Pr(U₀>0.9) M (aligned)",
                     "Pr(U₀>0.9) PAC (aligned)", "PAC failure rate (aligned)", "targets (original)", "Pr(U₀>0.9) M (original)",
                     "Pr(U₀>0.9) PAC (original)", "PAC failure rate (original)"], rows)
    lines += ["", "### Q1.4 PIT histogram in tenths (α = 0.10, share of each bin)", ""]
    rows = []
    edges = np.linspace(0.0, 1.0, 11)
    for name, scheme, base in groups:
        for tt, sfx, ver in versions:
            g = _sel(tt, name, scheme, base)
            for col, lab in (("pit_m", "M"), ("pit_pac", "PAC")):
                u = np.asarray(g[col + sfx], dtype=np.float64)
                u = u[np.isfinite(u)]
                hist = np.histogram(u, bins=edges)[0] / u.size if u.size else np.full(10, np.nan)
                rows.append([name, scheme, base, f"{lab} ({ver})", *counts(name, scheme, base, tt),
                             *(_md(x, 3) for x in hist)])
    lines += _table(["dataset", "hold-out", "predictor", "PIT", "deployments", "targets",
                     *(f"[{edges[j]:.1f},{edges[j + 1]:.1f})" for j in range(10))], rows)
    lines += ["", "### Q1.5 Pr(U₀ > 0.9) by thirds of the matching distance h (α = 0.10; in parentheses the h range of the third)", "",
              "M uses h_M (standardized configuration distance of the 100th Ours-M unit); PAC uses h_PAC (largest distance of the Ours-PAC units).", ""]
    rows = []
    for name, scheme, base in groups:
        for tt, sfx, ver in versions:
            g = _sel(tt, name, scheme, base)
            rows.append([name, scheme, base, ver, *counts(name, scheme, base, tt),
                         *_thirds(np.asarray(g["h_m"], dtype=np.float64),
                                  np.asarray(g[f"pit_m{sfx}"], dtype=np.float64)),
                         *_thirds(np.asarray(g["h_pac_max"], dtype=np.float64),
                                  np.asarray(g[f"pit_pac{sfx}"], dtype=np.float64))])
    lines += _table(["dataset", "hold-out", "predictor", "Q₀", "deployments", "targets", "M low h", "M middle h", "M high h", "PAC low h",
                     "PAC middle h", "PAC high h"], rows)

    # Q2
    lines += ["", "## Q2 With the same O, is the required half-width larger for sparser pseudo-units (M)", "",
              ("In every deployment the pseudo-units are binned by the terciles of each "
               "component of z = (log d₁, log d₅, −n_r) (bins merged where boundaries "
               "coincide); cells with ≥ 30 units and ≥ 8 distinct sensors take part "
               "(design 1.1, item 1). Two levels: at sensor level each cell has one "
               "value per sensor (the median of the Q_u of its units in that cell), and "
               "the reading uses this level; at unit level each unit has one value, as "
               "a contrast. Violation of a comparable cell pair c ⪯ c′: V = sup_q(Ĝ_c′ "
               "− Ĝ_c)₊; at α = 0.10, 200 permutations per pair (shuffling the pooled "
               "values of the two cells), and V > the permutation 95% quantile V₉₅ is "
               "counted as significant. Reading (design 1.1, item 2): at sensor level, "
               "significantly violating comparable cell pairs ≤ 10% and largest excess "
               "max(V − V₉₅)₊ ≤ 0.1 is compatible with M, otherwise exceeds."), "", "### Q2.1 α = 0.10, sensor level (for the reading)", ""]
    rows = []
    for name, scheme, base in groups:
        p = _sel(pairs, name, scheme, base, ALPHA_MAIN)
        c = _sel(cells, name, scheme, base, ALPHA_MAIN)
        n_used = c.groupby(KEY)["used"].sum() if len(c) else pd.Series(dtype=float)  # per deployment, zeros kept
        n_sens = c.loc[c["used"].astype(bool), "n_sensors"] if len(c) else pd.Series(dtype=float)
        n, share, vmax, excess, v95 = _violations(p, "sens_")
        rows.append([name, scheme, base, *counts(name, scheme, base), _md(n_used.median(), 1) if len(n_used) else "–",
                     _md(n_sens.median(), 1) if len(n_sens) else "–", str(n), _md(share, 3), _md(vmax, 3),
                     _md(excess, 3), _md(v95, 3), _q2_reading(share, excess)])
    lines += _table(["dataset", "hold-out", "predictor", "deployments", "targets", "median participating cells", "median sensors per participating cell", "comparable cell pairs",
                     "share significantly violating", "largest V", "largest (V−V₉₅)₊", "V₉₅ median", "reading"], rows)
    lines += ["", "### Q2.2 α = 0.10, unit level (contrast, no reading; cell pairs as in Q2.1)", ""]
    rows = []
    for name, scheme, base in groups:
        n, share, vmax, excess, v95 = _violations(_sel(pairs, name, scheme, base, ALPHA_MAIN), "")
        rows.append([name, scheme, base, *counts(name, scheme, base), str(n), _md(share, 3), _md(vmax, 3),
                     _md(excess, 3), _md(v95, 3)])
    lines += _table(["dataset", "hold-out", "predictor", "deployments", "targets", "comparable cell pairs", "share significantly violating", "largest V",
                     "largest (V−V₉₅)₊", "V₉₅ median"], rows)
    lines += ["", "### Q2.3 α = 0.05, 0.15 (no permutation test)", ""]
    rows = []
    for name, scheme, base in groups:
        for alpha in (a for a in ALPHAS if not math.isclose(a, ALPHA_MAIN)):
            p = _sel(pairs, name, scheme, base, alpha)
            cmp_ = p[p["comparable"].astype(bool)] if len(p) else p
            vs = np.asarray(cmp_["sens_V"], dtype=np.float64) if len(cmp_) else np.zeros(0)
            vu = np.asarray(cmp_["V"], dtype=np.float64) if len(cmp_) else np.zeros(0)
            rows.append([name, scheme, base, _md(alpha, 2), *counts(name, scheme, base), str(vs.size),
                         *(_md(float(f(x)) if x.size else nan, 3) for x in (vs, vu) for f in (np.median, np.max))])
    lines += _table(["dataset", "hold-out", "predictor", "α", "deployments", "targets", "comparable cell pairs", "V median (sensor level)",
                     "largest V (sensor level)", "V median (unit level)", "largest V (unit level)"], rows)

    # Q2'
    lines += ["", "## Q2′ Target-level dominance PIT (direct check of the conclusion of Theorem 3.3(a), no permutations)", "",
              ("Pseudo-units dominating the target: Φ(u) ⪰ Φ₀, i.e. every component of "
               "(log d₁, log d₅, −n_r) is not smaller than that of the target (the same "
               "test and the same raw configuration coordinates as n_dom); per sensor "
               "the one nearest in standardized configuration distance (the same "
               "standardization as the Ours matching) is kept, m_dom in all (= n_dom). "
               "U_dom is the randomized rank of Q₀ among their valid Q_u (k of them); "
               "q̂_dom is the r-th smallest with r = ⌈0.9(k + 1)⌉ (δ = 0.1, +∞ when r > "
               "k), dom_fail = Q₀ > q̂_dom. Only targets with m_dom ≥ 9 (i.e. the "
               "unflagged targets) are counted; the 'same-batch PAC failure rate' is "
               "the pac_fail rate of Ours-PAC on these targets, difference = dom_fail "
               "rate − PAC failure rate (the one-sided rule should not be worse than "
               "the two-sided one, i.e. difference ≤ 0). Reading (design 1.1, item 3) "
               "by the dom_fail rate: ≤ 0.12 the corollary of M is compatible with the "
               "data, Theorem 3.3(a) and the n_dom rule used as they are; 0.12–0.20 the "
               "main text reports the measured slack; > 0.20 the basis of n_dom fails, "
               "for the authors to decide. The reading uses the aligned version of Q₀ "
               "(a fixed 1,000 test times, as many as the times of the pseudo-unit Q_u; "
               "reason as in Q1, decided by the authors on 2026-11-09); the original "
               "version of Q₀ (all 2,000 test times) is listed separately, to be "
               "checked against the Ours-PAC failure rate of E7. 'Width ratio' is the "
               "median of q̂_dom / q̂_PAC over these targets, i.e. the cost of the "
               "one-sided certified half-width relative to Ours-PAC; it does not depend "
               "on Q₀."), "",
              "### Q2′.1 α = 0.10, aligned version of Q₀ (for the reading)", ""]
    head_dom = ["dataset", "hold-out", "predictor", "deployments", "targets with m_dom ≥ 9", "m_dom median", "dom_fail rate",
                "Pr(U_dom>0.9)", "same-batch PAC failure rate", "difference (dom − PAC)", "width ratio median (q̂_dom / q̂_PAC)"]
    rows = [[n, s, b, n_dep(n, s), *_dom_cols(_sel(t_half, n, s, b), "_half"),
             _dom_reading(_dom_stats(_sel(t_half, n, s, b), "_half")[2])] for n, s, b in groups]
    lines += _table([*head_dom, "reading"], rows)
    lines += ["", "### Q2′.2 α = 0.10, original version of Q₀ (check of E7, no reading)", ""]
    lines += _table(head_dom, [[n, s, b, n_dep(n, s), *_dom_cols(_sel(t_main, n, s, b), "")]
                               for n, s, b in groups])
    lines += ["", "### Q2′.3 α = 0.05, 0.15", ""]
    rows = []
    for name, scheme, base in groups:
        for alpha in (a for a in ALPHAS if not math.isclose(a, ALPHA_MAIN)):
            g = _sel(t, name, scheme, base, alpha)
            full = _dom_cols(g[np.isfinite(g["q0"])], "")
            half = _dom_cols(g[np.isfinite(g["q0_half"])], "_half")
            rows.append([name, scheme, base, _md(alpha, 2), n_dep(name, scheme), full[0], full[2], full[3], full[4],
                         full[5], half[0], half[2], half[4], half[5]])
    lines += _table(["dataset", "hold-out", "predictor", "α", "deployments", "targets with m_dom ≥ 9", "dom_fail rate", "Pr(U_dom>0.9)",
                     "same-batch PAC failure rate", "difference (dom − PAC)", "targets (aligned)", "dom_fail rate (aligned)",
                     "same-batch PAC failure rate (aligned)", "difference (aligned)"], rows)

    # Q3
    lines += ["", "## Q3 Lipschitz constant and L̂h, L̂D⁺", "",
              ("All participating cell pairs at α = 0.10 (comparable or not): ratio "
               "(K − K₉₅)₊ / center distance, K₉₅ the permutation 95% quantile, "
               "center distance the ℓ₂ norm of the difference of the mean "
               "standardized configurations of the units in the cells (shared by both "
               "levels); L̂ is the 90% quantile of the ratios (all deployments of the "
               "same dataset × hold-out × predictor together), using the sensor-level "
               "K, K₉₅ (design 1.1, item 1), with the unit-level L̂ listed separately "
               "as a contrast. h_M, h_PAC, D₁⁺ are medians over the targets; η̂₀ = "
               "(Pr(U₀ > 0.9) of M − 0.1)₊, from the aligned version of Q1; δ = 0.1. "
               "Numbers only, no threshold."), ""]
    rows = []
    for name, scheme, base in groups:
        p = _sel(pairs, name, scheme, base, ALPHA_MAIN)
        g = _sel(t_main, name, scheme, base)
        gh = _sel(t_half, name, scheme, base)
        l_hat, n_p = _lipschitz(p, "sens_")
        l_unit, _n = _lipschitz(p, "")
        eta0 = max(0.0, _tail(gh["pit_m_half"]) - 0.1) if len(gh) else nan
        h_m = float(np.median(g["h_m"])) if len(g) else nan
        h_p = float(np.nanmedian(g["h_pac_max"])) if len(g) else nan
        d1p = float(np.median(g["d1_plus"])) if len(g) else nan
        b_m, b_p = 1.0 - DELTA - l_hat * h_m - eta0, 1.0 - DELTA - l_hat * h_p - eta0
        rows.append([name, scheme, base, *counts(name, scheme, base), str(n_p), _md(l_hat, 3), _md(l_unit, 3),
                     _md(h_m, 3), _md(l_hat * h_m, 3), _md(h_p, 3), _md(l_hat * h_p, 3), _md(d1p, 3),
                     _md(l_hat * d1p, 3), _md(eta0, 3), _md(b_m, 3), _md(b_p, 3),
                     "/".join("yes" if np.isfinite(b) and b > 0 else ("no" if np.isfinite(b) else "–")
                              for b in (b_m, b_p))])
    lines += _table(["dataset", "hold-out", "predictor", "deployments", "targets", "cell pairs", "L̂", "L̂ (unit level, contrast)", "h_M", "L̂h_M",
                     "h_PAC", "L̂h_PAC", "D₁⁺", "L̂D₁⁺", "η̂₀", "1−δ−L̂h_M−η̂₀", "1−δ−L̂h_PAC−η̂₀", "non-empty (M/PAC)"],
                    rows)

    # Q4
    lines += ["", "## Q4 Does the dispersion between units come from a unit-level random effect (note 1.4)", "",
              ("Interquartile range of Q_u(0.10) within the same cells with ≥ "
               "30 units (Q4 adds no condition on the number of sensors, as in "
               "v0); ratio = IQR with all calibration times / IQR with a fixed "
               "half of the calibration times (if the dispersion is mainly "
               "time-sampling noise, the IQR shrinks with more times and the "
               "ratio is < 1). Reading by the median ratio: 0.9–1.1 note 1.4 is "
               "supported by the data; < 0.8 note 1.4 is rewritten; for the "
               "other ranges the design fixed no reading."), ""]
    rows = []
    for name, scheme, base in groups:
        q = _sel(iqr, name, scheme, base)
        r = np.asarray(q["ratio"], dtype=np.float64) if len(q) else np.zeros(0)
        r = r[np.isfinite(r)]
        med = float(np.median(r)) if r.size else nan
        p25, p75 = (np.quantile(r, [0.25, 0.75]) if r.size else (nan, nan))
        reading = ("–" if not r.size else "0.9–1.1: note 1.4 supported" if 0.9 <= med <= 1.1
                   else "< 0.8: note 1.4 rewritten" if med < 0.8 else "no reading fixed by the design")
        rows.append([name, scheme, base, *counts(name, scheme, base), str(r.size), _md(med, 3), _md(p25, 3),
                     _md(p75, 3), reading])
    lines += _table(["dataset", "hold-out", "predictor", "deployments", "targets", "cells (deployment × cell)", "ratio median", "P25", "P75", "reading"],
                    rows)
    text = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    return text


def _cmd_report(args: argparse.Namespace) -> None:
    """The report subcommand."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    write_report(list(args.runs), args.out)
    logger.info("report -> %s", args.out)


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments of the two subcommands."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="compute the tables of the given deployments")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", default=list(PLAN_DEPLOYS), choices=list(PLAN_DEPLOYS))
    run.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    run.add_argument("--deploy-start", type=int, default=0)
    run.add_argument("--deploy-end", type=int, default=None,
                     help="exclusive; default the design's count of each dataset (PLAN_DEPLOYS)")
    run.add_argument("--resume", action="store_true",
                     help="allow an existing --out-dir and skip the deployments already in its deploy.csv")
    run.set_defaults(func=_cmd_run)
    rep = sub.add_parser("report", help="write the markdown tables from one or more run directories")
    rep.add_argument("--runs", type=Path, nargs="+", required=True)
    rep.add_argument("--out", type=Path, default=Path("evidence/E7_assumptions.md"))
    rep.set_defaults(func=_cmd_report)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the subcommand.

    Args:
        argv: Arguments (default sys.argv[1:]).
    """
    args = _parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
