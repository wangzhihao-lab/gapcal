"""Data of the new Fig. 1 (motivation): an EEA 2024 country left as a gap, a location B in it, a monitored sensor A, one week.

Construction drawing: ``plan/figures_v46_spec.md``, sections 4 and 8 (final layout: (a) the map with A and B, (b) B's
week; A's time series is not drawn). Kriging predictor (``krg``), alpha = 0.1. The four selection rules are fixed in
advance and read only the frozen outputs (``runs/e23_eea/eea2024/cheap``, ``runs/e23_eea/eea2024/e17fam``), the data
(``data_e23/eea2024``) and, for rule 4, the recomputed hourly arrays:

1. Country j*: among the 23 held-out countries, the one in the middle position (12th of 23) of the deployment
   coverage of Split CP (``metrics.csv``: predictor krg, method scp_b, score abs), ascending, ties by deployment.
2. Location B: among j*'s targets with at least 90% of the deployment's test times as valid pairs (``sites.csv``
   n_pairs >= 0.9 n_test_t), the one in the middle of the per-site coverage ``cov__krg__scp_b__abs`` (lower middle
   for an even count), ties by sensor index.
3. Monitored sensor A (section 4's rule, restored in section 8; A is a geometric marker on the map only): the map
   window is the square centred on the mean latitude and longitude of j*'s targets (equirectangular projection in km),
   half-width 1.06 times the larger of the Chebyshev distance of the 60th nearest monitored sensor and that of the
   farthest target (rule of the v4.5 figure; it depends on the country only). A is the monitored sensor inside the
   window whose distance to the nearest other monitored sensor is closest to the network median of that distance
   (ties to the smaller index). Distances: ``uk_core.haversine_matrix``, the pipeline's own. Recorded, not drawn: the
   coverage rule of section 7 (among the monitored sensors inside the window with valid leave-one-out pairs on at
   least 90% of the frozen test times, the middle of the Split CP coverage on those test times; json
   "A_coverage_rule") and every candidate's coverage (json "A_candidates").
4. Week (B alone, section 8): among the 7-day windows of the evaluation period (the hours after the train window, from
   which the calibration and the test times are drawn) that start at 00 UTC and in which B has a valid pair (reading
   present, prediction defined) in at least 80% of the 168 hours, the one whose Split CP coverage at B over its valid
   hours is closest to B's frozen Split CP coverage on the test times (rule 2's value), ties the earliest.

Recompute of deployment j* with the frozen functions, settings and seeds, no existing file changed:

* ``e12_splits.install(splits/e23_eea2024_fam)``, ``e10_local.load_dataset``, ``e11_dev.run_deployment(...,
  keep_prepared=True)`` with ``dataclasses.replace(E7Config(), k_u=e11_dev.K_U)``, every thread pool at 1 thread
  (the ``e17_dev.py run --fold-by mask`` path).
* GapCal (``gam_t_global_f01``): ``e12_ours.fit_scale`` on the krg scores with the folds of ``e17_dev.mask_folds`` and
  the seed ``stable_seed("e12-gbm-raw", ...)``, half-width ``e12_ours.scaled_halfwidths`` = q_hat * sigma_t(v), q_hat
  = ``e12_ours.global_q(s / h_u)``. ``e11_dev.fit_fold_models`` is wrapped for that one call (restored afterwards)
  to keep the fold models, so that sigma_t(B) = max(predict_mean(models, x_{B,t}), floor) can be evaluated at every
  hour of the evaluation period with ``e11_dev.context_features`` / ``feature_matrix`` (pointwise in t).
* Split CP (``scp_b``): ``e7_common.scp_pools(..., names=("b",))`` on the calibration times, q =
  ``uk_core.split_conformal_q`` of its krg abs scores (``uk_e7.py``: SCP-b), a constant.
* B: ``e7_common.predict_static`` from O at every hour of the evaluation period. Every rule-3 candidate (A among
  them): the leave-one-out kriging row of ``scp_pools`` (``static_table(..., k_krig_search, exclude_self=True)``,
  ``e7_common._krige_static``), validity as pool b (a valid reading among the k_search nearest other monitored
  sensors, and the sensor's own reading).

Checks (log and json): B's recomputed coverages on the frozen test times against the frozen per-site values (at most
0.2 percentage points; Split CP also against e17fam's ``loo_global_sc`` row, the same SCP-b), q against ``metrics.csv``
q_median and width / 2 (relative 1e-6); further, the coverages of every target, q_hat and the floor against
``e17fam/deploy.csv`` (logged), and the internal checks that the hourly arrays are those of the run at the frozen
times (absolute 1e-6): B's test errors and validity against prepare_deployment, sigma_t(B) and the GapCal half-width
against fit_scale's arrays at the test times, every candidate's calibration pairs and residuals against pool b (A's
also on its own). If a main or an
internal check fails, the json records the differences, no csv is written and the exit code is 2.

Network distances for the introduction (json "network", computed from the coordinates and the frozen sites.csv, also
with --select-only): (i) the median over all stations of the distance to the nearest other station (haversine,
uk_core.haversine_matrix); (ii) for each of the 23 held-out countries the median over its stations of ``d1_km`` (the
distance to the nearest monitored station, cheap ``sites.csv``), then the median of the 23 country medians; d1_km is
recomputed from the coordinates as a check.

Outputs: ``paper/figures/data/fig1_example.csv`` (one row per hour of the week), ``paper/figures/data/fig1_example.json``
and the log ``logs/fig1_example.log``. ``--select-only`` applies rules 1-3 (no recompute), logs them and writes
nothing else.

Run (from the project root; one core, a few minutes, about 2 GB as e17_dev on EEA):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .venv/bin/python -I code/fig1_example.py

"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import logging
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from uk_core import EARTH_RADIUS_KM, haversine_matrix

__all__ = ["MapWindow", "covered", "hourly_table", "map_window", "middle_index", "nearest", "project_km",
           "select_country", "select_location", "select_monitor", "select_monitor_by_coverage", "select_week",
           "week_starts"]

logger = logging.getLogger(__name__)

ROOT = _CODE_DIR.parent
DATASET = "aqs_pm25"
SCHEME = "cluster"
BASE = "krg"
ALPHA = 0.1
SCP = "scp_b"
GAPCAL = "gam_t_global_f01"
LOO_SC = "loo_global_sc"  # e17fam's SCP-b row (pooled_split_q of the leave-one-out scores)
SITE_COL = f"cov__{BASE}__{SCP}__abs"
DATA_DIR = ROOT / "data_e23" / "eea2024"
NPZ = DATA_DIR / "clean" / f"{DATASET}.npz"
META = DATA_DIR / "clean" / f"{DATASET}.meta.json"
SPLITS_FAM = ROOT / "splits" / "e23_eea2024_fam"
SPLITS_ADMIN = ROOT / "splits" / "e23_eea2024_admin"
RUN_CHEAP = ROOT / "runs" / "e23_eea" / "eea2024" / "cheap"
RUN_FAM = ROOT / "runs" / "e23_eea" / "eea2024" / "e17fam"
OUT_CSV = ROOT / "paper" / "figures" / "data" / "fig1_example.csv"
OUT_JSON = OUT_CSV.with_suffix(".json")
LOG_FILE = ROOT / "logs" / "fig1_example.log"

MIN_PAIR_FRAC = 0.9
MIN_WINDOW_OBSERVED = 60
WINDOW_MARGIN = 1.06
WEEK_HOURS = 168
MIN_WEEK_VALID = 0.8
TOL_COV = 0.002  # 0.2 percentage points
TOL_Q_REL = 1e-6
TOL_INTERNAL = 1e-6  # same run, same machine: arrays at the frozen times
HOUR_NS = 3_600_000_000_000
DAY_NS = 24 * HOUR_NS
CODE_FILES = ("fig1_example.py", "e17_dev.py", "e12_ours.py", "e12_splits.py", "e11_dev.py", "e10_local.py",
              "e7_assumptions.py", "e7_common.py", "e7_ours.py", "uk_core.py", "uk_gate1.py", "uk_e6.py", "uk_e7.py")


# ----------------------------------------------------------------------------- selection rules (pure)


def middle_index(n: int) -> int:
    """0-based index of the middle of n sorted values (the lower middle for even n).

    Raises:
        ValueError: If n < 1.
    """
    if n < 1:
        raise ValueError("no value to take the middle of")
    return (n - 1) // 2


def select_country(metrics: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    """Rule 1: the deployment in the middle position of Split CP's deployment coverage (krg, scp_b, abs).

    Args:
        metrics: Rows of the cheap metrics.csv of every deployment.

    Returns:
        (deployment, the ranked rows: deploy, cov, q_median, width, n_targets, n_test_pairs).

    Raises:
        ValueError: If no row or a duplicated deployment.
    """
    rows = metrics[(metrics["predictor"] == BASE) & (metrics["method"] == SCP) & (metrics["score"] == "abs")]
    if rows.empty or rows["deploy"].duplicated().any():
        raise ValueError("expected one krg / scp_b / abs row per deployment")
    ranked = rows.sort_values(["cov", "deploy"], kind="mergesort").reset_index(drop=True)
    ranked = ranked[["deploy", "cov", "q_median", "width", "n_targets", "n_test_pairs"]]
    return int(ranked["deploy"].iloc[middle_index(len(ranked))]), ranked


def select_location(sites: pd.DataFrame, n_test_t: int, min_frac: float = MIN_PAIR_FRAC) -> tuple[int, pd.DataFrame]:
    """Rule 2: among targets with n_pairs >= min_frac * n_test_t, the middle of the per-site Split CP coverage.

    Args:
        sites: The cheap sites.csv rows of one deployment.
        n_test_t: Test times of the deployment.
        min_frac: Minimum share of the test times with a valid pair.

    Returns:
        (sensor, the ranked eligible rows: sensor, d1_km, n_pairs, coverage).

    Raises:
        ValueError: If no target is eligible.
    """
    elig = sites[sites["n_pairs"] >= min_frac * n_test_t]
    if elig.empty:
        raise ValueError("no target has enough valid test pairs")
    ranked = elig.sort_values([SITE_COL, "sensor"], kind="mergesort").reset_index(drop=True)
    ranked = ranked[["sensor", "d1_km", "n_pairs", SITE_COL]]
    return int(ranked["sensor"].iloc[middle_index(len(ranked))]), ranked


def project_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """Equirectangular projection around (lat0, lon0): x = R dlon cos(lat0), y = R dlat, in km, shape (n, 2)."""
    x = EARTH_RADIUS_KM * np.radians(np.asarray(lon) - lon0) * math.cos(math.radians(lat0))
    y = EARTH_RADIUS_KM * np.radians(np.asarray(lat) - lat0)
    return np.column_stack([x, y])


@dataclass(frozen=True)
class MapWindow:
    """Square map window: centre, half-width (km), monitored sensors inside."""

    lat0: float
    lon0: float
    half_km: float
    n_observed: int


def map_window(lat: np.ndarray, lon: np.ndarray, targets: np.ndarray, observed: np.ndarray,
               min_observed: int = MIN_WINDOW_OBSERVED, margin: float = WINDOW_MARGIN) -> tuple[MapWindow, np.ndarray]:
    """Rule 3, the window: centred on the targets' mean latitude and longitude, covering every target and at least
    min_observed monitored sensors (Chebyshev distance in the projection), widened by margin.

    Returns:
        (window, inside): inside is a boolean array over observed.

    Raises:
        ValueError: If there are fewer than min_observed monitored sensors.
    """
    if observed.size < min_observed:
        raise ValueError(f"{observed.size} monitored sensors < {min_observed}")
    lat0, lon0 = float(np.mean(lat[targets])), float(np.mean(lon[targets]))
    cheb_obs = np.abs(project_km(lat[observed], lon[observed], lat0, lon0)).max(axis=1)
    half_obs = float(np.sort(cheb_obs)[min_observed - 1])
    half_tgt = float(np.abs(project_km(lat[targets], lon[targets], lat0, lon0)).max())
    half = max(half_obs, half_tgt) * margin
    inside = cheb_obs <= half
    return MapWindow(lat0=lat0, lon0=lon0, half_km=half, n_observed=int(inside.sum())), inside


def nearest(dist: np.ndarray, points: np.ndarray, pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest pool sensor of every point, the point itself excluded: (distance km, sensor index)."""
    d = dist[np.ix_(points, pool)].copy()
    d[points[:, None] == pool[None, :]] = np.inf
    j = d.argmin(axis=1)
    return d[np.arange(points.size), j], pool[j]


def select_monitor(dist: np.ndarray, observed: np.ndarray, inside: np.ndarray) -> dict[str, float | int]:
    """Rule 3, A: the monitored sensor inside the window whose nearest-other-monitored distance is closest to the
    network median of that distance (ties: first in observed order, i.e. the smaller index).

    Returns:
        {sensor, nearest_sensor, nearest_km, median_km}.

    Raises:
        ValueError: If no monitored sensor lies inside the window.
    """
    nn, nb = nearest(dist, observed, observed)
    med = float(np.median(nn))
    cand = np.flatnonzero(inside)
    if cand.size == 0:
        raise ValueError("no monitored sensor inside the window")
    k = int(cand[np.argmin(np.abs(nn[cand] - med))])
    return {"sensor": int(observed[k]), "nearest_sensor": int(nb[k]), "nearest_km": float(nn[k]), "median_km": med}


def select_monitor_by_coverage(cands: np.ndarray, n_pairs: np.ndarray, cov: np.ndarray, n_test_t: int,
                               min_frac: float = MIN_PAIR_FRAC) -> tuple[int, pd.DataFrame]:
    """Section 7's coverage rule for A (recorded, not drawn): among the candidates with n_pairs >= min_frac *
    n_test_t, the middle of the Split CP coverage on the test times (lower middle for an even count), ties by sensor
    index.

    Args:
        cands: Candidate monitored sensors (inside the map window).
        n_pairs: Valid leave-one-out pairs of each candidate on the test times.
        cov: Split CP coverage of each candidate on its valid test pairs.
        n_test_t: Test times of the deployment.
        min_frac: Minimum share of the test times with a valid pair.

    Returns:
        (sensor, the ranked eligible rows: sensor, n_pairs, coverage).

    Raises:
        ValueError: If the arrays differ in length or no candidate is eligible.
    """
    cands, n_pairs, cov = np.asarray(cands, dtype=int), np.asarray(n_pairs, dtype=int), np.asarray(cov, dtype=float)
    if not (cands.size == n_pairs.size == cov.size):
        raise ValueError("candidates, pairs and coverages differ in length")
    tab = pd.DataFrame({"sensor": cands, "n_pairs": n_pairs, "coverage": cov})
    elig = tab[tab["n_pairs"] >= min_frac * n_test_t]
    if elig.empty:
        raise ValueError("no candidate monitored sensor has enough valid test pairs")
    ranked = elig.sort_values(["coverage", "sensor"], kind="mergesort").reset_index(drop=True)
    return int(ranked["sensor"].iloc[middle_index(len(ranked))]), ranked


def median_nearest_other(dist: np.ndarray) -> float:
    """Median over all sensors of the distance to the nearest other sensor (km)."""
    every = np.arange(dist.shape[0])
    return float(np.median(nearest(dist, every, every)[0]))


def median_of_medians(groups: dict[int, np.ndarray]) -> tuple[dict[int, float], float]:
    """Median within each group, then the median of the group medians.

    Raises:
        ValueError: If there is no group or a group is empty.
    """
    if not groups or any(np.asarray(v).size == 0 for v in groups.values()):
        raise ValueError("every group needs at least one value")
    per = {k: float(np.median(np.asarray(v, dtype=float))) for k, v in sorted(groups.items())}
    return per, float(np.median(list(per.values())))


def week_starts(t_ns: np.ndarray, first: int, n_hours: int = WEEK_HOURS) -> np.ndarray:
    """Rule 4, candidates: hours h >= first at 00 UTC whose n_hours window lies in the data and is contiguous."""
    t = np.asarray(t_ns, dtype=np.int64)
    out = [h for h in range(first, t.size - n_hours + 1)
           if t[h] % DAY_NS == 0 and t[h + n_hours - 1] - t[h] == (n_hours - 1) * HOUR_NS]
    return np.asarray(out, dtype=int)


def covered(abs_err: np.ndarray, keep: np.ndarray, half: np.ndarray | float) -> np.ndarray:
    """keep & (|e| <= half), the coverage rule of e11_dev.evaluate and uk_e7.evaluate."""
    keep = np.asarray(keep, dtype=bool)
    return keep & (np.where(keep, abs_err, 0.0) <= np.where(keep, half, 0.0))


def select_week(starts: np.ndarray, keep_b: np.ndarray, cov_b: np.ndarray, ref: float,
                n_hours: int = WEEK_HOURS, min_valid: float = MIN_WEEK_VALID) -> tuple[int, pd.DataFrame]:
    """Rule 4 (B alone): the eligible window whose coverage at B is closest to ref, ties the earliest.

    Args:
        starts: Candidate start hours (week_starts), indices into the hourly arrays.
        keep_b: Valid pairs of B per hour.
        cov_b: Covered (valid and inside Split CP's interval) per hour at B.
        ref: B's coverage on the test times.
        n_hours: Window length.
        min_valid: Minimum share of valid hours at B.

    Returns:
        (start, table of every candidate: start, n_valid_b, eligible, cov_b, gap).

    Raises:
        ValueError: If no window is eligible.
    """
    rows: list[dict[str, Any]] = []
    for s in np.asarray(starts, dtype=int):
        sl = slice(int(s), int(s) + n_hours)
        nb = int(keep_b[sl].sum())
        ok = nb >= min_valid * n_hours
        cov = float(cov_b[sl].sum() / nb) if nb else math.nan
        rows.append({"start": int(s), "n_valid_b": nb, "eligible": ok, "cov_b": cov,
                     "gap": abs(cov - ref) if ok else math.nan})
    tab = pd.DataFrame(rows, columns=["start", "n_valid_b", "eligible", "cov_b", "gap"])
    el = tab[tab["eligible"]]
    if el.empty:
        raise ValueError("no 7-day window has enough valid hours at B")
    best = el.sort_values(["gap", "start"], kind="mergesort").iloc[0]
    return int(best["start"]), tab


def hourly_table(t_ns: np.ndarray, hours: np.ndarray, arr: dict[str, np.ndarray], q: float,
                 test_times: np.ndarray, cal_times: np.ndarray) -> pd.DataFrame:
    """One row per hour of the week: readings (NaN where the pair is not valid), predictions, half-widths, misses.

    Args:
        t_ns: Time stamps of the whole data (UTC, ns).
        hours: The week's hour indices into the data.
        arr: Per-hour arrays over the week: y_b, keep_b, pred_b, half_gap_b, sigma_b, y_a, keep_a, pred_a.
        q: Split CP half-width (constant).
        test_times: Frozen test times (for the in_test column).
        cal_times: Calibration times (for the in_cal column).

    Returns:
        The table, columns in a fixed order.
    """
    kb, ka = arr["keep_b"].astype(bool), arr["keep_a"].astype(bool)
    eb, ea_ = np.abs(arr["y_b"] - arr["pred_b"]), np.abs(arr["y_a"] - arr["pred_a"])
    stamps = [dt.datetime.fromtimestamp(int(t) // 1_000_000_000, tz=dt.UTC).strftime("%Y-%m-%dT%H:00Z")
              for t in np.asarray(t_ns)[hours]]
    return pd.DataFrame({
        "time_utc": stamps, "t_index": hours, "in_test": np.isin(hours, test_times),
        "in_cal": np.isin(hours, cal_times),
        "b_valid": kb, "b_reading": np.where(kb, arr["y_b"], np.nan), "b_pred": arr["pred_b"],
        "b_half_scp": np.full(hours.size, q), "b_half_gapcal": arr["half_gap_b"], "b_sigma": arr["sigma_b"],
        "b_missed_scp": kb & ~covered(eb, kb, q), "b_missed_gapcal": kb & ~covered(eb, kb, arr["half_gap_b"]),
        "a_valid": ka, "a_reading": np.where(ka, arr["y_a"], np.nan), "a_pred": arr["pred_a"],
        "a_half_scp": np.full(hours.size, q), "a_missed_scp": ka & ~covered(ea_, ka, q),
    })


# ----------------------------------------------------------------------------- frozen outputs


def _deploy_dir(root: Path, dep: int) -> Path:
    return root / f"{DATASET}_{SCHEME}_{dep}_{dep + 1}"


def read_frozen(dep: int | None = None) -> dict[str, Any]:
    """Frozen outputs: all cheap metrics rows, and for dep the cheap sites / deploy rows and the e17fam rows."""
    metrics = pd.concat([pd.read_csv(p) for p in sorted(RUN_CHEAP.glob(f"{DATASET}_{SCHEME}_*/metrics.csv"))],
                        ignore_index=True)
    out: dict[str, Any] = {"metrics": metrics}
    if dep is None:
        return out
    cd, fd = _deploy_dir(RUN_CHEAP, dep), _deploy_dir(RUN_FAM, dep)
    out["sites"] = pd.read_csv(cd / "sites.csv")
    out["deploy"] = pd.read_csv(cd / "deploy.csv").iloc[0]
    tg = pd.read_csv(fd / "targets.csv")
    out["gapcal"] = tg[(tg["base"] == BASE) & (tg["variant"] == GAPCAL)].set_index("sensor")
    out["loo_sc"] = tg[(tg["base"] == BASE) & (tg["variant"] == LOO_SC)].set_index("sensor")
    out["fam_deploy"] = pd.read_csv(fd / "deploy.csv").iloc[0]
    out["fam_failures"] = (fd / "failures.csv").read_text().strip().splitlines()[1:]
    return out


def deployment_targets(dep: int) -> np.ndarray:
    """Targets of a deployment in both splits directories (must agree)."""
    import e12_splits as es

    got = []
    for d in (SPLITS_ADMIN, SPLITS_FAM):
        recs = es.load_splits(d, [DATASET])[(DATASET, SCHEME)]
        got.append(np.sort(np.asarray(recs[dep]["T"], dtype=int)))
    if not np.array_equal(got[0], got[1]):
        raise RuntimeError(f"deployment {dep}: T differs between {SPLITS_ADMIN.name} and {SPLITS_FAM.name}")
    return got[0]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- recompute (one deployment)


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    return float(d.max()) if d.size else 0.0


def recompute(dep: int, cands: np.ndarray, b: int) -> dict[str, Any]:
    """Rebuild deployment dep as the frozen e17fam run and evaluate B and the rule-3 candidates at every hour of the
    evaluation period.

    Args:
        dep: Deployment.
        cands: Candidate monitored sensors (rule 3; their leave-one-out kriging rows are evaluated).
        b: Location B (a target).

    Returns:
        {obs, unobs, ts_cal, ts_test, hours, q, q_hat, floor, cov_scp, cov_gap (per target, test times), y_b,
        keep_b, pred_b, sigma_b, half_gap_b (over hours), cands, y_c, keep_c, pred_c (hours x candidates),
        internal: consistency checks (per-candidate pool-b checks in internal_per_candidate)}.

    Raises:
        RuntimeError: If a fold model capture or an index lookup fails.
    """
    cands = np.asarray(cands, dtype=int)
    import e7_common as ec
    import e10_local as e10
    import e11_dev as e11
    import e12_ours as e12o
    import e12_splits as es
    import e17_dev as e17
    from threadpoolctl import threadpool_limits
    from uk_core import NeighbourTable, split_conformal_q
    from uk_gate1 import TRAIN_FRAC, stable_seed, static_table

    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    sec: dict[str, float] = {}
    restore = es.install(SPLITS_FAM)
    try:
        with threadpool_limits(limits=1):
            t0 = time.perf_counter()
            ds = e10.load_dataset(DATA_DIR, DATASET, cfg)
            out = e11.run_deployment(ds, SCHEME, dep, cfg, keep_prepared=True)
            sec["run_deployment"] = time.perf_counter() - t0
            prep, extra = out.prep, out.extra
            if prep is None or extra is None or prep.kept is None or prep.debug is None:
                raise RuntimeError("run_deployment kept no prepared deployment")
            kept, dbg = prep.kept, prep.debug
            name, sch, dpl = prep.key
            c = float(kept.eps)
            h_fit, h_cal = np.asarray(extra["h_fit"]), np.asarray(extra["h_cal"])
            nt = prep.unobs.size

            # GapCal: e17_dev.run_one's f01 row on the krg base, fold models kept
            t0 = time.perf_counter()
            masks = extra["masks"]
            sensor_u, mask_u = ec.unit_index(masks)
            if not np.array_equal(sensor_u, prep.unit_sensor):
                raise RuntimeError("the masks do not give prep.unit_sensor")
            fold = e17.mask_folds(mask_u, len(masks), e11.N_FOLDS, stable_seed("e17-fold-mask", name, sch, dpl))
            s = kept.scores[BASE]
            seed_raw = stable_seed("e12-gbm-raw", name, sch, dpl, BASE)
            captured: list[Any] = []
            original = e11.fit_fold_models

            def recording(*args: Any, **kwargs: Any) -> Any:
                models = original(*args, **kwargs)
                captured.append(models)
                return models

            e11.fit_fold_models = recording
            try:
                raw = e12o.fit_scale(s, extra["feats_u"], prep.phi_u[:, 0], c, fold, h_fit, h_cal,
                                     np.asarray(extra["x_t"]), seed_raw, np.random.default_rng(seed_raw))
            finally:
                e11.fit_fold_models = original
            if len(captured) != 1:
                raise RuntimeError(f"expected one fold-model fit, captured {len(captured)}")
            models = captured[0]
            s_half = s[:, h_cal].astype(np.float64)
            w_gap = e12o.scaled_halfwidths(s_half, raw.h_u, None, np.ones(nt), raw.h_t)
            q_hat = e12o.global_q(s_half / raw.h_u)
            cov_gap = e11.evaluate(dbg.abs_err[BASE], dbg.keep, w_gap, ALPHA)[0]
            sec["gapcal"] = time.perf_counter() - t0

            # Split CP: pool b on the calibration times (uk_e7 SCP-b)
            t0 = time.perf_counter()
            pool = ec.scp_pools(ds, prep.obs, prep.unobs, kept.ts_cal, cfg, kept.beta, kept.cov, prep.key,
                                eps=kept.eps, names=("b",))["b"]
            q = float(split_conformal_q(pool.scores(BASE, "abs"), ALPHA))
            cov_scp = e11.evaluate(dbg.abs_err[BASE], dbg.keep, np.full(nt, q), ALPHA)[0]
            sec["split_cp"] = time.perf_counter() - t0

            # the evaluation period and the hourly arrays of B and A
            t0 = time.perf_counter()
            ts_test = e11._test_times(ds, SCHEME, dep, cfg, prep)
            n_time = ds.values.shape[0]
            split = int(np.floor(TRAIN_FRAC[ds.name] * n_time))
            hours = np.arange(split, n_time)
            if kept.ts_cal.min() < split or ts_test.min() < split:
                raise RuntimeError("calibration or test times before the evaluation period")
            jb_hits = np.flatnonzero(prep.unobs == b)
            ra = np.searchsorted(prep.obs, cands)
            if (jb_hits.size != 1 or not np.all(np.diff(prep.obs) > 0) or np.any(ra >= prep.obs.size)
                    or not np.array_equal(prep.obs[np.minimum(ra, prep.obs.size - 1)], cands)):
                raise RuntimeError("B is not a target or a candidate is not a monitored sensor of the deployment")
            jb = int(jb_hits[0])
            sp = ec.predict_static(ds, np.array([b]), prep.obs, hours, cfg, kept.beta, kept.cov, eps=kept.eps)
            y_b = ds.values[hours, b].astype(np.float64)
            pred_b = sp.preds[BASE][:, 0]
            keep_b = sp.ok[:, 0] & ds.valid[hours, b]
            nb_b = np.asarray(extra["nb_t"])[[jb]]
            lt, st_, vt = (x.T.astype(np.float32) for x in e11.context_features(ds.values, ds.valid, hours, nb_b))
            x_b = e11.feature_matrix(lt, st_, vt, prep.phi_t[[jb], 0][:, None], c)
            sigma_b = np.maximum(e11.predict_mean(models, x_b.reshape(-1, 4)), raw.floor)
            half_gap_b = (q_hat * 1.0) * sigma_b  # scaled_halfwidths: (q * pre_t) * scale_t with pre_t = 1

            kt = ec._krige_table(ds, kept.cov, cfg)
            tk = static_table(ds.dist, prep.obs, cfg.k_krig_search, exclude_self=True)
            pred_c, _ = ec._krige_static(ds, hours, NeighbourTable(idx=tk.idx[ra], dist=tk.dist[ra]), kt, cfg)
            t30 = static_table(ds.dist, prep.obs, cfg.gate1.k_search, exclude_self=True)
            y_c = ds.values[hours][:, cands].astype(np.float64)
            vh = ds.valid[hours]
            keep_c = np.column_stack([vh[:, t30.idx[r]].any(axis=1) for r in ra]) & vh[:, cands]
            sec["hourly"] = time.perf_counter() - t0
    finally:
        restore()

    # internal consistency at the frozen test and calibration times
    pos = ts_test - split
    kd = dbg.keep[:, jb]
    pool_abs = pool.scores(BASE, "abs")
    per_cand: list[dict[str, Any]] = []
    for k, c_s in enumerate(cands):
        sel = pool.loc == c_s
        pos_c = pool.t[sel] - split
        err_c = np.abs(y_c[:, k] - pred_c[:, k])
        per_cand.append({
            "sensor": int(c_s),
            "cal_pairs_equal_pool_b": bool(np.array_equal(np.flatnonzero(keep_c[kept.ts_cal - split, k]),
                                                          np.flatnonzero(np.isin(kept.ts_cal, pool.t[sel])))),
            "cal_residual_max_diff_vs_pool_b": _max_abs(err_c[pos_c], pool_abs[sel]),
            "n_cal_pairs": int(sel.sum())})
    internal = {
        "b_keep_equal_prepare": bool(np.array_equal(keep_b[pos], kd)),
        "b_abs_err_max_diff_vs_prepare": _max_abs(np.abs(y_b - pred_b)[pos][kd], dbg.abs_err[BASE][:, jb][kd]),
        "b_sigma_max_diff_vs_fit_scale": _max_abs(sigma_b[pos], raw.h_t[:, jb]),
        "b_half_gapcal_max_diff_vs_e12": _max_abs(half_gap_b[pos], w_gap[:, jb]),
        "candidates_cal_pairs_equal_pool_b": bool(all(r["cal_pairs_equal_pool_b"] for r in per_cand)),
        "candidates_cal_residual_max_diff_vs_pool_b": max(r["cal_residual_max_diff_vs_pool_b"] for r in per_cand),
        "seconds": sec,
    }
    return {"obs": prep.obs, "unobs": prep.unobs, "ts_cal": np.asarray(kept.ts_cal), "ts_test": ts_test,
            "hours": hours, "split": split, "q": q, "q_hat": float(q_hat), "floor": float(raw.floor),
            "cov_scp": cov_scp, "cov_gap": cov_gap, "y_b": y_b, "keep_b": keep_b, "pred_b": pred_b,
            "sigma_b": sigma_b, "half_gap_b": half_gap_b, "cands": cands, "y_c": y_c, "keep_c": keep_c,
            "pred_c": pred_c, "internal": internal, "internal_per_candidate": per_cand, "n_pool_b": len(pool)}


# ----------------------------------------------------------------------------- main


def _iso(t_ns: int) -> str:
    return dt.datetime.fromtimestamp(int(t_ns) // 1_000_000_000, tz=dt.UTC).strftime("%Y-%m-%dT%H:00Z")


def _station(meta: dict[str, Any], i: int) -> dict[str, Any]:
    st = meta["stations"][i]
    return {"index": int(i), "id": st["id"], "cc": st["cc"], "eoi": st["eoi"], "name": st["name"], "area": st["area"]}


def select(lat: np.ndarray, lon: np.ndarray, frozen: dict[str, Any]) -> dict[str, Any]:
    """Rules 1-3 on the frozen outputs and the coordinates (logged); the candidates inside the window are passed on so
    that main can record section 7's coverage rule after the recompute."""
    dep, ranked = select_country(frozen["metrics"])
    for k, r in ranked.iterrows():
        logger.info("rule 1 rank %2d: deploy %d, Split CP coverage %.6f, q %.6f, %d targets", k + 1, int(r["deploy"]),
                    r["cov"], r["q_median"], int(r["n_targets"]))
    logger.info("rule 1: country deployment %d (position %d of %d)", dep, middle_index(len(ranked)) + 1, len(ranked))
    fz = read_frozen(dep)
    targets = deployment_targets(dep)
    if not np.array_equal(np.sort(fz["sites"]["sensor"].to_numpy()), targets):
        raise RuntimeError("sites.csv targets differ from the splits")
    n_test_t = int(fz["deploy"]["n_test_t"])
    b, ranked_b = select_location(fz["sites"], n_test_t)
    for k, r in ranked_b.iterrows():
        logger.info("rule 2 rank %2d: sensor %d, d1 %.3f km, %d pairs, Split CP coverage %.6f", k + 1,
                    int(r["sensor"]), r["d1_km"], int(r["n_pairs"]), r[SITE_COL])
    logger.info("rule 2: B = sensor %d (%d eligible of %d targets, >= %.0f pairs)", b, len(ranked_b), targets.size,
                MIN_PAIR_FRAC * n_test_t)
    observed = np.setdiff1d(np.arange(lat.size), targets)
    dist = haversine_matrix(lat, lon)
    win, inside = map_window(lat, lon, targets, observed)
    mon = select_monitor(dist, observed, inside)
    d1_b, nb_b = nearest(dist, np.array([b]), observed)
    logger.info("rule 3: window centre lat %.4f lon %.4f, half-width %.1f km, %d monitored sensors inside",
                win.lat0, win.lon0, win.half_km, win.n_observed)
    logger.info("rule 3: network median nearest-monitored distance %.3f km; A = sensor %d, nearest %d at %.3f km",
                mon["median_km"], mon["sensor"], mon["nearest_sensor"], mon["nearest_km"])
    logger.info("B: nearest monitored sensor %d at %.3f km (sites.csv d1_km %.6g)", int(nb_b[0]), float(d1_b[0]),
                float(fz["sites"].set_index("sensor").loc[b, "d1_km"]))
    cands = observed[inside]
    logger.info("rule 3: %d monitored sensors inside the window (section 7's coverage rule is recorded over them)",
                cands.size)
    return {"deploy": dep, "ranked_country": ranked, "frozen": fz, "targets": targets, "observed": observed,
            "b": b, "ranked_b": ranked_b, "window": win, "monitor_distance_rule": mon, "cands": cands,
            "b_nearest": (int(nb_b[0]), float(d1_b[0])), "n_test_t": n_test_t, "dist": dist}


def network_distances(dist: np.ndarray, meta: dict[str, Any], deploys: list[int]) -> dict[str, Any]:
    """The two network numbers of the introduction (logged; algorithm in the module docstring).

    Args:
        dist: Haversine distances of all sensors (km).
        meta: The dataset's meta.json (country codes).
        deploys: The held-out countries' deployments (rule 1's ranked list).

    Returns:
        {n_sensors, median_nearest_other_km, country_d1_median_km {deploy: ...}, median_country_d1_median_km,
        d1_recomputed_max_abs_diff_km, algorithm}.

    Raises:
        RuntimeError: If a sites.csv does not list exactly the deployment's targets.
    """
    import e12_splits as es

    recs = es.load_splits(SPLITS_FAM, [DATASET])[(DATASET, SCHEME)]
    every = np.arange(dist.shape[0])
    groups: dict[int, np.ndarray] = {}
    diff = 0.0
    codes: dict[int, str] = {}
    for dep in sorted(deploys):
        targets = np.sort(np.asarray(recs[dep]["T"], dtype=int))
        sites = pd.read_csv(_deploy_dir(RUN_CHEAP, dep) / "sites.csv").sort_values("sensor")
        if not np.array_equal(sites["sensor"].to_numpy(), targets):
            raise RuntimeError(f"deployment {dep}: sites.csv does not list the targets of the splits")
        d1 = sites["d1_km"].to_numpy(dtype=float)
        d1_re, _ = nearest(dist, targets, np.setdiff1d(every, targets))
        diff = max(diff, _max_abs(d1, d1_re))
        groups[dep] = d1
        cc = {meta["stations"][int(i)]["cc"] for i in targets}
        codes[dep] = "/".join(sorted(cc))
    per, med = median_of_medians(groups)
    out = {
        "n_sensors": int(dist.shape[0]), "median_nearest_other_km": median_nearest_other(dist),
        "country_d1_median_km": {str(k): v for k, v in per.items()}, "country_codes": {str(k): v for k, v in
                                                                                       codes.items()},
        "n_countries": len(per), "median_country_d1_median_km": med, "d1_recomputed_max_abs_diff_km": diff,
        "algorithm": ("(i) every one of the n_sensors stations: haversine distance to the nearest other station "
                      "(uk_core.haversine_matrix), median over the stations; (ii) every held-out country (deployment, "
                      "targets from splits/e23_eea2024_fam): median over its stations of d1_km (distance to the "
                      "nearest monitored station, runs/e23_eea/eea2024/cheap/*/sites.csv), then the median of the "
                      "country medians; d1_km recomputed from the coordinates as a check"),
    }
    logger.info("network (i): %d stations, median distance to the nearest other station %.3f km", out["n_sensors"],
                out["median_nearest_other_km"])
    for k, v in per.items():
        logger.info("network (ii): deployment %d (%s), %d stations, median d1 %.3f km", k, codes[k], groups[k].size, v)
    logger.info("network (ii): median over %d countries of the country median d1 = %.3f km; d1 recomputed from the "
                "coordinates, max abs difference %.3g km", len(per), med, diff)
    return out


def _cov_at(keep: np.ndarray, cov: np.ndarray, pos: np.ndarray) -> float:
    k = keep[pos]
    return float(cov[pos][k].sum() / k.sum()) if k.any() else math.nan


def main(argv: list[str] | None = None) -> int:
    """Select, recompute, check and write the data of Fig. 1.

    Returns:
        0 on success, 2 if a main check fails (json written, no csv).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--select-only", action="store_true", help="apply rules 1-3, log them, write nothing else")
    args = ap.parse_args(argv)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True,
                        handlers=[logging.FileHandler(LOG_FILE, mode="w"), logging.StreamHandler()])
    t_start = time.perf_counter()
    meta = json.loads(META.read_text())
    with np.load(NPZ, allow_pickle=False) as z:
        lat, lon, t_ns = z["lat"].astype(float), z["lon"].astype(float), z["t_ns"].astype(np.int64)
    sel = select(lat, lon, read_frozen())
    network = network_distances(sel["dist"], meta, [int(x) for x in sel["ranked_country"]["deploy"]])
    if args.select_only:
        return 0
    dep, b, cands = sel["deploy"], sel["b"], sel["cands"]
    fz = sel["frozen"]
    rc = recompute(dep, cands, b)
    if not np.array_equal(rc["unobs"], sel["targets"]):
        raise RuntimeError("recomputed targets differ from the selection")
    if int(rc["ts_test"].size) != sel["n_test_t"]:
        raise RuntimeError(f"{rc['ts_test'].size} recomputed test times != frozen n_test_t {sel['n_test_t']}")
    hours, split = rc["hours"], rc["split"]
    pos_test = rc["ts_test"] - split

    # rule 3: A = the distance-rule sensor (drawn on the map); section 7's coverage rule is recorded, not drawn
    cov_c = covered(np.abs(rc["y_c"] - rc["pred_c"]), rc["keep_c"], rc["q"])
    n_pairs_c = rc["keep_c"][pos_test].sum(axis=0)
    cov_c_test = np.array([_cov_at(rc["keep_c"][:, k], cov_c[:, k], pos_test) for k in range(cands.size)])
    nn_c, nb_c = nearest(sel["dist"], cands, sel["observed"])
    a_cov, ranked_a = select_monitor_by_coverage(cands, n_pairs_c, cov_c_test, sel["n_test_t"])
    kc = int(np.flatnonzero(cands == a_cov)[0])
    rank_cov = int(np.flatnonzero(ranked_a["sensor"].to_numpy() == a_cov)[0]) + 1
    eligible_set = set(ranked_a["sensor"].tolist())
    per_int = {r["sensor"]: r for r in rc["internal_per_candidate"]}
    for k in np.argsort(cov_c_test, kind="mergesort"):
        s_k = int(cands[k])
        logger.info("window sensor: %d (%s), nearest monitored %d at %.3f km, %d valid test pairs, Split CP "
                    "coverage %.6f, %s; pool-b check: cal pairs equal %s, residual max diff %.3g", s_k,
                    meta["stations"][s_k]["eoi"], int(nb_c[k]), float(nn_c[k]), int(n_pairs_c[k]), cov_c_test[k],
                    "eligible" if s_k in eligible_set else "below 90% of the test times",
                    per_int[s_k]["cal_pairs_equal_pool_b"], per_int[s_k]["cal_residual_max_diff_vs_pool_b"])
    elig_cov = ranked_a["coverage"].to_numpy(dtype=float)
    logger.info("section 7's coverage rule (recorded, not drawn): sensor %d (%s), position %d of %d eligible (%d in the "
                "window, >= %.0f pairs), coverage %.6f; eligible coverages %.6f to %.6f, median %.6f", a_cov,
                meta["stations"][a_cov]["eoi"], rank_cov, len(ranked_a), cands.size, MIN_PAIR_FRAC * sel["n_test_t"],
                cov_c_test[kc], elig_cov.min(), elig_cov.max(), float(np.median(elig_cov)))
    mon_d = sel["monitor_distance_rule"]
    a = int(mon_d["sensor"])
    ka_hits = np.flatnonzero(cands == a)
    if ka_hits.size != 1:
        raise RuntimeError("A is not a monitored sensor inside the window")
    ka = int(ka_hits[0])
    if int(nb_c[ka]) != int(mon_d["nearest_sensor"]) or abs(float(nn_c[ka]) - float(mon_d["nearest_km"])) > 1e-9:
        raise RuntimeError("A's nearest monitored sensor differs between select_monitor and nearest")
    logger.info("rule 3: A = sensor %d (%s), nearest monitored %d at %.3f km; Split CP coverage %.6f on %d valid test "
                "pairs (%s; for the record)", a, meta["stations"][a]["eoi"], int(nb_c[ka]), float(nn_c[ka]),
                cov_c_test[ka], int(n_pairs_c[ka]), "eligible" if a in eligible_set else "not eligible")
    rc.update({"y_a": rc["y_c"][:, ka], "keep_a": rc["keep_c"][:, ka], "pred_a": rc["pred_c"][:, ka]})
    rc["internal"]["a_cal_pairs_equal_pool_b"] = per_int[a]["cal_pairs_equal_pool_b"]
    rc["internal"]["a_cal_residual_max_diff_vs_pool_b"] = per_int[a]["cal_residual_max_diff_vs_pool_b"]

    jb = int(np.flatnonzero(rc["unobs"] == b)[0])
    err_b, err_a = np.abs(rc["y_b"] - rc["pred_b"]), np.abs(rc["y_a"] - rc["pred_a"])
    cov_b_scp = covered(err_b, rc["keep_b"], rc["q"])
    cov_b_gap = covered(err_b, rc["keep_b"], rc["half_gap_b"])
    cov_a_scp = covered(err_a, rc["keep_a"], rc["q"])

    # checks against the frozen outputs
    sites = fz["sites"].set_index("sensor")
    m = fz["metrics"]
    mrow = m[(m["deploy"] == dep) & (m["predictor"] == BASE) & (m["method"] == SCP) & (m["score"] == "abs")].iloc[0]
    fd = fz["fam_deploy"]
    frozen_scp = sites.loc[rc["unobs"], SITE_COL].to_numpy(dtype=float)
    frozen_gap = fz["gapcal"].loc[rc["unobs"], "cov"].to_numpy(dtype=float)
    frozen_loo = fz["loo_sc"].loc[rc["unobs"], "cov"].to_numpy(dtype=float)
    q_fro, w_fro = float(mrow["q_median"]), float(mrow["width"])
    checks = {
        "b_scp_cov_local": float(rc["cov_scp"][jb]), "b_scp_cov_frozen": float(frozen_scp[jb]),
        "b_scp_cov_diff": float(rc["cov_scp"][jb] - frozen_scp[jb]),
        "b_scp_cov_frozen_e17fam_loo_global_sc": float(frozen_loo[jb]),
        "b_scp_cov_diff_vs_loo_global_sc": float(rc["cov_scp"][jb] - frozen_loo[jb]),
        "b_n_test_pairs_local": int(rc["keep_b"][rc["ts_test"] - split].sum()),
        "b_n_test_pairs_frozen": int(sites.loc[b, "n_pairs"]),
        "b_gapcal_cov_local": float(rc["cov_gap"][jb]), "b_gapcal_cov_frozen": float(frozen_gap[jb]),
        "b_gapcal_cov_diff": float(rc["cov_gap"][jb] - frozen_gap[jb]),
        "q_local": rc["q"], "q_frozen_q_median": q_fro, "q_rel_diff_q_median": abs(rc["q"] - q_fro) / q_fro,
        "q_frozen_width_half": w_fro / 2.0, "q_rel_diff_width_half": abs(rc["q"] - w_fro / 2.0) / (w_fro / 2.0),
        "all_targets_scp_cov_max_abs_diff": _max_abs(rc["cov_scp"], frozen_scp),
        "all_targets_gapcal_cov_max_abs_diff": _max_abs(rc["cov_gap"], frozen_gap),
        "q_hat_local": rc["q_hat"], "q_hat_frozen": float(fd[f"q_{GAPCAL}_{BASE}"]),
        "q_hat_rel_diff": abs(rc["q_hat"] - float(fd[f"q_{GAPCAL}_{BASE}"])) / float(fd[f"q_{GAPCAL}_{BASE}"]),
        "floor_local": rc["floor"], "floor_frozen": float(fd[f"h_floor_f01_{BASE}"]),
        "floor_rel_diff": abs(rc["floor"] - float(fd[f"h_floor_f01_{BASE}"])) / float(fd[f"h_floor_f01_{BASE}"]),
        "b_hourly_scp_cov_test_times": _cov_at(rc["keep_b"], cov_b_scp, pos_test),
        "b_hourly_gapcal_cov_test_times": _cov_at(rc["keep_b"], cov_b_gap, pos_test),
        "frozen_fam_failures": fz["fam_failures"], **rc["internal"],
    }
    main_ok = (abs(checks["b_scp_cov_diff"]) <= TOL_COV and abs(checks["b_gapcal_cov_diff"]) <= TOL_COV
               and abs(checks["b_scp_cov_diff_vs_loo_global_sc"]) <= TOL_COV
               and checks["q_rel_diff_q_median"] <= TOL_Q_REL and checks["q_rel_diff_width_half"] <= TOL_Q_REL)
    internal_ok = (checks["b_keep_equal_prepare"] and checks["a_cal_pairs_equal_pool_b"]
                   and checks["candidates_cal_pairs_equal_pool_b"]
                   and all(checks[k] <= TOL_INTERNAL for k in (
                       "b_abs_err_max_diff_vs_prepare", "b_sigma_max_diff_vs_fit_scale",
                       "b_half_gapcal_max_diff_vs_e12", "a_cal_residual_max_diff_vs_pool_b",
                       "candidates_cal_residual_max_diff_vs_pool_b")))
    passed = bool(main_ok and internal_ok)
    checks["tolerances"] = {"coverage_abs": TOL_COV, "q_rel": TOL_Q_REL, "internal_abs": TOL_INTERNAL}
    checks["main_passed"] = bool(main_ok)
    checks["internal_passed"] = bool(internal_ok)
    checks["passed"] = passed
    for k, v in checks.items():
        logger.info("check %s: %s", k, v)

    win = sel["window"]
    info: dict[str, Any] = {
        "figure": "Fig. 1 (plan/figures_v46_spec.md sections 4 and 8)",
        "dataset": "EEA 2024 hourly PM2.5 (data_e23/eea2024)",
        "predictor": BASE, "alpha": ALPHA, "deploy": dep,
        "country_code": meta["stations"][int(sel["targets"][0])]["cc"],
        "targets": [int(x) for x in sel["targets"]],
        "rules": {"country_rank": middle_index(len(sel["ranked_country"])) + 1,
                  "n_countries": len(sel["ranked_country"]), "b_eligible": len(sel["ranked_b"]),
                  "b_min_pairs": MIN_PAIR_FRAC * sel["n_test_t"], "window_min_observed": MIN_WINDOW_OBSERVED,
                  "window_margin": WINDOW_MARGIN, "week_hours": WEEK_HOURS, "week_min_valid": MIN_WEEK_VALID,
                  "a_rule": ("the monitored sensor inside the map window whose distance to the nearest other monitored "
                             "sensor is closest to the network median of that distance (plan/figures_v46_spec.md "
                             "sections 4 and 8; a geometric marker on the map)"),
                  "week_rule": "B alone (plan/figures_v46_spec.md section 8)"},
        "B": {**_station(meta, b), "nearest_monitored": sel["b_nearest"][0], "nearest_km": sel["b_nearest"][1]},
        "A": {**_station(meta, a), "nearest_monitored": int(nb_c[ka]), "nearest_km": float(nn_c[ka]),
              "network_median_nearest_km": mon_d["median_km"],
              "split_cp_cov_test_times": float(cov_c_test[ka]), "n_test_pairs": int(n_pairs_c[ka]),
              "eligible_under_coverage_rule": a in eligible_set},
        "A_coverage_rule": {**_station(meta, a_cov), "nearest_monitored": int(nb_c[kc]), "nearest_km": float(nn_c[kc]),
                            "split_cp_cov_test_times": float(cov_c_test[kc]), "n_test_pairs": int(n_pairs_c[kc]),
                            "n_in_window": int(cands.size), "n_eligible": len(ranked_a), "rank_in_eligible": rank_cov,
                            "min_pairs": MIN_PAIR_FRAC * sel["n_test_t"],
                            "eligible_cov_min": float(elig_cov.min()), "eligible_cov_max": float(elig_cov.max()),
                            "eligible_cov_median": float(np.median(elig_cov)),
                            "rule": ("plan/figures_v46_spec.md section 7 (not used for the figure, section 8): among "
                                     "the monitored sensors inside the map window with valid leave-one-out pairs on "
                                     "at least 90% of the test times, the middle (lower middle) of the Split CP "
                                     "coverage on the test times")},
        "A_candidates": [{"sensor": int(cands[k]), "eoi": meta["stations"][int(cands[k])]["eoi"],
                          "nearest_km": float(nn_c[k]), "n_test_pairs": int(n_pairs_c[k]),
                          "split_cp_cov_test_times": float(cov_c_test[k]),
                          "eligible": int(cands[k]) in eligible_set} for k in range(cands.size)],
        "map_window": {"lat0": win.lat0, "lon0": win.lon0, "half_km": win.half_km, "n_observed": win.n_observed},
        "coverage_frozen": {"b_split_cp": float(frozen_scp[jb]), "b_gapcal": float(frozen_gap[jb]),
                            "deploy_split_cp": float(mrow["cov"])},
        "coverage_local": {"b_split_cp": float(rc["cov_scp"][jb]), "b_gapcal": float(rc["cov_gap"][jb]),
                           "a_split_cp_test_times": _cov_at(rc["keep_a"], cov_a_scp, pos_test),
                           "a_n_test_pairs": int(rc["keep_a"][pos_test].sum())},
        "q": rc["q"], "q_hat": rc["q_hat"], "sigma_floor": rc["floor"], "checks": checks, "network": network,
        "n_test_t": int(rc["ts_test"].size), "n_cal_t": int(rc["ts_cal"].size),
        "evaluation_period": {"first": _iso(t_ns[split]), "last": _iso(t_ns[-1])},
    }
    if passed:
        starts = week_starts(t_ns, split) - split
        start, tab = select_week(starts, rc["keep_b"], cov_b_scp, float(frozen_scp[jb]))
        logger.info("rule 4 (B alone): %d candidate weeks, %d eligible; chosen start %s", len(tab),
                    int(tab["eligible"].sum()), _iso(t_ns[split + start]))
        for _, r in tab.sort_values(["gap", "start"]).head(5).iterrows():
            logger.info("rule 4 closest: start %s, valid B %d, Split CP coverage at B %.4f, gap %.4f",
                        _iso(t_ns[split + int(r["start"])]), int(r["n_valid_b"]), r["cov_b"], r["gap"])
        wk = np.arange(start, start + WEEK_HOURS)
        arr = {k: rc[k][wk] for k in ("y_b", "keep_b", "pred_b", "half_gap_b", "sigma_b", "y_a", "keep_a", "pred_a")}
        table = hourly_table(t_ns, hours[wk], arr, rc["q"], rc["ts_test"], rc["ts_cal"])
        nb, na = int(table["b_valid"].sum()), int(table["a_valid"].sum())
        info["week"] = {
            "start_utc": _iso(t_ns[hours[wk[0]]]), "end_utc": _iso(t_ns[hours[wk[-1]]]),
            "t_index_start": int(hours[wk[0]]), "n_candidates": len(tab), "n_eligible": int(tab["eligible"].sum()),
            "b_valid_hours": nb, "a_valid_hours": na,
            "b_split_cp_cov": float((nb - table["b_missed_scp"].sum()) / nb),
            "b_gapcal_cov": float((nb - table["b_missed_gapcal"].sum()) / nb),
            "a_split_cp_cov": float((na - table["a_missed_scp"].sum()) / na) if na else math.nan,
            "b_missed_split_cp": int(table["b_missed_scp"].sum()), "b_missed_gapcal": int(table["b_missed_gapcal"].sum()),
            "a_missed_split_cp": int(table["a_missed_scp"].sum()), "hours_in_test_times": int(table["in_test"].sum()),
            "hours_in_cal_times": int(table["in_cal"].sum()),
            "b_half_gapcal_min": float(table["b_half_gapcal"].min()),
            "b_half_gapcal_max": float(table["b_half_gapcal"].max()),
        }
        for k, v in info["week"].items():
            logger.info("week %s: %s", k, v)
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(OUT_CSV, index=False, float_format="%.6f")
        logger.info("wrote %s (%d rows)", OUT_CSV, len(table))
    info["environment"] = _environment()
    info["seconds"] = time.perf_counter() - t_start
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(info, indent=2, default=_json_default) + "\n")
    logger.info("wrote %s; checks %s; %.1f s", OUT_JSON, "passed" if passed else "FAILED", info["seconds"])
    return 0 if passed else 2


def _json_default(o: object) -> object:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not serialisable: {type(o)}")


def _environment() -> dict[str, Any]:
    import scipy
    import sklearn

    fam_cfg = json.loads((_deploy_dir(RUN_FAM, 1000) / "config.json").read_text())["environment"]["code_sha256"]
    code = {f: _sha256(_CODE_DIR / f) for f in CODE_FILES}
    return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "code_sha256": code,
            "code_equal_frozen_e17fam": {f: code.get(f) == h for f, h in fam_cfg.items() if f in code},
            "input_sha256": {NPZ.name: _sha256(NPZ),
                             **{f"fam/{p.name}": _sha256(p) for p in sorted(SPLITS_FAM.glob("splits_*.npz"))},
                             **{f"admin/{p.name}": _sha256(p) for p in sorted(SPLITS_ADMIN.glob("splits_*.npz"))}}}


if __name__ == "__main__":
    sys.exit(main())
