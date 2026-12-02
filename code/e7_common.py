"""E7 common pieces: data, deployments, times, four predictors, calibration pools, static pseudo-deployments.

Specification: plan/E7_design.md sections 2, 3.1, 3.4, 3.5, 4.0 and 7; theory in plan/theory_P1-P3.md.

* Deployments and times are those of gate check 1 (code/uk_gate1.py): deployment i of a scheme has the
  same T, and its train / calibration / validation / test times come from sample_times with the gate-1
  seed stable_seed("gate1-run", dataset, scheme, i). Every other random draw uses a new seed that starts
  with "e7-" (stable_seed, i.e. crc32; never hash()).
* Predictors: IDW, kNN mean and LR on the k = 5 nearest valid context sensors (uk_core / uk_gate1; LR is
  fitted on random 20% masks inside O in the train window), plus KRG: local ordinary kriging on the
  k_krig = 30 nearest valid context sensors (taken from the k_krig_search nearest, like the gate-1 rule
  "the k nearest valid among the k_search nearest"), exponential covariance with nugget
  C(h) = sigma2 exp(-h / phi_km) between distinct sensors and sigma2 + tau2 on the diagonal. The
  parameters come from a weighted least-squares fit (Cressie weights) of the pooled empirical
  semivariogram of O in the train window. Two scopes (design 3.5 item 5): "local" (used by KRG), largest
  lag = 0.9 quantile over O of the distance to the k_krig-th nearest other O sensor, capped at half the
  largest O-O distance, 15 bins; "global", largest lag = half the largest O-O distance, 20 bins.
* Scale sigma_hat (design 3.5 item 1): every prediction comes with the standard deviation (ddof = 0) of the
  readings of the k = 5 nearest valid context sensors used at that time (the IDW, kNN and LR neighbours;
  KRG uses the same sigma_hat), floored at eps = 5% of the standard deviation of all valid O readings in
  the train window of the deployment (sigma_floor). Scores: "abs" |y - yhat| or "norm"
  |y - yhat| / sigma_hat; a half-width q in score units is q in the original units for abs and
  q * sigma_hat_t(v) for norm (to_original_units). gather_predictions_sd / gather_batched_sd reproduce
  uk_core.gather_predictions / uk_gate1.gather_batched element by element and add the dispersion.
* Calibration pools of the common practice (one mask per time): SCP-a (random 20% of O), SCP-b (leave one
  sensor out), SCP-c (random round(|T| / n |O|) sensors). IDW, kNN and LR come from
  uk_gate1.random_mask_samples / static_samples; KRG and sigma_hat are computed on exactly the same masks
  (the random masks are replayed from the same seed and checked sample by sample).
* Static pseudo-deployment pool Gamma: 250 static masks inside O (50 random, 50 k-means clusters, 50 discs,
  50 isolated, 50 small: a random centre and its 0-2 nearest O sensors), the pseudo-units (masked sensor,
  mask) with their configuration phi = (log d1, log d5, n_r) and d1, and the residuals and sigma_hat of
  selected pseudo-units on a set of times.

Imported by code/e7_ours.py, code/e7_ours_smoke.py and the E7 worker; not run on its own.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from sklearn.cluster import KMeans

_CODE_DIR = str(Path(__file__).resolve().parent)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from uk_core import NeighbourTable, fit_lr, neighbour_table
from uk_gate1 import (
    Dataset,
    Gate1Config,
    Samples,
    draw_deployment,
    feature_transform,
    geometry,
    load_dataset,
    random_mask_samples,
    sample_times,
    stable_seed,
    static_samples,
    static_table,
)

__all__ = [
    "MASK_TYPES",
    "MECHANISM_TYPES",
    "POOL_NAMES",
    "PREDICTORS",
    "SCORES",
    "VARIO_SCOPES",
    "CovParams",
    "E7Config",
    "EmpiricalVariogram",
    "GammaMasks",
    "PseudoUnits",
    "ResidualPool",
    "SiteGeometry",
    "StaticPredictions",
    "UnitResiduals",
    "deployment",
    "empirical_variogram",
    "fit_semivariogram",
    "fit_variogram",
    "gamma_masks",
    "gather_batched_sd",
    "gather_predictions_sd",
    "load",
    "predict_static",
    "pseudo_units",
    "scp_pools",
    "sigma_floor",
    "target_geometry",
    "times",
    "to_original_units",
    "to_scores",
    "train_lr",
    "unit_index",
    "unit_residuals",
]

logger = logging.getLogger(__name__)

PREDICTORS = ("idw", "knn", "lr", "krg")
MECHANISM_TYPES = ("random", "cluster", "disc", "isolated")
MASK_TYPES = (*MECHANISM_TYPES, "small")
POOL_NAMES = ("a", "b", "c")
SCORES = ("abs", "norm")
VARIO_SCOPES = ("local", "global")


# ----------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class E7Config:
    """Settings of E7 (snapshotted by the scripts that use it).

    Attributes:
        alpha: Miscoverage level (target coverage 1 - alpha).
        delta: PAC level of Ours-PAC.
        k: Neighbours of IDW, kNN and LR.
        k_search: Nearest context sensors searched for the k valid ones (gate-1 rule).
        k_krig: Neighbours of KRG.
        k_krig_search: Nearest context sensors searched for the k_krig valid ones.
        n_per_type: Static masks per type in Gamma (five types, 250 masks).
        frac_random, frac_cluster, frac_disc, frac_isolated: Ranges of the mask fraction f of |O|.
        small_sizes: Sizes of the small masks (drawn uniformly): a centre and its size - 1 nearest O sensors.
        sigma_floor_frac: eps of sigma_hat as a fraction of the standard deviation of the valid O readings in
            the train window.
        isolated_pool_frac: Share of O (largest nearest-neighbour distance) the isolated masks draw from.
        k_clusters_lo, k_clusters_hi: Range of the number of k-means clusters of cluster masks.
        k_u: Pseudo-units of Ours-M and the rank of D_k.
        m_max: Maximum number of pseudo-units (one per sensor) of Ours-PAC.
        m_min: Minimum m of Ours-PAC (ceil(1/delta) - 1 = 9 for delta = 0.1).
        tau_quantile: Quantile of the pool's k_u-th other-mask distance used as the threshold tau.
        tau_max_units: Pseudo-units subsampled to compute tau.
        radius_rank: Rank of the neighbour whose median distance is the radius r of n_r (gate 1, E8).
        vario_bins: Equal-width lag bins of the local empirical semivariogram.
        vario_bins_global: Equal-width lag bins of the global empirical semivariogram.
        vario_max_lag_frac: Cap of the largest local lag, and the largest global lag, as a fraction of the
            largest O-O distance.
        vario_lag_quantile: The largest local lag is this quantile over O of the distance to the k_krig-th
            nearest other O sensor (capped as above), i.e. the lags the kriging systems use.
        vario_min_pairs: Bins with fewer pooled (pair, time) counts are dropped.
        vario_batch_t: Times per batch in the semivariogram.
        krig_rows: (time, target) rows handled at once by KRG.
        krig_systems: Kriging systems solved per numpy call.
        max_redraw: Redraws of a static mask whose context would be smaller than k + 1.
        gate1: The gate-1 configuration (times, LR training, SCP pools).
    """

    alpha: float = 0.1
    delta: float = 0.1
    k: int = 5
    k_search: int = 30
    k_krig: int = 30
    k_krig_search: int = 60
    n_per_type: int = 50
    frac_random: tuple[float, float] = (0.10, 0.30)
    frac_cluster: tuple[float, float] = (0.10, 0.30)
    frac_disc: tuple[float, float] = (0.05, 0.30)
    frac_isolated: tuple[float, float] = (0.10, 0.25)
    small_sizes: tuple[int, ...] = (1, 2, 3)
    sigma_floor_frac: float = 0.05
    isolated_pool_frac: float = 0.4
    k_clusters_lo: int = 8
    k_clusters_hi: int = 15
    k_u: int = 50
    m_max: int = 50
    m_min: int = 9
    tau_quantile: float = 0.99
    tau_max_units: int = 5000
    radius_rank: int = 5
    vario_bins: int = 15
    vario_bins_global: int = 20
    vario_max_lag_frac: float = 0.5
    vario_lag_quantile: float = 0.9
    vario_min_pairs: int = 30
    vario_batch_t: int = 25
    krig_rows: int = 60000
    krig_systems: int = 4096
    max_redraw: int = 50
    gate1: Gate1Config = field(default_factory=Gate1Config)

    def __post_init__(self) -> None:
        """Check that the shared settings agree with the embedded gate-1 configuration.

        Raises:
            ValueError: If alpha, k, k_search or radius_rank differ from gate1, a range is empty, the small
                sizes are empty or below 1, or the sigma floor is not positive.
        """
        for name in ("alpha", "k", "k_search", "radius_rank"):
            if getattr(self, name) != getattr(self.gate1, name):
                raise ValueError(f"E7Config.{name} must equal Gate1Config.{name}")
        if self.k_krig > self.k_krig_search:
            raise ValueError("k_krig must not exceed k_krig_search")
        for name in ("frac_random", "frac_cluster", "frac_disc", "frac_isolated"):
            lo, hi = getattr(self, name)
            if not 0.0 < lo <= hi < 1.0:
                raise ValueError(f"{name} must satisfy 0 < lo <= hi < 1")
        if self.k_clusters_lo > self.k_clusters_hi:
            raise ValueError("k_clusters_lo must not exceed k_clusters_hi")
        if not self.small_sizes or min(self.small_sizes) < 1:
            raise ValueError("small_sizes must be non-empty sizes >= 1")
        if self.sigma_floor_frac <= 0.0:
            raise ValueError("sigma_floor_frac must be positive")

    @property
    def n_gamma(self) -> int:
        """Number of static masks in Gamma (250 by default: 50 per type, five types)."""
        return self.n_per_type * len(MASK_TYPES)

    def frac_range(self, mask_type: str) -> tuple[float, float]:
        """Range of the mask fraction f of a mask type (the four mechanism types; small masks draw a size).

        Args:
            mask_type: One of MECHANISM_TYPES.

        Returns:
            (lo, hi) of f ~ U[lo, hi].

        Raises:
            KeyError: If the type is unknown.
        """
        return {
            "random": self.frac_random, "cluster": self.frac_cluster,
            "disc": self.frac_disc, "isolated": self.frac_isolated,
        }[mask_type]


@dataclass(frozen=True)
class CovParams:
    """Exponential covariance with nugget (working covariance of KRG, SW, GSCP and sLSCP).

    C(h) = sigma2 * exp(-h / phi_km) between two distinct sensors at distance h (also when h = 0 for two
    co-located sensors), and sigma2 + tau2 for a sensor with itself. Semivariogram for h > 0:
    gamma(h) = tau2 + sigma2 * (1 - exp(-h / phi_km)).

    Attributes:
        sigma2: Partial sill.
        phi_km: Range parameter in km (practical range about 3 phi_km).
        tau2: Nugget.
    """

    sigma2: float
    phi_km: float
    tau2: float

    def cross(self, h: np.ndarray) -> np.ndarray:
        """Covariance between distinct sensors at distances h (km)."""
        return self.sigma2 * np.exp(-np.asarray(h, dtype=np.float64) / self.phi_km)

    def matrix(self, dist: np.ndarray) -> np.ndarray:
        """Covariance matrix of a set of sensors from their (m, m) distance matrix (nugget on the diagonal)."""
        c = self.cross(dist)
        c[np.diag_indices_from(c)] += self.tau2
        return c

    def semivariogram(self, h: np.ndarray) -> np.ndarray:
        """Model semivariogram at lags h > 0 (km)."""
        return self.tau2 + self.sigma2 * (1.0 - np.exp(-np.asarray(h, dtype=np.float64) / self.phi_km))


# ----------------------------------------------------------------------------- data, deployments, times


def load(data_dir: Path | str, name: str, cfg: E7Config | None = None) -> Dataset:
    """Load data/clean/<name>.npz with the gate-1 loader (road matrices for METR-LA and PEMS-BAY).

    Args:
        data_dir: The project's data directory (contains clean/).
        name: Dataset name (aqi36, aqi437, metr_la, pems_bay).
        cfg: E7 settings (default E7Config()).

    Returns:
        The gate-1 Dataset (distances in km, r_sph = median distance to the 5th nearest other sensor).

    Raises:
        ValueError: If a road matrix does not match the dataset ids.
    """
    cfg = cfg or E7Config()
    return load_dataset(Path(data_dir), name, cfg.gate1)


def deployment(
    ds: Dataset, scheme: str, i: int, cfg: E7Config | None = None
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Deployment i of a hold-out scheme, identical to gate check 1.

    Args:
        ds: Dataset.
        scheme: random, cluster or isolated.
        i: Deployment index.
        cfg: E7 settings (default E7Config()).

    Returns:
        (T, O, f, K): sorted unobserved and observed sensor indices, the target hold-out fraction and the
        number of k-means clusters (-1 unless scheme == "cluster").

    Raises:
        ValueError: If the scheme is unknown.
    """
    cfg = cfg or E7Config()
    unobs, f, kc = draw_deployment(ds, scheme, i, cfg.gate1)
    obs = np.setdiff1d(np.arange(ds.values.shape[1]), unobs, assume_unique=True)
    return unobs, obs, f, kc


def times(
    ds: Dataset, obs: np.ndarray, scheme: str, i: int, cfg: E7Config | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train, calibration, validation and test times of deployment i, identical to gate check 1.

    The generator is seeded with stable_seed("gate1-run", dataset, scheme, i) and used only for
    sample_times, as the first draws of gate check 1.

    Args:
        ds: Dataset.
        obs: Observed sensors O of the deployment.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings (default E7Config()).

    Returns:
        (ts_train, ts_cal, ts_val, ts_test), sorted time indices.
    """
    cfg = cfg or E7Config()
    rng = np.random.default_rng(stable_seed("gate1-run", ds.name, scheme, i))
    return sample_times(ds, obs, cfg.gate1, rng)


def train_lr(
    ds: Dataset, obs: np.ndarray, ts_train: np.ndarray, cfg: E7Config, seed_parts: tuple[object, ...]
) -> np.ndarray:
    """Fit LR as in gate check 1: random 20% masks inside O at the train times, OLS with intercept.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        ts_train: Train times.
        cfg: E7 settings.
        seed_parts: (dataset, scheme, deployment) of the seed stable_seed("e7-lr", *seed_parts).

    Returns:
        Coefficients (k + 1,): intercept, then the 1st..kth nearest valid neighbour.
    """
    rng = np.random.default_rng(stable_seed("e7-lr", *seed_parts))
    m_a = max(1, round(cfg.gate1.mask_frac * obs.size))
    train = random_mask_samples(ds, obs, ts_train, m_a, cfg.gate1, rng, with_geo=False)
    return fit_lr(train.feats, train.y)


# ----------------------------------------------------------------------------- scale sigma_hat and scores


def sigma_floor(ds: Dataset, obs: np.ndarray, ts_train: np.ndarray, cfg: E7Config | None = None) -> float:
    """Floor eps of sigma_hat: sigma_floor_frac times the standard deviation of all valid O train readings.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        ts_train: Train times of the deployment.
        cfg: E7 settings (default E7Config()).

    Returns:
        eps > 0 (ddof = 0 standard deviation over every valid (time, sensor) reading of O).

    Raises:
        ValueError: If O has no valid train reading or the readings are constant.
    """
    cfg = cfg or E7Config()
    m = ds.valid[ts_train][:, obs]
    if not m.any():
        raise ValueError(f"{ds.name}: no valid O reading in the train window")
    eps = float(cfg.sigma_floor_frac * ds.values[ts_train][:, obs][m].std())
    if not eps > 0.0:
        raise ValueError(f"{ds.name}: constant O readings in the train window, no positive sigma floor")
    return eps


def _gather_core(
    v: np.ndarray, mv: np.ndarray, nb_dist: np.ndarray, k: int, floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Body of uk_core.gather_predictions / uk_gate1.gather_batched (same operations) plus the dispersion.

    Args:
        v: (B, m, K) readings of the sorted neighbours.
        mv: (B, m, K) their validity.
        nb_dist: Distances broadcastable to (B, m, K) (km).
        k: Number of neighbours used.
        floor: Floor on distances in the IDW weights.

    Returns:
        (knn, idw, feats, ok, sd): sd is the ddof-0 standard deviation of the readings of the (at most) k
        nearest valid neighbours, 0 where fewer than two are used and where ok is False.
    """
    cum = np.cumsum(mv, axis=2)
    sel = mv & (cum <= k)
    n_sel = sel.sum(axis=2)
    vz = np.where(sel, v, 0.0)
    knn = vz.sum(axis=2) / np.maximum(n_sel, 1)
    w = sel / np.maximum(nb_dist, floor)
    idw = (w * vz).sum(axis=2) / np.maximum(w.sum(axis=2), 1e-12)
    feats = np.empty(v.shape[:2] + (k,), dtype=np.float64)
    for j in range(k):
        mj = sel & (cum == j + 1)
        fj = np.where(mj, v, 0.0).sum(axis=2)
        feats[..., j] = np.where(mj.any(axis=2), fj, knn)
    dev = np.where(sel, v - knn[:, :, None], 0.0)
    sd = np.sqrt((dev * dev).sum(axis=2) / np.maximum(n_sel, 1))
    return knn, idw, feats, n_sel > 0, sd


def gather_predictions_sd(
    values: np.ndarray, valid: np.ndarray, ts: np.ndarray, table: NeighbourTable, k: int, dist_floor_km: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """uk_core.gather_predictions (identical outputs) plus the dispersion of the neighbours used.

    Args:
        values: (T, n) readings.
        valid: (T, n) validity mask.
        ts: Time indices, shape (nt,).
        table: Neighbour table of the targets (static over the times).
        k: Number of neighbours.
        dist_floor_km: Floor on distances in the IDW weights.

    Returns:
        (knn, idw, feats, ok, sd): the first four as uk_core.gather_predictions; sd (nt, n_targets) is the
        ddof-0 standard deviation of the readings of the k nearest valid context sensors (unfloored).
    """
    v = values[ts][:, table.idx]
    m = valid[ts][:, table.idx]
    return _gather_core(v, m, table.dist[None, :, :], k, dist_floor_km)


def gather_batched_sd(
    values: np.ndarray, valid: np.ndarray, ts: np.ndarray, nb_idx: np.ndarray, nb_dist: np.ndarray, k: int,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """uk_gate1.gather_batched (identical outputs, one neighbour table per time) plus the dispersion.

    Args:
        values: (T, n) readings.
        valid: (T, n) validity mask.
        ts: (B,) time indices.
        nb_idx: (B, m, K) neighbour sensors at each time, nearest first.
        nb_dist: (B, m, K) their distances (km).
        k: Number of neighbours.
        floor: Floor on distances in the IDW weights.

    Returns:
        (knn, idw, feats, ok, sd), as gather_predictions_sd with a leading time axis of size B.
    """
    v = values[ts[:, None, None], nb_idx]
    mv = valid[ts[:, None, None], nb_idx]
    return _gather_core(v, mv, nb_dist, k, floor)


def _floored(sd: np.ndarray, ok: np.ndarray, eps: float) -> np.ndarray:
    """sigma_hat = max(sd, eps) where a prediction exists (ok), NaN elsewhere."""
    return np.where(ok, np.maximum(sd, eps), np.nan)


def _check_score(score: str) -> None:
    """Raise ValueError unless score is one of SCORES."""
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}, got {score!r}")


def to_scores(abs_err: np.ndarray, sigma: np.ndarray, score: str) -> np.ndarray:
    """Conformity scores from absolute errors: abs_err ("abs") or abs_err / sigma_hat ("norm").

    Args:
        abs_err: Absolute errors |y - yhat| (NaN where invalid).
        sigma: sigma_hat of the same entries (NaN where no prediction exists).
        score: "abs" or "norm".

    Returns:
        Scores with the shape and dtype of abs_err; NaN propagates.

    Raises:
        ValueError: If the score is unknown.
    """
    _check_score(score)
    return abs_err if score == "abs" else abs_err / sigma


def to_original_units(q: np.ndarray | float, sigma: np.ndarray, score: str = "norm") -> np.ndarray:
    """Half-widths in the original units at every (time, target): q ("abs") or q * sigma_hat_t(v) ("norm").

    Args:
        q: Half-width of every target in score units, (n_targets,) or a scalar; inf allowed.
        sigma: (n_times, n_targets) sigma_hat of the targets (NaN where no prediction exists).
        score: Score the half-widths were computed on.

    Returns:
        (n_times, n_targets) float64 half-widths; for "norm" NaN where sigma_hat is NaN and inf where q is.

    Raises:
        ValueError: If the score is unknown.
    """
    _check_score(score)
    sigma = np.asarray(sigma, dtype=np.float64)
    qq = np.broadcast_to(np.asarray(q, dtype=np.float64), sigma.shape[1:])
    if score == "abs":
        return np.broadcast_to(qq[None, :], sigma.shape).copy()
    return qq[None, :] * sigma


# ----------------------------------------------------------------------------- semivariogram


@dataclass(frozen=True)
class EmpiricalVariogram:
    """Pooled empirical semivariogram of O.

    Attributes:
        h: Mean lag of each kept bin (km).
        gamma: Semivariance of each kept bin.
        n_pairs: Pooled (sensor pair, time) counts of each kept bin.
        max_lag: Largest lag used (km).
        scope: "local" or "global".
        n_bins: Equal-width bins before dropping the sparse ones.
    """

    h: np.ndarray
    gamma: np.ndarray
    n_pairs: np.ndarray
    max_lag: float
    scope: str = "local"
    n_bins: int = 0


def empirical_variogram(
    ds: Dataset, obs: np.ndarray, ts: np.ndarray, cfg: E7Config, scope: str = "local"
) -> EmpiricalVariogram:
    """Empirical semivariogram of O pooled over times (great-circle lags, equal-width bins).

    At every time the mean of the valid O readings is subtracted (this leaves the pairwise differences,
    hence the semivariances, unchanged); 0.5 (r_i - r_j)^2 is averaged over the valid pairs and times in
    each lag bin. Largest lag:
      * local: the vario_lag_quantile over O of the distance to the k_krig-th nearest other O sensor (the
        lags the kriging systems use), capped at vario_max_lag_frac of the largest O-O distance;
        vario_bins bins;
      * global: vario_max_lag_frac of the largest O-O distance; vario_bins_global bins.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        ts: Times (the train window).
        cfg: E7 settings.
        scope: "local" or "global".

    Returns:
        EmpiricalVariogram with the bins that have at least vario_min_pairs counts.

    Raises:
        ValueError: If the scope is unknown or fewer than three bins are left.
    """
    if scope not in VARIO_SCOPES:
        raise ValueError(f"scope must be one of {VARIO_SCOPES}, got {scope!r}")
    n_o = obs.size
    d_oo = ds.dist[np.ix_(obs, obs)]
    iu, ju = np.triu_indices(n_o, k=1)
    h_all = d_oo[iu, ju]
    half = cfg.vario_max_lag_frac * h_all.max()
    if scope == "local":
        kth = min(cfg.k_krig, n_o - 1)
        dd = np.partition(d_oo + np.diag(np.full(n_o, np.inf)), kth - 1, axis=1)[:, kth - 1]
        max_lag = float(min(np.quantile(dd, cfg.vario_lag_quantile), half))
        nb = cfg.vario_bins
    else:
        max_lag = float(half)
        nb = cfg.vario_bins_global
    use = h_all <= max_lag
    iu, ju, h = iu[use], ju[use], h_all[use]
    edges = np.linspace(0.0, max_lag, nb + 1)
    b = np.clip(np.searchsorted(edges, h, side="right") - 1, 0, nb - 1)
    s = np.zeros(nb)
    c = np.zeros(nb)
    hs = np.zeros(nb)
    for start in range(0, ts.size, cfg.vario_batch_t):
        tb = ts[start : start + cfg.vario_batch_t]
        v = ds.values[tb][:, obs]
        m = ds.valid[tb][:, obs]
        cnt = m.sum(axis=1, keepdims=True)
        mean = np.where(m, v, 0.0).sum(axis=1, keepdims=True) / np.maximum(cnt, 1)
        r = np.where(m, v - mean, 0.0)
        pv = m[:, iu] & m[:, ju]
        d2 = np.where(pv, 0.5 * (r[:, iu] - r[:, ju]) ** 2, 0.0)
        npair = pv.sum(axis=0).astype(np.float64)
        s += np.bincount(b, weights=d2.sum(axis=0), minlength=nb)
        c += np.bincount(b, weights=npair, minlength=nb)
        hs += np.bincount(b, weights=npair * h, minlength=nb)
    keep = c >= cfg.vario_min_pairs
    if keep.sum() < 3:
        raise ValueError(f"{ds.name}: only {int(keep.sum())} semivariogram bins with enough pairs")
    return EmpiricalVariogram(h=hs[keep] / c[keep], gamma=s[keep] / c[keep], n_pairs=c[keep], max_lag=max_lag,
                              scope=scope, n_bins=nb)


def fit_variogram(
    ds: Dataset, obs: np.ndarray, ts_train: np.ndarray, cfg: E7Config | None = None, scope: str = "local"
) -> CovParams:
    """Fit the exponential-plus-nugget semivariogram to the pooled empirical one of O (train window).

    Args:
        ds: Dataset.
        obs: Observed sensors O (only their readings are used).
        ts_train: Train times.
        cfg: E7 settings (default E7Config()).
        scope: "local" (KRG) or "global" (empirical_variogram).

    Returns:
        CovParams(sigma2, phi_km, tau2).

    Raises:
        ValueError: If the scope is unknown or the semivariogram has fewer than three usable bins.
        RuntimeError: If no start converges to finite parameters.
    """
    cfg = cfg or E7Config()
    return fit_semivariogram(empirical_variogram(ds, obs, ts_train, cfg, scope), ds.name)


def fit_semivariogram(ev: EmpiricalVariogram, name: str = "") -> CovParams:
    """Weighted least-squares fit of the exponential-plus-nugget model to an empirical semivariogram.

    Cressie (1985) weights: minimise sum_b N_b (gamma_hat_b / gamma(h_b) - 1)^2 over log-parameters with box
    bounds relative to the largest bin value and the largest lag (all three parameters strictly positive),
    from a small grid of starting values; the best fit is returned.

    Args:
        ev: Empirical semivariogram (empirical_variogram).
        name: Dataset name for the log.

    Returns:
        CovParams(sigma2, phi_km, tau2).

    Raises:
        RuntimeError: If no start converges to finite parameters.
    """
    scale = float(ev.gamma.max())
    w = np.sqrt(ev.n_pairs / ev.n_pairs.sum())

    def resid(theta: np.ndarray) -> np.ndarray:
        tau2, sigma2, phi = np.exp(theta)
        model = tau2 + sigma2 * (1.0 - np.exp(-ev.h / phi))
        return w * (ev.gamma / model - 1.0)

    lo = np.log([1e-4 * scale, 1e-4 * scale, 1e-2 * ev.max_lag])
    hi = np.log([2.0 * scale, 10.0 * scale, 50.0 * ev.max_lag])
    best: tuple[float, np.ndarray] | None = None
    for nug_frac in (0.05, 0.3, 0.7):
        for phi_frac in (0.1, 0.3, 1.0, 3.0):
            x0 = np.log([nug_frac * scale, (1.0 - nug_frac) * scale + 1e-12, phi_frac * ev.max_lag])
            x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
            sol = least_squares(resid, x0, bounds=(lo, hi), method="trf")
            if np.all(np.isfinite(sol.x)) and (best is None or sol.cost < best[0]):
                best = (float(sol.cost), sol.x)
    if best is None:
        raise RuntimeError(f"{name}: {ev.scope} semivariogram fit failed")
    tau2, sigma2, phi = (float(v) for v in np.exp(best[1]))
    logger.debug("%s %s variogram: tau2=%.4g sigma2=%.4g phi=%.4g km (max lag %.1f km, %d bins)",
                 name, ev.scope, tau2, sigma2, phi, ev.max_lag, ev.h.size)
    return CovParams(sigma2=sigma2, phi_km=phi, tau2=tau2)


# ----------------------------------------------------------------------------- KRG


@dataclass(frozen=True)
class _KrigeTable:
    """Covariance of all sensors extended so that one gather gives a whole bordered kriging matrix.

    Index layout: 0..n-1 sensors (covariance, tiny jitter on the diagonal); n..n+K-1 one dummy per slot
    (unit diagonal, zero elsewhere) for unused slots; n+K the border (1 against sensors, 0 against dummies
    and itself); n+K+1 the border of a system without any used slot (unit diagonal, zero elsewhere).
    """

    ext: np.ndarray
    n: int
    k: int
    cov: CovParams


def _krige_table(ds: Dataset, cov: CovParams, cfg: E7Config) -> _KrigeTable:
    """Build the extended covariance table of a dataset for kriging systems of up to k_krig neighbours."""
    n, kk = ds.dist.shape[0], cfg.k_krig
    ext = np.zeros((n + kk + 2, n + kk + 2))
    ext[:n, :n] = cov.matrix(ds.dist)
    ext[np.arange(n), np.arange(n)] += 1e-10 * (cov.sigma2 + cov.tau2)
    dummies = np.arange(n, n + kk)
    ext[dummies, dummies] = 1.0
    ext[n + kk, :n] = 1.0
    ext[:n, n + kk] = 1.0
    ext[n + kk + 1, n + kk + 1] = 1.0
    return _KrigeTable(ext=ext, n=n, k=kk, cov=cov)


def _pack_rows(sel: np.ndarray) -> np.ndarray:
    """Pack boolean rows (N, K) into uint64 words (N, ceil(K / 64))."""
    n, ks = sel.shape
    nbytes = (ks + 7) // 8
    words = (nbytes + 7) // 8
    packed = np.zeros((n, words * 8), dtype=np.uint8)
    packed[:, :nbytes] = np.packbits(sel, axis=1)
    return packed.view(np.uint64)


def _unique_rows(group: np.ndarray, words: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Representatives and inverse of the distinct (group, words) rows (lexicographic sort).

    Returns:
        (rep, inv): index of one row per distinct key, and for every row the position of its key in rep.
    """
    keys = tuple(words[:, j] for j in range(words.shape[1] - 1, -1, -1)) + (group,)
    order = np.lexsort(keys)
    new = np.ones(order.size, dtype=bool)
    for key in keys:
        ks = key[order]
        new[1:] &= ks[1:] == ks[:-1]
    new = ~new
    new[0] = True
    uid = np.cumsum(new) - 1
    inv = np.empty(order.size, dtype=np.intp)
    inv[order] = uid
    return order[new], inv


def _first_slots(sel: np.ndarray, kk: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the True entries of each row (at most kk per row), packed to the left.

    Returns:
        (pos, slot): (N, kk) column positions (0 where unused) and whether the slot is used.
    """
    rows, cols = np.nonzero(sel)
    rank = (np.cumsum(sel, axis=1) - 1)[rows, cols]
    pos = np.zeros((sel.shape[0], kk), dtype=np.intp)
    slot = np.zeros((sel.shape[0], kk), dtype=bool)
    pos[rows, rank] = cols
    slot[rows, rank] = True
    return pos, slot


def _krige_weights(
    nb: np.ndarray, d0: np.ndarray, slot: np.ndarray, kt: _KrigeTable, max_systems: int
) -> np.ndarray:
    """Ordinary-kriging weights of a batch of systems (bordered (K + 1) x (K + 1) solves).

    Args:
        nb: (U, K) neighbour sensor indices (ignored where slot is False).
        d0: (U, K) distances from the target to the neighbours (km).
        slot: (U, K) True where the slot holds a used neighbour.
        kt: Extended covariance table.
        max_systems: Systems per numpy solve call.

    Returns:
        (U, K) weights, zero at unused slots and in rows without any used slot; used weights sum to 1.
    """
    u, kk = nb.shape
    w = np.zeros((u, kk))
    if u == 0 or kk == 0:
        return w
    idx = np.empty((u, kk + 1), dtype=np.intp)
    idx[:, :kk] = np.where(slot, nb, kt.n + np.arange(kk)[None, :])
    idx[:, kk] = np.where(slot.any(axis=1), kt.n + kt.k, kt.n + kt.k + 1)
    rhs_all = np.zeros((u, kk + 1, 1))
    rhs_all[:, :kk, 0] = np.where(slot, kt.cov.cross(d0), 0.0)
    rhs_all[:, kk, 0] = 1.0
    size = kt.ext.shape[0]
    flat = kt.ext.ravel()
    for s0 in range(0, u, max_systems):
        ii = idx[s0 : s0 + max_systems]
        a = np.take(flat, ii[:, :, None] * size + ii[:, None, :])
        x = np.linalg.solve(a, rhs_all[s0 : s0 + max_systems])[:, :kk, 0]
        w[s0 : s0 + max_systems] = x
    w[~slot] = 0.0
    return w


def _krige_rows(
    ds: Dataset, t: np.ndarray, nb_idx: np.ndarray, nb_dist: np.ndarray, kt: _KrigeTable, cfg: E7Config,
    group: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """KRG predictions of N (target, time) rows.

    Each row uses the k_krig nearest neighbours with a valid reading at its time among its sorted
    neighbour list. Rows with the same group id share the target and the neighbour list, so rows with the
    same group and the same set of used neighbours share one kriging system (solved once).

    Args:
        ds: Dataset.
        t: (N,) time index of each row.
        nb_idx: (N, Ks) neighbour sensors of each row, nearest first.
        nb_dist: (N, Ks) their distances to the row's target (km).
        kt: Extended covariance table.
        cfg: E7 settings.
        group: (N,) ids of rows sharing target and neighbour list, or None (every row its own system).

    Returns:
        (pred, ok): (N,) predictions and whether at least one valid neighbour was used.
    """
    n = t.size
    if n == 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    mv = ds.valid[t[:, None], nb_idx]
    sel = mv & (np.cumsum(mv, axis=1) <= cfg.k_krig)
    kk = min(cfg.k_krig, nb_idx.shape[1])
    if group is None:
        rep = np.arange(n)
        inv = rep
    else:
        rep, inv = _unique_rows(np.asarray(group, dtype=np.uint64), _pack_rows(sel))
    pos, slot = _first_slots(sel[rep], kk)
    nb = np.take_along_axis(nb_idx[rep], pos, axis=1)
    d0 = np.take_along_axis(nb_dist[rep], pos, axis=1)
    w = _krige_weights(nb, d0, slot, kt, cfg.krig_systems)
    slot_rows = slot[inv]
    y = np.where(slot_rows, ds.values[t[:, None], nb[inv]], 0.0)
    return (w[inv] * y).sum(axis=1), slot_rows.any(axis=1)


def _krige_static(
    ds: Dataset, ts: np.ndarray, table: NeighbourTable, kt: _KrigeTable, cfg: E7Config
) -> tuple[np.ndarray, np.ndarray]:
    """KRG for targets with a static neighbour table at times ts (systems shared across times).

    Args:
        ds: Dataset.
        ts: (nt,) times.
        table: Neighbour table of the targets (k_krig_search nearest context sensors).
        kt: Extended covariance table.
        cfg: E7 settings.

    Returns:
        (pred, ok), each (nt, n_targets).
    """
    nt, ntg = ts.size, table.idx.shape[0]
    pred = np.zeros((nt, ntg))
    ok = np.zeros((nt, ntg), dtype=bool)
    if nt == 0 or ntg == 0:
        return pred, ok
    per = max(1, cfg.krig_rows // nt)
    for j0 in range(0, ntg, per):
        js = np.arange(j0, min(ntg, j0 + per))
        j_rows = np.tile(js, nt)
        t_rows = np.repeat(ts, js.size)
        p, o = _krige_rows(ds, t_rows, table.idx[j_rows], table.dist[j_rows], kt, cfg, j_rows)
        pred[:, js] = p.reshape(nt, js.size)
        ok[:, js] = o.reshape(nt, js.size)
    return pred, ok


# ----------------------------------------------------------------------------- static predictions


@dataclass(frozen=True)
class StaticPredictions:
    """Predictions of the four predictors for targets from a static context, with sigma_hat.

    Attributes:
        preds: {predictor: (n_times, n_targets)} for PREDICTORS.
        ok: (n_times, n_targets) at least one of the k_search nearest context sensors has a valid reading
            (the gate-1 rule; KRG is defined there too).
        sigma: (n_times, n_targets) sigma_hat (float64): the ddof-0 standard deviation of the k nearest
            valid context readings floored at eps, NaN where ok is False. Shared by the four predictors.
    """

    preds: dict[str, np.ndarray]
    ok: np.ndarray
    sigma: np.ndarray

    def scores(self, y: np.ndarray, predictor: str, score: str = "abs", valid: np.ndarray | None = None) -> np.ndarray:
        """Scores against readings y: |y - yhat| ("abs") or |y - yhat| / sigma_hat ("norm").

        Args:
            y: (n_times, n_targets) readings of the targets (evaluation only).
            predictor: One of PREDICTORS.
            score: "abs" or "norm".
            valid: Optional (n_times, n_targets) validity of y.

        Returns:
            (n_times, n_targets) float64 scores, NaN where ok (and valid, if given) is False.

        Raises:
            ValueError: If the score is unknown.
        """
        keep = self.ok if valid is None else self.ok & valid
        err = np.where(keep, np.abs(np.asarray(y, dtype=np.float64) - self.preds[predictor]), np.nan)
        return to_scores(err, self.sigma, score)


def _predict_static(
    ds: Dataset, targets: np.ndarray, context: np.ndarray, ts: np.ndarray, cfg: E7Config,
    beta: np.ndarray, kt: _KrigeTable, eps: float,
) -> StaticPredictions:
    """predict_static with a prebuilt extended covariance table."""
    targets = np.asarray(targets, dtype=int)
    context = np.asarray(context, dtype=int)
    nt, ntg = ts.size, targets.size
    out = {p: np.zeros((nt, ntg)) for p in PREDICTORS}
    ok = np.zeros((nt, ntg), dtype=bool)
    sigma = np.full((nt, ntg), np.nan)
    if nt == 0 or ntg == 0:
        return StaticPredictions(preds=out, ok=ok, sigma=sigma)
    tab = neighbour_table(ds.dist, targets, context, cfg.k_search)
    per_t = max(1, cfg.krig_rows // ntg)
    for s0 in range(0, nt, per_t):
        tb = ts[s0 : s0 + per_t]
        knn, idw, feats, okb, sd = gather_predictions_sd(ds.values, ds.valid, tb, tab, cfg.k,
                                                         cfg.gate1.dist_floor_km)
        sl = slice(s0, s0 + tb.size)
        out["idw"][sl] = idw
        out["knn"][sl] = knn
        out["lr"][sl] = beta[0] + feats @ beta[1:]
        ok[sl] = okb
        sigma[sl] = _floored(sd, okb, eps)
    tab_k = neighbour_table(ds.dist, targets, context, cfg.k_krig_search)
    out["krg"], _ = _krige_static(ds, ts, tab_k, kt, cfg)
    return StaticPredictions(preds=out, ok=ok, sigma=sigma)


def predict_static(
    ds: Dataset, targets: np.ndarray, context: np.ndarray, ts: np.ndarray, cfg: E7Config,
    beta: np.ndarray, cov: CovParams, *, eps: float,
) -> StaticPredictions:
    """Predictions of IDW, kNN, LR and KRG for targets from a static context at times ts, with sigma_hat.

    IDW, kNN and LR use the k nearest valid context sensors among the k_search nearest (identical to
    uk_core and gate check 1); KRG uses the k_krig nearest valid among the k_krig_search nearest. sigma_hat
    is the dispersion of the k IDW / kNN / LR neighbours, floored at eps, for all four predictors.

    Args:
        ds: Dataset.
        targets: Sensors to predict (n_targets,).
        context: Sensors whose readings may be used (must not contain the targets).
        ts: Times (n_times,).
        cfg: E7 settings.
        beta: LR coefficients (train_lr).
        cov: KRG covariance parameters (fit_variogram, local scope).
        eps: Floor of sigma_hat (sigma_floor).

    Returns:
        StaticPredictions (preds, ok, sigma), each (n_times, n_targets).
    """
    return _predict_static(ds, targets, context, ts, cfg, beta, _krige_table(ds, cov, cfg), eps)


# ----------------------------------------------------------------------------- per-time calibration pools


@dataclass(frozen=True)
class ResidualPool:
    """Calibration samples of a per-time masking scheme (SCP-a, SCP-b, SCP-c).

    Attributes:
        name: a, b or c.
        loc: (N,) masked (predicted) sensor.
        t: (N,) time index.
        y: (N,) its reading.
        preds: {predictor: (N,) prediction} for PREDICTORS.
        sigma: (N,) sigma_hat of the prediction (the k nearest valid context readings of that time, floored
            at eps); shared by the four predictors.
        phi_sph: (N, 3) configuration (log d1, log d5, n_r) against the context of that time, spherical.
        phi_road: (N, 3) road-network version (METR-LA, PEMS-BAY) or None.
        d1: (N,) spherical distance to the nearest context sensor (km).
        d1_road: (N,) road version or None.
        mask_size: Sensors masked at each time (1 for the leave-one-out pool b).
    """

    name: str
    loc: np.ndarray
    t: np.ndarray
    y: np.ndarray
    preds: dict[str, np.ndarray]
    sigma: np.ndarray
    phi_sph: np.ndarray
    phi_road: np.ndarray | None
    d1: np.ndarray
    d1_road: np.ndarray | None
    mask_size: int

    def residuals(self, predictor: str) -> np.ndarray:
        """Absolute residuals |y - prediction| of one predictor, (N,) (same as scores(predictor, "abs"))."""
        return np.abs(self.y - self.preds[predictor])

    def scores(self, predictor: str, score: str = "abs") -> np.ndarray:
        """Scores of one predictor, (N,): |y - yhat| ("abs") or |y - yhat| / sigma_hat ("norm").

        Raises:
            ValueError: If the score is unknown.
        """
        return to_scores(self.residuals(predictor), self.sigma, score)

    def __len__(self) -> int:
        """Number of samples."""
        return int(self.y.size)


def _pool_from_samples(
    name: str, s: Samples, beta: np.ndarray, krg: np.ndarray, sigma: np.ndarray, mask_size: int
) -> ResidualPool:
    """ResidualPool from gate-1 Samples plus the KRG predictions and sigma_hat of the same rows."""
    preds = s.preds(beta)
    preds["krg"] = krg
    return ResidualPool(
        name=name, loc=s.loc, t=s.t, y=s.y, preds=preds, sigma=sigma,
        phi_sph=feature_transform(s.geo_sph), phi_road=None if s.geo_road is None else feature_transform(s.geo_road),
        d1=s.geo_sph[:, 0].copy(), d1_road=None if s.geo_road is None else s.geo_road[:, 0].copy(),
        mask_size=mask_size,
    )


def _replay_random_masks(
    ds: Dataset, obs: np.ndarray, ts: np.ndarray, m: int, cfg: E7Config, rng: np.random.Generator,
    samples: Samples, kt: _KrigeTable, eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """KRG and sigma_hat on the per-time random masks of random_mask_samples, replayed from the same seed.

    The neighbours of IDW / kNN / LR (and of sigma_hat) are the first k_search of the stable distance sort,
    as in uk_gate1.random_mask_samples; KRG uses the first k_krig_search.

    Returns:
        (krg, sigma), each (N,) in the row order of the samples.

    Raises:
        RuntimeError: If the replayed (sensor, time) rows or their kNN / IDW predictions differ from the
            samples.
    """
    g = cfg.gate1
    n_o = obs.size
    preds: list[np.ndarray] = []
    sigmas: list[np.ndarray] = []
    knns: list[np.ndarray] = []
    idws: list[np.ndarray] = []
    locs: list[np.ndarray] = []
    tts: list[np.ndarray] = []
    for start in range(0, ts.size, g.batch_t):
        tb = ts[start : start + g.batch_t]
        order = np.argsort(rng.random((tb.size, n_o)), axis=1)
        masked, context = obs[order[:, :m]], obs[order[:, m:]]
        d = ds.dist[masked[:, :, None], context[:, None, :]]
        ks = min(g.k_search, context.shape[1])
        ks2 = min(cfg.k_krig_search, context.shape[1])
        o = np.argsort(d, axis=2, kind="stable")[:, :, :ks2]
        nb_idx = np.take_along_axis(np.broadcast_to(context[:, None, :], d.shape), o, axis=2)
        nb_dist = np.take_along_axis(d, o, axis=2)
        knn, idw, _feats, ok, sd = gather_batched_sd(
            ds.values, ds.valid, tb, np.ascontiguousarray(nb_idx[:, :, :ks]),
            np.ascontiguousarray(nb_dist[:, :, :ks]), g.k, g.dist_floor_km)
        keep = ok & ds.valid[tb[:, None], masked]
        tt = np.broadcast_to(tb[:, None], masked.shape)[keep]
        p, _ = _krige_rows(ds, tt, nb_idx[keep], nb_dist[keep], kt, cfg, None)
        preds.append(p)
        sigmas.append(_floored(sd[keep], ok[keep], eps))
        knns.append(knn[keep])
        idws.append(idw[keep])
        locs.append(masked[keep])
        tts.append(tt)
    loc, t = np.concatenate(locs), np.concatenate(tts)
    if not (np.array_equal(loc, samples.loc) and np.array_equal(t, samples.t)):
        raise RuntimeError("replayed random masks differ from random_mask_samples")
    if not (np.allclose(np.concatenate(knns), samples.knn, rtol=1e-12, atol=1e-9)
            and np.allclose(np.concatenate(idws), samples.idw, rtol=1e-12, atol=1e-9)):
        raise RuntimeError("replayed kNN / IDW predictions differ from random_mask_samples")
    return np.concatenate(preds), np.concatenate(sigmas)


def _static_sigma(
    ds: Dataset, ts: np.ndarray, table: NeighbourTable, cfg: E7Config, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    """sigma_hat and kNN predictions of targets with a static neighbour table, in batches of times.

    Returns:
        (sigma, knn), each (n_times, n_targets); sigma is NaN where no valid neighbour exists.
    """
    sigma = np.full((ts.size, table.idx.shape[0]), np.nan)
    knn = np.zeros_like(sigma)
    for start in range(0, ts.size, cfg.gate1.batch_t):
        tb = ts[start : start + cfg.gate1.batch_t]
        kb, _idw, _feats, okb, sd = gather_predictions_sd(ds.values, ds.valid, tb, table, cfg.k,
                                                          cfg.gate1.dist_floor_km)
        sigma[start : start + tb.size] = _floored(sd, okb, eps)
        knn[start : start + tb.size] = kb
    return sigma, knn


def _loo_geometry(ds: Dataset, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Gate-1 geometry of every O sensor against the rest of O (spherical, and road if available)."""
    d_oo = ds.dist[np.ix_(obs, obs)].copy()
    np.fill_diagonal(d_oo, np.inf)
    geo_s = geometry(d_oo, ds.r_sph)
    geo_r = None
    if ds.road is not None:
        r_oo = ds.road[np.ix_(obs, obs)].copy()
        np.fill_diagonal(r_oo, np.inf)
        geo_r = geometry(r_oo, ds.r_road)
    return geo_s, geo_r


def scp_pools(
    ds: Dataset, obs: np.ndarray, unobs: np.ndarray, ts: np.ndarray, cfg: E7Config, beta: np.ndarray,
    cov: CovParams, seed_parts: tuple[object, ...], *, eps: float, names: tuple[str, ...] = POOL_NAMES,
) -> dict[str, ResidualPool]:
    """The per-time calibration pools of the common practice, with all four predictors and sigma_hat.

    * a: at every time a fresh random round(0.2 |O|) subset of O is masked and predicted from the rest;
    * b: every O sensor predicted from all other O sensors (leave one out, static);
    * c: like a with round(|T| / n |O|) masked sensors.

    IDW, kNN and LR come from uk_gate1.random_mask_samples / static_samples; KRG and sigma_hat are computed
    on the same masks. Seeds: stable_seed("e7-scp-a", *seed_parts) and stable_seed("e7-scp-c", *seed_parts)
    (a pool does not depend on which other pools are requested).

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        unobs: Unobserved sensors T (only |T| is used).
        ts: Calibration times.
        cfg: E7 settings.
        beta: LR coefficients.
        cov: KRG covariance parameters (local scope).
        seed_parts: (dataset, scheme, deployment).
        eps: Floor of sigma_hat (sigma_floor).
        names: Pools to build, a subset of POOL_NAMES.

    Returns:
        {name: pool} for the requested names, in POOL_NAMES order.

    Raises:
        ValueError: If a pool name is unknown.
        RuntimeError: If the KRG rows do not line up with the gate-1 samples.
    """
    unknown = set(names) - set(POOL_NAMES)
    if unknown:
        raise ValueError(f"unknown pools {sorted(unknown)}")
    g = cfg.gate1
    kt = _krige_table(ds, cov, cfg)
    n = ds.values.shape[1]
    sizes = {"a": max(1, round(g.mask_frac * obs.size)), "c": max(1, round(unobs.size / n * obs.size))}
    pools: dict[str, ResidualPool] = {}
    for name in ("a", "c"):
        if name not in names:
            continue
        seed = stable_seed(f"e7-scp-{name}", *seed_parts)
        s = random_mask_samples(ds, obs, ts, sizes[name], g, np.random.default_rng(seed), with_geo=True)
        krg, sig = _replay_random_masks(ds, obs, ts, sizes[name], cfg, np.random.default_rng(seed), s, kt, eps)
        pools[name] = _pool_from_samples(name, s, beta, krg, sig, sizes[name])
    if "b" in names:
        geo_s, geo_r = _loo_geometry(ds, obs)
        tab = static_table(ds.dist, obs, g.k_search, exclude_self=True)
        s_b = static_samples(ds, obs, ts, tab, g, geo_s, geo_r)
        krg_full, _ = _krige_static(ds, ts, static_table(ds.dist, obs, cfg.k_krig_search, exclude_self=True),
                                    kt, cfg)
        sig_full, knn_full = _static_sigma(ds, ts, tab, cfg, eps)
        ok30 = ds.valid[ts[:, None, None], tab.idx[None, :, :]].any(axis=2)
        keep = ok30 & ds.valid[ts][:, obs]
        shape = keep.shape
        if not (np.array_equal(np.broadcast_to(obs[None, :], shape)[keep], s_b.loc)
                and np.array_equal(np.broadcast_to(ts[:, None], shape)[keep], s_b.t)
                and np.allclose(knn_full[keep], s_b.knn, rtol=1e-12, atol=1e-9)):
            raise RuntimeError("leave-one-out KRG / sigma rows differ from static_samples")
        pools["b"] = _pool_from_samples("b", s_b, beta, krg_full[keep], sig_full[keep], 1)
    return {name: pools[name] for name in POOL_NAMES if name in pools}


# ----------------------------------------------------------------------------- static pseudo-deployments


@dataclass(frozen=True)
class GammaMasks:
    """Static masks inside O (the pseudo-deployment pool Gamma).

    Attributes:
        masks: Sorted dataset indices of the masked O sensors, one array per mask.
        types: (N_Gamma,) type code of each mask (index into MASK_TYPES).
        within: (N_Gamma,) index of the mask within its type (part of its seed).
        fracs: (N_Gamma,) drawn fraction f (small masks draw no fraction: their realised |M| / |O|).
        n_clusters: (N_Gamma,) k-means clusters of cluster masks, -1 otherwise.
    """

    masks: tuple[np.ndarray, ...]
    types: np.ndarray
    within: np.ndarray
    fracs: np.ndarray
    n_clusters: np.ndarray

    def __len__(self) -> int:
        """Number of masks."""
        return len(self.masks)

    def sizes(self) -> np.ndarray:
        """|M_k| of every mask."""
        return np.array([m.size for m in self.masks], dtype=int)

    def type_names(self) -> np.ndarray:
        """Type name of every mask."""
        return np.asarray(MASK_TYPES)[self.types]


def _cluster_pick(labels: np.ndarray, n_clusters: int, target: int, rng: np.random.Generator) -> np.ndarray:
    """Gate-1 cluster rule: clusters in random order, added if they bring the size closer to target."""
    chosen: list[int] = []
    for c in rng.permutation(n_clusters):
        members = np.flatnonzero(labels == c)
        if abs(len(chosen) + members.size - target) < abs(len(chosen) - target):
            chosen.extend(members.tolist())
    if not chosen:
        sizes = np.bincount(labels, minlength=n_clusters)
        chosen = np.flatnonzero(labels == int(np.argmin(np.abs(sizes - target)))).tolist()
    return np.asarray(chosen, dtype=int)


def gamma_masks(
    ds: Dataset, obs: np.ndarray, cfg: E7Config, seed_parts: tuple[object, ...], exclude_type: str | None = None
) -> GammaMasks:
    """Draw the static pseudo-deployment pool Gamma inside O (design sections 3.1 and 3.5 item 3).

    Types (|O| = number of observed sensors, f the drawn fraction):
      * random: round(f |O|) sensors of O uniformly, f ~ U[0.10, 0.30];
      * cluster: k-means on the planar coordinates of O with K ~ U{8..15}; clusters in random order, a
        cluster is added if it brings |M| closer to round(f |O|), f ~ U[0.10, 0.30] (gate-1 rule on O);
      * disc: a centre uniform in O and its round(f |O|) - 1 nearest O sensors, f ~ U[0.05, 0.30];
      * isolated: round(f |O|) sensors drawn uniformly from the 40% of O with the largest distance to the
        nearest other O sensor, f ~ U[0.10, 0.25];
      * small: a size s uniform in small_sizes = {1, 2, 3}, then a centre uniform in O and its s - 1 nearest
        O sensors (the dense end of the configurations, Theorem 3.3).
    Every mask leaves at least k + 1 context sensors (a mask that would not is redrawn). Mask j of a type
    uses the generator stable_seed("e7-gamma", *seed_parts, type, j); the k-means labels for K are computed
    once per deployment with random_state stable_seed("e7-gamma-kmeans", *seed_parts, K) % 2**31.
    The four mechanism types have n_per_type masks each and the small type n_per_type more (250 in all);
    the masks of the mechanism types are those of the four-type pool of the first smoke. With exclude_type
    (a mechanism type), that type is left out and the other three fill the 4 n_per_type mechanism masks
    (67, 67, 66 for 200; their first 50 masks are the masks of the full pool); the small masks are never
    excluded and stay n_per_type.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        cfg: E7 settings.
        seed_parts: (dataset, scheme, deployment).
        exclude_type: A type of MECHANISM_TYPES to leave out, or None.

    Returns:
        GammaMasks, ordered by type (MASK_TYPES order) and index within the type.

    Raises:
        ValueError: If exclude_type is not a mechanism type or O is too small for a context of k + 1 sensors.
        RuntimeError: If a mask cannot be drawn within max_redraw attempts.
    """
    if exclude_type is not None and exclude_type not in MECHANISM_TYPES:
        raise ValueError(f"exclude_type must be one of {MECHANISM_TYPES} (small masks are always kept), "
                         f"got {exclude_type!r}")
    kinds = [t for t in MECHANISM_TYPES if t != exclude_type]
    base, extra = divmod(cfg.n_per_type * len(MECHANISM_TYPES), len(kinds))
    counts = {t: base + (1 if j < extra else 0) for j, t in enumerate(kinds)}
    kinds.append("small")
    counts["small"] = cfg.n_per_type
    n_o = obs.size
    cap = n_o - (cfg.k + 1)
    if cap < 1:
        raise ValueError(f"|O| = {n_o} leaves no room for a mask with a context of {cfg.k + 1} sensors")
    d_oo = ds.dist[np.ix_(obs, obs)]
    nn = (d_oo + np.diag(np.full(n_o, np.inf))).min(axis=1)
    iso_pool = np.argsort(-nn, kind="stable")[: int(np.ceil(cfg.isolated_pool_frac * n_o))]
    xy_o = ds.xy[obs]
    km_labels: dict[int, np.ndarray] = {}

    def labels_for(n_clusters: int) -> np.ndarray:
        if n_clusters not in km_labels:
            seed = stable_seed("e7-gamma-kmeans", *seed_parts, n_clusters) % 2**31
            km_labels[n_clusters] = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(xy_o)
        return km_labels[n_clusters]

    masks: list[np.ndarray] = []
    types: list[int] = []
    within: list[int] = []
    fracs: list[float] = []
    n_cl: list[int] = []
    for kind in kinds:
        lo, hi = cfg.frac_range(kind) if kind != "small" else (float("nan"), float("nan"))
        for j in range(counts[kind]):
            rng = np.random.default_rng(stable_seed("e7-gamma", *seed_parts, kind, j))
            for _attempt in range(cfg.max_redraw):
                kc = -1
                if kind == "small":
                    size = int(rng.choice(np.asarray(cfg.small_sizes, dtype=int)))
                    centre = int(rng.integers(n_o))
                    d = d_oo[centre].copy()
                    d[centre] = -1.0
                    pos = np.argsort(d, kind="stable")[:size]
                    f = pos.size / n_o
                    if 1 <= pos.size <= cap:
                        break
                    continue
                f = float(rng.uniform(lo, hi))
                size = max(1, round(f * n_o))
                if kind == "random":
                    pos = rng.choice(n_o, size=size, replace=False)
                elif kind == "cluster":
                    kc = min(int(rng.integers(cfg.k_clusters_lo, cfg.k_clusters_hi + 1)), n_o)
                    pos = _cluster_pick(labels_for(kc), kc, size, rng)
                elif kind == "disc":
                    centre = int(rng.integers(n_o))
                    d = d_oo[centre].copy()
                    d[centre] = -1.0
                    pos = np.argsort(d, kind="stable")[:size]
                else:
                    pos = rng.choice(iso_pool, size=min(size, iso_pool.size), replace=False)
                if 1 <= pos.size <= cap:
                    break
            else:
                raise RuntimeError(f"{ds.name}: no {kind} mask with a context of {cfg.k + 1} sensors")
            masks.append(np.sort(obs[pos]))
            types.append(MASK_TYPES.index(kind))
            within.append(j)
            fracs.append(f)
            n_cl.append(kc)
    return GammaMasks(
        masks=tuple(masks), types=np.asarray(types, dtype=int), within=np.asarray(within, dtype=int),
        fracs=np.asarray(fracs), n_clusters=np.asarray(n_cl, dtype=int),
    )


@dataclass(frozen=True)
class PseudoUnits:
    """Pseudo-units (masked sensor a, static mask M_k) of Gamma with their configurations.

    The order is canonical: masks in order, sensors of a mask in increasing index (see unit_index).

    Attributes:
        sensor: (N_u,) masked sensor a.
        mask: (N_u,) index k of the mask.
        mtype: (N_u,) type code of the mask.
        phi_sph: (N_u, 3) phi(a, O minus M_k) = (log d1, log d5, n_r), spherical.
        phi_road: (N_u, 3) road version or None.
        d1: (N_u,) spherical distance from a to the nearest context sensor (km).
        d1_road: (N_u,) road version or None.
    """

    sensor: np.ndarray
    mask: np.ndarray
    mtype: np.ndarray
    phi_sph: np.ndarray
    phi_road: np.ndarray | None
    d1: np.ndarray
    d1_road: np.ndarray | None

    def __len__(self) -> int:
        """Number of pseudo-units."""
        return int(self.sensor.size)


def unit_index(masks: GammaMasks) -> tuple[np.ndarray, np.ndarray]:
    """Sensor and mask of every pseudo-unit in the canonical order (same order as pseudo_units).

    Args:
        masks: The static masks.

    Returns:
        (sensor, mask), each (N_u,).
    """
    if len(masks) == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    sensor = np.concatenate(masks.masks).astype(int)
    mask = np.repeat(np.arange(len(masks)), masks.sizes())
    return sensor, mask


def pseudo_units(ds: Dataset, obs: np.ndarray, masks: GammaMasks, cfg: E7Config) -> PseudoUnits:
    """Pseudo-units of the static masks with their configurations (only geometry, no readings).

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        masks: The static masks (gamma_masks).
        cfg: E7 settings (unused beyond documenting the radius; kept for a uniform interface).

    Returns:
        PseudoUnits in the canonical order.
    """
    del cfg
    sensor, mask = unit_index(masks)
    phis, phir, d1s, d1r = [], [], [], []
    for mk in masks.masks:
        ctx = np.setdiff1d(obs, mk, assume_unique=True)
        g = geometry(ds.dist[np.ix_(mk, ctx)], ds.r_sph)
        phis.append(feature_transform(g))
        d1s.append(g[:, 0])
        if ds.road is not None:
            gr = geometry(ds.road[np.ix_(mk, ctx)], ds.r_road)
            phir.append(feature_transform(gr))
            d1r.append(gr[:, 0])
    road = ds.road is not None and len(masks) > 0
    return PseudoUnits(
        sensor=sensor, mask=mask, mtype=masks.types[mask],
        phi_sph=np.concatenate(phis) if phis else np.zeros((0, 3)),
        phi_road=np.concatenate(phir) if road else None,
        d1=np.concatenate(d1s) if d1s else np.zeros(0),
        d1_road=np.concatenate(d1r) if road else None,
    )


@dataclass(frozen=True)
class UnitResiduals:
    """Residuals and sigma_hat of selected pseudo-units at a set of times.

    Attributes:
        residuals: {predictor: (n_units, n_times) float32} absolute residuals |y - yhat|, NaN where the
            reading of a is missing or no valid neighbour exists.
        sigma: (n_units, n_times) float32 sigma_hat (shared by the four predictors), NaN where no valid
            neighbour exists.
    """

    residuals: dict[str, np.ndarray]
    sigma: np.ndarray

    def scores(self, predictor: str, score: str = "abs") -> np.ndarray:
        """(n_units, n_times) float32 scores: residuals ("abs") or residuals / sigma_hat ("norm").

        NaN exactly where the residual is NaN.

        Raises:
            ValueError: If the score is unknown.
        """
        return to_scores(self.residuals[predictor], self.sigma, score)

    def __len__(self) -> int:
        """Number of pseudo-units."""
        return int(self.sigma.shape[0])


def unit_residuals(
    ds: Dataset, obs: np.ndarray, masks: GammaMasks, unit_ids: np.ndarray, ts: np.ndarray, cfg: E7Config,
    beta: np.ndarray, cov: CovParams, *, eps: float,
) -> UnitResiduals:
    """Absolute residuals and sigma_hat of selected pseudo-units for the four predictors at times ts.

    Pseudo-unit (a, M_k) is predicted from the static context O minus M_k (predict_static).

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        masks: The static masks.
        unit_ids: Indices into the canonical pseudo-unit order (pseudo_units / unit_index).
        ts: Times (the calibration times).
        cfg: E7 settings.
        beta: LR coefficients.
        cov: KRG covariance parameters (local scope).
        eps: Floor of sigma_hat (sigma_floor).

    Returns:
        UnitResiduals with rows in the order of unit_ids.

    Raises:
        IndexError: If a unit id is out of range.
    """
    sensor_all, mask_all = unit_index(masks)
    uid = np.asarray(unit_ids, dtype=int)
    out = {p: np.full((uid.size, ts.size), np.nan, dtype=np.float32) for p in PREDICTORS}
    sig = np.full((uid.size, ts.size), np.nan, dtype=np.float32)
    if uid.size == 0:
        return UnitResiduals(residuals=out, sigma=sig)
    if uid.min() < 0 or uid.max() >= sensor_all.size:
        raise IndexError("unit id out of range")
    kt = _krige_table(ds, cov, cfg)
    unit_mask = mask_all[uid]
    for k in np.unique(unit_mask):
        rows = np.flatnonzero(unit_mask == k)
        targets = sensor_all[uid[rows]]
        context = np.setdiff1d(obs, masks.masks[k], assume_unique=True)
        sp = _predict_static(ds, targets, context, ts, cfg, beta, kt, eps)
        keep = sp.ok & ds.valid[ts][:, targets]
        y = ds.values[ts][:, targets]
        for p in PREDICTORS:
            out[p][rows] = np.where(keep, np.abs(y - sp.preds[p]), np.nan).T
        sig[rows] = sp.sigma.T
    return UnitResiduals(residuals=out, sigma=sig)


# ----------------------------------------------------------------------------- targets


@dataclass(frozen=True)
class SiteGeometry:
    """Configuration of target sites against O.

    Attributes:
        sensor: (n,) target sensors.
        phi_sph: (n, 3) phi(v, O) = (log d1, log d5, n_r), spherical.
        phi_road: (n, 3) road version or None.
        d1: (n,) spherical distance to the nearest O sensor (km).
        d1_road: (n,) road version or None.
    """

    sensor: np.ndarray
    phi_sph: np.ndarray
    phi_road: np.ndarray | None
    d1: np.ndarray
    d1_road: np.ndarray | None


def target_geometry(ds: Dataset, obs: np.ndarray, unobs: np.ndarray, cfg: E7Config) -> SiteGeometry:
    """Configuration phi(v, O) and d1 of every target (gate-1 geometry, as E8).

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        unobs: Targets T.
        cfg: E7 settings (unused; kept for a uniform interface).

    Returns:
        SiteGeometry of the targets.
    """
    del cfg
    g = geometry(ds.dist[np.ix_(unobs, obs)], ds.r_sph)
    gr = None if ds.road is None else geometry(ds.road[np.ix_(unobs, obs)], ds.r_road)
    return SiteGeometry(
        sensor=np.asarray(unobs, dtype=int), phi_sph=feature_transform(g),
        phi_road=None if gr is None else feature_transform(gr),
        d1=g[:, 0].copy(), d1_road=None if gr is None else gr[:, 0].copy(),
    )
