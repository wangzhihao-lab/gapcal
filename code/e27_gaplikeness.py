"""E27: does coverage fall as the held-out area lies farther from the monitored sensors? (post hoc, read only)

Design (written before any number was computed; followed, not changed): plan/E27_gaplikeness_design.md, section 1.
The reading of the numbers is design section 2 and is not done here.

Data: administrative hold-outs of the three 2024 confirmation data sets, frozen protocol (calibration and test times
interleaved): AQS 2024 (46 states), AURN 2024 (12 regions), EEA 2024 (23 countries). Methods: GapCal
(gam_t_global_f01/abs, e17fam group), Split CP (scp_b/abs, cheap group), HCP-R (hcp_jk/abs, e17fam group); predictors:
kriging (krg, main) and linear (lr).

Per held-out area (deployment):
* coverage (%): kriging read from paper/figures/data/fig_deploy.csv (code/fig_deploy_data.py; = table III and the
  figure fig_deploy); linear by the same reading (fig_deploy_data.load_frame, e20_report.line_rows with base lr).
* gap distance (km): median over the area's held-out locations of exp(log_d1) of the e17fam targets.csv rows (base krg,
  variant gam_t_global_f01). log_d1 = log of the great-circle distance in km from the location to the nearest monitored
  sensor of the deployment: code/e17_dev.py:388 (prep.phi_t[:, 0]) <- e11_dev.py:685 <- e7_assumptions.py:634, 645,
  707 (phi_t = target_geometry(ds, obs, unobs).phi_sph) <- e7_common.py:1520, 1523 (geometry of ds.dist[unobs, obs],
  feature_transform) <- uk_gate1.py:277-285 (column 0 = nearest distance), 398-400 (log of max(d1, 1e-3)), 151
  (dist = haversine_matrix) <- uk_core.py:43-59 (km).
* sites: number of the area's held-out locations (rows of that targets.csv under base krg and that variant).

Statistics (design 1):
1. Spearman rank correlation of coverage with gap distance and with sites, per network x method x predictor, with a
   95% percentile bootstrap interval over areas: 10,000 resamples; one numpy.random.default_rng(20261119) draws the
   resample indices of AQS 2024, AURN 2024, EEA 2024 in that order, and the same indices serve every method,
   predictor and remoteness measure; a resample whose correlation is undefined (a constant vector) is dropped and
   counted; percentiles by numpy.percentile (linear interpolation). Pooled: within each network both variables become
   average ranks divided by the network's number of areas, the networks are pooled and the Spearman correlation of
   the pooled values is taken; its bootstrap resamples areas within each network (the same indices) and ranks again
   within each network.
2. Halves: areas at or below the network's median gap distance form the nearer half, the others the farther half.
   Per half: mean coverage, t 95% interval and the paper's nominal rule (e11_dev._nominal: mean >= 89% and t 95%
   upper end >= 90%). Farther minus nearer with its Welch 95% interval (scipy.stats.ttest_ind, equal_var=False).
   Pooled: the halves of the three networks pooled.

Self-checks (any failure: exit 1, nothing written):
1. Kriging: per network x method, the per-deployment coverage of the reading (e20_report.line_rows, base krg, finite
   values) printed as fig_deploy.csv prints it (100 cov, %.10g) and n_pairs equal the csv lines character by
   character, on the same deployments.
2. Linear: the deployment mean printed with one decimal equals the Cov. cell of paper/tables/v3/tab_confirm_lr.tex
   (marks removed) and the table-function string (paper_tables_v3._cov of paper_tables_v46.frozen_records, base lr);
   the mean equals frozen_records within 1e-12; every deployment has a finite coverage.
3. Gap distance: one targets row per (deployment, location) under krg / gam_t_global_f01, the same locations under
   lr, one log_d1 per location under every base and variant, the coverage deployments; the sha256 of the files that
   write log_d1 equal the ones recorded in every block's config.json; exp(log_d1) equals the great-circle distance
   recomputed from the data (lat, lon) and the splits named in config.json (held-out set T, monitored = the other
   sensors) within 1e-8 relative.

Outputs:
    evidence/E27_gaplikeness.csv      one line per held-out area
    evidence/E27_gaplikeness.md       the numbers (no reading)
    paper/tables/v3/tab_gaplike.tex   supplementary table body (kriging predictor)

Run (from the project root):
    .venv/bin/python -I code/e27_gaplikeness.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):  # as code/fig_deploy_data.py
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_dev as e11
import e17_conf_report as cr
import e20_report as e20r
import fig_deploy_data as fdd
import paper_tables_v3 as v3
import paper_tables_v46 as v46
from uk_core import EARTH_RADIUS_KM

__all__ = ["CheckError", "Half", "Halves", "RankCorr", "compare_halves", "gap_table", "kriging_problems",
           "linear_problems", "main", "pooled_rank_corr", "rank_corr", "spearman", "spearman_rows", "split_far"]

logger = logging.getLogger(__name__)

SEED = 20261119
N_BOOT = 10_000
LEVEL = 0.95
TOL = 1e-12
D1_RTOL = 1e-8
ADMIN = "admin"
GROUP = "e17fam"  # GapCal's group: its targets.csv gives log_d1
PREDICTORS: tuple[str, ...] = ("krg", "lr")
PRED_NAME = {"krg": "kriging", "lr": "linear"}
# (name, paper_tables_v46.ROW key, (method, score, group)); the order of the tables
METHODS: tuple[tuple[str, str, tuple[str, str, str]], ...] = (
    ("GapCal", "gapcal", ("gam_t_global_f01", "abs", "e17fam")),
    ("Split CP", "scp_b", ("scp_b", "abs", "cheap")),
    ("HCP-R", "hcp", ("hcp_jk", "abs", "e17fam")),
)
COL = {"GapCal": "gapcal", "Split CP": "splitcp", "HCP-R": "hcpr"}
UNIT_ZH = {"states": "state", "regions": "region", "countries": "country"}
TEX_LABEL = {"GapCal": r"\GapCal{}", "Split CP": "Split CP", "HCP-R": r"HCP-R$^{\dagger}$"}  # dagger: our adaptation
# files on the path that writes log_d1 (their sha256 must equal the ones in every block's config.json)
GEOMETRY_FILES: tuple[str, ...] = ("e17_dev.py", "e11_dev.py", "e7_assumptions.py", "e7_common.py", "uk_gate1.py",
                                   "uk_core.py")
FIG_CSV = ROOT / "paper" / "figures" / "data" / "fig_deploy.csv"
LR_TABLE = ROOT / "paper" / "tables" / "v3" / "tab_confirm_lr.tex"
CSV_OUT = ROOT / "evidence" / "E27_gaplikeness.csv"
MD_OUT = ROOT / "evidence" / "E27_gaplikeness.md"
TEX_OUT = ROOT / "paper" / "tables" / "v3" / "tab_gaplike.tex"
RUN_LINE = ".venv/bin/python -I code/e27_gaplikeness.py"
POOLED = "pooled"


class CheckError(RuntimeError):
    """A self-check failed; nothing is written."""


# ----------------------------------------------------------------------------- statistics


@dataclass(frozen=True)
class RankCorr:
    """Spearman correlation with its percentile bootstrap interval.

    Attributes:
        rho: Correlation on the data (NaN when a vector is constant).
        lo: 2.5th percentile of the defined bootstrap correlations.
        hi: 97.5th percentile.
        n: Areas.
        n_dropped: Resamples with an undefined correlation (dropped).
    """

    rho: float
    lo: float
    hi: float
    n: int
    n_dropped: int


@dataclass(frozen=True)
class Half:
    """Mean coverage of one half (in %).

    Attributes:
        n: Areas.
        mean: Mean coverage (%).
        lo: Lower end of the t 95% interval (%).
        hi: Upper end (%).
        nominal: The paper's nominal rule (e11_dev._nominal).
    """

    n: int
    mean: float
    lo: float
    hi: float
    nominal: bool


@dataclass(frozen=True)
class Halves:
    """Nearer and farther half and their difference (farther minus nearer, percentage points, Welch 95%)."""

    near: Half
    far: Half
    diff: float
    diff_lo: float
    diff_hi: float


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (scipy.stats.spearmanr, average ranks); NaN when either vector is constant."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    return float(sps.spearmanr(x, y).statistic)


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman correlation of every row pair (average ranks, Pearson correlation of the ranks).

    Args:
        x: (B, n) values.
        y: (B, n) values.

    Returns:
        (B,) correlations; NaN for a row where x or y is constant.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    rx = sps.rankdata(x, axis=1)
    ry = sps.rankdata(y, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    ok = (np.ptp(x, axis=1) > 0) & (np.ptp(y, axis=1) > 0)
    out = np.full(x.shape[0], np.nan)
    num = (rx * ry).sum(axis=1)
    den = np.sqrt((rx * rx).sum(axis=1) * (ry * ry).sum(axis=1))
    out[ok] = num[ok] / den[ok]
    return out


def boot_indices(rng: np.random.Generator, n: int, n_boot: int = N_BOOT) -> np.ndarray:
    """(n_boot, n) indices of areas drawn with replacement."""
    return rng.integers(0, n, size=(n_boot, n))


def percentile_ci(vals: np.ndarray) -> tuple[float, float, int]:
    """(2.5th, 97.5th percentile of the finite values, number of non-finite values dropped)."""
    vals = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(vals)
    if not ok.any():
        return math.nan, math.nan, int(vals.size)
    lo, hi = np.percentile(vals[ok], [100.0 * (1.0 - LEVEL) / 2.0, 100.0 * (1.0 + LEVEL) / 2.0])
    return float(lo), float(hi), int((~ok).sum())


def rank_corr(cov: np.ndarray, rem: np.ndarray, idx: np.ndarray) -> RankCorr:
    """Spearman correlation of coverage with a remoteness measure, bootstrap over areas.

    Args:
        cov: (n,) coverage of the areas.
        rem: (n,) remoteness measure.
        idx: (B, n) resample indices.

    Returns:
        RankCorr.
    """
    cov = np.asarray(cov, dtype=np.float64)
    rem = np.asarray(rem, dtype=np.float64)
    lo, hi, dropped = percentile_ci(spearman_rows(cov[idx], rem[idx]))
    return RankCorr(spearman(cov, rem), lo, hi, int(cov.size), dropped)


def within_ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks along the last axis divided by the number of values on that axis."""
    x = np.asarray(x, dtype=np.float64)
    return sps.rankdata(x, axis=-1) / x.shape[-1]


def pooled_rank_corr(parts: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> RankCorr:
    """Spearman correlation of within-network ranks pooled over networks, bootstrap within each network.

    Args:
        parts: Per network (coverage (n_k,), remoteness (n_k,), resample indices (B, n_k)); B the same for all.

    Returns:
        RankCorr over the pooled areas.
    """
    cx = np.concatenate([within_ranks(c) for c, _r, _i in parts])
    cy = np.concatenate([within_ranks(r) for _c, r, _i in parts])
    bx = np.concatenate([within_ranks(np.asarray(c, dtype=np.float64)[i]) for c, _r, i in parts], axis=1)
    by = np.concatenate([within_ranks(np.asarray(r, dtype=np.float64)[i]) for _c, r, i in parts], axis=1)
    lo, hi, dropped = percentile_ci(spearman_rows(bx, by))
    return RankCorr(spearman(cx, cy), lo, hi, int(cx.size), dropped)


def split_far(gap: np.ndarray) -> tuple[float, np.ndarray]:
    """(median gap distance, mask of the farther half: gap > median; areas on the median go to the nearer half)."""
    gap = np.asarray(gap, dtype=np.float64)
    med = float(np.median(gap))
    return med, gap > med


def half_stats(cov_pct: np.ndarray) -> Half:
    """Mean, t 95% interval and nominal of one half (coverage in %, judged as fractions by e11_dev._nominal)."""
    nominal, iv = e11._nominal(np.asarray(cov_pct, dtype=np.float64) / 100.0)
    return Half(int(iv.n), 100.0 * iv.mean, 100.0 * iv.lo, 100.0 * iv.hi, bool(nominal))


def compare_halves(cov_pct: np.ndarray, far: np.ndarray) -> Halves:
    """Nearer and farther half of the areas and the Welch interval of farther minus nearer (percentage points).

    Args:
        cov_pct: (n,) coverage (%).
        far: (n,) mask of the farther half.

    Returns:
        Halves.

    Raises:
        ValueError: A half has fewer than two areas.
    """
    cov_pct = np.asarray(cov_pct, dtype=np.float64)
    far = np.asarray(far, dtype=bool)
    a, b = cov_pct[far], cov_pct[~far]
    if a.size < 2 or b.size < 2:
        raise ValueError(f"halves of {b.size} and {a.size} areas: at least two each")
    ci = sps.ttest_ind(a, b, equal_var=False).confidence_interval(LEVEL)
    return Halves(half_stats(b), half_stats(a), float(a.mean() - b.mean()), float(ci.low), float(ci.high))


# ----------------------------------------------------------------------------- self-checks and the gap distance


def kriging_problems(label: str, csv_rows: pd.DataFrame, rows: pd.DataFrame) -> list[str]:
    """Differences between the fig_deploy.csv lines and the reading's rows of one data set x method.

    Args:
        label: Data set and method (messages).
        csv_rows: The csv lines (deploy, coverage_pct, n_pairs: the strings of the file).
        rows: The reading's rows with a finite coverage (deploy, cov as a fraction, n_pairs).

    Returns:
        One message per difference (empty: identical, character by character, on the same deployments).
    """
    out: list[str] = []
    a: dict[int, tuple[str, str]] = {}
    for d, c, n in zip(csv_rows["deploy"], csv_rows["coverage_pct"], csv_rows["n_pairs"], strict=True):
        if int(d) in a:
            out.append(f"{label}: deployment {int(d)} twice in {FIG_CSV.name}")
        a[int(d)] = (str(c), str(n))
    b = {int(d): (f"{100.0 * float(c):.10g}", str(int(n)))
         for d, c, n in zip(rows["deploy"], rows["cov"], rows["n_pairs"], strict=True)}
    if set(a) != set(b):
        out.append(f"{label}: deployments only in {FIG_CSV.name} {sorted(set(a) - set(b))}, only in the reading "
                   f"{sorted(set(b) - set(a))}")
    out += [f"{label} deployment {d}: {FIG_CSV.name} {a[d]}, reading {b[d]}"
            for d in sorted(set(a) & set(b)) if a[d] != b[d]]
    return out


def linear_problems(label: str, covs: np.ndarray, n_expected: int, table_cov: str | None, func_cov: str,
                    rec_mean: float) -> list[str]:
    """Differences between the linear predictor's deployment mean and its cell of tab_confirm_lr.tex.

    Args:
        label: Data set and method (messages).
        covs: Per-deployment coverages (fractions).
        n_expected: Deployments of the data set.
        table_cov: Cov. cell of tab_confirm_lr.tex without marks (None: no cell).
        func_cov: Cov. string of the table function (paper_tables_v3._cov, marks removed).
        rec_mean: cov_mean of paper_tables_v46.frozen_records.

    Returns:
        One message per difference (empty: equal).
    """
    c = np.asarray(covs, dtype=np.float64)
    ok = np.isfinite(c)
    out: list[str] = []
    if c.size != n_expected or not ok.all():
        out.append(f"{label}: {int(ok.sum())} finite coverages of {c.size} deployments, {n_expected} expected")
    mean = float(c[ok].mean()) if ok.any() else math.nan
    here = f"{100.0 * mean:.1f}"
    if table_cov is None:
        out.append(f"{label}: no Cov. cell in {LR_TABLE.name}")
    elif not here == table_cov == func_cov:
        out.append(f"{label}: here {here!r}, {LR_TABLE.name} {table_cov!r}, table function {func_cov!r}")
    if not abs(mean - rec_mean) <= TOL * max(1.0, abs(rec_mean)):
        out.append(f"{label}: mean {mean!r}, frozen_records {rec_mean!r}")
    return out


def gap_table(targets: pd.DataFrame, variant: str) -> tuple[pd.DataFrame, list[str]]:
    """Gap distance and sites per deployment from the administrative targets.csv rows of GapCal's group.

    Args:
        targets: targets.csv rows of the administrative deployments (deploy, sensor, base, variant, log_d1).
        variant: GapCal's variant.

    Returns:
        (frame indexed by deploy (sorted): gap_km = median over the locations of exp(log_d1), n_sites = locations
        under base krg and the variant; problems: repeated rows, other locations under lr, a location with more
        than one log_d1 over bases and variants, a non-finite log_d1).
    """
    out: list[str] = []
    t = targets
    k = t[(t["base"] == "krg") & (t["variant"] == variant)]
    lr = t[(t["base"] == "lr") & (t["variant"] == variant)]
    if k.empty:
        return pd.DataFrame(columns=["gap_km", "n_sites"]), [f"no rows under krg / {variant}"]
    dup = int(k.duplicated(["deploy", "sensor"]).sum())
    if dup:
        out.append(f"{dup} repeated (deployment, location) rows under krg / {variant}")
    sk = set(zip(k["deploy"].astype(int), k["sensor"].astype(int), strict=True))
    sl = set(zip(lr["deploy"].astype(int), lr["sensor"].astype(int), strict=True))
    if sk != sl:
        out.append(f"{len(sk ^ sl)} (deployment, location) pairs not under both krg and lr / {variant}")
    g = t.groupby(["deploy", "sensor"])["log_d1"]
    spread = (g.max() - g.min()).to_numpy(dtype=np.float64)
    if (spread != 0).any():
        out.append(f"{int((spread != 0).sum())} locations with more than one log_d1 over bases and variants")
    ld = k["log_d1"].to_numpy(dtype=np.float64)
    if not np.isfinite(ld).all():
        out.append(f"{int((~np.isfinite(ld)).sum())} non-finite log_d1 under krg / {variant}")
    f = pd.DataFrame({"deploy": k["deploy"].astype(np.int64).to_numpy(), "d1": np.exp(ld)})
    per = f.groupby("deploy").agg(gap_km=("d1", "median"), n_sites=("d1", "size")).sort_index()
    return per, out


def block_args(d: Path) -> dict[str, str]:
    """--splits-dir, --data-dir, --datasets, --deploy-start, --deploy-end of a block's config.json command."""
    cmd = str(json.loads((d / "config.json").read_text(encoding="utf-8"))["command"])
    out: dict[str, str] = {}
    for key in ("splits-dir", "data-dir", "datasets", "deploy-start", "deploy-end"):
        m = re.search(rf"--{key} (\S+)", cmd)
        if m is None:
            raise CheckError(f"{cr.rel(d)}/config.json: no --{key} in the command")
        out[key] = m.group(1)
    return out


def code_hash_problems(dirs: Sequence[Path]) -> list[str]:
    """Blocks whose config.json records another sha256 for a file that writes log_d1 (GEOMETRY_FILES)."""
    here = {f: hashlib.sha256((CODE_DIR / f).read_bytes()).hexdigest() for f in GEOMETRY_FILES}
    out: list[str] = []
    for d in dirs:
        rec = json.loads((d / "config.json").read_text(encoding="utf-8"))["environment"]["code_sha256"]
        bad = [f for f in GEOMETRY_FILES if rec.get(f) != here[f]]
        if bad:
            out.append(f"{cr.rel(d)}: config.json records other sha256 for {bad}")
    return out


def haversine_km(lat_a: np.ndarray, lon_a: np.ndarray, lat_b: np.ndarray, lon_b: np.ndarray) -> np.ndarray:
    """(n_a, n_b) great-circle distances in km (degrees in; uk_core.EARTH_RADIUS_KM)."""
    pa, la = np.radians(lat_a)[:, None], np.radians(lon_a)[:, None]
    pb, lb = np.radians(lat_b)[None, :], np.radians(lon_b)[None, :]
    h = np.sin((pa - pb) / 2.0) ** 2 + np.cos(pa) * np.cos(pb) * np.sin((la - lb) / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def recompute_d1(dirs: Sequence[Path], k: pd.DataFrame) -> tuple[float, int, list[str]]:
    """Recompute every location's nearest monitored distance from the data and splits named in config.json.

    Args:
        dirs: Block directories of GapCal's group.
        k: Its targets.csv rows under krg and GapCal's variant (deploy, sensor, log_d1).

    Returns:
        (largest |exp(log_d1) / max(d1, 1e-3 km) - 1|, locations compared, problems).
    """
    have = {(int(d), int(s)): float(v) for d, s, v in zip(k["deploy"], k["sensor"], k["log_d1"], strict=True)}
    data: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    splits: dict[str, dict[str, np.ndarray]] = {}
    out: list[str] = []
    seen: set[tuple[int, int]] = set()
    worst = 0.0
    for d in dirs:
        a = block_args(d)
        if any(p.startswith("_") for p in Path(a["splits-dir"]).parts + Path(a["data-dir"]).parts):
            raise CheckError(f"{cr.rel(d)}: a directory starting with an underscore is not read")
        key = (a["data-dir"], a["datasets"])
        if key not in data:
            with np.load(ROOT / a["data-dir"] / "clean" / f"{a['datasets']}.npz", allow_pickle=False) as z:
                data[key] = (z["lat"].astype(np.float64), z["lon"].astype(np.float64))
        if a["splits-dir"] not in splits:
            files = sorted((ROOT / a["splits-dir"]).glob(f"splits_{a['datasets']}_*.npz"))
            if len(files) != 1:
                out.append(f"{a['splits-dir']}: {len(files)} splits files for {a['datasets']}")
                continue
            with np.load(files[0], allow_pickle=False) as z:
                splits[a["splits-dir"]] = {n: z[n] for n in ("deploy", "n_sensors", "T_concat", "T_off")}
        lat, lon = data[key]
        sp = splits[a["splits-dir"]]
        if int(sp["n_sensors"]) != lat.size:
            out.append(f"{a['splits-dir']}: {int(sp['n_sensors'])} sensors, the data has {lat.size}")
            continue
        for dep in range(int(a["deploy-start"]), int(a["deploy-end"])):
            hit = np.flatnonzero(sp["deploy"] == dep)
            if hit.size != 1:
                out.append(f"{a['splits-dir']}: deployment {dep} found {hit.size} times")
                continue
            i = int(hit[0])
            tgt = sp["T_concat"][int(sp["T_off"][i]):int(sp["T_off"][i + 1])].astype(np.int64)
            obs = np.setdiff1d(np.arange(lat.size), tgt)
            d1 = haversine_km(lat[tgt], lon[tgt], lat[obs], lon[obs]).min(axis=1)
            for s, v in zip(tgt, d1, strict=True):
                kk = (dep, int(s))
                if kk not in have:
                    out.append(f"deployment {dep} location {int(s)} of the splits not in targets.csv")
                    continue
                seen.add(kk)
                worst = max(worst, abs(math.exp(have[kk]) / max(float(v), 1e-3) - 1.0))
    if set(have) - seen:
        out.append(f"{len(set(have) - seen)} targets.csv locations not in the splits of their blocks")
    if worst > D1_RTOL:
        out.append(f"exp(log_d1) differs from the recomputed distance by up to {worst:.3g} (relative)")
    return worst, len(seen), out


# ----------------------------------------------------------------------------- reading


@dataclass
class Network:
    """One network.

    Attributes:
        name: Data set name (AQS 2024, ...).
        key: paper_tables_v46.DS key.
        unit: Unit held out (plural).
        frame: One row per area: network, deploy, unit, gap_km, n_sites, cov_<method>_<predictor> (%), and after
            analyse the half (near / far).
        checks: Self-check lines for the report.
    """

    name: str
    key: str
    unit: str
    frame: pd.DataFrame
    checks: list[str]


def cov_columns() -> list[str]:
    """Coverage columns in the order of the csv: kriging then linear, GapCal, Split CP, HCP-R."""
    return [f"cov_{COL[m]}_{p}" for p in PREDICTORS for m, _k, _c in METHODS]


def collect() -> list[Network]:
    """Read the three networks and run the self-checks.

    Returns:
        The networks in the order AQS 2024, AURN 2024, EEA 2024.

    Raises:
        CheckError: A self-check failed.
    """
    paths = v46.Paths().resolved()
    for p in (paths.frozen17, paths.frozen23, paths.conf_runs, paths.e23_runs):
        if any(part.startswith("_") for part in Path(p).relative_to(ROOT).parts):
            raise CheckError(f"{p}: a directory starting with an underscore is not read")
    for _record in (paths.frozen17, paths.frozen23):
        if not _record.is_file():
            raise CheckError(
                f"freeze record not distributed: {_record.name} is not in this repository (README.md, Frozen records)")
    frozen17 = json.loads(paths.frozen17.read_text(encoding="utf-8"))
    frozen23 = json.loads(paths.frozen23.read_text(encoding="utf-8"))
    specs: dict[str, v3.AdminRow] = {}
    for name, key, code in METHODS:
        s = v46.ROW[key]
        if (s.method, s.score, s.group) != code or s.pred != "base":
            raise CheckError(f"{name}: paper_tables_v46.ROW[{key!r}] is {(s.method, s.score, s.group, s.pred)}")
        specs[name] = s
    variant = specs["GapCal"].method
    if frozen17["mstar"]["variant"] != variant or v3.MSTAR.variant != variant or v3.MSTAR.admin_group != GROUP:
        raise CheckError(f"GapCal of the frozen files {frozen17['mstar']} is not {variant} of {GROUP}")
    csv = pd.read_csv(FIG_CSV, dtype=str, keep_default_na=False)
    lr_cells = fdd.table_cells(LR_TABLE.read_text(encoding="utf-8"))
    problems: list[str] = []
    nets: list[Network] = []
    for key, unit in fdd.SETS:
        ds = v46.DS[key]
        yd, excluded = fdd.load_frame(ds, frozen17, frozen23, paths)
        names = fdd.unit_names(ds, yd, frozen23)
        recs = v46.frozen_records(yd.frame, excluded, v3.cov_finite_lookup(yd), tuple(specs.values()))
        checks: list[str] = []
        cols: dict[str, pd.Series] = {}
        for name, _key, _code in METHODS:
            spec = specs[name]
            raw = e20r.line_rows(yd.frame, spec, "krg", valid=False)
            fin = raw[np.isfinite(raw["cov"].to_numpy(dtype=np.float64))]
            sub = csv[(csv["dataset"] == ds.name) & (csv["method"] == name)]
            pk = kriging_problems(f"{ds.name} {name} krg", sub, fin)
            if len(sub) != ds.n_expected:
                pk.append(f"{ds.name} {name}: {len(sub)} lines in {FIG_CSV.name}, {ds.n_expected} expected")
            problems += pk
            checks.append(f"Self-check 1 kriging {ds.name} {name}: {FIG_CSV.name} {len(sub)} lines, {len(fin)} "
                          f"deployments read, {'character for character the same' if not pk else 'different'}")
            cols[f"cov_{COL[name]}_krg"] = pd.Series(sub["coverage_pct"].astype(np.float64).to_numpy(),
                                                     index=sub["deploy"].astype(np.int64).to_numpy())
            lr = e20r.line_rows(yd.frame, spec, "lr", valid=False)
            rec = recs.get((spec.key, "lr"))
            if rec is None:
                problems.append(f"{ds.name} {name}: no frozen_records output for lr")
                continue
            tex = lr_cells.get((ds.name, f"{spec.method} {spec.score} [{spec.group}]"))
            func = fdd.strip_marks(v3._cov(rec))
            c = lr["cov"].to_numpy(dtype=np.float64)
            pl = linear_problems(f"{ds.name} {name} lr", c, ds.n_expected, None if tex is None else tex["cov"],
                                 func, float(rec["cov_mean"]))
            problems += pl
            checks.append(f"Self-check 2 linear {ds.name} {name}: this script {100.0 * float(np.nanmean(c)):.1f}, "
                          f"{LR_TABLE.name} {None if tex is None else tex['cov']}, table function {func}, difference "
                          f"from frozen_records {abs(float(np.nanmean(c)) - float(rec['cov_mean'])):.1e}, {len(c)} "
                          f"deployments; {'the same' if not pl else 'different'}")
            cols[f"cov_{COL[name]}_lr"] = pd.Series(100.0 * c, index=lr["deploy"].astype(np.int64).to_numpy())
        grp = yd.groups.get(GROUP)
        if grp is None or grp.targets.empty:
            raise CheckError(f"{ds.name}: no targets.csv rows of {GROUP}")
        tg = grp.targets[grp.targets["split"] == ADMIN]
        gap, pg = gap_table(tg, variant)
        k = tg[(tg["base"] == "krg") & (tg["variant"] == variant)]
        ph = code_hash_problems(grp.dirs)
        worst, n_cmp, pr = recompute_d1(grp.dirs, k)
        deps = [int(d) for d in gap.index]
        pd_ = [f"{ds.name} {c}: deployments differ from {GROUP} targets.csv"
               for c, s in cols.items() if sorted(int(d) for d in s.index) != deps]
        if len(deps) != ds.n_expected or len(cols) != len(cov_columns()):
            pd_.append(f"{ds.name}: {len(deps)} deployments with a gap distance, {len(cols)} coverage columns")
        problems += [f"{ds.name}: {p}" for p in pg + ph + pr] + pd_
        floor = int((k["log_d1"].to_numpy(dtype=np.float64) <= math.log(1e-3) + 1e-12).sum())
        units = yd.units.set_index("deploy")["n_targets"]
        same_units = all(int(units.get(d, -1)) == int(gap.loc[d, "n_sites"]) for d in deps)
        checks.append(f"Self-check 3 gap distance {ds.name}: {len(grp.dirs)} run directories of {GROUP}, {len(deps)} deployments, {len(k)} locations "
                      f"(krg / {variant}; same locations under lr, and log_d1 unique per location across predictors and variants: "
                      f"{'yes' if not pg else 'no'}); sha256 of the {len(GEOMETRY_FILES)} files that write log_d1 identical to config.json of each "
                      f"directory: {'yes' if not ph else 'no'}; distance to the nearest monitored sensor recomputed from the latitudes and longitudes "
                      f"of the data and the splits at {n_cmp} locations, largest relative difference {worst:.1e} (tolerance {D1_RTOL:g}); locations "
                      f"at the distance floor of 1e-3 km: {floor}; number of sites equal to n_targets of admin_units: {'yes' if same_units else 'no'} "
                      f"(information only); same deployment sets for coverage and gap distance: {'yes' if not pd_ else 'no'}")
        frame = pd.DataFrame({"network": ds.name, "deploy": deps, "unit": [names.get(d, "?") for d in deps],
                              "gap_km": gap["gap_km"].to_numpy(dtype=np.float64),
                              "n_sites": gap["n_sites"].to_numpy(dtype=np.int64)})
        for c in cov_columns():
            frame[c] = cols[c].reindex(deps).to_numpy(dtype=np.float64) if c in cols else np.nan
        logger.info("read %s: %d areas, %d locations; recomputed distances max relative difference %.2e", ds.name,
                    len(deps), len(k), worst)
        nets.append(Network(ds.name, key, unit, frame, checks))
    if problems:
        raise CheckError(f"{len(problems)} problems; first: " + " | ".join(problems[:6]))
    return nets


# ----------------------------------------------------------------------------- analysis


@dataclass
class Analysis:
    """Every number of the report.

    Attributes:
        corr: (network or POOLED, predictor, method, measure gap_km / n_sites) -> RankCorr.
        halves: (network or POOLED, predictor, method) -> Halves.
        medians: Network -> median gap distance (km) splitting the halves.
    """

    corr: dict[tuple[str, str, str, str], RankCorr]
    halves: dict[tuple[str, str, str], Halves]
    medians: dict[str, float]


def analyse(nets: Sequence[Network], seed: int = SEED, n_boot: int = N_BOOT) -> Analysis:
    """Rank correlations and halves of every network, method and predictor, and pooled (design 1).

    Args:
        nets: Networks in the order AQS 2024, AURN 2024, EEA 2024 (the order the resample indices are drawn in).
        seed: Seed of numpy.random.default_rng.
        n_boot: Bootstrap resamples.

    Returns:
        Analysis; the frames get the column half (near / far).
    """
    rng = np.random.default_rng(seed)
    idx = [boot_indices(rng, len(n.frame), n_boot) for n in nets]
    medians: dict[str, float] = {}
    for n in nets:
        med, far = split_far(n.frame["gap_km"].to_numpy(dtype=np.float64))
        n.frame["half"] = np.where(far, "far", "near")
        medians[n.name] = med
    corr: dict[tuple[str, str, str, str], RankCorr] = {}
    halves: dict[tuple[str, str, str], Halves] = {}
    for pred in PREDICTORS:
        for name, _k, _c in METHODS:
            col = f"cov_{COL[name]}_{pred}"
            for measure in ("gap_km", "n_sites"):
                parts = []
                for n, ix in zip(nets, idx, strict=True):
                    c = n.frame[col].to_numpy(dtype=np.float64)
                    r = n.frame[measure].to_numpy(dtype=np.float64)
                    corr[(n.name, pred, name, measure)] = rank_corr(c, r, ix)
                    parts.append((c, r, ix))
                corr[(POOLED, pred, name, measure)] = pooled_rank_corr(parts)
            covs, fars = [], []
            for n in nets:
                c = n.frame[col].to_numpy(dtype=np.float64)
                far = (n.frame["half"] == "far").to_numpy()
                halves[(n.name, pred, name)] = compare_halves(c, far)
                covs.append(c)
                fars.append(far)
            halves[(POOLED, pred, name)] = compare_halves(np.concatenate(covs), np.concatenate(fars))
    return Analysis(corr, halves, medians)


# ----------------------------------------------------------------------------- outputs


def tex_num(x: float, digits: int) -> str:
    """A number for the table: minus sign in math mode, "--" for NaN, a value that rounds to zero unsigned."""
    if not math.isfinite(x):
        return "--"
    s = f"{abs(x):.{digits}f}"
    return f"$-{s}$" if x < 0 and float(s) != 0.0 else s


def md_num(x: float, digits: int) -> str:
    """A number for the markdown tables ("—" for NaN)."""
    return f"{x:.{digits}f}" if math.isfinite(x) else "—"


def write_csv(nets: Sequence[Network]) -> None:
    """evidence/E27_gaplikeness.csv: one line per area."""
    cols = ["network", "deploy", "unit", "gap_km", "n_sites", "half", *cov_columns()]
    pd.concat([n.frame[cols] for n in nets], ignore_index=True).to_csv(CSV_OUT, index=False, float_format="%.10g")


def _names(nets: Sequence[Network]) -> list[str]:
    return [n.name for n in nets] + [POOLED]


def _label(name: str) -> str:
    return "three networks pooled" if name == POOLED else name


def build_md(nets: Sequence[Network], an: Analysis, stamp: str) -> str:
    """evidence/E27_gaplikeness.md (numbers only)."""
    n_all = sum(len(n.frame) for n in nets)
    size = {n.name: len(n.frame) for n in nets} | {POOLED: n_all}
    out = [
        "# E27: does coverage drop the more remote the held-out region is (post hoc analysis, numbers only)",
        "",
        (f"Generated: {stamp}, `{RUN_LINE}` (script `code/e27_gaplikeness.py`). Design: `plan/E27_gaplikeness_design.md` (written before any number was "
         "computed; this script computes as its section 1 says). This file lists numbers only; how to read them is in section 2 of the design, not here."),
        "",
        "## Convention",
        "",
        ("- Data: administrative hold-outs of the three confirmation datasets of 2024, frozen protocol (calibration and test times interleaved): "
         + ", ".join(f"{n.name} {len(n.frame)} ({UNIT_ZH.get(n.unit, n.unit)} units)" for n in nets)
         + ". Methods: GapCal (gam_t_global_f01/abs, group e17fam), Split CP "
         "(scp_b/abs, group cheap), HCP-R (hcp_jk/abs, group e17fam). "
         "Predictors: kriging (main report), linear."),
        (f"- Coverage of each region: kriging reads `{cr.rel(FIG_CSV)}` (= the per-deployment coverage of Table III and figure "
         "fig_deploy); linear by the same reading (`fig_deploy_data.load_frame`, `e20_report.line_rows` with base lr)."),
        ("- Gap distance: exp(log_d1) of every held-out location in `targets.csv` of group e17fam, "
         "where GapCal is (base krg, variant gam_t_global_f01) (great-circle distance to the "
         "nearest monitored sensor of this deployment, km), median within the region. Number of "
         "sites: number of rows of the region under the same predictor and variant."),
        (f"- Rank correlation: Spearman (average ranks). 95% interval: {N_BOOT:,} resamples of the regions with replacement, "
         f"percentile method (numpy.percentile, linear interpolation); `numpy.random.default_rng({SEED})` draws, for " + ", ".join(n.name for n in nets)
         + " in turn, the resampling indices, shared by the methods, the "
         "predictors and the two remoteness measures; resamples in which "
         "the correlation cannot be computed (constant vector) are "
         "dropped and counted. Three networks pooled: within each "
         "network, coverage and remoteness measure are each replaced by "
         "mean ranks divided by the number of regions of that network, "
         "then pooled for Spearman; the bootstrap resamples within each "
         "network (same set of indices) and ranks again within the "
         "network after resampling."),
        ("- Two halves: regions whose gap distance is not above the median of their "
         "network form the nearer half (those exactly at the median go to the nearer "
         "half), the others the more remote half. For each half: mean coverage, t 95% "
         "interval, whether at the nominal level (criterion of the manuscript, "
         "`e11_dev._nominal`: mean ≥ 89% and interval upper end ≥ 90%); difference = "
         "more remote − nearer (percentage points), Welch 95% interval "
         "(`scipy.stats.ttest_ind`, equal_var=False). Three networks pooled: the halves "
         "formed within each of the three networks are pooled."),
        "",
        "## Table 1 Rank correlations",
        "",
        "| network | predictor | method | regions | ρ(coverage, gap distance) | 95% bootstrap interval | dropped | ρ(coverage, number of sites) | 95% bootstrap interval | dropped |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pred in PREDICTORS:
        for name in _names(nets):
            for m, _k, _c in METHODS:
                g = an.corr[(name, pred, m, "gap_km")]
                s = an.corr[(name, pred, m, "n_sites")]
                out.append(f"| {_label(name)} | {PRED_NAME[pred]} | {m} | {g.n} | {md_num(g.rho, 3)} | "
                           f"[{md_num(g.lo, 3)}, {md_num(g.hi, 3)}] | {g.n_dropped} | {md_num(s.rho, 3)} | "
                           f"[{md_num(s.lo, 3)}, {md_num(s.hi, 3)}] | {s.n_dropped} |")
    out += [
        "",
        "## Table 2 Two halves split at the median gap distance",
        "",
        "Coverage in %, differences in percentage points.",
        "",
        ("| network | predictor | method | nearer: regions | nearer: "
         "mean coverage [t 95%] | nearer: nominal | more remote: "
         "regions | more remote: mean coverage [t 95%] | more remote: "
         "nominal | difference (more remote − nearer) [Welch 95%] |"),
        "|---|---|---|---:|---:|:-:|---:|---:|:-:|---:|",
    ]
    yn = {True: "yes", False: "no"}
    for pred in PREDICTORS:
        for name in _names(nets):
            for m, _k, _c in METHODS:
                h = an.halves[(name, pred, m)]
                out.append(f"| {_label(name)} | {PRED_NAME[pred]} | {m} | {h.near.n} | {md_num(h.near.mean, 2)} "
                           f"[{md_num(h.near.lo, 2)}, {md_num(h.near.hi, 2)}] | {yn[h.near.nominal]} | {h.far.n} | "
                           f"{md_num(h.far.mean, 2)} [{md_num(h.far.lo, 2)}, {md_num(h.far.hi, 2)}] | "
                           f"{yn[h.far.nominal]} | {md_num(h.diff, 2)} [{md_num(h.diff_lo, 2)}, {md_num(h.diff_hi, 2)}] |")
    out += [
        "",
        "## Table 3 Gap distance and number of sites of each network",
        "",
        ("| network | regions | gap distance min (km) | median (km) | "
         "max (km) | nearer / more remote regions | sites min / "
         "median / max | sites total |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in nets:
        g = n.frame["gap_km"].to_numpy(dtype=np.float64)
        s = n.frame["n_sites"].to_numpy(dtype=np.int64)
        nf = int((n.frame["half"] == "far").sum())
        out.append(f"| {n.name} | {len(g)} | {g.min():.1f} | {an.medians[n.name]:.1f} | {g.max():.1f} | "
                   f"{len(g) - nf} / {nf} | {s.min()} / {np.median(s):g} / {s.max()} | {s.sum()} |")
    out += ["", f"Three networks pooled: {size[POOLED]} regions in all.", "", "## Self-check (this file is written only if all pass)", ""]
    for n in nets:
        out += [f"- {line}" for line in n.checks]
    out += [
        "",
        "## Meaning of log_d1 (code evidence)",
        "",
        ("The targets.csv of group e17fam is written by `code/e17_dev.py run` (the command in "
         "config.json of each run directory); the sha256 of the files below equal those recorded in "
         "config.json of each directory (self-check 3)."),
        "",
        ("- `code/e17_dev.py:295` `out = e11.run_deployment(ds, scheme, i, cfg, "
         "keep_prepared=True)`; `:388` `\"log_d1\": prep.phi_t[:, 0]` (rows of gam_t_global_f01 and "
         "the other variants)."),
        "- `code/e11_dev.py:685` `prep = ea.prepare_deployment(ds, scheme, i, cfg, ...)`.",
        ("- `code/e7_assumptions.py:634` `unobs, obs, ... = ec.deployment(...)` (held-out locations "
         "T, monitored sensors O); `:645` `tg = ec.target_geometry(ds, obs, unobs, cfg)`; `:707` "
         "`phi_t=tg.phi_sph`; `:536` comment '(log d1, log d5, n_r) of the targets'."),
        ("- `code/e7_common.py:1520` `g = geometry(ds.dist[np.ix_(unobs, obs)], ds.r_sph)`; "
         "`:1523` `phi_sph=feature_transform(g)`."),
        ("- `code/uk_gate1.py:277-285` `geometry`: column 0 = nearest distance to the context (O); "
         "`:398-400` `feature_transform`: `np.log(np.maximum(g[:, 0], 1e-3))`; `:151` `dist = "
         "haversine_matrix(lat, lon)`."),
        f"- `code/uk_core.py:43-59` `haversine_matrix`: great-circle distance in km (EARTH_RADIUS_KM = {EARTH_RADIUS_KM}).",
        "",
        "## Generating command",
        "",
        "```",
        RUN_LINE,
        "```",
        "",
        f"Outputs: `{cr.rel(CSV_OUT)}` (per region), this file, `{cr.rel(TEX_OUT)}` (table body of the supplementary material, kriging predictor).",
        "",
    ]
    return "\n".join(out)


def build_tex(nets: Sequence[Network], an: Analysis, stamp: str) -> str:
    """paper/tables/v3/tab_gaplike.tex: the table body (kriging predictor)."""
    halves = ", ".join(f"{n.name} {int((n.frame['half'] == 'near').sum())}/{int((n.frame['half'] == 'far').sum())}"
                       for n in nets)
    lines = [
        f"% generated {stamp} by: code/e27_gaplikeness.py",
        ("% E27 (post hoc; design plan/E27_gaplikeness_design.md, written before the numbers): administrative "
         "hold-outs of the 2024 confirmation data, frozen protocol, kriging predictor; numbers = "
         "evidence/E27_gaplikeness.md, per area evidence/E27_gaplikeness.csv"),
        ("% Areas = held-out units (AQS states, AURN regions, EEA countries); coverage of an area = its per-deployment "
         "coverage (figure fig_deploy, table III); gap distance of an area = median over its held-out locations of the "
         "great-circle distance to the nearest monitored sensor; Gap (km) = median of the areas' gap distances; "
         "Sensors = median number of held-out locations of an area"),
        (f"% Rank correlation = Spearman correlation of area coverage with the gap distance and with the number of "
         f"held-out locations, 95% percentile bootstrap over areas ({N_BOOT:,} resamples, seed {SEED}); Nearer / "
         f"Farther = mean coverage (%) of the areas at or below / above the network's median gap distance "
         f"(nearer/farther areas: {halves}); Diff. = Farther minus Nearer (percentage points), Welch 95% interval"),
        ("% bold = nominal (mean >= 89% and t 95% upper end >= 90%); Pooled: coverage and the measure as ranks "
         "within each network divided by its number of areas, then pooled (bootstrap within each network); halves "
         "formed within each network, then pooled; dagger = our adaptation (as in the other tables)"),
        r"\begin{tabular}{@{}ll*{8}{r}@{}}",
        r"\toprule",
        (r" & & & & & \multicolumn{2}{c}{Rank correlation of the coverage with} & "
         r"\multicolumn{3}{c}{Halves by gap distance} \\"),
        r"\cmidrule(lr){6-7}\cmidrule(l){8-10}",
        (r"Data set & Method & Areas & Gap (km) & Sensors & gap distance [95\% CI] & sensors [95\% CI] & Nearer & "
         r"Farther & Diff. [95\% CI] \\"),
        r"\midrule",
    ]

    def cov(h: Half) -> str:
        s = f"{h.mean:.1f}"
        return rf"\textbf{{{s}}}" if h.nominal else s

    def rho(r: RankCorr) -> str:
        return f"{tex_num(r.rho, 2)} [{tex_num(r.lo, 2)}, {tex_num(r.hi, 2)}]"

    groups = [(n.name, n.key, len(n.frame), f"{an.medians[n.name]:.1f}",
               f"{float(np.median(n.frame['n_sites'].to_numpy(dtype=np.float64))):.1f}") for n in nets]
    groups.append((POOLED, POOLED, sum(len(n.frame) for n in nets), "--", "--"))
    for gi, (name, key, n_areas, gap, sens) in enumerate(groups):
        if gi == len(groups) - 1:
            lines.append(r"\midrule")
        elif gi:
            lines.append(r"\addlinespace[2pt]")
        for mi, (m, rkey, _c) in enumerate(METHODS):
            h = an.halves[(name, "krg", m)]
            first = mi == 0
            cells = [("Pooled" if name == POOLED else name) if first else "", TEX_LABEL[m],
                     str(n_areas) if first else "", gap if first else "", sens if first else "",
                     rho(an.corr[(name, "krg", m, "gap_km")]), rho(an.corr[(name, "krg", m, "n_sites")]),
                     cov(h.near), cov(h.far),
                     f"{tex_num(h.diff, 1)} [{tex_num(h.diff_lo, 1)}, {tex_num(h.diff_hi, 1)}]"]
            lines.append(" & ".join(cells) + rf" \\ % {key} {rkey}")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main() -> int:
    """Read, check, compute and write; 1 when a check fails (nothing written then)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("== code/e27_gaplikeness.py (E27, plan/E27_gaplikeness_design.md) ==")
    try:
        nets = collect()
    except (CheckError, fdd.CheckError, v46.SelfCheckError) as exc:
        logger.error("CHECK FAILED, nothing written: %s", exc)
        return 1
    for n in nets:
        for line in n.checks:
            logger.info("  %s", line)
    an = analyse(nets)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write_csv(nets)
    MD_OUT.write_text(build_md(nets, an, stamp), encoding="utf-8")
    TEX_OUT.write_text(build_tex(nets, an, stamp), encoding="utf-8")
    for name in _names(nets):
        r = an.corr[(name, "krg", "GapCal", "gap_km")]
        h = an.halves[(name, "krg", "GapCal")]
        logger.info("%s GapCal krg: rho(gap) %.3f [%.3f, %.3f] (dropped %d); nearer %.2f, farther %.2f, diff %.2f "
                    "[%.2f, %.2f]", _label(name), r.rho, r.lo, r.hi, r.n_dropped, h.near.mean, h.far.mean, h.diff,
                    h.diff_lo, h.diff_hi)
    logger.info("wrote %s, %s, %s", cr.rel(CSV_OUT), cr.rel(MD_OUT), cr.rel(TEX_OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
