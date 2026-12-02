"""E7 report: merge the outputs of the cheap and the expensive drivers into one results report.

Specification: plan/E7_design.md sections 1 (questions and verdict rules), 3 and 3.5 (Ours and its variants), 4.1
and 4.1b (opponents), 5 (metrics) and 7b (smoke, full-run deployment counts). Every number of the report is computed
here from the CSV files of code/uk_e7.py (cheap group) and code/uk_e7_heavy.py (expensive group); nothing is typed in.

Inputs: --cheap and --heavy take output directories of the two drivers, or parent directories whose immediate
subdirectories are output directories (runs/e7_<stamp>/<dataset>_<a>_<b>/, runs/e7_heavy_<stamp>/w<k>/). A directory
without metrics.csv (a worker still at its first block) is skipped with a warning. Rows of all directories are merged
on their keys: metrics (dataset, scheme, deploy, predictor, method, score), sites (dataset, scheme, deploy, sensor),
deploy (dataset, scheme, deploy; for the expensive group also groups, since its workers split the method groups).
Duplicated keys are coalesced when their values agree (the timing columns sec_* and load* are ignored) and raise
MergeConflictError when they do not.

Conventions (design 1 and 5): per deployment the pooled coverage over all valid (sensor, time) pairs of T; across
deployments the mean and the t-distribution 95% CI ("—" below 2 deployments). Nominal: mean >= 89% and upper bound
>= 90%. PAC: the mean over deployments of the share of target locations with time coverage >= 90% is >= 88%. Width
similar to Ours-M: mean bounded width of the method / that of Ours-M, on the deployments both have, in [0.9, 1.1];
methods with more than 5% unbounded pairs are listed apart and not judged on width. LSCP-JX is compared with Ours-M on
the same 500 test times (ours_m_jxsub). Verdicts on the calibratable targets (n_dom rule) and on all targets.

Run (from the project root):
    .venv/bin/python -I code/uk_e7_report.py --cheap runs/e7_<stamp> --heavy runs/e7_heavy_<stamp> \
        --out evidence/E7_results.md
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import shlex
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

__all__ = [
    "BASES",
    "E7Report",
    "GroupData",
    "Interval",
    "MergeConflictError",
    "PairStats",
    "Summary",
    "Verdict",
    "build_report",
    "discover_run_dirs",
    "judge",
    "main",
    "merge_frames",
    "pair_stats",
    "pooled_coverage",
    "read_group",
    "summarize",
    "t_interval",
    "width_ratio_common",
]

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_KEY = ["dataset", "scheme", "deploy"]
METRIC_KEY = [*DEPLOY_KEY, "predictor", "method", "score"]
SITE_KEY = [*DEPLOY_KEY, "sensor"]
HEAVY_DEPLOY_KEY = [*DEPLOY_KEY, "groups"]
CELL_KEY = ["dataset", "scheme", "predictor", "method", "score"]
SITE_COLUMNS = frozenset({*SITE_KEY, "n_dom", "flag", "flag_two_m", "flag_two_pac", "flag_tauplus_m",
                          "flag_tauplus_pac", "m", "m_sep", "a0_m", "a0_pac"})
VOLATILE_PREFIXES = ("sec_", "load")

DATASET_ORDER = ("aqi36", "aqi437", "metr_la", "pems_bay")
DATASET_NAMES = {"aqi36": "AQI-36", "aqi437": "AQI-437", "metr_la": "METR-LA", "pems_bay": "PEMS-BAY"}
SCHEME_ORDER = ("random", "cluster", "isolated")
SCHEME_NAMES = {"random": "random", "cluster": "cluster", "isolated": "isolated"}
BASES = ("krg", "lr")
BASE_NAMES = {"krg": "KRG", "lr": "LR"}
SNAP_PREDICTOR = "gp"
HEAVY_GROUPS = ("snap", "sw_pool", "condconf", "jx", "jx_dist", "fx")

TARGET_COVERAGE = 0.90
NOMINAL_MEAN = 0.89
NOMINAL_UPPER = 0.90
PAC_SHARE = 0.88
WIDTH_BAND = (0.9, 1.1)
INF_SHARE_MAX = 0.05
LOW_COVERAGE = 0.85
EPS = 1e-12

OURS_MAIN = ("ours_m", "ours_pac")
OURS_VARIANTS = ("ours_m50", "ours_m200", "ours_pac_sep", "ours_m_xmech", "ours_pac_xmech")
OPPONENTS = ("scp_a", "scp_b", "scp_c", "geocp_alg1", "geocp_atom", "omnist", "clustercp", "cpmda_radius",
             "condconf")
SNAPSHOT_METHODS = ("sw_snap_local", "sw_snap_global", "sw_pool_local", "gscp_snap_global", "slscp_snap_global",
                    "naive_snap")
JX_METHODS = ("lscp_jx", "lscp_jx_dist")
JX_SUB = ("scp_a_jxsub", "ours_m_jxsub")
JX_REFERENCE = "ours_m_jxsub"
FX_CALIBRATORS = ("global", "match", "omnist", "condconf", "clustercp")
FX_POOLS = ("a", "gamma")
KNOWN_METHODS = frozenset({*OURS_MAIN, *OURS_VARIANTS, *OPPONENTS, *SNAPSHOT_METHODS, *JX_METHODS, *JX_SUB})
METHOD_NAMES = {
    "ours_m": "Ours-M", "ours_pac": "Ours-PAC", "ours_m50": "Ours-M (k_u=50)", "ours_m200": "Ours-M (k_u=200)",
    "ours_pac_sep": "Ours-PAC separated version", "ours_m_xmech": "Ours-M without same-class mechanism", "ours_pac_xmech": "Ours-PAC without same-class mechanism",
    "scp_a": "SCP-a", "scp_b": "SCP-b", "scp_c": "SCP-c", "geocp_alg1": "GeoCP Algorithm 1", "geocp_atom": "GeoCP Appendix C",
    "omnist": "OmniST groups", "clustercp": "ClusterCP", "cpmda_radius": "CP-MDA-radius", "condconf": "CondConf",
    "lscp_jx": "LSCP-JX", "lscp_jx_dist": "LSCP-JX distance version", "scp_a_jxsub": "SCP-a (500 times of JX)",
    "ours_m_jxsub": "Ours-M (500 times of JX)", "sw_snap_local": "SW-snap local", "sw_snap_global": "SW-snap global",
    "sw_pool_local": "SW-pool local", "gscp_snap_global": "GSCP-snap", "slscp_snap_global": "sLSCP-snap",
    "naive_snap": "naive snapshot (Sen eq. (1))",
}
FX_NAMES = {"global": "global quantile", "match": "matching (on the Γ pool, this is Ours-M)", "omnist": "OmniST groups",
            "condconf": "CondConf", "clustercp": "ClusterCP"}
CHEAP_STEPS = ("fit", "pools", "gamma_match", "calibratability", "unit_residuals", "targets", "cpmda", "intervals",
               "xmech", "evaluate", "total")
NAN = float("nan")

Row = tuple[str, str]  # (predictor, method)


class MergeConflictError(ValueError):
    """Two input rows with the same key disagree on a non-timing column."""


# ----------------------------------------------------------------------------- reading and merging


@dataclass(frozen=True)
class GroupData:
    """Merged outputs of one driver.

    Attributes:
        kind: "cheap" or "heavy".
        dirs: Output directories that were read.
        skipped: Human-readable notes on directories that were not read.
        metrics: metrics.csv rows.
        sites: sites.csv rows (geometry and flag columns only).
        deploy: deploy.csv rows.
        failures: failures.csv rows (column group added for the cheap group).
        configs: config.json of every directory read (key "_dir" added).
    """

    kind: str
    dirs: tuple[Path, ...] = ()
    skipped: tuple[str, ...] = ()
    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    sites: pd.DataFrame = field(default_factory=pd.DataFrame)
    deploy: pd.DataFrame = field(default_factory=pd.DataFrame)
    failures: pd.DataFrame = field(default_factory=pd.DataFrame)
    configs: tuple[dict[str, object], ...] = ()


def discover_run_dirs(paths: Sequence[Path]) -> tuple[list[Path], list[str]]:
    """Output directories among the given paths and their immediate subdirectories.

    Args:
        paths: Output directories or parents of output directories.

    Returns:
        (directories with metrics.csv in input order, notes on the paths that were skipped).
    """
    found: list[Path] = []
    skipped: list[str] = []
    seen: set[Path] = set()

    def add(d: Path) -> None:
        if d.resolve() not in seen:
            seen.add(d.resolve())
            found.append(d)

    for p in paths:
        if (p / "metrics.csv").is_file():
            add(p)
            continue
        if not p.is_dir():
            skipped.append(f"`{_rel(p)}` (does not exist)")
            continue
        kids = sorted(c for c in p.iterdir() if c.is_dir())
        hits = [c for c in kids if (c / "metrics.csv").is_file()]
        for c in hits:
            add(c)
        skipped += [f"`{_rel(c)}` (no metrics.csv yet)" for c in kids if c not in hits and (c / "config.json").is_file()]
        if not hits and not kids:
            skipped.append(f"`{_rel(p)}` (no metrics.csv yet)")
    for note in skipped:
        logger.warning("skipped %s", note)
    return found, skipped


def _read_csv(path: Path, key: Sequence[str], **kwargs: object) -> pd.DataFrame:
    """Read a driver CSV, dropping rows with a missing key (a file caught while being rewritten)."""
    if not path.is_file():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, **kwargs)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        logger.warning("cannot read %s (%s); skipped", path, exc)
        return pd.DataFrame()
    if any(k not in df.columns for k in key):
        logger.warning("%s lacks key columns %s; skipped", path, [k for k in key if k not in df.columns])
        return pd.DataFrame()
    bad = df[list(key)].isna().any(axis=1).to_numpy()
    if bad.any():
        logger.warning("%s: %d rows with a missing key dropped", path, int(bad.sum()))
        df = df.loc[~bad]
    df = df.reset_index(drop=True)
    if "deploy" in df.columns:
        df["deploy"] = df["deploy"].astype(np.int64)
    return df


def _canonical(s: pd.Series) -> np.ndarray:
    """Values as comparable strings (floats to 9 significant digits); None where missing."""
    miss = s.isna().to_numpy()
    if pd.api.types.is_float_dtype(s.dtype):
        out = np.char.mod("%.9g", s.to_numpy(dtype=float)).astype(object)
    else:
        out = np.array([str(v) for v in s.to_numpy(dtype=object)], dtype=object)
    out[miss] = None
    return out


def merge_frames(frames: Sequence[pd.DataFrame], key: Sequence[str], what: str) -> pd.DataFrame:
    """Concatenate frames and coalesce rows with the same key.

    Args:
        frames: Frames to merge (empty ones are ignored).
        key: Key columns.
        what: Name used in messages.

    Returns:
        The merged frame: one row per key; for duplicated keys the first non-missing value of every column.

    Raises:
        MergeConflictError: If two rows with the same key have different non-missing values in a column that is not
            a timing column (sec_*, load*).
    """
    parts = [f for f in frames if not f.empty]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True, sort=False)
    key = list(key)
    dup = df.duplicated(key, keep=False).to_numpy()
    if not dup.any():
        return df
    sub = df.loc[dup]
    cols = [c for c in sub.columns if c not in key and not c.startswith(VOLATILE_PREFIXES)]
    canon = pd.DataFrame({c: _canonical(sub[c]) for c in cols}, index=sub.index)
    canon[key] = sub[key]
    bad = canon.groupby(key, sort=False, dropna=False)[cols].nunique(dropna=True).gt(1)
    if bad.to_numpy().any():
        rows = bad.index[bad.any(axis=1).to_numpy()]
        examples = "; ".join(f"{idx}: {', '.join(bad.columns[bad.loc[idx].to_numpy()])}" for idx in rows[:5])
        raise MergeConflictError(f"{what}: {len(rows)} duplicated keys with different values, e.g. {examples}")
    merged = sub.groupby(key, sort=False, dropna=False).first().reset_index()
    logger.info("%s: %d duplicated rows coalesced into %d", what, int(dup.sum()), len(merged))
    return pd.concat([df.loc[~dup], merged], ignore_index=True, sort=False)[list(df.columns)]


def read_group(kind: str, paths: Sequence[Path]) -> GroupData:
    """Read and merge every output directory of one driver.

    Args:
        kind: "cheap" (code/uk_e7.py) or "heavy" (code/uk_e7_heavy.py).
        paths: Output directories or their parents.

    Returns:
        The merged outputs.
    """
    dirs, skipped = discover_run_dirs(paths)
    mets, sites, deps, fails, cfgs = [], [], [], [], []
    for d in dirs:
        mets.append(_read_csv(d / "metrics.csv", METRIC_KEY))
        sites.append(_read_csv(d / "sites.csv", SITE_KEY, usecols=lambda c: c in SITE_COLUMNS))
        deps.append(_read_csv(d / "deploy.csv", HEAVY_DEPLOY_KEY if kind == "heavy" else DEPLOY_KEY))
        fails.append(_read_csv(d / "failures.csv", DEPLOY_KEY))
        if (d / "config.json").is_file():
            try:
                cfgs.append({**json.loads((d / "config.json").read_text()), "_dir": str(d)})
            except json.JSONDecodeError as exc:
                logger.warning("cannot parse %s/config.json (%s)", d, exc)
    label = "cheap group" if kind == "cheap" else "heavy group"
    failures = pd.concat([f for f in fails if not f.empty], ignore_index=True) if any(not f.empty for f in fails) \
        else pd.DataFrame()
    if not failures.empty:
        if "group" not in failures.columns:
            failures["group"] = label
        failures = failures.drop_duplicates().reset_index(drop=True)
    return GroupData(
        kind=kind, dirs=tuple(dirs), skipped=tuple(skipped),
        metrics=merge_frames(mets, METRIC_KEY, f"{label} metrics.csv"),
        sites=merge_frames(sites, SITE_KEY, f"{label} sites.csv"),
        deploy=merge_frames(deps, HEAVY_DEPLOY_KEY if kind == "heavy" else DEPLOY_KEY, f"{label} deploy.csv"),
        failures=failures, configs=tuple(cfgs),
    )


# ----------------------------------------------------------------------------- statistics


@dataclass(frozen=True)
class Interval:
    """Mean and t-distribution 95% CI over deployments (lo, hi NaN below 2 values)."""

    mean: float
    lo: float
    hi: float
    n: int

    def neg(self) -> Interval:
        """The interval of the negated values."""
        return Interval(-self.mean, -self.hi, -self.lo, self.n)


def t_interval(values: Iterable[float] | np.ndarray, level: float = 0.95) -> Interval:
    """Mean and t-distribution confidence interval of the finite values.

    Args:
        values: Per-deployment values (non-finite ones are dropped).
        level: Confidence level.

    Returns:
        Interval(mean, lo, hi, n); lo and hi are NaN when n < 2, everything NaN when n = 0.
    """
    x = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return Interval(NAN, NAN, NAN, 0)
    m = float(x.mean())
    if x.size < 2:
        return Interval(m, NAN, NAN, 1)
    half = float(stats.t.ppf(0.5 + level / 2.0, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))
    return Interval(m, m - half, m + half, int(x.size))


def _finite_mean(values: pd.Series | np.ndarray) -> float:
    """Mean of the finite values (NaN if none)."""
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else NAN


def _bool_values(s: pd.Series) -> np.ndarray:
    """1.0 / 0.0 for True / False (bools or their strings), NaN otherwise."""
    return pd.to_numeric(s.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}), errors="coerce").to_numpy(float)


@dataclass(frozen=True)
class Summary:
    """Across-deployment summary of one method in one cell (design 5).

    Attributes:
        cov: Mean pooled coverage and its CI.
        cov_p10: P10 of the deployment coverages.
        share_below85: Share of deployments with coverage below 85%.
        share_ge90: Share of deployments with coverage >= 90%.
        loc90: Mean over deployments of the share of locations with time coverage >= 90%.
        width: Mean over deployments of the mean bounded width.
        share_inf: Mean over deployments of the share of unbounded pairs.
        is_finite: Mean over deployments of the mean Winkler score of the bounded pairs.
        cov_finite: Mean over deployments of the coverage of the bounded pairs (expensive group only).
        deploys: Deployments that entered.
    """

    cov: Interval
    cov_p10: float = NAN
    share_below85: float = NAN
    share_ge90: float = NAN
    loc90: float = NAN
    width: float = NAN
    share_inf: float = NAN
    is_finite: float = NAN
    cov_finite: float = NAN
    deploys: tuple[int, ...] = ()

    @property
    def n(self) -> int:
        """Number of deployments."""
        return self.cov.n


EMPTY = Summary(cov=Interval(NAN, NAN, NAN, 0))


def summarize(rows: pd.DataFrame | None, prefix: str = "", deploys: Iterable[int] | None = None) -> Summary:
    """Summarise the per-deployment metric rows of one method in one cell.

    Args:
        rows: metrics.csv rows (one per deployment) or None.
        prefix: "" (all targets), "cal_" (calibratable) or "flag_" (flagged).
        deploys: If given, only these deployments are used.

    Returns:
        The summary over the deployments with a finite coverage on that target set.
    """
    if rows is None or rows.empty or f"{prefix}cov" not in rows.columns:
        return EMPTY
    if deploys is not None:
        rows = rows.loc[rows["deploy"].isin(list(deploys)).to_numpy()]
    cov = rows[f"{prefix}cov"].to_numpy(dtype=float)
    ok = np.isfinite(cov)
    if not ok.any():
        return EMPTY
    sub, c = rows.loc[ok], cov[ok]

    def col(name: str) -> float:
        return _finite_mean(sub[f"{prefix}{name}"]) if f"{prefix}{name}" in sub.columns else NAN

    return Summary(
        cov=t_interval(c), cov_p10=float(np.quantile(c, 0.1)), share_below85=float(np.mean(c < LOW_COVERAGE)),
        share_ge90=float(np.mean(c >= TARGET_COVERAGE - EPS)), loc90=col("share_loc90"), width=col("width_finite"),
        share_inf=col("share_pairs_inf"), is_finite=col("is_finite"), cov_finite=col("cov_finite"),
        deploys=tuple(int(d) for d in sub["deploy"]),
    )


def width_ratio_common(rows: pd.DataFrame | None, ref: pd.DataFrame | None, prefix: str = "") -> float:
    """Mean bounded width of a method over that of the reference, on the deployments where both are finite.

    Args:
        rows: metrics.csv rows of the method.
        ref: metrics.csv rows of the reference (Ours-M).
        prefix: Target set prefix.

    Returns:
        The ratio of the two means (NaN without a common deployment).
    """
    if rows is None or ref is None:
        return NAN
    col = f"{prefix}width_finite"
    if col not in rows.columns or col not in ref.columns:
        return NAN
    j = rows[["deploy", col]].merge(ref[["deploy", col]], on="deploy", suffixes=("_a", "_r"))
    a, r = j[f"{col}_a"].to_numpy(dtype=float), j[f"{col}_r"].to_numpy(dtype=float)
    ok = np.isfinite(a) & np.isfinite(r)
    if not ok.any() or r[ok].mean() <= 0:
        return NAN
    return float(a[ok].mean() / r[ok].mean())


@dataclass(frozen=True)
class PairStats:
    """Paired comparison of two methods on their common deployments.

    Attributes:
        n: Common deployments with a finite coverage of both.
        diff: 100 x (coverage of other - coverage of base), points.
        ratio: Bounded width of other / that of base (deployments with both finite).
        base_cov: Mean coverage of base on the common deployments.
        other_cov: Mean coverage of other.
        base_width: Mean bounded width of base.
        other_width: Mean bounded width of other.
    """

    n: int
    diff: Interval
    ratio: Interval
    base_cov: float = NAN
    other_cov: float = NAN
    base_width: float = NAN
    other_width: float = NAN


def pair_stats(base: pd.DataFrame | None, other: pd.DataFrame | None, prefix: str = "") -> PairStats:
    """Per-deployment coverage difference and width ratio of other against base, then mean and CI.

    Args:
        base: metrics.csv rows of the base method.
        other: metrics.csv rows of the other method.
        prefix: Target set prefix.

    Returns:
        PairStats (n = 0 without a common deployment).
    """
    empty = PairStats(0, Interval(NAN, NAN, NAN, 0), Interval(NAN, NAN, NAN, 0))
    if base is None or other is None:
        return empty
    cols = ["deploy", f"{prefix}cov", f"{prefix}width_finite"]
    if any(c not in base.columns or c not in other.columns for c in cols):
        return empty
    j = base[cols].merge(other[cols], on="deploy", suffixes=("_b", "_o"))
    cb, co = j[f"{prefix}cov_b"].to_numpy(dtype=float), j[f"{prefix}cov_o"].to_numpy(dtype=float)
    wb, wo = j[f"{prefix}width_finite_b"].to_numpy(dtype=float), j[f"{prefix}width_finite_o"].to_numpy(dtype=float)
    ok = np.isfinite(cb) & np.isfinite(co)
    if not ok.any():
        return empty
    okw = ok & np.isfinite(wb) & np.isfinite(wo) & (wb > 0)
    return PairStats(
        n=int(ok.sum()), diff=t_interval(100.0 * (co[ok] - cb[ok])), ratio=t_interval(wo[okw] / wb[okw]),
        base_cov=float(cb[ok].mean()), other_cov=float(co[ok].mean()),
        base_width=_finite_mean(wb[ok]), other_width=_finite_mean(wo[ok]),
    )


def pooled_coverage(rows: pd.DataFrame | None, prefix: str) -> tuple[float, int]:
    """Coverage of a target subset pooled over deployments, weighted by the valid pairs of the subset.

    Args:
        rows: metrics.csv rows of one method in one cell.
        prefix: "" (all targets; pairs n_test_pairs), "cal_" or "flag_" (pairs <prefix>n_pairs).

    Returns:
        (covered pairs / valid pairs, valid pairs); (NaN, 0) without a pair.
    """
    n_col = "n_test_pairs" if prefix == "" else f"{prefix}n_pairs"
    if rows is None or rows.empty or n_col not in rows.columns:
        return NAN, 0
    n = rows[n_col].to_numpy(dtype=float)
    c = rows[f"{prefix}cov"].to_numpy(dtype=float)
    ok = np.isfinite(n) & np.isfinite(c) & (n > 0)
    if not ok.any():
        return NAN, 0
    return float((c[ok] * n[ok]).sum() / n[ok].sum()), int(n[ok].sum())


@dataclass(frozen=True)
class Verdict:
    """Verdict of design section 1 for one method in one cell.

    Attributes:
        nominal: Nominal coverage reached (None: fewer than 2 deployments).
        pac: Location share >= 88% (None: no value).
        ratio: Width ratio to Ours-M (NaN without a reference).
        width_class: "reference", "similar", "narrower", "wider", "unbounded>5%" or "no reference".
        category: "b", "narrower", "wider", "under-covered", "unbounded", "too few deployments", "no reference" or
            "not run".
    """

    nominal: bool | None
    pac: bool | None
    ratio: float
    width_class: str
    category: str


def judge(s: Summary, ratio: float, reference: bool = False) -> Verdict:
    """Apply the verdict rules of design section 1.

    Args:
        s: Summary of the method.
        ratio: Mean bounded width of the method / that of Ours-M on the common deployments.
        reference: True for Ours-M itself.

    Returns:
        The verdict; methods with more than 5% unbounded pairs get width class
        "unbounded>5%" and category "unbounded".
    """
    nominal = None if s.n < 2 or not math.isfinite(s.cov.hi) else bool(
        s.cov.mean >= NOMINAL_MEAN - EPS and s.cov.hi >= NOMINAL_UPPER - EPS)
    pac = None if not math.isfinite(s.loc90) else bool(s.loc90 >= PAC_SHARE - EPS)
    if reference:
        wc = "reference"
    elif math.isfinite(s.share_inf) and s.share_inf > INF_SHARE_MAX:
        wc = "unbounded>5%"
    elif not math.isfinite(ratio):
        wc = "no reference"
    elif ratio < WIDTH_BAND[0] - EPS:
        wc = "narrower"
    elif ratio > WIDTH_BAND[1] + EPS:
        wc = "wider"
    else:
        wc = "similar"
    if s.n == 0:
        cat = "not run"
    elif wc == "unbounded>5%":
        cat = "unbounded"
    elif nominal is None:
        cat = "too few deployments"
    elif not nominal:
        cat = "under-covered"
    else:
        cat = {"similar": "b", "narrower": "narrower", "wider": "wider"}.get(wc, "no reference")
    return Verdict(nominal, pac, ratio, wc, cat)


# ----------------------------------------------------------------------------- formatting


def _rel(p: Path) -> str:
    """Path relative to the project root when inside it."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None or not math.isfinite(x) else f"{100.0 * x:.{digits}f}"


def _num(x: float | None, digits: int = 1) -> str:
    if x is None or math.isnan(x):
        return "—"
    return "∞" if math.isinf(x) else f"{x:,.{digits}f}"


def _ci_pct(iv: Interval) -> str:
    return "—" if iv.n < 2 or not math.isfinite(iv.lo) else f"[{100 * iv.lo:.1f}, {100 * iv.hi:.1f}]"


def _diff(iv: Interval) -> str:
    if iv.n == 0:
        return "—"
    return f"{iv.mean:+.1f} [—]" if iv.n < 2 else f"{iv.mean:+.1f} [{iv.lo:+.1f}, {iv.hi:+.1f}]"


def _ratio(iv: Interval) -> str:
    if iv.n == 0:
        return "—"
    return f"{iv.mean:.2f} [—]" if iv.n < 2 else f"{iv.mean:.2f} [{iv.lo:.2f}, {iv.hi:.2f}]"


def _yes(v: bool | None) -> str:
    return {True: "yes", False: "no", None: "too few deployments"}[v]


def md_table(header: Sequence[str], rows: Sequence[Sequence[object]], align: str | None = None) -> list[str]:
    """Markdown table lines (first column left-aligned, the rest right-aligned unless align is given)."""
    align = align or "l" + "r" * (len(header) - 1)
    sep = "|" + "|".join(":---" if a == "l" else "---:" for a in align) + "|"
    return ["| " + " | ".join(header) + " |", sep, *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def cell_name(dataset: str, scheme: str) -> str:
    """Display name of a dataset x hold-out cell."""
    return f"{DATASET_NAMES.get(dataset, dataset)} · {SCHEME_NAMES.get(scheme, scheme)}"


def method_name(row: Row) -> str:
    """Display name of a (predictor, method)."""
    name = METHOD_NAMES.get(row[1], f"`{row[1]}`")
    return name + " (own center)" if row[0] == SNAP_PREDICTOR else name


def main_rows(base: str) -> list[Row]:
    """Methods of the main table of a base (the snapshot family joins KRG, LSCP-JX joins LR)."""
    rows = [(base, m) for m in (*OURS_MAIN, *OPPONENTS)]
    if base == "krg":
        rows += [(SNAP_PREDICTOR, m) for m in SNAPSHOT_METHODS]
    if base == "lr":
        rows += [(base, m) for m in JX_METHODS]
    return rows


def reference_of(row: Row, base: str) -> Row:
    """Ours-M row a method is compared with (the 500-time Ours-M for LSCP-JX and SCP-a on those times)."""
    return (base, JX_REFERENCE) if row[1] in (*JX_METHODS, "scp_a_jxsub") else (base, "ours_m")


# ----------------------------------------------------------------------------- the report


class MetricTable:
    """Per-deployment metric rows indexed by (dataset, scheme, predictor, method, score)."""

    def __init__(self, metrics: pd.DataFrame) -> None:
        """Index the merged metrics.csv rows.

        Args:
            metrics: Merged rows of both groups.
        """
        self._rows: dict[tuple[str, ...], pd.DataFrame] = {}
        self._flag: set[tuple[str, str]] = set()
        if metrics.empty:
            self.present: set[tuple[str, str, str]] = set()
            self._cells: list[tuple[str, str]] = []
            return
        for k, g in metrics.groupby(CELL_KEY, sort=False):
            self._rows[tuple(str(x) for x in k)] = g.sort_values("deploy").reset_index(drop=True)
        self.present = {(k[2], k[3], k[4]) for k in self._rows}
        self._cells = ordered_cells((k[0], k[1]) for k in self._rows)
        if "flag_n_targets" in metrics.columns:
            mx = metrics.groupby(["dataset", "scheme"])["flag_n_targets"].max()
            self._flag = {(str(d), str(s)) for (d, s), v in mx.items() if v > 0}

    def get(self, dataset: str, scheme: str, predictor: str, method: str, score: str = "abs") -> pd.DataFrame | None:
        """Rows of one method in one cell (None if absent)."""
        return self._rows.get((dataset, scheme, predictor, method, score))

    def has(self, predictor: str, method: str, score: str = "abs") -> bool:
        """Whether the method appears in any cell."""
        return (predictor, method, score) in self.present

    def cells(self) -> list[tuple[str, str]]:
        """Dataset x hold-out cells in report order."""
        return list(self._cells)

    def has_flag(self, dataset: str, scheme: str) -> bool:
        """Whether a cell has a flagged target in any deployment."""
        return (dataset, scheme) in self._flag


def ordered_cells(pairs: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Cells ordered sparse networks first, then traffic; hold-outs random, cluster, isolated."""
    def rank(p: tuple[str, str]) -> tuple[int, str, int, str]:
        d, s = p
        return (DATASET_ORDER.index(d) if d in DATASET_ORDER else len(DATASET_ORDER), d,
                SCHEME_ORDER.index(s) if s in SCHEME_ORDER else len(SCHEME_ORDER), s)
    return sorted(set(pairs), key=rank)


@dataclass(frozen=True)
class MainRow:
    """One method of a main table with its summary and verdict."""

    row: Row
    summary: Summary
    verdict: Verdict


class E7Report:
    """Builds the E7 report from the merged outputs of both drivers."""

    def __init__(self, cheap: GroupData, heavy: GroupData) -> None:
        """Merge the two groups' metrics (conflicts raise MergeConflictError).

        Args:
            cheap: Outputs of code/uk_e7.py.
            heavy: Outputs of code/uk_e7_heavy.py.
        """
        self.cheap, self.heavy = cheap, heavy
        self.table = MetricTable(merge_frames([cheap.metrics, heavy.metrics], METRIC_KEY, "metrics.csv (two groups merged)"))
        self.sites = cheap.sites if not cheap.sites.empty else heavy.sites
        dep = cheap.deploy if not cheap.deploy.empty else heavy.deploy
        # one row per deployment (the heavy workers each write their own row: first non-missing value per column)
        self.deploy = dep.groupby(DEPLOY_KEY, sort=False).first().reset_index() if not dep.empty else dep
        self._main: dict[tuple[str, str, str, str], list[MainRow]] = {}

    # ------------------------------------------------------------------ shared pieces

    def main_results(self, dataset: str, scheme: str, base: str, prefix: str) -> list[MainRow]:
        """Summaries and verdicts of the main-table methods of one cell and base (cached)."""
        key = (dataset, scheme, base, prefix)
        if key in self._main:
            return self._main[key]
        rows = [r for r in main_rows(base) if self.table.has(*r)]
        preds = (base, SNAP_PREDICTOR) if base == "krg" else (base,)
        rows += sorted((p, m) for p, m, s in self.table.present
                       if s == "abs" and p in preds and m not in KNOWN_METHODS and not m.startswith("fx_"))
        out = []
        for r in rows:
            df = self.table.get(dataset, scheme, *r)
            s = summarize(df, prefix)
            is_ref = r == (base, "ours_m")
            ratio = (1.0 if s.n else NAN) if is_ref else width_ratio_common(
                df, self.table.get(dataset, scheme, *reference_of(r, base)), prefix)
            out.append(MainRow(r, s, judge(s, ratio, is_ref)))
        self._main[key] = out
        return out

    def _target_sets(self, dataset: str, scheme: str) -> list[tuple[str, str]]:
        sets = [("", "all targets")]
        return sets + [("cal_", "calibratable targets")] if self.table.has_flag(dataset, scheme) else sets

    def render(self, command: str, now: datetime) -> str:
        """The whole report as markdown."""
        parts = [self._inputs(command, now), self._main_section(), self._verdicts(), self._paired(),
                 self._calibratable(), self._variants(), self._heavy_section(), self._geometry(), self._runtime()]
        return "\n".join(line for part in parts for line in part).rstrip() + "\n"

    # ------------------------------------------------------------------ header and section 0

    def _inputs(self, command: str, now: datetime) -> list[str]:
        out = ["# E7 results (generated by the script)", "",
               ("> This file is generated by `code/uk_e7_report.py` from the "
               "CSV outputs of the two drivers; all numbers are computed by "
               "the script; do not edit by hand; to change the convention, "
               "change the script and run it again."), "", f"- Generated: {now:%Y-%m-%d %H:%M:%S}", f"- Command: `{command}`"]
        for g, label in ((self.cheap, "cheap group (`code/uk_e7.py`)"), (self.heavy, "heavy group (`code/uk_e7_heavy.py`)")):
            dirs = ", ".join(f"`{_rel(d)}`" for d in g.dirs) if g.dirs else "not given or no readable output"
            out.append(f"- Input directories, {label}: {dirs}")
            if g.skipped:
                out.append("  - Skipped: " + "; ".join(g.skipped))
        out += ["", "**Convention**", "",
                ("- Each deployment pools the coverage over all valid "
                "(sensor, time) pairs on T; mean across deployments, 95% "
                "CI from the t distribution, written '—' with fewer than 2 "
                "deployments. Deployment P10 is the 10% quantile of the "
                "pooled deployment coverages; '<85%' and '≥90%' are shares "
                "of deployments."),
                "- Location ≥90%: share of target locations whose coverage over time is ≥ 90% in each deployment, then averaged over deployments.",
                ("- Width and interval score: mean over the bounded "
                "pairs of each deployment (width = upper − lower end, "
                "original units; the interval score is Winkler's, α = "
                "0.1), then averaged over deployments; unbounded pairs "
                "count as covering (as Sen does), their share listed "
                "separately."),
                ("- Verdicts (design section 1): nominal coverage = mean pooled "
                "coverage ≥ 89% and 95% CI upper end ≥ 90%; PAC = share of location "
                "≥90% ≥ 88%; width similar = ratio of bounded mean widths "
                "(competitor / Ours-M, computed only on deployments run by both) in "
                "[0.9, 1.1]; methods with a share of unbounded pairs > 5% are "
                "listed separately, width not judged. The two versions of LSCP-JX "
                "take Ours-M on the same 500 test times (`ours_m_jxsub`) as "
                "reference, the others Ours-M of the same predictor (k_u = 100, "
                "abs); the snapshot family (predictor recorded as `gp`, own center) "
                "takes Ours-M of the KRG predictor as reference."),
                ("- Calibratable: n_dom rule (n_dom < 9 flagged as "
                "not calibratable). Verdicts are computed on "
                "calibratable targets, with all targets reported as "
                "well; when a cell has no flagged target the two "
                "are identical and the main table lists one set "
                "only."),
                ("- The main table lists only the main methods with the abs "
                "score; the variants of Ours are in section 5, pool × "
                "calibrator (`fx_*`) and the `*_jxsub` used for the JX "
                "pairing in section 6; the results of the IDW and kNN "
                "predictors are in metrics.csv and not listed in this "
                "report."), ""]
        out += ["## 0. Completion, failures, checks and environment", "", "### 0.1 Deployments actually completed", ""]
        out += self._counts()
        out += ["### 0.2 Failures", ""] + self._failures()
        out += ["### 0.3 Checks", ""] + self._checks()
        out += ["### 0.4 Environment", ""] + self._environment()
        return out

    def _counts(self) -> list[str]:
        def sets(m: pd.DataFrame) -> dict[tuple[str, str], set[int]]:
            if m.empty:
                return {}
            return {(str(d), str(s)): {int(x) for x in g} for (d, s), g in m.groupby(["dataset", "scheme"])["deploy"]}

        def text(ix: set[int]) -> str:
            if not ix:
                return "0"
            lo, hi = min(ix), max(ix)
            if lo == 0 and hi == len(ix) - 1:
                return str(len(ix))
            return f"{len(ix)} (indices {lo}–{hi}{', with gaps' if hi - lo + 1 != len(ix) else ''})"

        cm, hm = self.cheap.metrics, self.heavy.metrics
        cols: list[tuple[str, dict[tuple[str, str], set[int]]]] = []
        if not cm.empty:
            cols += [("cheap group", sets(cm)), ("cheap group Γ without same-class variants", sets(cm[cm["method"] == "ours_m_xmech"]))]
        if not hm.empty and "group" in hm.columns:
            cols += [(f"heavy group {g}", sets(hm[hm["group"] == g])) for g in HEAVY_GROUPS if (hm["group"] == g).any()]
        if not cols:
            return ["Neither group has a readable metrics.csv.", ""]
        cells = ordered_cells(c for _, s in cols for c in s)
        rows = [[DATASET_NAMES.get(d, d), SCHEME_NAMES.get(s, s), *(text(m.get((d, s), set())) for _, m in cols)]
                for d, s in cells]
        return md_table(["dataset", "hold-out", *(c for c, _ in cols)], rows, "ll" + "r" * len(cols))

    def _failures(self) -> list[str]:
        fails = [f for f in (self.cheap.failures, self.heavy.failures) if not f.empty]
        if not fails:
            return ["Neither group has failures.csv: 0 failures.", ""]
        f = pd.concat(fails, ignore_index=True)
        by = Counter(str(g) for g in f["group"])
        out = ["Failures: " + str(len(f)) + " in all: " + ", ".join(f"{g} {k} times" for g, k in by.items()) + ".", ""]
        rows = [[DATASET_NAMES.get(str(r.dataset), r.dataset), SCHEME_NAMES.get(str(r.scheme), r.scheme), r.deploy,
                 r.group, str(getattr(r, "error", ""))[:120].replace("|", "/")] for r in f.head(30).itertuples()]
        return out + md_table(["dataset", "hold-out", "deployment", "group", "error (first 120 characters)"], rows, "lllll")

    def _checks(self) -> list[str]:
        out = []
        dep = self.cheap.deploy
        if dep.empty or "gate1_match" not in dep.columns:
            out.append("- Check against the first round of the threshold test: the cheap group has no deploy.csv or no gate1 column; not checked.")
        else:
            v = _bool_values(dep["gate1_match"])
            n_t, n_f, n_m = int(np.sum(v == 1)), int(np.sum(v == 0)), int(np.sum(np.isnan(v)))
            verdict = "all consistent" if n_f == 0 and n_m == 0 else ("inconsistencies found" if n_f else "some deployments have no threshold-test record")
            out.append("- Check against the first round of the gate tests (|T|, IDW test MAE, IDW coverage of SCP-b identical "
                       f"item by item): **{verdict}**; consistent {n_t} times, inconsistent {n_f} times, no record {n_m} times.")
            bad = dep.loc[v == 0, DEPLOY_KEY].head(20)
            if not bad.empty:
                out.append("  - Inconsistent: " + ", ".join(f"{cell_name(r.dataset, r.scheme)} #{r.deploy}"
                                                    for r in bad.itertuples()))
        h, c = self.heavy.deploy, self.cheap.deploy
        cols = [x for x in ("n_unobserved", "n_observed", "n_test_pairs", "mae_lr", "mae_krg")
                if not h.empty and not c.empty and x in h.columns and x in c.columns]
        if cols:
            j = h[DEPLOY_KEY + cols].merge(c[DEPLOY_KEY + cols].drop_duplicates(DEPLOY_KEY), on=DEPLOY_KEY,
                                           suffixes=("_h", "_c"))
            bad_cols = []
            for x in cols:
                a, b = j[f"{x}_h"].to_numpy(dtype=float), j[f"{x}_c"].to_numpy(dtype=float)
                ok = np.isfinite(a) & np.isfinite(b)
                if not np.allclose(a[ok], b[ok], rtol=1e-9, atol=1e-9):
                    bad_cols.append(x)
            verdict = "all consistent" if not bad_cols else "inconsistent columns: " + ", ".join(bad_cols)
            out.append(f"- Check of the heavy group against the cheap group on the same deployment ({', '.join(cols)}): "
                       f"{len(j)} rows compared (one row per worker of the heavy group), **{verdict}**.")
        return out + [""]

    def _environment(self) -> list[str]:
        out = []
        for g, label in ((self.cheap, "cheap group"), (self.heavy, "heavy group")):
            envs = [c.get("environment", {}) for c in g.configs]
            envs = [e for e in envs if isinstance(e, dict)]
            if not envs:
                continue
            texts = Counter(
                f"Python {e.get('python')}, {e.get('platform')}, numpy {e.get('numpy')}, scipy {e.get('scipy')}, "
                f"scikit-learn {e.get('sklearn')}, pandas {e.get('pandas')}; "
                + ", ".join(f"{k}={v}" for k, v in (e.get("env") or {}).items()) for e in envs)
            out += [f"- {label} ({k} directories): {t}" for t, k in texts.items()]
            hashes: dict[str, set[str]] = {}
            for e in envs:
                for name in ("input_sha256", "clean_npz_sha256"):
                    if isinstance(e.get(name), dict):
                        for f, v in e[name].items():
                            hashes.setdefault(f, set()).add(str(v))
            clash = [f for f, v in hashes.items() if len(v) > 1]
            out.append(f"  - Data file hashes: {len(hashes)} files, " + ("consistent across directories" if not clash else
                                                              "inconsistent: " + ", ".join(clash)))
            codes = {json.dumps(e.get("code_sha256"), sort_keys=True) for e in envs if e.get("code_sha256")}
            if codes:
                out.append(f"  - Code hashes: {'consistent across directories' if len(codes) == 1 else f'{len(codes)} different versions'}")
        out.append(f"- Report generated with: Python {platform.python_version()}, numpy {np.__version__}, pandas "
                   f"{pd.__version__}, scipy {scipy.__version__}")
        return out + [""]

    # ------------------------------------------------------------------ sections 1 and 2

    def _main_section(self) -> list[str]:
        out = ["## 1. Main table", "",
               ("One section per cell, KRG predictor first (the "
               "snapshot family with its own center is included in "
               "this set), then LR; width ratio = bounded mean "
               "width / that of Ours-M (same deployments); verdict "
               "column: nominal coverage, PAC, width (see the "
               "convention at the top)."), ""]
        header = ["method", "deployments", "mean pooled coverage %", "95% CI", "deployment P10 %", "<85% deployments %", "≥90% deployments %",
                  "location ≥90% %", "bounded mean width", "unbounded pairs %", "interval score (bounded)", "width ratio", "verdict"]
        for i, (d, s) in enumerate(self.table.cells(), 1):
            out += [f"### 1.{i} {cell_name(d, s)}", ""]
            if not self.table.has_flag(d, s):
                out += ["This cell has no flagged targets; the calibratable targets are all targets.", ""]
            for base in BASES:
                for prefix, label in self._target_sets(d, s):
                    res = self.main_results(d, s, base, prefix)
                    if not res:
                        continue
                    extra = " (including the snapshot family, own center)" if base == "krg" else ""
                    out += [f"**{BASE_NAMES[base]} predictor{extra} · {label}**", ""]
                    out += md_table(header, [self._main_row(r) for r in res], "l" + "r" * 11 + "l")
        return out

    @staticmethod
    def _main_row(r: MainRow) -> list[str]:
        s, v = r.summary, r.verdict
        if s.n == 0:
            return [method_name(r.row), "not run", *(["—"] * 10), "not run"]
        ratio = "reference" if v.width_class == "reference" else ("—" if not math.isfinite(v.ratio) else f"{v.ratio:.2f}")
        cov = {None: "too few deployments", True: "nominal", False: "under-covered"}[v.nominal]
        pac = {None: "PAC —", True: "PAC", False: "not PAC"}[v.pac]
        width = {"reference": "", "similar": "width similar", "narrower": "narrower", "wider": "wider", "unbounded>5%": "unbounded>5%",
                 "no reference": "no reference"}[v.width_class]
        return [method_name(r.row), str(s.n), _pct(s.cov.mean), _ci_pct(s.cov), _pct(s.cov_p10),
                _pct(s.share_below85), _pct(s.share_ge90), _pct(s.loc90), _num(s.width), _pct(s.share_inf),
                _num(s.is_finite), ratio, ", ".join(x for x in (cov, pac, width) if x)]

    def _verdicts(self) -> list[str]:
        out = ["## 2. Verdicts", "",
               ("Each cell = dataset × hold-out × predictor. Competitors "
               "(main-table methods other than Ours-M and Ours-PAC) are listed "
               "in mutually exclusive classes: case (b) = nominal coverage and "
               "width similar to Ours-M; 'nominal and narrower' = nominal "
               "coverage and more than 10% narrower (stronger than (b)); "
               "'nominal but wider' and 'under-covered' correspond to case "
               "(a); those with unbounded pairs > 5% are listed separately, "
               "width not judged. In parentheses the width ratio or the "
               "coverage %."), ""]
        header = ["cell", "predictor", "Ours-M nominal", "Ours-M PAC", "Ours-PAC PAC", "case (b)", "nominal and narrower",
                  "nominal but wider", "under-covered", "unbounded > 5%", "too few deployments"]
        for k, (prefix, label) in enumerate((("cal_", "calibratable targets (main convention of design section 1)"), ("", "all targets")), 1):
            rows, n_ok, n_cells, b_cells, nar_cells = [], 0, 0, [], []
            for d, s in self.table.cells():
                for base in BASES:
                    res = self.main_results(d, s, base, prefix)
                    if not res:
                        continue
                    row, ours_ok, has_b, has_nar = self._verdict_row(d, s, base, res)
                    rows.append(row)
                    if ours_ok is not None:
                        n_cells += 1
                        n_ok += int(ours_ok)
                    tag = f"{cell_name(d, s)} {BASE_NAMES[base]}"
                    b_cells += [tag] if has_b else []
                    nar_cells += [tag] if has_nar else []
            out += [f"### 2.{k} {label}", ""] + md_table(header, rows, "l" * len(header))
            out += [f"- Ours-M reaches nominal coverage: {n_ok}/{n_cells} cells (cells with Ours-M and ≥ 2 deployments).",
                    f"- Cells with case (b): {', '.join(b_cells) if b_cells else 'none'}.",
                    f"- Cells where a competitor reaches nominal coverage and is more than 10% narrower than Ours-M: {', '.join(nar_cells) if nar_cells else 'none'}.",
                    ""]
        return out

    @staticmethod
    def _verdict_row(d: str, s: str, base: str, res: list[MainRow]) -> tuple[list[str], bool | None, bool, bool]:
        by = {r.row: r for r in res}

        def status(row: Row, pac_only: bool = False) -> str:
            r = by.get(row)
            if r is None or r.summary.n == 0:
                return "not run"
            if pac_only:
                return f"{_yes(r.verdict.pac) if r.verdict.pac is not None else '—'} ({_pct(r.summary.loc90, 0)}%)"
            return f"{_yes(r.verdict.nominal)} ({_pct(r.summary.cov.mean)})"

        groups: dict[str, list[str]] = {c: [] for c in ("b", "narrower", "wider", "under-covered", "unbounded", "too few deployments")}
        for r in res:
            if r.row[1] in OURS_MAIN or r.verdict.category not in groups:
                continue
            v, sm, name = r.verdict, r.summary, method_name(r.row)
            if v.category in ("b", "narrower", "wider"):
                groups[v.category].append(f"{name} ({v.ratio:.2f})")
            elif v.category == "under-covered":
                groups[v.category].append(f"{name} ({_pct(sm.cov.mean)})")
            elif v.category == "unbounded":
                groups[v.category].append(f"{name} (unbounded {_pct(sm.share_inf, 0)}%, coverage {_pct(sm.cov.mean)})")
            else:
                groups[v.category].append(name)
        ours = by.get((base, "ours_m"))
        ours_ok = ours.verdict.nominal if ours is not None and ours.summary.n else None
        row = [cell_name(d, s), BASE_NAMES[base], status((base, "ours_m")), status((base, "ours_m"), True),
               status((base, "ours_pac"), True), *(", ".join(groups[c]) or "—" for c in groups)]
        return row, ours_ok, bool(groups["b"]), bool(groups["narrower"])

    # ------------------------------------------------------------------ section 3

    def _paired(self) -> list[str]:
        out = ["## 3. Paired comparisons", "",
               ("On the same deployment: coverage difference = Ours-M − "
               "competitor (percentage points), width ratio = competitor / "
               "Ours-M (bounded mean width); computed per deployment first, "
               "then mean and t-distribution 95% CI across deployments, using "
               "only deployments run by both. Methods of the heavy group are "
               "paired only on the deployments they were run on; the two "
               "versions of LSCP-JX and SCP-a (JX times) are paired with Ours-M "
               "on the same 500 test times (`ours_m_jxsub`); the snapshot "
               "family is paired with Ours-M of the KRG predictor. Paired "
               "deployments are counted by coverage; the width ratio uses only "
               "deployments where both have bounded intervals, and the CI is "
               "written '—' with fewer than 2."), ""]
        for i, (d, s) in enumerate(self.table.cells(), 1):
            sets = self._target_sets(d, s)
            header = ["competitor", "paired deployments", *(f"{h} ({lab})" for _, lab in sets for h in ("coverage difference (points)", "width ratio"))]
            block = []
            for base in BASES:
                opps = [(base, m) for m in OPPONENTS]
                opps += [(SNAP_PREDICTOR, m) for m in SNAPSHOT_METHODS] if base == "krg" else \
                    [(base, m) for m in (*JX_METHODS, "scp_a_jxsub")]
                rows = []
                for opp in (o for o in opps if self.table.has(*o)):
                    ref = self.table.get(d, s, *reference_of(opp, base))
                    other = self.table.get(d, s, *opp)
                    if other is None:
                        rows.append([method_name(opp), "not run", *(["—"] * 2 * len(sets))])
                        continue
                    stats_ = [pair_stats(ref, other, p) for p, _ in sets]
                    if stats_[0].n == 0:
                        rows.append([method_name(opp), "no common deployments" if ref is not None else "no Ours-M",
                                     *(["—"] * 2 * len(sets))])
                        continue
                    rows.append([method_name(opp), str(stats_[0].n),
                                 *(x for ps in stats_ for x in (_diff(ps.diff.neg()), _ratio(ps.ratio)))])
                if rows:
                    block += [f"**{BASE_NAMES[base]} predictor**", ""] + md_table(header, rows)
            if block:
                out += [f"### 3.{i} {cell_name(d, s)}", ""] + block
        return out

    # ------------------------------------------------------------------ section 4

    def _calibratable(self) -> list[str]:
        out = ["## 4. Calibratable and flagged", "",
               ("Flagged = n_dom < 9 (default rule); two-sided (D_k > τ) "
               "and τ⁺ (one-sided rule of A2) are diagnostics only. "
               "Shares are pooled over targets (flagged targets / "
               "targets, across deployments); the mean over deployments "
               "of the flagged share is given as well."), "", "### 4.1 Share of flagged targets", ""]
        st = self.sites
        if st.empty or "flag" not in st.columns:
            out += ["No sites.csv; not reported.", ""]
        else:
            diag = [c for c in ("flag_two_m", "flag_two_pac", "flag_tauplus_m", "flag_tauplus_pac") if c in st.columns]
            names = {"flag_two_m": "two-sided M %", "flag_two_pac": "two-sided PAC %", "flag_tauplus_m": "τ⁺ M %",
                     "flag_tauplus_pac": "τ⁺ PAC %"}
            dep_share = (self.deploy.groupby(["dataset", "scheme"])["share_flag"].mean()
                         if not self.deploy.empty and "share_flag" in self.deploy.columns else pd.Series(dtype=float))
            rows = []
            for d, s in ordered_cells((str(a), str(b)) for a, b in st[["dataset", "scheme"]].drop_duplicates().to_numpy()):
                g = st[(st["dataset"] == d) & (st["scheme"] == s)]
                rows.append([cell_name(d, s), g["deploy"].nunique(), len(g), _pct(_finite_mean(_bool_values(g["flag"]))),
                             _pct(float(dep_share.get((d, s), NAN))),
                             *(_pct(_finite_mean(_bool_values(g[c]))) for c in diag)])
            out += md_table(["cell", "deployments", "targets", "flagged % (n_dom)", "flagged % (deployment mean)",
                             *(names[c] for c in diag)], rows)
        out += ["### 4.2 Coverage of each method on calibratable and flagged targets", "",
                "Pooled with pair weights: Σ coverage × pairs / Σ pairs (across deployments). Only cells with flagged targets are listed.", ""]
        any_cell = False
        for d, s in self.table.cells():
            if not self.table.has_flag(d, s):
                continue
            any_cell = True
            rows = []
            for base in BASES:
                for r in (x for x in main_rows(base) if self.table.has(*x)):
                    df = self.table.get(d, s, *r)
                    if df is None:
                        continue
                    (c_cov, c_n), (f_cov, f_n) = pooled_coverage(df, "cal_"), pooled_coverage(df, "flag_")
                    rows.append([method_name(r), BASE_NAMES[base], len(df), _pct(c_cov), f"{c_n:,}", _pct(f_cov),
                                 f"{f_n:,}"])
            out += [f"**{cell_name(d, s)}**", ""] + md_table(
                ["method", "predictor", "deployments", "calibratable coverage %", "calibratable pairs", "flagged coverage %", "flagged pairs"], rows, "llrrrrr")
        if not any_cell:
            out += ["No cell has flagged targets.", ""]
        return out

    # ------------------------------------------------------------------ section 5

    def _variants(self) -> list[str]:
        t = self.table
        out = ["## 5. Variants of Ours", "", ("All targets (5.1 also gives the coverage on "
               "calibratable targets). Paired comparisons on the "
               "same deployment: coverage difference = variant − "
               "contrast (percentage points), width ratio = "
               "variant / contrast (bounded mean width), then "
               "mean and t-distribution 95% CI across "
               "deployments."), "",
               "### 5.1 k_u = 50 / 100 / 200 (Ours-M, abs)", ""]
        rows = []
        for d, s in t.cells():
            for base in BASES:
                for k, m in ((50, "ours_m50"), (100, "ours_m"), (200, "ours_m200")):
                    df = t.get(d, s, base, m)
                    if df is None:
                        continue
                    a, c = summarize(df), summarize(df, "cal_")
                    rows.append([cell_name(d, s), BASE_NAMES[base], k, a.n, _pct(a.cov.mean), _ci_pct(a.cov),
                                 _pct(c.cov.mean), _pct(a.loc90), _num(a.width), _num(a.is_finite)])
        out += md_table(["cell", "predictor", "k_u", "deployments", "coverage mean %", "95% CI", "calibratable coverage mean %", "location ≥90% %",
                         "bounded mean width", "interval score (bounded)"], rows, "llrrrrrrrr") if rows else ["Not run.", ""]
        out += ["### 5.2 abs vs norm", "", ("Besides the two versions of Ours, the norm versions of "
                "SCP-a, OmniST groups, ClusterCP and CondConf serve as "
                "contrast (their main version is abs)."), ""]
        rows = []
        for d, s in t.cells():
            for base in BASES:
                for m in ("ours_m", "ours_pac", "scp_a", "omnist", "clustercp", "condconf"):
                    if not t.has(base, m, "norm"):
                        continue
                    ps = pair_stats(t.get(d, s, base, m, "abs"), t.get(d, s, base, m, "norm"))
                    rows.append([cell_name(d, s), BASE_NAMES[base], METHOD_NAMES[m],
                                 *self._pair_cells(ps)] if ps.n else
                                [cell_name(d, s), BASE_NAMES[base], METHOD_NAMES[m], "not run", *(["—"] * 6)])
        out += md_table(["cell", "predictor", "method", "paired deployments", "abs coverage %", "norm coverage %", "abs width", "norm width",
                         "coverage difference norm−abs (points)", "width ratio norm/abs"], rows, "lll" + "r" * 7) if rows else ["Not run.", ""]
        out += ["### 5.3 PAC vs separated PAC", ""]
        rows = []
        for d, s in t.cells():
            for base in BASES:
                a, b = t.get(d, s, base, "ours_pac"), t.get(d, s, base, "ours_pac_sep")
                if a is None or b is None:
                    continue
                ps, sa, sb = pair_stats(a, b), summarize(a), summarize(b)
                rows.append([cell_name(d, s), BASE_NAMES[base], *self._pair_cells(ps)[:5], _pct(sa.loc90),
                             _pct(sb.loc90), *self._pair_cells(ps)[5:]])
        out += md_table(["cell", "predictor", "paired deployments", "PAC coverage %", "separated coverage %", "PAC width", "separated width",
                         "PAC location ≥90% %", "separated location ≥90% %", "coverage difference separated−PAC (points)", "width ratio separated/PAC"], rows,
                        "ll" + "r" * 9) if rows else ["Not run.", ""]
        out += self._m_distribution()
        out += ["### 5.4 Γ without same-class mechanism (xmech) vs full Γ", "", "Paired only on the deployments where the variants were run.", ""]
        rows = []
        for d, s in t.cells():
            for base in BASES:
                for full, x in (("ours_m", "ours_m_xmech"), ("ours_pac", "ours_pac_xmech")):
                    if t.get(d, s, base, x) is None:
                        continue
                    ps = pair_stats(t.get(d, s, base, full), t.get(d, s, base, x))
                    rows.append([cell_name(d, s), BASE_NAMES[base], METHOD_NAMES[full], *self._pair_cells(ps)])
        out += md_table(["cell", "predictor", "method", "paired deployments", "full Γ coverage %", "without same-class coverage %", "full Γ width",
                         "without same-class width", "coverage difference without same-class−full (points)", "width ratio without same-class/full"], rows, "lll" + "r" * 7) \
            if rows else ["Not run.", ""]
        dep = self.cheap.deploy
        if not dep.empty and {"share_flag", "share_flag_xmech"} <= set(dep.columns):
            rows = []
            for d, s in t.cells():
                g = dep[(dep["dataset"] == d) & (dep["scheme"] == s) & dep["share_flag_xmech"].notna()]
                if not g.empty:
                    rows.append([cell_name(d, s), len(g), _pct(_finite_mean(g["share_flag"])),
                                 _pct(_finite_mean(g["share_flag_xmech"]))])
            if rows:
                out += ["Flagged share (deployment mean) under the two Γ:", ""]
                out += md_table(["cell", "variant deployments", "flagged % (full Γ)", "flagged % (without same-class)"], rows)
        return out

    @staticmethod
    def _pair_cells(ps: PairStats) -> list[str]:
        return [str(ps.n), _pct(ps.base_cov), _pct(ps.other_cov), _num(ps.base_width), _num(ps.other_width),
                _diff(ps.diff), _ratio(ps.ratio)]

    def _m_distribution(self) -> list[str]:
        st = self.sites
        if st.empty or not {"m", "m_sep"} <= set(st.columns):
            return ["No records of m and of m after separation (sites.csv of the cheap group).", ""]
        rows = []
        dsep = (self.deploy.groupby(["dataset", "scheme"])["d_sep_km"].median()
                if "d_sep_km" in self.deploy.columns else pd.Series(dtype=float))
        for d, s in self.table.cells():
            g = st[(st["dataset"] == d) & (st["scheme"] == s)]
            if g.empty:
                continue
            m, ms = g["m"].to_numpy(dtype=float), g["m_sep"].to_numpy(dtype=float)
            rows.append([cell_name(d, s), len(g), _num(float(np.nanmedian(m)), 0), _num(float(np.nanquantile(m, .1)), 0),
                         _pct(float(np.nanmean(m < 9))), _num(float(np.nanmedian(ms)), 0),
                         _num(float(np.nanquantile(ms, .1)), 0), _num(float(np.nanquantile(ms, .9)), 0),
                         _pct(float(np.nanmean(ms < 9))), _num(float(dsep.get((d, s), NAN)))])
        return ["Number m of pseudo-units used by PAC and m after separation (pooled over targets):", ""] + md_table(
            ["cell", "targets", "m median", "m P10", "m<9 %", "m after separation median", "m after separation P10", "m after separation P90",
             "m after separation <9 %", "separation distance d (km)"], rows)

    # ------------------------------------------------------------------ section 6

    def _heavy_section(self) -> list[str]:
        t = self.table
        out = ["## 6. Heavy group", "", "### 6.1 Snapshot family (own center, predictor recorded as gp)", "",
               "Coverage counts unbounded intervals as covering; 'bounded-part coverage' is computed only on bounded pairs (as Sen reports it). The Ours-M columns are the values of the KRG predictor on the same deployments.",
               ""]
        rows = []
        for d, s in t.cells():
            for m in SNAPSHOT_METHODS:
                df = t.get(d, s, SNAP_PREDICTOR, m)
                if df is None:
                    continue
                a = summarize(df)
                ref = summarize(t.get(d, s, "krg", "ours_m"), deploys=a.deploys)
                rows.append([cell_name(d, s), METHOD_NAMES[m], a.n, _pct(a.cov.mean), _ci_pct(a.cov),
                             _pct(a.share_inf), _pct(a.cov_finite), _num(a.width), _num(a.is_finite), _pct(a.loc90),
                             _pct(ref.cov.mean), _num(ref.width)])
        out += md_table(["cell", "method", "deployments", "coverage % (unbounded counts as covering)", "95% CI", "unbounded pairs %", "bounded-part coverage %",
                         "bounded mean width", "interval score (bounded)", "location ≥90% %", "Ours-M coverage on the same deployments %", "Ours-M width on the same deployments"],
                        rows, "ll" + "r" * 10) if rows else ["Not run.", ""]
        out += ["### 6.2 Three variants of CondConf", "", "The Ours-M columns are the values of Ours-M with the same predictor and score on the same deployments.", ""]
        variants = sorted({(p, sc) for p, m, sc in t.present if m == "condconf"},
                          key=lambda x: ({"lr": 0, "krg": 1}.get(x[0], 2), x[1] != "abs", x))
        rows = []
        for d, s in t.cells():
            for p, sc in variants:
                df = t.get(d, s, p, "condconf", sc)
                if df is None:
                    continue
                a = summarize(df)
                ref = summarize(t.get(d, s, p, "ours_m", sc), deploys=a.deploys)
                rows.append([cell_name(d, s), f"{BASE_NAMES.get(p, p)} · {sc}", a.n, _pct(a.cov.mean), _ci_pct(a.cov),
                             _pct(a.loc90), _num(a.width), _num(a.is_finite), _pct(ref.cov.mean), _num(ref.width)])
        out += md_table(["cell", "predictor · score", "deployments", "coverage %", "95% CI", "location ≥90% %", "bounded mean width",
                         "interval score (bounded)", "Ours-M coverage on the same deployments %", "Ours-M width on the same deployments"], rows, "ll" + "r" * 8) \
            if rows else ["Not run.", ""]
        out += ["### 6.3 LSCP-JX and its distance version, and SCP-a, Ours-M on the same 500 times (LR, abs)", ""]
        rows = []
        for d, s in t.cells():
            for m in (*JX_METHODS, *JX_SUB):
                df = t.get(d, s, "lr", m)
                if df is None:
                    continue
                a = summarize(df)
                rows.append([cell_name(d, s), METHOD_NAMES[m], a.n, _pct(a.cov.mean), _ci_pct(a.cov), _pct(a.loc90),
                             _num(a.width), _pct(a.share_inf), _num(a.is_finite)])
        out += md_table(["cell", "method", "deployments", "coverage %", "95% CI", "location ≥90% %", "bounded mean width", "unbounded pairs %",
                         "interval score (bounded)"], rows, "ll" + "r" * 7) if rows else ["Not run.", ""]
        out += ["### 6.4 Pool × calibrator (LR, abs)", "",
                ("Rows are calibrators, columns residual pools (a = the "
                "per-time random masking pool of SCP-a, Γ = the static "
                "pseudo-deployment pool of Ours); each cell holds coverage % "
                "/ bounded mean width, marked 'nominal' when nominal coverage "
                "is reached."), ""]
        any_fx = False
        for d, s in t.cells():
            if not any(t.get(d, s, "lr", f"fx_{c}_{p}") is not None for c in FX_CALIBRATORS for p in FX_POOLS):
                continue
            any_fx = True
            for prefix, label in self._target_sets(d, s):
                rows, n_dep = [], set()
                for c in FX_CALIBRATORS:
                    cells_ = []
                    for p in FX_POOLS:
                        sm = summarize(t.get(d, s, "lr", f"fx_{c}_{p}"), prefix)
                        n_dep.add(sm.n)
                        mark = " (nominal)" if judge(sm, NAN).nominal else ""
                        cells_.append("not run" if sm.n == 0 else f"{_pct(sm.cov.mean)} / {_num(sm.width)}{mark}")
                    rows.append([FX_NAMES[c], *cells_])
                n_txt = ", ".join(str(n) for n in sorted(n_dep))
                out += [f"**{cell_name(d, s)} · {label}** (deployments {n_txt})", ""]
                out += md_table(["calibrator", "a pool", "Γ pool"], rows)
        if not any_fx:
            out += ["Not run.", ""]
        return out

    # ------------------------------------------------------------------ sections 7 and 8

    def _geometry(self) -> list[str]:
        out = ["## 7. Geometry", "",
               ("Deployment-level quantities (number of targets \\|T\\|, number of "
               "observed sensors \\|O\\|, m\\*, variogram parameters) are medians "
               "over deployments; n_dom, m, m after separation, a0 are medians "
               "over targets (pooled across deployments)."), ""]
        dep, st = self.deploy, self.sites
        if dep.empty:
            return out + ["No deploy.csv; not reported.", ""]

        def med(g: pd.DataFrame, c: str, digits: int = 1) -> str:
            return _num(float(np.nanmedian(g[c].to_numpy(dtype=float))), digits) if c in g.columns and \
                g[c].notna().any() else "—"

        rows, vrows = [], []
        for d, s in ordered_cells((str(a), str(b)) for a, b in dep[["dataset", "scheme"]].drop_duplicates().to_numpy()):
            g = dep[(dep["dataset"] == d) & (dep["scheme"] == s)]
            sg = st[(st["dataset"] == d) & (st["scheme"] == s)] if not st.empty else st
            n_t = g["n_unobserved"].to_numpy(dtype=float)
            flag = _pct(_finite_mean(_bool_values(sg["flag"]))) if "flag" in sg.columns else "—"
            rows.append([cell_name(d, s), len(g), f"{np.median(n_t):.0f} ({n_t.min():.0f}–{n_t.max():.0f})",
                         med(g, "n_observed", 0), med(sg, "n_dom", 0), flag, med(g, "block_m_star", 0),
                         med(sg, "m", 0), med(sg, "m_sep", 0), med(sg, "a0_m", 3), med(sg, "a0_pac", 3)])
            vrows.append([cell_name(d, s), *(med(g, c, 1) for c in ("sigma2", "phi_km", "tau2", "sigma2_global",
                                                                     "phi_km_global", "tau2_global"))])
        out += md_table(["cell", "deployments", "\\|T\\| median (range)", "\\|O\\| median", "n_dom median", "flagged %",
                         "deployment-level m\\* median",
                         "m median", "m after separation median", "a0 (M) median", "a0 (PAC) median"], rows)
        out += ["Median over deployments of the variogram (exponential plus nugget; local for KRG, global for GSCP, sLSCP, SW global):", ""]
        out += md_table(["cell", "local σ²", "local φ (km)", "local τ²", "global σ²", "global φ (km)", "global τ²"],
                        vrows)
        return out

    def _runtime(self) -> list[str]:
        out = ["## 8. Run time", "", ("### 8.1 Median seconds per deployment of "
               "each method (`sec_method`, calibration "
               "plus intervals, without predictor "
               "training; all predictors and hold-outs "
               "pooled)"), ""]
        frames = [f for f in (self.cheap.metrics, self.heavy.metrics) if not f.empty and "sec_method" in f.columns]
        if not frames:
            return out + ["No sec_method; not reported.", ""]
        m = pd.concat(frames, ignore_index=True)
        datasets = [d for d in DATASET_ORDER if d in set(m["dataset"])] + sorted(set(m["dataset"]) - set(DATASET_ORDER))
        order = [*OURS_MAIN, *OURS_VARIANTS, *OPPONENTS, *JX_METHODS, *JX_SUB, *SNAPSHOT_METHODS]
        med = m.groupby(["method", "score", "dataset"])["sec_method"].median()
        keys = sorted({(str(a), str(b)) for a, b in m[["method", "score"]].drop_duplicates().to_numpy()},
                      key=lambda k: (order.index(k[0]) if k[0] in order else len(order), k))
        rows = [[f"`{k[0]}`", k[1], *(_num(float(med.get((k[0], k[1], d), NAN)), 3) for d in datasets)] for k in keys]
        out += md_table(["method", "score", *(DATASET_NAMES.get(d, d) for d in datasets)], rows, "ll" + "r" * len(datasets))
        for g, label in ((self.cheap.deploy, "cheap group"), (self.heavy.deploy, "heavy group")):
            cols = [c for c in g.columns if c.startswith("sec_")] if not g.empty else []
            if not cols:
                continue
            if label == "cheap group":
                cols = [f"sec_{x}" for x in CHEAP_STEPS if f"sec_{x}" in cols] + \
                       [c for c in cols if c not in {f"sec_{x}" for x in CHEAP_STEPS}]
            med_d = g.groupby("dataset")[cols].median()
            ds = [d for d in datasets if d in med_d.index]
            rows = [[f"`{c}`", *(_num(float(med_d.loc[d, c]), 2) for d in ds)] for c in cols]
            note = " (one row per deployment)" if label == "cheap group" else " (one row per worker and deployment; medians only over the rows that ran the step)"
            out += [f"### 8.{2 if label == 'cheap group' else 3} {label}: median seconds per step{note}", ""]
            out += md_table(["step", *(DATASET_NAMES.get(d, d) for d in ds)], rows)
        return out


def build_report(cheap_paths: Sequence[Path], heavy_paths: Sequence[Path], command: str = "",
                 now: datetime | None = None) -> str:
    """Read both groups and render the report.

    Args:
        cheap_paths: Output directories (or parents) of code/uk_e7.py.
        heavy_paths: Output directories (or parents) of code/uk_e7_heavy.py.
        command: Command line shown in the report.
        now: Generation time shown in the report (default: now).

    Returns:
        The report as markdown.

    Raises:
        MergeConflictError: If duplicated keys disagree.
    """
    cheap = read_group("cheap", cheap_paths) if cheap_paths else GroupData("cheap")
    heavy = read_group("heavy", heavy_paths) if heavy_paths else GroupData("heavy")
    logger.info("cheap: %d dirs, %d metric rows; heavy: %d dirs, %d metric rows", len(cheap.dirs), len(cheap.metrics),
                len(heavy.dirs), len(heavy.metrics))
    return E7Report(cheap, heavy).render(command, now or datetime.now())


def main(argv: list[str] | None = None) -> None:
    """Command line: --cheap DIR..., --heavy DIR..., --out FILE."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cheap", nargs="*", type=Path, default=[], help="output dirs of uk_e7.py or their parents")
    parser.add_argument("--heavy", nargs="*", type=Path, default=[],
                        help="output dirs of uk_e7_heavy.py or their parents")
    parser.add_argument("--out", type=Path, required=True, help="markdown file to write")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.cheap and not args.heavy:
        parser.error("give --cheap and/or --heavy")
    command = shlex.join([".venv/bin/python", "-I", "code/uk_e7_report.py", *(argv if argv is not None else sys.argv[1:])])
    text = build_report(args.cheap, args.heavy, command=command)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    logger.info("wrote %s (%d lines)", args.out, text.count("\n"))


if __name__ == "__main__":
    main()
