"""E11 frozen variants against the E7 / E6 opponents: one report from the existing CSV files (no experiment is run).

Inputs (read only):
* --e11: E11 run directories or their parents (targets.csv, deploy.csv, config.json of code/e11_dev.py run); the
  per-deployment numbers come from code/e11_dev.per_deploy_metrics, so every definition is that of the "Conventions" of
  evidence/E11_dev.md (pooled coverage weighted by valid pairs; location share = targets with a valid pair and time
  coverage >= 90%; width = pair-weighted mean 2w over the bounded targets; interval score over the bounded targets).
* --e7: cheap-group directories of code/uk_e7.py (E7 and E6; metrics.csv), read with uk_e7_report.read_group.
* --heavy: expensive-group directories of code/uk_e7_heavy.py (metrics.csv, column n_test_times_used).

Per-deployment columns of every method (E7 metrics.csv -> E11 name): cov -> cov, share_loc90 -> loc_all,
width_finite -> width, share_pairs_inf -> inf_pairs, is_finite -> is. For E11, inf_pairs = share of the valid pairs
that belong to an unbounded target (width = inf), which is share_pairs_inf of E7 when unboundedness is per target
(every cheap method, g and pac: the half-width of a target is one number in score units). Table 0 checks g against
ours_m and pac against ours_pac on every common deployment.

Split (deployment numbers per dataset, the ranges of cloud/make_jobs.py DEV_RANGES and FULL_RANGES, applied to every
input): dev, report, all.

Tables: 0 check; 1 every dataset x hold-out x base x method; 2 per cell the best opponent by interval score
(nominal ones and all) and the paired ratio t_gbm / opponent; counts on the environment networks (cluster,
isolated); 3 location level (pac_n, pac, every opponent). Method names are the code names.

Run (from the project root):
    .venv/bin/python -I code/e11_vs_opponents.py \
    --e11 runs/e11_dev --e7 runs/e7_20261109_201509 runs/e6_20261110 --heavy runs/e7_heavy_20261109_210841 \
    --split dev --out evidence/E11_dev_vs_opponents.md
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e10_local as e10
import e11_dev as e11
import uk_e7_report as er
from make_jobs import DEV_RANGES, FULL_RANGES

__all__ = [
    "CHEAP_OPPONENTS",
    "HEAVY_OPPONENTS",
    "OURS_SHOW",
    "Method",
    "e11_frame",
    "in_split",
    "main",
    "opponent_frame",
    "paired_ratio",
    "write_report",
]

logger = logging.getLogger(__name__)

FROZEN_M = "t_gbm"
FROZEN_PAC = "pac_n"
OURS_SHOW = ("g", "n_match", FROZEN_M, "pac", FROZEN_PAC)
CHEAP_OPPONENTS = ("scp_a", "scp_b", "scp_c", "geocp_alg1", "geocp_atom", "omnist", "clustercp", "cpmda_radius")
HEAVY_OPPONENTS = ("condconf", "lscp_jx", "lscp_jx_dist", "sw_snap_local", "sw_snap_global", "sw_pool_local",
                   "gscp_snap_global", "slscp_snap_global", "naive_snap")
HEAVY_REFERENCE = ("ours_m_jxsub", "scp_a_jxsub")  # Ours-M and SCP-a on the 500 LSCP-JX times: shown, not opponents
FX_PREFIX = "fx_"  # pool x calibrator crossover (E7 design 4.2): shown, not opponents
SNAP_PREDICTOR = er.SNAP_PREDICTOR  # "gp": own kriging centre, shown under both bases
BASES = e11.BASES
SCHEMES = e11.SCHEMES
DATASETS = e11.DATASETS
ENV_DATASETS = e11.ENV_DATASETS
SELECT_SCHEMES = e11.SELECT_SCHEMES
INF_SHARE_MAX = er.INF_SHARE_MAX  # E7: methods above 5% unbounded pairs are not judged on width
REL_TOL = 1e-6
CHECK_PAIRS = (("g", "ours_m"), ("pac", "ours_pac"))
SPLITS = ("dev", "report", "all")
COLUMNS = ["dataset", "scheme", "base", "source", "method", "score", "predictor", "deploy", "cov", "loc_all", "width",
           "inf_pairs", "is", "is_mean", "n_pairs", "n_times"]
NAN = float("nan")


# ----------------------------------------------------------------------------- split


def in_split(dataset: pd.Series, deploy: pd.Series, split: str) -> np.ndarray:
    """Rows of the split (dev: DEV_RANGES of cloud/make_jobs.py; report: FULL_RANGES; all: every row).

    Args:
        dataset: Dataset names.
        deploy: Deployment numbers.
        split: "dev", "report" or "all".

    Returns:
        Boolean mask; a dataset without a range is outside dev and report (logged).

    Raises:
        ValueError: For an unknown split.
    """
    if split == "all":
        return np.ones(len(dataset), dtype=bool)
    if split not in ("dev", "report"):
        raise ValueError(f"unknown split {split!r}")
    ranges = DEV_RANGES if split == "dev" else FULL_RANGES
    names, deps = dataset.astype(str).to_numpy(), deploy.astype(np.int64).to_numpy()
    out = np.zeros(len(names), dtype=bool)
    for name in np.unique(names):
        sel = names == name
        if name not in ranges:
            logger.warning("dataset %s has no %s range; its rows are left out", name, split)
            continue
        a, b = ranges[name]
        out[sel] = (deps[sel] >= a) & (deps[sel] < b)
    return out


# ----------------------------------------------------------------------------- per-deployment frames


def e11_frame(t: pd.DataFrame, variants: Sequence[str] = OURS_SHOW) -> pd.DataFrame:
    """Per-deployment rows of the E11 variants in the common layout.

    Args:
        t: targets.csv rows of code/e11_dev.py.
        variants: Variants to keep.

    Returns:
        COLUMNS rows (source "e11", predictor = base, score "abs", n_times NaN = every test time); cov, loc_all,
        width, is from e11_dev.per_deploy_metrics, inf_pairs = pair share of the unbounded targets, n_pairs = sum of
        the valid pairs.
    """
    t = t[t["variant"].isin(list(variants))]
    if t.empty:
        return pd.DataFrame(columns=COLUMNS)
    pdm = e11.per_deploy_metrics(t)
    n = t["n_pairs"].to_numpy(dtype=np.float64)
    unb = np.where(n > 0, ~np.isfinite(t["width"].to_numpy(dtype=np.float64)), False)
    aux = t.assign(_n=np.where(n > 0, n, 0.0), _ninf=np.where(unb, n, 0.0)).groupby(
        ["dataset", "scheme", "base", "variant", "deploy"], sort=False)[["_n", "_ninf"]].sum().reset_index()
    aux["inf_pairs"] = np.where(aux["_n"] > 0, aux["_ninf"] / aux["_n"].where(aux["_n"] > 0, 1.0), NAN)
    aux["n_pairs"] = aux["_n"]
    pdm = pdm.merge(aux[["dataset", "scheme", "base", "variant", "deploy", "inf_pairs", "n_pairs"]],
                    on=["dataset", "scheme", "base", "variant", "deploy"], how="left")
    out = pd.DataFrame({
        "dataset": pdm["dataset"].astype(str), "scheme": pdm["scheme"].astype(str), "base": pdm["base"].astype(str),
        "source": "e11", "method": pdm["variant"].astype(str), "score": "abs", "predictor": pdm["base"].astype(str),
        "deploy": pdm["deploy"].astype(np.int64), "cov": pdm["cov"], "loc_all": pdm["loc_all"],
        "width": pdm["width"], "inf_pairs": pdm["inf_pairs"], "is": pdm["is"], "is_mean": NAN,
        "n_pairs": pdm["n_pairs"], "n_times": NAN})
    return out[COLUMNS]


def opponent_frame(metrics: pd.DataFrame, source: str) -> pd.DataFrame:
    """Per-deployment rows of E7 / E6 / heavy metrics.csv in the common layout.

    Args:
        metrics: metrics.csv rows (all targets: the columns without the cal_ / flag_ prefix).
        source: "e7" (cheap group) or "heavy".

    Returns:
        COLUMNS rows for the predictors lr, krg and gp; a gp row (own centre) is repeated under both bases.
    """
    m = metrics[metrics["predictor"].isin([*BASES, SNAP_PREDICTOR])]
    if m.empty:
        return pd.DataFrame(columns=COLUMNS)
    times = m["n_test_times_used"] if "n_test_times_used" in m.columns else pd.Series(NAN, index=m.index)
    base = pd.DataFrame({
        "dataset": m["dataset"].astype(str), "scheme": m["scheme"].astype(str), "source": source,
        "method": m["method"].astype(str), "score": m["score"].astype(str), "predictor": m["predictor"].astype(str),
        "deploy": m["deploy"].astype(np.int64), "cov": m["cov"].astype(float),
        "loc_all": m["share_loc90"].astype(float), "width": m["width_finite"].astype(float),
        "inf_pairs": m["share_pairs_inf"].astype(float), "is": m["is_finite"].astype(float),
        "is_mean": m["is_mean"].astype(float), "n_pairs": m["n_test_pairs"].astype(float), "n_times": times.astype(float)})
    own = base[base["predictor"] != SNAP_PREDICTOR].assign(base=lambda d: d["predictor"])
    snap = base[base["predictor"] == SNAP_PREDICTOR]
    parts = [own, *(snap.assign(base=b) for b in BASES)]
    return pd.concat(parts, ignore_index=True)[COLUMNS]


@dataclass(frozen=True)
class Method:
    """One method row of a table: source, code name, score, predictor."""

    source: str
    method: str
    score: str
    predictor: str

    @property
    def kind(self) -> str:
        """ours, cheap, heavy (opponents), ref (jxsub), fx (pool x calibrator)."""
        if self.source == "e11":
            return "ours"
        if self.source == "e7":
            return "cheap" if self.method in CHEAP_OPPONENTS else "other"
        if self.method in HEAVY_OPPONENTS:
            return "heavy"
        if self.method in HEAVY_REFERENCE:
            return "ref"
        return "fx" if self.method.startswith(FX_PREFIX) else "other"

    @property
    def is_opponent(self) -> bool:
        """An opponent of table 2 (cheap opponents and the heavy opponents; not fx, not the jxsub rows)."""
        return self.kind in ("cheap", "heavy")

    def label(self) -> str:
        """Code name with the score (and the own-centre predictor)."""
        s = f"`{self.method}` · {self.score}"
        return s + " (gp with its own center)" if self.predictor == SNAP_PREDICTOR else s


def _method_order(methods: Sequence[Method]) -> list[Method]:
    """Ours first (OURS_SHOW order), then the cheap opponents, heavy opponents, jxsub rows, fx rows."""
    rank = {"ours": 0, "cheap": 1, "heavy": 2, "ref": 3, "fx": 4, "other": 5}

    def key(m: Method) -> tuple[object, ...]:
        if m.kind == "ours":
            pos = OURS_SHOW.index(m.method) if m.method in OURS_SHOW else 99
        elif m.kind == "cheap":
            pos = CHEAP_OPPONENTS.index(m.method)
        elif m.kind == "heavy":
            pos = HEAVY_OPPONENTS.index(m.method)
        else:
            pos = 0
        return rank[m.kind], pos, m.method, m.score, m.predictor

    return sorted(set(methods), key=key)


def methods_of(frame: pd.DataFrame) -> list[Method]:
    """Distinct methods of a frame, in display order."""
    if frame.empty:
        return []
    u = frame[["source", "method", "score", "predictor"]].drop_duplicates()
    return _method_order([Method(*map(str, r)) for r in u.itertuples(index=False)])


def rows_of(frame: pd.DataFrame, m: Method) -> pd.DataFrame:
    """Per-deployment rows of one method (sorted by deployment)."""
    sel = ((frame["source"] == m.source) & (frame["method"] == m.method) & (frame["score"] == m.score)
           & (frame["predictor"] == m.predictor))
    return frame[sel].sort_values("deploy")


# ----------------------------------------------------------------------------- statistics


def paired_ratio(a: pd.DataFrame, b: pd.DataFrame, col: str = "is") -> list[float]:
    """Per-deployment ratio a / b of col on the common deployments (as e11_dev._paired with kind "ratio").

    Args:
        a: Per-deployment rows of the numerator method (column deploy).
        b: Per-deployment rows of the denominator method.
        col: Column.

    Returns:
        One value per common deployment in deployment order; NaN where b is not finite and positive (t_interval drops
        it).
    """
    x = a.drop_duplicates("deploy").set_index("deploy")[col]
    y = b.drop_duplicates("deploy").set_index("deploy")[col]
    out: list[float] = []
    for d in sorted(x.index.intersection(y.index)):
        u, v = float(x[d]), float(y[d])
        out.append(u / v if v > 0 and math.isfinite(v) else NAN)
    return out


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, col: str) -> list[float]:
    """Per-deployment difference a - b of col on the common deployments."""
    x = a.drop_duplicates("deploy").set_index("deploy")[col]
    y = b.drop_duplicates("deploy").set_index("deploy")[col]
    return [float(x[d]) - float(y[d]) for d in sorted(x.index.intersection(y.index))]


@dataclass(frozen=True)
class MethodSummary:
    """Across-deployment numbers of one method in one cell."""

    method: Method
    n: int
    cov: er.Interval
    nominal: bool
    below85: float
    loc: float
    width: float
    inf: float
    isc: float
    ratio: er.Interval
    other_times: bool
    n_times: float
    missing: int
    excluded: int = 0

    @property
    def judged(self) -> bool:
        """Takes part in the interval-score comparison (a finite score, unbounded pairs <= 5%)."""
        return self.n >= 1 and math.isfinite(self.isc) and not self.inf > INF_SHARE_MAX


def summarize_method(rows: pd.DataFrame, m: Method, ref: pd.DataFrame, n_test: dict[tuple[str, str, int], float],
                     excluded: frozenset[int] = frozenset()) -> MethodSummary:
    """Summary of one method in one cell.

    Args:
        rows: Per-deployment rows of the method (one cell).
        m: The method.
        ref: Per-deployment rows of t_gbm in the same cell (paired ratio, missing deployments).
        n_test: Test times of every deployment (dataset, scheme, deploy) of the cheap group.
        excluded: Deployments whose target set differs between E11 and the opponent runs; left out of the paired
            ratio of every non-E11 method (their unpaired numbers keep them).

    Returns:
        The summary; coverage over the deployments with a finite coverage.
    """
    covs = rows["cov"].to_numpy(dtype=np.float64)
    fin = covs[np.isfinite(covs)]
    nominal, iv = e11._nominal(fin)
    other = False
    nt = NAN
    if rows["n_times"].notna().any():
        nt = float(rows["n_times"].median())
        full = np.array([n_test.get((str(a), str(b), int(c)), NAN) for a, b, c in
                         zip(rows["dataset"], rows["scheme"], rows["deploy"], strict=True)], dtype=np.float64)
        used = rows["n_times"].to_numpy(dtype=np.float64)
        other = bool(np.any(np.isfinite(full) & np.isfinite(used) & (used < full)))
    missing = len(set(ref["deploy"].astype(int)) - set(rows["deploy"].astype(int))) if len(ref) else 0
    n_excl = 0
    if m.source != "e11" and excluded and len(ref):
        common = set(ref["deploy"].astype(int)) & set(rows["deploy"].astype(int))
        n_excl = len(common & set(excluded))
        ref = ref[~ref["deploy"].astype(int).isin(list(excluded))]
    return MethodSummary(
        method=m, n=int(fin.size), cov=iv, nominal=nominal,
        below85=float(np.mean(fin < e11.LOW_DEPLOY)) if fin.size else NAN,
        loc=e10._mean(rows["loc_all"]), width=e10._mean(rows["width"]), inf=e10._mean(rows["inf_pairs"]),
        isc=e10._mean(rows["is"]), ratio=er.t_interval(paired_ratio(ref, rows)) if len(ref) else er.t_interval([]),
        other_times=other, n_times=nt, missing=missing, excluded=n_excl)


def _cells(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(dataset, scheme, base) present in the frame, in display order."""
    out = []
    for name in e10._order(frame["dataset"].astype(str).tolist(), DATASETS):
        sub = frame[frame["dataset"] == name]
        for scheme in e10._order(sub["scheme"].astype(str).tolist(), SCHEMES):
            for base in e10._order(sub[sub["scheme"] == scheme]["base"].astype(str).tolist(), BASES):
                out.append((name, scheme, base))
    return out


def _cell_frame(frame: pd.DataFrame, name: str, scheme: str, base: str) -> pd.DataFrame:
    """Rows of one cell."""
    return frame[(frame["dataset"] == name) & (frame["scheme"] == scheme) & (frame["base"] == base)]


def cell_summaries(cell: pd.DataFrame, n_test: dict[tuple[str, str, int], float],
                   excluded: frozenset[int] = frozenset()) -> list[MethodSummary]:
    """Summaries of every method present in one cell, in display order (excluded: see summarize_method)."""
    ref = cell[(cell["source"] == "e11") & (cell["method"] == FROZEN_M)]
    return [summarize_method(rows_of(cell, m), m, ref, n_test, excluded) for m in methods_of(cell)]


def target_set_check(t: pd.DataFrame, sites: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Compare the target set of every E11 deployment with the sites.csv rows of the opponent runs.

    Args:
        t: targets.csv rows of E11.
        sites: sites.csv frames (columns dataset, scheme, deploy, sensor) of the cheap and the heavy group.

    Returns:
        One row per E11 deployment found in at least one sites frame: dataset, scheme, deploy, same (the sensor sets
        agree with every frame that has the deployment), e11_only, other_only (counts over the frames, summed).
    """
    key = ["dataset", "scheme", "deploy"]
    mine = {k: frozenset(g["sensor"].astype(int)) for k, g in
            t[[*key, "sensor"]].drop_duplicates().groupby(key, sort=False)}
    mine = {(str(a), str(b), int(c)): v for (a, b, c), v in mine.items()}
    res: dict[tuple[str, str, int], list[int]] = {}
    for sf in sites:
        if sf is None or sf.empty or not set(key + ["sensor"]) <= set(sf.columns):
            continue
        for (a, b, c), g in sf[[*key, "sensor"]].drop_duplicates().groupby(key, sort=False):
            k = (str(a), str(b), int(c))
            if k not in mine:
                continue
            other = frozenset(g["sensor"].astype(int))
            r = res.setdefault(k, [1, 0, 0])
            r[0] &= int(other == mine[k])
            r[1] += len(mine[k] - other)
            r[2] += len(other - mine[k])
    return pd.DataFrame([[*k, bool(v[0]), v[1], v[2]] for k, v in res.items()],
                        columns=[*key, "same", "e11_only", "other_only"])


# ----------------------------------------------------------------------------- formatting


def _ratio_text(s: MethodSummary) -> str:
    """Paired ratio t_gbm / method, mean [95% CI] (n), with the note on the test times."""
    if s.method.source == "e11" and s.method.method == FROZEN_M:
        return "1 (itself)"
    txt = e10._mean_ci(s.ratio, 1.0, 3)
    if s.ratio.n or s.excluded:
        txt += f" ({s.ratio.n}" + (f", excluded {s.excluded}" if s.excluded else "") + ")"
    return txt + ", different times" if s.other_times and s.ratio.n else txt


def _nominal_text(s: MethodSummary) -> str:
    """yes / no / too few deployments."""
    return "yes" if s.nominal else ("too few deployments" if s.cov.n < 2 else "no")


def _note(s: MethodSummary) -> str:
    """Source and test-time note of a row."""
    k = s.method.kind
    if k == "ours":
        return "E11"
    times = f"{s.n_times:.0f} test times" if s.other_times else "test times as in the cheap group"
    if k == "cheap":
        return "E7/E6 cheap group"
    if k == "heavy":
        return f"heavy group, {times}"
    if k == "ref":
        return f"heavy-group reference (not a competitor), {times}"
    if k == "fx":
        return f"heavy-group pool × calibrator contrast (not a competitor), {times}"
    return s.method.source


def _verdict(iv: er.Interval) -> str:
    """Reading of a ratio t_gbm / opponent: CI upper < 1, lower > 1, else not significant."""
    if iv.n < 2 or not np.isfinite(iv.lo):
        return "too few deployments"
    if iv.hi < 1.0:
        return "t_gbm smaller (significant)"
    if iv.lo > 1.0:
        return "t_gbm larger (significant)"
    return "not significant"


# ----------------------------------------------------------------------------- table 0: checks


def _rel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b| / |b| (0 where both are equal, inf where only b is 0, NaN where either is NaN)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a == b, 0.0, np.abs(a - b) / np.abs(b))


def check_rows(ours: pd.DataFrame, e7: pd.DataFrame, excluded: frozenset[tuple[str, str, int]] = frozenset()
               ) -> list[list[object]]:
    """Table 0.1: size of the difference of g against ours_m (abs) and pac against ours_pac (abs).

    Args:
        ours: e11_frame rows (g and pac).
        e7: opponent_frame rows of the cheap group (ours_m and ours_pac).
        excluded: Deployments (dataset, scheme, deploy) whose target sets differ; left out of the numbers.

    Returns:
        Rows: cell, base, variant, E7 method, common deployments, of them left out (target set differs), kept
        deployments with the same number of valid pairs, ratio of the deployment interval scores E11 / E7
        (is against is_finite: median, minimum, maximum), maximum absolute coverage difference in pp, kept
        deployments where E7's is_mean differs from is_finite.
    """
    rows: list[list[object]] = []
    for name, scheme, base in _cells(ours):
        cell = _cell_frame(ours, name, scheme, base)
        for var, meth in CHECK_PAIRS:
            a = cell[cell["method"] == var]
            if a.empty:
                continue
            b = e7[(e7["dataset"] == name) & (e7["scheme"] == scheme) & (e7["predictor"] == base)
                   & (e7["method"] == meth) & (e7["score"] == "abs")]
            label = [e10._cell(name, scheme), e10.BASE_NAMES.get(base, base), f"`{var}`", f"`{meth}`"]
            j = a.merge(b, on="deploy", suffixes=("", "_7"))
            n_common = len(j)
            drop = np.array([(name, scheme, int(d)) in excluded for d in j["deploy"]], dtype=bool)
            j = j[~drop]
            if j.empty:
                rows.append([*label, n_common, int(drop.sum()), 0, *(["—"] * 5)])
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                r = j["is"].to_numpy(dtype=np.float64) / j["is_7"].to_numpy(dtype=np.float64)
            r = r[np.isfinite(r)]
            dc = np.abs(j["cov"].to_numpy(dtype=np.float64) - j["cov_7"].to_numpy(dtype=np.float64))
            dc = dc[np.isfinite(dc)]
            ism = j["is_mean_7"].to_numpy(dtype=np.float64)
            isf = j["is_7"].to_numpy(dtype=np.float64)
            neq = int(np.sum(~((ism == isf) | (np.isnan(ism) & np.isnan(isf)))))
            rows.append([*label, n_common, int(drop.sum()),
                         int(np.sum(j["n_pairs"].to_numpy() == j["n_pairs_7"].to_numpy())),
                         *((f"{float(np.median(r)):.4f}", f"{r.min():.4f}", f"{r.max():.4f}") if r.size
                           else ("—", "—", "—")), f"{100.0 * dc.max():.2f}" if dc.size else "—", neq])
    return rows


def _platforms(configs: Sequence[dict[str, object]]) -> str:
    """Distinct platform strings of config.json files with their counts."""
    plats: dict[str, int] = {}
    for c in configs:
        env = c.get("environment")
        p = str(env.get("platform", "?")) if isinstance(env, dict) else "?"
        plats[p] = plats.get(p, 0) + 1
    return "; ".join(f"`{p}` × {n}" for p, n in sorted(plats.items())) or "—"


def _code_hashes(configs: Sequence[dict[str, object]]) -> dict[str, set[str]]:
    """File -> set of sha256 recorded in config.json environment.code_sha256."""
    out: dict[str, set[str]] = {}
    for c in configs:
        env = c.get("environment")
        hashes = env.get("code_sha256", {}) if isinstance(env, dict) else {}
        for f, h in (hashes.items() if isinstance(hashes, dict) else []):
            out.setdefault(str(f), set()).add(str(h))
    return out


def _read_configs(dirs: Sequence[Path]) -> list[dict[str, object]]:
    """config.json of every directory (unreadable ones are logged and skipped)."""
    out = []
    for d in dirs:
        p = Path(d) / "config.json"
        if not p.is_file():
            continue
        try:
            out.append(json.loads(p.read_text()))
        except json.JSONDecodeError as exc:
            logger.warning("cannot parse %s (%s)", p, exc)
    return out


def platform_lines(e11_cfg: Sequence[dict[str, object]], e7_cfg: Sequence[dict[str, object]],
                   heavy_cfg: Sequence[dict[str, object]]) -> list[str]:
    """Report lines: platforms of the three inputs and the agreement of the shared code files."""
    lines = [f"- E11: {_platforms(e11_cfg)}", f"- E7/E6 cheap group: {_platforms(e7_cfg)}",
             f"- Heavy group: {_platforms(heavy_cfg)}"]
    h11, h7 = _code_hashes(e11_cfg), _code_hashes(e7_cfg)
    shared = sorted(set(h11) & set(h7))
    if shared:
        same = [f for f in shared if len(h11[f] | h7[f]) == 1]
        diff = [f for f in shared if f not in same]
        lines.append(f"- Code files with a sha256 recorded by both E11 and the cheap group: {len(shared)}; identical: {len(same)}"
                     + (f" ({', '.join(f'`{f}`' for f in same)})" if same else "")
                     + (f"; different: {len(diff)} ({', '.join(f'`{f}`' for f in diff)})" if diff else "") + ".")
    return lines


def heavy_pair_rows(heavy: pd.DataFrame, e7: pd.DataFrame) -> list[list[object]]:
    """Table 0.2: valid pairs of the heavy rows on lr / krg against scp_a (abs) of the cheap group, per method.

    Returns:
        Rows: method, score, predictor, test times, deployments compared, deployments with equal valid pairs.
    """
    ref = e7[(e7["method"] == "scp_a") & (e7["score"] == "abs")][["dataset", "scheme", "deploy", "predictor",
                                                                    "n_pairs"]]
    h = heavy[heavy["predictor"].isin(list(BASES))]
    rows: list[list[object]] = []
    for (meth, score, pred), g in h.groupby(["method", "score", "predictor"], sort=True):
        j = g.merge(ref, on=["dataset", "scheme", "deploy", "predictor"], suffixes=("", "_7"))
        times = ", ".join(f"{v:.0f}" for v in sorted(g["n_times"].dropna().unique())) or "—"
        rows.append([f"`{meth}`", score, pred, times, len(j),
                     int(np.sum(j["n_pairs"].to_numpy() == j["n_pairs_7"].to_numpy()))])
    return rows


# ----------------------------------------------------------------------------- tables 1-3


T1_HEADER = ["method", "source", "deployments", "missing deployments", "pooled coverage %", "95% CI", "nominal", "deployments < 85% %", "location share %",
             "mean width", "unbounded pairs %", "interval score", "`t_gbm` / this method, interval score (paired)"]


def table1_rows(sums: Sequence[MethodSummary], missing: Sequence[Method]) -> list[list[object]]:
    """Rows of one cell of table 1; the methods without a result in this cell close the table in one row."""
    rows: list[list[object]] = []
    for s in sums:
        rows.append([s.method.label(), _note(s), s.n, s.missing, e10._pct(s.cov.mean), e10._ci(s.cov),
                     _nominal_text(s), e10._pct(s.below85), e10._pct(s.loc), e10._g(s.width), e10._pct(s.inf),
                     e10._g(s.isc), _ratio_text(s)])
    if missing:
        rows.append(["no result: " + ", ".join(m.label() for m in missing), *(["—"] * (len(T1_HEADER) - 1))])
    return rows


@dataclass(frozen=True)
class CellVerdict:
    """Table-2 row of one cell."""

    dataset: str
    scheme: str
    base: str
    ours: MethodSummary | None
    best_nominal: MethodSummary | None
    best_any: MethodSummary | None
    not_judged: tuple[Method, ...]


def cell_verdict(name: str, scheme: str, base: str, sums: Sequence[MethodSummary]) -> CellVerdict:
    """Best opponent by mean interval score among the nominal ones and among all (opponents with more than 5%
    unbounded pairs or no finite score are not judged)."""
    ours = next((s for s in sums if s.method.kind == "ours" and s.method.method == FROZEN_M), None)
    opp = [s for s in sums if s.method.is_opponent]
    judged = [s for s in opp if s.judged]
    nom = [s for s in judged if s.nominal]
    return CellVerdict(name, scheme, base, ours, min(nom, key=lambda s: s.isc) if nom else None,
                       min(judged, key=lambda s: s.isc) if judged else None,
                       tuple(s.method for s in opp if not s.judged))


def _best_text(s: MethodSummary | None) -> list[str]:
    """Name, interval score, ratio and its reading of a best opponent."""
    if s is None:
        return ["none", "—", "—", "—"]
    return [s.method.label(), e10._g(s.isc), _ratio_text(s), _verdict(s.ratio)]


def table2_rows(verdicts: Sequence[CellVerdict]) -> list[list[object]]:
    """Rows of table 2."""
    rows: list[list[object]] = []
    for v in verdicts:
        o = v.ours
        rows.append([e10._cell(v.dataset, v.scheme), e10.BASE_NAMES.get(v.base, v.base),
                     _nominal_text(o) if o else "no result", e10._pct(o.cov.mean) if o else "—",
                     e10._g(o.isc) if o else "—", *_best_text(v.best_nominal), *_best_text(v.best_any),
                     ", ".join(m.label() for m in v.not_judged) or "—"])
    return rows


def count_lines(verdicts: Sequence[CellVerdict]) -> list[str]:
    """The closing counts of table 2 on the environment networks, hold-outs cluster and isolated."""
    env = [v for v in verdicts if v.dataset in ENV_DATASETS and v.scheme in SELECT_SCHEMES]
    with_nom = [v for v in env if v.best_nominal is not None]
    without = [v for v in env if v.best_nominal is None]
    win = [v for v in with_nom if v.ours is not None and v.ours.nominal and v.best_nominal is not None
           and v.best_nominal.ratio.n >= 2 and v.best_nominal.ratio.hi < 1.0]
    worse = [v for v in with_nom if v.best_nominal is not None and v.best_nominal.ratio.n >= 2
             and v.best_nominal.ratio.lo > 1.0]
    ours_nom = [v for v in env if v.ours is not None and v.ours.nominal]
    no_ours = [v for v in env if v.ours is None]

    def names(vs: Sequence[CellVerdict]) -> str:
        return ", ".join(f"{e10._cell(v.dataset, v.scheme)} · {e10.BASE_NAMES.get(v.base, v.base)}" for v in vs) or "none"

    return [
        (f"Cluster and isolated cells (× both predictors) of the environment networks ({', '.join(f'`{d}`' for d in ENV_DATASETS)}): "
         f"{len(env)} cells; `t_gbm` nominal: {len(ours_nom)} cells; cells without a `t_gbm` result: {len(no_ours)} ({names(no_ours)})."),
        "",
        (f"- cells with a nominal competitor: {len(with_nom)}: `t_gbm` nominal and interval score significantly smaller than that of the best nominal competitor (upper "
         f"end of the 95% CI of the paired ratio < 1) in {len(win)} cells ({names(win)}); ratio significantly larger than 1 in {len(worse)} cells ({names(worse)})."),
        (f"- cells without a nominal competitor: {len(without)} ({names(without)}); of these, `t_gbm` nominal in "
         f"{sum(1 for v in without if v.ours is not None and v.ours.nominal)} cells."),
        "",
    ]


T3_HEADER = ["method", "source", "deployments", "location share % [95% CI]", "mean width", "unbounded pairs %", "`pac_n` − this method, location share pp (paired)"]


def table3_rows(cell: pd.DataFrame, sums: Sequence[MethodSummary], excluded: frozenset[int] = frozenset()
                ) -> list[list[object]]:
    """Rows of one cell of table 3: pac_n, pac and every opponent (paired difference without the excluded
    deployments for the opponents)."""
    ref_all = cell[(cell["source"] == "e11") & (cell["method"] == FROZEN_PAC)]
    rows: list[list[object]] = []
    show = [s for s in sums if (s.method.kind == "ours" and s.method.method in (FROZEN_PAC, "pac"))
            or s.method.is_opponent]
    for s in show:
        r = rows_of(cell, s.method)
        loc = er.t_interval(r["loc_all"].to_numpy(dtype=np.float64))
        if s.method.kind == "ours" and s.method.method == FROZEN_PAC:
            diff = "0 (itself)"
        elif ref_all.empty:
            diff = "—"
        else:
            ref = ref_all if s.method.source == "e11" else ref_all[~ref_all["deploy"].astype(int).isin(list(excluded))]
            iv = er.t_interval(paired_diff(ref, r, "loc_all"))
            n_ex = len(ref_all) - len(ref)
            diff = e10._mean_ci(iv, 100.0, 1, signed=True)
            if iv.n or n_ex:
                diff += f" ({iv.n}" + (f", excluded {n_ex}" if n_ex else "") + ")"
            diff += ", different times" if s.other_times and iv.n else ""
        rows.append([s.method.label(), _note(s), s.n, e10._mean_ci(loc, 100.0, 1), e10._g(s.width),
                     e10._pct(s.inf), diff])
    return rows


def heavy_count_rows(full: pd.DataFrame, split_rows: pd.DataFrame) -> list[list[object]]:
    """Table 0.4: deployments of every heavy method per dataset x hold-out (all read and inside the split)."""
    rows: list[list[object]] = []
    f = full.drop_duplicates(["dataset", "scheme", "method", "score", "predictor", "deploy"])
    s = split_rows.drop_duplicates(["dataset", "scheme", "method", "score", "predictor", "deploy"])
    for (meth, score, pred), g in f.groupby(["method", "score", "predictor"], sort=True):
        for name in e10._order(g["dataset"].astype(str).tolist(), DATASETS):
            for scheme in e10._order(g[g["dataset"] == name]["scheme"].astype(str).tolist(), SCHEMES):
                gg = g[(g["dataset"] == name) & (g["scheme"] == scheme)]
                ss = s[(s["method"] == meth) & (s["score"] == score) & (s["predictor"] == pred)
                       & (s["dataset"] == name) & (s["scheme"] == scheme)]
                times = ", ".join(f"{v:.0f}" for v in sorted(gg["n_times"].dropna().unique())) or "—"
                rows.append([f"`{meth}`", score, pred, e10._cell(name, scheme), len(gg),
                             f"{int(gg['deploy'].min())}–{int(gg['deploy'].max())}", len(ss), times])
    return rows


# ----------------------------------------------------------------------------- report


def _universe(frame: pd.DataFrame) -> dict[str, list[Method]]:
    """Methods present for every base anywhere in the inputs (before the split) plus the E11 variants."""
    out: dict[str, list[Method]] = {}
    for b in BASES:
        ms = methods_of(frame[frame["base"] == b]) if len(frame) else []
        out[b] = _method_order([*ms, *(Method("e11", v, "abs", b) for v in OURS_SHOW)])
    return out


def _keep_opponents(frame: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Rows of the methods shown (cheap: the 8 opponents; heavy: opponents, jxsub rows, fx rows); others logged."""
    if frame.empty:
        return frame
    if kind == "e7":
        keep = frame["method"].isin(list(CHEAP_OPPONENTS))
    else:
        keep = (frame["method"].isin([*HEAVY_OPPONENTS, *HEAVY_REFERENCE])
                | frame["method"].astype(str).str.startswith(FX_PREFIX))
    dropped = sorted(set(frame.loc[~keep, "method"].astype(str)))
    if dropped:
        logger.info("%s: methods not shown: %s", kind, ", ".join(dropped))
    return frame[keep]


def write_report(e11_paths: Sequence[Path], e7_paths: Sequence[Path], heavy_paths: Sequence[Path], split: str,
                 out_path: Path, command: str = "") -> str:
    """Write the comparison report.

    Args:
        e11_paths: E11 run directories or their parents.
        e7_paths: Cheap-group (E7, E6) directories or parents.
        heavy_paths: Heavy-group directories or parents (may be empty).
        split: "dev", "report" or "all".
        out_path: Markdown file.
        command: Command line recorded in the report.

    Returns:
        The markdown text.
    """
    t_all, dep_all, fails, e11_dirs = e10.load_runs(e11_paths)
    t = t_all[in_split(t_all["dataset"], t_all["deploy"], split)]
    dep = dep_all[in_split(dep_all["dataset"], dep_all["deploy"], split)]
    cheap = er.read_group("cheap", e7_paths)
    heavy = er.read_group("heavy", heavy_paths) if heavy_paths else er.GroupData(kind="heavy")
    cheap_full = opponent_frame(cheap.metrics, "e7") if not cheap.metrics.empty else pd.DataFrame(columns=COLUMNS)
    heavy_full = opponent_frame(heavy.metrics, "heavy") if not heavy.metrics.empty else pd.DataFrame(columns=COLUMNS)
    e7_ours = cheap_full[cheap_full["method"].isin([m for _v, m in CHECK_PAIRS])]
    e7_ours = e7_ours[in_split(e7_ours["dataset"], e7_ours["deploy"], split)]
    cheap_opp_full = _keep_opponents(cheap_full, "e7")
    heavy_keep_full = _keep_opponents(heavy_full, "heavy")
    cheap_opp = cheap_opp_full[in_split(cheap_opp_full["dataset"], cheap_opp_full["deploy"], split)]
    heavy_keep = heavy_keep_full[in_split(heavy_keep_full["dataset"], heavy_keep_full["deploy"], split)]
    ours = e11_frame(t)
    frame = pd.concat([f for f in (ours, cheap_opp, heavy_keep) if len(f)], ignore_index=True)
    universe = _universe(pd.concat([f for f in (cheap_opp_full, heavy_keep_full) if len(f)], ignore_index=True)
                         if len(cheap_opp_full) or len(heavy_keep_full) else pd.DataFrame(columns=COLUMNS))
    ts = target_set_check(t, [cheap.sites, heavy.sites])
    excluded = frozenset((str(a), str(b), int(c)) for a, b, c, same in
                         zip(ts["dataset"], ts["scheme"], ts["deploy"], ts["same"], strict=True) if not same)
    n_test: dict[tuple[str, str, int], float] = {}
    if not cheap.deploy.empty and "n_test_t" in cheap.deploy.columns:
        n_test = {(str(a), str(b), int(c)): float(n) for a, b, c, n in
                  zip(cheap.deploy["dataset"], cheap.deploy["scheme"], cheap.deploy["deploy"],
                      cheap.deploy["n_test_t"], strict=True)}
    lines = _head_lines(split, e11_dirs, cheap, heavy, dep, fails, command)
    lines += _check_lines(ours, e7_ours, ts, excluded, e11_dirs, cheap, heavy, heavy_full, heavy_keep, cheap_full)
    cells = _cells(frame)
    sums = {c: cell_summaries(_cell_frame(frame, *c), n_test, _cell_excluded(excluded, c)) for c in cells}
    lines += ["## 1. Each dataset × hold-out × predictor × method", "",
              ("'Missing deployments' = number of deployments of the cell that "
               "`t_gbm` has and this method does not. 'Nominal' as in E11: mean of "
               "the pooled deployment coverage ≥ 89% and upper end of the 95% CI ≥ "
               "90%. Last column = deployment-paired interval score of `t_gbm` ÷ "
               "interval score of this method, mean [95% CI] (in parentheses the "
               "number of paired deployments and the number of deployments excluded "
               "because the target sets differ); 'different times' = this method is "
               "computed only at the sampled test times. The last row of every cell "
               "lists the methods that have results in other cells but not in this "
               "one."), ""]
    for c in cells:
        lines += [f"### {e10._cell(c[0], c[1])} · {e10.BASE_NAMES.get(c[2], c[2])}", ""]
        ex = sorted(d for a, b, d in excluded if (a, b) == (c[0], c[1]))
        if ex:
            lines += [f"Deployments excluded from the pairing (target set differs from the competitor runs): {len(ex)} ({', '.join(f'#{d}' for d in ex)}).", ""]
        present = {s.method for s in sums[c]}
        missing = [m for m in universe.get(c[2], []) if m not in present]
        lines += er.md_table(T1_HEADER, table1_rows(sums[c], missing), "llrrrrlrrrrrr")
    verdicts = [cell_verdict(*c, sums[c]) for c in cells]
    lines += ["## 2. Summary: `t_gbm` against the best competitor", "",
              ("Competitors = the 8 of the cheap group (abs and norm counted separately) plus `condconf`, `lscp_jx`, `lscp_jx_dist` and the SW family "
               "(including `naive_snap`) of the heavy group; `fx_*` (pool × calibrator contrast) and `*_jxsub` (reference) are not competitors. 'Best' = "
               f"smallest mean interval score over deployments; competitors whose mean share of unbounded pairs over deployments is > {100 * INF_SHARE_MAX:.0f}% "
               "or that have no finite interval score are not judged (rule of E7, listed in the last column). Ratio = `t_gbm` ÷ competitor, paired by "
               "deployment, mean [95% CI]; reading: upper end of the CI < 1 means `t_gbm` significantly smaller, lower end > 1 significantly larger."), ""]
    lines += er.md_table(["dataset · hold-out", "predictor", "`t_gbm` nominal", "`t_gbm` coverage %", "`t_gbm` interval score",
                          "best nominal competitor", "its interval score", "ratio", "reading", "best competitor (nominal or not)", "its interval score", "ratio",
                          "reading", "competitors not judged"], table2_rows(verdicts), "llllrlrrllrrll")
    lines += count_lines(verdicts)
    lines += ["## 3. Location level: `pac_n`, `pac` and the competitors", "",
              ("Location share = share of the targets with valid pairs whose coverage "
               "over time is ≥ 90% (share_loc90 of E7), mean over deployments [95% "
               "CI]; mean width as in Table 1; last column = deployment-paired "
               "location share of `pac_n` minus that of this method, percentage "
               "points, mean [95% CI] (paired deployments, excluded). Unbounded "
               "intervals count as covering, so the location share of methods with "
               "many unbounded pairs is inflated; see 'unbounded pairs %'."), ""]
    for c in cells:
        lines += [f"### {e10._cell(c[0], c[1])} · {e10.BASE_NAMES.get(c[2], c[2])}", ""]
        lines += er.md_table(T3_HEADER, table3_rows(_cell_frame(frame, *c), sums[c], _cell_excluded(excluded, c)),
                             "llrrrrr")
    text = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    return text


def _cell_excluded(excluded: frozenset[tuple[str, str, int]], cell: tuple[str, str, str]) -> frozenset[int]:
    """Excluded deployment numbers of one cell."""
    return frozenset(d for a, b, d in excluded if (a, b) == (cell[0], cell[1]))


def _rel_path(p: Path) -> str:
    """Path relative to the project root when possible."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _dir_list(dirs: Sequence[Path]) -> str:
    """Directories as code spans."""
    return ", ".join(f"`{_rel_path(d)}`" for d in dirs) or "—"


def _head_lines(split: str, e11_dirs: Sequence[Path], cheap: er.GroupData, heavy: er.GroupData, dep: pd.DataFrame,
                fails: pd.DataFrame, command: str) -> list[str]:
    """Title, inputs, command, split and conventions."""
    if split == "all":
        rng = "all deployments"
    else:
        ranges = DEV_RANGES if split == "dev" else FULL_RANGES
        rng = "; ".join(f"`{k}` {a}–{b - 1}" for k, (a, b) in ranges.items())
    return [
        "# E11 frozen variants against the E7/E6 competitors (generated by the script)", "",
        (f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; all numbers are computed by `code/e11_vs_opponents.py` "
         "from the CSV files of the directories below; no experiment is rerun."),
        f"- E11 directories ({len(e11_dirs)}): {_dir_list(e11_dirs)}; deployments in this split: {len(dep)}, failure records: {len(fails)}.",
        f"- E7/E6 cheap-group directories: {_dir_list(cheap.dirs)}" + (f"; skipped: {', '.join(cheap.skipped)}" if cheap.skipped else ""),
        f"- Heavy-group directories: {_dir_list(heavy.dirs)}" + (f"; skipped: {', '.join(heavy.skipped)}" if heavy.skipped else ""),
        f"- Command: `{command}`" if command else "- Command: (function call)",
        f"- Split `{split}` (by deployment number, ranges taken from `cloud/make_jobs.py`): {rng}.", "",
        ("Convention: α = 0.10; the deployment-level numbers of E11 are computed by "
         "`e11_dev.per_deploy_metrics`, with the definitions of the 'Conventions' of "
         "`evidence/E11_dev.md`: the pooled coverage of a deployment is weighted by valid pairs; "
         "across deployments, mean and t-distribution 95% CI; nominal = mean ≥ 89% and CI upper "
         "end ≥ 90%; location share = share of the targets with valid pairs whose coverage over "
         "time is ≥ 90%, first within a deployment, then averaged over deployments; width = mean "
         "of 2w of a target over its valid pairs, weighted by valid pairs within a deployment, "
         "bounded targets only; the interval score likewise only over bounded targets. The "
         "competitors take all target columns of E7 `metrics.csv`: cov, share_loc90 (location "
         "share), width_finite (mean width), share_pairs_inf (share of unbounded pairs), "
         "is_finite (interval score, bounded pairs only); the share of unbounded pairs of E11 = "
         "valid pairs of unbounded targets as a share of all valid pairs. The half-widths of the "
         "cheap group and of `g`, `pac` are one number per target and unboundedness occurs per "
         "target, so the two ways of writing 'bounded only' coincide (checked in Table 0); the "
         "half-width of the SW family varies with time, and is_finite is the mean over the "
         "bounded (target, time) pairs."),
        "",
        ("The numbers of the competitors come from runs on the local "
         "machine (macOS), ours from runs on the cloud machine (Linux); "
         "the paired ratios contain cross-platform noise (k-means "
         "occasionally gives different cluster partitions or "
         "pseudo-deployment pool masks on the two machines; sizes in "
         "Table 0); pairing uses only the deployments whose target sets "
         "are identical on both sides. The final main table will be "
         "recomputed on one machine."),
        "",
    ]


def _check_lines(ours: pd.DataFrame, e7_ours: pd.DataFrame, ts: pd.DataFrame,
                 excluded: frozenset[tuple[str, str, int]], e11_dirs: Sequence[Path], cheap: er.GroupData,
                 heavy: er.GroupData, heavy_full: pd.DataFrame, heavy_keep: pd.DataFrame,
                 cheap_full: pd.DataFrame) -> list[str]:
    """Section 0 of the report."""
    lines = ["## 0. Checks", "", "### 0.1 Run platform (config.json of each directory)", ""]
    lines += platform_lines(_read_configs(e11_dirs), list(cheap.configs), list(heavy.configs))
    lines += ["", "### 0.2 Target sets", ""]
    n_ex = len(excluded)
    lines.append(f"{len(ts)} deployments of E11 found in sites.csv of the competitor runs; deployments with different target sets: {n_ex}"
                 + (": " + "; ".join(f"{e10._cell(a, b)} #{c} (E11 only {x}, competitor only {y})" for a, b, c, x, y in
                                    ts.loc[~ts["same"], ["dataset", "scheme", "deploy", "e11_only", "other_only"]]
                                    .itertuples(index=False, name=None)) if n_ex else "")
                 + ". These deployments enter no paired comparison (also excluded from Table 0).")
    lines += ["", "### 0.3 `g` against `ours_m`, `pac` against `ours_pac` (abs): size of the cross-platform differences", "",
              ("Same deployment, same predictor. Interval-score ratio = "
               "deployment-level interval score of E11 (cloud machine) ÷ E7 (local "
               "machine), 'bounded targets only' of E11 against is_finite of E7 "
               "(is_mean of E7 is ∞ as soon as one pair is unbounded; the last column "
               "counts the deployments where the two differ); coverage difference = "
               "largest absolute difference of the pooled deployment coverages."),
              ""]
    lines += er.md_table(["dataset · hold-out", "predictor", "E11", "E7", "common deployments", "excluded (target sets differ)", "same number of valid pairs",
                          "interval-score ratio median", "smallest", "largest", "largest coverage difference pp", "is_mean ≠ is_finite"],
                         check_rows(ours, e7_ours, excluded), "llllrrrrrrrr")
    lines += ["### 0.4 Valid-pair counts of the heavy group against the cheap-group `scp_a` (abs), deployment by deployment", "",
              "Only the rows on LR and KRG are compared (the rows of gp with its own center have no counterpart in the cheap group). Test times = n_test_times_used of the heavy group.", ""]
    lines += er.md_table(["method", "score", "predictor", "test times", "compared deployments", "same number of valid pairs"],
                         heavy_pair_rows(heavy_full, cheap_full), "lllrrr")
    lines += ["### 0.5 Deployments of each method of the heavy group", "", "'all' = deployments read (range), 'this split' = deployments that fall in this split.", ""]
    lines += er.md_table(["method", "score", "predictor", "dataset · hold-out", "all", "range", "this split", "test times"],
                         heavy_count_rows(heavy_full, heavy_keep),
                         "llllrlrr")
    return lines


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--e11", type=Path, nargs="+", required=True, help="E11 run directories or their parents")
    p.add_argument("--e7", type=Path, nargs="+", required=True, help="E7 / E6 cheap-group directories or parents")
    p.add_argument("--heavy", type=Path, nargs="*", default=[], help="heavy-group directories or parents")
    p.add_argument("--split", choices=list(SPLITS), default="dev")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments and write the report.

    Args:
        argv: Arguments (default sys.argv[1:]).
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    args = _parse_args(argv)
    command = f"{shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    write_report(list(args.e11), list(args.e7), list(args.heavy), args.split, args.out, command)
    logger.info("report -> %s", args.out)


if __name__ == "__main__":
    main()
