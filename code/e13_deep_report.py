"""E13-C report: the IGNNK base at nominal 90%, the table per cell x variant and the readings C1-C3 written in advance.

Reads stored outputs only (no experiment, no torch, nothing under external/IGNNK). Inputs:
* --frozen: code/e13_deep.py output on the frozen splits (runs/e13_deep/frozen/<block>/ after the pull), one
  directory per block or their parent (several allowed);
* --admin: the same on the administrative splits (AQI-437 leave-one-city-out; hold-out name ``cluster``,
  deployments >= 1000), shown as its own cell "leave-one-city-out".

Expected deployments: cloud/make_jobs.make_e13_deep_jobs() (E13_DEEP_CELLS: 72 blocks, 140 deployments). Every
missing block, missing deployment, deployment without one of the six variants, target count different from
deploy.csv's n_unobserved, row of failures.csv, duplicate deployment or deployment outside the expected set is
listed at the top of the report; without --allow-incomplete the report then holds only that list and the exit code
is 1. With --allow-incomplete the tables are written over what is present and the header says INCOMPLETE.

Numbers (definitions imported, none re-implemented): per deployment e11_dev.per_deploy_metrics (pooled coverage,
pair-weighted width and interval score); per cell x variant the mean coverage with its t 95% CI (uk_e7_report.t_interval)
and nominal = mean >= 89% and CI upper >= 90% (e11_dev._nominal); share of deployments below 85% (e11_dev.LOW_DEPLOY);
the paired interval-score ratio to gam_nt_global per deployment (e11_dev._paired), summarised as the geometric mean
exp(mean log ratio) with exp of the t 95% CI of the log ratios.

Readings (plan/E13_design.md 10.2, each cell and each half judged on its own, numbers only):
* C1 AQI-437 cluster and leave-one-city-out: loo_global_sc mean coverage <= 86% (first half) and gam_nt_global nominal (second
  half); AQI-36 cluster and isolated: loo_global_sc <= 88% and gam_nt_global nominal.
* C2 random hold-out of both networks: loo_global_sc and gam_nt_global mean coverage >= 88.5%.
* C3 AQI-437: Spearman(deployment mean of the index Delta over the targets, loo_global_sc deployment coverage)
  <= -0.5, on cluster + leave-one-city-out pooled and on each. Delta = b . (z_v - z-bar_LOO) as e12_deficit_index: b = (b1, b2,
  b3) of the IGNNK difficulty model from e13_deep's deploy.csv; z_v and z-bar_LOO are not in e13_deep's output and
  are rebuilt from the geometry by e12_deficit_index.deployment_z on the split files named in each block's
  config.json (sha256 checked against it), with two checks per deployment: the rebuilt target log d1 equals
  targets.csv's log_d1 and the number of Gamma units equals deploy.csv's n_units (a failed check is a problem and the
  deployment gets no Delta). --skip-delta leaves C3 uncomputed.
Each reading is given on all deployments and, where a cell holds them, without the three deployments whose numbers
the authors saw before the predictions were written (plan/E13_design.md 15.2: AQI-437 cluster #30, AQI-36 cluster #30,
AQI-36 random #30).

Outputs: --out (markdown), the same stem .csv (table per cell x variant), _deploys.csv (per deployment x variant,
with Delta), _claims.csv (C1-C3 lines).

Run after the pull (from the project root):
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    MKL_NUM_THREADS=1 .venv/bin/python -I code/e13_deep_report.py report --frozen runs/e13_deep/frozen \
    --admin runs/e13_deep/admin --data-dir data --out evidence/E13_deep_results.md

"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
from make_jobs import E13_DEEP_CELLS, make_e13_deep_jobs

__all__ = ["Claim", "Expected", "Loaded", "cell_table", "claims", "completeness", "expected_from_jobs",
           "geo_ratio", "load_runs", "main", "per_deploy", "seen_keys"]

logger = logging.getLogger(__name__)

BASE = "ignnk"
# code/e13_deep.VARIANTS (not imported: e13_deep imports torch)
VARIANTS: tuple[str, ...] = ("loo_global_sc", "loo_t_sc", "gamma_global", "g", "gam_nt_global", "t_gbm")
SCP, REF = "loo_global_sc", "gam_nt_global"
SPLITS: tuple[str, ...] = ("frozen", "admin")
ADMIN_MIN_DEPLOY = 1000
C1_CELLS: tuple[tuple[str, str, str, float], ...] = (
    ("frozen", "aqi437", "cluster", 0.86), ("admin", "aqi437", "cluster", 0.86),
    ("frozen", "aqi36", "cluster", 0.88), ("frozen", "aqi36", "isolated", 0.88))
C2_CELLS: tuple[tuple[str, str, str], ...] = (("frozen", "aqi437", "random"), ("frozen", "aqi36", "random"))
C2_LEVEL = 0.885
C3_RHO = -0.5
C3_SETS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    ("AQI-437 cluster + leave-one-city-out", (("frozen", "aqi437", "cluster"), ("admin", "aqi437", "cluster"))),
    ("AQI-437 cluster", (("frozen", "aqi437", "cluster"),)),
    ("AQI-437 leave-one-city-out", (("admin", "aqi437", "cluster"),)),
)
# plan/E13_design.md 15.2: dry-run deployments whose numbers were seen before C1-C3 were written
SEEN: frozenset[tuple[str, str, str, int]] = frozenset({
    ("frozen", "aqi437", "cluster", 30), ("frozen", "aqi36", "cluster", 30), ("frozen", "aqi36", "random", 30)})
TOL = 1e-12
LOG_D1_RTOL = 1e-8
DKEY = ["split", "dataset", "scheme", "deploy"]
NAN = float("nan")


# ----------------------------------------------------------------------------- loading and completeness


@dataclass(frozen=True)
class Expected:
    """One expected block of make_jobs: split, dataset, scheme, deployments [start, end), block name."""

    split: str
    dataset: str
    scheme: str
    start: int
    end: int
    block: str


@dataclass
class Loaded:
    """Rows of every block of one or both splits (column split added); problems found while reading."""

    targets: pd.DataFrame
    deploy: pd.DataFrame
    failures: pd.DataFrame
    chunk_of: dict[tuple[str, str, str, int], Path] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def expected_from_jobs() -> list[Expected]:
    """The blocks of cloud/make_jobs.make_e13_deep_jobs() (all cells, no limit)."""
    return [Expected(j.split, j.dataset, j.scheme, j.start, j.end, Path(j.out_dir).name)
            for j in make_e13_deep_jobs()]


def _chunk_dirs(root: Path) -> list[Path]:
    """root itself if it holds an output file, else its sub-directories that do."""
    names = ("targets.csv", "deploy.csv", "failures.csv", "config.json")
    if any((root / n).exists() for n in names):
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and any((p / n).exists() for n in names))


def _read(path: Path) -> pd.DataFrame | None:
    """A CSV file, None if absent."""
    return pd.read_csv(path) if path.exists() else None


def load_runs(roots: Sequence[Path], split: str) -> Loaded:
    """Read targets.csv, deploy.csv and failures.csv of every block under roots.

    A deployment found in a second block is a problem; the rows of the first block (sorted path order) are kept.

    Args:
        roots: Block directories or their parents.
        split: "frozen" or "admin".

    Returns:
        Loaded.
    """
    t_parts: list[pd.DataFrame] = []
    d_parts: list[pd.DataFrame] = []
    f_parts: list[pd.DataFrame] = []
    chunk_of: dict[tuple[str, str, str, int], Path] = {}
    problems: list[str] = []
    for root in roots:
        if not Path(root).is_dir():
            problems.append(f"{split}: directory {root} does not exist")
            continue
        dirs = _chunk_dirs(Path(root))
        if not dirs:
            problems.append(f"{split}: no block under {root}")
        for d in dirs:
            t, dep, fl = _read(d / "targets.csv"), _read(d / "deploy.csv"), _read(d / "failures.csv")
            if fl is not None and len(fl):
                f_parts.append(fl.assign(split=split, chunk=str(d)))
            if t is None or dep is None:
                problems.append(f"{split}: block {d} missing {'targets.csv' if t is None else 'deploy.csv'}")
                continue
            keys = [(split, str(r.dataset), str(r.scheme), int(r.deploy)) for r in dep.itertuples()]
            dup_in_file = {k for k in keys if keys.count(k) > 1}
            for k in sorted(dup_in_file):
                problems.append(f"{split}: {k[1]} {k[2]} #{k[3]} occurs more than once in deploy.csv of block {d}")
            fresh = []
            for k in dict.fromkeys(keys):
                if k in chunk_of:
                    problems.append(f"{split}: {k[1]} {k[2]} #{k[3]} in both {chunk_of[k]} and {d}; the former is used")
                else:
                    chunk_of[k] = d
                    fresh.append(k[3])
            sel = set(fresh)
            t_parts.append(t[t["deploy"].isin(sel)].assign(split=split))
            d_parts.append(dep[dep["deploy"].isin(sel)].drop_duplicates(["dataset", "scheme", "deploy"])
                           .assign(split=split))
    t_all = pd.concat(t_parts, ignore_index=True) if t_parts else pd.DataFrame(columns=[*DKEY, "variant"])
    d_all = pd.concat(d_parts, ignore_index=True) if d_parts else pd.DataFrame(columns=[*DKEY, "n_unobserved"])
    f_all = pd.concat(f_parts, ignore_index=True) if f_parts else pd.DataFrame(columns=[*DKEY, "error"])
    return Loaded(t_all, d_all, f_all, chunk_of, problems)


def _ranges(values: Sequence[int]) -> str:
    """1, 2, 3, 7 -> '1-3, 7'."""
    v = sorted(set(values))
    out: list[str] = []
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[j] + 1:
            j += 1
        out.append(str(v[i]) if i == j else f"{v[i]}-{v[j]}")
        i = j + 1
    return ", ".join(out)


def completeness(ld: Loaded, expected: Sequence[Expected]) -> list[str]:
    """Every way the outputs fall short of the expected blocks (empty list = complete).

    Args:
        ld: Loaded rows of both splits.
        expected: Expected blocks.

    Returns:
        Problems, one line each (ld.problems first).
    """
    probs = list(ld.problems)
    have = {(str(r.split), str(r.dataset), str(r.scheme), int(r.deploy)) for r in ld.deploy.itertuples()}
    exp_keys: set[tuple[str, str, str, int]] = set()
    for e in expected:
        want = [(e.split, e.dataset, e.scheme, i) for i in range(e.start, e.end)]
        exp_keys.update(want)
        miss = [k[3] for k in want if k not in have]
        if len(miss) == len(want):
            probs.append(f"missing block {e.split}/{e.block} ({e.dataset} {e.scheme} deployments {_ranges(miss)})")
        elif miss:
            probs.append(f"block {e.split}/{e.block} missing deployment {_ranges(miss)}")
    for k in sorted(have - exp_keys):
        probs.append(f"extra deployment {k[0]} {k[1]} {k[2]} #{k[3]} (not in the e13_deep definition of make_jobs; enters the tables anyway)")
    for k in sorted(have):
        if (k[0] == "admin") != (k[3] >= ADMIN_MIN_DEPLOY):
            probs.append(f"{k[0]} {k[1]} {k[2]} #{k[3]}: deployment number does not match the split (administrative deployment numbers should be ≥ {ADMIN_MIN_DEPLOY})")
    for r in ld.failures.itertuples():
        probs.append(f"failures.csv: {r.split} {r.dataset} {r.scheme} #{r.deploy}: {str(r.error)[:200]}")
    t = ld.targets
    if len(t):
        bad_base = sorted(set(t["base"].astype(str)) - {BASE})
        if bad_base:
            probs.append(f"targets.csv has predictors {bad_base} (should have only {BASE})")
        extra_var = sorted(set(t["variant"].astype(str)) - set(VARIANTS))
        if extra_var:
            probs.append(f"targets.csv has unknown variants {extra_var} (not in the tables)")
        counts = t.groupby([*DKEY, "variant"]).size()
    else:
        counts = pd.Series(dtype=int)
    t_keys = {(str(a), str(b), str(c), int(d)) for a, b, c, d in t[DKEY].drop_duplicates().itertuples(index=False)}
    for k in sorted(t_keys - have):
        probs.append(f"{k[0]} {k[1]} {k[2]} #{k[3]} in targets.csv, not in deploy.csv")
    for r in ld.deploy.itertuples():
        k = (str(r.split), str(r.dataset), str(r.scheme), int(r.deploy))
        n_t = int(r.n_unobserved)
        for v in VARIANTS:
            n = int(counts.get((*k, v), 0))
            if n == 0:
                probs.append(f"{k[0]} {k[1]} {k[2]} #{k[3]}: variant {v} missing (0 row(s))")
            elif n != n_t:
                probs.append(f"{k[0]} {k[1]} {k[2]} #{k[3]}: variant {v} has {n} row(s), n_unobserved = {n_t}")
    return probs


# ----------------------------------------------------------------------------- numbers


def per_deploy(t: pd.DataFrame) -> pd.DataFrame:
    """e11_dev.per_deploy_metrics per split (column split added), only the six variants."""
    parts = []
    for split in [s for s in SPLITS if (t["split"] == s).any()] if len(t) else []:
        sub = t[(t["split"] == split) & t["variant"].isin(VARIANTS)]
        if len(sub):
            parts.append(e11.per_deploy_metrics(sub).assign(split=split))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*DKEY, "variant", "cov"])


def geo_ratio(cell: pd.DataFrame, var: str, ref: str, col: str = "is") -> tuple[er.Interval, int]:
    """Geometric mean of the paired per-deployment ratio var / ref of col and exp of the t 95% CI of the logs.

    Args:
        cell: per_deploy rows of one cell.
        var: Variant in the numerator.
        ref: Variant in the denominator.
        col: Column.

    Returns:
        (Interval on the ratio scale, number of paired deployments whose ratio is not a positive finite number).
    """
    r = np.asarray(e11._paired(cell, var, ref, col, "ratio"), dtype=np.float64)
    ok = np.isfinite(r) & (r > 0)
    iv = er.t_interval(np.log(r[ok]))
    return er.Interval(math.exp(iv.mean) if iv.n else NAN, math.exp(iv.lo) if iv.n >= 2 else NAN,
                       math.exp(iv.hi) if iv.n >= 2 else NAN, iv.n), int((~ok).sum())


def _cells(pdm: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(split, dataset, scheme) in the order of E13_DEEP_CELLS, then any other present."""
    present = list(dict.fromkeys(map(tuple, pdm[["split", "dataset", "scheme"]].astype(str).to_numpy().tolist())))
    order = [(c[0], c[1], c[2]) for c in E13_DEEP_CELLS]
    return [c for c in order if c in present] + sorted(c for c in present if c not in order)


def cell_name(c: tuple[str, str, str]) -> str:
    """Display name of a cell; the administrative split is leave-one-city-out."""
    if c[0] == "admin":
        return f"{e10.DATASET_NAMES.get(c[1], c[1])} · leave-one-city-out"
    return e10._cell(c[1], c[2])


def _cell_rows(pdm: pd.DataFrame, c: tuple[str, str, str]) -> pd.DataFrame:
    return pdm[(pdm["split"] == c[0]) & (pdm["dataset"] == c[1]) & (pdm["scheme"] == c[2])]


def cell_table(pdm: pd.DataFrame) -> pd.DataFrame:
    """One row per cell x variant (raw numbers; the markdown formats them).

    Returns:
        Columns split, dataset, scheme, cell, variant, n, cov, cov_lo, cov_hi, nominal (True / False / None below 2),
        low_share, n_nonfinite_cov, is_mean, width, is_ratio, is_ratio_lo, is_ratio_hi, is_ratio_n, is_ratio_dropped.
    """
    rows: list[dict[str, Any]] = []
    for c in _cells(pdm):
        cell = _cell_rows(pdm, c)
        for var in [v for v in VARIANTS if (cell["variant"] == v).any()]:
            sub = cell[cell["variant"] == var]
            covs = sub["cov"].to_numpy(dtype=np.float64)
            fin = covs[np.isfinite(covs)]
            nominal, iv = e11._nominal(fin)
            ratio, dropped = (er.Interval(1.0, 1.0, 1.0, len(sub)), 0) if var == REF else geo_ratio(cell, var, REF)
            rows.append({"split": c[0], "dataset": c[1], "scheme": c[2], "cell": cell_name(c), "variant": var,
                         "n": len(sub), "cov": iv.mean, "cov_lo": iv.lo, "cov_hi": iv.hi,
                         "nominal": (nominal if iv.n >= 2 else None),
                         "low_share": float(np.mean(fin < e11.LOW_DEPLOY)) if fin.size else NAN,
                         "n_nonfinite_cov": int(covs.size - fin.size),
                         "is_mean": e10._mean(sub["is"]), "width": e10._mean(sub["width"]),
                         "is_ratio": ratio.mean, "is_ratio_lo": ratio.lo, "is_ratio_hi": ratio.hi,
                         "is_ratio_n": ratio.n, "is_ratio_dropped": dropped})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- C1-C3


@dataclass(frozen=True)
class Claim:
    """One judged line: claim id, part, cell or set, the prior statement, actual text and verdict (None = no result),
    and the same without the seen deployments (None text when the cell holds none of them)."""

    claim: str
    part: str
    cell: str
    prior: str
    actual: str
    holds: bool | None
    actual_unseen: str | None
    holds_unseen: bool | None


def seen_keys(pdm: pd.DataFrame) -> set[tuple[str, str, str, int]]:
    """The SEEN deployments present in pdm."""
    have = {(str(a), str(b), str(c), int(d)) for a, b, c, d in pdm[DKEY].drop_duplicates().itertuples(index=False)}
    return have & set(SEEN)


def _drop(df: pd.DataFrame, keys: set[tuple[str, str, str, int]]) -> pd.DataFrame:
    if not keys or df.empty:
        return df
    k = list(zip(df["split"], df["dataset"], df["scheme"], df["deploy"].astype(int), strict=True))
    return df[[x not in keys for x in k]]


def _mean_cov(cell: pd.DataFrame, var: str) -> er.Interval:
    covs = cell.loc[cell["variant"] == var, "cov"].to_numpy(dtype=np.float64)
    return er.t_interval(covs)


def _pct(x: float) -> str:
    return e10._pct(x) + "%" if np.isfinite(x) else "—"


def _judge_c1_first(cell: pd.DataFrame, thr: float) -> tuple[str, bool | None]:
    iv = _mean_cov(cell, SCP)
    if iv.n == 0:
        return "no result", None
    return f"{_pct(iv.mean)} ({iv.n} deployments)", bool(iv.mean <= thr + TOL)


def _judge_nominal(cell: pd.DataFrame) -> tuple[str, bool | None]:
    covs = cell.loc[cell["variant"] == REF, "cov"].to_numpy(dtype=np.float64)
    nominal, iv = e11._nominal(covs)
    if iv.n == 0:
        return "no result", None
    if iv.n < 2:
        return f"{_pct(iv.mean)} (1 deployment, too few deployments)", None
    return f"{_pct(iv.mean)}, t 95% interval [{e10._pct(iv.lo)}, {e10._pct(iv.hi)}] ({iv.n} deployments)", nominal


def _judge_c2(cell: pd.DataFrame, var: str) -> tuple[str, bool | None]:
    iv = _mean_cov(cell, var)
    if iv.n == 0:
        return "no result", None
    return f"{_pct(iv.mean)} ({iv.n} deployments)", bool(iv.mean >= C2_LEVEL - TOL)


def _judge_c3(dl: pd.DataFrame, cells: Sequence[tuple[str, str, str]]) -> tuple[str, bool | None]:
    import e12_deficit_index as edi

    sub = pd.concat([_cell_rows(dl, c) for c in cells], ignore_index=True) if len(dl) else dl
    if sub.empty or "delta_loo" not in sub:
        return "no result", None
    rho, p, n = edi.spearman(sub["delta_loo"].to_numpy(dtype=np.float64), sub["cov"].to_numpy(dtype=np.float64))
    if n < 3 or not np.isfinite(rho):
        return f"{n} usable deployment(s), fewer than 3, not computed", None
    return f"Spearman ρ = {rho:+.3f} (two-sided p = {p:.2g}, {n} deployments)", bool(rho <= C3_RHO + TOL)


def _both(make: Any, df: pd.DataFrame, cells_keys: set[tuple[str, str, str, int]]
          ) -> tuple[str, bool | None, str | None, bool | None]:
    a, h = make(df)
    if not cells_keys:
        return a, h, None, None
    a2, h2 = make(_drop(df, cells_keys))
    return a, h, a2, h2


def claims(pdm: pd.DataFrame, dl: pd.DataFrame | None) -> list[Claim]:
    """C1-C3 of plan/E13_design.md 10.2, judged per cell (and per half for C1).

    Args:
        pdm: per_deploy rows (all variants).
        dl: Per deployment: DKEY, delta_loo, cov (loo_global_sc deployment coverage); None = Delta not computed.

    Returns:
        Claim lines in the order C1 (first half, second half per cell), C2 (per cell and variant), C3 (per set).
    """
    out: list[Claim] = []
    seen = seen_keys(pdm) if len(pdm) else set()
    for c in C1_CELLS:
        key = (c[0], c[1], c[2])
        cell = _cell_rows(pdm, key) if len(pdm) else pdm
        here = {k for k in seen if k[:3] == key}
        a, h, a2, h2 = _both(lambda d, thr=c[3]: _judge_c1_first(d, thr), cell, here)
        out.append(Claim("C1", "first half (does the standard pool lose coverage)", cell_name(key), f"`{SCP}` mean coverage ≤ {100 * c[3]:.0f}%",
                         a, h, a2, h2))
        a, h, a2, h2 = _both(_judge_nominal, cell, here)
        out.append(Claim("C1", "second half (do we keep it)", cell_name(key),
                         f"`{REF}` nominal (mean ≥ 89% and t-interval upper end ≥ 90%)", a, h, a2, h2))
    for key in C2_CELLS:
        cell = _cell_rows(pdm, key) if len(pdm) else pdm
        here = {k for k in seen if k[:3] == key}
        for var in (SCP, REF):
            a, h, a2, h2 = _both(lambda d, v=var: _judge_c2(d, v), cell, here)
            out.append(Claim("C2", f"`{var}`", cell_name(key), f"`{var}` mean coverage ≥ {100 * C2_LEVEL:.1f}%",
                             a, h, a2, h2))
    for label, cells in C3_SETS:
        prior = f"Spearman of the index Δ (mean over the targets of a deployment) with the deployment coverage of `{SCP}` ≤ {C3_RHO}"
        if dl is None:
            out.append(Claim("C3", "", label, prior, "not computed (--skip-delta)", None, None, None))
            continue
        here = {k for k in seen if k[:3] in cells}
        a, h, a2, h2 = _both(lambda d, cs=cells: _judge_c3(d, cs), dl, here)
        out.append(Claim("C3", "", label, prior, a, h, a2, h2))
    return out


# ----------------------------------------------------------------------------- Delta from the geometry


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def deltas(ld: Loaded, data_dir: Path, sets: Sequence[tuple[str, str, str]]) -> tuple[pd.DataFrame, list[str]]:
    """Per deployment of the given cells: mean over the targets of Delta = b . (z_v - z-bar_LOO).

    b = (b1, b2, b3) from deploy.csv; z_v, z-bar_LOO from e12_deficit_index.deployment_z on the split files of the
    block's config.json (resolved against the project root, sha256 checked).

    Returns:
        (DKEY, delta_loo, n_targets, log_d1_maxrel, n_units_geo; problems). Deployments that fail a check are absent
        from the frame and named in the problems.
    """
    import e12_deficit_index as edi
    import e12_splits as es

    cfg = es.cfg_e11()
    probs: list[str] = []
    rows: list[dict[str, Any]] = []
    dep = ld.deploy[[tuple(x) in set(sets) for x in ld.deploy[["split", "dataset", "scheme"]].astype(str).to_numpy()]]
    datasets: dict[str, Any] = {}
    split_cache: dict[tuple[str, str], Any] = {}
    for r in dep.itertuples():
        k = (str(r.split), str(r.dataset), str(r.scheme), int(r.deploy))
        tag = f"Δ {k[0]} {k[1]} {k[2]} #{k[3]}"
        chunk = ld.chunk_of.get(k)
        cfg_path = chunk / "config.json" if chunk is not None else None
        if cfg_path is None or not cfg_path.exists():
            probs.append(f"{tag}: no config.json in the block, not computed")
            continue
        sp = json.loads(cfg_path.read_text())["e13c"]["splits"]
        sdir = ROOT / sp["dir"]
        files = {n: h for n, h in sp["splits_sha256"].items() if n.startswith(f"splits_{k[1]}_{k[2]}_")}
        bad = [n for n, h in files.items() if not (sdir / n).exists() or _sha256(sdir / n) != h]
        if not files or bad:
            probs.append(f"{tag}: split files {bad or '(none in config)'} in {sdir} missing or sha256 differs from config.json, not computed")
            continue
        t0 = time.perf_counter()
        if k[1] not in datasets:
            datasets[k[1]] = e10.load_dataset(data_dir, k[1], cfg)
        ds = datasets[k[1]]
        if (str(sdir), k[1]) not in split_cache:
            split_cache[(str(sdir), k[1])] = es.load_splits(sdir, [k[1]])
        rec = split_cache[(str(sdir), k[1])][(k[1], k[2])][k[3]]
        n_all = ds.values.shape[1]
        if rec["n_sensors"] != n_all:
            probs.append(f"{tag}: n_sensors of the split {rec['n_sensors']} ≠ data {n_all}, not computed")
            continue
        unobs = rec["T"].astype(int)
        obs = np.setdiff1d(np.arange(n_all), unobs, assume_unique=True)
        dz = edi.deployment_z(ds, obs, unobs, rec["full"], cfg)
        b = np.array([float(r.b1), float(r.b2), float(r.b3)])
        delta = edi.delta_index(dz.z_t, dz.zbar_loo, b)
        tt = ld.targets[(ld.targets["split"] == k[0]) & (ld.targets["dataset"] == k[1])
                        & (ld.targets["scheme"] == k[2]) & (ld.targets["deploy"] == k[3])
                        & (ld.targets["variant"] == SCP)]
        stored = dict(zip(tt["sensor"].astype(int), tt["log_d1"].astype(float), strict=True))
        if set(stored) != set(unobs.tolist()):
            probs.append(f"{tag}: targets of targets.csv differ from T of the split, not computed")
            continue
        mine = dz.phi_t[:, 0]
        theirs = np.array([stored[int(s)] for s in unobs])
        rel = float(np.max(np.abs(mine - theirs) / np.maximum(np.abs(theirs), 1e-12))) if unobs.size else 0.0
        if rel > LOG_D1_RTOL or len(dz.phi_u) != int(r.n_units):
            probs.append(f"{tag}: geometry does not match (largest relative difference of log d1 {rel:.2g}, Γ units "
                         f"{len(dz.phi_u)} against deploy.csv {int(r.n_units)}), not computed")
            continue
        rows.append({"split": k[0], "dataset": k[1], "scheme": k[2], "deploy": k[3],
                     "delta_loo": float(np.mean(delta)), "n_targets": int(unobs.size), "log_d1_maxrel": rel,
                     "n_units_geo": len(dz.phi_u), "b1": b[0], "b2": b[1], "b3": b[2]})
        logger.info("%s: %.2f (%.1f s)", tag, rows[-1]["delta_loo"], time.perf_counter() - t0)
    cols = [*DKEY, "delta_loo", "n_targets", "log_d1_maxrel", "n_units_geo", "b1", "b2", "b3"]
    return pd.DataFrame(rows, columns=cols), probs


# ----------------------------------------------------------------------------- report


TABLE_HEAD = ["hold-out", "variant", "deployments", "mean coverage %", "t 95% interval", "nominal", "deployments with coverage < 85% %", "mean interval score",
              f"interval-score ratio ÷ `{REF}` (geometric mean [95% interval])", "mean width"]


def _yn(v: bool | None) -> str:
    return "too few deployments" if v is None else ("yes" if v else "no")


def _verdict(v: bool | None) -> str:
    return "no result" if v is None else ("holds" if v else "fails")


def table_md(tab: pd.DataFrame) -> list[str]:
    """Markdown lines of the table per cell x variant."""
    lines = ["| " + " | ".join(TABLE_HEAD) + " |", "|" + "|".join([":--", ":--"] + ["--:"] * 8) + "|"]
    for r in tab.itertuples():
        if r.variant == REF:
            ratio = "1 (itself)"
        else:
            ratio = e10._mean_ci(er.Interval(r.is_ratio, r.is_ratio_lo, r.is_ratio_hi, r.is_ratio_n), 1.0, 3)
            ratio += f" ({r.is_ratio_n} pairs" + (f", {r.is_ratio_dropped} pair(s) with a non-positive or non-finite ratio not counted" if r.is_ratio_dropped
                                               else "") + ")"
        ci = e10._ci(er.Interval(r.cov, r.cov_lo, r.cov_hi, r.n - r.n_nonfinite_cov))
        n = f"{r.n}" + (f" ({r.n_nonfinite_cov} coverage value(s) missing, not counted)" if r.n_nonfinite_cov else "")
        lines.append("| " + " | ".join([r.cell, f"`{r.variant}`", n, e10._pct(r.cov), ci, _yn(r.nominal),
                                        e10._pct(r.low_share), e10._g(r.is_mean), ratio, e10._g(r.width)]) + " |")
    return lines


def claims_md(cl: Sequence[Claim]) -> list[str]:
    """Markdown lines of C1-C3."""
    lines: list[str] = []
    for c in cl:
        part = f" {c.part}" if c.part else ""
        line = f"- **{c.claim}{part} · {c.cell}**: prior {c.prior} → actual {c.actual} → **{_verdict(c.holds)}**"
        if c.actual_unseen is not None:
            line += f"; without the deployments seen in the dry run: {c.actual_unseen} → {_verdict(c.holds_unseen)}"
        lines.append(line + ".")
    return lines


def _counts_md(ld: Loaded, expected: Sequence[Expected]) -> list[str]:
    """Expected and present deployments per cell."""
    lines = ["| hold-out | expected deployments | deployments with deploy.csv |", "|:--|--:|--:|"]
    for c in dict.fromkeys((e.split, e.dataset, e.scheme) for e in expected):
        want = sum(e.end - e.start for e in expected if (e.split, e.dataset, e.scheme) == c)
        d = ld.deploy
        have = int(((d["split"] == c[0]) & (d["dataset"] == c[1]) & (d["scheme"] == c[2])).sum()) if len(d) else 0
        lines.append(f"| {cell_name(c)} | {want} | {have} |")
    return lines


def write_report(out: Path, header: list[str], problems: list[str], body: list[str]) -> None:
    """Markdown: header, problems, body."""
    lines = [*header, ""]
    if problems:
        lines += [f"## Completeness: {len(problems)} problem(s)", "", *[f"- {p}" for p in problems], ""]
    else:
        lines += ["## Completeness: complete (expected blocks, deployments and variants all present, failures.csv empty)", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join([*lines, *body]) + "\n", encoding="utf-8")


def _cmd_report(args: argparse.Namespace) -> int:
    """The report subcommand."""
    t0 = time.perf_counter()
    expected = expected_from_jobs()
    fr, ad = load_runs(args.frozen, "frozen"), load_runs(args.admin, "admin")
    ld = Loaded(pd.concat([fr.targets, ad.targets], ignore_index=True),
                pd.concat([fr.deploy, ad.deploy], ignore_index=True),
                pd.concat([fr.failures, ad.failures], ignore_index=True),
                {**fr.chunk_of, **ad.chunk_of}, [*fr.problems, *ad.problems])
    problems = completeness(ld, expected)
    out: Path = args.out
    stem = out.with_suffix("")
    header = [f"# E13-C results: IGNNK predictor, nominal 90% (generated {time.strftime('%Y-%m-%d %H:%M')})", "",
              f"Command: `{' '.join(sys.argv)}`", "",
              (f"Inputs: frozen {', '.join(map(str, args.frozen))}; admin {', '.join(map(str, args.admin))}. "
               f"Expected blocks and deployments taken from `cloud/make_jobs.py --phase e13_deep` ({len(expected)} "
               f"blocks, {sum(e.end - e.start for e in expected)} deployments).")]
    if problems and not args.allow_incomplete:
        write_report(out, header + ["", "**INCOMPLETE, no table produced** (add `--allow-incomplete` to produce the tables from what exists)."], problems,
                     _counts_md(ld, expected))
        logger.error("%d problems; report %s (no tables)", len(problems), out)
        return 1
    if problems:
        header += ["", f"**INCOMPLETE**: the tables below use only the deployments present ({len(ld.deploy)}); problems in the 'Completeness' section."]
    pdm = per_deploy(ld.targets)
    tab = cell_table(pdm) if len(pdm) else pd.DataFrame()
    dl: pd.DataFrame | None = None
    d_probs: list[str] = []
    if not args.skip_delta:
        c3_cells = list(dict.fromkeys(c for _l, cs in C3_SETS for c in cs))
        geo, d_probs = deltas(ld, args.data_dir, c3_cells)
        cov = pdm[pdm["variant"] == SCP][[*DKEY, "cov"]] if len(pdm) else pd.DataFrame(columns=[*DKEY, "cov"])
        dl = geo.merge(cov, on=DKEY, how="left")
    cl = claims(pdm, dl)
    seen = sorted(seen_keys(pdm)) if len(pdm) else []
    body = ["## Expected and present deployments per cell", "", *_counts_md(ld, expected), "",
            "## Table: each cell × variant", "",
            ("Deployment-level coverage = share of all valid (time, target) pairs of a deployment that are covered (`e11_dev.per_deploy_metrics`); mean coverage is the mean of "
             "the deployment-level coverages, the interval is the t 95% interval across deployments; nominal = mean ≥ 89% and interval upper end ≥ 90%; interval score and width "
             f"are means of the deployment-level values; the interval-score ratio is this variant ÷ `{REF}` on the same deployment, t interval of the logs, then exponentiated."), "",
            *(table_md(tab) if len(tab) else ["no result"]), "",
            "## C1–C3 (plan/E13_design.md 10.2, written beforehand)", "",
            "Deployments seen in the dry run (plan/E13_design.md 15.2) present in this input: "
            + (", ".join(f"{k[1]} {k[2]} #{k[3]}" for k in seen) or "none") + ". Cells with these deployments also get the numbers without them.", "",
            *claims_md(cl), ""]
    if dl is not None:
        body += ["### How the Δ of C3 was taken", "",
                 ("The slopes b = (b1, b2, b3) are taken from deploy.csv of e13_deep (the location difficulty model of the IGNNK predictor itself); the target "
                  "configuration z_v and the leave-one-out pool mean z̄_LOO are not in the output of e13_deep and are rebuilt from the geometry by "
                  "`e12_deficit_index.deployment_z` on the split files recorded in the config.json of the block (sha256 checked); two checks per deployment: the rebuilt "
                  f"target log d1 against log_d1 of targets.csv (largest relative difference ≤ {LOG_D1_RTOL:g}), and the number of Γ units against n_units of deploy.csv."), "",
                 (f"Computed for {len(dl)} deployments; largest relative difference of log d1 "
                  f"{(float(dl['log_d1_maxrel'].max()) if len(dl) else NAN):.2g}. Those not computed are listed below."), ""]
        body += [f"- {p}" for p in d_probs] or ["- none"]
        body += [""]
    write_report(out, header, problems + [f"(C3) {p}" for p in d_probs], body)
    if len(tab):
        tab.to_csv(stem.with_suffix(".csv"), index=False)
    dep_out = pdm.copy()
    if dl is not None and len(pdm):
        dep_out = dep_out.merge(dl[[*DKEY, "delta_loo", "b1", "b2", "b3"]], on=DKEY, how="left")
    dep_out.to_csv(Path(f"{stem}_deploys.csv"), index=False)
    pd.DataFrame([c.__dict__ for c in cl]).to_csv(Path(f"{stem}_claims.csv"), index=False)
    logger.info("report %s (%d problems, %.1f s)", out, len(problems) + len(d_probs), time.perf_counter() - t0)
    return 0 if not d_probs or args.allow_incomplete else 1


def main(argv: list[str] | None = None) -> int:
    """Command line entry.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0 when complete (or --allow-incomplete), 1 when something is missing.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="table per cell x variant and C1-C3")
    r.add_argument("--frozen", type=Path, nargs="+", required=True, help="frozen-split blocks or their parent")
    r.add_argument("--admin", type=Path, nargs="+", required=True, help="administrative blocks or their parent")
    r.add_argument("--out", type=Path, required=True, help="markdown report (.csv files beside it)")
    r.add_argument("--data-dir", type=Path, default=ROOT / "data", help="data directory (geometry for Delta)")
    r.add_argument("--skip-delta", action="store_true", help="do not rebuild the geometry; C3 is left uncomputed")
    r.add_argument("--allow-incomplete", action="store_true", help="write the tables over what is present")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return _cmd_report(args)


if __name__ == "__main__":
    sys.exit(main())
