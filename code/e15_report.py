"""E15 report: ablation rows of the leave-one-out location scales and the reading written in advance (no experiment).

plan/E13_design.md section 16. Reads the output of code/e15_loo_scale.py run (--e15: runs/e15_loo or a run
directory or parent) and the E12 ablation output of code/e12_ours.py (--ours: runs/e12_ours) for the rows
gam_nt_global and t_gbm (same deployments, same frozen splits). Only the deployments of the E15 job list count:
cloud/make_jobs.py --phase e15_loo (E15_LOO_DATASETS x SCHEMES, E12_OURS_RANGES: 5 classes, 199 blocks, 660
deployments).

Numbers (every statistic through the existing code): per deployment e11_dev.per_deploy_metrics (pooled coverage,
width, interval score); mean coverage, t 95% CI and nominal by e11_dev._nominal (mean >= 89% and CI upper >= 90%);
share of deployments below 85% (e11_dev.LOW_DEPLOY); paired interval-score ratio against gam_nt_global per deployment
by e11_dev._paired, summarised as a geometric mean with a 95% CI (uk_e7_report.t_interval of the log ratios,
exponentiated) and judged against 1 by e12_report.verdict; the arithmetic mean of the ratios (as e12_report
ablation_rows) is kept in the CSV. The rows loo_global_sc and loo_t_sc are taken from the E15 output; their largest
cell-level difference from the rows of the same name in --ours is reported as a check only.

Reading (section 16, fixed in advance): cells AQI-437 cluster and AQS cluster x KRG, LR; k = number of these four
cells where loo_nt_sc is nominal. k <= 1: claim unchanged. k = 2 or 3: partly recovered, the
pseudo-deployment pool is more stable. k = 4 and the upper end of
the 95% CI of the ratio loo_nt_sc / gam_nt_global <= 1.02 in all four cells: claim rewritten, for the authors
to decide. k = 4 otherwise: the
case the reading does not cover (left to the authors). A reading cell counts only when both loo_nt_sc and
gam_nt_global have every deployment of the job list; otherwise the possible values of k are given.

Completeness: missing blocks, missing or failed deployments, deployments outside the job list, missing base x
variant rows, target sets that differ between variants or from --ours, a different deployment set in --ours,
non-finite deployment coverage and different split hashes are listed at the top of the report. Exit code: 0
complete; 2 incomplete (only the list is written); 3 incomplete with --allow-incomplete (tables written, headed
INCOMPLETE). The CSV (same stem as --out) holds the full table and is written with the tables.

Run after the cloud results are pulled (from the project root):
    .venv/bin/python -I code/e15_report.py report --e15 runs/e15_loo \
    --ours runs/e12_ours --out evidence/E15_results.md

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
import e12_report as e12r
import uk_e7_report as er
from make_jobs import E12_SPLITS_DIR, E15_LOO_DATASETS, SCHEMES, make_e15_loo_jobs

__all__ = ["EXIT_INCOMPLETE", "EXIT_INCOMPLETE_ALLOWED", "ROW_ORDER", "RowStats", "expected_deploys",
           "geo_ratio", "k_reading", "main", "reading_category", "row_stats", "write_report"]

logger = logging.getLogger(__name__)

NAN = float("nan")
BASES = e11.BASES
KEY = ["dataset", "scheme", "deploy"]
REF = "gam_nt_global"
E15_VARIANTS = ("loo_global_sc", "loo_t_sc", "loo_d1_sc", "loo_n_sc", "loo_nt_sc")  # e15_loo_scale.OUTPUT_VARIANTS
CHECK_VARIANTS = ("loo_global_sc", "loo_t_sc")  # in both outputs; the E15 rows are used
OURS_VARIANTS = ("gam_nt_global", "t_gbm")
ROW_ORDER = ("loo_global_sc", "loo_d1_sc", "loo_n_sc", "loo_t_sc", "loo_nt_sc", "gam_nt_global", "t_gbm")
ROW_LABELS = {"loo_global_sc": "leave-one-out pool, no scale (SCP-b)", "loo_d1_sc": "leave-one-out pool + scale by d1 only",
              "loo_n_sc": "leave-one-out pool + location scale", "loo_t_sc": "leave-one-out pool + time scale",
              "loo_nt_sc": "leave-one-out pool + location scale + time factor", "gam_nt_global": "pseudo-deployment pool + location scale + time factor (main method)",
              "t_gbm": "pseudo-deployment pool + location scale + time factor, matching (ablation)"}
READ_VARIANT = "loo_nt_sc"
READ_CELLS: tuple[tuple[str, str, str], ...] = (("aqi437", "cluster", "krg"), ("aqi437", "cluster", "lr"),
                                                ("aqs_pm25", "cluster", "krg"), ("aqs_pm25", "cluster", "lr"))
RATIO_CAP = 1.02  # section 16: the 95% CI of the paired ratio "not above 1.02"
EXIT_INCOMPLETE = 2
EXIT_INCOMPLETE_ALLOWED = 3
CATEGORIES = {"keep": "claim unchanged (the pseudo-deployment pool is indispensable in large gaps)",
              "partial": "partly recovered, the pseudo-deployment pool is more stable",
              "rewrite": "claim rewritten, for the authors to decide",
              "uncovered": "k = 4 but the upper end of the ratio interval is above 1.02: not covered by the prior reading, for the authors to decide"}


# ----------------------------------------------------------------------------- expected set and loading


def expected_deploys() -> dict[tuple[str, str], set[int]]:
    """Deployments of the E15 job list (make_jobs.make_e15_loo_jobs) per (dataset, scheme), in dataset x scheme order.

    The job list covers E15_LOO_DATASETS x SCHEMES over E12_OURS_RANGES; reading it from the jobs keeps the report
    on the definition the cloud ran.
    """
    out: dict[tuple[str, str], set[int]] = {}
    for j in make_e15_loo_jobs():
        out.setdefault((str(j.dataset), str(j.scheme)), set()).update(range(int(j.start), int(j.end)))

    def order(k: tuple[str, str]) -> tuple[int, int, str, str]:
        d, s = k
        return (E15_LOO_DATASETS.index(d) if d in E15_LOO_DATASETS else 99, SCHEMES.index(s) if s in SCHEMES else 99,
                d, s)

    return {k: out[k] for k in sorted(out, key=order)}


def _dirs_with(paths: Sequence[Path], datasets: Sequence[str]) -> list[Path]:
    """Run directories (or children of the paths) whose deploy.csv holds one of the datasets."""
    out = []
    for d in e10._find_dirs(list(paths), "deploy.csv"):
        try:
            names = set(pd.read_csv(d / "deploy.csv", usecols=["dataset"])["dataset"].astype(str))
        except (pd.errors.EmptyDataError, ValueError):
            names = set()
        if names & set(datasets) or not names:
            out.append(d)
    return out


@dataclass(frozen=True)
class Runs:
    """Targets, deployments, failures and configs of a set of run directories."""

    targets: pd.DataFrame
    deploy: pd.DataFrame
    failures: pd.DataFrame
    dirs: tuple[Path, ...]
    configs: tuple[dict[str, object], ...]


def load(paths: Sequence[Path], variants: Sequence[str]) -> Runs:
    """Read run directories of the E15 datasets (e10_local.load_runs), keeping the given variants.

    Args:
        paths: Run directories or their parents.
        variants: Variants to keep.

    Returns:
        The rows; empty frames if no directory has a deploy.csv.
    """
    names = sorted({d for d, _ in expected_deploys()})
    dirs = _dirs_with(paths, names)
    if not dirs:
        logger.warning("no deploy.csv under %s", [str(p) for p in paths])
        return Runs(pd.DataFrame(columns=list(e11.TARGET_COLUMNS)), pd.DataFrame(columns=KEY),
                    pd.DataFrame(columns=[*KEY, "error"]), (), ())
    t, dep, fails, read = e10.load_runs(dirs)
    t = t[t["variant"].isin(list(variants)) & t["dataset"].isin(names)].reset_index(drop=True)
    for df in (t, dep, fails):
        if len(df):
            df["deploy"] = df["deploy"].astype(np.int64)
    configs = []
    for d in read:
        try:
            configs.append(json.loads((d / "config.json").read_text()))
        except (OSError, json.JSONDecodeError):
            configs.append({})
    return Runs(t, dep, fails, tuple(read), tuple(configs))


def _keys(df: pd.DataFrame) -> set[tuple[str, str, int]]:
    if df.empty:
        return set()
    return {(str(a), str(b), int(c)) for a, b, c in zip(df["dataset"], df["scheme"], df["deploy"], strict=True)}


def _short(items: Sequence[object], n: int = 12) -> str:
    items = list(items)
    return ", ".join(str(x) for x in items[:n]) + (f" … ({len(items) - n} more)" if len(items) > n else "")


def _fmt_keys(keys: set[tuple[str, str, int]]) -> str:
    """Keys grouped per cell with deployment ranges."""
    per: dict[tuple[str, str], list[int]] = {}
    for d, s, i in keys:
        per.setdefault((d, s), []).append(i)
    return "; ".join(f"{e10._cell(d, s)} {e12r._ranges(sorted(v))}" for (d, s), v in sorted(per.items()))


def _sensor_sets(t: pd.DataFrame) -> dict[tuple[str, str, int, str, str], tuple[int, ...]]:
    """Sorted target sensors per (dataset, scheme, deploy, base, variant)."""
    if t.empty:
        return {}
    g = t.groupby(["dataset", "scheme", "deploy", "base", "variant"], sort=False)["sensor"]
    return {(str(k[0]), str(k[1]), int(k[2]), str(k[3]), str(k[4])): tuple(sorted(int(x) for x in v))
            for k, v in g}


def _split_hashes(configs: Sequence[dict[str, object]], section: str) -> dict[str, set[str]]:
    """Split file -> sha256 values recorded in the configs."""
    out: dict[str, set[str]] = {}
    for c in configs:
        sec = c.get(section) if isinstance(c, dict) else None
        sha = sec.get("splits_sha256") if isinstance(sec, dict) else None
        if isinstance(sha, dict):
            for f, h in sha.items():
                out.setdefault(str(f), set()).add(str(h))
    return out


def completeness(e15_root: Sequence[Path], e15: Runs, ours: Runs) -> list[str]:
    """Problems of the inputs against the E15 job list; an empty list means complete.

    Args:
        e15_root: The --e15 paths (block directories are looked for directly under them).
        e15: E15 rows.
        ours: --ours rows (gam_nt_global, t_gbm, loo_global_sc, loo_t_sc).

    Returns:
        One line per problem.
    """
    issues: list[str] = []
    want = {(d, s, i) for (d, s), v in expected_deploys().items() for i in v}
    want_ds = {k[0] for k in want}
    blocks = {Path(j.out_dir).name for j in make_e15_loo_jobs()}
    found = {d.name for d in e15.dirs}
    roots_have_blocks = any((Path(p) / b).is_dir() for p in e15_root for b in blocks)
    miss_blocks = sorted(blocks - found)
    if miss_blocks:
        issues.append(f"E15 missing blocks {len(miss_blocks)}/{len(blocks)}" + ("" if roots_have_blocks else
                      " (no block directory named after the job list under the input)") + f": {_short(miss_blocks)}")
    for name, runs, variants in (("E15", e15, E15_VARIANTS), ("--ours", ours, (*OURS_VARIANTS, *CHECK_VARIANTS))):
        have = _keys(runs.deploy)
        if runs.failures is not None and len(runs.failures):
            fk = _keys(runs.failures) & want
            if fk:
                issues.append(f"{name} failed deployments without a rerun ({len(fk)}): {_fmt_keys(fk)}")
        miss = want - have
        if miss:
            issues.append(f"{name} missing deployments {len(miss)}/{len(want)}: {_fmt_keys(miss)}")
        extra = {k for k in have - want if k[0] in want_ds}
        if extra and name == "E15":
            issues.append(f"E15 has deployments outside the job list ({len(extra)}, not tabulated): {_fmt_keys(extra)}")
        rows = _keys(runs.targets)
        present = runs.targets.groupby(KEY + ["base"])["variant"].agg(lambda v: set(map(str, v))) \
            if len(runs.targets) else pd.Series(dtype=object)
        lack: dict[str, set[tuple[str, str, int]]] = {}
        for k in sorted(have & want):
            for b in BASES:
                got = present.get((*k, b), set()) if k in rows else set()
                for v in variants:
                    if v not in got:
                        lack.setdefault(f"{b}·{v}", set()).add(k)
        for bv, ks in sorted(lack.items()):
            issues.append(f"{name} has the deployments but rows of {bv} missing {len(ks)} times: {_fmt_keys(ks)}")
    e15_have, ours_have = _keys(e15.deploy) & want, _keys(ours.deploy) & want
    if e15_have and e15_have - ours_have:
        issues.append(f"deployments in E15 but not in --ours ({len(e15_have - ours_have)}): {_fmt_keys(e15_have - ours_have)}")
    sets15, sets12 = _sensor_sets(e15.targets), _sensor_sets(ours.targets)
    bad_var: set[tuple[str, str, int]] = set()
    bad_ours: set[tuple[str, str, int]] = set()
    for k in sorted(e15_have):
        for b in BASES:
            s15 = {sets15.get((*k, b, v)) for v in E15_VARIANTS} - {None}
            if len(s15) > 1:
                bad_var.add(k)
            ref = sets12.get((*k, b, REF))
            if s15 and ref is not None and ref not in s15:
                bad_ours.add(k)
    if bad_var:
        issues.append(f"target sets of the E15 variants differ {len(bad_var)} times: {_fmt_keys(bad_var)}")
    if bad_ours:
        issues.append(f"target sets of E15 and --ours (`{REF}`) differ {len(bad_ours)} times: {_fmt_keys(bad_ours)}")
    h15, h12 = _split_hashes(e15.configs, "e15"), _split_hashes(ours.configs, "e12")
    diff = sorted(f for f in h15 if len(h15[f]) > 1 or (f in h12 and h12[f] != h15[f]) or len(h12.get(f, ())) > 1)
    if diff:
        issues.append(f"sha256 of the split files differs (within E15 or between E15 and --ours): {_short(diff)}")
    other = sorted({str(c.get('args', {}).get('splits_dir')) for c in e15.configs if isinstance(c.get('args'), dict)}
                   - {E12_SPLITS_DIR})
    if other:
        issues.append(f"E15 used split directories other than the frozen splits ({E12_SPLITS_DIR}): {_short(other)}")
    return issues


# ----------------------------------------------------------------------------- statistics


def geo_ratio(ratios: Sequence[float]) -> er.Interval:
    """Geometric mean and 95% CI of positive paired ratios: exp of the t interval of their logs.

    Args:
        ratios: Per-deployment ratios (non-finite and non-positive ones are dropped).

    Returns:
        Interval(geometric mean, lo, hi, n) on the ratio scale.
    """
    a = np.asarray(list(ratios), dtype=np.float64)
    a = a[np.isfinite(a) & (a > 0)]
    iv = er.t_interval(np.log(a))
    f = (lambda x: math.exp(x) if np.isfinite(x) else NAN)
    return er.Interval(f(iv.mean), f(iv.lo), f(iv.hi), iv.n)


@dataclass(frozen=True)
class RowStats:
    """Numbers of one variant in one cell (dataset x scheme x base)."""

    n: int
    n_nonfinite: int
    cov: er.Interval
    nominal: bool | None
    low: float
    width: float
    isc: float
    ratio: er.Interval
    ratio_arith: er.Interval


def row_stats(cell: pd.DataFrame, var: str, ref: str = REF) -> RowStats | None:
    """Statistics of var in one cell of per_deploy_metrics rows; None if var has no row.

    Args:
        cell: per_deploy_metrics rows of one cell (all variants, the reference included).
        var: Variant.
        ref: Reference of the paired interval-score ratio.

    Returns:
        RowStats (ratio intervals of var against ref over the common deployments).
    """
    sub = cell[cell["variant"] == var]
    if sub.empty:
        return None
    covs = sub["cov"].to_numpy(dtype=np.float64)
    fin = covs[np.isfinite(covs)]
    nominal, iv = e11._nominal(fin)
    pr = e11._paired(cell, var, ref, "is", "ratio") if (cell["variant"] == ref).any() else []
    return RowStats(n=int(fin.size), n_nonfinite=int(covs.size - fin.size), cov=iv,
                    nominal=(nominal if iv.n >= 2 else None),
                    low=float(np.mean(fin < e11.LOW_DEPLOY)) if fin.size else NAN,
                    width=e10._mean(sub["width"]), isc=e10._mean(sub["is"]),
                    ratio=geo_ratio(pr), ratio_arith=er.t_interval(pr))


def reading_category(k: int, ratio_ok: bool | None) -> str:
    """Category of section 16 for k nominal cells; ratio_ok = every reading cell's ratio CI upper <= 1.02."""
    if k <= 1:
        return "keep"
    if k <= 3:
        return "partial"
    if ratio_ok is None:
        raise ValueError("k = 4 needs ratio_ok")
    return "rewrite" if ratio_ok else "uncovered"


@dataclass(frozen=True)
class Reading:
    """The reading of section 16: k, the categories still possible, and per cell (stats, complete)."""

    k_known: int
    n_unknown: int
    categories: tuple[str, ...]
    cells: tuple[tuple[tuple[str, str, str], RowStats | None, RowStats | None, bool], ...]


def k_reading(stats: dict[tuple[str, str, str, str], RowStats], complete: dict[tuple[str, str, str], bool]
              ) -> Reading:
    """k and the possible categories over the four reading cells.

    Args:
        stats: (dataset, scheme, base, variant) -> RowStats.
        complete: (dataset, scheme, base) -> loo_nt_sc and gam_nt_global have every deployment of the job list.

    Returns:
        Reading; a cell that is not complete counts as unknown (k between k_known and k_known + n_unknown).
    """
    k, unknown, ratio_ok, cells = 0, 0, True, []
    for c in READ_CELLS:
        s, r = stats.get((*c, READ_VARIANT)), stats.get((*c, REF))
        ok = bool(complete.get(c, False)) and s is not None and s.nominal is not None
        cells.append((c, s, r, ok))
        if not ok:
            unknown += 1
            continue
        k += int(bool(s.nominal))
        if not (np.isfinite(s.ratio.hi) and s.ratio.hi <= RATIO_CAP + 1e-12):
            ratio_ok = False
    cats: list[str] = []
    for kk in range(k, k + unknown + 1):
        if kk < 4:
            cats.append(reading_category(kk, None))
        elif unknown == 0:
            cats.append(reading_category(kk, ratio_ok))
        else:
            cats += ["uncovered"] if ratio_ok is False else ["rewrite", "uncovered"]
    return Reading(k, unknown, tuple(dict.fromkeys(cats)), tuple(cells))


# ----------------------------------------------------------------------------- report


TABLE_HEADER = ["approach", "variant", "deployments", "mean coverage % [95% CI]", "nominal", "deployments < 85% %", "interval-score ratio ÷ `gam_nt_global` geometric mean [95% CI] (pairs)",
                 "ratio vs 1", "mean width", "mean interval score", "source"]
CSV_COLUMNS = ["dataset", "scheme", "base", "variant", "source", "n_deploy", "n_expected", "n_cov_nonfinite",
               "cov_mean", "cov_lo", "cov_hi", "nominal", "low85_share", "is_ratio_gm", "is_ratio_gm_lo",
               "is_ratio_gm_hi", "is_ratio_n", "is_ratio_verdict", "is_ratio_am", "is_ratio_am_lo", "is_ratio_am_hi",
               "width_mean", "is_mean"]


def _ratio_text(s: RowStats, var: str) -> str:
    if var == REF:
        return "1 (itself)"
    return e10._mean_ci(s.ratio, 1.0, 3) + (f" ({s.ratio.n})" if s.ratio.n else "")


def _source(var: str) -> str:
    return "E15" if var in E15_VARIANTS else "E12"


def _cells() -> list[tuple[str, str, str]]:
    """(dataset, scheme, base) of the job list, in job-list order."""
    return [(d, s, b) for (d, s) in expected_deploys() for b in BASES]


def _pdm(t: pd.DataFrame) -> pd.DataFrame:
    cols = ["dataset", "scheme", "base", "variant", "deploy", "cov", "width", "is"]
    if t.empty:
        return pd.DataFrame(columns=cols)
    return e11.per_deploy_metrics(t)[cols]


def _in_list(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of deployments in the E15 job list."""
    if df.empty:
        return df
    want = expected_deploys()
    keep = [int(i) in want.get((str(d), str(s)), set()) for d, s, i in zip(df["dataset"], df["scheme"], df["deploy"],
                                                                          strict=True)]
    return df[np.asarray(keep, dtype=bool)]


def compute(e15: Runs, ours: Runs) -> tuple[pd.DataFrame, dict[tuple[str, str, str, str], RowStats],
                                             dict[tuple[str, str, str], bool], list[str], list[list[object]]]:
    """Per-deployment metrics of both inputs, the statistics per cell x variant, completeness of the reading cells,
    non-finite coverage problems and the reconciliation rows (largest cell-level differences of CHECK_VARIANTS).

    Returns:
        (pdm of the table rows, stats, complete, problems, reconciliation rows).
    """
    p15 = _in_list(_pdm(e15.targets))
    p12 = _in_list(_pdm(ours.targets))
    pdm = pd.concat([p15[p15["variant"].isin(list(E15_VARIANTS))], p12[p12["variant"].isin(list(OURS_VARIANTS))]],
                    ignore_index=True)
    want = expected_deploys()
    stats: dict[tuple[str, str, str, str], RowStats] = {}
    complete: dict[tuple[str, str, str], bool] = {}
    problems: list[str] = []
    for c in _cells():
        cell = e11._cell_rows(pdm, *c)
        for v in ROW_ORDER:
            s = row_stats(cell, v)
            if s is not None:
                stats[(*c, v)] = s
                if s.n_nonfinite:
                    problems.append(f"{e12r._cname(c)} `{v}`: coverage of {s.n_nonfinite} deployment(s) is not finite (left out of the mean)")
        n_exp = len(want[(c[0], c[1])])
        complete[c] = all(len(set(cell[cell["variant"] == v]["deploy"])) == n_exp for v in (READ_VARIANT, REF))
    recon: list[list[object]] = []
    for v in CHECK_VARIANTS:
        d = {"n": 0, "cov": 0.0, "low": 0.0, "width": 0.0, "is": 0.0, "cells": 0}
        for c in _cells():
            a = row_stats(e11._cell_rows(p15, *c), v)
            b = row_stats(e11._cell_rows(p12, *c), v)
            if a is None or b is None:
                continue
            d["cells"] += 1
            d["n"] = max(d["n"], abs(a.n - b.n))
            d["cov"] = max(d["cov"], abs(a.cov.mean - b.cov.mean) * 100.0)
            d["low"] = max(d["low"], abs(a.low - b.low) * 100.0)
            d["width"] = max(d["width"], abs(a.width / b.width - 1.0))
            d["is"] = max(d["is"], abs(a.isc / b.isc - 1.0))
        recon.append([f"`{v}`", d["cells"], d["n"], f"{d['cov']:.4f}", f"{d['low']:.4f}", f"{d['width']:.2e}",
                      f"{d['is']:.2e}"])
    return pdm, stats, complete, problems, recon


def _csv_rows(stats: dict[tuple[str, str, str, str], RowStats]) -> pd.DataFrame:
    want = expected_deploys()
    rows = []
    for c in _cells():
        for v in ROW_ORDER:
            s = stats.get((*c, v))
            base = {"dataset": c[0], "scheme": c[1], "base": c[2], "variant": v, "source": _source(v),
                    "n_expected": len(want[(c[0], c[1])])}
            if s is None:
                rows.append({**base, "n_deploy": 0})
                continue
            rows.append({**base, "n_deploy": s.n, "n_cov_nonfinite": s.n_nonfinite, "cov_mean": s.cov.mean,
                         "cov_lo": s.cov.lo, "cov_hi": s.cov.hi, "nominal": s.nominal, "low85_share": s.low,
                         "is_ratio_gm": 1.0 if v == REF else s.ratio.mean,
                         "is_ratio_gm_lo": NAN if v == REF else s.ratio.lo,
                         "is_ratio_gm_hi": NAN if v == REF else s.ratio.hi, "is_ratio_n": s.ratio.n,
                         "is_ratio_verdict": "" if v == REF else e12r.verdict(s.ratio, 1.0),
                         "is_ratio_am": s.ratio_arith.mean, "is_ratio_am_lo": s.ratio_arith.lo,
                         "is_ratio_am_hi": s.ratio_arith.hi, "width_mean": s.width, "is_mean": s.isc})
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def _table_lines(stats: dict[tuple[str, str, str, str], RowStats]) -> list[str]:
    want = expected_deploys()
    lines: list[str] = []
    for c in _cells():
        n_exp = len(want[(c[0], c[1])])
        lines += [f"### {e12r._cname(c)} (job list: {n_exp} deployments)", ""]
        rows = []
        for v in ROW_ORDER:
            s = stats.get((*c, v))
            if s is None:
                rows.append([ROW_LABELS[v], f"`{v}`", "no result", *(["—"] * 7), _source(v)])
                continue
            rows.append([ROW_LABELS[v], f"`{v}`", s.n, e10._mean_ci(s.cov, 100.0, 1), e12r._yn(s.nominal),
                         e10._pct(s.low), _ratio_text(s, v), "—" if v == REF else e12r.verdict(s.ratio, 1.0),
                         e10._g(s.width), e10._g(s.isc), _source(v)])
        lines += er.md_table(TABLE_HEADER, rows, "llrrlrrlrrl")
    return lines


def _reading_lines(rd: Reading) -> list[str]:
    head = (f"k so far {rd.k_known} ({4 - rd.n_unknown} of 4 cells decided)" if rd.n_unknown else f"k = {rd.k_known}")
    if len(rd.categories) == 1:
        res = f"**Falls in: {CATEGORIES[rd.categories[0]]}.**"
    else:
        res = ("**Cannot be decided yet**: k may lie in " + f"{rd.k_known}–{rd.k_known + rd.n_unknown}, and may fall in "
               + " / ".join(f"“{CATEGORIES[c]}”" for c in rd.categories) + ".")
    lines = [f"Cells where `{READ_VARIANT}` is nominal (mean coverage ≥ 89% and upper end of the t interval ≥ 90%): {head}. {res}", "",
             ("Reading (section 16, fixed in advance): k ≤ 1 claim unchanged; k = 2 or 3 partly recovered, the pseudo-deployment pool more stable; k = 4 and the upper end of the 95% interval "
              f"of the interval-score ratio (`{READ_VARIANT}` ÷ `{REF}`) ≤ {RATIO_CAP:g} in all four cells: claim rewritten, for the authors to decide; k = 4 with a cell whose upper end is > "
              f"{RATIO_CAP:g}: a case the reading does not cover. A cell counts as decided only when `{READ_VARIANT}` and `{REF}` both have all deployments of the job list."), ""]
    rows = []
    for c, s, r, ok in rd.cells:
        if s is None:
            rows.append([e12r._cname(c), "no result", "—", "—", "—", "—", "—", "—", "no"])
            continue
        rows.append([e12r._cname(c), s.n, e10._mean_ci(s.cov, 100.0, 1), e12r._yn(s.nominal), e10._pct(s.low),
                     e10._pct(r.low) if r is not None else "—", e10._mean_ci(s.ratio, 1.0, 3),
                     ("yes" if np.isfinite(s.ratio.hi) and s.ratio.hi <= RATIO_CAP + 1e-12 else "no"),
                     "yes" if ok else "no"])
    lines += er.md_table(["cell", f"`{READ_VARIANT}` deployments", "mean coverage % [95% CI]", "nominal",
                          f"deployments < 85% % (`{READ_VARIANT}`)", f"deployments < 85% % (`{REF}`)",
                          "interval-score ratio geometric mean [95% CI]", f"upper end ≤ {RATIO_CAP:g}", "this cell is decided"], rows, "lrrlrrrll")
    return lines


def write_report(e15_paths: Sequence[Path], ours_paths: Sequence[Path], out: Path, allow_incomplete: bool,
                 command: str) -> int:
    """Write the report (and the CSV when the tables are written).

    Args:
        e15_paths: E15 output directories or their parents.
        ours_paths: e12_ours output directories or their parents.
        out: Markdown path; the CSV is out with suffix .csv.
        allow_incomplete: Write the tables even when the inputs are incomplete.
        command: The command line, written into the report.

    Returns:
        Exit code: 0 complete, EXIT_INCOMPLETE, or EXIT_INCOMPLETE_ALLOWED.
    """
    e15 = load(e15_paths, E15_VARIANTS)
    ours = load(ours_paths, (*OURS_VARIANTS, *CHECK_VARIANTS))
    issues = completeness(e15_paths, e15, ours)
    _, stats, complete, problems, recon = compute(e15, ours)
    issues += problems
    out.parent.mkdir(parents=True, exist_ok=True)
    tag = "complete" if not issues else "**INCOMPLETE**"
    lines = [f"# E15 results: location scales on the leave-one-out pool (`plan/E13_design.md` section 16){'' if not issues else ' — INCOMPLETE'}", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}, command: `{command}`.", "",
             (f"Inputs: E15 {len(e15.dirs)} directories ({e12r._roots(list(e15.dirs))}), --ours {len(ours.dirs)} "
              f"directories ({e12r._roots(list(ours.dirs))}). Job list: {len(expected_deploys())} cells "
              f"(network × hold-out), {sum(len(v) for v in expected_deploys().values())} deployments."), "",
             f"## 0. Completeness: {tag}", ""]
    lines += [f"- {x}" for x in issues] if issues else ["No problems.", ""]
    lines.append("")
    if issues and not allow_incomplete:
        lines += ["Input incomplete, no table produced (add `--allow-incomplete` to produce it anyway).", ""]
        out.write_text("\n".join(lines))
        logger.error("incomplete (%d problems); no tables; -> %s", len(issues), out)
        return EXIT_INCOMPLETE
    rd = k_reading(stats, complete)
    note = " (input incomplete: the numbers in the tables are computed from the deployments present only)" if issues else ""
    lines += [f"## 1. Reading written beforehand{note}", "", *_reading_lines(rd)]
    lines += [f"## 2. Ablation rows (each cell × predictor, nominal 90%){note}", "",
              ("Mean coverage is the mean of the deployment-level pooled coverage with "
               "its t 95% interval; nominal = mean ≥ 89% and interval upper end ≥ 90%; "
               "interval-score ratios are paired by deployment and reported as the "
               "geometric mean with the t 95% interval on the log scale (the CSV also has "
               "the arithmetic mean); 'ratio vs 1' follows `e12_report.verdict`. The five "
               "`loo_*` rows come from E15, `gam_nt_global` and `t_gbm` from --ours."), "", *_table_lines(stats)]
    lines += ["## 3. Check: rows present on both sides (check only; the tables use those of E15)", "",
              *er.md_table(["variant", "cells on both sides", "largest difference in deployments", "largest difference in mean coverage (percentage points)", "largest difference in share < 85% (percentage points)",
                            "largest relative difference in mean width", "largest relative difference in mean interval score"], recon, "lrrrrrr")]
    out.write_text("\n".join(lines))
    _csv_rows(stats).to_csv(out.with_suffix(".csv"), index=False)
    logger.info("reading: k_known=%d unknown=%d -> %s", rd.k_known, rd.n_unknown, ", ".join(rd.categories))
    logger.info("report -> %s (+ .csv)%s", out, " INCOMPLETE" if issues else "")
    return EXIT_INCOMPLETE_ALLOWED if issues else 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("report", help="write the E15 report")
    r.add_argument("--e15", type=Path, nargs="+", required=True, help="e15_loo_scale.py output dirs or parents")
    r.add_argument("--ours", type=Path, nargs="+", required=True, help="e12_ours.py output dirs or parents")
    r.add_argument("--out", type=Path, required=True, help="markdown report; the CSV gets the same stem")
    r.add_argument("--allow-incomplete", action="store_true", help="write the tables even if inputs are incomplete")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments and write the report.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        The exit code of write_report.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    args = _parse_args(argv)
    command = "python -I code/e15_report.py " + " ".join(shlex.quote(a) for a in (argv if argv is not None
                                                                                   else sys.argv[1:]))
    return write_report(args.e15, args.ours, args.out, args.allow_incomplete, command)


if __name__ == "__main__":
    sys.exit(main())
