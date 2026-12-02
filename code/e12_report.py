"""E12 report: same-machine main table, ablation and reconciliation from the existing CSV files (no experiment is run).

Inputs (read only; every path may be missing or empty, the tables concerned then say "no result"):
* --ours-full: code/e11_dev.py output of E11 on every reporting deployment (targets.csv, deploy.csv; 14 variants).
* --ours-abl: code/e12_ours.py output (targets.csv, deploy.csv; 14 E11 variants + 9 ablation variants) on the first
  50 reporting deployments of every cell (aqs_pm25 20), one directory per block, or their parent.
* --cheap, --heavy: code/e12_opponents.py cheap / heavy output (metrics.csv, sites.csv, deploy.csv, e12_splits.json,
  formats of code/uk_e7.py and code/uk_e7_heavy.py), one directory per block, or their parent.
* --status-dir: cloud_status of cloud/run_pool_mem.py (mem.tsv), optional.

Only the reporting deployments (cloud/make_jobs.py FULL_RANGES) are used. Definitions are those of
code/e11_dev.py and code/e11_vs_opponents.py, imported: per-deployment numbers by e11_dev.per_deploy_metrics
(E11 / E12 variants) and e11_vs_opponents.opponent_frame (opponents); nominal = mean >= 89% and t 95% CI upper >= 90%
(e11_dev._nominal); paired ratios and differences per deployment with a t 95% CI (uk_e7_report.t_interval).

Sections: 0 reconciliation (a ours-abl vs ours-full row by row, b ours_m / ours_pac vs g / pac, c loo_global_sc vs
scp_b, d target sets, e completeness); 1 main table per dataset x hold-out x base; 2 summary and the readings
written in advance (plan/E12_design.md 3.3); 3 ablation table and its four readings (plan/E12_design.md 3.4, 8);
4 location level; 5 run statistics from mem.tsv. Method and variant names are the code names.

Run (from the project root):
    .venv/bin/python -I code/e12_report.py --ours-full runs/e11_full \
    --ours-abl runs/e12_ours --cheap runs/e12_cheap --heavy runs/e12_heavy --out evidence/E12_results.md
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
from dataclasses import dataclass, field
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
import e11_vs_opponents as vo
import e12_ours as e12o
import uk_e7_report as er
from make_jobs import E12_OPP_RANGES, E12_OURS_RANGES, FULL_RANGES, SCHEMES, heavy_method_set

__all__ = [
    "ABLATION_ROWS",
    "MAIN_OURS",
    "CheckResult",
    "Sources",
    "ablation_rows",
    "check_a",
    "check_b_deploy",
    "check_target_cov",
    "completeness",
    "load_sources",
    "main",
    "reading_rows",
    "target_set_rows",
    "verdict",
    "write_report",
]

logger = logging.getLogger(__name__)

NAN = float("nan")
FROZEN_M = vo.FROZEN_M  # t_gbm
FROZEN_PAC = vo.FROZEN_PAC  # pac_n
MAIN_OURS = ("g", "n_match", "t_gbm", "t_gbm_l4", "pac", "pac_n")
BASES = e11.BASES
ENV_DATASETS = e11.ENV_DATASETS
SELECT_SCHEMES = e11.SELECT_SCHEMES
DATASETS = e11.DATASETS
KEY = ["dataset", "scheme", "deploy"]
ROW_KEY = [*KEY, "sensor", "base", "variant"]
GBM_VARIANTS = ("t_level", "t_gbm", "t_gbm_l4", "pac_t")
NON_GBM_VARIANTS = tuple(v for v in e11.VARIANTS if v not in GBM_VARIANTS)
ABL_VARIANTS = (*e11.VARIANTS, *e12o.OUTPUT_VARIANTS)
# (variant, pool, scale, calibration) in the order of the ablation table (task of 2026-11-11, plan/E12_design.md 2.3, 8)
ABLATION_ROWS: tuple[tuple[str, str, str, str], ...] = (
    ("loo_global_sc", "leave-one-out", "none", "global, equal-weight pooling (= SCP-b)"),
    ("loo_t_sc", "leave-one-out", "time factor", "global, equal-weight pooling (standard locally adaptive conformal)"),
    ("loo_global", "leave-one-out", "none", "global, unit-weighted with atom"),
    ("loo_t", "leave-one-out", "time factor", "global, unit-weighted with atom"),
    ("gamma_global", "Γ", "none", "global"),
    ("g_sc", "Γ", "none", "matched, equal-weight pooling"),
    ("g", "Γ", "none", "matched, unit-weighted with atom"),
    ("n_match", "Γ", "location difficulty", "matched"),
    ("gam_t_global", "Γ", "time factor", "global"),
    ("gam_t_match", "Γ", "time factor", "matched"),
    ("gam_nt_global", "Γ", "location difficulty + time factor", "global"),
    ("t_gbm_sc", "Γ", "location difficulty + time factor", "matched, equal-weight pooling"),
    ("t_gbm", "Γ", "location difficulty + time factor", "matched, unit-weighted with atom (main method)"),
    ("t_gbm_l4", "Γ", "location difficulty + time factor", "matched with location"),
)
# Time-adaptive opponents of plan/E12_design.md 3.3 (LSCP-JX, the SW family incl. naive_snap); every "norm" row of an
# opponent counts as well.
TIME_ADAPTIVE = ("lscp_jx", "lscp_jx_dist", "sw_snap_local", "sw_snap_global", "sw_pool_local", "gscp_snap_global",
                 "slscp_snap_global", "naive_snap")
MIN_NOMINAL_CELLS = 16  # plan/E12_design.md 3.3: t_gbm nominal in >= 16 of the 20 environment cells
A_REL_TOL = 1e-9  # a: same platform, same code -> identical values (targets.csv has 10 significant digits)
B_REL_TOL = vo.REL_TOL  # b, c deployment level: 1e-6 relative
CHEAP_CHECK = (("g", "ours_m"), ("pac", "ours_pac"))


# ----------------------------------------------------------------------------- reading


@dataclass(frozen=True)
class OursData:
    """Output of e11_dev.py / e12_ours.py runs (report split only)."""

    targets: pd.DataFrame
    deploy: pd.DataFrame
    failures: pd.DataFrame
    dirs: tuple[Path, ...] = ()
    configs: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class Sources:
    """The four inputs."""

    full: OursData
    abl: OursData
    cheap: er.GroupData
    heavy: er.GroupData
    site_cov: pd.DataFrame = field(default_factory=pd.DataFrame)


def _report_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the reporting deployments (FULL_RANGES)."""
    if df.empty or "dataset" not in df.columns:
        return df
    return df[vo.in_split(df["dataset"], df["deploy"], "report")].reset_index(drop=True)


def load_ours(paths: Sequence[Path], variants: Sequence[str] | None = None) -> OursData:
    """Read e11_dev / e12_ours run directories (or parents); empty frames when there is none.

    Args:
        paths: Run directories or their parents.
        variants: Variants to keep (None: all).

    Returns:
        The report-split rows.
    """
    paths = [Path(p) for p in paths]
    try:
        t, dep, fails, dirs = e10.load_runs(paths)
    except FileNotFoundError as exc:
        logger.warning("%s", exc)
        empty = pd.DataFrame(columns=list(e11.TARGET_COLUMNS))
        return OursData(empty, pd.DataFrame(columns=KEY), pd.DataFrame(columns=[*KEY, "error"]))
    if variants is not None and len(t):
        t = t[t["variant"].isin(list(variants))]
    return OursData(_report_rows(t), _report_rows(dep), _report_rows(fails), tuple(dirs),
                    tuple(vo._read_configs(dirs)))


def read_site_cov(dirs: Sequence[Path], methods: Sequence[str]) -> pd.DataFrame:
    """Per-target coverage columns cov__<base>__<method>__abs of the cheap group's sites.csv (report split).

    Args:
        dirs: Cheap-group output directories.
        methods: Methods (ours_m, ours_pac, scp_b).

    Returns:
        Columns dataset, scheme, deploy, sensor and the coverage columns found (first directory wins).
    """
    want = {f"cov__{b}__{m}__abs" for b in BASES for m in methods}
    parts = []
    for d in dirs:
        p = Path(d) / "sites.csv"
        if not p.is_file():
            continue
        try:
            s = pd.read_csv(p, usecols=lambda c: c in {*KEY, "sensor", *want})
        except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
            logger.warning("cannot read %s (%s)", p, exc)
            continue
        if set(KEY) <= set(s.columns) and len(s):
            parts.append(s)
    if not parts:
        return pd.DataFrame(columns=[*KEY, "sensor"])
    out = pd.concat(parts, ignore_index=True).drop_duplicates([*KEY, "sensor"])
    out["deploy"] = out["deploy"].astype(np.int64)
    return _report_rows(out)


def load_sources(full: Sequence[Path], abl: Sequence[Path], cheap: Sequence[Path], heavy: Sequence[Path]) -> Sources:
    """Read the four inputs (report split)."""
    f = load_ours(full)
    a = load_ours(abl)
    c = er.read_group("cheap", [Path(p) for p in cheap]) if cheap else er.GroupData(kind="cheap")
    h = er.read_group("heavy", [Path(p) for p in heavy]) if heavy else er.GroupData(kind="heavy")
    c = _split_group(c)
    h = _split_group(h)
    cov = read_site_cov(c.dirs, [m for _v, m in CHEAP_CHECK] + ["scp_b"])
    return Sources(f, a, c, h, cov)


def _split_group(g: er.GroupData) -> er.GroupData:
    """The group restricted to the reporting deployments."""
    return er.GroupData(kind=g.kind, dirs=g.dirs, skipped=g.skipped, metrics=_report_rows(g.metrics),
                        sites=_report_rows(g.sites), deploy=_report_rows(g.deploy), failures=_report_rows(g.failures),
                        configs=g.configs)


# ----------------------------------------------------------------------------- section 0: reconciliation


@dataclass(frozen=True)
class CheckResult:
    """One reconciliation item.

    Attributes:
        item: Short name (a, b, c, ...).
        what: What is compared.
        n: Rows (or deployments, targets) compared.
        max_abs: Largest absolute difference over the values finite on both sides.
        max_rel: Largest relative difference |x - y| / |y|.
        bad: Rows that fail the item's criterion (NaN / inf pattern differs, count differs, beyond tolerance).
        passed: True / False; None when nothing was compared.
        note: Criterion and remarks.
    """

    item: str
    what: str
    n: int
    max_abs: float
    max_rel: float
    bad: int
    passed: bool | None
    note: str = ""


def compare_values(x: np.ndarray, y: np.ndarray, rel_tol: float) -> tuple[float, float, int]:
    """Largest absolute and relative difference, and the number of rows beyond the tolerance.

    Equal values (including equal infinities) and two NaN agree; NaN against a number or inf against a finite value
    is a mismatch.

    Args:
        x: Values of the first source.
        y: Values of the reference source.
        rel_tol: Relative tolerance on the finite pairs (|x - y| <= rel_tol |y|; 0 <= rel_tol when y = 0).

    Returns:
        (max_abs, max_rel, n_bad); max_abs and max_rel are 0 when no finite pair exists.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    fin = np.isfinite(x) & np.isfinite(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        diff = np.where(fin, np.abs(x - y), 0.0)
        rel = np.where(fin & ~same, np.where(y != 0, diff / np.abs(y), np.inf), 0.0)
    bad = (~same & ~fin) | (fin & (rel > rel_tol))
    return (float(diff.max()) if diff.size else 0.0, float(rel.max()) if rel.size else 0.0, int(bad.sum()))


def check_a(full_t: pd.DataFrame, abl_t: pd.DataFrame, rel_tol: float = A_REL_TOL) -> list[CheckResult]:
    """Item a: the 14 E11 variants of --ours-abl against --ours-full, row by row (cov, width, is).

    Args:
        full_t: targets.csv rows of --ours-full.
        abl_t: targets.csv rows of --ours-abl.
        rel_tol: Relative tolerance.

    Returns:
        Two results: the variants without GBM and the GBM variants.
    """
    out = []
    for label, group in (("variants without GBM", NON_GBM_VARIANTS), ("variants with GBM", GBM_VARIANTS)):
        a = abl_t[abl_t["variant"].isin(list(group))]
        f = full_t[full_t["variant"].isin(list(group))]
        what = f"a. `--ours-abl` vs `--ours-full`, {label} ({', '.join(group)}): cov, width, is row by row"
        if a.empty or f.empty:
            out.append(CheckResult("a", what, 0, NAN, NAN, 0, None, "no result"))
            continue
        j = a[[*ROW_KEY, "cov", "width", "is"]].merge(f[[*ROW_KEY, "cov", "width", "is"]], on=ROW_KEY, how="left",
                                                       suffixes=("", "_f"), indicator=True)
        lost = int((j["_merge"] == "left_only").sum())
        j = j[j["_merge"] == "both"]
        mabs, mrel, bad = 0.0, 0.0, 0
        for c in ("cov", "width", "is"):
            x, y, z = compare_values(j[c].to_numpy(), j[f"{c}_f"].to_numpy(), rel_tol)
            mabs, mrel, bad = max(mabs, x), max(mrel, y), bad + z
        note = f"relative tolerance {rel_tol:g}; values beyond the tolerance or with a NaN/∞ mismatch: {bad}"
        if lost:
            note += f"; rows not found in `--ours-full`: {lost} (counted as failed)"
        out.append(CheckResult("a", what, len(j), mabs, mrel, bad + lost, len(j) > 0 and bad == 0 and lost == 0, note))
    return out


def check_b_deploy(ours: pd.DataFrame, opp: pd.DataFrame, var: str, method: str, item: str,
                   rel_tol: float = B_REL_TOL) -> list[CheckResult]:
    """Deployment level: pooled coverage and interval score of an E11 / E12 variant against a cheap-group method.

    Args:
        ours: vo.e11_frame rows (any variants).
        opp: vo.opponent_frame rows of the cheap group.
        var: Our variant.
        method: Cheap-group method (score abs, predictor = base).
        item: Item letter.
        rel_tol: Relative tolerance.

    Returns:
        Two results (coverage, interval score).
    """
    a = ours[ours["method"] == var][[*KEY, "base", "cov", "is"]]
    b = opp[(opp["method"] == method) & (opp["score"] == "abs") & (opp["predictor"].isin(list(BASES)))]
    b = b[[*KEY, "predictor", "cov", "is"]].rename(columns={"predictor": "base"})
    j = a.merge(b, on=[*KEY, "base"], suffixes=("", "_c"))
    out = []
    for col, name in (("cov", "deployment pooled coverage"), ("is", "deployment interval score")):
        what = f"{item}. `{var}` vs cheap group `{method}` (abs; krg, lr): {name}, per deployment"
        if j.empty:
            out.append(CheckResult(item, what, 0, NAN, NAN, 0, None, "no result"))
            continue
        mabs, mrel, bad = compare_values(j[col].to_numpy(), j[f"{col}_c"].to_numpy(), rel_tol)
        out.append(CheckResult(item, what, len(j), mabs, mrel, bad, bad == 0,
                               f"relative tolerance {rel_tol:g}; deployments beyond it: {bad}"))
    return out


def check_target_cov(t: pd.DataFrame, site_cov: pd.DataFrame, var: str, method: str, item: str) -> CheckResult:
    """Per-target coverage of a variant (targets.csv) against cov__<base>__<method>__abs of the cheap sites.csv.

    sites.csv has 6 significant digits, so a target agrees when round(cov n_pairs) is the same on both sides and
    both are NaN or both are not (the criterion of e10_local._e7_check).

    Args:
        t: targets.csv rows.
        site_cov: read_site_cov rows.
        var: Our variant.
        method: Cheap-group method.
        item: Item letter.

    Returns:
        The result (n = targets compared, bad = targets whose covered count differs).
    """
    what = f"{item}. `{var}` (targets.csv) vs cheap `{method}` (sites.csv `cov__<base>__{method}__abs`): per-target cov"
    rows = []
    for base in BASES:
        col = f"cov__{base}__{method}__abs"
        if col not in site_cov.columns:
            continue
        mine = t[(t["variant"] == var) & (t["base"] == base)][[*KEY, "sensor", "cov", "n_pairs"]]
        j = mine.merge(site_cov[[*KEY, "sensor", col]].rename(columns={col: "cov_c"}), on=[*KEY, "sensor"])
        rows.append(j)
    j = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if j.empty:
        return CheckResult(item, what, 0, NAN, NAN, 0, None, "no result")
    a, b = j["cov"].to_numpy(dtype=float), j["cov_c"].to_numpy(dtype=float)
    n = j["n_pairs"].to_numpy(dtype=float)
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    bad = nan_a != nan_b
    both = ~nan_a & ~nan_b
    bad[both] = np.rint(a[both] * n[both]) != np.rint(b[both] * n[both])
    mabs, mrel, _ = compare_values(a, b, math.inf)
    return CheckResult(item, what, len(j), mabs, mrel, int(bad.sum()), not bad.any(),
                       "criterion: equal covered counts round(cov × number of valid pairs) (sites.csv has 6 "
                       f"significant digits); targets with different counts: {int(bad.sum())}")


def _sets(df: pd.DataFrame) -> dict[tuple[str, str, int], frozenset[int]]:
    """Sensor set of every deployment."""
    if df.empty or not {*KEY, "sensor"} <= set(df.columns):
        return {}
    u = df[[*KEY, "sensor"]].drop_duplicates()
    return {(str(a), str(b), int(c)): frozenset(g["sensor"].astype(int)) for (a, b, c), g in
            u.groupby(KEY, sort=False)}


def target_set_rows(src: Sources) -> tuple[CheckResult, list[list[object]]]:
    """Item d: the target set of every deployment in the sources that have it.

    The reference is the first source that has the deployment, in the order ours-full, ours-abl, cheap (sites.csv),
    heavy (sites.csv).

    Returns:
        (result: n = deployments found in at least two sources, bad = deployments whose sets differ; rows of the
        differing deployments: dataset · scheme, deployment, sources, differences).
    """
    named = [("ours-full", _sets(src.full.targets)), ("ours-abl", _sets(src.abl.targets)),
             ("cheap", _sets(src.cheap.sites)), ("heavy", _sets(src.heavy.sites))]
    keys = sorted(set().union(*(s.keys() for _n, s in named)), key=lambda k: (DATASETS.index(k[0])
                  if k[0] in DATASETS else 99, k[0], SCHEMES.index(k[1]) if k[1] in SCHEMES else 9, k[2]))
    n, rows = 0, []
    for k in keys:
        have = [(name, s[k]) for name, s in named if k in s]
        if len(have) < 2:
            continue
        n += 1
        ref_name, ref = have[0]
        diffs = [f"{name}: {len(ref - v)} fewer than {ref_name}, {len(v - ref)} more" for name, v in have[1:] if v != ref]
        if diffs:
            rows.append([e10._cell(k[0], k[1]), k[2], ", ".join(nm for nm, _v in have), "; ".join(diffs)])
    res = CheckResult("d", "d. Target sets of the four sources (target sensors of each deployment)", n, NAN, NAN, len(rows),
                      None if n == 0 else not rows, f"deployments in ≥ 2 sources: {n}; sets differ: {len(rows)}")
    return res, rows


def _ranges(values: Sequence[int]) -> str:
    """Integers as compact ranges: 30–49, 52."""
    v = sorted({int(x) for x in values})
    if not v:
        return "—"
    parts, lo, prev = [], v[0], v[0]
    for x in v[1:] + [None]:  # type: ignore[list-item]
        if x is not None and x == prev + 1:
            prev = x
            continue
        parts.append(f"{lo}–{prev}" if prev > lo else f"{lo}")
        if x is not None:
            lo = prev = x
    return ", ".join(parts)


def _keys(df: pd.DataFrame) -> set[tuple[str, str, int]]:
    """(dataset, scheme, deploy) of a frame."""
    if df.empty or not set(KEY) <= set(df.columns):
        return set()
    u = df[KEY].drop_duplicates()
    return {(str(a), str(b), int(c)) for a, b, c in u.itertuples(index=False, name=None)}


def _incomplete_abl(t: pd.DataFrame) -> dict[tuple[str, str, int], set[str]]:
    """Deployments of --ours-abl whose targets lack some of the 23 variants (union over the bases), with the missing
    variants."""
    if t.empty:
        return {}
    have = t[[*KEY, "variant"]].drop_duplicates().groupby(KEY, sort=False)["variant"].agg(set)
    out = {}
    for (a, b, c), vs in have.items():
        miss = set(ABL_VARIANTS) - set(map(str, vs))
        if miss:
            out[(str(a), str(b), int(c))] = miss
    return out


def _incomplete_heavy(dep: pd.DataFrame) -> dict[tuple[str, str, int], set[str]]:
    """Heavy deployments whose groups (union over the deploy.csv rows) lack some of heavy_method_set(dataset)."""
    if dep.empty or "groups" not in dep.columns:
        return {}
    out: dict[tuple[str, str, int], set[str]] = {}
    for (a, b, c), g in dep.groupby(KEY, sort=False):
        got = {x for s in g["groups"].astype(str) for x in s.split()}
        miss = set(heavy_method_set(str(a))) - got
        if miss:
            out[(str(a), str(b), int(c))] = miss
    return out


def completeness(src: Sources) -> tuple[list[CheckResult], list[list[object]]]:
    """Item e: every expected deployment present (deploy.csv), with all variants (ours-abl) or method groups (heavy).

    Expected: ours-full FULL_RANGES, ours-abl E12_OURS_RANGES, cheap and heavy E12_OPP_RANGES; three schemes, the
    seven datasets.

    Returns:
        (one result per source, rows per source x dataset x scheme with something missing or failed).
    """
    spec = [("ours-full", FULL_RANGES, _keys(src.full.deploy), {}, _keys(src.full.failures)),
            ("ours-abl", E12_OURS_RANGES, _keys(src.abl.deploy), _incomplete_abl(src.abl.targets),
             _keys(src.abl.failures)),
            ("cheap", E12_OPP_RANGES, _keys(src.cheap.deploy), {}, _keys(src.cheap.failures)),
            ("heavy", E12_OPP_RANGES, _keys(src.heavy.deploy), _incomplete_heavy(src.heavy.deploy),
             _keys(src.heavy.failures))]
    results, rows = [], []
    for name, ranges, got, partial, failed in spec:
        n_exp = n_miss = n_part = 0
        for ds, (lo, hi) in ranges.items():
            for scheme in SCHEMES:
                want = [(ds, scheme, i) for i in range(lo, hi)]
                miss = [k[2] for k in want if k not in got]
                part = [k for k in want if k in partial]
                fail = [k[2] for k in want if k in failed]
                n_exp += len(want)
                n_miss += len(miss)
                n_part += len(part)
                if miss or part or fail:
                    what = sorted(set().union(*(partial[k] for k in part))) if part else []
                    rows.append([name, e10._cell(ds, scheme), len(want), len(want) - len(miss), len(miss),
                                 _ranges(miss), len(part), ", ".join(f"`{w}`" for w in what) or "—",
                                 _ranges(fail)])
        n_got = len(got & {(ds, s, i) for ds, (lo, hi) in ranges.items() for s in SCHEMES for i in range(lo, hi)})
        extra = "missing variants" if name == "ours-abl" else "missing method groups" if name == "heavy" else ""
        note = f"expected {n_exp} deployments, have {n_got}, missing {n_miss}" + (f"; {extra}: {n_part}" if extra else "")
        results.append(CheckResult("e", f"e. completeness: {name}", n_exp, NAN, NAN, n_miss + n_part,
                                   None if n_got == 0 else (n_miss + n_part == 0), note))
    return results, rows


# ----------------------------------------------------------------------------- section 1: main table


def _order(methods: Sequence[vo.Method]) -> list[vo.Method]:
    """Ours first (MAIN_OURS order), then the cheap opponents (abs before norm), heavy opponents, jxsub, fx."""
    rank = {"ours": 0, "cheap": 1, "heavy": 2, "ref": 3, "fx": 4, "other": 5}

    def key(m: vo.Method) -> tuple[object, ...]:
        if m.kind == "ours":
            pos = MAIN_OURS.index(m.method) if m.method in MAIN_OURS else 99
        elif m.kind == "cheap":
            pos = vo.CHEAP_OPPONENTS.index(m.method)
        elif m.kind == "heavy":
            pos = vo.HEAVY_OPPONENTS.index(m.method)
        else:
            pos = 0
        return rank[m.kind], pos, m.method, m.score != "abs", m.score, m.predictor

    return sorted(set(methods), key=key)


def _methods(frame: pd.DataFrame) -> list[vo.Method]:
    """Distinct methods of a frame in display order."""
    if frame.empty:
        return []
    u = frame[["source", "method", "score", "predictor"]].drop_duplicates()
    return _order([vo.Method(*map(str, r)) for r in u.itertuples(index=False)])


def cell_summaries(cell: pd.DataFrame, n_test: dict[tuple[str, str, int], float],
                   excluded: frozenset[int] = frozenset()) -> list[vo.MethodSummary]:
    """vo.summarize_method for every method of one cell, in display order."""
    ref = cell[(cell["source"] == "e11") & (cell["method"] == FROZEN_M)]
    return [vo.summarize_method(vo.rows_of(cell, m), m, ref, n_test, excluded) for m in _methods(cell)]


def pair_mismatch(frame: pd.DataFrame) -> dict[tuple[str, str, str, vo.Method], tuple[int, int]]:
    """Valid pairs of every heavy row against the cheap group's scp_a (abs, predictor = base) per deployment.

    Returns:
        {(dataset, scheme, base, method): (deployments with a different number of valid pairs, deployments compared)}.
    """
    ref = frame[(frame["source"] == "e7") & (frame["method"] == "scp_a") & (frame["score"] == "abs")
                & (frame["predictor"] == frame["base"])][[*KEY, "base", "n_pairs"]]
    h = frame[frame["source"] == "heavy"]
    if h.empty or ref.empty:
        return {}
    j = h.merge(ref, on=[*KEY, "base"], suffixes=("", "_ref"))
    out = {}
    for (a, b, c, src, meth, score, pred), g in j.groupby(["dataset", "scheme", "base", "source", "method", "score",
                                                            "predictor"], sort=False):
        diff = int(np.sum(g["n_pairs"].to_numpy(dtype=float) != g["n_pairs_ref"].to_numpy(dtype=float)))
        out[(str(a), str(b), str(c), vo.Method(str(src), str(meth), str(score), str(pred)))] = (diff, len(g))
    return out


def _note(s: vo.MethodSummary, pm: tuple[int, int] | None) -> str:
    """Source of a row; for heavy rows, the valid-pair check and a test-time subset when there is one."""
    k = s.method.kind
    if k == "ours":
        return "E11 full run"
    if k == "cheap":
        return "E12 cheap group"
    base = {"heavy": "E12 heavy group", "ref": "E12 heavy-group reference (not a competitor)", "fx": "E12 heavy-group pool × calibrator contrast (not a competitor)"}.get(k, k)
    if pm is not None and pm[0]:
        base += f", valid pairs differ from the cheap group ({pm[0]}/{pm[1]} deployments)"
    if s.other_times:
        base += f", only {s.n_times:.0f} test times used"
    return base


def _ratio_text(s: vo.MethodSummary) -> str:
    """Paired ratio t_gbm / method, mean [95% CI] (paired deployments, excluded)."""
    if s.method.source == "e11" and s.method.method == FROZEN_M:
        return "1 (itself)"
    txt = e10._mean_ci(s.ratio, 1.0, 3)
    if s.ratio.n or s.excluded:
        txt += f" ({s.ratio.n}" + (f", excluded {s.excluded}" if s.excluded else "") + ")"
    return txt


def table1_rows(sums: Sequence[vo.MethodSummary], missing: Sequence[vo.Method],
                pm: dict[tuple[str, str, str, vo.Method], tuple[int, int]], cell: tuple[str, str, str]
                ) -> list[list[object]]:
    """Rows of one cell of the main table (columns vo.T1_HEADER); methods without a result close the table."""
    rows: list[list[object]] = []
    for s in sums:
        rows.append([s.method.label(), _note(s, pm.get((*cell, s.method))), s.n, s.missing, e10._pct(s.cov.mean),
                     e10._ci(s.cov), vo._nominal_text(s), e10._pct(s.below85), e10._pct(s.loc), e10._g(s.width),
                     e10._pct(s.inf), e10._g(s.isc), _ratio_text(s)])
    if missing:
        rows.append(["no result: " + ", ".join(m.label() for m in missing), *(["—"] * (len(vo.T1_HEADER) - 1))])
    return rows


# ----------------------------------------------------------------------------- section 2: readings written in advance

ENV_CELLS: tuple[tuple[str, str, str], ...] = tuple((d, s, b) for d in ENV_DATASETS for s in SELECT_SCHEMES
                                                    for b in BASES)


def verdict(iv: er.Interval, ref: float) -> str:
    """significantly larger (CI lower > ref), significantly smaller (CI upper < ref), not significant, or too few deployments (fewer than 2 paired values)."""
    if iv.n < 2 or not np.isfinite(iv.lo):
        return "too few deployments"
    if iv.lo > ref:
        return "significantly larger"
    if iv.hi < ref:
        return "significantly smaller"
    return "not significant"


def _cname(c: tuple[str, str, str]) -> str:
    """Dataset · scheme · base."""
    return f"{e10._cell(c[0], c[1])} · {e10.BASE_NAMES.get(c[2], c[2])}"


def _names(cells: Sequence[tuple[str, str, str]]) -> str:
    return ", ".join(_cname(c) for c in cells) or "none"


def _is_time_adaptive(m: vo.Method) -> bool:
    """LSCP-JX, the SW family, and every norm row of an opponent."""
    return m.is_opponent and (m.method in TIME_ADAPTIVE or m.score == "norm")


def rule_lines(verdicts: dict[tuple[str, str, str], vo.CellVerdict],
               sums: dict[tuple[str, str, str], list[vo.MethodSummary]]) -> list[str]:
    """The three readings of plan/E12_design.md 3.3 on the 20 environment cells, each with holds / fails and its numbers."""
    lines: list[str] = []
    have = [c for c in ENV_CELLS if c in verdicts and verdicts[c].ours is not None]
    nom = [c for c in have if verdicts[c].ours is not None and verdicts[c].ours.nominal]
    absent = [c for c in ENV_CELLS if c not in have]
    st1 = "no result" if not have else ("holds" if len(nom) >= MIN_NOMINAL_CELLS else "fails")
    lines += [(f"**Reading 1 (`t_gbm` nominal cells ≥ {MIN_NOMINAL_CELLS}/20): {st1}.** Of the 20 cells, {len(have)} "
              f"have a `t_gbm` result, {len(nom)} nominal; not nominal {len(have) - len(nom)} "
              f"({_names([c for c in have if c not in nom])}); no result {len(absent)} ({_names(absent)})."), ""]
    groups: dict[str, list[tuple[str, str, str]]] = {"significantly smaller": [], "not significant": [], "significantly larger": [], "too few deployments": []}
    for c in have:
        bn = verdicts[c].best_nominal
        if bn is not None:
            groups[verdict(bn.ratio, 1.0)].append(c)
    n_cmp = sum(len(v) for v in groups.values())
    st2 = "no result" if n_cmp == 0 else ("holds" if not groups["significantly larger"] else "fails")
    lines += [(f"**Reading 2 (in cells with a nominal competitor, the interval score of `t_gbm` is not significantly larger than the best nominal "
              f"competitor's): {st2}.** Cells with a nominal competitor: {n_cmp}; ratio `t_gbm` ÷ best nominal competitor: significantly smaller "
              f"{len(groups['significantly smaller'])} ({_names(groups['significantly smaller'])}), not significant {len(groups['not significant'])} "
              f"({_names(groups['not significant'])}), significantly larger {len(groups['significantly larger'])} ({_names(groups['significantly larger'])}), "
              f"too few deployments {len(groups['too few deployments'])} ({_names(groups['too few deployments'])})."), ""]
    per: dict[tuple[str, str], list[int]] = {}
    for c in ENV_CELLS:
        for s in sums.get(c, []):
            if _is_time_adaptive(s.method):
                k = per.setdefault((s.method.method, s.method.score), [0, 0])
                k[0] += 1
                k[1] += int(s.nominal)
    tot_p = sum(v[0] for v in per.values())
    tot_n = sum(v[1] for v in per.values())
    st3 = "no result" if tot_p == 0 else ("holds" if 2 * tot_n < tot_p else "fails")
    maj = sum(1 for v in per.values() if 2 * v[1] < v[0])
    lines += [(f"**Reading 3 (in these 20 cells most time-adaptive competitors are not nominal): {st3}.** Totals over 'method × "
              f"cell': with a result {tot_p}, nominal {tot_n} ({e10._pct(tot_n / tot_p) if tot_p else '—'}%); method by method, "
              f"methods nominal in fewer than half of the cells: {maj}/{len(per)}. Time-adaptive = `lscp_jx`, `lscp_jx_dist`, the "
              "SW family (`sw_snap_local`, `sw_snap_global`, `sw_pool_local`, `gscp_snap_global`, `slscp_snap_global`, `naive_snap`) "
              "and the norm versions of all competitors; gp rows with own center count once in the cells of each predictor."), ""]
    order = sorted(per, key=lambda k: (vo.HEAVY_OPPONENTS.index(k[0]) if k[0] in vo.HEAVY_OPPONENTS else
                                       len(vo.HEAVY_OPPONENTS) + (vo.CHEAP_OPPONENTS.index(k[0]) if k[0] in
                                                                  vo.CHEAP_OPPONENTS else 99), k[1]))
    rows = [[f"`{m}` · {sc}", per[(m, sc)][0], per[(m, sc)][1], "yes" if 2 * per[(m, sc)][1] < per[(m, sc)][0] else "no"]
            for m, sc in order]
    lines += er.md_table(["time-adaptive competitor", "cells with results", "nominal cells", "nominal in fewer than half of the cells"], rows, "lrrl") if rows else \
        ["(no result)", ""]
    lines += [(f"**All three together: {'holds' if (st1, st2, st3) == ('holds',) * 3 else 'no result' if 'no result' in (st1, st2, st3) else 'fails'}**"
              f" (reading 1 {st1}, reading 2 {st2}, reading 3 {st3})."), ""]
    return lines


# ----------------------------------------------------------------------------- section 3: ablation

ABL_HEADER = ["variant", "pool", "scale", "calibration", "deployments", "pooled coverage % [95% CI]", "nominal", "deployments < 85% %", "mean width",
              "interval score", "interval-score ratio this variant ÷ `t_gbm` [95% CI] (pairs)", "coverage difference this variant − `t_gbm` pp [95% CI]"]


def _piv(cell: pd.DataFrame, a: str, b: str, col: str, kind: str) -> er.Interval:
    """Paired ratio (a / b) or difference (a - b) of col per deployment, mean and t 95% CI (e11_dev._paired)."""
    if cell.empty:
        return er.t_interval([])
    return er.t_interval(e11._paired(cell, a, b, col, kind))


def ablation_rows(cell: pd.DataFrame) -> list[list[object]]:
    """Rows of one cell of the ablation table (per_deploy_metrics rows of the cell), in ABLATION_ROWS order."""
    rows: list[list[object]] = []
    for var, pool, scale, calib in ABLATION_ROWS:
        sub = cell[cell["variant"] == var] if len(cell) else cell
        if sub.empty:
            rows.append([f"`{var}`", pool, scale, calib, "no result", *(["—"] * (len(ABL_HEADER) - 5))])
            continue
        covs = sub["cov"].to_numpy(dtype=np.float64)
        fin = covs[np.isfinite(covs)]
        nominal, iv = e11._nominal(fin)
        if var == FROZEN_M:
            rt, dc = "1 (itself)", "0 (itself)"
        else:
            r = _piv(cell, var, FROZEN_M, "is", "ratio")
            rt = e10._mean_ci(r, 1.0, 3) + (f" ({r.n})" if r.n else "")
            dc = e10._mean_ci(_piv(cell, var, FROZEN_M, "cov", "diff"), 100.0, 2, signed=True)
        rows.append([f"`{var}`", pool, scale, calib, int(fin.size), e10._mean_ci(iv, 100.0, 1),
                     "yes" if nominal else ("too few deployments" if iv.n < 2 else "no"),
                     e10._pct(float(np.mean(fin < e11.LOW_DEPLOY))) if fin.size else "—",
                     e10._g(e10._mean(sub["width"])), e10._g(e10._mean(sub["is"])), rt, dc])
    return rows


@dataclass(frozen=True)
class PairCompare:
    """Paired comparison of variant a against variant b in one cell."""

    n: int
    a_n: int
    a_cov: er.Interval
    a_nom: bool | None
    b_nom: bool | None
    dcov: er.Interval
    rwidth: er.Interval
    ris: er.Interval


def pair_compare(cell: pd.DataFrame, a: str, b: str) -> PairCompare | None:
    """a against b in one cell (None if either variant has no row)."""
    if cell.empty:
        return None
    sa, sb = cell[cell["variant"] == a], cell[cell["variant"] == b]
    if sa.empty or sb.empty:
        return None
    na, iva = _nominal_or_none(sa)
    nb, _ = _nominal_or_none(sb)
    ris = _piv(cell, a, b, "is", "ratio")
    return PairCompare(n=len(set(sa["deploy"]) & set(sb["deploy"])), a_n=len(sa), a_cov=iva, a_nom=na, b_nom=nb,
                       dcov=_piv(cell, a, b, "cov", "diff"), rwidth=_piv(cell, a, b, "width", "ratio"), ris=ris)


def _nominal_or_none(sub: pd.DataFrame) -> tuple[bool | None, er.Interval]:
    """(nominal, coverage interval) of per_deploy_metrics rows; nominal None below 2 deployments."""
    nominal, iv = e11._nominal(sub["cov"].to_numpy(dtype=np.float64))
    return (nominal if iv.n >= 2 else None), iv


def _yn(v: bool | None) -> str:
    """yes / no / too few deployments (None)."""
    return "too few deployments" if v is None else ("yes" if v else "no")


def reading_rows(pdm: pd.DataFrame, which: int
                 ) -> tuple[list[str], list[list[object]], str, list[list[object]]]:
    """One of the four ablation readings on the 20 environment cells.

    Args:
        pdm: per_deploy_metrics rows of --ours-abl.
        which: 1 loo_t_sc vs t_gbm; 2 gam_nt_global vs t_gbm; 3 t_gbm vs t_gbm_sc; 4 t_gbm_sc vs gam_nt_global.

    Returns:
        (header, rows per cell, name of the counted cells, rows per network: dataset, cells with a result, counted
        cells, their names; last row the total).
    """
    a, b = {1: ("loo_t_sc", FROZEN_M), 2: ("gam_nt_global", FROZEN_M), 3: (FROZEN_M, "t_gbm_sc"),
            4: ("t_gbm_sc", "gam_nt_global")}[which]
    head = ["dataset · hold-out", "predictor", "paired deployments", f"`{a}` coverage % [95% CI]", f"`{a}` nominal", f"`{b}` nominal",
            f"coverage difference `{a}` − `{b}` pp [95% CI]", "reading", f"width ratio `{a}` ÷ `{b}` [95% CI]", "reading",
            f"interval-score ratio `{a}` ÷ `{b}` [95% CI]", "reading"]
    flag_name = {1: f"`{a}` nominal and interval score not significantly worse than `{b}`", 2: "no significant difference in coverage or interval score",
                 3: f"`{a}` coverage significantly higher / width significantly larger", 4: f"interval score `{a}` significantly smaller / not significant / significantly larger"}[which]
    head += ["`loo_t` nominal", flag_name] if which == 1 else [flag_name]
    rows: list[list[object]] = []
    flagged: dict[str, list[tuple[str, str, str]]] = {d: [] for d in ENV_DATASETS}
    present: dict[str, int] = dict.fromkeys(ENV_DATASETS, 0)
    for c in ENV_CELLS:
        cell = e11._cell_rows(pdm, *c) if len(pdm) else pdm
        pc = pair_compare(cell, a, b)
        if pc is None:
            rows.append([e10._cell(c[0], c[1]), e10.BASE_NAMES.get(c[2], c[2]), "no result", *(["—"] * (len(head) - 3))])
            continue
        present[c[0]] += 1
        vc, vw, vi = verdict(pc.dcov, 0.0), verdict(pc.rwidth, 1.0), verdict(pc.ris, 1.0)
        row: list[object] = [e10._cell(c[0], c[1]), e10.BASE_NAMES.get(c[2], c[2]), pc.n,
                             e10._mean_ci(pc.a_cov, 100.0, 1), _yn(pc.a_nom), _yn(pc.b_nom),
                             e10._mean_ci(pc.dcov, 100.0, 2, signed=True), vc, e10._mean_ci(pc.rwidth, 1.0, 3), vw,
                             e10._mean_ci(pc.ris, 1.0, 3), vi]
        if which == 1:
            loo_t = cell[cell["variant"] == "loo_t"]
            ok = bool(pc.a_nom) and vi in ("significantly smaller", "not significant")
            row += [_yn(_nominal_or_none(loo_t)[0]) if len(loo_t) else "no result",
                    "yes" if ok else ("too few deployments" if vi == "too few deployments" else "no")]
        elif which == 2:
            ok = vc == "not significant" and vi == "not significant"
            row.append("yes" if ok else ("too few deployments" if "too few deployments" in (vc, vi) else "no"))
        elif which == 3:
            ok = vc == "significantly larger" or vw == "significantly larger"
            row.append(f"coverage {'significantly higher' if vc == 'significantly larger' else vc} / width {vw}")
        else:
            ok = vi == "significantly smaller"
            row.append(vi)
        rows.append(row)
        if ok:
            flagged[c[0]].append(c)
    count_head = {1: "cells nominal and not significantly worse", 2: "cells with no significant difference in either", 3: "cells with significantly higher coverage or significantly larger width",
                  4: f"cells with interval score of `{a}` significantly smaller"}[which]
    net = [[f"`{d}`", present[d], len(flagged[d]), _names(flagged[d])] for d in ENV_DATASETS]
    net.append(["total", sum(present.values()), sum(len(v) for v in flagged.values()), "—"])
    return head, rows, count_head, net


# ----------------------------------------------------------------------------- section 4: location level


def location_rows(cell: pd.DataFrame, sums: Sequence[vo.MethodSummary], excluded: frozenset[int],
                  pm: dict[tuple[str, str, str, vo.Method], tuple[int, int]], c: tuple[str, str, str]
                  ) -> list[list[object]]:
    """Rows of one cell of the location table (vo.T3_HEADER): pac_n, pac and every opponent (as vo.table3_rows,
    with the E12 source notes)."""
    ref_all = cell[(cell["source"] == "e11") & (cell["method"] == FROZEN_PAC)]
    rows: list[list[object]] = []
    for s in sums:
        if not ((s.method.kind == "ours" and s.method.method in (FROZEN_PAC, "pac")) or s.method.is_opponent):
            continue
        r = vo.rows_of(cell, s.method)
        loc = er.t_interval(r["loc_all"].to_numpy(dtype=np.float64))
        if s.method.kind == "ours" and s.method.method == FROZEN_PAC:
            diff = "0 (itself)"
        elif ref_all.empty:
            diff = "—"
        else:
            ref = ref_all if s.method.source == "e11" else ref_all[~ref_all["deploy"].astype(int).isin(list(excluded))]
            iv = er.t_interval(vo.paired_diff(ref, r, "loc_all"))
            n_ex = len(ref_all) - len(ref)
            diff = e10._mean_ci(iv, 100.0, 1, signed=True)
            if iv.n or n_ex:
                diff += f" ({iv.n}" + (f", excluded {n_ex}" if n_ex else "") + ")"
        rows.append([s.method.label(), _note(s, pm.get((*c, s.method))), s.n, e10._mean_ci(loc, 100.0, 1),
                     e10._g(s.width), e10._pct(s.inf), diff])
    return rows


UNI_HEADER = ["dataset · hold-out", "predictor", "variant", "deployments", "excluded %", "location share %", "mean width w̄", "uniform half-width location share %",
              "difference pp [95% CI]"]


def uniform_rows(full_t: pd.DataFrame) -> list[list[object]]:
    """pac_n and pac against the uniform half-width of the same mean (evidence/E11_full.md section 3: a_* columns of
    e11_dev.per_deploy_metrics)."""
    t = full_t[full_t["variant"].isin([FROZEN_PAC, "pac"])] if len(full_t) else full_t
    if t.empty:
        return []
    pdm = e11.per_deploy_metrics(t)
    rows: list[list[object]] = []
    for c in e11._cells(pdm):
        cell = e11._cell_rows(pdm, *c)
        for var in (FROZEN_PAC, "pac"):
            sub = cell[cell["variant"] == var]
            if sub.empty:
                continue
            rows.append([e10._cell(c[0], c[1]), e10.BASE_NAMES.get(c[2], c[2]), f"`{var}`", len(sub),
                         e10._pct(e10._mean(sub["a_excl"])), e10._pct(e10._mean(sub["a_loc"])),
                         e10._g(e10._mean(sub["a_wbar"])), e10._pct(e10._mean(sub["a_loc_uni"])),
                         e10._mean_ci(er.t_interval(sub["a_diff"].to_numpy(dtype=np.float64)), 100.0, 1, signed=True)])
    return rows


# ----------------------------------------------------------------------------- section 5: run statistics


def mem_rows(path: Path) -> tuple[list[list[object]], list[list[object]]] | None:
    """Per class of cloud/run_pool_mem.py mem.tsv: attempts, jobs, median seconds of the successful attempts, largest
    peak; and the failed attempts.

    Args:
        path: mem.tsv (job_id, class, max_rss_mb, secs, exit).

    Returns:
        (class rows, failed-attempt rows), or None if the file does not exist or cannot be read.
    """
    if not path.is_file():
        return None
    try:
        m = pd.read_csv(path, sep="\t", dtype={"job_id": str, "class": str})
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        logger.warning("cannot read %s (%s)", path, exc)
        return None
    if m.empty or not {"job_id", "class", "max_rss_mb", "secs", "exit"} <= set(m.columns):
        return [], []
    m["exit"] = pd.to_numeric(m["exit"], errors="coerce")
    m["secs"] = pd.to_numeric(m["secs"], errors="coerce")
    m["max_rss_mb"] = pd.to_numeric(m["max_rss_mb"], errors="coerce")
    ok_jobs = set(m.loc[m["exit"] == 0, "job_id"])
    rows = []
    for cls, g in m.groupby("class", sort=True):
        okg = g[g["exit"] == 0]
        peak = g["max_rss_mb"].max()
        rows.append([f"`{cls}`", g["job_id"].nunique(), len(g), len(okg),
                     f"{okg['secs'].median():.0f}" if len(okg) else "—",
                     f"{peak / 1024:.2f}" if np.isfinite(peak) else "—", int((g["exit"] != 0).sum())])
    bad = m[m["exit"] != 0]
    fails = [[f"`{r[0]}`", f"`{r[1]}`", r.exit, r.secs, e10._g(r.max_rss_mb / 1024, 3),
              "yes" if r[0] in ok_jobs else "no"] for r in bad.itertuples(index=False)]
    return rows, fails


# ----------------------------------------------------------------------------- report


def _status(r: CheckResult) -> str:
    return "no result" if r.passed is None else ("passed" if r.passed else "**failed**")


def _num(x: float) -> str:
    return "—" if not isinstance(x, float) or math.isnan(x) else ("∞" if x == math.inf else f"{x:.3g}")


def splits_lines(src: Sources) -> list[str]:
    """Platforms of every source and the agreement of the frozen split files recorded by the E12 runs."""
    lines = [f"- `--ours-full`: {vo._platforms(src.full.configs)}", f"- `--ours-abl`: {vo._platforms(src.abl.configs)}",
             f"- `--cheap`: {vo._platforms(list(src.cheap.configs))}",
             f"- `--heavy`: {vo._platforms(list(src.heavy.configs))}"]
    hashes: dict[str, set[str]] = {}
    dirs_seen = 0
    for c in src.abl.configs:
        e = c.get("e12")
        for f, h in ((e.get("splits_sha256") or {}).items() if isinstance(e, dict) else []):
            hashes.setdefault(str(f), set()).add(str(h))
        dirs_seen += isinstance(e, dict)
    for d in (*src.cheap.dirs, *src.heavy.dirs):
        p = Path(d) / "e12_splits.json"
        if not p.is_file():
            continue
        try:
            info = json.loads(p.read_text())
        except json.JSONDecodeError as exc:
            logger.warning("cannot parse %s (%s)", p, exc)
            continue
        dirs_seen += 1
        for f, h in (info.get("files_sha256") or {}).items():
            hashes.setdefault(str(f), set()).add(str(h))
    diff = sorted(f for f, h in hashes.items() if len(h) > 1)
    lines.append(f"- Frozen split files: {dirs_seen} E12 directories recorded sha256, covering {len(hashes)} files; files recorded "
                 f"differently by the directories: {len(diff)}" + (f" ({', '.join(f'`{f}`' for f in diff)})" if diff else "") + ".")
    return lines


def _n_deploy(df: pd.DataFrame) -> int:
    return len(_keys(df))


def write_report(full: Sequence[Path], abl: Sequence[Path], cheap: Sequence[Path], heavy: Sequence[Path],
                 out_path: Path, status_dir: Path | None = None, command: str = "") -> str:
    """Write the E12 report.

    Args:
        full: --ours-full directories or parents.
        abl: --ours-abl directories or parents.
        cheap: Cheap-group directories or parents.
        heavy: Heavy-group directories or parents.
        out_path: Markdown file.
        status_dir: cloud_status directory with mem.tsv (None: skip section 5).
        command: Command line recorded in the report.

    Returns:
        The markdown text.
    """
    src = load_sources(full, abl, cheap, heavy)
    empty = pd.DataFrame(columns=vo.COLUMNS)
    ours = vo.e11_frame(src.full.targets, MAIN_OURS) if len(src.full.targets) else empty
    cheap_full = vo.opponent_frame(src.cheap.metrics, "e7") if not src.cheap.metrics.empty else empty
    heavy_full = vo.opponent_frame(src.heavy.metrics, "heavy") if not src.heavy.metrics.empty else empty
    cheap_opp = vo._keep_opponents(cheap_full, "e7")
    heavy_keep = vo._keep_opponents(heavy_full, "heavy")
    parts = [f for f in (ours, cheap_opp, heavy_keep) if len(f)]
    frame = pd.concat(parts, ignore_index=True) if parts else empty

    # ---- section 0
    checks = check_a(src.full.targets, src.abl.targets)
    for var, meth in CHEAP_CHECK:
        checks += check_b_deploy(ours, cheap_full, var, meth, "b")
        checks.append(check_target_cov(src.full.targets, src.site_cov, var, meth, "b"))
    abl_sc = vo.e11_frame(src.abl.targets, ["loo_global_sc"]) if len(src.abl.targets) else empty
    checks += check_b_deploy(abl_sc, cheap_full, "loo_global_sc", "scp_b", "c")
    checks.append(check_target_cov(src.abl.targets, src.site_cov, "loo_global_sc", "scp_b", "c"))
    d_res, d_rows = target_set_rows(src)
    e_res, e_rows = completeness(src)
    checks += [d_res, *e_res]
    failed = [r for r in checks if r.passed is False]

    ts = vo.target_set_check(src.full.targets, [src.cheap.sites, src.heavy.sites]) if len(src.full.targets) else \
        pd.DataFrame(columns=[*KEY, "same"])
    excluded = frozenset((str(a), str(b), int(c)) for a, b, c, same in
                         zip(ts["dataset"], ts["scheme"], ts["deploy"], ts["same"], strict=True) if not same)
    n_test: dict[tuple[str, str, int], float] = {}
    if not src.cheap.deploy.empty and "n_test_t" in src.cheap.deploy.columns:
        n_test = {(str(a), str(b), int(c)): float(n) for a, b, c, n in
                  zip(src.cheap.deploy["dataset"], src.cheap.deploy["scheme"], src.cheap.deploy["deploy"],
                      src.cheap.deploy["n_test_t"], strict=True)}

    lines = ["# E12 results: main table recomputed on one machine, ablation and reconciliation (generated by the script)", ""]
    lines += ([f"**Failed reconciliation items ({len(failed)}):** " + "; ".join(f"{r.what} ({r.note})" for r in failed), ""]
              if failed else ["Reconciliation: no failed items (items with 'no result' are in section 0).", ""])
    lines += _head_lines(src, command)
    lines += ["## 0. Reconciliation", "", "### 0.0 Run platform and frozen splits", ""]
    lines += splits_lines(src)
    lines += ["", "### 0.1 Results by item", "",
              ("a should be identical on the same platform (targets.csv is written "
               "with 10 significant digits, relative tolerance 1e-9); the "
               "deployment-level comparisons of b, c use a relative tolerance of "
               "1e-6, the per-target comparisons use coverage counts (sites.csv "
               "has only 6 significant digits); the 'failures' of d, e are the "
               "numbers of deployments whose sets differ or that are missing. "
               "Largest relative difference = |x − y| / |y|, only over values "
               "finite on both sides."), ""]
    lines += er.md_table(["item", "what is compared", "rows compared", "largest absolute difference", "largest relative difference", "failures", "result", "note"],
                         [[r.item, r.what, r.n, _num(r.max_abs), _num(r.max_rel), r.bad, _status(r), r.note]
                          for r in checks], "llrrrrll")
    lines += ["### 0.2 Deployments with different target sets (d)", ""]
    lines += er.md_table(["dataset · hold-out", "deployment", "sources that have this deployment", "differences"], d_rows, "lrll") if d_rows else ["None.", ""]
    lines += ["### 0.3 Missing and incomplete deployments (e)", "",
              "Only the source × dataset × hold-out with missing, incomplete or failed records are listed.", ""]
    lines += er.md_table(["source", "dataset · hold-out", "expected", "present", "missing", "missing deployments", "incomplete deployments", "missing variants or method groups",
                          "deployments in failures.csv"], e_rows, "llrrrlrll") if e_rows else ["None.", ""]
    main_lines, sums, pm = _main_lines(frame, cheap_opp, heavy_keep, n_test, excluded)
    lines += main_lines
    lines += _ablation_lines(src.abl.targets)
    lines += _location_lines(frame, src.full.targets, sums, pm, excluded)
    lines += _mem_lines(status_dir)
    text = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    return text


def _rel_path(p: Path) -> str:
    """Path relative to the project root when possible."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _roots(dirs: Sequence[Path]) -> str:
    """Parent directories of the blocks read, with the number of blocks under each."""
    cnt: dict[str, int] = {}
    for d in dirs:
        k = _rel_path(Path(d).parent)
        cnt[k] = cnt.get(k, 0) + 1
    return ", ".join(f"`{k}/`: {n}" for k, n in cnt.items()) or "none"


def _head_lines(src: Sources, command: str) -> list[str]:
    """Generation time, inputs (blocks and deployments), command, conventions."""
    rng = "; ".join(f"`{k}` {a}–{b - 1}" for k, (a, b) in FULL_RANGES.items())
    abl_rng = "; ".join(f"`{k}` {a}–{b - 1}" for k, (a, b) in E12_OURS_RANGES.items())
    return [
        (f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; all numbers are computed by "
         f"`code/e12_report.py` from the CSV files of the directories below; no experiment is rerun."),
        (f"- `--ours-full` (E11 full run, 14 variants): {len(src.full.dirs)} blocks ({_roots(src.full.dirs)}), "
         f"reporting-set deployments {_n_deploy(src.full.deploy)}, failure records {len(src.full.failures)}."),
        (f"- `--ours-abl` (E12 our method + ablation): {len(src.abl.dirs)} blocks ({_roots(src.abl.dirs)}), "
         f"reporting-set deployments {_n_deploy(src.abl.deploy)}, failure records {len(src.abl.failures)}."),
        (f"- `--cheap` (E12 cheap group): {len(src.cheap.dirs)} blocks ({_roots(src.cheap.dirs)}), "
         f"reporting-set deployments {_n_deploy(src.cheap.deploy)}, failure records {len(src.cheap.failures)}"
         + (f"; skipped: {', '.join(src.cheap.skipped)}" if src.cheap.skipped else "") + "."),
        (f"- `--heavy` (E12 heavy group): {len(src.heavy.dirs)} blocks ({_roots(src.heavy.dirs)}), "
         f"reporting-set deployments {_n_deploy(src.heavy.deploy)}, failure records {len(src.heavy.failures)}"
         + (f"; skipped: {', '.join(src.heavy.skipped)}" if src.heavy.skipped else "") + "."),
        f"- Command: `{command}`" if command else "- Command: (function call)",
        f"- Reporting-set deployments only (`cloud/make_jobs.py` FULL_RANGES): {rng}. Ablation subset (E12_OURS_RANGES): {abl_rng}.", "",
        ("Convention (as the 'Conventions' of `evidence/E11_full.md` and "
         "`code/e11_vs_opponents.py`, whose functions are imported directly): α = 0.10; the "
         "deployment-level numbers of our variants are computed by `e11_dev.per_deploy_metrics`: "
         "the pooled coverage of a deployment is weighted by valid pairs; location share = share of "
         "the targets with valid pairs whose coverage over time is ≥ 90%; width = mean of 2w of a "
         "target over its valid pairs, weighted by valid pairs within a deployment, bounded targets "
         "only; the interval score likewise only over bounded targets. The competitors take all "
         "target columns of `metrics.csv`: cov, share_loc90, width_finite, share_pairs_inf, "
         "is_finite. Across deployments, mean and t-distribution 95% CI; nominal = mean ≥ 89% and "
         "CI upper end ≥ 90%; paired ratios and paired differences are paired by deployment, then "
         "mean and t-distribution 95% CI; 'significant' = upper end of the CI of the ratio < 1 or "
         "lower end > 1 (for differences, the bound is 0)."), "",
    ]


def _main_lines(frame: pd.DataFrame, cheap_opp: pd.DataFrame, heavy_keep: pd.DataFrame,
                n_test: dict[tuple[str, str, int], float], excluded: frozenset[tuple[str, str, int]]
                ) -> tuple[list[str], dict[tuple[str, str, str], list[vo.MethodSummary]],
                           dict[tuple[str, str, str, vo.Method], tuple[int, int]]]:
    """Sections 1 and 2."""
    cells = vo._cells(frame) if len(frame) else []
    sums = {c: cell_summaries(vo._cell_frame(frame, *c), n_test, vo._cell_excluded(excluded, c)) for c in cells}
    pm = pair_mismatch(frame) if len(frame) else {}
    opp = pd.concat([f for f in (cheap_opp, heavy_keep) if len(f)], ignore_index=True) \
        if len(cheap_opp) or len(heavy_keep) else pd.DataFrame(columns=vo.COLUMNS)
    universe = {b: _order([*(_methods(opp[opp["base"] == b]) if len(opp) else []),
                           *(vo.Method("e11", v, "abs", b) for v in MAIN_OURS)]) for b in BASES}
    lines = ["## 1. Main table: each dataset × hold-out × predictor", "",
             ("Rows = our `g`, `n_match`, `t_gbm`, `t_gbm_l4`, `pac`, `pac_n` (E11 full run), the 8 "
              "methods of the cheap group (abs, norm), each method of the heavy group; `*_jxsub` "
              "(reference) and `fx_*` (pool × calibrator contrast) are listed but are not "
              "competitors. 'Missing deployments' = number of deployments of the cell that `t_gbm` "
              "has and this method does not. Last column = deployment-paired interval score of "
              "`t_gbm` ÷ interval score of this method, mean [95% CI] (paired deployments, "
              "deployments excluded because the target sets differ). For every method of the heavy "
              "group, each deployment is checked for the same number of valid pairs as the "
              "cheap-group `scp_a` (abs, same predictor), and only differences are written under "
              "'source'; fewer test times than the cheap group are also written there. The last row "
              "of every cell lists the methods that have results in other cells but not in this one."), ""]
    if not cells:
        lines += ["No result.", ""]
    for c in cells:
        lines += [f"### {_cname(c)}", ""]
        ex = sorted(d for a, b, d in excluded if (a, b) == (c[0], c[1]))
        if ex:
            lines += [f"Deployments excluded from the pairing (target sets differ from the competitor run): {len(ex)} ({', '.join(f'#{d}' for d in ex)}).", ""]
        present = {s.method for s in sums[c]}
        missing = [m for m in universe.get(c[2], []) if m not in present]
        lines += er.md_table(vo.T1_HEADER, table1_rows(sums[c], missing, pm, c), "llrrrrlrrrrrr")
    verdicts = {c: vo.cell_verdict(*c, sums[c]) for c in cells}
    lines += ["## 2. Summary and the readings written beforehand", "",
              ("Reading written beforehand (`plan/E12_design.md` section 3, item 3): "
               "'In the cluster and isolated cells of the five environmental networks, "
               "`t_gbm` is nominal in no fewer than 16/20 cells, and in the cells with "
               "a nominal competitor it is not significantly worse than the best "
               "nominal competitor; the time-adaptive competitors LSCP-JX and the SW "
               "family are mostly not nominal in the cluster and isolated cells.' Each "
               "item is counted below."), ""]
    lines += rule_lines(verdicts, sums)
    lines += ["### 2.1 Summary by cell (as Table 2 of `code/e11_vs_opponents.py`)", "",
              ("Competitors = the 8 of the cheap group (abs and norm counted separately) plus `condconf`, `lscp_jx`, `lscp_jx_dist` and the SW family (with "
               f"`naive_snap`) of the heavy group. 'Best' = smallest deployment mean of the interval score; competitors whose deployment mean of the unbounded-pair "
               f"share is > {100 * vo.INF_SHARE_MAX:.0f}% or that have no finite interval score are not judged (listed in the last column). Ratio = `t_gbm` ÷ "
               "competitor, paired by deployment, mean [95% CI]; reading: CI upper end < 1 means `t_gbm` significantly smaller, lower end > 1 significantly larger."), ""]
    vlist = [verdicts[c] for c in cells]
    lines += er.md_table(["dataset · hold-out", "predictor", "`t_gbm` nominal", "`t_gbm` coverage %", "`t_gbm` interval score",
                          "best nominal competitor", "its interval score", "ratio", "reading", "best competitor (nominal or not)", "its interval score", "ratio",
                          "reading", "competitors not judged"], vo.table2_rows(vlist), "llllrlrrllrrll") if vlist else ["No result.", ""]
    lines += vo.count_lines(vlist)
    return lines, sums, pm


READING_TITLES = {
    1: "Reading 1: `loo_t_sc` against `t_gbm` (the decisive row)",
    2: "Reading 2: `gam_nt_global` against `t_gbm`",
    3: "Reading 3: `t_gbm` against `t_gbm_sc` (effect of the unit weighting with atom)",
    4: "Reading 4: `t_gbm_sc` against `gam_nt_global` (effect of matching at the same nominal level)",
}
READING_NOTES = {
    1: ("Words of the design (`plan/E12_design.md` section 3, item 4; by section 8, item 1, "
        "`loo_t_sc` is the reference): 'If `loo_t` is nominal in the cluster and isolated "
        "cells and its interval score is not worse than that of `t_gbm`, the claim fails; "
        "for the authors to decide.' With many such cells the claim has to be narrowed or "
        "fails, for the authors to decide. The script only counts cells and draws no "
        "conclusion. 'Not significantly worse than' = the lower end of the 95% CI of the "
        "ratio `loo_t_sc` ÷ `t_gbm` is not above 1."),
    2: ("Words of the design (section 3, item 4): 'If `gam_nt_global` and "
        "`t_gbm` are the same, drop the matching from the M series and write "
        "the method more simply.' Here we count the cells where the CI of the "
        "coverage difference contains 0 and the CI of the interval-score "
        "ratio contains 1."),
    3: "Design section 8, item 2: `t_gbm` against `t_gbm_sc` is the effect of the unit weighting and the atom (how much more coverage, how much more width).",
    4: "Design section 8, item 2: `t_gbm_sc` against `gam_nt_global` is the effect of matching at the same nominal level.",
}


def _ablation_lines(abl_t: pd.DataFrame) -> list[str]:
    """Section 3."""
    lines = ["## 3. Ablation (only the deployments of `--ours-abl`)", "",
             ("The rows of each cell follow the order of the table below; the three "
              "label columns are pool, scale, calibration. In the leave-one-out pool "
              "every sensor has only one unit and the location-difficulty model cannot "
              "estimate a slope, so the leave-one-out pool has only the two rows 'no "
              "scale' and 'time factor'. Paired ratio = this variant ÷ `t_gbm`, paired "
              "coverage difference = this variant − `t_gbm` (percentage points), both "
              "paired by deployment, mean [95% CI]."), ""]
    pdm = e11.per_deploy_metrics(abl_t) if len(abl_t) else pd.DataFrame(
        columns=["dataset", "scheme", "base", "variant", "deploy", "cov", "width", "is"])
    cells = e11._cells(pdm) if len(pdm) else []
    if not cells:
        lines += ["No result.", ""]
    for c in cells:
        lines += [f"### {_cname(c)}", ""]
        lines += er.md_table(ABL_HEADER, ablation_rows(e11._cell_rows(pdm, *c)), "llllrrlrrrrr")
    lines += ["### 3.1 Four readings of the ablation (cluster and isolated cells of the five environmental networks × both predictors, 20 cells)", ""]
    for k in (1, 2, 3, 4):
        head, rows, count_head, net = reading_rows(pdm, k)
        lines += [f"#### {READING_TITLES[k]}", "", READING_NOTES[k], ""]
        lines += er.md_table(head, rows, "llrrllrlrlrl" + "l" * (len(head) - 12))
        lines += er.md_table(["network", "cells with results", count_head, "these cells"], net, "lrrl")
    return lines


def _location_lines(frame: pd.DataFrame, full_t: pd.DataFrame,
                    sums: dict[tuple[str, str, str], list[vo.MethodSummary]],
                    pm: dict[tuple[str, str, str, vo.Method], tuple[int, int]],
                    excluded: frozenset[tuple[str, str, int]]) -> list[str]:
    """Section 4."""
    lines = ["## 4. Location level", "", "### 4.1 `pac_n`, `pac` and the competitors (as Table 3 of `code/e11_vs_opponents.py`)", "",
             ("Location share = share of the targets with valid pairs whose "
              "coverage over time is ≥ 90%, mean over deployments [95% CI]; last "
              "column = deployment-paired location share of `pac_n` minus that of "
              "this method, percentage points, mean [95% CI] (paired deployments, "
              "excluded). Unbounded intervals count as covering, so the location "
              "share of methods with many unbounded pairs is inflated; see "
              "'unbounded pairs %'."),
             ""]
    if not sums:
        lines += ["No result.", ""]
    for c, ss in sums.items():
        rows = location_rows(vo._cell_frame(frame, *c), ss, vo._cell_excluded(excluded, c), pm, c)
        if rows:
            lines += [f"#### {_cname(c)}", ""]
            lines += er.md_table(vo.T3_HEADER, rows, "llrrrrr")
    lines += ["### 4.2 `pac_n`, `pac` against the uniform half-width with the same mean (convention of section 3 of `evidence/E11_full.md`)", "",
              ("Set A = targets whose q0, width and kappa are all finite ('excluded %' = "
               "share of targets with finite q0 but unbounded width). Mean width w̄ = mean "
               "over A of the mean widths of the targets; uniform half-width = w̄ / 2, its "
               "location share = mean(w̄ / 2 ≥ q0); difference = location share − uniform "
               "half-width location share, mean over deployments [95% CI]."),
              ""]
    rows = uniform_rows(full_t)
    lines += er.md_table(UNI_HEADER, rows, "lllrrrrrr") if rows else ["No result.", ""]
    return lines


def _mem_lines(status_dir: Path | None) -> list[str]:
    """Section 5 (skipped when mem.tsv does not exist)."""
    if status_dir is None:
        return []
    res = mem_rows(Path(status_dir) / "mem.tsv")
    if res is None:
        logger.info("no %s/mem.tsv; section 5 skipped", status_dir)
        return []
    rows, fails = res
    lines = ["## 5. Runs", "", (f"From `{_rel_path(Path(status_dir) / 'mem.tsv')}` (one row per attempt). Median "
             f"seconds over successful attempts only; peak memory is the largest over all attempts (GiB)."), ""]
    lines += er.md_table(["job class", "jobs", "attempts", "successful attempts", "median seconds", "largest peak memory GiB", "failed attempts"], rows,
                         "lrrrrrr") if rows else ["No records.", ""]
    lines += ["Failed attempts:", ""]
    lines += er.md_table(["job", "class", "exit code", "seconds", "peak memory GiB", "later succeeded"], fails, "llrrrl") if fails else \
        ["None.", ""]
    return lines


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--ours-full", type=Path, nargs="+", default=[], help="E11 full run directories or their parents")
    p.add_argument("--ours-abl", type=Path, nargs="+", default=[], help="e12_ours.py directories or their parents")
    p.add_argument("--cheap", type=Path, nargs="+", default=[], help="e12_opponents.py cheap directories or parents")
    p.add_argument("--heavy", type=Path, nargs="+", default=[], help="e12_opponents.py heavy directories or parents")
    p.add_argument("--status-dir", type=Path, default=ROOT / "cloud_status",
                   help="cloud_status directory with mem.tsv (section 5 is skipped without it)")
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
    write_report(args.ours_full, args.ours_abl, args.cheap, args.heavy, args.out, args.status_dir, command)
    logger.info("report -> %s", args.out)


if __name__ == "__main__":
    main()
