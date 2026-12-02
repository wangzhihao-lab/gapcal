"""E13-B report: results of the administrative gaps from the stored outputs (no experiment is run, read only).

plan/E13_design.md section 2 (what E13-B is), 10.3-10.4 (predictions written in advance) and the last item of
section 18 (the AQS leave-one-state readings). The administrative deployments are stored under the hold-out name
"cluster" with deployment numbers >= 1000 (AQI-437 one city per deployment 1000-1039, AQS one state 1000-1043,
AURN one region 1000-1011; splits/admin_20261111/admin_units.csv).

Inputs (formats of the E12 drivers; one directory per block, or their parent; several paths allowed):
* --ours: code/e12_ours.py run (targets.csv, deploy.csv, failures.csv).
* --cheap, --heavy: code/e12_opponents.py cheap and code/e13_admin.py heavy (metrics.csv, sites.csv, deploy.csv).
* --splits: the administrative splits directory (admin_units.csv: expected deployments and the unit codes).

Every number comes from the existing implementations, imported, so that it is on the same footing as the E12 main
table: per-deployment rows by e11_vs_opponents.e11_frame (our variants, through e11_dev.per_deploy_metrics) and
e11_vs_opponents.opponent_frame (cheap and heavy groups, gp rows repeated under both bases); per-method numbers by
e11_vs_opponents.summarize_method; nominal by e12_report._nominal_or_none (e11_dev._nominal: mean >= 89% and t 95%
CI upper >= 90%); t intervals by uk_e7_report.t_interval; paired per-deployment interval-score ratio method /
gam_nt_global by e11_vs_opponents.paired_ratio, summarised as a geometric mean with the t 95% interval of the log
ratios exponentiated, judged by e12_report.verdict against 1; deployments whose target set differs between ours and
the opponent runs (e11_vs_opponents.target_set_check) are left out of the pairing of the opponents, as in E12.

Two sets: every deployment, and without the 3 deployments already run by the local dry run (aqi437 1000,
aurn_pm25 1000 and 1001; plan/E13_design.md 10.4).

Completeness: the expected number of deployments per network (40, 44, 12; and the deployments of admin_units.csv),
every group (ours, cheap, heavy) on every deployment, every variant of e12_report.ABL_VARIANTS x both bases, every
cheap opponent, every heavy method of the groups of make_jobs.heavy_method_set, every (method, score, predictor)
seen in a network on every deployment of it, and the failures.csv records. Anything missing is listed at the top of
the report and the exit code is 1; with --allow-incomplete the tables are written anyway (exit 0) and the report
says it is incomplete.

Outputs: --out (markdown: completeness, the readings written in advance, key rows, AQS per state), the same stem
.csv (every network x base x method x set) and <stem>_units_<dataset>.csv (per-unit coverage, both bases). The
predicted vs actual comparison is code/e13_admin_predict.py compare (not redone here; the report points to it).

Run once the cloud results are pulled (from the project root):
    .venv/bin/python -I code/e13_admin_report.py report \
    --ours runs/e13_admin/ours --cheap runs/e13_admin/cheap --heavy runs/e13_admin/heavy \
    --splits splits/admin_20261111 --out evidence/E13_admin_results.md

"""

from __future__ import annotations

import argparse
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
import e12_report as e12r
import uk_e7_heavy as hv
import uk_e7_report as er
from make_jobs import heavy_method_set

__all__ = ["DRYRUN_SEEN", "NETWORKS", "Inputs", "build_frame", "completeness", "drop_dryrun", "geo_interval",
           "load_inputs", "main", "readings", "summarize", "unit_table"]

logger = logging.getLogger(__name__)

NAN = float("nan")
ADMIN_BASE = 1000
ADMIN_SCHEME = "cluster"
# dataset -> (unit type, expected deployments, display name)
NETWORKS: dict[str, tuple[str, int, str]] = {"aqi437": ("city", 40, "AQI-437 leave-one-city-out"),
                                             "aqs_pm25": ("state", 44, "AQS leave-one-state-out"),
                                             "aurn_pm25": ("region", 12, "AURN leave-one-region-out")}
READ_ORDER = ("aqi437", "aqs_pm25", "aurn_pm25")  # the order of the prediction in plan/E13_design.md 10.3
NET_NAMES = {k: v[2] for k, v in NETWORKS.items()}
DRYRUN_SEEN: frozenset[tuple[str, int]] = frozenset({("aqi437", 1000), ("aurn_pm25", 1000), ("aurn_pm25", 1001)})
SETS: tuple[tuple[str, str], ...] = (("all", "all deployments"), ("fresh", "without the 3 already run in the dry run"))
BASES = e11.BASES
REF = "gam_nt_global"
SCP_B = "loo_global_sc"
OURS_KEY = ("loo_global_sc", "loo_t_sc", "gam_nt_global", "t_gbm", "pac_n")
OURS_EXPECTED = tuple(e12r.ABL_VARIANTS)
SW_FAMILY = ("sw_snap_local", "sw_snap_global", "sw_pool_local", "gscp_snap_global", "slscp_snap_global",
             "naive_snap")
SW_SNAP = "sw_snap_global"
SW_PAPER_COV = 0.879  # Sen and Saha 2026, EPA leave-one-state (annual means, with covariates)
# (source, method) of the per-unit tables, score abs
UNIT_METHODS: tuple[tuple[str, str], ...] = (("e11", "loo_global_sc"), ("e11", "loo_t_sc"), ("e11", "gam_nt_global"),
                                             ("e11", "t_gbm"), ("e7", "scp_b"), ("heavy", SW_SNAP))
COMPARE_MD = "evidence/E13_admin_compare.md"
UNIT_COLUMNS = ["dataset", "deploy", "unit_type", "unit_id", "n_targets", "n_observed"]
KEY = ["dataset", "scheme", "deploy"]


# ----------------------------------------------------------------------------- reading


@dataclass(frozen=True)
class Inputs:
    """The administrative rows of the three groups and the expected units.

    Attributes:
        targets: targets.csv rows of --ours.
        ours_deploy: deploy.csv rows of --ours.
        ours_fail: failures.csv rows of --ours.
        ours_dirs: Directories of --ours read.
        cheap: Cheap group (metrics, sites, deploy, failures restricted to the administrative rows).
        heavy: Heavy group (likewise).
        units: admin_units.csv (empty when missing).
        dropped: Rows left out because they are not administrative deployments, per input.
    """

    targets: pd.DataFrame
    ours_deploy: pd.DataFrame
    ours_fail: pd.DataFrame
    ours_dirs: tuple[Path, ...]
    cheap: er.GroupData
    heavy: er.GroupData
    units: pd.DataFrame
    dropped: dict[str, int] = field(default_factory=dict)


def admin_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows of an administrative deployment (one of NETWORKS, hold-out "cluster", deployment >= 1000)."""
    if df.empty or not set(KEY) <= set(df.columns):
        return np.zeros(len(df), dtype=bool)
    return (df["dataset"].astype(str).isin(list(NETWORKS)) & (df["scheme"].astype(str) == ADMIN_SCHEME)
            & (df["deploy"].astype(np.int64) >= ADMIN_BASE)).to_numpy()


def _admin(df: pd.DataFrame, what: str, dropped: dict[str, int]) -> pd.DataFrame:
    """The administrative rows of df; the number of other rows is recorded under what (never silently)."""
    if df.empty:
        return df
    if not set(KEY) <= set(df.columns):
        dropped[what] = dropped.get(what, 0) + len(df)
        return df.iloc[0:0]
    keep = admin_mask(df)
    if (~keep).any():
        dropped[what] = dropped.get(what, 0) + int((~keep).sum())
        logger.info("%s: %d rows outside the administrative deployments left out", what, int((~keep).sum()))
    out = df[keep].reset_index(drop=True)
    out["deploy"] = out["deploy"].astype(np.int64)
    return out


def read_units(splits_dir: Path) -> pd.DataFrame:
    """admin_units.csv of the splits directory (unit_id as text); empty frame when it is missing."""
    p = Path(splits_dir) / "admin_units.csv"
    if not p.is_file():
        logger.warning("no %s", p)
        return pd.DataFrame(columns=UNIT_COLUMNS)
    u = pd.read_csv(p, dtype={"unit_id": str})
    u["deploy"] = u["deploy"].astype(np.int64)
    return u[u["dataset"].isin(list(NETWORKS))].reset_index(drop=True)


def _group(kind: str, paths: Sequence[Path], dropped: dict[str, int]) -> er.GroupData:
    """er.read_group restricted to the administrative rows."""
    g = er.read_group(kind, [Path(p) for p in paths]) if paths else er.GroupData(kind=kind)
    return er.GroupData(kind=g.kind, dirs=g.dirs, skipped=g.skipped,
                        metrics=_admin(g.metrics, f"{kind} metrics.csv", dropped),
                        sites=_admin(g.sites, f"{kind} sites.csv", dropped),
                        deploy=_admin(g.deploy, f"{kind} deploy.csv", dropped),
                        failures=_admin(g.failures, f"{kind} failures.csv", dropped), configs=g.configs)


def load_inputs(ours: Sequence[Path], cheap: Sequence[Path], heavy: Sequence[Path], splits_dir: Path) -> Inputs:
    """Read the three groups (administrative rows only) and admin_units.csv.

    Args:
        ours: --ours directories or parents.
        cheap: --cheap directories or parents.
        heavy: --heavy directories or parents.
        splits_dir: Administrative splits directory.

    Returns:
        The inputs.
    """
    dropped: dict[str, int] = {}
    try:
        t, dep, fails, dirs = e10.load_runs([Path(p) for p in ours])
    except FileNotFoundError as exc:
        logger.warning("%s", exc)
        t, dep = pd.DataFrame(columns=list(e11.TARGET_COLUMNS)), pd.DataFrame(columns=KEY)
        fails, dirs = pd.DataFrame(columns=[*KEY, "error"]), []
    return Inputs(targets=_admin(t, "ours targets.csv", dropped), ours_deploy=_admin(dep, "ours deploy.csv", dropped),
                  ours_fail=_admin(fails, "ours failures.csv", dropped), ours_dirs=tuple(dirs),
                  cheap=_group("cheap", cheap, dropped), heavy=_group("heavy", heavy, dropped),
                  units=read_units(splits_dir), dropped=dropped)


def build_frame(inp: Inputs) -> pd.DataFrame:
    """Per-deployment rows of every method in the common layout of e11_vs_opponents (vo.COLUMNS).

    Our variants: every variant present (vo.e11_frame); cheap and heavy: every method on the krg, lr and gp
    predictors (vo.opponent_frame; idw and knn are not a base of this report).
    """
    empty = pd.DataFrame(columns=vo.COLUMNS)
    parts = []
    if len(inp.targets):
        parts.append(vo.e11_frame(inp.targets, sorted(set(inp.targets["variant"].astype(str)))))
    if not inp.cheap.metrics.empty:
        parts.append(vo.opponent_frame(inp.cheap.metrics, "e7"))
    if not inp.heavy.metrics.empty:
        parts.append(vo.opponent_frame(inp.heavy.metrics, "heavy"))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else empty


def drop_dryrun(df: pd.DataFrame) -> pd.DataFrame:
    """df without the 3 deployments already run by the local dry run (DRYRUN_SEEN)."""
    if df.empty:
        return df
    seen = [(str(a), int(b)) in DRYRUN_SEEN for a, b in zip(df["dataset"], df["deploy"], strict=True)]
    return df[~np.asarray(seen, dtype=bool)].reset_index(drop=True)


# ----------------------------------------------------------------------------- completeness


def expected_deploys(units: pd.DataFrame) -> dict[str, list[int]]:
    """Deployments expected per network: those of admin_units.csv, else 1000 .. 1000 + expected count - 1."""
    out: dict[str, list[int]] = {}
    for net, (_ut, n, _name) in NETWORKS.items():
        d = sorted(units.loc[units["dataset"] == net, "deploy"].astype(int)) if len(units) else []
        out[net] = d or list(range(ADMIN_BASE, ADMIN_BASE + n))
    return out


def _deploys(df: pd.DataFrame, net: str) -> set[int]:
    if df.empty or "dataset" not in df.columns:
        return set()
    return set(df.loc[df["dataset"] == net, "deploy"].astype(int))


def _combo_issues(group: str, net: str, rows: pd.DataFrame, cols: Sequence[str], required: Sequence[str],
                  have: Sequence[int]) -> list[str]:
    """Missing (cols) combinations per deployment of one group and network.

    Expected on every deployment of have: every combination seen anywhere in the network, and every required
    first-column value (with any other columns).
    """
    issues: list[str] = []
    if not have:
        return issues
    combos = {tuple(map(str, r)) for r in rows[list(cols)].drop_duplicates().itertuples(index=False)}
    for v in required:
        if not any(c[0] == v for c in combos):
            issues.append(f"`{group}` · `{net}`: `{v}` has no result on any deployment of this network (deployments {e12r._ranges(have)})")
    by_dep: dict[tuple[str, ...], list[int]] = {}
    for d in have:
        sub = rows[rows["deploy"] == d]
        got = {tuple(map(str, r)) for r in sub[list(cols)].drop_duplicates().itertuples(index=False)}
        miss = tuple(sorted(" · ".join(c) for c in combos - got))
        if miss:
            by_dep.setdefault(miss, []).append(d)
    for miss, deps in by_dep.items():
        issues.append(f"`{group}` · `{net}` deployments {e12r._ranges(deps)}: {len(miss)} item(s) missing ({', '.join(miss)})")
    return issues


def completeness(inp: Inputs) -> list[str]:
    """Everything missing, one line per item (empty list: complete).

    Args:
        inp: The inputs.

    Returns:
        Lines ready for the report.
    """
    issues: list[str] = []
    exp = expected_deploys(inp.units)
    if inp.units.empty:
        issues.append("no `admin_units.csv` in the split directory; the expected deployments are counted as consecutive numbers from 1000")
    for net, (_ut, n, _name) in NETWORKS.items():
        k = int((inp.units["dataset"] == net).sum()) if len(inp.units) else n
        if k != n:
            issues.append(f"`{net}`: `admin_units.csv` has {k} units, {n} expected")
    groups = (("ours", inp.ours_deploy, inp.targets), ("cheap", inp.cheap.metrics, inp.cheap.metrics),
              ("heavy", inp.heavy.metrics, inp.heavy.metrics))
    for net in NETWORKS:
        want = set(exp[net])
        for gname, dep_df, _rows in groups:
            have = _deploys(dep_df, net)
            if want - have:
                issues.append(f"`{gname}` · `{net}`: {len(want - have)} deployment(s) missing "
                              f"({e12r._ranges(sorted(want - have))}), {len(want)} expected")
            if have - want:
                issues.append(f"`{gname}` · `{net}`: deployments not in the split file: {e12r._ranges(sorted(have - want))}")
        # ours: every variant x base on every deployment of deploy.csv
        have_o = sorted(_deploys(inp.ours_deploy, net) & want)
        t = inp.targets[inp.targets["dataset"] == net] if len(inp.targets) else inp.targets
        by_dep: dict[tuple[str, ...], list[int]] = {}
        for d in have_o:
            sub = t[t["deploy"] == d] if len(t) else t
            got = {(str(v), str(b)) for v, b in zip(sub["variant"], sub["base"], strict=True)} if len(sub) else set()
            extra = {(v, b) for v, b in got if v not in OURS_EXPECTED}
            want_vb = {(v, b) for v in OURS_EXPECTED for b in BASES} | {(v, b) for v, _ in extra for b in BASES}
            miss = tuple(sorted(f"{v} · {b}" for v, b in want_vb - got))
            if miss:
                by_dep.setdefault(miss, []).append(d)
        for miss, deps in by_dep.items():
            issues.append(f"`ours` · `{net}` deployments {e12r._ranges(deps)}: {len(miss)} variant · predictor item(s) missing ({', '.join(miss)})")
        for gname, g, required in (("cheap", inp.cheap, vo.CHEAP_OPPONENTS),
                                   ("heavy", inp.heavy, tuple(m for grp in heavy_method_set(net)
                                                              for m in hv.GROUP_METHODS[grp]))):
            m = g.metrics
            if m.empty:
                continue
            m = m[(m["dataset"] == net) & m["predictor"].isin([*BASES, vo.SNAP_PREDICTOR])]
            issues += _combo_issues(gname, net, m, ["method", "score", "predictor"], required,
                                    sorted(_deploys(m, net) & want))
    for gname, f in (("ours", inp.ours_fail), ("cheap", inp.cheap.failures), ("heavy", inp.heavy.failures)):
        if f is None or f.empty:
            continue
        for r in f.itertuples(index=False):
            err = str(getattr(r, "error", ""))[:80]
            issues.append(f"`{gname}` failures.csv: `{r.dataset}` No. {int(r.deploy)} ({err})")
    return issues


# ----------------------------------------------------------------------------- summaries


def geo_interval(ratios: Sequence[float] | np.ndarray) -> er.Interval:
    """Geometric mean of the finite positive ratios and the t 95% interval of their logs, exponentiated.

    Args:
        ratios: Per-deployment ratios (others are dropped).

    Returns:
        Interval(exp mean log, exp lo, exp hi, n); lo, hi NaN below 2 values, everything NaN for none.
    """
    a = np.asarray(ratios, dtype=np.float64)
    a = a[np.isfinite(a) & (a > 0)]
    iv = er.t_interval(np.log(a))
    return er.Interval(math.exp(iv.mean) if np.isfinite(iv.mean) else NAN,
                       math.exp(iv.lo) if np.isfinite(iv.lo) else NAN,
                       math.exp(iv.hi) if np.isfinite(iv.hi) else NAN, iv.n)


SUMMARY_COLUMNS = ["set", "dataset", "base", "source", "kind", "method", "score", "predictor", "n_deploy", "cov_mean",
                   "cov_lo", "cov_hi", "nominal", "below85", "is_mean", "ratio_gm", "ratio_lo", "ratio_hi", "ratio_n",
                   "ratio_excluded", "ratio_verdict", "width", "inf_pairs", "missing_vs_ref", "other_times"]


def summarize(frame: pd.DataFrame, set_name: str, n_test: dict[tuple[str, str, int], float] | None = None,
              excluded: frozenset[tuple[str, int]] = frozenset()) -> pd.DataFrame:
    """One row per network x base x method (SUMMARY_COLUMNS).

    Args:
        frame: Per-deployment rows (vo.COLUMNS) of one set.
        set_name: "all" or "fresh".
        n_test: Test times per deployment of the cheap group (vo.summarize_method's other_times).
        excluded: (dataset, deploy) whose target sets differ between ours and the opponent runs; left out of the
            pairing of every non-ours method.

    Returns:
        The summary; nominal is yes / no / too few deployments (fewer than 2 deployments).
    """
    rows: list[dict[str, object]] = []
    n_test = n_test or {}
    for net in NETWORKS:
        for base in BASES:
            cell = frame[(frame["dataset"] == net) & (frame["base"] == base)] if len(frame) else frame
            if cell.empty:
                continue
            ref = vo.rows_of(cell, vo.Method("e11", REF, "abs", base))
            ex = frozenset(d for n, d in excluded if n == net)
            for m in e12r._methods(cell):
                r = vo.rows_of(cell, m)
                s = vo.summarize_method(r, m, ref, n_test, ex)
                nom, iv = e12r._nominal_or_none(r)
                use = ref if m.source == "e11" else ref[~ref["deploy"].astype(int).isin(list(ex))]
                n_ex = len(ref) - len(use)
                gi = geo_interval(vo.paired_ratio(r, use, "is")) if len(use) else er.t_interval([])
                rows.append({"set": set_name, "dataset": net, "base": base, "source": m.source, "kind": m.kind,
                             "method": m.method, "score": m.score, "predictor": m.predictor, "n_deploy": s.n,
                             "cov_mean": iv.mean, "cov_lo": iv.lo, "cov_hi": iv.hi, "nominal": e12r._yn(nom),
                             "below85": s.below85, "is_mean": s.isc, "ratio_gm": gi.mean, "ratio_lo": gi.lo,
                             "ratio_hi": gi.hi, "ratio_n": gi.n, "ratio_excluded": n_ex,
                             "ratio_verdict": e12r.verdict(gi, 1.0), "width": s.width, "inf_pairs": s.inf,
                             "missing_vs_ref": s.missing, "other_times": s.other_times})
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _get(summ: pd.DataFrame, net: str, base: str, method: str, source: str = "e11", score: str = "abs",
         predictor: str | None = None) -> pd.Series | None:
    """One summary row (None if absent); predictor defaults to the base."""
    if summ.empty:
        return None
    pred = base if predictor is None else predictor
    sel = summ[(summ["dataset"] == net) & (summ["base"] == base) & (summ["method"] == method)
               & (summ["source"] == source) & (summ["score"] == score) & (summ["predictor"] == pred)]
    return None if sel.empty else sel.iloc[0]


def _iv(r: pd.Series, p: str = "cov") -> er.Interval:
    if p == "cov":
        return er.Interval(float(r["cov_mean"]), float(r["cov_lo"]), float(r["cov_hi"]), int(r["n_deploy"]))
    return er.Interval(float(r["ratio_gm"]), float(r["ratio_lo"]), float(r["ratio_hi"]), int(r["ratio_n"]))


def _cov_text(r: pd.Series | None) -> str:
    """mean % [CI], nominal yes/no (n deployments)."""
    if r is None:
        return "no result"
    iv = _iv(r)
    return f"{e10._pct(iv.mean)}% {e10._ci(iv)}, nominal {r['nominal']} ({int(r['n_deploy'])} deployments)"


def _net(net: str) -> str:
    return NET_NAMES.get(net, net)


# ----------------------------------------------------------------------------- readings written in advance


def readings(summ: pd.DataFrame) -> list[str]:
    """The readings of plan/E13_design.md 10.3 and 18 on one set: prior statement → actual → holds / fails (numbers only).

    Args:
        summ: summarize() rows of one set.

    Returns:
        Markdown lines.
    """
    lines: list[str] = []
    for base in BASES:
        bn = e10.BASE_NAMES.get(base, base)
        sc = {n: _get(summ, n, base, SCP_B) for n in READ_ORDER}
        gm = {n: _get(summ, n, base, REF) for n in READ_ORDER}
        actual = "; ".join(f"{_net(n)} {_cov_text(sc[n])}" for n in READ_ORDER)
        noms = [None if sc[n] is None else sc[n]["nominal"] for n in READ_ORDER]
        st = ("holds" if all(v == "no" for v in noms) else "fails" if "yes" in noms else "undetermined (missing results or too few deployments)")
        lines.append(f"- **(i-1) {bn}** prior: SCP-b (`{SCP_B}`) not nominal on any of the three networks → actual: {actual} → **{st}**")
        means = [float(sc[n]["cov_mean"]) if sc[n] is not None else NAN for n in READ_ORDER]
        if all(np.isfinite(means)):
            st = "holds" if means[0] < means[1] < means[2] else "fails"
        else:
            st = "undetermined (missing results)"
        order = " / ".join(f"{_net(n)} {e10._pct(v)}%" for n, v in zip(READ_ORDER, means, strict=True))
        lines.append(f"- **(i-2) {bn}** prior: mean coverage of SCP-b AQI-437 < AQS < AURN (largest loss on AQI-437, "
                     f"then AQS, smallest on AURN) → actual: {order} → **{st}**")
        two = ("aqi437", "aqs_pm25")
        noms = [None if gm[n] is None else gm[n]["nominal"] for n in two]
        st = ("holds" if all(v == "yes" for v in noms) else "fails" if "no" in noms else "undetermined (missing results or too few deployments)")
        lines.append(f"- **(i-3) {bn}** prior: `{REF}` nominal on AQI-437 and AQS → actual: "
                     + "; ".join(f"{_net(n)} {_cov_text(gm[n])}" for n in two) + f" → **{st}**")
    lines.append("")
    sw = []
    for m in SW_FAMILY:
        r = _get(summ, "aqs_pm25", BASES[0], m, source="heavy", predictor=vo.SNAP_PREDICTOR)
        sw.append(f"`{m}` {_cov_text(r)}")
    lines.append("- **(ii-a)** Mean coverage of our implementation of the SW family on AQS leave-one-state-out (constant mean, its own gp center; the same numbers under both predictors): "
                 + "; ".join(sw) + f". Side by side: leave-one-state-out coverage reported by the original paper (Sen and Saha 2026) {SW_PAPER_COV:.3f}, in a different setting (annual "
                                  "means, with covariates; here hourly values, no covariates). This item only places the numbers side by side and gives no holds/fails verdict.")
    for base in BASES:
        r = _get(summ, "aqs_pm25", base, REF)
        st = "no result" if r is None else {"yes": "holds", "no": "fails"}.get(str(r["nominal"]), "undetermined (too few deployments)")
        lines.append(f"- **(ii-b) {e10.BASE_NAMES.get(base, base)}** prior (to be checked): `{REF}` nominal on AQS "
                     f"leave-one-state-out (mean ≥ 89% and t-interval upper end ≥ 90%) → actual: {_cov_text(r)} → **{st}**")
    lines.append("")
    return lines


# ----------------------------------------------------------------------------- per unit


def unit_table(frame: pd.DataFrame, units: pd.DataFrame, net: str) -> pd.DataFrame:
    """Per-unit deployment coverage of UNIT_METHODS (score abs), both bases, one row per deployment x base.

    Args:
        frame: Per-deployment rows (vo.COLUMNS), every deployment.
        units: admin_units.csv rows.
        net: Dataset.

    Returns:
        Columns of admin_units.csv, base, dryrun_seen and cov_<method> (NaN where there is no result); deployments
        with a result but not in admin_units.csv are kept (unit columns NaN).
    """
    u = units[units["dataset"] == net][UNIT_COLUMNS] if len(units) else pd.DataFrame(columns=UNIT_COLUMNS)
    parts = []
    for base in BASES:
        sub = frame[(frame["dataset"] == net) & (frame["base"] == base) & (frame["score"] == "abs")] \
            if len(frame) else frame
        t = u.assign(base=base)
        for src, meth in UNIT_METHODS:
            r = sub[(sub["source"] == src) & (sub["method"] == meth)][["deploy", "cov"]].drop_duplicates("deploy")
            t = t.merge(r.rename(columns={"cov": f"cov_{meth}"}), on="deploy", how="outer")
        t["dataset"], t["base"] = net, base
        parts.append(t)
    out = pd.concat(parts, ignore_index=True)
    out["deploy"] = out["deploy"].astype(np.int64)
    out["dryrun_seen"] = [(net, int(d)) in DRYRUN_SEEN for d in out["deploy"]]
    cols = [*UNIT_COLUMNS, "base", "dryrun_seen", *(f"cov_{m}" for _s, m in UNIT_METHODS)]
    return out[cols].sort_values(["base", "deploy"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- report


MAIN_HEADER = ["method", "deployments", "mean coverage % [95% CI]", "nominal", "deployments < 85% %", "mean interval score",
               f"interval-score ratio this method ÷ `{REF}` geometric mean [95% CI] (pairs)", "reading", "mean width", "unbounded pairs %"]
FRESH_HEADER = ["method", "deployments", "mean coverage % [95% CI]", "nominal", "deployments < 85% %",
                f"interval-score ratio ÷ `{REF}` [95% CI] (pairs)", "reading"]


def _label(r: pd.Series) -> str:
    s = f"`{r['method']}` · {r['score']}"
    s += " (gp with its own center)" if r["predictor"] == vo.SNAP_PREDICTOR else ""
    return s + {"ours": "", "cheap": " (cheap group)", "heavy": " (heavy group)"}.get(str(r["kind"]), f" ({r['kind']})")


def key_rows(summ: pd.DataFrame) -> pd.DataFrame:
    """Rows shown in the markdown: our OURS_KEY variants, cheap and heavy opponents with the abs score."""
    if summ.empty:
        return summ
    ours = (summ["kind"] == "ours") & summ["method"].isin(list(OURS_KEY))
    opp = summ["kind"].isin(["cheap", "heavy"]) & (summ["score"] == "abs")
    k = summ[ours | opp]
    pos = [OURS_KEY.index(m) if kd == "ours" else -1 for m, kd in zip(k["method"], k["kind"], strict=True)]
    rank = np.where(np.asarray(pos) >= 0, 0, 1)
    order = np.lexsort((np.arange(len(k)), np.asarray(pos), rank, k["base"].to_numpy(), k["dataset"].to_numpy()))
    return k.iloc[order]


def _ratio_cells(r: pd.Series) -> tuple[str, str]:
    if r["method"] == REF and r["source"] == "e11":
        return "1 (itself)", "—"
    txt = e10._mean_ci(_iv(r, "ratio"), 1.0, 3)
    if int(r["ratio_n"]):
        txt += f" ({int(r['ratio_n'])}" + (f", excluded {int(r['ratio_excluded'])}" if int(r["ratio_excluded"]) else "") + ")"
    return txt, str(r["ratio_verdict"])


def _main_table(summ: pd.DataFrame, fresh: bool) -> list[str]:
    lines: list[str] = []
    k = key_rows(summ)
    for net in NETWORKS:
        if fresh and not any(n == net for n, _d in DRYRUN_SEEN):
            continue
        for base in BASES:
            cell = k[(k["dataset"] == net) & (k["base"] == base)]
            lines += [f"#### {_net(net)} · {e10.BASE_NAMES.get(base, base)}", ""]
            if cell.empty:
                lines += ["No result.", ""]
                continue
            rows = []
            for _i, r in cell.iterrows():
                rt, vd = _ratio_cells(r)
                cov = e10._mean_ci(_iv(r), 100.0, 1)
                if fresh:
                    rows.append([_label(r), int(r["n_deploy"]), cov, r["nominal"], e10._pct(r["below85"]), rt, vd])
                else:
                    rows.append([_label(r), int(r["n_deploy"]), cov, r["nominal"], e10._pct(r["below85"]),
                                 e10._g(r["is_mean"]), rt, vd, e10._g(r["width"]), e10._pct(r["inf_pairs"])])
            lines += er.md_table(FRESH_HEADER if fresh else MAIN_HEADER, rows,
                                 "lrrlrll" if fresh else "lrrlrrllrr")
    return lines


def _aqs_lines(ut: pd.DataFrame, k: int = 8) -> list[str]:
    """Lowest and highest k states by SCP-b coverage (KRG base)."""
    t = ut[ut["base"] == BASES[0]].sort_values(f"cov_{SCP_B}", na_position="last")
    head = ["state code", "deployment", "number of target sites", "SCP-b `loo_global_sc` %", "`loo_t_sc` %", f"`{REF}` %", f"SW-snap `{SW_SNAP}` %"]

    def rows(df: pd.DataFrame) -> list[list[object]]:
        return [[str(r["unit_id"]) + (" (already run in the dry run)" if r["dryrun_seen"] else ""), int(r["deploy"]),
                 "—" if pd.isna(r["n_targets"]) else int(r["n_targets"]),
                 *(e10._pct(float(r[f"cov_{m}"])) for m in (SCP_B, "loo_t_sc", REF, SW_SNAP))]
                for _i, r in df.iterrows()]

    fin = t[t[f"cov_{SCP_B}"].notna()]
    out = [f"Sorted by SCP-b coverage (KRG predictor): the lowest {min(k, len(fin))} and the highest {min(k, len(fin))} states; the full table (both predictors) is in the csv.", ""]
    if fin.empty:
        return [*out, "No result.", ""]
    out += ["Lowest:", "", *er.md_table(head, rows(fin.head(k)), "lrrrrrr")]
    out += ["Highest:", "", *er.md_table(head, rows(fin.tail(k).iloc[::-1]), "lrrrrrr")]
    return out


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def write_report(inp: Inputs, out: Path, command: str, allow_incomplete: bool) -> int:
    """Write the report and the csv files.

    Args:
        inp: The inputs.
        out: Markdown path; out.with_suffix(".csv") and <stem>_units_<dataset>.csv beside it.
        command: Command line recorded in the report.
        allow_incomplete: Write the tables even when something is missing.

    Returns:
        0 written (complete, or incomplete with allow_incomplete); 1 incomplete (only the list of what is missing
        is written); 2 no administrative result at all.
    """
    issues = completeness(inp)
    frame = build_frame(inp)
    out.parent.mkdir(parents=True, exist_ok=True)
    title = "# E13-B results of the administrative gaps (generated by `code/e13_admin_report.py`, reads existing outputs only)"
    head = [f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; command: `{command}`.",
            (f"- Inputs: ours {len(inp.ours_dirs)} blocks ({len(inp.ours_deploy)} deployments); cheap {len(inp.cheap.dirs)} "
             f"blocks; heavy {len(inp.heavy.dirs)} blocks; split `admin_units.csv` {len(inp.units)} units.")]
    if inp.dropped:
        head.append("- Rows that are not administrative deployments and are not in the tables: " + "; ".join(f"{k} {v} row(s)" for k, v in inp.dropped.items()) + ".")
    skipped = [*inp.cheap.skipped, *inp.heavy.skipped]
    if skipped:
        head.append("- Skipped directories: " + ", ".join(skipped) + ".")
    miss = [f"{i + 1}. {s}" for i, s in enumerate(issues)]
    if frame.empty:
        out.write_text("\n".join([title, "", *head, "", "**No result of any administrative deployment.**", "", *miss, ""]) + "\n")
        logger.error("no administrative result")
        return 2
    if issues and not allow_incomplete:
        out.write_text("\n".join([title, "", f"**INCOMPLETE: {len(issues)} item(s) missing, no table produced** (add `--allow-incomplete` to produce the tables anyway).",
                                  "", *head, "", *miss, ""]) + "\n")
        for s in issues:
            logger.error("missing: %s", s)
        return 1
    ts = vo.target_set_check(inp.targets, [inp.cheap.sites, inp.heavy.sites]) if len(inp.targets) else \
        pd.DataFrame(columns=[*KEY, "same"])
    excluded = frozenset((str(a), int(c)) for a, c, s in zip(ts["dataset"], ts["deploy"], ts["same"], strict=True)
                         if not s)
    n_test: dict[tuple[str, str, int], float] = {}
    if not inp.cheap.deploy.empty and "n_test_t" in inp.cheap.deploy.columns:
        d = inp.cheap.deploy
        n_test = {(str(a), str(b), int(c)): float(n) for a, b, c, n in
                  zip(d["dataset"], d["scheme"], d["deploy"], d["n_test_t"], strict=True)}
    summ = {s: summarize(frame if s == "all" else drop_dryrun(frame), s, n_test, excluded) for s, _l in SETS}
    pd.concat(summ.values(), ignore_index=True).to_csv(out.with_suffix(".csv"), index=False, float_format="%.6g")
    units = {n: unit_table(frame, inp.units, n) for n in NETWORKS}
    for n, ut in units.items():
        ut.to_csv(out.with_name(f"{out.stem}_units_{n}.csv"), index=False, float_format="%.6g")
    cmp_path = ROOT / COMPARE_MD
    lines = [title, ""]
    if issues:
        lines += [f"**INCOMPLETE: {len(issues)} item(s) missing (tables produced with `--allow-incomplete`; the numbers below cover only the deployments present).**", "", *miss, ""]
    else:
        lines += ["Completeness: the expected deployments of the three networks (40, 44, 12), the three groups and all variants and methods are present; no failure records.", ""]
    lines += [*head,
              ("- Deployments excluded from the pairing (target set differs from the competitor runs, "
               f"`e11_vs_opponents.target_set_check`): {', '.join(f'{a} #{d}' for a, d in sorted(excluded)) or 'none'}."),
              ("- Convention: as the E12 main table, functions imported directly "
               "(`e11_vs_opponents.e11_frame`, `opponent_frame`, `summarize_method`, `e11_dev._nominal`, "
               "`uk_e7_report.t_interval`). Coverage = mean over deployments of the deployment-level "
               "pooled coverage, t-distribution 95% CI; nominal = mean ≥ 89% and CI upper end ≥ 90%; "
               "interval-score ratio = deployment by deployment, this method ÷ `gam_nt_global` (same "
               "predictor), t interval of the logs, then exponentiated (geometric mean); reading: upper "
               "end < 1 is significantly smaller, lower end > 1 is significantly larger. The idw and knn "
               "predictors of the cheap group are not in the tables; the rows of gp with its own center "
               "are listed once under each predictor."),
              f"- Full table: `{_rel(out.with_suffix('.csv'))}`; per unit: " + ", ".join(
                  f"`{_rel(out.with_name(f'{out.stem}_units_{n}.csv'))}`" for n in NETWORKS) + ".",
              (f"- Predictions against outcomes are not redone here: see `{COMPARE_MD}`, the output of `code/e13_admin_predict.py "
               f"compare --runs <ours> --cheap <cheap>` ({'exists' if cmp_path.is_file() else 'not yet generated'})."), ""]
    for s, label in SETS:
        lines += [f"## Reading ({label}; `plan/E13_design.md` 10.3, 18)", "",
                  "Each item is written as 'prior statement → actual → holds / fails', stating only numbers.", ""]
        lines += readings(summ[s])
    lines += ["## Key rows of the main table: all deployments", "",
              (f"Rows = our {', '.join(f'`{v}`' for v in OURS_KEY)} and the abs rows of the cheap and heavy "
               "groups; the rest (norm rows, other variants, reference rows) is in the csv."), ""]
    lines += _main_table(summ["all"], fresh=False)
    lines += ["## Key rows of the main table: without the 3 already run in the dry run", "",
              "Only the two affected networks are listed (AQS has no removed deployment; its numbers are as above).", ""]
    lines += _main_table(summ["fresh"], fresh=True)
    lines += ["## AQS by state (KRG predictor)", ""]
    lines += _aqs_lines(units["aqs_pm25"]) if "aqs_pm25" in units else ["No result.", ""]
    out.write_text("\n".join(lines) + "\n")
    logger.info("wrote %s (%d missing items)", out, len(issues))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        The exit code of write_report (0, 1 incomplete, 2 no result).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report", help="tables and readings of the administrative deployments")
    p.add_argument("--ours", type=Path, nargs="+", required=True)
    p.add_argument("--cheap", type=Path, nargs="+", required=True)
    p.add_argument("--heavy", type=Path, nargs="+", required=True)
    p.add_argument("--splits", type=Path, default=Path("splits/admin_20261111"))
    p.add_argument("--out", type=Path, default=Path("evidence/E13_admin_results.md"))
    p.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cmd = shlex.join(["code/e13_admin_report.py", *(argv if argv is not None else sys.argv[1:])])
    inp = load_inputs(args.ours, args.cheap, args.heavy, args.splits)
    return write_report(inp, args.out, cmd, args.allow_incomplete)


if __name__ == "__main__":
    sys.exit(main())
