"""E17 development stage, second version: the selection rule of plan/E17_design.md section 2.1, executed as written.

Reads the pulled development runs (code/e17_dev.py run: targets.csv, deploy.csv, failures.csv per block directory)
and the stored heavy-group outputs of E13-B, and writes the selection (M*, NONE or STOP) without any judgement of
its own. No experiment is run.

Inputs (one directory per block, or their parent; several paths allowed):
* --admin: the administrative deployments on the geometric pool (geo); --fam: the same deployments on the
  administrative pool (fam); --synth: the synthetic gaps (geo pool). Administrative rows are hold-out "cluster",
  deployment >= 1000 of aqi437 / aqs_pm25 / aurn_pm25 (e13_admin_report.admin_mask); synthetic rows are cluster and
  isolated, deployments 30-39 (aqi36, aqi437, aurn_pm25) and 10-19 (aqs_pm25). Other rows are counted and left out.
* --sw: the heavy group (code/e13_admin.py heavy); the opponent is sw_snap_global, score abs, own kriging centre
  (predictor gp), taken under the KRG base as e11_vs_opponents.opponent_frame repeats it.
* --admin-units: admin_units.csv (expected deployments and target counts).

Numbers (the functions of code/e13_admin_report.py, imported): per-deployment coverage and interval score by
e11_vs_opponents.e11_frame (e11_dev.per_deploy_metrics) and opponent_frame; coverage of a cell = mean of the
per-deployment pooled coverages with the t 95% interval (uk_e7_report.t_interval); share of deployments below 85%
(e11_dev.LOW_DEPLOY); paired per-deployment interval-score ratio candidate / SW (KRG) by
e11_vs_opponents.paired_ratio, summarised by e13_admin_report.geo_interval (geometric mean, t 95% interval of the
logs exponentiated); log mean = log of that geometric mean; deployments whose target set differs from the SW run
(e11_vs_opponents.target_set_check) are left out of the pairing and listed, as in E13-B. alpha = 0.1 is the level of
the driver's targets.csv.

Candidates (16, in the order of the rule): pool {fam, geo} x floor {f01, o25, o50, o75} x calibration {global,
match}; variant gam_t_<calibration>_<floor>. Administrative cells of a fam candidate come from --fam, of a geo
candidate from --admin; synthetic cells of both from --synth (same variant name). Qualified = (a) the 6
administrative cells (3 networks x KRG, LR) have mean coverage >= 90.0%; (b) the 16 synthetic cells >= 89.0%; (c)
log-mean ratio to SW (KRG) < 0 on AQS and the equal-weight mean of the 3 networks' log means < 0; and for the geo
candidates with a floor (o25, o50, o75) the two AQS cells >= 91.0%. M* = the first qualified candidate; none: STOP
if the lowest of the 6 administrative cells is < 89.0% for every candidate, otherwise NONE. Comparisons with a
threshold allow 1e-12 (as e11_dev._nominal); a missing number fails its condition.

Completeness (exit 1, nothing written, unless --allow-incomplete): the deployments of both pools equal those of
admin_units.csv (40, 44, 12) and have every candidate variant on both bases with n_targets sensors; every synthetic
cell has its 10 deployments with every candidate variant on both bases; SW has a finite positive interval score on
every administrative deployment; no failures.csv row. Missing report-only rows (S family, references) are listed,
not fatal. --test-rename OLD=NEW renames variants on reading (smoke tests only); with it or --allow-incomplete the
outputs say they cannot be used for the selection and may not be written under evidence/.

Outputs: --out (markdown), the same stem .csv (long table: entry x cell x metric) and .sha256 (sha256 of both, also
printed).

Run once the development runs are pulled (from the project root):
    .venv/bin/python -I code/e17_select.py

"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import shlex
import sys
import time
from collections.abc import Callable, Sequence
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
import e13_admin_report as e13r
import uk_e7_report as er

__all__ = [
    "CANDIDATES",
    "CandResult",
    "Candidate",
    "PoolData",
    "completeness",
    "evaluate",
    "load_pool",
    "main",
    "select",
    "write_outputs",
]

logger = logging.getLogger(__name__)

NAN = float("nan")
TOL = 1e-12
ALPHA = e11.ALPHA
BASES = e11.BASES
KRG = "krg"
AQS = "aqs_pm25"
NETS: tuple[str, ...] = tuple(e13r.READ_ORDER)  # aqi437, aqs_pm25, aurn_pm25
NET_EXPECTED = {k: v[1] for k, v in e13r.NETWORKS.items()}
SYNTH_DEPLOYS: dict[str, tuple[int, ...]] = {"aqi36": tuple(range(30, 40)), "aqi437": tuple(range(30, 40)),
                                             "aurn_pm25": tuple(range(30, 40)), "aqs_pm25": tuple(range(10, 20))}
SYNTH_SCHEMES = ("cluster", "isolated")
ADMIN_CELLS: tuple[tuple[str, str], ...] = tuple((n, b) for n in NETS for b in BASES)
SYNTH_CELLS: tuple[tuple[str, str, str], ...] = tuple((d, s, b) for d in SYNTH_DEPLOYS for s in SYNTH_SCHEMES
                                                      for b in BASES)
POOLS = ("fam", "geo")
FLOORS = ("f01", "o25", "o50", "o75")
CALS = ("global", "match")
S_FAMILY = tuple(f"gam_t_{c}_f{x}" for x in ("25", "50", "75") for c in CALS)
REFERENCES = ("loo_global_sc", "gam_nt_global", "gamma_global", "g")
REPORT_VARIANTS = (*S_FAMILY, *REFERENCES)
SW = e13r.SW_SNAP  # sw_snap_global
ADMIN_MIN, SYNTH_MIN, GEO_AQS_MIN, STOP_BELOW = 0.90, 0.89, 0.91, 0.89
COND_NAMES = {"a": "(a) 6 administrative cells ≥ 90.0%", "b": "(b) 16 synthetic cells ≥ 89.0%",
              "c": "(c) log interval-score ratio to SW: AQS < 0 and three networks equal weight < 0", "g": "geo extra: two AQS cells ≥ 91.0%"}
SYNTH_NAMES = {"aqi36": "AQI-36", "aqi437": "AQI-437", "aurn_pm25": "AURN", "aqs_pm25": "AQS"}


@dataclass(frozen=True)
class Candidate:
    """One candidate of plan/E17_design.md 2.1."""

    pool: str
    floor: str
    cal: str

    @property
    def variant(self) -> str:
        """Variant name in the driver's targets.csv."""
        return f"gam_t_{self.cal}_{self.floor}"

    @property
    def label(self) -> str:
        """pool-floor-calibration, as written in the rule."""
        return f"{self.pool}-{self.floor}-{self.cal}"

    @property
    def floored(self) -> bool:
        """Has a one-sided floor (o25, o50, o75); f01 is the unchanged method."""
        return self.floor != "f01"


CANDIDATES: tuple[Candidate, ...] = tuple(Candidate(p, f, c) for p in POOLS for f in FLOORS for c in CALS)
CAND_VARIANTS: tuple[str, ...] = tuple(dict.fromkeys(c.variant for c in CANDIDATES))


# ----------------------------------------------------------------------------- reading


@dataclass(frozen=True)
class PoolData:
    """Rows of one --admin / --fam / --synth input after filtering.

    Attributes:
        name: admin, fam or synth.
        dirs: Block directories read.
        targets: targets.csv rows kept.
        deploy: deploy.csv rows kept.
        failures: failures.csv rows kept.
        dropped: Rows of targets.csv left out (outside the deployments of this input).
    """

    name: str
    dirs: tuple[Path, ...]
    targets: pd.DataFrame
    deploy: pd.DataFrame
    failures: pd.DataFrame
    dropped: int = 0
    frame: pd.DataFrame = field(default_factory=pd.DataFrame)


def synth_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows of a synthetic development deployment (SYNTH_DEPLOYS x SYNTH_SCHEMES)."""
    if df.empty or not set(e13r.KEY) <= set(df.columns):
        return np.zeros(len(df), dtype=bool)
    ok = [str(d) in SYNTH_DEPLOYS and str(s) in SYNTH_SCHEMES and int(i) in SYNTH_DEPLOYS[str(d)]
          for d, s, i in zip(df["dataset"], df["scheme"], df["deploy"], strict=True)]
    return np.asarray(ok, dtype=bool)


def rename_variants(t: pd.DataFrame, rename: dict[str, str]) -> pd.DataFrame:
    """Variant names OLD -> NEW (test only).

    Raises:
        ValueError: If a NEW name is already present in the rows.
    """
    if not rename or t.empty:
        return t
    have = set(t["variant"].astype(str))
    clash = sorted(n for o, n in rename.items() if o in have and n in have)
    if clash:
        raise ValueError(f"--test-rename targets already present: {clash}")
    return t.assign(variant=t["variant"].astype(str).replace(rename))


def load_pool(name: str, paths: Sequence[Path], keep: Callable[[pd.DataFrame], np.ndarray],
              rename: dict[str, str] | None = None) -> PoolData:
    """Read run directories with e10_local.load_runs and keep the rows of this input.

    Args:
        name: admin, fam or synth.
        paths: Block directories or their parents.
        keep: Row mask of this input (e13_admin_report.admin_mask or synth_mask).
        rename: Test-only variant renaming.

    Returns:
        The rows kept with their per-deployment frame (vo.e11_frame over every variant present).
    """
    try:
        t, dep, fails, dirs = e10.load_runs([Path(p) for p in paths])
    except FileNotFoundError as exc:
        logger.warning("%s: %s", name, exc)
        t, dep = pd.DataFrame(columns=list(e11.TARGET_COLUMNS)), pd.DataFrame(columns=e13r.KEY)
        fails, dirs = pd.DataFrame(columns=[*e13r.KEY, "error"]), []
    kt = keep(t)
    dropped = int((~kt).sum())
    if dropped:
        logger.info("%s: %d targets.csv rows outside its deployments left out", name, dropped)
    t = rename_variants(t[kt].reset_index(drop=True), rename or {})
    dep = dep[keep(dep)].reset_index(drop=True)
    fails = fails[keep(fails)].reset_index(drop=True) if len(fails) else fails
    for df in (t, dep):
        if len(df):
            df["deploy"] = df["deploy"].astype(np.int64)
    frame = vo.e11_frame(t, sorted(set(t["variant"].astype(str)))) if len(t) else pd.DataFrame(columns=vo.COLUMNS)
    return PoolData(name, tuple(dirs), t, dep, fails, dropped, frame)


def sw_rows(heavy: er.GroupData) -> pd.DataFrame:
    """Per-deployment rows of sw_snap_global (abs, own centre) in the layout of vo.COLUMNS, both bases."""
    if heavy.metrics.empty:
        return pd.DataFrame(columns=vo.COLUMNS)
    f = vo.opponent_frame(heavy.metrics, "heavy")
    return f[(f["method"] == SW) & (f["score"] == "abs") & (f["predictor"] == vo.SNAP_PREDICTOR)]


# ----------------------------------------------------------------------------- completeness


def _combo_lines(pool: PoolData, deploys: dict[tuple[str, str], Sequence[int]], variants: Sequence[str],
                 n_targets: dict[tuple[str, int], int] | None) -> list[str]:
    """Per deployment: every variant x base present, each with the expected (or a common) sensor count."""
    t = pool.targets
    cnt = (t.groupby(["dataset", "scheme", "deploy", "variant", "base"])["sensor"].nunique()
           if len(t) else pd.Series(dtype=float))
    got = {(str(a), str(b), int(c), str(v), str(bb)): int(n) for (a, b, c, v, bb), n in cnt.items()}
    out: list[str] = []
    for (net, sch), deps in deploys.items():
        miss: dict[str, list[int]] = {}
        bad: list[str] = []
        for d in deps:
            ks = [(v, b) for v in variants for b in BASES]
            m = []
            for v in variants:
                lack = [b for b in BASES if (net, sch, d, v, b) not in got]
                m += [v] if len(lack) == len(BASES) else [f"{v} · {b}" for b in lack]
            if m:
                miss.setdefault(", ".join(m), []).append(d)
            ns = {got[(net, sch, d, v, b)] for v, b in ks if (net, sch, d, v, b) in got}
            want = n_targets.get((net, d)) if n_targets is not None else None
            if (want is not None and ns - {want}) or len(ns) > 1:
                bad.append(f"{d} (targets {sorted(ns)}" + (f", should be {want}" if want is not None else "") + ")")
        for m, ds in miss.items():
            out.append(f"`{pool.name}` · `{net}` · {sch} deployments {e12r._ranges(ds)}: missing {m} (a bare variant name means it is missing on both predictors)")
        if bad:
            out.append(f"`{pool.name}` · `{net}` · {sch} wrong numbers of targets: " + "; ".join(bad))
    return out


def completeness(admin: PoolData, fam: PoolData, synth: PoolData, sw: pd.DataFrame,
                 units: pd.DataFrame) -> tuple[list[str], list[str]]:
    """What is missing.

    Returns:
        (fatal lines, report-only lines).
    """
    fatal: list[str] = []
    note: list[str] = []
    if units.empty:
        fatal.append("no `admin_units.csv` (or no units of the three networks in it)")
    exp_admin: dict[tuple[str, str], list[int]] = {}
    n_t: dict[tuple[str, int], int] = {}
    for net in NETS:
        u = units[units["dataset"] == net] if len(units) else units
        if len(u) != NET_EXPECTED[net]:
            fatal.append(f"`{net}`: `admin_units.csv` has {len(u)} units, {NET_EXPECTED[net]} expected")
        exp_admin[(net, e13r.ADMIN_SCHEME)] = sorted(u["deploy"].astype(int)) if len(u) else []
        n_t.update({(net, int(d)): int(n) for d, n in zip(u.get("deploy", []), u.get("n_targets", []), strict=True)})
    for pool in (admin, fam):
        for (net, sch), want in exp_admin.items():
            have = set(pool.deploy.loc[pool.deploy["dataset"] == net, "deploy"].astype(int)) if len(pool.deploy) \
                else set()
            if set(want) - have:
                fatal.append(f"`{pool.name}` · `{net}`: {len(set(want) - have)} deployment(s) missing "
                             f"({e12r._ranges(sorted(set(want) - have))}), {len(want)} expected")
            if have - set(want):
                fatal.append(f"`{pool.name}` · `{net}`: deployments not in `admin_units.csv`: "
                             f"{e12r._ranges(sorted(have - set(want)))}")
        fatal += _combo_lines(pool, exp_admin, CAND_VARIANTS, n_t)
        note += _combo_lines(pool, exp_admin, REPORT_VARIANTS, n_t)
    exp_syn = {(d, s): list(SYNTH_DEPLOYS[d]) for d in SYNTH_DEPLOYS for s in SYNTH_SCHEMES}
    for (d, s), want in exp_syn.items():
        dep = synth.deploy
        have = set(dep.loc[(dep["dataset"] == d) & (dep["scheme"] == s), "deploy"].astype(int)) if len(dep) else set()
        if set(want) - have:
            fatal.append(f"`synth` · `{d}` · {s}: {len(set(want) - have)} deployment(s) missing "
                         f"({e12r._ranges(sorted(set(want) - have))}), 10 expected")
    fatal += _combo_lines(synth, exp_syn, CAND_VARIANTS, None)
    note += _combo_lines(synth, exp_syn, REPORT_VARIANTS, None)
    k = sw[sw["base"] == KRG] if len(sw) else sw
    for net in NETS:
        want = set(exp_admin[(net, e13r.ADMIN_SCHEME)])
        sub = k[k["dataset"] == net] if len(k) else k
        have = set(sub["deploy"].astype(int)) if len(sub) else set()
        if want - have:
            fatal.append(f"`sw` · `{net}`: `{SW}` (KRG) {len(want - have)} deployment(s) missing "
                         f"({e12r._ranges(sorted(want - have))})")
        isc = sub["is"].to_numpy(dtype=np.float64) if len(sub) else np.array([])
        badd = sorted(sub["deploy"].astype(int)[~(np.isfinite(isc) & (isc > 0))]) if len(sub) else []
        if badd:
            fatal.append(f"`sw` · `{net}`: interval score of `{SW}` is not a finite positive number, deployments {e12r._ranges(badd)}")
    for pool in (admin, fam, synth):
        for r in pool.failures.itertuples(index=False):
            fatal.append(f"`{pool.name}` failures.csv: `{r.dataset}` {r.scheme} No. {int(r.deploy)} "
                         f"({str(getattr(r, 'error', ''))[:80]})")
    return fatal, note


# ----------------------------------------------------------------------------- numbers


def cov_stats(rows: pd.DataFrame) -> dict[str, float]:
    """Mean of the per-deployment coverages with the t 95% interval, and the share below 85% (finite values)."""
    covs = rows["cov"].to_numpy(dtype=np.float64) if len(rows) else np.array([])
    fin = covs[np.isfinite(covs)]
    iv = er.t_interval(fin)
    return {"n_deploy": float(iv.n), "cov_mean": iv.mean, "cov_lo": iv.lo, "cov_hi": iv.hi,
            "below85": float(np.mean(fin < e11.LOW_DEPLOY)) if fin.size else NAN}


def ratio_stats(cand: pd.DataFrame, sw_krg: pd.DataFrame, excluded: frozenset[int]) -> dict[str, float]:
    """Paired per-deployment interval-score ratio cand / SW: log mean, geometric mean and t 95% interval.

    Args:
        cand: Per-deployment rows of the candidate (one network, KRG).
        sw_krg: Per-deployment rows of SW (same network, KRG).
        excluded: Deployments left out of the pairing (target sets differ).

    Returns:
        ratio_logmean, ratio_gm, ratio_lo, ratio_hi, ratio_n, ratio_excluded.
    """
    use = sw_krg[~sw_krg["deploy"].astype(int).isin(list(excluded))] if len(sw_krg) else sw_krg
    n_ex = len(set(sw_krg["deploy"].astype(int)) & set(excluded) & set(cand["deploy"].astype(int))) \
        if len(sw_krg) and len(cand) else 0
    gi = e13r.geo_interval(vo.paired_ratio(cand, use, "is")) if len(use) and len(cand) else er.t_interval([])
    logm = math.log(gi.mean) if math.isfinite(gi.mean) and gi.mean > 0 else NAN
    return {"ratio_logmean": logm, "ratio_gm": gi.mean, "ratio_lo": gi.lo, "ratio_hi": gi.hi,
            "ratio_n": float(gi.n), "ratio_excluded": float(n_ex)}


def _rows(frame: pd.DataFrame, dataset: str, scheme: str, base: str, variant: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    return vo.rows_of(frame[(frame["dataset"] == dataset) & (frame["scheme"] == scheme) & (frame["base"] == base)],
                      vo.Method("e11", variant, "abs", base))


@dataclass(frozen=True)
class Inputs:
    """Everything the selection reads."""

    admin: PoolData
    fam: PoolData
    synth: PoolData
    sw: pd.DataFrame
    units: pd.DataFrame
    excluded: dict[str, frozenset[tuple[str, int]]]
    heavy_dirs: tuple[Path, ...] = ()

    def admin_pool(self, pool: str) -> PoolData:
        """The administrative input of a pool rule (fam -> --fam, geo -> --admin)."""
        return self.fam if pool == "fam" else self.admin


def admin_numbers(inp: Inputs, pool: str, variant: str) -> tuple[dict[tuple[str, str], dict[str, float]],
                                                                  dict[str, dict[str, float]], float]:
    """Coverage of the 6 administrative cells, ratio to SW per network (KRG) and the equal-weight log mean."""
    p = inp.admin_pool(pool)
    cells = {(n, b): cov_stats(_rows(p.frame, n, e13r.ADMIN_SCHEME, b, variant)) for n, b in ADMIN_CELLS}
    swk = inp.sw[inp.sw["base"] == KRG] if len(inp.sw) else inp.sw
    ex = inp.excluded.get(p.name, frozenset())
    ratio = {n: ratio_stats(_rows(p.frame, n, e13r.ADMIN_SCHEME, KRG, variant),
                            swk[swk["dataset"] == n] if len(swk) else swk,
                            frozenset(d for nn, d in ex if nn == n)) for n in NETS}
    logs = [ratio[n]["ratio_logmean"] for n in NETS]
    eq = float(np.mean(logs)) if all(math.isfinite(v) for v in logs) else NAN
    return cells, ratio, eq


def synth_numbers(inp: Inputs, variant: str) -> dict[tuple[str, str, str], dict[str, float]]:
    """Coverage of the 16 synthetic cells (geo pool)."""
    return {(d, s, b): cov_stats(_rows(inp.synth.frame, d, s, b, variant)) for d, s, b in SYNTH_CELLS}


def _ge(v: float, thr: float) -> bool:
    return math.isfinite(v) and v >= thr - TOL


def _pct(v: float, nd: int = 1) -> str:
    return "—" if not math.isfinite(v) else f"{100 * v:.{nd}f}"


def _r(v: float) -> str:
    return "—" if not math.isfinite(v) else f"{v:.3f}"


def _admin_name(c: tuple[str, str]) -> str:
    return f"{e13r.NETWORKS[c[0]][2].split(' ')[0]} · {c[1].upper()}"


def _synth_name(c: tuple[str, str, str]) -> str:
    return f"{SYNTH_NAMES[c[0]]} {'cluster' if c[1] == 'cluster' else 'isolated'} · {c[2].upper()}"


@dataclass(frozen=True)
class CandResult:
    """The numbers and the conditions of one candidate."""

    order: int
    cand: Candidate
    admin: dict[tuple[str, str], dict[str, float]]
    synth: dict[tuple[str, str, str], dict[str, float]]
    ratio: dict[str, dict[str, float]]
    ratio_eq: float
    conds: dict[str, bool | None]
    details: dict[str, str]

    @property
    def qualified(self) -> bool:
        """Every condition that applies holds."""
        return all(v is not False for v in self.conds.values())

    @property
    def min_admin(self) -> float:
        """Lowest mean coverage of the 6 administrative cells (NaN if any is missing)."""
        v = [self.admin[c]["cov_mean"] for c in ADMIN_CELLS]
        return min(v) if all(math.isfinite(x) for x in v) else NAN

    def failed(self) -> list[str]:
        """The conditions that fail, with their numbers."""
        return [f"{COND_NAMES[k]} ({self.details[k]})" for k, v in self.conds.items() if v is False]


def _lowest(stats: dict, name: Callable[[object], str]) -> str:
    fin = [(s["cov_mean"], c) for c, s in stats.items() if math.isfinite(s["cov_mean"])]
    miss = len(stats) - len(fin)
    if not fin:
        return "no data"
    v, c = min(fin, key=lambda x: x[0])
    return f"lowest {_pct(v)}% ({name(c)})" + (f", {miss} cell(s) without data" if miss else "")


def evaluate(order: int, cand: Candidate, inp: Inputs) -> CandResult:
    """Numbers and conditions (a), (b), (c) and the geo extra condition of one candidate."""
    admin, ratio, eq = admin_numbers(inp, cand.pool, cand.variant)
    synth = synth_numbers(inp, cand.variant)
    aqs = ratio[AQS]["ratio_logmean"]
    conds: dict[str, bool | None] = {
        "a": all(_ge(admin[c]["cov_mean"], ADMIN_MIN) for c in ADMIN_CELLS),
        "b": all(_ge(synth[c]["cov_mean"], SYNTH_MIN) for c in SYNTH_CELLS),
        "c": bool(math.isfinite(aqs) and aqs < 0 and math.isfinite(eq) and eq < 0),
        "g": (all(_ge(admin[(AQS, b)]["cov_mean"], GEO_AQS_MIN) for b in BASES)
              if cand.pool == "geo" and cand.floored else None),
    }
    details = {"a": _lowest(admin, _admin_name), "b": _lowest(synth, _synth_name),
               "c": f"AQS geometric-mean ratio {_r(ratio[AQS]['ratio_gm'])} (log {_r(aqs)}), three networks, equal "
                    f"weight {_r(math.exp(eq)) if math.isfinite(eq) else '—'} (log {_r(eq)})",
               "g": ", ".join(f"AQS · {b.upper()} {_pct(admin[(AQS, b)]['cov_mean'])}%" for b in BASES)}
    return CandResult(order, cand, admin, synth, ratio, eq, conds, details)


@dataclass(frozen=True)
class Selection:
    """The outcome: kind M*, NONE or STOP, the chosen result and the lines that explain it."""

    kind: str
    chosen: CandResult | None
    lines: tuple[str, ...]


def select(results: Sequence[CandResult]) -> Selection:
    """First qualified candidate in order; otherwise STOP (every lowest administrative cell < 89.0%) or NONE.

    Args:
        results: CandResult of the 16 candidates in the order of the rule.

    Returns:
        The selection with one line per candidate looked at.
    """
    lines: list[str] = []
    for r in results:
        if r.qualified:
            return Selection("M*", r, tuple(lines))
        lines.append(f"{r.order}. `{r.cand.label}` (`{r.cand.variant}`) not qualified: " + "; ".join(r.failed()))
    mins = [r.min_admin for r in results]
    if mins and all(math.isfinite(v) and v < STOP_BELOW for v in mins):
        return Selection("STOP", None, tuple(lines))
    return Selection("NONE", None, tuple(lines))


# ----------------------------------------------------------------------------- outputs

LONG_COLUMNS = ["entry", "kind", "pool", "variant", "source", "dataset", "scheme", "base", "metric", "value"]


def _long(entry: str, kind: str, pool: str, variant: str, source: str, cell: tuple[str, str, str],
          stats: dict[str, float]) -> list[dict[str, object]]:
    return [{"entry": entry, "kind": kind, "pool": pool, "variant": variant, "source": source, "dataset": cell[0],
             "scheme": cell[1], "base": cell[2], "metric": k, "value": v} for k, v in stats.items()]


def _entry_rows(entry: str, kind: str, pool: str, variant: str, inp: Inputs, with_synth: bool) -> list[dict]:
    admin, ratio, eq = admin_numbers(inp, pool, variant)
    src = inp.admin_pool(pool).name
    rows: list[dict[str, object]] = []
    for (n, b), s in admin.items():
        rows += _long(entry, kind, pool, variant, src, (n, e13r.ADMIN_SCHEME, b), s)
    for n, s in ratio.items():
        rows += _long(entry, kind, pool, variant, f"{src} ÷ sw", (n, e13r.ADMIN_SCHEME, KRG), s)
    rows += _long(entry, kind, pool, variant, f"{src} ÷ sw", ("", "", KRG),
                  {"ratio_eq_logmean": eq, "ratio_eq_gm": math.exp(eq) if math.isfinite(eq) else NAN})
    if with_synth:
        for c, s in synth_numbers(inp, variant).items():
            rows += _long(entry, kind, pool, variant, "synth", c, s)
    return rows


def long_table(results: Sequence[CandResult], sel: Selection, inp: Inputs) -> pd.DataFrame:
    """Candidates, report-only rows, SW and the selection as one long table (LONG_COLUMNS)."""
    rows: list[dict[str, object]] = []
    for r in results:
        c = r.cand
        rows += _entry_rows(c.label, "candidate", c.pool, c.variant, inp, True)
        rows += _long(c.label, "candidate", c.pool, c.variant, "rule", ("", "", ""), {
            "order": r.order, "min_admin_cov": r.min_admin, "qualified": int(r.qualified),
            **{f"cond_{k}": (NAN if v is None else int(v)) for k, v in r.conds.items()}})
    for v in REPORT_VARIANTS:
        for pool in ("geo", "fam"):
            rows += _entry_rows(f"{pool}:{v}", "report", pool, v, inp, pool == "geo")
    for b in BASES:
        for n in NETS:
            sub = inp.sw[(inp.sw["dataset"] == n) & (inp.sw["base"] == b)] if len(inp.sw) else inp.sw
            rows += _long(SW, "sw", "", SW, "heavy", (n, e13r.ADMIN_SCHEME, b), cov_stats(sub))
    rows += _long("selection", "selection", "", "", "rule", ("", "", ""),
                  {"kind": sel.kind, "chosen": sel.chosen.cand.label if sel.chosen else "",
                   "chosen_variant": sel.chosen.cand.variant if sel.chosen else ""})
    return pd.DataFrame(rows, columns=LONG_COLUMNS)


def _cov_ci(s: dict[str, float]) -> str:
    if not math.isfinite(s["cov_mean"]):
        return "—"
    ci = f" [{_pct(s['cov_lo'])}, {_pct(s['cov_hi'])}]" if math.isfinite(s["cov_lo"]) else ""
    return f"{_pct(s['cov_mean'])}{ci} ({int(s['n_deploy'])})"


def _ratio_ci(s: dict[str, float]) -> str:
    if not math.isfinite(s["ratio_gm"]):
        return "—"
    ci = f" [{_r(s['ratio_lo'])}, {_r(s['ratio_hi'])}]" if math.isfinite(s["ratio_lo"]) else ""
    ex = f", excluded {int(s['ratio_excluded'])}" if s["ratio_excluded"] else ""
    return f"{_r(s['ratio_gm'])}{ci} ({int(s['ratio_n'])}{ex})"


def _yn(v: bool | None) -> str:
    return "not applicable" if v is None else ("pass" if v else "**fail**")


def _table(head: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(x) for x in r) + " |" for r in rows), ""]


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _report_sections(inp: Inputs) -> list[str]:
    """Report-only rows: S family and references on both administrative pools, their synthetic cells, SW."""
    lines = ["## Report only, no selection", "", ("S family (`_f25/_f50/_f75`) and four reference rows; the "
             "administrative cells are split into the geo pool (`--admin`) and "
             "the fam pool (`--fam`); ratio = this row ÷ SW (KRG), geometric "
             "mean [95% CI] (pairs)."), ""]
    head = ["row", "pool", *(_admin_name(c) for c in ADMIN_CELLS), "AQS vs SW", "three networks equal weight vs SW"]
    rows = []
    for v in REPORT_VARIANTS:
        for pool in ("geo", "fam"):
            admin, ratio, eq = admin_numbers(inp, pool, v)
            rows.append([f"`{v}`", pool, *(_cov_ci(admin[c]) for c in ADMIN_CELLS), _ratio_ci(ratio[AQS]),
                         _r(math.exp(eq)) if math.isfinite(eq) else "—"])
    lines += _table(head, rows)
    lines += ["Share of deployments with coverage below 85% (%):", ""]
    rows = []
    for v in REPORT_VARIANTS:
        for pool in ("geo", "fam"):
            admin, _r2, _e = admin_numbers(inp, pool, v)
            rows.append([f"`{v}`", pool, *(_pct(admin[c]["below85"]) for c in ADMIN_CELLS)])
    lines += _table(["row", "pool", *(_admin_name(c) for c in ADMIN_CELLS)], rows)
    lines += ["Synthetic cells (geo pool), mean coverage %:", ""]
    syn = {v: synth_numbers(inp, v) for v in REPORT_VARIANTS}
    lines += _table(["cell", *(f"`{v}`" for v in REPORT_VARIANTS)],
                    [[_synth_name(c), *(_pct(syn[v][c]["cov_mean"]) for v in REPORT_VARIANTS)] for c in SYNTH_CELLS])
    lines += [f"SW (`{SW}`, abs, its own kriging center gp; the same numbers under both predictors) in the 6 administrative cells:", ""]
    rows = []
    for c in ADMIN_CELLS:
        sub = inp.sw[(inp.sw["dataset"] == c[0]) & (inp.sw["base"] == c[1])] if len(inp.sw) else inp.sw
        s = cov_stats(sub)
        rows.append([_admin_name(c), _cov_ci(s), _pct(s["below85"])])
    lines += _table(["cell", "mean coverage % [95% CI] (deployments)", "deployments < 85% %"], rows)
    return lines


def write_outputs(inp: Inputs, results: Sequence[CandResult], sel: Selection, fatal: Sequence[str],
                  note: Sequence[str], out: Path, command: str, units_path: Path, test_rename: dict[str, str]) -> None:
    """Write the markdown, the long csv and the .sha256 file; print the two sha256.

    Args:
        inp: The inputs.
        results: The 16 candidates in order.
        sel: The selection.
        fatal: Missing items that block the selection (only non-empty with --allow-incomplete).
        note: Missing report-only rows.
        out: Markdown path (csv and .sha256 beside it, same stem).
        command: Command line.
        units_path: admin_units.csv read.
        test_rename: Test-only renaming used (empty in a real run).
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    unusable = bool(fatal) or bool(test_rename)
    lines = ["# E17 development stage, second version: selection result (generated by `code/e17_select.py`, following subsection 2.1 of `plan/E17_design.md`)", ""]
    if fatal:
        lines += [f"**INCOMPLETE, not to be used for selection: {len(fatal)} items missing (dry-run output of `--allow-incomplete`; the numbers below cover only the deployments present).**", ""]
    if test_rename:
        lines += ["**Uses test-only renaming parameters (" + ", ".join(f"`{a}` → `{b}`" for a, b in test_rename.items())
                  + "), not to be used for selection.**", ""]
    lines += [f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; command: `{command}`.", ""]
    lines += ["## Inputs", ""]
    for p in (inp.admin, inp.fam, inp.synth):
        lines.append(f"- `{p.name}`: {len(p.dirs)} block directories (each with deploy.csv), {len(p.deploy)} deployments, {len(p.targets)} "
                     f"rows of targets.csv; rows not belonging to this input and not in the tables: {p.dropped}. Directories: "
                     + (", ".join(sorted({f'`{_rel(d.parent)}`' for d in p.dirs})) or "none"))
    lines.append(f"- `sw`: {len(inp.heavy_dirs)} block directories; deployment rows of `{SW}` (KRG) "
                 f"{int((inp.sw['base'] == KRG).sum()) if len(inp.sw) else 0}.")
    lines.append(f"- `admin_units.csv`: `{_rel(units_path)}`, {len(inp.units)} units, sha256 "
                 f"`{_sha(units_path) if units_path.is_file() else 'no file'}`.")
    lines += ["", "## Completeness", ""]
    lines += [f"{i + 1}. {s}" for i, s in enumerate(fatal)] if fatal else \
        [("Complete: the administrative deployments of both pools match "
         "`admin_units.csv` one to one (AQI-437 40, AQS 44, AURN 12, 96 in "
         "all), the 8 candidate variants × both predictors are all present with "
         "numbers of targets matching the unit table; 10 deployments in each of "
         "the 16 synthetic cells; SW is present on the 96 administrative "
         "deployments; no failure records.")]
    lines += ["", "Missing rows that are only reported (they do not affect the selection): " + ("; ".join(note) if note else "none") + "."]
    exc = [f"{k}: {', '.join(f'{a} #{d}' for a, d in sorted(v))}" for k, v in inp.excluded.items() if v]
    lines += ["", "Deployments excluded from the pairing (target set differs from the SW run, `e11_vs_opponents.target_set_check`): "
              + ("; ".join(exc) if exc else "none") + ".", ""]
    lines += [("Convention: coverage = mean over deployments of the deployment-level pooled coverage (`e11_dev.per_deploy_metrics`), t 95% CI; interval-score ratio = deployment by "
               f"deployment, candidate ÷ `{SW}` (KRG predictor, SW with its own center), mean of the logs, geometric mean and t interval exponentiated (`e13_admin_report.geo_interval`); "
               f"three networks, equal weight = arithmetic mean of the mean logs of the three networks; α = {ALPHA}. Threshold comparisons allow 1e-12."), ""]
    lines += ["## 16 candidates (in the order of selection)", ""]
    head = ["order", "candidate", "variant", "administrative cells from", "6 administrative cells, lowest %", "16 synthetic cells, lowest %", "vs SW: AQI-437", "AQS",
            "AURN", "three networks, equal weight", "(a)", "(b)", "(c)", "geo extra", "qualified"]
    rows = []
    for r in results:
        mins = min((s["cov_mean"] for s in r.synth.values()), default=NAN)
        rows.append([r.order, f"`{r.cand.label}`", f"`{r.cand.variant}`", inp.admin_pool(r.cand.pool).name,
                     _pct(r.min_admin), _pct(mins), *(_ratio_ci(r.ratio[n]) for n in NETS),
                     _r(math.exp(r.ratio_eq)) if math.isfinite(r.ratio_eq) else "—",
                     *(_yn(r.conds[k]) for k in ("a", "b", "c", "g")), "**yes**" if r.qualified else "no"])
    lines += _table(head, rows)
    lines += ["Administrative cells, mean coverage % [95% CI] (deployments):", ""]
    lines += _table(["candidate", *(_admin_name(c) for c in ADMIN_CELLS)],
                    [[f"`{r.cand.label}`", *(_cov_ci(r.admin[c]) for c in ADMIN_CELLS)] for r in results])
    lines += ["Share of deployments with coverage below 85% in the administrative cells %:", ""]
    lines += _table(["candidate", *(_admin_name(c) for c in ADMIN_CELLS)],
                    [[f"`{r.cand.label}`", *(_pct(r.admin[c]["below85"]) for c in ADMIN_CELLS)] for r in results])
    geo = [r for r in results if r.cand.pool == "geo"]
    lines += ["Synthetic cells, mean coverage % (geo pool; fam candidates take the column with the same lower limit and the same calibration):", ""]
    lines += _table(["cell", *(f"`{r.cand.variant}`" for r in geo)],
                    [[_synth_name(c), *(_pct(r.synth[c]["cov_mean"]) for r in geo)] for c in SYNTH_CELLS])
    lines += ["## Conclusion", ""]
    pre = "(incomplete or test renaming used; this conclusion is not to be used for selection) " if unusable else ""
    if sel.kind == "M*" and sel.chosen is not None:
        c = sel.chosen.cand
        lines += [(f"**{pre}M* = `{c.label}`** (variant `{c.variant}`, administrative cells from "
                   f"`{inp.admin_pool(c.pool).name}`, candidate no. {sel.chosen.order})."), ""]
        lines += [f"The {len(sel.lines)} candidate(s) ranked before it that are not qualified:" if sel.lines else "It is the first candidate.", "", *sel.lines]
    elif sel.kind == "STOP":
        lines += [(f"**{pre}STOP**: none of the 16 candidates is qualified, and for every candidate the lowest "
                   "mean coverage over the 6 administrative cells is < 89.0% (subsection 2.1, item 3)."), "", *sel.lines]
    else:
        lines += [f"**{pre}NONE**: none of the 16 candidates is qualified (subsection 2.1, item 3).", "", *sel.lines]
    lines += ["", *_report_sections(inp)]
    csv_path, sha_path = out.with_suffix(".csv"), out.with_suffix(".sha256")
    lines += [f"The sha256 of the two output files (this file and `{csv_path.name}`) are in `{sha_path.name}`, which has the same stem.", ""]
    out.write_text("\n".join(lines) + "\n")
    long_table(results, sel, inp).to_csv(csv_path, index=False, float_format="%.6g")
    text = "".join(f"{_sha(p)}  {p.name}\n" for p in (out, csv_path))
    sha_path.write_text(text)
    sys.stdout.write(text)


# ----------------------------------------------------------------------------- main


def read_units(path: Path) -> pd.DataFrame:
    """admin_units.csv rows of the three networks (unit_id as text; empty frame when the file is missing)."""
    if not Path(path).is_file():
        logger.warning("no %s", path)
        return pd.DataFrame(columns=e13r.UNIT_COLUMNS)
    u = pd.read_csv(path, dtype={"unit_id": str})
    u["deploy"] = u["deploy"].astype(np.int64)
    return u[u["dataset"].isin(list(NETS))].reset_index(drop=True)


def load_inputs(admin: Sequence[Path], fam: Sequence[Path], synth: Sequence[Path], sw: Sequence[Path],
                units_path: Path, rename: dict[str, str]) -> Inputs:
    """Read the three pools, the SW rows and admin_units.csv."""
    a = load_pool("admin", admin, e13r.admin_mask, rename)
    f = load_pool("fam", fam, e13r.admin_mask, rename)
    s = load_pool("synth", synth, synth_mask, rename)
    dropped: dict[str, int] = {}
    heavy = e13r._group("heavy", [Path(p) for p in sw], dropped)
    excluded: dict[str, frozenset[tuple[str, int]]] = {}
    for p in (a, f):
        ts = vo.target_set_check(p.targets, [heavy.sites]) if len(p.targets) else pd.DataFrame()
        excluded[p.name] = frozenset((str(x), int(d)) for x, d, ok in zip(ts.get("dataset", []), ts.get("deploy", []),
                                                                           ts.get("same", []), strict=True) if not ok)
    return Inputs(a, f, s, sw_rows(heavy), read_units(units_path), excluded, tuple(heavy.dirs))


def _parse_rename(items: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for it in items:
        old, sep, new = it.partition("=")
        if not sep or not old or not new:
            raise ValueError(f"--test-rename expects OLD=NEW, got {it!r}")
        out[old] = new
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 1 incomplete (nothing written); 2 bad arguments.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--admin", type=Path, nargs="+", default=[Path("runs/e17_dev/admin")])
    ap.add_argument("--fam", type=Path, nargs="+", default=[Path("runs/e17_dev/fam")])
    ap.add_argument("--synth", type=Path, nargs="+", default=[Path("runs/e17_dev/synth")])
    ap.add_argument("--sw", type=Path, nargs="+", default=[Path("runs/e13_admin/heavy")])
    ap.add_argument("--admin-units", type=Path, default=Path("splits/admin_20261111/admin_units.csv"))
    ap.add_argument("--out", type=Path, default=Path("evidence/E17_dev_selection.md"))
    ap.add_argument("--allow-incomplete", action="store_true", help="dry-run check only; output marked unusable")
    ap.add_argument("--test-rename", action="append", default=[], metavar="OLD=NEW",
                    help="rename variants on reading (smoke tests only; output marked unusable)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/e17_select.py", *(argv if argv is not None else sys.argv[1:])])
    try:
        rename = _parse_rename(args.test_rename)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    evidence = (ROOT / "evidence").resolve()
    if (args.allow_incomplete or rename) and args.out.resolve().is_relative_to(evidence):
        logger.error("--allow-incomplete / --test-rename outputs may not be written under %s", evidence)
        return 2
    try:
        inp = load_inputs(args.admin, args.fam, args.synth, args.sw, args.admin_units, rename)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    fatal, note = completeness(inp.admin, inp.fam, inp.synth, inp.sw, inp.units)
    if fatal and not args.allow_incomplete:
        for s in fatal:
            logger.error("missing: %s", s)
        logger.error("incomplete (%d items): nothing written, no selection", len(fatal))
        return 1
    results = [evaluate(i + 1, c, inp) for i, c in enumerate(CANDIDATES)]
    sel = select(results)
    write_outputs(inp, results, sel, fatal, note, args.out, command, args.admin_units, rename)
    logger.info("selection %s%s -> %s", sel.kind, f" {sel.chosen.cand.label}" if sel.chosen else "", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
