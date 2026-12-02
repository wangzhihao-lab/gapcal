"""E19: reading-weighted (pooled) coverage on the six administrative hold-outs. Post-hoc; read only, no experiment.

tab_admin.tex reports the mean over deployments of the per-deployment coverage (every state, city or region weighs
the same). This script pools every (location, test time) pair of all held-out administrative units of a dataset
instead, for the same methods and the same stored outputs. It was added after the confirmation data were read.

Rows: the 14 rows of tab_admin.tex (paper_tables_v3.ADMIN_ROWS, imported) plus GapCal-RW (gam_t_global_f01_gw,
group e17fam, before GapCal) and the kriging interval (naive_snap, predictor gp, score abs, after DM-Mask); both
taken from paper_tables_v3.ADMIN_EXTRA. Blocks: paper_tables_v3.BLOCKS (administrative split: scheme cluster,
deployment >= 1000). Directories: 2023 as the defaults of paper_tables_v3 (runs/e17_dev/fam, runs/e13_admin/{ours,
cheap,heavy}); confirmation years runs/e17_conf/<y2024|y2022|aurn2024>/<group>.

Per deployment of a method: n = valid pairs, cov, inf = share of unbounded pairs, n_b = n (1 - inf) bounded pairs,
is = mean interval score over the bounded pairs. targets.csv groups (e17fam, ours): the sensor rows with n_pairs > 0
summed to the deployment (cov weighted by n_pairs over all sensors; is weighted by n_pairs over the sensors with a
finite width; inf = pair share of the sensors with an infinite width). metrics.csv groups (cheap, heavy):
n_test_pairs, cov, is_finite (mean over the bounded pairs), share_pairs_inf as written. A predictor-free method
(predictor gp, own kriging centre) has the same numbers under both bases.

Per (block, base, method): cov_mean = mean of the per-deployment cov (equals the Cov. column of tab_admin*.tex),
cov_pooled = sum n cov / sum n, unb_pooled = sum n inf / sum n, is_pooled = sum n_b is / sum n_b (the paper's rule:
the interval score is averaged over bounded pairs only; a deployment with n_b = 0 contributes 0). The interval-score
ratio of a method is not comparable when its unb_pooled exceeds e11_vs_opponents.INF_SHARE_MAX (5%). Bootstrap over
deployments: B draws of the deployments of GapCal, one set per (block, base) shared by all methods (paired), seed
zlib.crc32("<block name>|<base>") % 2**32; 95% percentile intervals of cov_pooled, of cov_pooled - GapCal's
(percentage points) and of is_pooled / GapCal's (numerator and denominator recomputed on the drawn deployments; the
5% rule is not re-applied per resample). A method whose deployment set differs from GapCal's is "incomplete" and
gets no numbers (its missing deployments are listed).

Duplicates: every block directory <dataset>_* under a group directory is read; a key (dataset, deploy, base,
variant, sensor) or (dataset, deploy, predictor, method, score) found twice must carry identical rows (one is kept,
the count is reported), otherwise DuplicateMismatch stops the script.

Outputs: evidence/E19_weighted_coverage.md and .csv (long), paper/tables/v3/tab_weighted.tex (KRG) and
tab_weighted_lr.tex (LR). Checks written into the md: cov_mean against the Cov. column of tab_admin*.tex (rounded to
0.1) and against cells_admin.csv (full precision).

Run (from the project root):
    .venv/bin/python -I code/e19_weighted_coverage.py

"""

from __future__ import annotations

import argparse
import logging
import re
import shlex
import sys
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import paper_tables_v3 as v3
from e11_vs_opponents import INF_SHARE_MAX

__all__ = [
    "ROWS",
    "BlockResult",
    "DuplicateMismatch",
    "aggregate_metrics",
    "aggregate_targets",
    "analyse",
    "boot_weights",
    "bounded",
    "comparable",
    "dedup",
    "main",
    "pooled_point",
    "render_weighted",
    "seed_of",
    "tab_rows",
    "weighted_rows",
]

logger = logging.getLogger(__name__)

NAN = float("nan")
B_DEFAULT = 10000
TARGET_GROUPS = v3.cr.OURS_FORMAT  # targets.csv drivers
ADMIN_SCHEME = v3.cr.ADMIN_SCHEME
ADMIN_BASE = v3.cr.ADMIN_BASE
BASES = tuple(v3.cr.BASES)
MINUS, PLUS, CIRC = r"$^{-}$", r"$^{+}$", r"$^{\circ}$"
DEV_ROOTS = {"e17fam": "runs/e17_dev/fam", "ours": "runs/e13_admin/ours", "cheap": "runs/e13_admin/cheap",
             "heavy": "runs/e13_admin/heavy"}
CONF_RUNS = "runs/e17_conf"
T_KEY = ["dataset", "deploy", "base", "variant", "sensor"]
M_KEY = ["dataset", "deploy", "predictor", "method", "score"]
T_COLS = [*T_KEY, "scheme", "cov", "width", "is", "n_pairs"]
M_COLS = [*M_KEY, "scheme", "n_test_pairs", "cov", "share_pairs_inf", "is_finite"]


class DuplicateMismatch(RuntimeError):
    """The same key appears twice in the run directories with different values."""


def weighted_rows() -> tuple[v3.AdminRow, ...]:
    """The 16 rows: ADMIN_ROWS with the kriging interval after DM-Mask and GapCal-RW before GapCal.

    Returns:
        The rows in table order.

    Raises:
        KeyError: If an expected row is missing from paper_tables_v3.
    """
    extra = {r.key: r for r in v3.ADMIN_EXTRA}
    krig = replace(extra["naive_snap"], label="Kriging interval", in_table=True)
    rw = replace(extra["fam_f01_gw"], label=r"\GapCal{}-RW", in_table=True)
    out: list[v3.AdminRow] = []
    for r in v3.ADMIN_ROWS:
        if r.key == "gapcal":
            out.append(replace(rw, cls=r.cls))
        out.append(r)
        if r.key == "cpmda":
            out.append(replace(krig, cls=r.cls))
    if len(out) != len(v3.ADMIN_ROWS) + 2:
        raise KeyError("paper_tables_v3.ADMIN_ROWS lacks the cpmda or gapcal row")
    return tuple(out)


ROWS = weighted_rows()


def seed_of(label: str, base: str) -> int:
    """Bootstrap seed of one (block, base): crc32 of "<label>|<base>" (never Python hash())."""
    return zlib.crc32(f"{label}|{base}".encode()) % 2**32


# ----------------------------------------------------------------------------- reading


def dedup(df: pd.DataFrame, key: Sequence[str], what: str) -> tuple[pd.DataFrame, int]:
    """Drop rows whose key was already read, after checking that the repeated rows are identical.

    Args:
        df: Rows read from several directories (a _dir column, ignored in the comparison, names the source).
        key: Columns identifying one row.
        what: Description for the error.

    Returns:
        (rows with one copy per key, number of identical repeats dropped).

    Raises:
        DuplicateMismatch: A key repeats with different values.
    """
    dup = df.duplicated(list(key), keep=False)
    if not dup.any():
        return df, 0
    vals = [c for c in df.columns if c != "_dir"]
    d = df[dup]
    distinct = d.drop_duplicates(vals)
    bad = distinct[distinct.duplicated(list(key), keep=False)]
    if len(bad):
        k = bad.iloc[0][list(key)].tolist()
        dirs = sorted(set(d[(d[list(key)] == bad.iloc[0][list(key)]).all(axis=1)]["_dir"]))
        raise DuplicateMismatch(f"{what}: key {k} differs between {dirs}")
    out = df.drop_duplicates(list(key))
    return out, len(df) - len(out)


def _block_dirs(root: Path, dataset: str) -> list[Path]:
    return sorted(p for p in root.glob(f"{dataset}_*") if p.is_dir())


def _read(root: Path, dataset: str, name: str, cols: Sequence[str]) -> tuple[pd.DataFrame, int]:
    """Administrative rows of every <name> under the block directories of root; (rows, files read)."""
    parts: list[pd.DataFrame] = []
    n = 0
    for d in _block_dirs(root, dataset):
        p = d / name
        if not p.is_file():
            continue
        n += 1
        f = pd.read_csv(p, usecols=list(cols))
        f = f[(f["dataset"].astype(str) == dataset) & (f["scheme"].astype(str) == ADMIN_SCHEME)
              & (f["deploy"].astype(np.int64) >= ADMIN_BASE)]
        if len(f):
            parts.append(f.assign(_dir=d.name))
    if not parts:
        return pd.DataFrame(columns=[*cols, "_dir"]), n
    out = pd.concat(parts, ignore_index=True)
    out["deploy"] = out["deploy"].astype(np.int64)
    return out, n


@dataclass
class GroupData:
    """Rows of one group in one block, with the read summary."""

    group: str
    root: Path
    rows: pd.DataFrame
    files: int
    repeats: int


def read_group(group: str, root: Path, dataset: str) -> GroupData:
    """Read a group's administrative rows (targets.csv or metrics.csv) and remove identical repeats.

    Args:
        group: e17fam, ours, cheap or heavy.
        root: Group directory (parent of the block directories).
        dataset: Dataset name.

    Returns:
        The rows.

    Raises:
        DuplicateMismatch: A repeated key carries different values.
    """
    if group in TARGET_GROUPS:
        rows, n = _read(root, dataset, "targets.csv", T_COLS)
        rows, rep = dedup(rows, T_KEY, f"{root}/targets.csv")
    else:
        rows, n = _read(root, dataset, "metrics.csv", M_COLS)
        rows, rep = dedup(rows, M_KEY, f"{root}/metrics.csv")
    return GroupData(group, root, rows, n, rep)


def group_roots(block: v3.Block, root: Path = ROOT) -> dict[str, Path]:
    """Group directories of a block (2023: paper_tables_v3 defaults; confirmation: runs/e17_conf/<tag>/<group>)."""
    if block.dev:
        return {g: root / p for g, p in DEV_ROOTS.items()}
    tag = v3.cr.run_tag(block.year)
    return {g: root / CONF_RUNS / tag / g for g in DEV_ROOTS}


# ----------------------------------------------------------------------------- per deployment


def aggregate_targets(t: pd.DataFrame, base: str, variant: str) -> pd.DataFrame:
    """Per-deployment n, cov, is, inf of one variant from targets.csv rows (sensors with n_pairs > 0).

    is is the mean interval score over the bounded pairs only (sensors with a finite width), the same basis as the
    is_finite column of metrics.csv; the bounded pair count is n (1 - inf). A deployment without bounded pairs has
    is NaN (it then weighs 0 in is_pooled).

    Args:
        t: targets.csv rows (T_COLS).
        base: krg or lr.
        variant: Variant code.

    Returns:
        Index deploy (sorted), columns n, cov, is, inf; empty without rows.
    """
    s = t[(t["base"].astype(str) == base) & (t["variant"].astype(str) == variant)]
    n = s["n_pairs"].to_numpy(dtype=np.float64)
    s = s[n > 0]
    if s.empty:
        return pd.DataFrame(columns=["n", "cov", "is", "inf"], index=pd.Index([], name="deploy", dtype=np.int64))
    n = s["n_pairs"].to_numpy(dtype=np.float64)
    fin = np.isfinite(s["width"].to_numpy(dtype=np.float64))
    nc = n * s["cov"].to_numpy(dtype=np.float64)
    ni = np.where(fin, n * s["is"].to_numpy(dtype=np.float64), 0.0)  # unbounded sensors leave the interval score
    a = pd.DataFrame({"deploy": s["deploy"].to_numpy(dtype=np.int64), "n": n, "nc": np.nan_to_num(nc, nan=0.0),
                      "ni": np.where(np.isnan(ni), 0.0, ni), "nb": np.where(fin, n, 0.0),
                      "c_nan": np.isnan(nc).astype(np.float64), "i_nan": np.isnan(ni).astype(np.float64)})
    g = a.groupby("deploy", sort=True)[["n", "nc", "ni", "nb", "c_nan", "i_nan"]].sum()
    nb = g["nb"].to_numpy(dtype=np.float64)
    # groupby sum skips NaN: a sensor with a NaN coverage or (bounded) interval score makes the deployment's value NaN
    is_b = np.divide(g["ni"].to_numpy(dtype=np.float64), nb, out=np.full(len(nb), NAN), where=nb > 0)
    return pd.DataFrame({"n": g["n"], "cov": np.where(g["c_nan"] > 0, NAN, g["nc"] / g["n"]),
                         "is": np.where(g["i_nan"] > 0, NAN, is_b), "inf": (g["n"] - g["nb"]) / g["n"]},
                        index=g.index)


def aggregate_metrics(m: pd.DataFrame, predictor: str, method: str, score: str) -> pd.DataFrame:
    """Per-deployment n, cov, is (is_finite: mean over the bounded pairs), inf (share_pairs_inf) of one metrics.csv line.

    Args:
        m: metrics.csv rows (M_COLS), one per key.
        predictor, method, score: The line.

    Returns:
        Index deploy (sorted), columns n, cov, is, inf; empty without rows.
    """
    s = m[(m["predictor"].astype(str) == predictor) & (m["method"].astype(str) == method)
          & (m["score"].astype(str) == score)]
    out = pd.DataFrame({"n": s["n_test_pairs"].to_numpy(dtype=np.float64), "cov": s["cov"].to_numpy(dtype=np.float64),
                        "is": s["is_finite"].to_numpy(dtype=np.float64),
                        "inf": s["share_pairs_inf"].to_numpy(dtype=np.float64)},
                       index=pd.Index(s["deploy"].to_numpy(dtype=np.int64), name="deploy"))
    return out.sort_index()


def per_deploy(spec: v3.AdminRow, base: str, groups: dict[str, GroupData]) -> pd.DataFrame | None:
    """Per-deployment numbers of a row under a base (None: the group was not read)."""
    g = groups.get(spec.group)
    if g is None:
        return None
    if spec.group in TARGET_GROUPS:
        return aggregate_targets(g.rows, base, spec.method)
    return aggregate_metrics(g.rows, spec.predictor(base), spec.method, spec.score)


# ----------------------------------------------------------------------------- pooling and bootstrap


def bounded(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Bounded pair counts n_b = n (1 - inf) and the interval score set to 0 where n_b = 0 (no contribution).

    Args:
        d: Per-deployment rows (n, is, inf); is is the mean over the bounded pairs.

    Returns:
        (n_b, is) as float arrays.
    """
    n, i, f = (d[k].to_numpy(dtype=np.float64) for k in ("n", "is", "inf"))
    nb = n * (1.0 - f)
    return nb, np.where(nb > 0, i, 0.0)


def pooled_point(d: pd.DataFrame) -> dict[str, float]:
    """cov_mean, cov_pooled, unb_pooled and is_pooled of aligned rows.

    is_pooled = sum n_b is / sum n_b over the bounded pairs (a deployment with n_b = 0 contributes 0); NaN when a
    deployment with bounded pairs has a non-finite is, or when no pair is bounded.
    """
    n, c, f = (d[k].to_numpy(dtype=np.float64) for k in ("n", "cov", "inf"))
    nb, i = bounded(d)
    tot, tb = n.sum(), nb.sum()
    return {"cov_mean": float(c.mean()), "cov_pooled": float((n * c).sum() / tot),
            "unb_pooled": float((n * f).sum() / tot),
            "is_pooled": float((nb * i).sum() / tb) if tb > 0 and np.isfinite(i).all() else NAN}


def comparable(unb_pooled: float) -> bool:
    """A method's pooled interval score is compared only when its pooled unbounded share is at most INF_SHARE_MAX."""
    return not unb_pooled > INF_SHARE_MAX


def boot_weights(n_dep: int, b: int, seed: int) -> np.ndarray:
    """Multiplicity of every deployment in b resamples with replacement (shape b x n_dep).

    Args:
        n_dep: Number of deployments.
        b: Number of resamples.
        seed: Generator seed (numpy default_rng).

    Returns:
        Counts; row r gives how often each deployment is drawn in resample r.
    """
    draws = np.random.default_rng(seed).integers(0, n_dep, size=(b, n_dep))
    w = np.zeros((b, n_dep), dtype=np.float64)
    np.add.at(w, (np.repeat(np.arange(b), n_dep), draws.ravel()), 1.0)
    return w


def _boot(w: np.ndarray, n: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (w @ (n * x)) / (w @ n)


def _pi(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


@dataclass
class BlockResult:
    """Pooled numbers of every row of one (block, base).

    Attributes:
        block: The block.
        base: krg or lr.
        seed: Bootstrap seed.
        b: Number of resamples.
        ref_deploys: GapCal's deployments (the resampling units).
        records: One dict per row key (see analyse).
    """

    block: v3.Block
    base: str
    seed: int
    b: int
    ref_deploys: list[int]
    records: dict[str, dict[str, object]] = field(default_factory=dict)


def _valid(d: pd.DataFrame | None) -> pd.DataFrame | None:
    """Deployments with valid pairs and a finite coverage (others count as missing)."""
    if d is None:
        return None
    n, c = d["n"].to_numpy(dtype=np.float64), d["cov"].to_numpy(dtype=np.float64)
    return d[(n > 0) & np.isfinite(c)]


def analyse(label: str, base: str, per: dict[str, pd.DataFrame | None], ref_key: str = "gapcal",
            b: int = B_DEFAULT, seed: int | None = None) -> tuple[int, list[int], dict[str, dict[str, object]]]:
    """Pooled coverage, unbounded share and interval score with a paired deployment bootstrap.

    Args:
        label: Block name (seed).
        base: Base (seed).
        per: Per-deployment rows (n, cov, is, inf) per row key; None when the line has no output.
        ref_key: Key of the reference (GapCal); its deployments are the resampling units.
        b: Number of resamples.
        seed: Override of seed_of(label, base) (tests).

    Returns:
        (seed, reference deployments, record per key). A record has status ok / incomplete / no result, n_deploy,
        missing and extra deployments, and for ok rows the point values and the 95% percentile intervals (cov_pooled,
        diff_pp = 100 (cov_pooled - reference), is_ratio = is_pooled / reference over the bounded pairs; NaN when
        not comparable: unb_pooled > INF_SHARE_MAX, or a non-finite is_pooled of the method or the reference). The
        ratio's resamples recompute numerator and denominator on the drawn deployments; a resample whose unbounded
        share exceeds INF_SHARE_MAX is kept (the rule applies to the point value only).

    Raises:
        ValueError: If the reference has no output.
    """
    sd = seed_of(label, base) if seed is None else seed
    ref = _valid(per.get(ref_key))
    if ref is None or ref.empty:
        raise ValueError(f"{label} {base}: no output of the reference {ref_key}")
    idx = ref.index.to_numpy(dtype=np.int64)
    w = boot_weights(len(idx), b, sd)
    rn = ref["n"].to_numpy(dtype=np.float64)
    r_cov = _boot(w, rn, ref["cov"].to_numpy(dtype=np.float64))
    rnb, ri = bounded(ref)
    r_is = _boot(w, rnb, ri) if np.isfinite(ri).all() and rnb.sum() > 0 else None
    out: dict[str, dict[str, object]] = {}
    for key, d0 in per.items():
        d = _valid(d0)
        if d is None or d.empty:
            out[key] = {"status": "no result", "n_deploy": 0, "missing": list(map(int, idx)), "extra": []}
            continue
        have = set(map(int, d.index))
        missing = sorted(set(map(int, idx)) - have)
        extra = sorted(have - set(map(int, idx)))
        rec: dict[str, object] = {"n_deploy": len(have), "missing": missing, "extra": extra}
        if missing or extra:
            out[key] = {"status": "incomplete", **rec}
            continue
        a = d.loc[idx]
        pt_ = pooled_point(a)
        n = a["n"].to_numpy(dtype=np.float64)
        bc = _boot(w, n, a["cov"].to_numpy(dtype=np.float64))
        rec |= {"status": "ok", "n_pairs": float(n.sum()), "n_differs": int((n != rn).sum()), **pt_}
        rec["cov_lo"], rec["cov_hi"] = _pi(100.0 * bc)
        rec["diff_pp"] = 100.0 * (pt_["cov_pooled"] - float((rn * ref["cov"]).sum() / rn.sum()))
        rec["diff_lo"], rec["diff_hi"] = _pi(100.0 * (bc - r_cov))
        nb, ai = bounded(a)
        if r_is is not None and np.isfinite(pt_["is_pooled"]) and comparable(pt_["unb_pooled"]):
            ref_is = float((rnb * ri).sum() / rnb.sum())
            rec["is_ratio"] = pt_["is_pooled"] / ref_is
            rec["ratio_lo"], rec["ratio_hi"] = _pi(_boot(w, nb, ai) / r_is)
        else:
            rec["is_ratio"] = rec["ratio_lo"] = rec["ratio_hi"] = NAN
        out[key] = rec
    return sd, list(map(int, idx)), out


def analyse_block(block: v3.Block, groups: dict[str, GroupData], rows: Sequence[v3.AdminRow], b: int
                  ) -> dict[str, BlockResult]:
    """BlockResult per base of one block (an LR-only row is computed under LR only)."""
    res: dict[str, BlockResult] = {}
    for base in BASES:
        per = {r.key: per_deploy(r, base, groups) for r in rows if not (r.pred == "lr" and base != "lr")}
        sd, idx, recs = analyse(block.name, base, per, "gapcal", b)
        res[base] = BlockResult(block, base, sd, b, idx, recs)
        if len(idx) != block.n_expected:
            logger.warning("%s %s: GapCal has %d deployments, expected %d", block.name, base, len(idx),
                           block.n_expected)
    return res


# ----------------------------------------------------------------------------- checks against tab_admin*.tex


def tab_rows(path: Path) -> list[tuple[str, str, str, list[str]]]:
    """(method, score, group, Cov. cell per block) of every method row of a tab_admin*.tex (trailing comments)."""
    out: list[tuple[str, str, str, list[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(.*)\\\\ % (\S+) (\S+) \[(\S+)\]\s*$", line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(1).split("&")][1:]
        covs = [re.sub(r"\\textbf\{(.*)\}", r"\1", c) for c in cells[0::3]]
        out.append((m.group(2), m.group(3), m.group(4), covs))
    return out


def _rec(res: dict[tuple[str, str], BlockResult], block: v3.Block, base: str, spec: v3.AdminRow
         ) -> dict[str, object] | None:
    r = res.get((block.key, spec.used_base(base)))
    return None if r is None else r.records.get(spec.key)


def check_tab(res: dict[tuple[str, str], BlockResult], base: str, path: Path) -> tuple[int, list[str]]:
    """Compare cov_mean (rounded to 0.1) with the Cov. column of tab_admin*.tex, row by row.

    Returns:
        (cells compared, mismatch descriptions).
    """
    tab = tab_rows(path)
    specs = list(v3.ADMIN_ROWS)
    bad: list[str] = []
    if [(s.method, s.score, s.group) for s in specs] != [t[:3] for t in tab]:
        return 0, [f"{path.name}: row definitions differ from paper_tables_v3.ADMIN_ROWS"]
    n = 0
    for spec, (_m, _s, _g, covs) in zip(specs, tab, strict=True):
        for blk, tv in zip(v3.BLOCKS, covs, strict=True):
            r = _rec(res, blk, base, spec)
            mine = f"{100.0 * float(r['cov_mean']):.1f}" if r and r.get("status") == "ok" else "--"  # type: ignore[arg-type]
            n += 1
            if mine != tv:
                bad.append(f"{path.name} {blk.name} {spec.key}: tab {tv}, here {mine}")
    return n, bad


def check_cells(res: dict[tuple[str, str], BlockResult], cells: pd.DataFrame, tol: float = 1e-9
                ) -> tuple[int, float, list[str]]:
    """Compare cov_mean and the deployment count with cells_admin.csv at full precision (all 16 rows, both bases)."""
    bad: list[str] = []
    n, worst = 0, 0.0
    for (bk, base), br in res.items():
        for spec in ROWS:
            rec = br.records.get(spec.key)
            if rec is None or rec.get("status") != "ok":
                continue
            c = cells[(cells["block"] == bk) & (cells["base"] == base) & (cells["row"] == spec.key)]
            if len(c) != 1 or not np.isfinite(float(c.iloc[0]["cov_mean"])):
                bad.append(f"{bk} {base} {spec.key}: not in cells_admin.csv")
                continue
            d = abs(float(rec["cov_mean"]) - float(c.iloc[0]["cov_mean"]))  # type: ignore[arg-type]
            worst = max(worst, d)
            n += 1
            if d > tol or int(c.iloc[0]["n_deploy"]) != int(rec["n_deploy"]):  # type: ignore[arg-type]
                bad.append(f"{bk} {base} {spec.key}: cov_mean diff {d:.3g}, deployments "
                           f"{int(c.iloc[0]['n_deploy'])} vs {rec['n_deploy']}")
    return n, worst, bad


# ----------------------------------------------------------------------------- outputs


def _ok(rec: dict[str, object] | None) -> bool:
    return rec is not None and rec.get("status") == "ok"


def _f(rec: dict[str, object], k: str) -> float:
    return float(rec[k])  # type: ignore[arg-type]


def cov_cell(rec: dict[str, object] | None) -> str:
    """Pooled coverage (%, one decimal); minus / plus when the paired difference to GapCal excludes 0."""
    if not _ok(rec):
        return "--"
    assert rec is not None
    s = f"{100.0 * _f(rec, 'cov_pooled'):.1f}"
    if _f(rec, "diff_hi") < 0.0:
        s += MINUS
    elif _f(rec, "diff_lo") > 0.0:
        s += PLUS
    return s


def unb_cell(rec: dict[str, object] | None) -> str:
    """Pooled share of unbounded pairs (%, one decimal)."""
    return f"{100.0 * _f(rec, 'unb_pooled'):.1f}" if _ok(rec) and rec is not None else "--"


def ratio_cell(rec: dict[str, object] | None, is_ref: bool) -> str:
    """Pooled interval-score ratio to GapCal (two decimals, circle when the interval contains 1, -- if not comparable)."""
    if not _ok(rec):
        return "--"
    assert rec is not None
    if is_ref:
        return "1.00"
    r = _f(rec, "is_ratio")
    if not np.isfinite(r):
        return "--"
    s = f"{r:.2f}"
    if _f(rec, "ratio_lo") <= 1.0 <= _f(rec, "ratio_hi"):
        s += CIRC
    return s


def render_weighted(res: dict[tuple[str, str], BlockResult], base: str, head: Sequence[str] = ()) -> list[str]:
    """tab_weighted*.tex lines: ROWS x BLOCKS x (Cov., Unb., Ratio), header and rules as tab_admin.tex.

    Args:
        res: BlockResult per (block key, base).
        base: krg or lr (an LR-only row of the KRG table carries the LR mark and the LR numbers).
        head: Comment lines put first.

    Returns:
        The lines.
    """
    nb = len(v3.BLOCKS)
    n_dev = sum(b.dev for b in v3.BLOCKS)
    out = [*head, rf"\begin{{tabular}}{{@{{}}l*{{{3 * nb}}}{{r}}@{{}}}}", r"\toprule",
           (rf" & \multicolumn{{{3 * n_dev}}}{{c}}{{Development data}} & "
           rf"\multicolumn{{{3 * (nb - n_dev)}}}{{c}}{{Data not used before the method was frozen}} \\"),
           rf"\cmidrule(lr){{2-{1 + 3 * n_dev}}} \cmidrule(lr){{{2 + 3 * n_dev}-{1 + 3 * nb}}}",
           " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{b.name} ({b.n_expected})}}" for b in v3.BLOCKS) + r" \\",
           " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(nb)),
           "Method & " + " & ".join(["Cov.", "Unb.", "Ratio"] * nb) + r" \\", r"\midrule"]
    prev = None
    for spec in ROWS:
        if prev is not None and spec.cls != prev:
            out.append(r"\midrule")
        prev = spec.cls
        label = spec.label + (v3.pt.LR_MARK if spec.pred == "lr" and base != "lr" else "")
        vals: list[str] = []
        for blk in v3.BLOCKS:
            rec = _rec(res, blk, base, spec)
            vals += [cov_cell(rec), unb_cell(rec), ratio_cell(rec, spec.key == "gapcal")]
        out.append(f"{label} & " + " & ".join(vals) + rf" \\ % {spec.method} {spec.score} [{spec.group}]")
    return [*out, r"\bottomrule", r"\end{tabular}"]


CSV_COLUMNS = ["block", "block_name", "dev", "dataset", "base", "row", "label", "group", "method", "score",
               "predictor", "status", "n_deploy", "n_expected", "missing", "extra", "n_pairs", "n_differs",
               "cov_mean", "cov_pooled", "cov_lo_pct", "cov_hi_pct", "diff_pp", "diff_lo_pp", "diff_hi_pp",
               "unb_pooled", "is_pooled", "is_ratio", "ratio_lo", "ratio_hi", "boot_b", "seed"]


def long_table(res: dict[tuple[str, str], BlockResult]) -> pd.DataFrame:
    """One line per (block, base, row) computed (an LR-only row under LR only); fractions except the *_pct/_pp."""
    lines: list[dict[str, object]] = []
    for blk in v3.BLOCKS:
        for base in BASES:
            br = res[(blk.key, base)]
            for spec in ROWS:
                rec = br.records.get(spec.key)
                if rec is None:
                    continue
                vals = {c: rec.get(k, NAN) for c, k in (
                    ("n_pairs", "n_pairs"), ("n_differs", "n_differs"), ("cov_mean", "cov_mean"),
                    ("cov_pooled", "cov_pooled"), ("cov_lo_pct", "cov_lo"), ("cov_hi_pct", "cov_hi"),
                    ("diff_pp", "diff_pp"), ("diff_lo_pp", "diff_lo"), ("diff_hi_pp", "diff_hi"),
                    ("unb_pooled", "unb_pooled"), ("is_pooled", "is_pooled"), ("is_ratio", "is_ratio"),
                    ("ratio_lo", "ratio_lo"), ("ratio_hi", "ratio_hi"))}
                lines.append({
                    "block": blk.key, "block_name": blk.name, "dev": blk.dev, "dataset": blk.dataset, "base": base,
                    "row": spec.key, "label": _plain(spec.label), "group": spec.group, "method": spec.method,
                    "score": spec.score, "predictor": spec.predictor(base), "status": rec["status"],
                    "n_deploy": rec["n_deploy"], "n_expected": blk.n_expected,
                    "missing": " ".join(map(str, rec["missing"])),  # type: ignore[call-overload]
                    "extra": " ".join(map(str, rec["extra"])),  # type: ignore[call-overload]
                    **vals, "boot_b": br.b, "seed": br.seed})
    return pd.DataFrame(lines, columns=CSV_COLUMNS)


def _plain(label: str) -> str:
    return (label.replace(r"\GapCal{}", "GapCal").replace(r"$^{\dagger}$", "†").replace(r"$^{\ast}$", "*"))


def _md_row(spec: v3.AdminRow, rec: dict[str, object] | None, lr_note: bool) -> str:
    name = _plain(spec.label) + (" (LR numbers)" if lr_note else "")
    if rec is None or not _ok(rec):
        st = "no result" if rec is None or rec.get("status") == "no result" else "deployments incomplete"
        return f"| {name} | {rec['n_deploy'] if rec else 0} | -- | {st} | -- | -- | -- |"
    ratio = "1.00" if spec.key == "gapcal" else (
        "not comparable" if not np.isfinite(_f(rec, "is_ratio")) else
        f"{_f(rec, 'is_ratio'):.3f} [{_f(rec, 'ratio_lo'):.3f}, {_f(rec, 'ratio_hi'):.3f}]")
    diff = "0" if spec.key == "gapcal" else (
        f"{_f(rec, 'diff_pp'):+.2f} [{_f(rec, 'diff_lo'):+.2f}, {_f(rec, 'diff_hi'):+.2f}]")
    return (f"| {name} | {rec['n_deploy']} | {100 * _f(rec, 'cov_mean'):.2f} | {100 * _f(rec, 'cov_pooled'):.2f} "
            f"[{_f(rec, 'cov_lo'):.2f}, {_f(rec, 'cov_hi'):.2f}] | {diff} | {100 * _f(rec, 'unb_pooled'):.2f} | {ratio} |")


def report_md(res: dict[tuple[str, str], BlockResult], reads: list[str], checks: list[str], command: str,
              stamp: str) -> list[str]:
    """Lines of evidence/E19_weighted_coverage.md."""
    out = ["# E19 coverage weighted by readings: the six datasets with whole administrative units held out", "",
           f"Generated: {stamp}, command `{command}` (`code/e19_weighted_coverage.py`).", "",
           "**Post hoc statistic**: this item was added after the confirmation data had been read and is not part of the reading written before the freeze. It only reads stored results and runs no experiment.", "",
           "## How it is computed", "",
           ("- Methods and result groups as in `tab_admin.tex` (row definitions imported from "
           "ADMIN_ROWS of `code/paper_tables_v3.py`), plus GapCal-RW (`gam_t_global_f01_gw`, "
           "e17fam) and Kriging interval (`naive_snap`, predictor gp, abs)."),
           ("- Each deployment: number of valid pairs n, coverage cov, share of unbounded pairs "
           "inf, number of bounded pairs n_b = n × (1 − inf), mean interval score over the "
           "bounded pairs is. Our variants (groups e17fam, ours) are aggregated from targets.csv "
           "over the sensor rows (n_pairs > 0): cov weighted by n_pairs, is weighted by n_pairs "
           "over the sensors with finite width only, inf = share of the pairs on sensors with "
           "infinite width; the competitors (groups cheap, heavy) read n_test_pairs, cov, "
           "is_finite (mean over bounded pairs) and share_pairs_inf from metrics.csv."),
           ("- cov_mean = simple mean of cov over deployments (= Cov. of tab_admin); cov_pooled = Σ n·cov / Σ n; unb_pooled = Σ n·inf "
           "/ Σ n; is_pooled = Σ n_b·is / Σ n_b (weighted by bounded pairs; a deployment with n_b = 0 contributes 0). Same convention "
           "as the main text: the interval score is averaged over bounded pairs only; when the unb_pooled of a method in a cell "
           f"exceeds {100 * INF_SHARE_MAX:.0f}%, the interval score is not compared in that cell (IS ratio marked not comparable)."),
           (f"- Bootstrap: deployments resampled, B = {next(iter(res.values())).b}, the same draws for all methods within a dataset and predictor "
           "(paired); seed `zlib.crc32(\"<dataset name>|<predictor>\") % 2**32`; 95% percentile interval. Difference = this method − GapCal "
           "(percentage points); IS ratio = is_pooled of this method ÷ is_pooled of GapCal, numerator and denominator recomputed from the drawn "
           f"deployments in every resample (computed even when the unbounded share of a resample exceeds {100 * INF_SHARE_MAX:.0f}%; no extra rule)."),
           ("- Methods whose set of deployments differs from that of GapCal "
           "are marked 'deployments incomplete' and get no numbers. Methods "
           "that do not depend on the predictor (predictor gp) have the "
           "same numbers under both predictors; only the GapCal they are "
           "set against differs. LSCP-QR has only an LR version; its row in "
           "the kriging table uses the LR numbers (set against the GapCal "
           "of LR)."),
           ("- Tables: `paper/tables/v3/tab_weighted.tex` (kriging), `tab_weighted_lr.tex` (LR). Cov. = cov_pooled, with $^{-}$ when the interval of the "
           "paired difference excludes 0 and the value is below GapCal, $^{+}$ when above; Unb. = unb_pooled; Ratio = IS ratio, $^{\\circ}$ when the interval "
           f"contains 1, -- when not comparable (Unb. exceeds {100 * INF_SHARE_MAX:.0f}%)."), "", "## Inputs read and de-duplication", "", *reads, "", "## Checks", "", *checks, ""]
    inc = [f"- {br.block.name} · {br.base.upper()} · {_plain(s.label)}: {rec['status']}, {rec['n_deploy']} "
           f"deployments; missing {rec['missing'] or 'none'}; extra {rec['extra'] or 'none'}"
           for (_k, _b), br in res.items() for s in ROWS
           if (rec := br.records.get(s.key)) is not None and rec.get("status") != "ok"]
    out += ["## Methods with incomplete deployments or no result", "", *(inc or ["- none"]), ""]
    nd = [f"{br.block.name}·{br.base.upper()}·{_plain(s.label)} {rec['n_differs']}"
          for (_k, _b), br in res.items() for s in ROWS
          if (rec := br.records.get(s.key)) is not None and _ok(rec) and int(rec["n_differs"]) > 0]  # type: ignore[call-overload]
    out += ["## Deployments whose number of valid pairs differs from GapCal", "",
            "(Each method is weighted by its own n; only the differences are listed here.)", "", "- " + ("; ".join(nd) if nd else "all identical"), ""]
    for blk in v3.BLOCKS:
        for base in BASES:
            br = res[(blk.key, base)]
            out += [(f"## {blk.name} · {'kriging' if base == 'krg' else 'LR'} (GapCal deployments "
                    f"{len(br.ref_deploys)}, seed {br.seed})"), "",
                    "| method | deployments | cov_mean (%) | cov_pooled (%) [95%] | difference, percentage points [95%] | unb_pooled (%) | IS ratio [95%] |",
                    "|---|---:|---:|---:|---:|---:|---:|"]
            for spec in ROWS:
                rec = _rec(res, blk, base, spec)
                out.append(_md_row(spec, rec, spec.pred == "lr" and base != "lr"))
            out.append("")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Read the runs, write the md, csv and the two tables.

    Args:
        argv: Command-line arguments.

    Returns:
        0.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--b", type=int, default=B_DEFAULT)
    p.add_argument("--out-md", type=Path, default=Path("evidence/E19_weighted_coverage.md"))
    p.add_argument("--out-csv", type=Path, default=Path("evidence/E19_weighted_coverage.csv"))
    p.add_argument("--tex-dir", type=Path, default=Path("paper/tables/v3"))
    p.add_argument("--admin-dir", type=Path, default=Path("paper/tables/v3"),
                   help="directory of tab_admin.tex, tab_admin_lr.tex and cells_admin.csv (checks)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = a.root
    command = "code/e19_weighted_coverage.py" + (" " + shlex.join(list(argv)) if argv else
                                                  (" " + shlex.join(sys.argv[1:]) if sys.argv[1:] else ""))
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    res: dict[tuple[str, str], BlockResult] = {}
    reads: list[str] = []
    for blk in v3.BLOCKS:
        groups = {g: read_group(g, d, blk.dataset) for g, d in group_roots(blk, root).items()}
        reads.append(f"- {blk.name}: " + "; ".join(
            f"{g.group} `{g.root.relative_to(root)}` {g.files} files, {len(g.rows)} rows, {g.repeats} identical repeated rows"
            for g in groups.values()))
        for base, br in analyse_block(blk, groups, ROWS, a.b).items():
            res[(blk.key, base)] = br
        logger.info("%s done", blk.name)
    reads.append("- When the same key (targets.csv: dataset, deployment, base, "
                 "variant, sensor; metrics.csv: dataset, deployment, "
                 "predictor, method, score) occurs twice in different block "
                 "directories, the two copies must be identical; otherwise the "
                 "script stops (DuplicateMismatch).")
    checks: list[str] = []
    adm = root / a.admin_dir
    for base, name in (("krg", "tab_admin.tex"), ("lr", "tab_admin_lr.tex")):
        n, bad = check_tab(res, base, adm / name)
        checks.append(f"- cov_mean against the Cov. column of `{name}` (rounded to 0.1): {n} cells compared, {len(bad)} differ"
                      + (": " + "; ".join(bad) if bad else ""))
    n, worst, bad = check_cells(res, pd.read_csv(adm / "cells_admin.csv"))
    checks.append("- cov_mean and deployments against `cells_admin.csv` (full precision, 16 rows × two predictors, including two extra "
                  f"rows): {n} rows compared, largest difference {worst:.2e}, {len(bad)} differ" + (": " + "; ".join(bad) if bad else ""))
    for c in checks:
        logger.info("%s", c)
    long = long_table(res)
    (root / a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(root / a.out_csv, index=False)
    (root / a.out_md).write_text("\n".join(report_md(res, reads, checks, command, stamp)) + "\n", encoding="utf-8")
    inc = sorted({f"{br.block.name} {br.base} {s.key}" for br in res.values() for s in ROWS
                  if (r := br.records.get(s.key)) is not None and r.get("status") != "ok"})
    for base, name in (("krg", "tab_weighted.tex"), ("lr", "tab_weighted_lr.tex")):
        head = [f"% generated {stamp} by: {command}",
                ("% post-hoc (added after the confirmation data were read): reading-weighted pooling over all "
                "(location, time) pairs of the held-out units; evidence/E19_weighted_coverage.md"),
                ("% Cov. = sum n cov / sum n; minus/plus: paired deployment-bootstrap 95% interval of the difference to "
                "GapCal below/above 0; Unb. = pooled share of unbounded pairs; Ratio = pooled interval score over "
                "bounded pairs (weights n_b = n (1 - inf)) / GapCal's, circle: interval contains 1, --: not comparable "
                f"(Unb. above {100 * INF_SHARE_MAX:.0f}%)"),
                f"% incomplete deployment sets (no numbers): {'; '.join(inc) if inc else 'none'}"]
        (root / a.tex_dir / name).write_text("\n".join(render_weighted(res, base, head)) + "\n", encoding="utf-8")
    logger.info("wrote %s, %s, %s/tab_weighted*.tex", a.out_md, a.out_csv, a.tex_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
