"""E20 report: coverage when the calibration times come before the test times (plan/E20_design.md 1.2-1.4).

Read only, nothing is run. Added after the confirmation (it reads the confirmation data); the paper marks it "added
after the confirmation". The reading rules are those of plan/E20_design.md 1.4, written before the run.

Inputs:
* --runs-root (default runs/e20_time): <tag>/<set>/<group>/<chunk>/ of code/e20_timeorder.py (design 1.3,
  cloud/make_jobs_e20.py); tag R_b2..R_b6, L_b4, L_b6; set y2024 | y2022 | aurn2024; group e17fam | heavy | cheap.
* --conf-runs (default runs/e17_conf): the confirmation outputs, frozen interleaved draw, <set>/<group>/<chunk>/.
* --frozen (evidence/E17_frozen.json): the sets (admin_units.csv, prediction files) for e17_conf_report.load_year;
  --cells-admin (paper/tables/v3/cells_admin.csv): the check of the frozen numbers; --precheck
  (evidence/E20_precheck.csv; optional): runnable (deployment, tag) and their time counts.

Rows: paper_tables_v3.ADMIN_ROWS with in_table, without the ours group (not rerun, design 1.2 revision 3), labels as in
the paper. Per set x base x row (an LR-only row under LR only), computed by the functions of the paper's tables
(e17_conf_report.rows_of / stats / ratio, paper_tables_v3.rule_stats; nothing is re-implemented):
1. frozen: deployment-mean coverage with t 95% interval; nominal (e11_dev._nominal: mean >= 89%, upper end >= 90%);
   share below 85%; unbounded share (deployment mean of the share of unbounded pairs) and judged (unbounded share <= 5%,
   e11_vs_opponents.INF_SHARE_MAX, and a finite interval score); interval score over bounded pairs; ratio to GapCal
   (per deployment, geometric mean, t 95% interval of the logs; deployments whose target sets differ are left out of
   the pairing of the cheap and heavy rows). Checked value by value against cells_admin.csv (equal once written as
   that file is, "%.10g"): a difference stops the script (exit 3, nothing written).
2. R: per deployment the test pairs of its five blocks pooled (pool_blocks: n = sum n, cov = sum n cov / n, unbounded
   share = sum n inf / n, interval score and width over the bounded pairs, weights n (1 - inf)), then the numbers of 1
   over the deployments; the reading-weighted coverage sum n cov / sum n with a deployment-bootstrap 95% percentile
   interval (e19_weighted_coverage.boot_weights, one set of draws per set x base x quantity shared by the rows, seed
   crc32("e20|<set>|<base>|<quantity>") % 2**32); the paired difference R - frozen of the per-deployment coverage
   (t 95% interval, percentage points). Only deployments that have all five blocks for every row are pooled; the others
   are listed. A pairing exclusion in any of the five blocks leaves the deployment out of an opponent's ratio.
3. R_b2..R_b6 and 4. L (R_b2, L_b4, L_b6: about 1, 3, 5 months after the calibration block; blocks of 730 or 732 hours,
   not calendar months): the numbers of 1 per tag, on the deployments that have the tag for every row.
5. Checks: e20_timeorder.check_dirs per tag x set, called on the chunk directories (one per group) that hold a
   deployment: the same training, calibration, validation and test times and valid pairs in every group, every order
   check passed; rule and block of e20_time.json equal the tag; the frozen code files matched when the job ran;
   calibration and test counts against the precheck; missing (deployment, tag, group) and failures.csv rows.

Missing outputs or a failed check: exit 1 and nothing written, unless --allow-incomplete (outputs marked INCOMPLETE).
--r-blocks other than 2 3 4 5 6 is test only (smoke tests on dry-run outputs): marked, refused under evidence/ and
paper/.

Outputs: --out-dir/E20_timeorder.md and .csv (long: one line per set x base x row x quantity); --tables-dir/
tab_timeorder.tex (rows = methods; per set coverage under the frozen draw, under R, and R's ratio to GapCal; panels
kriging and linear predictor) and tab_timeorder_lag.tex (per set coverage about 1, 3, 5 months after the calibration
block). Marks as tab_admin.tex: bold = nominal and judged; Ratio -- when not judged; circle = the ratio interval
contains 1; LR_MARK on the LR-only row of the kriging panel. R coverage minus / plus: the paired difference to the
frozen draw is below / above 0 (t 95% interval excludes 0).

Run after the pull (from the project root):
    .venv/bin/python -I code/e20_report.py

"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shlex
import sys
import time
import zlib
from collections.abc import Mapping, Sequence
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

import e19_weighted_coverage as e19
import e20_timeorder as eto
import paper_tables_v3 as v3

__all__ = ["BLOCKS", "LAG_MONTHS", "L_TAGS", "ROWS", "Analysis", "Inputs", "SelfCheckError", "analyse",
           "check_cells_admin", "check_tag", "common_deploys", "main", "pool_blocks", "pooled_interval",
           "render_lag", "render_timeorder", "summarize"]

logger = logging.getLogger(__name__)

cr = v3.cr
vo = v3.vo
er = cr.er
NAN = float("nan")
GROUPS: tuple[str, ...] = ("e17fam", "heavy", "cheap")
R_BLOCKS_DEFAULT: tuple[int, ...] = tuple(eto.R_BLOCKS)  # 2..6
L_TAGS: tuple[str, ...] = ("L_b4", "L_b6")  # design 1.2 L (b = 4, 6) and 1.3
LAG_MONTHS: dict[str, int] = {"R_b2": 1, "L_b4": 3, "L_b6": 5}  # design 1.2 L, 1.4 item 3
BLOCKS: tuple[v3.Block, ...] = tuple(b for b in v3.BLOCKS if not b.dev)  # AQS 2024, AQS 2022, AURN 2024
ROWS: tuple[v3.AdminRow, ...] = tuple(r for r in v3.ADMIN_ROWS if r.in_table and r.group != "ours")
REF = "gapcal"
B_DEFAULT = 10000
CELLS_FMT = "%.10g"  # float_format of cells_admin.csv (paper_tables_v3.py, its to_csv call)
ADMIN = "admin"
# summary key -> cells_admin.csv column (the check of the frozen numbers)
CHECK_COLS: tuple[tuple[str, str], ...] = (
    ("n_deploy", "n_deploy"), ("cov_mean", "cov_mean"), ("cov_lo", "cov_lo"), ("cov_hi", "cov_hi"),
    ("nominal", "nominal"), ("below85", "below85"), ("width", "width_mean"), ("is", "is_mean"),
    ("ratio_gm", "ratio_gm"), ("ratio_lo", "ratio_lo"), ("ratio_hi", "ratio_hi"), ("ratio_n", "ratio_n"),
    ("ratio_excluded", "ratio_excluded"), ("inf_share", "inf_share"), ("judged", "judged"))
SUMMARY_KEYS: tuple[str, ...] = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "width", "is",
                                 "inf_share", "judged", "ratio_gm", "ratio_lo", "ratio_hi", "ratio_n", "ratio_excluded",
                                 "n_pairs", "cov_pooled")
ID_COLS = ["dataset", "scheme", "base", "source", "method", "score", "predictor"]
FRAME_COLS = [*vo.COLUMNS, "split"]
KEY_RE = re.compile(r"[^\s|`]+\|[^\s|`]+\|-?\d+")


class SelfCheckError(RuntimeError):
    """The frozen numbers recomputed here differ from cells_admin.csv; nothing is written."""


def tag_of(rule: str, block: int) -> str:
    """Directory tag of a rule and block (R_b2, L_b4)."""
    return f"{rule}_b{block}"


def parse_tag(tag: str) -> tuple[str, int]:
    """(rule, block) of a tag."""
    m = re.fullmatch(r"([A-Z])_b(\d+)", tag)
    if not m:
        raise ValueError(f"not a tag: {tag!r}")
    return m.group(1), int(m.group(2))


def lines_of() -> list[tuple[v3.AdminRow, str]]:
    """(row, base) computed: every row under both bases, an LR-only row under LR only."""
    return [(s, b) for b in cr.BASES for s in ROWS if not (s.pred == "lr" and b != "lr")]


# ----------------------------------------------------------------------------- reading


@dataclass
class Inputs:
    """Per-deployment frames of one confirmation set (vo.COLUMNS + split, e17_conf_report.load_year).

    Attributes:
        frozen: The frozen interleaved draw (runs/e17_conf).
        frozen_excluded: Deployments left out of the opponents' pairing in the frozen draw.
        cf: paper_tables_v3.cov_finite_lookup of the frozen outputs (rule_stats, as in cells_admin.csv).
        tags: Tag -> frame of runs/e20_time/<tag>/<set>.
        tag_excluded: Tag -> pairing exclusions.
        expected: Deployments of admin_units.csv.
        reads: Lines on what was read.
    """

    frozen: pd.DataFrame
    frozen_excluded: set[int]
    cf: pd.DataFrame
    tags: dict[str, pd.DataFrame]
    tag_excluded: dict[str, set[int]]
    expected: list[int]
    reads: list[str] = field(default_factory=list)


def year_spec(frozen: dict[str, Any], block: v3.Block) -> dict[str, Any]:
    """The set's entry of evidence/E17_frozen.json, administrative split only (synth False)."""
    ys = [y for y in frozen["years"] if str(y["year"]) == block.year]
    if len(ys) != 1:
        raise SelfCheckError(f"the frozen file has {len(ys)} entries for {block.year}")
    return {**ys[0], "synth": False}


def _admin_excluded(yd: cr.YearData) -> set[int]:
    return {int(d) for s, d in yd.excluded if s == ADMIN}


def load_inputs(block: v3.Block, frozen: dict[str, Any], runs_root: Path, conf_runs: Path,
                tags: Sequence[str]) -> Inputs:
    """Read the frozen draw and every tag of one set with e17_conf_report.load_year (groups e17fam, heavy, cheap).

    Args:
        block: A confirmation block of paper_tables_v3.BLOCKS.
        frozen: evidence/E17_frozen.json.
        runs_root: runs/e20_time.
        conf_runs: runs/e17_conf.
        tags: Tags to read.

    Returns:
        The frames; reads lists, per tag and group, the directories, deployments, missing deployments and failures.
    """
    y = year_spec(frozen, block)
    st = cr.run_tag(block.year)
    yd = cr.load_year(y, GROUPS, v3.MSTAR, conf_runs, {})
    expected = sorted(int(d) for d in yd.units["deploy"])
    inp = Inputs(yd.frame, _admin_excluded(yd), v3.cov_finite_lookup(yd), {}, {}, expected)
    inp.reads.append(f"- {block.name} frozen rule: " + "; ".join(
        f"{g} {len(gr.dirs)} blocks, {len(gr.deploys.get(ADMIN, set()))} deployments" for g, gr in yd.groups.items())
        + f"; excluded from the pairing: {len(inp.frozen_excluded)} deployments")
    for tag in tags:
        ov = {(y["year"], g): [runs_root / tag / st / g] for g in GROUPS}
        t = cr.load_year(y, GROUPS, v3.MSTAR, conf_runs, ov)
        inp.tags[tag], inp.tag_excluded[tag] = t.frame, _admin_excluded(t)
        parts = []
        for g, gr in t.groups.items():
            have = gr.deploys.get(ADMIN, set())
            miss = sorted(set(expected) - have)
            s = f"{g} {len(gr.dirs)} blocks, {len(have)} deployments"
            s += f" (missing {cr.e12r._ranges(miss)})" if miss else ""
            if len(gr.failures):
                s += f", failures.csv {len(gr.failures)} row(s) ({cr.e12r._ranges(gr.failures['deploy'].astype(int))})"
            parts.append(s)
        inp.reads.append(f"- {block.name} {tag}: " + "; ".join(parts)
                         + (f"; excluded from the pairing: {cr.e12r._ranges(sorted(inp.tag_excluded[tag]))}" if inp.tag_excluded[tag] else ""))
    return inp


def line_rows(frame: pd.DataFrame, spec: v3.AdminRow, base: str, valid: bool = True) -> pd.DataFrame:
    """Per-deployment rows of a table row under a base (e17_conf_report.rows_of); valid: finite coverage, pairs > 0."""
    if frame.empty:
        return pd.DataFrame(columns=FRAME_COLS)
    r = cr.rows_of(frame, ADMIN, base, spec.group, spec.method, spec.score, spec.predictor(base))
    if not valid or r.empty:
        return r
    ok = np.isfinite(r["cov"].to_numpy(dtype=np.float64)) & (r["n_pairs"].to_numpy(dtype=np.float64) > 0)
    return r[ok]


def restrict(rows: pd.DataFrame, deploys: Sequence[int]) -> pd.DataFrame:
    """Rows of the given deployments."""
    if rows.empty:
        return rows
    return rows[rows["deploy"].astype(np.int64).isin([int(d) for d in deploys])]


def common_deploys(frames: Mapping[Any, pd.DataFrame], expected: Sequence[int]) -> list[int]:
    """Deployments present in every non-empty frame and expected ([] when every frame is empty)."""
    sets = [set(map(int, f["deploy"])) for f in frames.values() if len(f)]
    if not sets:
        return []
    return sorted(set.intersection(*sets) & {int(d) for d in expected})


# ----------------------------------------------------------------------------- pooling and summaries


def pool_blocks(parts: Sequence[pd.DataFrame], keep: Sequence[int]) -> pd.DataFrame:
    """Pool one line's per-deployment rows over blocks (design 1.2 R: a deployment's five blocks together).

    Args:
        parts: Per-block rows (vo.COLUMNS) of the same line.
        keep: Deployments to pool; a deployment must be in every part.

    Returns:
        One row per deployment (vo.COLUMNS + split): n_pairs = sum n; cov = sum n cov / sum n; inf_pairs = sum n inf /
        sum n; is and width = sums weighted by the bounded pairs n (1 - inf) over their sum (NaN without a bounded
        pair). A non-finite coverage, unbounded share, or interval score / width on bounded pairs in any block gives
        NaN. loc_all, is_mean, n_times NaN.
    """
    keep_set = {int(d) for d in keep}
    if not parts or not keep_set:
        return pd.DataFrame(columns=FRAME_COLS)
    fr = []
    for j, p in enumerate(parts):
        q = p.drop_duplicates("deploy")
        fr.append(q[q["deploy"].astype(np.int64).isin(list(keep_set))].assign(_part=j))
    a = pd.concat(fr, ignore_index=True)
    if a.empty:
        return pd.DataFrame(columns=FRAME_COLS)
    a["deploy"] = a["deploy"].astype(np.int64)
    n, c, f, i, w =(a[k].to_numpy(dtype=np.float64) for k in ("n_pairs", "cov", "inf_pairs", "is", "width"))
    nb = n * (1.0 - f)
    hb = np.isfinite(nb) & (nb > 0)
    t = pd.DataFrame({
        "deploy": a["deploy"].to_numpy(dtype=np.int64), "_part": a["_part"].to_numpy(), "n": n,
        "nc": np.where(np.isfinite(c), n * c, 0.0), "nf": np.where(np.isfinite(f), n * f, 0.0),
        "nb": np.where(hb, nb, 0.0), "ni": np.where(hb & np.isfinite(i), nb * i, 0.0),
        "nw": np.where(hb & np.isfinite(w), nb * w, 0.0), "bc": (~np.isfinite(c)).astype(float),
        "bf": (~np.isfinite(f)).astype(float), "bi": (hb & ~np.isfinite(i)).astype(float),
        "bw": (hb & ~np.isfinite(w)).astype(float)})
    g = t.groupby("deploy", sort=True).agg(parts=("_part", "nunique"), n=("n", "sum"), nc=("nc", "sum"),
                                           nf=("nf", "sum"), nb=("nb", "sum"), ni=("ni", "sum"), nw=("nw", "sum"),
                                           bc=("bc", "sum"), bf=("bf", "sum"), bi=("bi", "sum"), bw=("bw", "sum"))
    g = g[g["parts"] == len(parts)]
    if g.empty:
        return pd.DataFrame(columns=FRAME_COLS)
    ids = a.drop_duplicates("deploy").set_index("deploy").loc[g.index, ID_COLS]
    tot, tb = g["n"].to_numpy(dtype=np.float64), g["nb"].to_numpy(dtype=np.float64)
    bad_f = g["bf"].to_numpy() > 0

    def ratio_of(num: str, den: np.ndarray, bad: np.ndarray) -> np.ndarray:
        x = np.divide(g[num].to_numpy(dtype=np.float64), den, out=np.full(len(den), NAN), where=den > 0)
        return np.where(bad, NAN, x)

    out = ids.reset_index().assign(
        cov=ratio_of("nc", tot, g["bc"].to_numpy() > 0), loc_all=NAN,
        width=ratio_of("nw", tb, bad_f | (g["bw"].to_numpy() > 0)),
        inf_pairs=ratio_of("nf", tot, bad_f), is_=ratio_of("ni", tb, bad_f | (g["bi"].to_numpy() > 0)),
        is_mean=NAN, n_pairs=tot, n_times=NAN, split=ADMIN).rename(columns={"is_": "is"})
    return out[FRAME_COLS].reset_index(drop=True)


def _b(v: object) -> float:
    """bool / None / NaN as 1.0 / 0.0 / NaN."""
    if v is None:
        return NAN
    if isinstance(v, float) and math.isnan(v):
        return NAN
    if isinstance(v, str):
        s = v.strip().lower()
        return 1.0 if s in ("true", "1", "1.0") else (0.0 if s in ("false", "0", "0.0") else NAN)
    return 1.0 if bool(v) else 0.0


def summarize(rows: pd.DataFrame, ref: pd.DataFrame, is_ref: bool, drop: set[int],
              cf: pd.DataFrame | None = None) -> dict[str, float]:
    """Numbers of one line in one cell, as in the paper's administrative tables.

    Args:
        rows: Per-deployment rows of the line.
        ref: GapCal's rows under the same base and quantity (the ratio's denominator).
        is_ref: The line is GapCal (ratio 1, no interval).
        drop: Deployments left out of the pairing (opponents only; empty otherwise).
        cf: cov_finite_lookup for rule_stats (None: an empty lookup; inf_share and judged do not depend on it).

    Returns:
        SUMMARY_KEYS: e17_conf_report.stats (n_deploy, cov_mean, cov_lo, cov_hi, nominal, below85, width, is),
        paper_tables_v3.rule_stats (inf_share, judged), e17_conf_report.ratio (ratio_gm, ratio_lo, ratio_hi, ratio_n,
        ratio_excluded; GapCal 1, NaN, NaN, 0, 0), n_pairs and cov_pooled (sum n cov / sum n over the deployments with
        a finite coverage and pairs). nominal and judged as 1.0 / 0.0 (NaN: below 2 deployments / no rows).
    """
    if rows is None or rows.empty:
        return {k: NAN for k in SUMMARY_KEYS} | {"n_deploy": 0.0}
    s = cr.stats(rows)
    rs = v3.rule_stats(rows, pd.DataFrame() if cf is None else cf)
    if is_ref:
        iv, n_ex, gm = er.t_interval([]), 0, 1.0
    else:
        iv, n_ex = cr.ratio(rows, ref, drop)
        gm = iv.mean
    n, c = rows["n_pairs"].to_numpy(dtype=np.float64), rows["cov"].to_numpy(dtype=np.float64)
    ok = np.isfinite(c) & np.isfinite(n) & (n > 0)
    tot = float(n[ok].sum())
    return {"n_deploy": float(s["n_deploy"]), "cov_mean": float(s["cov_mean"]), "cov_lo": float(s["cov_lo"]),
            "cov_hi": float(s["cov_hi"]), "nominal": _b(s["nominal"]), "below85": float(s["below85"]),
            "width": float(s["width"]), "is": float(s["is"]), "inf_share": float(rs["inf_share"]),
            "judged": _b(rs["judged"]), "ratio_gm": float(gm), "ratio_lo": float(iv.lo), "ratio_hi": float(iv.hi),
            "ratio_n": float(iv.n), "ratio_excluded": float(n_ex), "n_pairs": tot,
            "cov_pooled": float((n[ok] * c[ok]).sum() / tot) if tot > 0 else NAN}


def pooled_interval(rows: pd.DataFrame, idx: Sequence[int], w: np.ndarray | None) -> tuple[float, float]:
    """Deployment-bootstrap 95% percentile interval of sum n cov / sum n (fractions).

    Args:
        rows: Per-deployment rows of the line.
        idx: The resampled deployments (GapCal's of the cell), in the order of the columns of w.
        w: e19_weighted_coverage.boot_weights(len(idx), B, seed).

    Returns:
        (lo, hi); NaN when the line's deployments differ from idx or a value is not finite.
    """
    if w is None or rows.empty or not len(idx):
        return NAN, NAN
    r = rows.drop_duplicates("deploy")
    r = r.set_index(r["deploy"].astype(np.int64))
    if set(map(int, r.index)) != {int(d) for d in idx}:
        return NAN, NAN
    a = r.loc[[int(d) for d in idx]]
    n, c = a["n_pairs"].to_numpy(dtype=np.float64), a["cov"].to_numpy(dtype=np.float64)
    if not (np.isfinite(n).all() and np.isfinite(c).all()) or n.sum() <= 0:
        return NAN, NAN
    bc = (w @ (n * c)) / (w @ n)
    lo, hi = np.percentile(bc, [2.5, 97.5])
    return float(lo), float(hi)


def boot_seed(set_key: str, base: str, quantity: str) -> int:
    """Seed of the bootstrap of one set x base x quantity (crc32, never Python hash())."""
    return zlib.crc32(f"e20|{set_key}|{base}|{quantity}".encode()) % 2**32


# ----------------------------------------------------------------------------- one set


@dataclass
class Analysis:
    """Every number of one confirmation set.

    Attributes:
        block: The set.
        r_tags: Tags pooled into R.
        tags: Every tag read (R tags, then L_TAGS).
        cells: (row key, base, quantity) -> summarize() output plus cov_pooled_lo / cov_pooled_hi, and for R diff_pp,
            diff_lo_pp, diff_hi_pp, diff_n; quantity "frozen", "R" or a tag.
        used: Quantity -> deployments the numbers are computed on.
        no_result: (tag, base, row) without any output.
        gaps: (tag, deployment or None for the whole tag, why): expected deployments left out of a tag's common set
            and which groups lack them.
        seeds: (base, quantity) -> bootstrap seed.
    """

    block: v3.Block
    r_tags: tuple[str, ...]
    tags: tuple[str, ...]
    cells: dict[tuple[str, str, str], dict[str, float]] = field(default_factory=dict)
    used: dict[str, list[int]] = field(default_factory=dict)
    no_result: list[str] = field(default_factory=list)
    gaps: list[tuple[str, int | None, str]] = field(default_factory=list)
    seeds: dict[tuple[str, str], int] = field(default_factory=dict)

    def rec(self, spec: v3.AdminRow, base: str, quantity: str) -> dict[str, float] | None:
        """The cell of a table row (an LR-only row from the LR base)."""
        return self.cells.get((spec.key, spec.used_base(base), quantity))


def all_tags(r_tags: Sequence[str]) -> tuple[str, ...]:
    """The R tags, then L_TAGS, in order and without repeats."""
    return tuple(dict.fromkeys([*r_tags, *L_TAGS]))


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=FRAME_COLS)


def analyse(block: v3.Block, inp: Inputs, r_tags: Sequence[str], b: int = B_DEFAULT) -> Analysis:
    """frozen, R and every tag for every line of one set (see the module docstring, items 1-4).

    Args:
        block: The set.
        inp: Its frames.
        r_tags: Tags pooled into R (R_b2..R_b6).
        b: Bootstrap resamples of the reading-weighted coverage.

    Returns:
        The numbers and the completeness lines.
    """
    r_tags = tuple(r_tags)
    an = Analysis(block, r_tags, all_tags(r_tags))
    lines = lines_of()
    froz = {(s.key, base): line_rows(inp.frozen, s, base, valid=False) for s, base in lines}
    raw = {(s.key, base): {t: line_rows(inp.tags.get(t, _empty()), s, base) for t in an.tags} for s, base in lines}
    for t in an.tags:
        an.used[t] = common_deploys({kb: v[t] for kb, v in raw.items()}, inp.expected)
        empty = [(s, base) for s, base in lines if raw[(s.key, base)][t].empty]
        left = sorted(set(inp.expected) - set(an.used[t]))
        if len(empty) == len(lines):
            an.no_result.append(f"{block.name} {t}: no result for the whole segment ({len(lines)} rows, none of the {len(left)} deployments has output)")
            continue
        an.no_result += [f"{block.name} {t} · {base.upper()} · {e19._plain(s.label)}: no result" for s, base in empty]
        for d in left:
            lack = sorted({s.group for s, base in lines if len(raw[(s.key, base)][t])
                           and d not in set(map(int, raw[(s.key, base)][t]["deploy"]))})
            an.gaps.append((t, d, f"rows of group {', '.join(lack)} missing"))
    sets_r = [set(an.used[t]) for t in r_tags]
    an.used["R"] = sorted(set.intersection(*sets_r)) if sets_r else []
    ref0 = froz[(REF, cr.BASES[0])]
    an.used["frozen"] = sorted(set(map(int, ref0["deploy"]))) if len(ref0) else []
    pooled = {}
    for kb, v in raw.items():
        parts = [v[t] for t in r_tags]
        pooled[kb] = pool_blocks(parts, an.used["R"]) if parts and all(len(p) for p in parts) else _empty()
    rows_q: dict[str, dict[tuple[str, str], pd.DataFrame]] = {"frozen": froz, "R": pooled}
    rows_q |= {t: {kb: restrict(v[t], an.used[t]) for kb, v in raw.items()} for t in an.tags}
    excl: dict[str, set[int]] = {"frozen": inp.frozen_excluded,
                                 "R": set().union(*(inp.tag_excluded.get(t, set()) for t in r_tags))}
    excl |= {t: inp.tag_excluded.get(t, set()) for t in an.tags}
    for q, rq in rows_q.items():
        for base in cr.BASES:
            ref = rq.get((REF, base), _empty())
            idx = sorted(set(map(int, ref["deploy"]))) if len(ref) else []
            an.seeds[(base, q)] = seed = boot_seed(block.key, base, q)
            w = e19.boot_weights(len(idx), b, seed) if idx else None
            for s, bb in lines:
                if bb != base:
                    continue
                rows = rq[(s.key, base)]
                rec = summarize(rows, ref, s.key == REF, excl[q] if s.group in cr.OPP_SOURCE else set(),
                                inp.cf if q == "frozen" else None)
                rec["cov_pooled_lo"], rec["cov_pooled_hi"] = pooled_interval(rows, idx, w)
                if q == "R":
                    iv = er.t_interval(vo.paired_diff(rows, froz[(s.key, base)], "cov") if len(rows) else [])
                    rec |= {"diff_pp": 100.0 * iv.mean, "diff_lo_pp": 100.0 * iv.lo, "diff_hi_pp": 100.0 * iv.hi,
                            "diff_n": float(iv.n)}
                an.cells[(s.key, base, q)] = rec
    return an


# ----------------------------------------------------------------------------- checks


def check_cells_admin(results: Sequence[Analysis], cells: pd.DataFrame, fmt: str = CELLS_FMT
                      ) -> tuple[int, float, list[str]]:
    """The frozen numbers of every (set, base, row) against cells_admin.csv, value by value (NaN equals NaN).

    cells_admin.csv is written with float_format "%.10g" (paper_tables_v3.build), so a value here must equal the csv
    once written the same way.

    Returns:
        (values compared, largest absolute difference, mismatch descriptions).
    """
    n, worst, bad = 0, 0.0, []
    for an in results:
        for s, base in lines_of():
            rec = an.cells.get((s.key, base, "frozen"))
            c = cells[(cells["block"] == an.block.key) & (cells["base"] == base) & (cells["row"] == s.key)]
            if rec is None or len(c) != 1:
                bad.append(f"{an.block.key} {base} {s.key}: {0 if rec is None else 1} here, {len(c)} in cells_admin.csv")
                continue
            row = c.iloc[0]
            for mine, col in CHECK_COLS:
                a = float(rec[mine])
                o = _b(row[col]) if col == "judged" else float(row[col])
                n += 1
                if math.isnan(a) and math.isnan(o):
                    continue
                if math.isfinite(a) and math.isfinite(o):
                    worst = max(worst, abs(a - o))
                if float(fmt % a) != o:
                    bad.append(f"{an.block.key} {base} {s.key} {col}: here {a!r}, cells_admin.csv {o!r}")
    return n, worst, bad


def chunk_dirs(root: Path, tag: str, set_tag: str, group: str) -> list[Path]:
    """Chunk directories with an e20_time.json under root/<tag>/<set>/<group> (or that directory itself)."""
    d = root / tag / set_tag / group
    if (d / eto.INFO_NAME).is_file():
        return [d]
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_dir() and (p / eto.INFO_NAME).is_file())


def dkey(dataset: str, deploy: int) -> str:
    """Deployment key of e20_time.json."""
    return f"{dataset}|{cr.ADMIN_SCHEME}|{int(deploy)}"


@dataclass
class TagCheck:
    """Result of the time checks of one tag in one set.

    Attributes:
        tag: The tag.
        block: The set.
        problems: Failed checks (in this script's wording or the driver's).
        counts: Deployment -> n_cal, n_val, n_test, test_first, test_last, pairs.
        n_calls: Calls of e20_timeorder.check_dirs.
        notes: Lines that are not problems.
    """

    tag: str
    block: v3.Block
    problems: list[str] = field(default_factory=list)
    counts: dict[int, dict[str, Any]] = field(default_factory=dict)
    n_calls: int = 0
    notes: list[str] = field(default_factory=list)


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def check_tag(root: Path, tag: str, block: v3.Block, precheck: pd.DataFrame | None) -> TagCheck:
    """Run e20_timeorder.check_dirs on every combination of chunk directories (one per group) holding a deployment.

    The chunks of the three groups are cut differently, so the deployments are grouped by the tuple of directories
    holding them and check_dirs is called once per tuple; a problem naming only deployments outside the tuple's own
    is left to the call that owns them.

    Args:
        root: runs/e20_time.
        tag: The tag.
        block: The set.
        precheck: evidence/E20_precheck.csv (None: no count check).

    Returns:
        The check.
    """
    st = cr.run_tag(block.year)
    rule, blk = parse_tag(tag)
    tc = TagCheck(tag, block)
    by_dep: dict[int, dict[str, Path]] = {}
    for g in GROUPS:
        for d in chunk_dirs(root, tag, st, g):
            try:
                info = json.loads((d / eto.INFO_NAME).read_text())
            except (OSError, json.JSONDecodeError) as exc:
                tc.problems.append(f"`{_rel(d)}/{eto.INFO_NAME}` cannot be read ({exc})")
                continue
            if (info.get("rule"), info.get("block")) != (rule, blk):
                tc.problems.append(f"`{_rel(d)}`: e20_time.json has it recorded as {info.get('rule')} segment {info.get('block')}")
            fc = info.get("frozen_code_check", {})
            if fc.get("available") and not fc.get("all_match"):
                tc.problems.append(f"`{_rel(d)}`: the frozen code files do not match the sha256 recorded in E17_frozen.json")
            for k in info.get("deployments", {}):
                name, scheme, i = k.split("|")
                if name != block.dataset or scheme != cr.ADMIN_SCHEME or int(i) < cr.ADMIN_BASE:
                    continue
                if g in by_dep.get(int(i), {}):
                    tc.problems.append(f"{tag} deployment {i}: two blocks of group {g} record it")
                by_dep.setdefault(int(i), {})[g] = d
    combos: dict[tuple[Path, ...], list[int]] = {}
    for i, per in sorted(by_dep.items()):
        if set(per) != set(GROUPS):
            tc.problems.append(f"{block.name} {tag} deployment {i}: only groups {', '.join(g for g in GROUPS if g in per)} have time records")
        combos.setdefault(tuple(per[g] for g in GROUPS if g in per), []).append(i)
    for dirs, deps in combos.items():
        res = eto.check_dirs(list(dirs))
        tc.n_calls += 1
        keys = {dkey(block.dataset, i) for i in deps}
        for p in res["problems"]:
            ks = set(KEY_RE.findall(p))
            if (not ks or ks & keys) and p not in tc.problems:
                tc.problems.append(p)
        for i in deps:
            per = res["deployments"].get(dkey(block.dataset, i))
            if per:
                one = next(iter(per.values()))
                tc.counts[i] = {k: one[k] for k in ("n_cal", "n_val", "n_test", "test_first", "test_last")}
                tc.counts[i]["pairs"] = sorted({v["pairs"] for v in per.values()}, key=str)
    if precheck is not None:
        _precheck_counts(tc, precheck, st)
    return tc


def _precheck_counts(tc: TagCheck, precheck: pd.DataFrame, set_tag: str) -> None:
    cols = (f"ok_{tc.tag}", f"ncal_{tc.tag}", f"ntest_{tc.tag}")
    if not set(cols) <= set(precheck.columns):
        tc.notes.append(f"the precheck file has no columns for {tc.tag}; counts not checked")
        return
    pc = precheck[precheck["tag"].astype(str) == set_tag]
    for r in pc.to_dict("records"):
        i = int(r["deploy"])
        if not int(r[cols[0]]) or i not in tc.counts:
            continue
        got = (tc.counts[i]["n_cal"], tc.counts[i]["n_test"])
        if got != (int(r[cols[1]]), int(r[cols[2]])):
            tc.problems.append(f"{tc.block.name} {tc.tag} deployment {i}: calibration / test times {got[0]} "
                               f"/ {got[1]}, the precheck has {int(r[cols[1]])} / {int(r[cols[2]])}")


def runnable(precheck: pd.DataFrame | None, block: v3.Block, tag: str) -> set[int] | None:
    """Deployments the precheck marks runnable for a tag (None: no precheck or no column)."""
    col = f"ok_{tag}"
    if precheck is None or col not in precheck.columns:
        return None
    pc = precheck[precheck["tag"].astype(str) == cr.run_tag(block.year)]
    return {int(d) for d, ok in zip(pc["deploy"], pc[col], strict=True) if int(ok)}


# ----------------------------------------------------------------------------- tables

PANEL = {"krg": "Kriging predictor", "lr": "Linear predictor"}
MINUS, PLUS = e19.MINUS, e19.PLUS


def _has(rec: dict[str, float] | None) -> bool:
    return rec is not None and float(rec.get("n_deploy", 0.0)) > 0


def cov_cell(rec: dict[str, float] | None, diff_mark: bool = False) -> str:
    """Coverage (%, one decimal) as tab_admin.tex (bold = nominal and judged); diff_mark: minus / plus when the paired
    difference to the frozen draw is below / above 0."""
    if not _has(rec):
        return "--"
    assert rec is not None
    s = v3._cov(rec)  # type: ignore[arg-type]
    if diff_mark and s != "--":
        lo, hi = rec.get("diff_lo_pp", NAN), rec.get("diff_hi_pp", NAN)
        if math.isfinite(hi) and hi < 0.0:
            s += MINUS
        elif math.isfinite(lo) and lo > 0.0:
            s += PLUS
    return s


def ratio_cell(rec: dict[str, float] | None, is_ref: bool) -> str:
    """Ratio to GapCal as tab_admin.tex (1.00 for GapCal, -- when not judged, circle when the interval contains 1)."""
    return v3._ratio(rec, is_ref) if _has(rec) else "--"  # type: ignore[arg-type]


def _head(results: Sequence[Analysis], sub: Sequence[str]) -> list[str]:
    nb, k = len(results), len(sub)
    return [rf"\begin{{tabular}}{{@{{}}l*{{{k * nb}}}{{r}}@{{}}}}", r"\toprule",
            " & " + " & ".join(rf"\multicolumn{{{k}}}{{c}}{{{an.block.name} ({an.block.n_expected})}}"
                               for an in results) + r" \\",
            " ".join(rf"\cmidrule(lr){{{2 + k * i}-{1 + k * (i + 1)}}}" for i in range(nb)),
            "Method & " + " & ".join(list(sub) * nb) + r" \\", r"\midrule"]


def _panels(results: Sequence[Analysis], ncol: int, cells: Any) -> list[str]:
    out: list[str] = []
    for j, base in enumerate(cr.BASES):
        if j:
            out.append(r"\midrule")
        out.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{PANEL[base]}}}}} \\")
        prev = None
        for spec in ROWS:
            if prev is not None and spec.cls != prev:
                out.append(r"\addlinespace[2pt]")
            prev = spec.cls
            label = spec.label + (v3.pt.LR_MARK if spec.pred == "lr" and base != "lr" else "")
            vals = [c for an in results for c in cells(an, spec, base)]
            out.append(f"{label} & " + " & ".join(vals) + rf" \\ % {spec.method} {spec.score} [{spec.group}]")
    return out


def render_timeorder(results: Sequence[Analysis], head: Sequence[str] = ()) -> list[str]:
    """tab_timeorder.tex: rows = methods, per set [frozen coverage, R coverage, R ratio], panels KRG and LR."""
    def cells(an: Analysis, spec: v3.AdminRow, base: str) -> list[str]:
        r = an.rec(spec, base, "R")
        return [cov_cell(an.rec(spec, base, "frozen")), cov_cell(r, diff_mark=True), ratio_cell(r, spec.key == REF)]

    sub = ("Interl.", "Rolling", "Ratio")
    return [*head, *_head(results, sub), *_panels(results, 1 + len(sub) * len(results), cells), r"\bottomrule",
            r"\end{tabular}"]


def render_lag(results: Sequence[Analysis], head: Sequence[str] = ()) -> list[str]:
    """tab_timeorder_lag.tex: rows = methods, per set coverage about 1, 3, 5 months after the calibration block."""
    def cells(an: Analysis, spec: v3.AdminRow, base: str) -> list[str]:
        return [cov_cell(an.rec(spec, base, t)) for t in LAG_MONTHS]

    sub = tuple(f"{m} mo." for m in LAG_MONTHS.values())
    return [*head, *_head(results, sub), *_panels(results, 1 + len(sub) * len(results), cells), r"\bottomrule",
            r"\end{tabular}"]


# ----------------------------------------------------------------------------- csv and markdown

CSV_COLUMNS = ["set", "set_name", "dataset", "base", "row", "label", "group", "method", "score", "predictor",
               "quantity", "months", "status", "n_deploy", "n_expected", "deployments", "cov_mean", "cov_lo",
               "cov_hi", "nominal", "below85", "width_mean", "is_mean", "inf_share", "judged", "ratio_gm", "ratio_lo",
               "ratio_hi", "ratio_n", "ratio_excluded", "n_pairs", "cov_pooled", "cov_pooled_lo", "cov_pooled_hi",
               "diff_pp", "diff_lo_pp", "diff_hi_pp", "diff_n", "boot_b", "boot_seed"]


def quantities(an: Analysis) -> list[str]:
    """frozen, R, then the tags."""
    return ["frozen", "R", *an.tags]


def long_table(results: Sequence[Analysis], b: int) -> pd.DataFrame:
    """One line per set x base x row x quantity (fractions; *_pp in percentage points)."""
    out: list[dict[str, object]] = []
    for an in results:
        for s, base in lines_of():
            for q in quantities(an):
                rec = an.cells.get((s.key, base, q), {})
                out.append({"set": an.block.key, "set_name": an.block.name, "dataset": an.block.dataset,
                            "base": base, "row": s.key, "label": e19._plain(s.label), "group": s.group,
                            "method": s.method, "score": s.score, "predictor": s.predictor(base), "quantity": q,
                            "months": LAG_MONTHS.get(q, NAN), "status": "ok" if _has(rec) else "no result",
                            "n_expected": an.block.n_expected,
                            "deployments": cr.e12r._ranges(an.used.get(q, [])) if _has(rec) else "",
                            **{k: rec.get(k, NAN) for k in SUMMARY_KEYS},
                            "width_mean": rec.get("width", NAN), "is_mean": rec.get("is", NAN),
                            **{k: rec.get(k, NAN) for k in ("cov_pooled_lo", "cov_pooled_hi", "diff_pp", "diff_lo_pp",
                                                             "diff_hi_pp", "diff_n")},
                            "boot_b": b, "boot_seed": an.seeds.get((base, q), NAN)})
    return pd.DataFrame(out, columns=CSV_COLUMNS)


def _p(x: float, nd: int = 2) -> str:
    return f"{100.0 * x:.{nd}f}" if math.isfinite(x) else "—"


def _civ(rec: dict[str, float] | None, k: str = "cov") -> str:
    if not _has(rec):
        return "no result"
    assert rec is not None
    m, lo, hi = (rec[f"{k}_mean"], rec[f"{k}_lo"], rec[f"{k}_hi"]) if k == "cov" else (
        rec["cov_pooled"], rec["cov_pooled_lo"], rec["cov_pooled_hi"])
    s = _p(m) + (f" [{_p(lo)}, {_p(hi)}]" if math.isfinite(lo) else "")
    return f"**{s}**" if k == "cov" and v3._cov(rec).startswith(r"\textbf") else s  # type: ignore[arg-type]


def _ratio_md(rec: dict[str, float] | None, is_ref: bool) -> str:
    if not _has(rec):
        return "—"
    assert rec is not None
    if is_ref:
        return "1"
    if v3._unjudged(rec):  # type: ignore[arg-type]
        return "not compared (unbounded above 5%)"
    m, lo, hi = rec["ratio_gm"], rec["ratio_lo"], rec["ratio_hi"]
    if not math.isfinite(m):
        return "—"
    return f"{m:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if math.isfinite(lo) else "") + f" ({int(rec['ratio_n'])})"


def _diff_md(rec: dict[str, float] | None) -> str:
    if not _has(rec) or not math.isfinite(rec.get("diff_pp", NAN)):  # type: ignore[union-attr]
        return "—"
    assert rec is not None
    lo, hi = rec["diff_lo_pp"], rec["diff_hi_pp"]
    return f"{rec['diff_pp']:+.2f}" + (f" [{lo:+.2f}, {hi:+.2f}]" if math.isfinite(lo) else "")


def reading_lines(results: Sequence[Analysis]) -> list[str]:
    """Design 1.4 items 1 and 2, mechanically: is GapCal (KRG) nominal under R in every set."""
    spec = next(s for s in ROWS if s.key == REF)
    out: list[str] = []
    for base in cr.BASES:
        st = []
        for an in results:
            r = an.rec(spec, base, "R")
            st.append((an.block.name, None if not _has(r) or not math.isfinite(r["nominal"]) else r["nominal"] == 1.0))  # type: ignore[index]
        if any(v is None for _n, v in st):
            verdict = "cannot be judged (some groups have no R result)"
        elif all(v for _n, v in st):
            verdict = "all three groups reach the nominal level (design 1.4, item 1)" if base == "krg" else "all three groups reach the nominal level"
        else:
            verdict = ("Not reached: " + ", ".join(n for n, v in st if not v)
                       + (" (design 1.4, item 2: for the authors to decide)" if base == "krg" else ""))
        out.append(f"- GapCal under R ({'kriging' if base == 'krg' else 'LR'}): " + "; ".join(
            f"{n} {'cannot be judged' if v is None else ('reached' if v else 'not reached')}" for n, v in st) + f". {verdict}")
    return out


def report_md(results: Sequence[Analysis], checks: Sequence[TagCheck], meta: dict[str, Any]) -> list[str]:
    """Lines of E20_timeorder.md."""
    L = ["# E20 calibration times before test times: summary", "",
         f"Generated: {meta['stamp']}, command `{meta['command']}` (`code/e20_report.py`).", ""]
    L += [*meta["banners"], ""] if meta["banners"] else []
    L += ["**Added after the confirmation**: uses the confirmation data; the reading follows `plan/E20_design.md` 1.4 (written before the runs).",
          "", "## Mechanical reading (design 1.4, items 1 and 2)", "", *reading_lines(results), "",
          "## How it is computed", "",
          ("- Rows: the 13 rows of `paper_tables_v3.ADMIN_ROWS` with in_table true that do not come from the ours group (design 1.2 revision 3). All numbers come from the functions of the paper's tables: "
           "deployment-mean coverage with t 95% interval (`e17_conf_report.stats`); nominal = mean ≥ 89% and upper end of the interval ≥ 90%; unbounded share = mean over deployments of the share of unbounded "
           f"pairs; above {100 * vo.INF_SHARE_MAX:.0f}%, or with a non-finite interval score, the interval score is not compared (`paper_tables_v3.rule_stats`); interval-score ratio = geometric mean of the "
           f"per-deployment interval-score ratios (over bounded pairs) with the t 95% interval of the logs (`e17_conf_report.ratio`); deployments whose target sets differ are left out of a competitor's pairing."),
          ("- Frozen rule: the outputs of the confirmation stage (calibration and test times interleaved), checked value by value against `cells_admin.csv`."),
          (f"- R: per deployment the test pairs of {', '.join(results[0].r_tags) if results else ''} are pooled (coverage and unbounded share weighted by pairs, interval score and width weighted by bounded "
           "pairs), then summarised over deployments as above; only deployments for which these segments are complete for every row are used, the others are listed below. A deployment excluded from the "
           "pairing in any segment is left out of the competitors' R pairing. R − frozen = mean of the per-deployment difference of the coverages under the two rules, with t 95% interval (percentage points)."),
          (f"- Coverage pooled over readings = Σ n·cov / Σ n; the 95% interval is the percentile interval of a deployment bootstrap (B = {meta['b']}, "
           f"one set of draws for all rows of the same data, predictor and quantity, seed `zlib.crc32(\"e20|<set>|<predictor>|<quantity>\") % 2**32`)."),
          "- Per segment: every segment of R is computed separately; L: R_b2, L_b4, L_b6 = about 1, 3, 5 months after the end of the calibration segment (segment length 730 or 732 hours, not calendar months).",
          ("- Tables: `tab_timeorder.tex` (Interl. = coverage of the frozen rule, "
           "Rolling = coverage of R, Ratio = interval-score ratio of R), "
           "`tab_timeorder_lag.tex` (1, 3, 5 months). Bold = at the nominal level "
           "with unbounded share not above 5%; Ratio written -- = not compared; "
           "$^{\\circ}$ = ratio interval contains 1; $^{-}$ / $^{+}$ after Rolling = "
           "the interval of R − frozen lies entirely below / above 0; $^{\\ast}$ = row "
           "with LR only (the kriging column uses the LR numbers)."), "",
          "## Inputs read", "", *meta["reads"], "", "## Checks", "", *meta["checks"], ""]
    for an in results:
        for base in cr.BASES:
            L += [f"## {an.block.name} · {'kriging' if base == 'krg' else 'LR'}", "",
                  (f"Frozen rule {len(an.used.get('frozen', []))} deployments; R {len(an.used.get('R', []))}"
                   f" ({cr.e12r._ranges(an.used.get('R', []))}); expected {an.block.n_expected}."), "",
                  ("| method | frozen: coverage % [95%] | R: coverage % [95%] | R − "
                   "frozen, percentage points [95%] | R unbounded % | R "
                   "interval-score ratio [95%] (pairs) | R pooled over readings % "
                   "[95%] | frozen pooled over readings % |"),
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for s in ROWS:
                if s.pred == "lr" and base != "lr":
                    continue
                f, r = an.rec(s, base, "frozen"), an.rec(s, base, "R")
                L.append(f"| {e19._plain(s.label)} | {_civ(f)} | {_civ(r)} | {_diff_md(r)} | "
                         f"{_p(r['inf_share']) if _has(r) else '—'} | {_ratio_md(r, s.key == REF)} | "  # type: ignore[index]
                         f"{_civ(r, 'pooled')} | {_civ(f, 'pooled')} |")
            rt = [t for t in an.tags if t.startswith("R_")]
            L += ["", "R by segment (mean deployment coverage %, bold = at the nominal level):", "",
                  "| method | " + " | ".join(f"{t} ({len(an.used.get(t, []))})" for t in rt) + " |",
                  "|---|" + "---:|" * len(rt)]
            for s in ROWS:
                if s.pred == "lr" and base != "lr":
                    continue
                L.append(f"| {e19._plain(s.label)} | " + " | ".join(_civ(an.rec(s, base, t)) for t in rt) + " |")
            L += ["", "L: about 1, 3, 5 months after the end of the calibration segment (mean deployment coverage % [95%]):", "",
                  "| method | " + " | ".join(f"about {m} months ({t}, {len(an.used.get(t, []))})" for t, m in LAG_MONTHS.items())
                  + " |", "|---|---:|---:|---:|"]
            for s in ROWS:
                if s.pred == "lr" and base != "lr":
                    continue
                L.append(f"| {e19._plain(s.label)} | " + " | ".join(_civ(an.rec(s, base, t)) for t in LAG_MONTHS) + " |")
            L.append("")
    return L


# ----------------------------------------------------------------------------- main


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else ROOT / p


def _under(p: Path, tops: Sequence[str]) -> bool:
    r = p.resolve()
    return any(r == (ROOT / t).resolve() or (ROOT / t).resolve() in r.parents for t in tops)


def check_lines(checks: Sequence[TagCheck], results: Sequence[Analysis], precheck: pd.DataFrame | None
                ) -> tuple[list[str], list[str]]:
    """(md lines of the time checks and the completeness, problems that block the report)."""
    lines: list[str] = []
    problems: list[str] = []
    for tc in checks:
        c = tc.counts
        if c:
            nc = cr.e12r._ranges(sorted({int(v["n_cal"]) for v in c.values()}))
            nt = cr.e12r._ranges(sorted({int(v["n_test"]) for v in c.values()}))
            lines.append(f"- {tc.block.name} {tc.tag}: {len(c)} deployments with time records ({cr.e12r._ranges(sorted(c))}), "
                         f"check_dirs called {tc.n_calls} times; calibration times per deployment {nc}, test times {nt}; "
                         + ("passed" if not tc.problems else f"did not pass: {len(tc.problems)}"))
        else:
            lines.append(f"- {tc.block.name} {tc.tag}: no time records")
        lines += [f"  - {x}" for x in tc.notes]
        problems += tc.problems
    for an in results:
        skipped: dict[str, list[int]] = {}
        grouped: dict[tuple[str, str], list[int]] = {}
        for t, d, why in an.gaps:
            ok = runnable(precheck, an.block, t)
            if d is None:
                problems.append(f"{an.block.name} {t}: {why}")
            elif ok is not None and d not in ok:
                skipped.setdefault(t, []).append(d)  # not runnable by the precheck: not a gap
            else:
                grouped.setdefault((t, why), []).append(d)
        problems += [f"{an.block.name} {t} deployment {cr.e12r._ranges(ds)}: {why}" for (t, why), ds in grouped.items()]
        lines += [f"- {an.block.name} {t}: precheck marks deployments that cannot be run: {cr.e12r._ranges(ds)} (not counted as missing)" for t, ds in skipped.items()]
        problems += an.no_result
    return lines, list(dict.fromkeys(problems))


def main(argv: Sequence[str] | None = None) -> int:
    """Read, check, write the md, csv and the two tables.

    Returns:
        0; 1 incomplete or a failed check without --allow-incomplete (nothing written); 2 bad options; 3 the frozen
        numbers differ from cells_admin.csv (nothing written).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--runs-root", type=Path, default=Path("runs/e20_time"))
    p.add_argument("--conf-runs", type=Path, default=Path("runs/e17_conf"))
    p.add_argument("--frozen", type=Path, default=Path("evidence/E17_frozen.json"))
    p.add_argument("--cells-admin", type=Path, default=Path("paper/tables/v3/cells_admin.csv"))
    p.add_argument("--precheck", type=Path, default=Path("evidence/E20_precheck.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("evidence"))
    p.add_argument("--tables-dir", type=Path, default=Path("paper/tables/v3"))
    p.add_argument("--b", type=int, default=B_DEFAULT)
    p.add_argument("--r-blocks", type=int, nargs="+", default=list(R_BLOCKS_DEFAULT),
                   help="test only: blocks pooled into R (default 2 3 4 5 6)")
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = list(argv) if argv is not None else sys.argv[1:]
    command = "code/e20_report.py" + (" " + shlex.join(args) if args else "")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    test_only = tuple(sorted(set(a.r_blocks))) != R_BLOCKS_DEFAULT
    if any(b not in R_BLOCKS_DEFAULT for b in a.r_blocks):
        logger.error("--r-blocks must lie in %s", R_BLOCKS_DEFAULT)
        return 2
    out_md, out_csv = _abs(a.out_dir) / "E20_timeorder.md", _abs(a.out_dir) / "E20_timeorder.csv"
    tabs = {"tab_timeorder.tex": _abs(a.tables_dir) / "tab_timeorder.tex",
            "tab_timeorder_lag.tex": _abs(a.tables_dir) / "tab_timeorder_lag.tex"}
    if test_only and any(_under(x, ("evidence", "paper")) for x in (out_md, out_csv, *tabs.values())):
        logger.error("--r-blocks is test only: outputs may not go under evidence/ or paper/")
        return 2
    r_tags = tuple(tag_of("R", b) for b in sorted(set(a.r_blocks)))
    frozen = json.loads(_abs(a.frozen).read_text())
    pre_path = _abs(a.precheck)
    precheck = pd.read_csv(pre_path) if pre_path.is_file() else None
    results: list[Analysis] = []
    checks: list[TagCheck] = []
    reads: list[str] = []
    for blk in BLOCKS:
        inp = load_inputs(blk, frozen, _abs(a.runs_root), _abs(a.conf_runs), all_tags(r_tags))
        reads += inp.reads
        results.append(analyse(blk, inp, r_tags, a.b))
        checks += [check_tag(_abs(a.runs_root), t, blk, precheck) for t in all_tags(r_tags)]
        logger.info("%s done", blk.name)
    n, worst, bad = check_cells_admin(results, pd.read_csv(_abs(a.cells_admin)))
    if bad:
        for x in bad[:20]:
            logger.error("%s", x)
        logger.error("frozen numbers differ from %s in %d of %d values; nothing written", a.cells_admin, len(bad), n)
        return 3
    clines, problems = check_lines(checks, results, precheck)
    if problems and not a.allow_incomplete:
        for x in problems[:40]:
            logger.error("%s", x)
        logger.error("%d problems (incomplete outputs or failed checks); nothing written (--allow-incomplete)",
                     len(problems))
        return 1
    banners = ([cr.TEST_BANNER + f": R pools only {', '.join(r_tags)}"] if test_only else [])
    banners += [cr.INCOMPLETE_BANNER + f": {len(problems)} problem(s), see 'Checks'"] if problems else []
    checks_md = [(f"- Frozen-rule numbers against `{cr.rel(_abs(a.cells_admin))}`: {n} values compared, identical "
                  f"value by value as written in that file ({CELLS_FMT}), largest unrounded difference {worst:.2e}"),
                 "- Pre-check: " + (f"`{cr.rel(pre_path)}`" if precheck is not None else "no pre-check file, counts not checked"),
                 *clines, "", "### Problems (missing deployments, no result, failed checks)", "", *([f"- {x}" for x in problems] or ["- none"])]
    meta = {"stamp": stamp, "command": command, "banners": banners, "reads": reads, "checks": checks_md, "b": a.b}
    out_md.parent.mkdir(parents=True, exist_ok=True)
    long_table(results, a.b).to_csv(out_csv, index=False)
    out_md.write_text("\n".join(report_md(results, checks, meta)) + "\n", encoding="utf-8")
    nr = "; ".join(f"{an.block.name} R {len(an.used.get('R', []))}/{an.block.n_expected}" for an in results)
    head = [f"% generated {stamp} by: {command}",
            "% added after the confirmation (confirmation data); evidence/E20_timeorder.md",
            *([f"% {x.replace('**', '')}" for x in banners]),
            ("% bold = nominal (mean >= 89%, t 95% upper >= 90%) and at most 5% unbounded pairs; Ratio = R interval "
             "score / GapCal's, geometric mean over deployments, circle: 95% interval contains 1, --: more than 5% "
             "unbounded; $^{\\ast}$ linear predictor only")]
    _write(tabs["tab_timeorder.tex"], render_timeorder(results, [
        *head, ("% Interl. = frozen interleaved draw (= Cov. of tab_admin*.tex); Rolling = rule R (calibration on "
                "the previous block, test on the block, five blocks pooled per deployment); minus/plus: paired R - "
                "frozen coverage difference, t 95% interval below/above 0"), f"% deployments pooled under R: {nr}"]))
    nl = "; ".join(f"{an.block.name} " + ", ".join(f"{t} {len(an.used.get(t, []))}" for t in LAG_MONTHS)
                   for an in results)
    _write(tabs["tab_timeorder_lag.tex"], render_lag(results, [
        *head, ("% calibrated once on block 1; tested on block 2 (R_b2), 4 (L_b4), 6 (L_b6): about 1, 3, 5 "
                "months after the calibration block (blocks of 730 or 732 hours, not calendar months)"),
        f"% deployments: {nl}"]))
    logger.info("wrote %s, %s, %s", out_md, out_csv, ", ".join(map(str, tabs.values())))
    return 0


def _write(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
