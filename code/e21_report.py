"""E21 report: hyperparameter sensitivity of GapCal on the development data (plan/E20_design.md 2 and 2.1).

Read only, nothing is run. Development data only (AQI-437 leave-one-city 40, AQS 2023 leave-one-state 44, AURN 2023
leave-one-region 12: the dev blocks of paper_tables_v3.BLOCKS), both predictors, the GapCal line only (group e17fam,
variant gam_t_global_f01; paper_tables_v3.MSTAR).

Inputs:
* --runs-root (default runs/e21_sens): <setting>/<chunk>/ of code/e21_sens.py (cloud/make_jobs_e20.py; one deployment
  per chunk). Settings: e21_sens.one_at_a_time() without the frozen one (cal050, cal025, fam050, fam025, iter050,
  iter200, depthm1, depthp1, nbr050, nbr200). (AURN, fam025) is not run (design 2.1 item 1): its cell stays empty and
  is noted; a directory for it, if any, is not read.
* --frozen-runs (default runs/e17_dev/fam): the frozen setting, run on the same cloud machine (design 2.1 item 5).

Per block x base x setting, with the functions of the paper's tables (e17_conf_report.load_group with the profile of
paper_tables_v3.load_dev_block, rows_of, stats, ratio; paper_tables_v3.rule_stats):
* deployment-mean coverage, t 95% interval, nominal (mean >= 89% and upper end >= 90%), share below 85%, unbounded share
  and judged (<= 5%);
* the paired interval-score ratio setting / frozen per deployment (geometric mean, t 95% interval of the logs) and the
  paired coverage difference setting - frozen (t 95% interval, percentage points), on the common deployments;
* failed deployments (failures.csv and e21_sens.json) and missing ones (neither output nor failure);
* the quantities used, from e21_sens.json (calibration times, family masks used of stored, iteration cap and the mean
  number of boosting iterations of the base, leaves, neighbours of both sides, pseudo-units); for the frozen setting
  from deploy.csv of --frozen-runs and e21_sens.frozen_values().
Checks: every e21_sens.json has the directory's tag and the variant; every deployment of deploy.csv has an entry whose
calibration and mask counts equal deploy.csv. The reading of design 2 is written first: are the nominal verdicts the
same as under the frozen setting, and is every ratio within 0.95-1.05 (which are not).

Missing outputs or a failed check: exit 1 and nothing written, unless --allow-incomplete (outputs marked INCOMPLETE).

Outputs: --out-dir/E21_sens.md and .csv (one line per block x base x setting), --tables-dir/tab_sens.tex (rows =
settings; per block Cov. and the ratio to the frozen setting; panels kriging and linear predictor). Marks as
tab_admin.tex: bold = nominal and judged; circle = the ratio interval contains 1; -- = not judged (more than 5%
unbounded) or no result; empty = not run.

Run after the pull (from the project root):
    .venv/bin/python -I code/e21_report.py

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
from typing import Any

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e20_report as e20r
import e21_sens as e21
import paper_tables_v3 as v3

__all__ = ["BAND", "BLOCKS", "SETTINGS", "SKIP", "Cell", "Usage", "analyse_block", "check_cells_admin", "label_of",
           "long_table", "main", "reading_line", "render_sens", "usage_frozen", "usage_setting"]

logger = logging.getLogger(__name__)

cr = v3.cr
vo = v3.vo
er = cr.er
NAN = float("nan")
FROZEN = "frozen"
VARIANT = v3.MSTAR.variant  # gam_t_global_f01
GROUP = v3.MSTAR.admin_group  # e17fam
BAND = (0.95, 1.05)  # design 2: expected ratio range
BLOCKS: tuple[v3.Block, ...] = tuple(b for b in v3.BLOCKS if b.dev)  # AQI-437, AQS 2023, AURN 2023
SETTINGS: tuple[e21.Setting, ...] = tuple(e21.one_at_a_time()[1:])  # the ten one-at-a-time settings
SKIP: frozenset[tuple[str, str]] = frozenset({("aurn_pm25", "fam025")})  # design 2.1 item 1 (= make_jobs_e20.E21_SKIP)
QUANTITY = {"cal_times": "calibration times", "family": "family size", "gbm_iter": "iteration limit", "gbm_depth": "leaves",
            "neighbours": "neighbors"}
FRACTION = {0.5: "half", 0.25: "quarter"}


def label_of(s: e21.Setting) -> str:
    """Row label of a setting (LaTeX); the values used come from e21_sens itself."""
    ch = s.changed()
    if not ch:
        return "Frozen setting"
    q = ch[0]
    if q == "cal_times":
        return f"Calibration times, {FRACTION.get(s.cal_frac, s.cal_frac)}"
    if q == "family":
        return f"Regions in the family, {FRACTION.get(s.fam_frac, s.fam_frac)}"
    if q == "gbm_iter":
        return f"Iteration cap {e21.gbm_params(s)['max_iter']}"
    if q == "gbm_depth":
        return f"Leaves {e21.gbm_params(s)['max_leaf_nodes']}"
    return f"Neighbors {e21.k_feat(s)}"


def all_settings() -> tuple[e21.Setting, ...]:
    """The frozen setting, then SETTINGS."""
    return (e21.Setting(), *SETTINGS)


def _profile(block: v3.Block) -> cr.Profile:
    """The profile of paper_tables_v3.load_dev_block (administrative split only)."""
    return cr.Profile(block.name, block.dataset, "admin", block.unit, (), ())


def dataset_dirs(root: Path, dataset: str) -> list[Path]:
    """Chunk directories <dataset>_* under root (root itself if it is one)."""
    if root.name.startswith(dataset + "_"):
        return [root]
    return sorted(p for p in root.glob(f"{dataset}_*") if p.is_dir()) if root.is_dir() else []


def _ranges(values: Sequence[int]) -> str:
    return cr.e12r._ranges(values)


# ----------------------------------------------------------------------------- reading


@dataclass
class Usage:
    """Quantities used by one setting in one block (one entry per deployment, summarised).

    Attributes:
        n_cal: Calibration times used per deployment.
        fam_used: Family masks used per deployment.
        fam_stored: Family masks stored per deployment.
        iter_cap: Iteration caps of the scale GBM.
        iter_mean: Base -> mean over deployments of the mean boosting iterations.
        leaves: Leaf counts of the scale GBM.
        k_units: Neighbours on the pseudo-unit side.
        k_targets: Neighbours on the target side.
        n_pseudo: Pseudo-units per deployment.
        problems: Failed checks.
    """

    n_cal: list[int] = field(default_factory=list)
    fam_used: list[int] = field(default_factory=list)
    fam_stored: list[int] = field(default_factory=list)
    iter_cap: list[int] = field(default_factory=list)
    iter_mean: dict[str, float] = field(default_factory=dict)
    leaves: list[int] = field(default_factory=list)
    k_units: list[int] = field(default_factory=list)
    k_targets: list[int] = field(default_factory=list)
    n_pseudo: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _read_deploy(dirs: Sequence[Path], dataset: str) -> pd.DataFrame:
    parts = [pd.read_csv(d / "deploy.csv") for d in dirs if (d / "deploy.csv").is_file()]
    if not parts:
        return pd.DataFrame()
    dep = pd.concat(parts, ignore_index=True)
    dep = dep[(dep["dataset"].astype(str) == dataset) & (dep["scheme"].astype(str) == cr.ADMIN_SCHEME)
              & (dep["deploy"].astype(np.int64) >= cr.ADMIN_BASE)]
    return dep.drop_duplicates(["dataset", "scheme", "deploy"])


def _mean_iter(dep: pd.DataFrame | list[dict[str, Any]], base: str) -> float:
    if isinstance(dep, pd.DataFrame):
        x = dep[f"gbm_raw_iter_{base}"].to_numpy(dtype=np.float64) if len(dep) else np.array([])
    else:
        x = np.array([float(e["gbm_raw_iter_mean"][base]) for e in dep], dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else NAN


def usage_frozen(dirs: Sequence[Path], dataset: str) -> Usage:
    """Quantities of the frozen setting: deploy.csv of --frozen-runs and e21_sens.frozen_values()."""
    fv = e21.frozen_values()
    dep = _read_deploy(dirs, dataset)
    u = Usage()
    if dep.empty:
        return u
    n = len(dep)
    u.n_cal = [int(x) for x in dep["n_cal"]]
    u.fam_used = u.fam_stored = [int(x) for x in dep["n_masks"]]
    u.iter_cap, u.leaves = [int(fv["gbm_params"]["max_iter"])] * n, [int(fv["gbm_params"]["max_leaf_nodes"])] * n
    u.k_units, u.k_targets = [int(fv["k_feat_units"])] * n, [int(fv["k_feat_targets"])] * n
    u.n_pseudo = [int(x) for x in dep["n_pseudo_units"]]
    u.iter_mean = {b: _mean_iter(dep, b) for b in cr.BASES}
    return u


def usage_setting(dirs: Sequence[Path], dataset: str, tag: str) -> tuple[Usage, dict[int, str]]:
    """Quantities of a setting from e21_sens.json, checked against the tag, the variant and deploy.csv.

    Args:
        dirs: Chunk directories of the setting and dataset.
        dataset: Dataset name.
        tag: The setting's tag (the directory name).

    Returns:
        (usage, failures recorded in e21_sens.json: deployment -> error).
    """
    u = Usage()
    fails: dict[int, str] = {}
    entries: list[dict[str, Any]] = []
    for d in dirs:
        p = d / e21.INFO_NAME
        if not p.is_file():
            u.problems.append(f"`{cr.rel(d)}`: no {e21.INFO_NAME}")
            continue
        try:
            info = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            u.problems.append(f"`{cr.rel(p)}` cannot be read ({exc})")
            continue
        if info.get("tag") != tag or info.get("variant") != VARIANT:
            u.problems.append(f"`{cr.rel(p)}`: setting {info.get('tag')}, variant {info.get('variant')}, should be {tag}, {VARIANT}")
        dep = _read_deploy([d], dataset)
        rows = {int(r["deploy"]): r for r in dep.to_dict("records")}
        recs = info.get("deployments", {})
        for k, e in recs.items():
            name, scheme, i = k.split("|")
            if name != dataset or scheme != cr.ADMIN_SCHEME or int(i) < cr.ADMIN_BASE:
                continue
            r = rows.get(int(i))
            if r is None:
                u.problems.append(f"`{cr.rel(d)}` deployment {i}: record in e21_sens.json, none in deploy.csv")
            elif (int(e["n_cal_used"]), int(e["n_fam_used"])) != (int(r["n_cal"]), int(r["n_masks"])):
                u.problems.append(f"`{cr.rel(d)}` deployment {i}: e21_sens.json records calibration {e['n_cal_used']}, "
                                  f"family {e['n_fam_used']}, deploy.csv has {r['n_cal']}, {r['n_masks']}")
            entries.append(e)
        for i in sorted(set(rows) - {int(k.split("|")[2]) for k in recs if k.split("|")[0] == dataset}):
            u.problems.append(f"`{cr.rel(d)}` deployment {i}: in deploy.csv, no record in e21_sens.json")
        for k, err in info.get("failures", {}).items():
            name, _scheme, i = k.split("|")
            if name == dataset and int(i) >= cr.ADMIN_BASE:
                fails[int(i)] = str(err)
    u.n_cal = [int(e["n_cal_used"]) for e in entries]
    u.fam_used = [int(e["n_fam_used"]) for e in entries]
    u.fam_stored = [int(e["n_fam_stored"]) for e in entries]
    u.iter_cap = [int(e["gbm_max_iter"]) for e in entries]
    u.leaves = [int(e["gbm_max_leaf_nodes"]) for e in entries]
    u.k_units = sorted({int(k) for e in entries for k in e["k_feat_units"]})
    u.k_targets = sorted({int(k) for e in entries for k in e["k_feat_targets"]})
    u.n_pseudo = [int(e["n_pseudo_units"]) for e in entries]
    u.iter_mean = {b: _mean_iter(entries, b) for b in cr.BASES}
    return u, fails


# ----------------------------------------------------------------------------- numbers


@dataclass
class Cell:
    """GapCal under one setting in one block and base.

    Attributes:
        block: The block.
        base: krg or lr.
        setting: The setting.
        status: ok, not run (design 2.1 item 1) or no result.
        stats: e20_report.summarize (ratio = setting / frozen) plus diff_pp, diff_lo_pp, diff_hi_pp, diff_n.
        usage: Quantities used.
        failed: Deployment -> error.
        missing: Deployments with neither output nor failure.
    """

    block: v3.Block
    base: str
    setting: e21.Setting
    status: str
    stats: dict[str, float] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
    failed: dict[int, str] = field(default_factory=dict)
    missing: list[int] = field(default_factory=list)

    @property
    def tag(self) -> str:
        """The setting's tag."""
        return self.setting.tag()


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=[*vo.COLUMNS, "split"])


def _rows(g: cr.GroupRuns, base: str) -> pd.DataFrame:
    return cr.rows_of(g.frame, "admin", base, GROUP, VARIANT) if len(g.frame) else _empty()


def analyse_block(block: v3.Block, runs_root: Path, frozen_runs: Path) -> tuple[list[Cell], list[str], list[str]]:
    """Every setting of one block under both bases.

    Args:
        block: A development block.
        runs_root: runs/e21_sens.
        frozen_runs: runs/e17_dev/fam.

    Returns:
        (cells in all_settings() x BASES order, read lines, problems).
    """
    prof = _profile(block)
    fdirs = dataset_dirs(frozen_runs, block.dataset)
    gf = cr.load_group(GROUP, fdirs, False, prof)
    froz = {b: _rows(gf, b) for b in cr.BASES}
    expected = sorted(set(map(int, froz[cr.BASES[0]]["deploy"]))) if len(froz[cr.BASES[0]]) else []
    reads = [f"- {block.name} frozen setting `{cr.rel(frozen_runs)}`: {len(fdirs)} blocks, {len(expected)} deployments"]
    problems: list[str] = []
    if len(expected) != block.n_expected:
        problems.append(f"{block.name}: the frozen setting has {len(expected)} deployments, expected {block.n_expected}")
    uf = usage_frozen(fdirs, block.dataset)
    cells: list[Cell] = []
    for s in all_settings():
        tag = s.tag()
        if (block.dataset, tag) in SKIP:
            dirs = dataset_dirs(runs_root / tag, block.dataset)
            reads.append(f"- {block.name} {tag}: not run by design 2.1, item 1" + (f" ({len(dirs)} block in the directory, not read)" if dirs else ""))
            cells += [Cell(block, b, s, "not run") for b in cr.BASES]
            continue
        if tag == FROZEN:
            g, usage, fails = gf, uf, {}
        else:
            dirs = dataset_dirs(runs_root / tag, block.dataset)
            g = cr.load_group(GROUP, dirs, False, prof)
            usage, fails = usage_setting(dirs, block.dataset, tag)
            for r in g.failures.to_dict("records"):
                fails.setdefault(int(r["deploy"]), str(r.get("error", "")))
            reads.append(f"- {block.name} {tag}: {len(dirs)} blocks, {len(g.deploys.get('admin', set()))} deployments"
                         + (f", failed {_ranges(sorted(fails))}" if fails else ""))
            problems += [f"{block.name} {tag}: {x}" for x in usage.problems]
        for b in cr.BASES:
            rows = _rows(g, b)
            have = set(map(int, rows["deploy"])) if len(rows) else set()
            failed = {d: e for d, e in sorted(fails.items()) if d not in have}
            missing = sorted(set(expected) - have - set(failed))
            if not have:
                cells.append(Cell(block, b, s, "no result", {}, usage, failed, missing))
                problems.append(f"{block.name} {tag} · {b.upper()}: no result")
                continue
            st = e20r.summarize(rows, froz[b], tag == FROZEN, set())
            iv = er.t_interval(vo.paired_diff(rows, froz[b], "cov"))
            st |= {"diff_pp": 100.0 * iv.mean, "diff_lo_pp": 100.0 * iv.lo, "diff_hi_pp": 100.0 * iv.hi,
                   "diff_n": float(iv.n)}
            cells.append(Cell(block, b, s, "ok", st, usage, failed, missing))
            if missing:
                problems.append(f"{block.name} {tag} · {b.upper()}: missing deployment {_ranges(missing)} (neither output nor failure record)")
    return cells, reads, list(dict.fromkeys(problems))


def check_cells_admin(cells: Sequence[Cell], admin: pd.DataFrame) -> tuple[int, list[str]]:
    """The frozen setting's GapCal numbers against the GapCal rows of the development blocks of cells_admin.csv."""
    n, bad = 0, []
    for c in cells:
        if c.tag != FROZEN or c.status != "ok":
            continue
        r = admin[(admin["block"] == c.block.key) & (admin["base"] == c.base) & (admin["row"] == e20r.REF)]
        if len(r) != 1:
            bad.append(f"{c.block.key} {c.base}: {len(r)} GapCal rows in cells_admin.csv")
            continue
        for mine, col in e20r.CHECK_COLS:
            a = float(c.stats[mine])
            o = e20r._b(r.iloc[0][col]) if col == "judged" else float(r.iloc[0][col])
            n += 1
            if not (math.isnan(a) and math.isnan(o)) and float(e20r.CELLS_FMT % a) != o:
                bad.append(f"{c.block.key} {c.base} {col}: here {a!r}, cells_admin.csv {o!r}")
    return n, bad


def _frozen_of(cells: Sequence[Cell], c: Cell) -> Cell | None:
    return next((x for x in cells if x.block.key == c.block.key and x.base == c.base and x.tag == FROZEN), None)


def reading_line(cells: Sequence[Cell]) -> list[str]:
    """The reading of design 2: verdicts unchanged? every ratio within BAND? (which are not)."""
    changed, outside, nores, undecided = [], [], [], []
    n = 0
    for c in cells:
        if c.tag == FROZEN or c.status == "not run":
            continue
        name = f"{c.block.name} · {c.base.upper()} · {c.tag}"
        if c.status != "ok":
            nores.append(name)
            continue
        n += 1
        f = _frozen_of(cells, c)
        fn = f.stats.get("nominal", NAN) if f is not None and f.status == "ok" else NAN
        if not (math.isfinite(fn) and math.isfinite(c.stats["nominal"])):
            undecided.append(name)  # fewer than 2 deployments on one side: no verdict
        elif c.stats["nominal"] != fn:
            changed.append(f"{name} (frozen {_yn(fn)} → {_yn(c.stats['nominal'])})")
        r = c.stats["ratio_gm"]
        if not (math.isfinite(r) and BAND[0] <= r <= BAND[1]):
            outside.append(f"{c.block.name} · {c.base.upper()} · {c.tag} ({r:.3f})")
    skipped = sorted({f"{c.block.name} {c.tag}" for c in cells if c.status == "not run"})
    n_dec = n - len(undecided)
    return [f"**Reading (design 2, written before the runs)**: of {n} cells, the verdict 'at the nominal level': "
            + (f"cells that can be judged: {n_dec}, all the same as the frozen setting" if not changed else f"cells changed: {len(changed)}: " + "; ".join(changed))
            + "; interval-score ratio (relative to the frozen setting) " + (f"all within {BAND[0]}–{BAND[1]}" if not outside else
                                         f"cells outside {BAND[0]}–{BAND[1]}: {len(outside)}: " + "; ".join(outside))
            + "." + (f" Verdict cannot be judged (fewer than 2 deployments): {'; '.join(undecided)}." if undecided else "")
            + (f" Not run: {', '.join(skipped)} (design 2.1, item 1)." if skipped else "")
            + (f" No result: {'; '.join(nores)}." if nores else "")]


def _yn(v: float) -> str:
    return "reached" if v == 1.0 else ("not reached" if v == 0.0 else "cannot be judged")


# ----------------------------------------------------------------------------- outputs


def render_sens(cells: Sequence[Cell], head: Sequence[str] = ()) -> list[str]:
    """tab_sens.tex: rows = settings, per block Cov. and Ratio (to the frozen setting), panels KRG and LR."""
    nb = len(BLOCKS)
    ncol = 1 + 2 * nb
    out = [*head, rf"\begin{{tabular}}{{@{{}}l*{{{2 * nb}}}{{r}}@{{}}}}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{b.name} ({b.n_expected})}}" for b in BLOCKS) + r" \\",
           " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(nb)),
           "Setting & " + " & ".join(["Cov.", "Ratio"] * nb) + r" \\", r"\midrule"]
    by = {(c.block.key, c.base, c.tag): c for c in cells}
    for j, base in enumerate(cr.BASES):
        if j:
            out.append(r"\midrule")
        out.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{e20r.PANEL[base]}}}}} \\")
        prev = None
        for s in all_settings():
            q = (s.changed() or [FROZEN])[0]
            if prev is not None and q != prev:
                out.append(r"\addlinespace[2pt]")
            prev = q
            vals: list[str] = []
            for b in BLOCKS:
                c = by.get((b.key, base, s.tag()))
                if c is None or c.status == "not run":
                    vals += ["", ""]
                elif c.status != "ok":
                    vals += ["--", "--"]
                else:
                    vals += [e20r.cov_cell(c.stats), e20r.ratio_cell(c.stats, s.tag() == FROZEN)]
            out.append(f"{label_of(s)} & " + " & ".join(vals) + rf" \\ % {s.tag()}")
    return [*out, r"\bottomrule", r"\end{tabular}"]


CSV_COLUMNS = ["block", "block_name", "dataset", "base", "setting", "quantity", "label", "status", "n_expected",
               "n_deploy", "n_failed", "failed", "n_missing", "missing", "cov_mean", "cov_lo", "cov_hi", "nominal",
               "nominal_frozen", "nominal_same", "below85", "inf_share", "judged", "is_mean", "ratio_gm", "ratio_lo",
               "ratio_hi", "ratio_n", "ratio_in_band", "diff_pp", "diff_lo_pp", "diff_hi_pp", "diff_n", "n_cal_used",
               "n_fam_used", "n_fam_stored", "gbm_max_iter", "gbm_iter_mean", "gbm_leaves", "k_feat_units",
               "k_feat_targets", "n_pseudo_units"]


def _rg(x: Sequence[int]) -> str:
    return _ranges(sorted(set(x))) if len(x) else ""


def long_table(cells: Sequence[Cell]) -> pd.DataFrame:
    """One line per block x base x setting."""
    out = []
    for c in cells:
        st, u = c.stats, c.usage
        f = _frozen_of(cells, c)
        fn = f.stats.get("nominal", NAN) if f is not None and f.status == "ok" else NAN
        r = st.get("ratio_gm", NAN)
        out.append({"block": c.block.key, "block_name": c.block.name, "dataset": c.block.dataset, "base": c.base,
                    "setting": c.tag, "quantity": (c.setting.changed() or [FROZEN])[0],
                    "label": label_of(c.setting), "status": c.status, "n_expected": c.block.n_expected,
                    "n_deploy": st.get("n_deploy", 0.0), "n_failed": len(c.failed), "failed": _rg(list(c.failed)),
                    "n_missing": len(c.missing), "missing": _rg(c.missing),
                    **{k: st.get(k, NAN) for k in ("cov_mean", "cov_lo", "cov_hi", "nominal")}, "nominal_frozen": fn,
                    "nominal_same": (float(st["nominal"] == fn) if c.status == "ok" else NAN),
                    **{k: st.get(k, NAN) for k in ("below85", "inf_share", "judged")}, "is_mean": st.get("is", NAN),
                    **{k: st.get(k, NAN) for k in ("ratio_gm", "ratio_lo", "ratio_hi", "ratio_n")},
                    "ratio_in_band": float(BAND[0] <= r <= BAND[1]) if math.isfinite(r) else NAN,
                    **{k: st.get(k, NAN) for k in ("diff_pp", "diff_lo_pp", "diff_hi_pp", "diff_n")},
                    "n_cal_used": _rg(u.n_cal), "n_fam_used": _rg(u.fam_used), "n_fam_stored": _rg(u.fam_stored),
                    "gbm_max_iter": _rg(u.iter_cap), "gbm_iter_mean": u.iter_mean.get(c.base, NAN),
                    "gbm_leaves": _rg(u.leaves), "k_feat_units": _rg(u.k_units), "k_feat_targets": _rg(u.k_targets),
                    "n_pseudo_units": _rg(u.n_pseudo)})
    return pd.DataFrame(out, columns=CSV_COLUMNS)


def _md_row(c: Cell) -> str:
    u = c.usage
    it = u.iter_mean.get(c.base, NAN)
    use = (f"{_rg(u.n_cal) or '—'} | {_rg(u.fam_used) or '—'}/{_rg(u.fam_stored) or '—'} | {_rg(u.iter_cap) or '—'} | "
           f"{f'{it:.1f}' if math.isfinite(it) else '—'} | {_rg(u.leaves) or '—'} | {_rg(u.k_units) or '—'}/"
           f"{_rg(u.k_targets) or '—'}")
    if c.status != "ok":
        return f"| {c.tag} | — | — | {'not run' if c.status == 'not run' else 'no result'} | — | — | {use} |"
    st = c.stats
    ratio = e20r._ratio_md(st, c.tag == FROZEN)
    fail = f"{len(c.failed)}" + (f" ({_rg(list(c.failed))})" if c.failed else "")
    diff = "0" if c.tag == FROZEN else e20r._diff_md(st)
    return f"| {c.tag} | {int(st['n_deploy'])} | {fail} | {e20r._civ(st)} | {ratio} | {diff} | {use} |"


def report_md(cells: Sequence[Cell], meta: dict[str, Any]) -> list[str]:
    """Lines of E21_sens.md."""
    L = ["# E21 hyperparameter sensitivity: summary", "", *reading_line(cells), "",
         f"Generated: {meta['stamp']}, command `{meta['command']}` (`code/e21_report.py`). Development data only.", ""]
    L += [*meta["banners"], ""] if meta["banners"] else []
    L += ["## How it is computed", "",
          ("- Only GapCal (group `e17fam`, variant `gam_t_global_f01`), administrative hold-outs of the "
           "three development datasets, both predictors. Mean deployment coverage, t 95% interval, "
           "nominal (mean ≥ 89% and interval upper end ≥ 90%) and unbounded share all use the functions "
           "of the paper tables (`e17_conf_report.stats`, `paper_tables_v3.rule_stats`)."),
          ("- Interval-score ratio = geometric mean of the per-deployment "
           "interval-score ratio 'this setting ÷ frozen setting' with the t 95% "
           "interval of the logs (`e17_conf_report.ratio`), coverage difference = "
           "difference of the coverages of the two settings on the same deployment "
           "(percentage points); both are paired only on the deployments present on "
           "both sides. The frozen setting is the existing cloud run `runs/e17_dev/fam` "
           "(same platform)."),
          (f"- Reading as in design 2: expected are unchanged verdicts and every ratio within {BAND[0]}–{BAND[1]}. The quantities used come from `e21_sens.json` of each setting (for the frozen setting from "
           f"deploy.csv and `e21_sens.frozen_values()`): calibration times, family masks (used / stored), iteration limit, mean actual iterations of the predictor, leaves, neighbors (pseudo-units / targets)."),
          ("- Table `tab_sens.tex`: Cov. bold = at the nominal level with unbounded share not above "
           "5%; Ratio = interval-score ratio, $^{\\circ}$ = interval contains 1, the frozen setting "
           "is written 1.00; empty = not run (the quarter family of AURN, design 2.1, item 1); -- = "
           "no result."), "",
          "## Inputs read", "", *meta["reads"], "", "## Checks", "", *meta["checks"], ""]
    for b in BLOCKS:
        for base in cr.BASES:
            L += [f"## {b.name} · {'kriging' if base == 'krg' else 'LR'}", "",
                  ("| setting | deployments | failed | coverage % [95%] | interval-score ratio [95%] "
                   "(pairs) | coverage difference, percentage points [95%] | calibration times | "
                   "family (used/stored) | iteration limit | mean iterations | leaves | neighbors "
                   "(pseudo-units/targets) |"),
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            L += [_md_row(c) for c in cells if c.block.key == b.key and c.base == base]
            L.append("")
    return L


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else ROOT / p


def main(argv: Sequence[str] | None = None) -> int:
    """Read, check, write the md, csv and tab_sens.tex.

    Returns:
        0; 1 incomplete or a failed check without --allow-incomplete (nothing written); 3 the frozen setting's numbers
        differ from cells_admin.csv (nothing written).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--runs-root", type=Path, default=Path("runs/e21_sens"))
    p.add_argument("--frozen-runs", type=Path, default=Path("runs/e17_dev/fam"))
    p.add_argument("--cells-admin", type=Path, default=Path("paper/tables/v3/cells_admin.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("evidence"))
    p.add_argument("--tables-dir", type=Path, default=Path("paper/tables/v3"))
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = list(argv) if argv is not None else sys.argv[1:]
    command = "code/e21_report.py" + (" " + shlex.join(args) if args else "")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    cells: list[Cell] = []
    reads: list[str] = []
    problems: list[str] = []
    for blk in BLOCKS:
        c, r, pr = analyse_block(blk, _abs(a.runs_root), _abs(a.frozen_runs))
        cells, reads, problems = cells + c, reads + r, problems + pr
        logger.info("%s done", blk.name)
    n, bad = check_cells_admin(cells, pd.read_csv(_abs(a.cells_admin)))
    if bad:
        for x in bad[:20]:
            logger.error("%s", x)
        logger.error("the frozen setting differs from %s in %d of %d values; nothing written", a.cells_admin, len(bad), n)
        return 3
    if problems and not a.allow_incomplete:
        for x in problems[:40]:
            logger.error("%s", x)
        logger.error("%d problems; nothing written (--allow-incomplete)", len(problems))
        return 1
    banners = [cr.INCOMPLETE_BANNER + f": {len(problems)} problem(s), see 'Checks'"] if problems else []
    checks = [(f"- GapCal of the frozen setting against the three development blocks of `{cr.rel(_abs(a.cells_admin))}`: {n} values "
               f"compared, identical value by value as written in that file ({e20r.CELLS_FMT})"), "", "### Problems (missing deployments, no result, failed checks)", "",
              *([f"- {x}" for x in problems] or ["- none"])]
    meta = {"stamp": stamp, "command": command, "banners": banners, "reads": reads, "checks": checks}
    out_dir, tab = _abs(a.out_dir), _abs(a.tables_dir) / "tab_sens.tex"
    out_dir.mkdir(parents=True, exist_ok=True)
    long_table(cells).to_csv(out_dir / "E21_sens.csv", index=False)
    (out_dir / "E21_sens.md").write_text("\n".join(report_md(cells, meta)) + "\n", encoding="utf-8")
    fails = "; ".join(f"{c.block.name} {c.base} {c.tag} {_rg(list(c.failed))}" for c in cells if c.failed)
    head = [f"% generated {stamp} by: {command}",
            ("% development data only; GapCal (gam_t_global_f01) under one changed hyperparameter at a time; "
             "evidence/E21_sens.md"),
            *[f"% {x.replace('**', '')}" for x in banners],
            ("% Cov. bold = nominal (mean >= 89%, t 95% upper >= 90%) and at most 5% unbounded pairs; Ratio = interval "
             "score / that of the frozen setting, per deployment, geometric mean, circle: 95% interval contains 1; "
             "empty = not run (AURN, family a quarter: 11 regions, a quarter is 3, fewer than the 5 folds); -- = no "
             "result"),
            f"% failed deployments: {fails or 'none'}"]
    tab.parent.mkdir(parents=True, exist_ok=True)
    tab.write_text("\n".join(render_sens(cells, head)) + "\n", encoding="utf-8")
    logger.info("wrote %s, %s, %s", out_dir / "E21_sens.md", out_dir / "E21_sens.csv", tab)
    return 0


if __name__ == "__main__":
    sys.exit(main())
