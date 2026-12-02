"""Paper tables, third version (plan/tables_v3_spec.md): GapCal = M* (read only; no experiment is run).

Three groups of tables, every number regenerated from stored outputs:

1. Synthetic gaps (spec 1.1): the layout of code/paper_tables.py build (its functions are imported and reused), with
   the reference and the \\GapCal row switched from gam_nt_global to gam_t_global (every interval-score ratio is
   method / gam_t_global), and an sLSCP row (slscp_snap_global/abs) after GSCP in tab_main.tex and tab_main_lr.tex.
   paper_tables.MAIN_ROWS holds the old reference in its row definitions, so the rows are rebuilt here and the
   module's REF and MAIN_ROWS are swapped only while the tables are built (ref_switched) and restored afterwards.
   Inputs: --e12-ours (code/e12_ours.py), --e12-cheap, --e12-heavy (code/e12_opponents.py); ablation subset, pairing
   and nominal rule as in paper_tables.py. Outputs: tab_main.tex, tab_main_lr.tex, tab_random.tex, tab_traffic.tex,
   tab_best_all.tex, tab_best_all_lr.tex, cells.csv. No ablation table.
2. Administrative gaps (spec 1.2): tab_admin.tex (KRG), tab_admin_lr.tex (LR), cells_admin.csv. Six blocks: the
   2023 development data (AQI-437 leave-one-city 40, AQS leave-one-state 44, AURN leave-one-region 12) and the three
   confirmation years (AQS 2024 46, AQS 2022 42, AURN 2024 12). GapCal = gam_t_global_f01 of the administrative-pool
   run (group e17fam). 2023: M* and hcp_jk from --dev-fam (runs/e17_dev/fam), the opponents from --dev-cheap and
   --dev-heavy (runs/e13_admin/{cheap,heavy}), loo_t_sc and the other e12_ours.py variants from --dev-ours
   (runs/e13_admin/ours); every number is computed by the frozen code/e17_conf_report.py itself (imported, not
   changed): load_group per group with a profile of the dataset, the pairing exclusions as in its load_year
   (e11_vs_opponents.target_set_check of M*'s targets against the opponents' sites), then its comparison() (stats,
   ratio = e13_admin_report.geo_interval of e11_vs_opponents.paired_ratio), pivoted by code/e17_tally.wide_table.
   Confirmation years: every number is read from --conf-report (evidence/E17_conf_report.csv, entry compare); the
   per-deployment coverages are read from --conf-runs (runs/e17_conf/<year>/<group>, administrative split, with
   e17_conf_report.load_year) only for the new descriptive shares share_ge90 and share_ge89, and comparison() is
   rerun on them to assert that every other column equals the csv (tolerance 1e-12).
   Ratio = per-deployment interval-score ratio method / GapCal, geometric mean; ``$^{\\circ}$`` marks a 95% interval
   that contains 1. share_ge90 / share_ge89 = share of deployments with coverage >= 0.90 / 0.89 (1e-12 slack, as the
   nominal rule).
   Unbounded-interval rule (E7; e11_vs_opponents.INF_SHARE_MAX and MethodSummary.judged, called through
   summarize_method): inf_share = deployment mean of the share of unbounded (target, time) pairs; judged = a finite
   coverage, a finite mean interval score and inf_share <= 5%. cells_admin.csv carries inf_share, judged and
   cov_finite_mean (deployment mean of the coverage of the bounded pairs; NaN when a deployment's value cannot be
   computed); a line that is not judged shows Ratio -- and its Cov. without the nominal mark in tab_admin*.tex, whose
   head comment lists them (the grid tables of the synthetic gaps use the same convention). cells_conf.csv: every compare line of the 16 confirmation cells (year x split x base), the
   report's columns copied exactly (asserted value by value) plus inf_share, judged, share_ge90, share_ge89,
   cov_finite_mean from the runs; it is the input of code/e17_tally.py. numbers_v3.md section 4 lists the lines with
   inf_share > 0.1%; build.log opens with every M* line whose inf_share is not 0.
3. Predictions (spec 1.3): tab_predictions.tex from the P1-P9 rows of --conf-report (statuses and numbers), the
   reading must be confirmation passed; the P8 criterion is written from --frozen (evidence/E17_frozen.json).
4. numbers_v3.md (spec 1.4): the numbers the text quotes, with table, cell and variant.

Self-checks (exit 3, nothing written): the 2023 M* coverage of every block and base and the SW / M* ratio (KRG) agree
with --selection (evidence/E17_dev_selection.csv, local run; its ratio is M* / SW, so SW / M* is compared with its
inverse) within 1e-4; every table row has the block's number of deployments (a method absent from a block is written
-- and logged); the confirmation numbers recomputed from the runs equal the csv; the prediction reading is confirmation passed.
build.log lists completeness problems first, then the pairing exclusions, the self-check differences and where every
number comes from. Each .tex is a bare booktabs tabular; its first comment line gives the command and the time.

Run (from the project root; reads several hundred directories):
    .venv/bin/python -I code/paper_tables_v3.py build --out-dir paper/tables/v3
Then rerun code/e17_tally.py, which reads cells_conf.csv.

"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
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
import e11_vs_opponents as vo
import e17_conf_report as cr
import e17_tally as tally
import paper_tables as pt

__all__ = [
    "ADMIN_EXTRA",
    "ADMIN_ROWS",
    "BLOCKS",
    "MSTAR",
    "REF_V3",
    "AdminRow",
    "Block",
    "SelfCheckError",
    "admin_cells",
    "build",
    "conf_cells",
    "cov_finite_lookup",
    "main",
    "prediction_table",
    "ref_switched",
    "render_admin",
    "rule_stats",
    "shares",
    "unjudged_notes",
    "v3_main_rows",
]

logger = logging.getLogger(__name__)

NAN = float("nan")
REF_V3 = "gam_t_global"
SEL_TOL = 1e-4
CSV_TOL = 1e-12
SLACK = 1e-12
CIRC = r"$^{\circ}$"
LOO_T_NAME = "Split CP, learned scale"  # the paper calls the scale of Section V "learned" (not "adaptive")
DDAG = r"$^{\ddagger}$"
INF_LIST_MIN = 0.001  # numbers_v3.md lists the (cell, method) lines with a larger unbounded share
MSTAR = cr.MStar("fam", "gam_t_global_f01", "gam_t_global", "ours")
SYNTH_FILES = ("tab_main.tex", "tab_main_lr.tex", "tab_random.tex", "tab_traffic.tex", "tab_best_all.tex",
               "tab_best_all_lr.tex")


class SelfCheckError(RuntimeError):
    """A self-check failed; nothing is written."""


# ----------------------------------------------------------------------------- 1.1 synthetic gaps


def v3_main_rows(with_slscp: bool) -> tuple[pt.RowSpec, ...]:
    """paper_tables.MAIN_ROWS with the GapCal row on gam_t_global, optionally with sLSCP after GSCP.

    Args:
        with_slscp: Insert paper_tables.EXTRA_PUBLISHED's sLSCP row after the GSCP row.

    Returns:
        The rows.

    Raises:
        KeyError: If MAIN_ROWS has no gapcal or gscp row.
    """
    keys = [r.key for r in pt.MAIN_ROWS]
    if "gapcal" not in keys or "gscp" not in keys:
        raise KeyError("paper_tables.MAIN_ROWS lacks the gapcal or gscp row")
    sl = next(r for r in pt.EXTRA_PUBLISHED if r.method == "slscp_snap_global")
    out: list[pt.RowSpec] = []
    for r in pt.MAIN_ROWS:
        if r.key == "gapcal":
            r = replace(r, method=REF_V3)
        elif r.key == "loo_t_sc":
            r = replace(r, label=LOO_T_NAME)
        out.append(r)
        if with_slscp and r.key == "gscp":
            out.append(sl)
    return tuple(out)


@contextmanager
def ref_switched(rows: Sequence[pt.RowSpec]) -> Iterator[None]:
    """Set paper_tables.REF to REF_V3 and paper_tables.MAIN_ROWS to rows while the block runs; restore afterwards."""
    old_ref, old_rows = pt.REF, pt.MAIN_ROWS
    pt.REF, pt.MAIN_ROWS = REF_V3, tuple(rows)
    try:
        yield
    finally:
        pt.REF, pt.MAIN_ROWS = old_ref, old_rows


@dataclass
class SynthResult:
    """Synthetic-gap tables: cells.csv rows, rendered tables, completeness problems, notes."""

    cells: pd.DataFrame
    tabs: dict[str, pt.Rendered]
    problems: list[str]
    notes: list[str] = field(default_factory=list)


def mask_unbounded(cells: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Copy of cells.csv for the grid tables in which cells with too many unbounded pairs show no number.

    A cell whose share of unbounded (target, time) pairs exceeds paper_tables' INF_SHARE_MAX (the rule of the paper's
    setup section: such a method is not compared on interval score) keeps its coverage, loses the nominal mark and
    gets a NaN ratio, so render_grid prints the coverage in normal weight and "--" for the ratio: unbounded intervals
    count as covering, and the ratio would rest on the bounded pairs only. Same convention as tab_admin (_cov,
    _ratio). The best-competitor tables apply the rule themselves and read the unmasked frame.

    Args:
        cells: paper_tables.summarize_cells output.

    Returns:
        (masked copy, one description per masked cell).
    """
    out = cells.copy()
    inf = pd.to_numeric(out["inf_pairs"], errors="coerce")
    hit = inf.notna() & (inf > pt.vo.INF_SHARE_MAX)
    for col in ("ratio_gm", "ratio_lo", "ratio_hi"):
        if col in out.columns:
            out.loc[hit, col] = np.nan
    out.loc[hit, "nominal"] = "no"
    desc = [f"{r.dataset} {r.scheme} {r.base} {r.method}/{r.score} (unbounded {100 * float(r.inf_pairs):.0f}%)"
            for r in cells[hit].itertuples(index=False)]
    return out, desc


def build_synthetic(inp: pt.Inputs) -> SynthResult:
    """cells.csv and the six synthetic-gap tables against gam_t_global (paper_tables functions, REF switched).

    Args:
        inp: paper_tables.load_inputs output (no --e15).

    Returns:
        The result; nothing is written.
    """
    with ref_switched(v3_main_rows(False)):
        frame = pt.build_frame(inp)
        excl_opp = pt.opponent_exclusions(inp)
        n_test: dict[tuple[str, str, int], float] = {}
        d = inp.cheap.deploy
        if not d.empty and "n_test_t" in d.columns:
            n_test = {(str(a), str(b), int(c)): float(n) for a, b, c, n in
                      zip(d["dataset"], d["scheme"], d["deploy"], d["n_test_t"], strict=True)}
        cells = pt.summarize_cells(frame, n_test, excl_opp, frozenset())
        grid, masked = mask_unbounded(cells)
        tabs = {"tab_random.tex": pt.render_grid(grid, "krg", pt.ENV, ("random",), "tab_random.tex"),
                "tab_traffic.tex": pt.render_grid(grid, "krg", pt.TRAFFIC, pt.SCHEMES, "tab_traffic.tex"),
                "tab_best_all.tex": pt.render_best_all(cells, "krg", "tab_best_all.tex"),
                "tab_best_all_lr.tex": pt.render_best_all(cells, "lr", "tab_best_all_lr.tex")}
        problems = pt.completeness(inp, cells, excl_opp, frozenset())
    with ref_switched(v3_main_rows(True)):
        tabs = {"tab_main.tex": pt.render_grid(grid, "krg", pt.ENV, pt.GAP_SCHEMES, "tab_main.tex"),
                "tab_main_lr.tex": pt.render_grid(grid, "lr", pt.ENV, pt.GAP_SCHEMES, "tab_main_lr.tex"), **tabs}
    for t in tabs.values():
        problems += t.problems
    ref_rows = cells[(cells["source"] == "e11") & (cells["method"] == REF_V3)]
    bad = ref_rows[ref_rows["ratio_gm"].notna() & (np.abs(ref_rows["ratio_gm"].astype(float) - 1.0) > CSV_TOL)]
    if len(bad):
        raise SelfCheckError(f"{len(bad)} cells.csv rows of {REF_V3} have a ratio to itself other than 1")
    notes = [(f"- Reference: `{REF_V3}` (the ratio_* of cells.csv are all method ÷ "
             f"`{REF_V3}`); tab_main, tab_main_lr add sLSCP after GSCP; no ablation table")]
    if inp.dropped:
        notes.append("- Rows outside the ablation subset that are not in the tables: " + "; ".join(f"{k} {v} row(s)" for k, v in inp.dropped.items()))
    notes.append("- Cells of the grid tables (tab_main, tab_main_lr, tab_random, tab_traffic) with a share of unbounded pairs "
                 f"above {100 * pt.vo.INF_SHARE_MAX:.0f}%: coverage written but not bold, ratio written -- (cells.csv unchanged): "
                 + ("; ".join(masked) if masked else "none"))
    if excl_opp:
        notes.append(f"- Deployments excluded from the competitor pairing (target sets differ): {len(excl_opp)}")
    else:
        notes.append("- Deployments excluded from the competitor pairing (target sets differ): 0")
    return SynthResult(cells, {k: tabs[k] for k in SYNTH_FILES}, problems, notes)


# ----------------------------------------------------------------------------- 1.2 administrative gaps


@dataclass(frozen=True)
class AdminRow:
    """One method row of the administrative tables (or an extra row of cells_admin.csv).

    Attributes:
        key: Short key.
        label: LaTeX row label.
        cls: Group; a rule between groups.
        group: Output group (cheap, heavy, ours, e17fam).
        method: Code name.
        score: abs or norm.
        pred: "base" (predictor = the base), "gp" (own kriging centre) or "lr" (only the LR base exists).
        in_table: Row of tab_admin*.tex (False: cells_admin.csv only).
    """

    key: str
    label: str
    cls: int
    group: str
    method: str
    score: str
    pred: str
    in_table: bool = True

    def predictor(self, base: str) -> str:
        """Predictor of the row's output line under a base."""
        return {"base": base, "gp": "gp", "lr": "lr"}[self.pred]

    def used_base(self, base: str) -> str:
        """Base the numbers are taken from (an LR-only row always uses LR)."""
        return "lr" if self.pred == "lr" else base


ADMIN_ROWS: tuple[AdminRow, ...] = (
    AdminRow("scp_b", "Split CP", 1, "cheap", "scp_b", "abs", "base"),
    AdminRow("scp_a_norm", "Split CP (scaled)", 1, "cheap", "scp_a", "norm", "base"),
    AdminRow("geocp", "GeoCP", 1, "cheap", "geocp_alg1", "abs", "base"),
    AdminRow("clustercp", "Cluster-aware CP", 1, "cheap", "clustercp", "abs", "base"),
    AdminRow("jx", "LSCP-QR", 1, "heavy", "lscp_jx", "abs", "lr"),
    AdminRow("omnist", "OmniST-M", 2, "cheap", "omnist", "abs", "base"),
    AdminRow("condconf", "Conditional CP", 2, "heavy", "condconf", "abs", "base"),
    AdminRow("sw", "SW", 3, "heavy", "sw_snap_global", "abs", "gp"),
    AdminRow("gscp", "GSCP", 3, "heavy", "gscp_snap_global", "abs", "gp"),
    AdminRow("slscp", "sLSCP", 3, "heavy", "slscp_snap_global", "abs", "gp"),
    AdminRow("cpmda", r"DM-Mask$^{\dagger}$", 3, "cheap", "cpmda_radius", "abs", "base"),
    AdminRow("hcp", r"HCP-R$^{\dagger}$", 4, "e17fam", "hcp_jk", "abs", "base"),
    AdminRow("loo_t_sc", LOO_T_NAME, 4, "ours", "loo_t_sc", "abs", "base"),
    AdminRow("gapcal", r"\GapCal{}", 4, "e17fam", MSTAR.variant, "abs", "base"),
)
ADMIN_EXTRA: tuple[AdminRow, ...] = (
    AdminRow("sw_local", "SW (local)", 9, "heavy", "sw_snap_local", "abs", "gp", False),
    AdminRow("naive_snap", "Kriging interval", 9, "heavy", "naive_snap", "abs", "gp", False),
    AdminRow("jx_dist", r"LSCP-QR-D$^{\dagger}$", 9, "heavy", "lscp_jx_dist", "abs", "lr", False),
    AdminRow("condconf_norm", "Conditional CP (scaled)", 9, "heavy", "condconf", "norm", "base", False),
    AdminRow("omnist_norm", "OmniST-M (scaled)", 9, "cheap", "omnist", "norm", "base", False),
    AdminRow("ours_gam_nt_global", "gam_nt_global (geometric pool)", 9, "ours", "gam_nt_global", "abs", "base", False),
    AdminRow("ours_gam_t_global", "gam_t_global (geometric pool)", 9, "ours", "gam_t_global", "abs", "base", False),
    AdminRow("ours_gamma_global", "gamma_global (geometric pool)", 9, "ours", "gamma_global", "abs", "base", False),
    AdminRow("ours_loo_global_sc", "loo_global_sc", 9, "ours", "loo_global_sc", "abs", "base", False),
    AdminRow("fam_gam_nt_global", "gam_nt_global (administrative pool)", 9, "e17fam", "gam_nt_global", "abs", "base",
             False),
    AdminRow("fam_gamma_global", "gamma_global (administrative pool)", 9, "e17fam", "gamma_global", "abs", "base",
             False),
    AdminRow("fam_f01_gw", "gam_t_global_f01_gw", 9, "e17fam", "gam_t_global_f01_gw", "abs", "base", False),
)


@dataclass(frozen=True)
class Block:
    """One column block of the administrative tables.

    Attributes:
        key: Key in cells_admin.csv.
        name: Header name (the deployment count is appended).
        dataset: Dataset in the outputs.
        year: Confirmation year label of E17_conf_report.csv ("" for the 2023 development data).
        n_expected: Deployments the block must have.
        unit: Administrative unit held out.
    """

    key: str
    name: str
    dataset: str
    year: str
    n_expected: int
    unit: str

    @property
    def dev(self) -> bool:
        """A 2023 development block."""
        return not self.year


BLOCKS: tuple[Block, ...] = (
    Block("aqi437_2023", "AQI-437", "aqi437", "", 40, "city"),
    Block("aqs_2023", "AQS 2023", "aqs_pm25", "", 44, "state"),
    Block("aurn_2023", "AURN 2023", "aurn_pm25", "", 12, "region"),
    Block("aqs_2024", "AQS 2024", "aqs_pm25", "2024", 46, "state"),
    Block("aqs_2022", "AQS 2022", "aqs_pm25", "2022", 42, "state"),
    Block("aurn_2024", "AURN 2024", "aurn_pm25", "aurn2024", 12, "region"),
)
METRICS = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "width", "is", "ratio_to_mstar_gm",
           "ratio_lo", "ratio_hi", "ratio_n", "ratio_excluded", "is_mstar")
ADMIN_COLUMNS = ["block", "dev", "dataset", "year", "base", "row", "in_table", "group", "method", "score", "predictor",
                 "n_deploy", "n_expected", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "share_ge90",
                 "share_ge89", "width_mean", "is_mean", "ratio_gm", "ratio_lo", "ratio_hi", "ratio_n",
                 "ratio_excluded", "inf_share", "judged", "cov_finite_mean"]
CONF_FROM_REPORT = ["n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "ratio_gm", "ratio_lo",
                    "ratio_hi", "ratio_n", "is_mstar"]
CONF_COLUMNS = ["year", "split", "base", "source", "method", "score", "predictor", *CONF_FROM_REPORT, "inf_share",
                "judged", "share_ge90", "share_ge89", "cov_finite_mean"]


@dataclass(frozen=True)
class DevRoots:
    """Directories of the 2023 administrative runs."""

    fam: Path
    ours: Path
    cheap: Path
    heavy: Path


def _blocks_of(root: Path, dataset: str) -> list[Path]:
    """Block directories <dataset>_* under root (the root itself if it is a block of that dataset)."""
    if root.name.startswith(dataset + "_"):
        return [root]
    return sorted(p for p in root.glob(f"{dataset}_*") if p.is_dir())


def load_dev_block(block: Block, roots: DevRoots) -> cr.YearData:
    """Read the 2023 administrative outputs of one dataset with e17_conf_report's own loaders.

    The administrative split is scheme cluster with deployment >= 1000 (e17_conf_report.split_of); the pairing
    exclusions are computed as in e17_conf_report.load_year: target_set_check of M*'s administrative targets against
    the sites of the cheap and heavy groups.

    Args:
        block: A development block.
        roots: Run directories.

    Returns:
        A YearData with spec {"year": block.key, "synth": False} (no units, no predictions).
    """
    prof = cr.Profile(block.name, block.dataset, "admin", block.unit, (), ())
    paths = {"e17fam": roots.fam, "ours": roots.ours, "cheap": roots.cheap, "heavy": roots.heavy}
    gs = {g: cr.load_group(g, _blocks_of(Path(p), block.dataset) or [Path(p)], False, prof) for g, p in paths.items()}
    parts = [g.frame for g in gs.values() if len(g.frame)]
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*cr.vo.COLUMNS, "split"])
    ex: set[tuple[str, int]] = set()
    tt = gs[MSTAR.admin_group].targets
    tt = tt[tt["split"] == "admin"] if len(tt) else tt
    sites = [gs[g].sites for g in cr.OPP_SOURCE if len(gs[g].sites)]
    if len(tt) and sites:
        ts = cr.vo.target_set_check(tt, sites)
        ex = {("admin", int(d)) for d, ok in zip(ts["deploy"], ts["same"], strict=True)
              if not ok and int(d) >= cr.ADMIN_BASE}
    return cr.YearData({"year": block.key, "synth": False}, pd.DataFrame(), gs, frame, pd.DataFrame(), ex)


def load_conf_block(block: Block, frozen: dict[str, Any], runs: Path, synth: bool = True) -> cr.YearData:
    """Read one confirmation year with e17_conf_report.load_year.

    Args:
        block: A confirmation block.
        frozen: evidence/E17_frozen.json.
        runs: runs/e17_conf.
        synth: Keep the year's synthetic-gap splits as frozen (cells_conf.csv); False reads the administrative split
            only. The administrative rows and their pairing exclusions are the same either way.

    Returns:
        The year's outputs.
    """
    ys = [y for y in frozen["years"] if str(y["year"]) == block.year]
    if len(ys) != 1:
        raise SelfCheckError(f"the frozen file has {len(ys)} entries for year {block.year}")
    y = {**ys[0], "synth": bool(ys[0]["synth"]) and synth}
    return cr.load_year(y, list(frozen["groups"]), MSTAR, runs, {})


def compare_wide(yd: cr.YearData, split: str | None = "admin") -> pd.DataFrame:
    """e17_conf_report.comparison() of one split (None: every split), pivoted by e17_tally.wide_table."""
    _lines, vals = cr.comparison(yd, MSTAR)
    long = pd.DataFrame(vals)
    if split is not None:
        long = long[long["split"] == split]
    return tally.wide_table(long)


def report_wide(report: pd.DataFrame, year: str, split: str | None = "admin") -> pd.DataFrame:
    """compare rows of E17_conf_report.csv for one year and split (None: every split), pivoted by wide_table."""
    c = report[(report["entry"] == "compare") & (report["year"].astype(str) == year)]
    if split is not None:
        c = c[c["split"] == split]
    if c.empty:
        raise SelfCheckError(f"E17_conf_report.csv has no compare rows for year {year}, split {split}")
    return tally.wide_table(c)


def _pick(w: pd.DataFrame, group: str, method: str, score: str, predictor: str, base: str) -> pd.Series | None:
    sel = w[(w["source"] == group) & (w["method"] == method) & (w["score"] == score) & (w["predictor"] == predictor)
            & (w["base"] == base)]
    if len(sel) > 1:
        raise SelfCheckError(f"{len(sel)} lines for {group}/{method}/{score}/{predictor}/{base}")
    return None if sel.empty else sel.iloc[0]


def shares(frame: pd.DataFrame, base: str, group: str, method: str, score: str, predictor: str,
           split: str = "admin") -> tuple[float, float]:
    """Share of deployments with coverage >= 0.90 and >= 0.89 (finite coverages; 1e-12 slack).

    Args:
        frame: Per-deployment rows with a split column (e17_conf_report YearData.frame).
        base, group, method, score, predictor: The output line.
        split: Hold-out split (admin or a synthetic scheme).

    Returns:
        (share_ge90, share_ge89); NaN without a finite coverage.
    """
    return _shares_of(cr.rows_of(frame, split, base, group, method, score, predictor))


def _shares_of(r: pd.DataFrame) -> tuple[float, float]:
    c = r["cov"].to_numpy(dtype=np.float64) if len(r) else np.array([])
    c = c[np.isfinite(c)]
    if not c.size:
        return NAN, NAN
    return float(np.mean(c >= 0.90 - SLACK)), float(np.mean(c >= 0.89 - SLACK))


# The unbounded-interval rule (E7, code/e11_vs_opponents.py): a method whose deployment mean of the share of unbounded
# (target, time) pairs exceeds INF_SHARE_MAX, or that has no finite interval score, is not compared on interval score.
LOOKUP_KEY = ["source", "dataset", "scheme", "method", "score", "predictor", "deploy"]


def cov_finite_lookup(yd: cr.YearData) -> pd.DataFrame:
    """Per-deployment coverage of the bounded pairs of every output line of a block or year.

    targets.csv groups (ours, e17fam): pair-weighted coverage over the targets with a pair and a finite width (an
    unbounded target has all its pairs unbounded), known for every deployment. metrics.csv groups: the cov_finite
    column where the driver writes it (uk_e7_heavy.py); where it does not (uk_e7.py), the coverage itself when the
    deployment has no unbounded pair, otherwise unknown.

    Args:
        yd: The outputs (groups and frame).

    Returns:
        LOOKUP_KEY + cov_finite (NaN: no bounded pair) + known (False: cannot be computed).
    """
    parts: list[pd.DataFrame] = []
    cols = [*LOOKUP_KEY, "cov_finite", "known"]
    for name, gr in yd.groups.items():
        if name in cr.OURS_FORMAT:
            t = gr.targets
            if t is None or t.empty:
                continue
            n = t["n_pairs"].to_numpy(dtype=np.float64)
            fin = (n > 0) & np.isfinite(t["width"].to_numpy(dtype=np.float64))
            cov = t["cov"].to_numpy(dtype=np.float64)
            a = t.assign(_n=np.where(fin, n, 0.0), _c=np.where(fin, cov * n, 0.0)).groupby(
                ["dataset", "scheme", "base", "variant", "deploy"], sort=False)[["_n", "_c"]].sum().reset_index()
            parts.append(pd.DataFrame({
                "source": name, "dataset": a["dataset"].astype(str), "scheme": a["scheme"].astype(str),
                "method": a["variant"].astype(str), "score": "abs", "predictor": a["base"].astype(str),
                "deploy": a["deploy"].astype(np.int64),
                "cov_finite": np.where(a["_n"] > 0, a["_c"] / a["_n"].where(a["_n"] > 0, 1.0), NAN), "known": True}))
            continue
        f = gr.frame
        if f is None or f.empty:
            continue
        f = f.drop_duplicates(LOOKUP_KEY)
        inf = f["inf_pairs"].to_numpy(dtype=np.float64)
        none = inf == 0.0
        own = pd.DataFrame({**{k: f[k].to_numpy() for k in LOOKUP_KEY},
                            "cov_finite": np.where(none, f["cov"].to_numpy(dtype=np.float64), NAN), "known": none})
        if (~none).any() and gr.dirs and _has_cov_finite(gr.dirs[0]):
            g = cr.er.read_group(name, list(gr.dirs)).metrics
            m = pd.DataFrame({"dataset": g["dataset"].astype(str), "scheme": g["scheme"].astype(str),
                              "method": g["method"].astype(str), "score": g["score"].astype(str),
                              "predictor": g["predictor"].astype(str), "deploy": g["deploy"].astype(np.int64),
                              "_cf": g["cov_finite"].astype(float)}).drop_duplicates(LOOKUP_KEY[1:])
            own = own.merge(m, on=LOOKUP_KEY[1:], how="left", indicator=True)
            # the driver's value (NaN when every pair of the deployment is unbounded: known, no bounded pair)
            take = ~own["known"].astype(bool) & (own["_merge"] == "both")
            own.loc[take, "cov_finite"] = own.loc[take, "_cf"]
            own.loc[take, "known"] = True
            own = own.drop(columns=["_cf", "_merge"])
        parts.append(own[cols])
    if not parts:
        return pd.DataFrame(columns=cols)
    out = pd.concat(parts, ignore_index=True)
    out["deploy"] = out["deploy"].astype(np.int64)
    return out.drop_duplicates(LOOKUP_KEY)


def _has_cov_finite(d: Path) -> bool:
    p = d / "metrics.csv"
    if not p.is_file():
        return False
    with p.open(encoding="utf-8") as fh:
        return "cov_finite" in fh.readline().strip().split(",")


def rule_stats(rows: pd.DataFrame, cf: pd.DataFrame) -> dict[str, object]:
    """Unbounded share, judged flag and bounded-pair coverage of one output line in one cell.

    inf_share and judged are e11_vs_opponents.summarize_method's inf and MethodSummary.judged (the function itself
    is called): inf = mean over deployments of the share of unbounded pairs; judged = at least one finite coverage, a
    finite mean interval score and inf <= INF_SHARE_MAX.

    Args:
        rows: Per-deployment rows of the line (e17_conf_report.rows_of; vo.COLUMNS).
        cf: cov_finite_lookup output of the same outputs.

    Returns:
        inf_share, judged (NaN without rows), cov_finite_mean (mean over deployments of the coverage of the bounded
        pairs; NaN if a deployment's value cannot be computed).
    """
    if rows is None or rows.empty:
        return {"inf_share": NAN, "judged": NAN, "cov_finite_mean": NAN}
    r0 = rows.iloc[0]
    s = vo.summarize_method(rows, vo.Method(str(r0["source"]), str(r0["method"]), str(r0["score"]),
                                            str(r0["predictor"])), rows.iloc[:0], {})
    cfm = NAN
    if len(cf):
        k = rows[LOOKUP_KEY].astype({"deploy": np.int64}).merge(cf, on=LOOKUP_KEY, how="left")
        known = k["known"].fillna(False).astype(bool)
        if bool(known.all()):
            cfm = e10._mean(k["cov_finite"].to_numpy(dtype=np.float64))
    return {"inf_share": float(s.inf), "judged": bool(s.judged), "cov_finite_mean": cfm}


def _unjudged(row: pd.Series | dict[str, Any] | None) -> bool:
    """The line is explicitly not judged (judged False/0; NaN or absent = unknown, not flagged)."""
    if row is None:
        return False
    v = row.get("judged", NAN)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("false", "0")
    return not bool(v)


def _close(a: object, b: object, tol: float) -> bool:
    fa, fb = float(a), float(b)  # type: ignore[arg-type]
    if math.isnan(fa) and math.isnan(fb):
        return True
    return abs(fa - fb) <= tol


@dataclass
class AdminResult:
    """cells_admin.csv rows, log lines, problems (missing cells), self-check lines."""

    cells: pd.DataFrame
    log: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)


def _cell_row(block: Block, base: str, spec: AdminRow, line: pd.Series | None, sh: tuple[float, float],
              rs: dict[str, object] | None = None) -> dict[str, object]:
    pred = spec.predictor(base)
    row: dict[str, object] = {"block": block.key, "dev": block.dev, "dataset": block.dataset,
                              "year": block.year or "2023", "base": base, "row": spec.key, "in_table": spec.in_table,
                              "group": spec.group, "method": spec.method, "score": spec.score, "predictor": pred,
                              "n_expected": block.n_expected}
    if line is None:
        return row | {c: NAN for c in ADMIN_COLUMNS if c not in row}
    return row | {"n_deploy": float(line["n_deploy"]), "cov_mean": float(line["cov_mean"]),
                  "cov_lo": float(line["cov_lo"]), "cov_hi": float(line["cov_hi"]), "nominal": float(line["nominal"]),
                  "below85": float(line["below85"]), "share_ge90": sh[0], "share_ge89": sh[1],
                  "width_mean": float(line["width"]), "is_mean": float(line["is"]),
                  "ratio_gm": float(line["ratio_to_mstar_gm"]), "ratio_lo": float(line["ratio_lo"]),
                  "ratio_hi": float(line["ratio_hi"]), "ratio_n": float(line["ratio_n"]),
                  "ratio_excluded": float(line["ratio_excluded"])} | (
                      rs or {"inf_share": NAN, "judged": NAN, "cov_finite_mean": NAN})


def admin_cells(block: Block, yd: cr.YearData, w_num: pd.DataFrame, w_check: pd.DataFrame | None
                ) -> AdminResult:
    """cells_admin.csv rows of one block (every row of ADMIN_ROWS and ADMIN_EXTRA under both bases).

    Args:
        block: The block.
        yd: Its outputs (per-deployment coverages for the shares).
        w_num: Wide table the numbers come from (2023: recomputed; confirmation: E17_conf_report.csv).
        w_check: Confirmation blocks: the recomputed wide table, every metric of every row must equal w_num (1e-12);
            None for a development block.

    Returns:
        The rows, log lines and missing-cell problems.

    Raises:
        SelfCheckError: A recomputed confirmation number differs from the csv, or a table row has a deployment count
            other than block.n_expected.
    """
    out = AdminResult(pd.DataFrame())
    rows: list[dict[str, object]] = []
    n_cmp, worst = 0, 0.0
    cf = cov_finite_lookup(yd)
    for base in cr.BASES:
        for spec in (*ADMIN_ROWS, *ADMIN_EXTRA):
            pred = spec.predictor(base)
            if spec.pred == "lr" and base != "lr":
                line = None
            else:
                line = _pick(w_num, spec.group, spec.method, spec.score, pred, base)
            if w_check is not None and line is not None:
                chk = _pick(w_check, spec.group, spec.method, spec.score, pred, base)
                if chk is None:
                    raise SelfCheckError(f"{block.key} {base} {spec.method}: in the csv but not recomputed from the runs")
                for m in METRICS:
                    if not _close(line[m], chk[m], CSV_TOL):
                        raise SelfCheckError(f"{block.key} {base} {spec.method} {m}: csv {line[m]!r} != runs {chk[m]!r}")
                    if math.isfinite(float(line[m])):
                        worst = max(worst, abs(float(line[m]) - float(chk[m])))
                n_cmp += 1
            if line is not None:
                lr = cr.rows_of(yd.frame, "admin", base, spec.group, spec.method, spec.score, pred)
                sh, rs = _shares_of(lr), rule_stats(lr, cf)
            else:
                sh, rs = (NAN, NAN), None
            rows.append(_cell_row(block, base, spec, line, sh, rs))
            if spec.pred == "lr" and base != "lr":
                continue
            if line is None:
                what = (f"{block.name} · {base.upper()}: `{spec.group}` `{spec.method}` · {spec.score} · {pred} has no result")
                if spec.in_table:
                    out.problems.append(what + ", written -- in the table")
                else:
                    out.log.append(what + " (spare row of cells_admin.csv, not in the table; the row is written NaN)")
            elif spec.in_table and int(line["n_deploy"]) != block.n_expected:
                raise SelfCheckError(f"{block.name} {base} {spec.method}: {int(line['n_deploy'])} deployments, "
                                     f"expected {block.n_expected}")
    if w_check is not None:
        out.checks.append(f"{block.name}: {n_cmp} (predictor, method) rows recomputed from the run directories, {len(METRICS)} "
                          f"quantities; largest difference from E17_conf_report.csv {worst:.3g} (tolerance {CSV_TOL:g})")
    ex = sorted(d for s, d in yd.excluded if s == "admin")
    out.log.append(f"{block.name}: excluded from the pairing (target sets differ from M*): {len(ex)} deployments" + (f": {cr.e12r._ranges(ex)}" if ex else ""))
    out.cells = pd.DataFrame(rows, columns=ADMIN_COLUMNS)
    return out


def conf_cells(yd: cr.YearData, w_rep: pd.DataFrame, w_runs: pd.DataFrame | None) -> tuple[pd.DataFrame, str]:
    """cells_conf.csv rows of one confirmation year: every compare line of every split and base.

    The CONF_FROM_REPORT columns are copied from E17_conf_report.csv (w_rep; ratio_gm = ratio_to_mstar_gm); inf_share,
    judged and cov_finite_mean come from rule_stats, share_ge90 / share_ge89 from the per-deployment coverages.

    Args:
        yd: The year's outputs, synthetic splits included (load_conf_block with synth True).
        w_rep: The year's compare lines of the report (report_wide with split None).
        w_runs: The same lines recomputed from the runs (compare_wide with split None); every METRICS value of every
            line must equal w_rep within CSV_TOL. None skips the check.

    Returns:
        (rows in CONF_COLUMNS order, one self-check line).

    Raises:
        SelfCheckError: A line of the report is not recomputed from the runs, or a value differs.
    """
    rows: list[dict[str, object]] = []
    cf = cov_finite_lookup(yd)
    worst, n_cmp = 0.0, 0
    keys = ["year", "split", "base", "source", "method", "score", "predictor"]
    w_rep = w_rep.sort_values(keys).reset_index(drop=True)
    for ln in w_rep.to_dict("records"):
        if w_runs is not None:
            sel = w_runs
            for k in keys[1:]:
                sel = sel[sel[k] == ln[k]]
            if len(sel) != 1:
                raise SelfCheckError(f"{ln['year']} {ln['split']} {ln['base']} {ln['source']} {ln['method']} "
                                     f"{ln['score']} {ln['predictor']}: {len(sel)} recomputed lines")
            chk = sel.iloc[0]
            for m in METRICS:
                if not _close(ln[m], chk[m], CSV_TOL):
                    raise SelfCheckError(f"{ln['year']} {ln['split']} {ln['base']} {ln['method']} {m}: csv "
                                         f"{ln[m]!r} != runs {chk[m]!r}")
                if math.isfinite(float(ln[m])):
                    worst = max(worst, abs(float(ln[m]) - float(chk[m])))
            n_cmp += 1
        r = cr.rows_of(yd.frame, str(ln["split"]), str(ln["base"]), str(ln["source"]), str(ln["method"]),
                       str(ln["score"]), str(ln["predictor"]))
        sh = _shares_of(r)
        rows.append({**{k: ln[k] for k in keys}, **{c: ln["ratio_to_mstar_gm" if c == "ratio_gm" else c]
                                                     for c in CONF_FROM_REPORT},
                     **rule_stats(r, cf), "share_ge90": sh[0], "share_ge89": sh[1]})
    out = pd.DataFrame(rows, columns=CONF_COLUMNS)
    y = str(w_rep["year"].iloc[0]) if len(w_rep) else "?"
    msg = (f"cells_conf {y}: {len(out)} rows; {n_cmp} rows recomputed from the run directories, {len(METRICS)} quantities, largest difference "
           f"from E17_conf_report.csv {worst:.3g} (tolerance {CSV_TOL:g})" if w_runs is not None else f"cells_conf {y}: {len(out)} rows (not recomputed)")
    return out, msg


def check_conf_against_report(cells: pd.DataFrame, report: pd.DataFrame) -> str:
    """Assert that the cells_conf.csv columns taken from the report equal it value by value (NaN equals NaN).

    Args:
        cells: cells_conf.csv rows (all years).
        report: E17_conf_report.csv (long).

    Returns:
        One self-check line.

    Raises:
        SelfCheckError: A line is missing on either side or a value differs.
    """
    w = tally.wide_table(report[report["entry"] == "compare"])
    keys = ["year", "split", "base", "source", "method", "score", "predictor"]
    if len(w) != len(cells):
        raise SelfCheckError(f"cells_conf.csv has {len(cells)} lines, the report's compare entry {len(w)}")
    m = cells.astype({k: str for k in keys}).merge(w, on=keys, how="outer", suffixes=("", "_rep"), indicator=True)
    if (m["_merge"] != "both").any():
        raise SelfCheckError(f"{int((m['_merge'] != 'both').sum())} lines of cells_conf.csv and the report do not match")
    n = 0
    for c in CONF_FROM_REPORT:
        rc = "ratio_to_mstar_gm" if c == "ratio_gm" else c + "_rep"
        a, b = m[c].to_numpy(dtype=np.float64), m[rc].to_numpy(dtype=np.float64)
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        if not same.all():
            i = int(np.flatnonzero(~same)[0])
            raise SelfCheckError(f"cells_conf.csv {c} differs from the report at {m.loc[i, keys].tolist()}: "
                                 f"{a[i]!r} vs {b[i]!r}")
        n += a.size
    return f"cells_conf.csv: the {len(CONF_FROM_REPORT)} columns taken from E17_conf_report.csv are identical value by value to the original table ({len(cells)} rows, {n} values)"


def selection_check(cells: pd.DataFrame, selection: pd.DataFrame) -> tuple[list[str], float]:
    """Compare the 2023 M* coverage (both bases) and SW / M* ratio (KRG) with E17_dev_selection.csv.

    The selection's ratio (source "fam ÷ sw") is M* / SW over the same pairs, so SW / M* is compared with its inverse.

    Args:
        cells: cells_admin.csv rows of the development blocks.
        selection: evidence/E17_dev_selection.csv.

    Returns:
        (log lines, the largest absolute difference).

    Raises:
        SelfCheckError: A number is missing or differs by more than SEL_TOL.
    """
    sel = selection[selection["entry"] == MSTAR.label]
    lines: list[str] = []
    worst = 0.0
    for block in (b for b in BLOCKS if b.dev):
        c = cells[cells["block"] == block.key]
        checks: list[tuple[str, float, float]] = []
        for base in cr.BASES:
            ours = c[(c["row"] == "gapcal") & (c["base"] == base)]["cov_mean"]
            ref = sel[(sel["source"] == "fam") & (sel["dataset"] == block.dataset) & (sel["base"] == base)
                      & (sel["metric"] == "cov_mean")]["value"]
            if len(ours) != 1 or len(ref) != 1:
                raise SelfCheckError(f"selection check: {block.key} {base} M* coverage not found once")
            checks.append((f"M* coverage {base.upper()}", float(ours.iloc[0]), float(ref.iloc[0])))
        sw = c[(c["row"] == "sw") & (c["base"] == "krg")]["ratio_gm"]
        ref = sel[(sel["source"] == "fam ÷ sw") & (sel["dataset"] == block.dataset) & (sel["base"] == "krg")
                  & (sel["metric"] == "ratio_gm")]["value"]
        if len(sw) != 1 or len(ref) != 1:
            raise SelfCheckError(f"selection check: {block.key} SW / M* ratio not found once")
        checks.append(("SW ÷ M* (KRG) vs 1 ÷ (M* ÷ SW)", float(sw.iloc[0]), 1.0 / float(ref.iloc[0])))
        for what, a, b in checks:
            d = abs(a - b)
            worst = max(worst, d)
            lines.append(f"{block.name} {what}: cloud {a:.8f}, local selection {b:.8f}, difference {d:.2e}")
            if not d <= SEL_TOL:
                raise SelfCheckError(f"selection check: {block.key} {what} differs by {d:.3g} > {SEL_TOL:g}")
    return lines, worst


def _cov(row: pd.Series | None) -> str:
    """Coverage in %, bold when nominal and judged; a line that is not judged (unbounded-interval rule) is not bold.

    One convention for all tables (authors, 2026-11-13): where more than 5% of the intervals of a method are
    unbounded, its coverage (which counts them as covering) is printed without the nominal mark and its ratio is --.
    """
    if row is None or not pt._fin(row["cov_mean"]):
        return "--"
    s = f"{100.0 * float(row['cov_mean']):.1f}"
    return rf"\textbf{{{s}}}" if float(row["nominal"]) == 1.0 and not _unjudged(row) else s


def _ratio(row: pd.Series | None, is_ref: bool) -> str:
    """Interval-score ratio to GapCal; -- when absent or not judged (unbounded-interval rule)."""
    if row is None:
        return "--"
    if is_ref:
        return "1.00"
    if _unjudged(row) or not pt._fin(row["ratio_gm"]):
        return "--"
    s = f"{float(row['ratio_gm']):.2f}"
    lo, hi = row["ratio_lo"], row["ratio_hi"]
    if pt._fin(lo) and pt._fin(hi) and float(lo) <= 1.0 <= float(hi):
        s += CIRC
    return s


def admin_lookup(cells: pd.DataFrame, block: Block, base: str, spec: AdminRow) -> pd.Series | None:
    """The cells_admin.csv row of a table row in one block (an LR-only row from the LR base); None without a result."""
    used = spec.used_base(base)
    sel = cells[(cells["block"] == block.key) & (cells["base"] == used) & (cells["row"] == spec.key)]
    if sel.empty or not pt._fin(sel.iloc[0]["n_deploy"]):
        return None
    return sel.iloc[0]


def render_admin(cells: pd.DataFrame, base: str, table: str) -> pt.Rendered:
    """Full-width administrative table: ADMIN_ROWS x BLOCKS x (Cov., <85, Ratio).

    Args:
        cells: cells_admin.csv rows.
        base: krg or lr.
        table: File name (log).

    Returns:
        The table; an LR-only row in the KRG table carries paper_tables.LR_MARK and the LR numbers.
    """
    nb = len(BLOCKS)
    n_dev = sum(b.dev for b in BLOCKS)
    out = pt.Rendered([rf"\begin{{tabular}}{{@{{}}l*{{{3 * nb}}}{{r}}@{{}}}}", r"\toprule"])
    out.lines.append(rf" & \multicolumn{{{3 * n_dev}}}{{c}}{{Development data}} & "
                     rf"\multicolumn{{{3 * (nb - n_dev)}}}{{c}}{{Data not used before the method was frozen}} \\")
    out.lines.append(rf"\cmidrule(lr){{2-{1 + 3 * n_dev}}} \cmidrule(lr){{{2 + 3 * n_dev}-{1 + 3 * nb}}}")
    out.lines.append(" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{b.name} ({b.n_expected})}}" for b in BLOCKS)
                     + r" \\")
    out.lines.append(" ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(nb)))
    out.lines += ["Method & " + " & ".join([r"Cov.", r"$<$85", "Ratio"] * nb) + r" \\", r"\midrule"]
    prev = None
    for spec in ADMIN_ROWS:
        if prev is not None and spec.cls != prev:
            out.lines.append(r"\midrule")
        prev = spec.cls
        label = spec.label + (pt.LR_MARK if spec.pred == "lr" and base != "lr" else "")
        vals: list[str] = []
        for b in BLOCKS:
            row = admin_lookup(cells, b, base, spec)
            vals += [_cov(row), pt.pct0(row["below85"]) if row is not None else "--", _ratio(row, spec.key == "gapcal")]
            if row is None:
                out.problems.append(f"{table}: {spec.label} (`{spec.method}`) on {b.name} · {spec.used_base(base)} "
                                    "has no result, written as --")
                out.log.append(f"{table} | {spec.key} | {b.name} | base {spec.used_base(base)} | no result")
            else:
                out.log.append(
                    f"{table} | {spec.key} | {b.name} | base {spec.used_base(base)} | {spec.group} {spec.method} "
                    f"{spec.score} {row['predictor']} | deployments {int(row['n_deploy'])}/{b.n_expected} | cov "
                    f"{100 * float(row['cov_mean']):.2f} [{100 * float(row['cov_lo']):.2f}, "
                    f"{100 * float(row['cov_hi']):.2f}] nominal {int(row['nominal'])} | <85% {pt.pct0(row['below85'])}"
                    f" | >=90% {pt.pct0(row['share_ge90'])} | ratio {float(row['ratio_gm']):.4f} "
                    f"[{float(row['ratio_lo']):.4f}, {float(row['ratio_hi']):.4f}] pairs {int(row['ratio_n'])} "
                    f"excluded {int(row['ratio_excluded'])} | unbounded {_pctf(row.get('inf_share', NAN), 2)} "
                    f"judged {'no' if _unjudged(row) else 'yes'}")
        out.lines.append(f"{label} & " + " & ".join(vals) + rf" \\ % {spec.method} {spec.score} [{spec.group}]")
    out.lines += [r"\bottomrule", r"\end{tabular}"]
    return out


def _pctf(x: object, nd: int = 1) -> str:
    return f"{100.0 * float(x):.{nd}f}%" if pt._fin(x) else "--"  # type: ignore[arg-type]


def unjudged_notes(cells: pd.DataFrame, base: str) -> list[str]:
    """Head comment lines of tab_admin*.tex: the rule and every (block, row) of the table that is not judged.

    Args:
        cells: cells_admin.csv rows.
        base: krg or lr.

    Returns:
        LaTeX comment lines.
    """
    hits = []
    for spec in ADMIN_ROWS:
        for b in BLOCKS:
            row = admin_lookup(cells, b, base, spec)
            if _unjudged(row):
                hits.append(f"{b.name} {spec.key} ({spec.method}/{spec.score}, base {spec.used_base(base)}): "
                            f"unbounded {_pctf(row['inf_share'])}")  # type: ignore[index]
    head = [(f"% not compared on interval score: deployment mean of the share of unbounded (target, time) "
             f"pairs > {100 * vo.INF_SHARE_MAX:.0f}% or no finite interval score (Ratio --, Cov. not bold; unbounded "
             "pairs count as covered in Cov.)")]
    return head + [f"% not judged: {'; '.join(hits) if hits else 'none'}"]


# ----------------------------------------------------------------------------- 1.3 predictions

P_TEXT: dict[str, str] = {  # short forms for the table of the paper; full wording with decision rules: supplement
    "P1": r"\GapCal{} nominal, states of AQS 2024 held out",
    "P2": r"\GapCal{} nominal, states of AQS 2022 held out",
    "P3": r"\GapCal{} nominal, regions of AURN 2024 held out",
    "P4": r"\GapCal{} nominal, cluster and isolated hold-outs of AQS 2024",
    "P5": r"Split CP not nominal with states held out; earlier version covers less than \GapCal{}",
    "P6": r"SW nominal with states held out; interval score above that of \GapCal{}",
    "P7": r"Share of states below 85\%, \GapCal{} and SW (reported, not a prediction)",
    "P8": r"Density deficit ranks the states by the coverage of Split CP ({crit})",
    "P9": r"HCP-R$^{\dagger}$: interval score above that of \GapCal{}, states held out",
}
OUTCOME = {"holds": "holds", "fails": "fails", "report only": "reported"}


def _pval(rep: pd.DataFrame, entry: str, metric: str, year: str | None = None, base: str | None = None,
          split: str | None = None) -> Any:
    sel = rep[(rep["entry"] == entry) & (rep["metric"] == metric)]
    if year is not None:
        sel = sel[sel["year"].astype(str) == year]
    if base is not None:
        sel = sel[sel["base"] == base]
    if split is not None:
        sel = sel[sel["split"] == split]
    if len(sel) != 1:
        raise SelfCheckError(f"E17_conf_report.csv: {len(sel)} rows for {entry} {metric} {year} {base} {split}")
    return sel.iloc[0]["value"]


def _pc(x: Any) -> str:
    return f"{100.0 * float(x):.1f}"


def _rci(rep: pd.DataFrame, entry: str, metric: str, year: str) -> str:
    gm = float(_pval(rep, entry, metric, year, "krg"))
    lo = float(_pval(rep, entry, "ratio_lo", year, "krg"))
    hi = float(_pval(rep, entry, "ratio_hi", year, "krg"))
    return f"{gm:.2f} [{lo:.2f}, {hi:.2f}]"


def p8_criterion(frozen: dict[str, Any]) -> str:
    """The P8 criterion as frozen: rho threshold and largest mean difference (LaTeX)."""
    c = frozen["predictions_text"]["P8"]["criterion"]
    rho, diff = float(c["rho_min"]), float(c["mean_diff_max"])
    return rf"$\rho\ge{rho:g}$, means within {100 * diff:g} points"


def prediction_table(rep: pd.DataFrame, frozen: dict[str, Any]) -> pt.Rendered:
    """tab_predictions.tex: Prediction, Outcome, Result of P1-P9 from E17_conf_report.csv.

    Args:
        rep: The report's long table (year as str).
        frozen: evidence/E17_frozen.json.

    Returns:
        The table.

    Raises:
        SelfCheckError: The reading is not confirmation passed, a status is unknown or a number is not found once.
    """
    verdict = str(_pval(rep, "reading", "verdict"))
    if verdict != "confirmation passed":
        raise SelfCheckError(f"the reading is {verdict!r}, not 'confirmation passed'")
    res = {
        "P1": f"{_pc(_pval(rep, 'P1', 'cov_mean', '2024', 'krg'))} / {_pc(_pval(rep, 'P1', 'cov_mean', '2024', 'lr'))}",
        "P2": f"{_pc(_pval(rep, 'P2', 'cov_mean', '2022', 'krg'))} / {_pc(_pval(rep, 'P2', 'cov_mean', '2022', 'lr'))}",
        "P3": (f"{_pc(_pval(rep, 'P3', 'cov_mean', 'aurn2024', 'krg'))} / "
               f"{_pc(_pval(rep, 'P3', 'cov_mean', 'aurn2024', 'lr'))}"),
        # One convention for the Result column (2026-11-13, after the number check): "/" separates the kriging and
        # the linear predictor, ";" separates 2024 and 2022, and a single value is for the kriging predictor.
        "P4": ", ".join(f"{s} {_pc(_pval(rep, 'P4', 'cov_mean', '2024', 'krg', s))} / "
                        f"{_pc(_pval(rep, 'P4', 'cov_mean', '2024', 'lr', s))}" for s in ("cluster", "isolated")),
        "P5": (f"Split CP {_pc(_pval(rep, 'P5', 'scp_b_cov_mean', '2024', 'krg'))}; "
               f"{_pc(_pval(rep, 'P5', 'scp_b_cov_mean', '2022', 'krg'))}, earlier "
               f"{_pc(_pval(rep, 'P5', 'old_main_cov_mean', '2024', 'krg'))}; "
               f"{_pc(_pval(rep, 'P5', 'old_main_cov_mean', '2022', 'krg'))}"),
        "P6": "; ".join(_rci(rep, "P6", "ratio_sw_over_mstar_gm", y) for y in ("2024", "2022")),
        "P7": (r"\GapCal{} " + "; ".join(pt.pct0(_pval(rep, "P7", "mstar_below85", y, "krg")) for y in ("2024", "2022"))
               + ", SW " + "; ".join(pt.pct0(_pval(rep, "P7", "sw_below85", y, "krg")) for y in ("2024", "2022"))),
        "P8": "; ".join(f"{float(_pval(rep, 'P8', 'rho', y, 'krg')):.2f} / {float(_pval(rep, 'P8', 'rho', y, 'lr')):.2f}"
                        for y in ("2024", "2022")),
        "P9": "; ".join(_rci(rep, "P9", "ratio_hcp_over_mstar_gm", y) for y in ("2024", "2022")),
    }
    out = pt.Rendered([r"\begin{tabular}{@{}p{0.50\columnwidth}lp{0.27\columnwidth}@{}}", r"\toprule",
                       r"Prediction & Outcome & Result \\", r"\midrule"])
    for k, raw in P_TEXT.items():
        status = str(_pval(rep, k, "status"))
        if status not in OUTCOME:
            raise SelfCheckError(f"{k}: unknown status {status!r}")
        text = raw.format(crit=p8_criterion(frozen)) if k == "P8" else raw
        out.lines.append(f"{k}: {text} & {OUTCOME[status]} & {res[k]}" + rf" \\ % status {status}")
        out.log.append(f"tab_predictions.tex | {k} | status {status} -> {OUTCOME[status]} | result {res[k]}")
    out.lines += [r"\bottomrule", r"\end{tabular}"]
    out.comments.append(f"% reading: {verdict}; P8 criterion from evidence/E17_frozen.json: {p8_criterion(frozen)}")
    return out


def prediction_consistency(rep: pd.DataFrame, cells: pd.DataFrame) -> list[str]:
    """P1-P3 coverage, P6 and P9 ratios against the same numbers in cells_admin.csv (both from the csv; 1e-12)."""
    pairs = [("P1", "cov_mean", "2024", b, "aqs_2024", "gapcal", "cov_mean") for b in cr.BASES]
    pairs += [("P2", "cov_mean", "2022", b, "aqs_2022", "gapcal", "cov_mean") for b in cr.BASES]
    pairs += [("P3", "cov_mean", "aurn2024", b, "aurn_2024", "gapcal", "cov_mean") for b in cr.BASES]
    pairs += [("P6", "ratio_sw_over_mstar_gm", y, "krg", k, "sw", "ratio_gm")
              for y, k in (("2024", "aqs_2024"), ("2022", "aqs_2022"))]
    pairs += [("P9", "ratio_hcp_over_mstar_gm", y, "krg", k, "hcp", "ratio_gm")
              for y, k in (("2024", "aqs_2024"), ("2022", "aqs_2022"))]
    lines = []
    for entry, metric, year, base, block, row, col in pairs:
        a = float(_pval(rep, entry, metric, year, base))
        c = cells[(cells["block"] == block) & (cells["base"] == base) & (cells["row"] == row)][col]
        if len(c) != 1 or not _close(a, c.iloc[0], CSV_TOL):
            raise SelfCheckError(f"{entry} {metric} {year} {base}: {a} vs cells_admin {list(c)}")
        lines.append(f"{entry} {metric} {year} {base} = cells_admin {block} {row} {col}")
    return lines


# ----------------------------------------------------------------------------- 1.4 numbers list

NUMBER_ROWS = ("gapcal", "sw", "slscp", "gscp", "hcp", "scp_b", "loo_t_sc")


def _civ(m: object, lo: object, hi: object, pct: bool) -> str:
    f = (lambda x: f"{100 * float(x):.1f}") if pct else (lambda x: f"{float(x):.2f}")  # type: ignore[arg-type]
    if not pt._fin(m):
        return "--"
    return f"{f(m)} [{f(lo)}, {f(hi)}]" if pt._fin(lo) and pt._fin(hi) else f(m)


def best_all_tally(cells: pd.DataFrame, base: str) -> dict[str, int]:
    """Counts of tab_best_all over the 10 gap cells: GapCal nominal, competitor nominal, wider / tie / sharper."""
    spec = next(r for r in v3_main_rows(False) if r.key == "gapcal")
    t = {"n": 0, "gapcal_nominal": 0, "competitor_nominal": 0, "above": 0, "contains": 0, "below": 0, "too_few": 0}
    with ref_switched(v3_main_rows(False)):
        for d in pt.ENV:
            for s in pt.GAP_SCHEMES:
                g, _u = pt.lookup(cells, d, s, base, spec)
                bc = pt.best_competitor(cells, d, s, base)
                t["n"] += 1
                t["gapcal_nominal"] += int(g is not None and g["nominal"] == "yes")
                if bc is not None:
                    t["competitor_nominal"] += 1
                    t[pt._verdict_class(bc[1])] += 1
    return t


def numbers_md(admin: pd.DataFrame, synth: pd.DataFrame, command: str, stamp: str,
               conf: pd.DataFrame | None = None) -> str:
    """numbers_v3.md: the numbers the text quotes, with their table, cell and variant."""
    lab = {r.key: r for r in ADMIN_ROWS}
    L = [f"# List of the numbers of the third-version paper tables ({stamp})", "", (f"Command: `{command}`. All numbers come from cells_admin.csv, cells.csv and the .tex files of this "
         "directory; coverage and shares in %, ratio = geometric mean of the per-deployment interval-score ratios method ÷ GapCal [95% interval]."), "",
         "## 1. Administrative gaps (tab_admin.tex = KRG, tab_admin_lr.tex = LR)", "",
         "| block | predictor | method | variant (group) | coverage [95% interval] | nominal | <85% | ≥90% | ≥89% | ratio [95% interval] | source |",
         "|---|---|---|---|---|---|---:|---:|---:|---|---|"]
    for b in BLOCKS:
        for base in cr.BASES:
            for key in NUMBER_ROWS:
                spec = lab[key]
                r = admin_lookup(admin, b, base, spec)
                tab = "tab_admin.tex" if base == "krg" else "tab_admin_lr.tex"
                if r is None:
                    L.append(f"| {b.name} | {base.upper()} | {spec.label} | `{spec.method}` ({spec.group}) "
                             f"| -- | -- | -- | -- | -- | -- | {tab}, column block {b.name} |")
                    continue
                ratio = "1.00 (itself)" if key == "gapcal" else _civ(r["ratio_gm"], r["ratio_lo"], r["ratio_hi"], False)
                L.append(f"| {b.name} | {base.upper()} | {spec.label} | `{spec.method}` ({spec.group}, "
                         f"{r['predictor']}) | {_civ(r['cov_mean'], r['cov_lo'], r['cov_hi'], True)} "
                         f"| {'yes' if float(r['nominal']) == 1 else 'no'} | {pt.pct0(r['below85'])} "
                         f"| {pt.pct0(r['share_ge90'])} | {pt.pct0(r['share_ge89'])} "
                         f"| {ratio} | {tab}, column block {b.name}, row {spec.label} |")
    for base in cr.BASES:
        L += ["", f"## 2. Ten synthetic-gap cells ({base.upper()}): GapCal (`{REF_V3}`)", "",
              "| network | hold-out | deployments | coverage [95% interval] | nominal | <85% | source |", "|---|---|---:|---|---|---:|---|"]
        k = 0
        for d in pt.ENV:
            for s in pt.GAP_SCHEMES:
                r = pt.variant_row(synth, d, s, base, REF_V3)
                tab = "tab_main.tex" if base == "krg" else "tab_main_lr.tex"
                if r is None:
                    L.append(f"| {pt.DS_NAMES[d]} | {s} | -- | -- | -- | -- | {tab} |")
                    continue
                k += int(r["nominal"] == "yes")
                L.append(f"| {pt.DS_NAMES[d]} | {s} | {int(r['n_deploy'])} | "
                         f"{_civ(r['cov_mean'], r['cov_lo'], r['cov_hi'], True)} | {r['nominal']} | "
                         f"{pt.pct0(r['below85'])} | {tab}, {pt.DS_NAMES[d]} {s}, GapCal row |")
        L += ["", f"Nominal cells ({base.upper()}): {k}/10."]
    L += ["", "## 3. tab_best_all summary (strongest nominal competitor ÷ GapCal)", ""]
    for base in cr.BASES:
        t = best_all_tally(synth, base)
        L.append(f"- {'tab_best_all.tex (KRG)' if base == 'krg' else 'tab_best_all_lr.tex (LR)'}: of {t['n']} cells, GapCal nominal "
                 f"in {t['gapcal_nominal']}; with a nominal competitor {t['competitor_nominal']}, of which the strongest competitor "
                 f"is significantly wider (ratio interval lower end > 1) in {t['above']}, not separable (interval contains "
                 f"1) in {t['contains']}, significantly narrower (upper end < 1) in {t['below']}, too few pairs in {t['too_few']}.")
    if conf is not None:
        L += unbounded_md(admin, conf)
    return "\n".join(L) + "\n"


def _pn(x: object) -> str:
    return f"{100.0 * float(x):.2f}" if pt._fin(x) else "--"  # type: ignore[arg-type]


def _yes(row: pd.Series) -> str:
    if _unjudged(row):
        return "no"
    v = row.get("judged", NAN)
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else "yes"


def unbounded_md(admin: pd.DataFrame, conf: pd.DataFrame) -> list[str]:
    """numbers_v3.md section 4: lines with inf_share > INF_LIST_MIN in the six blocks and the 16 confirmation cells."""
    L = ["", "## 4. Unbounded intervals", "",
         (f"Rule (E7, `INF_SHARE_MAX` = {vo.INF_SHARE_MAX:g} of `code/e11_vs_opponents.py` and `MethodSummary.judged`): if the deployment mean of the share of "
          "unbounded (target, time) pairs of a cell exceeds 5%, or there is no finite interval score, the line takes no part in the interval-score comparison "
          "(not judged). An unbounded interval counts as covering, so cov_mean includes the unbounded pairs; cov_finite_mean is computed over the bounded "
          f"pairs only (deployment mean; -- when it cannot be computed). Listed below: every (cell, method) with inf_share > {100 * INF_LIST_MIN:g}%."), "",
         "### 4.1 Six administrative blocks (cells_admin.csv)", "",
         "| block | base | row | method (group, predictor) | inf_share % | cov_mean % | cov_finite_mean % | judged |",
         "|---|---|---|---|---:|---:|---:|---|"]
    a = admin[pd.to_numeric(admin["inf_share"], errors="coerce") > INF_LIST_MIN]
    names = {b.key: b.name for b in BLOCKS}
    for r in a.itertuples(index=False):
        s = pd.Series(r._asdict())
        L.append(f"| {names.get(r.block, r.block)} | {r.base.upper()} | {r.row} | `{r.method}`/{r.score} ({r.group}, "
                 f"{r.predictor}) | {_pn(r.inf_share)} | {_pn(r.cov_mean)} | "
                 f"{_pn(r.cov_finite_mean)} | {_yes(s)} |")
    if a.empty:
        L.append("| none | | | | | | | |")
    L += ["", "### 4.2 Confirmation data, 16 cells (cells_conf.csv)", "",
          "| year | hold-out | base | method (group, predictor) | nominal | inf_share % | cov_mean % | cov_finite_mean % | judged |",
          "|---|---|---|---|---|---:|---:|---:|---|"]
    c = conf[pd.to_numeric(conf["inf_share"], errors="coerce") > INF_LIST_MIN]
    for r in c.itertuples(index=False):
        s = pd.Series(r._asdict())
        L.append(f"| {r.year} | {r.split} | {r.base.upper()} | `{r.method}`/{r.score} ({r.source}, {r.predictor}) | "
                 f"{'yes' if float(r.nominal) == 1 else 'no'} | {_pn(r.inf_share)} | "
                 f"{_pn(r.cov_mean)} | {_pn(r.cov_finite_mean)} | {_yes(s)} |")
    if c.empty:
        L.append("| none | | | | | | | | |")
    gm = pd.to_numeric(admin.loc[admin["row"] == "gapcal", "inf_share"], errors="coerce")
    cm = pd.to_numeric(conf.loc[conf["is_mstar"] == 1, "inf_share"], errors="coerce")
    L += ["", (f"Largest inf_share of GapCal (M\\*) over all cells: six administrative blocks {_pctf(gm.max(), 3)} ({int(gm.notna().sum())} "
               f"block × predictor pairs), 16 confirmation cells {_pctf(cm.max(), 3)} ({int(cm.notna().sum())} cells).")]
    return L


# ----------------------------------------------------------------------------- build


@dataclass(frozen=True)
class Paths:
    """Every input path."""

    e12_ours: tuple[Path, ...]
    e12_cheap: tuple[Path, ...]
    e12_heavy: tuple[Path, ...]
    dev: DevRoots
    conf_runs: Path
    conf_report: Path
    frozen: Path
    selection: Path


def build_admin(paths: Paths, report: pd.DataFrame, frozen: dict[str, Any]
                ) -> tuple[AdminResult, pd.DataFrame]:
    """cells_admin.csv rows of the six blocks, cells_conf.csv rows of the confirmation cells, and their self-checks
    (nothing written).

    Returns:
        (administrative result, cells_conf.csv rows).
    """
    res = AdminResult(pd.DataFrame())
    parts, conf_parts = [], []
    for b in BLOCKS:
        logger.info("administrative block %s", b.key)
        if b.dev:
            yd = load_dev_block(b, paths.dev)
            w = compare_wide(yd)
            r = admin_cells(b, yd, w, None)
        else:
            yd = load_conf_block(b, frozen, paths.conf_runs, synth=True)
            w_all = compare_wide(yd, None)
            r = admin_cells(b, yd, report_wide(report, b.year), w_all[w_all["split"] == "admin"])
            cc, msg = conf_cells(yd, report_wide(report, b.year, None), w_all)
            conf_parts.append(cc)
            res.checks.append(msg)
        parts.append(r.cells)
        res.log += r.log
        res.problems += r.problems
        res.checks += r.checks
    res.cells = pd.concat(parts, ignore_index=True)
    sel_lines, worst = selection_check(res.cells, pd.read_csv(paths.selection))
    res.checks += [f"Largest difference of the three 2023 blocks from the local selection results ({paths.selection}): {worst:.3g} (tolerance {SEL_TOL:g})", *sel_lines]
    conf = pd.concat(conf_parts, ignore_index=True)
    res.checks.append(check_conf_against_report(conf, report))
    return res, conf


def mstar_unbounded(admin: pd.DataFrame, conf: pd.DataFrame) -> list[str]:
    """Warning lines for every M* line (GapCal of cells_admin, is_mstar of cells_conf) with inf_share other than 0."""
    out = []
    a = admin[(admin["row"] == "gapcal") & (pd.to_numeric(admin["inf_share"], errors="coerce") != 0)
              & admin["inf_share"].notna()]
    out += [f"cells_admin {r.block} {r.base}: GapCal inf_share = {float(r.inf_share):.6g}"
            for r in a.itertuples(index=False)]
    c = conf[(conf["is_mstar"] == 1) & (pd.to_numeric(conf["inf_share"], errors="coerce") != 0)
             & conf["inf_share"].notna()]
    out += [f"cells_conf {r.year} {r.split} {r.base}: M* ({r.source} {r.method}) inf_share = {float(r.inf_share):.6g}"
            for r in c.itertuples(index=False)]
    return out


def _write_tex(out_dir: Path, name: str, t: pt.Rendered, head: list[str]) -> None:
    (out_dir / name).write_text("\n".join([*head, *t.lines, *t.comments]) + "\n")


def build(paths: Paths, out_dir: Path, command: str) -> int:
    """Compute every table, run the self-checks, then write the outputs.

    Args:
        paths: Inputs.
        out_dir: Output directory (created).
        command: Command line recorded in the files.

    Returns:
        0 complete; 1 written with completeness problems (listed first in build.log).

    Raises:
        SelfCheckError: A self-check failed (nothing written).
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    report = pd.read_csv(paths.conf_report, low_memory=False, dtype={"year": str})
    frozen = json.loads(paths.frozen.read_text(encoding="utf-8"))
    if frozen["mstar"]["variant"] != MSTAR.variant or frozen["mstar"]["admin_group"] != MSTAR.admin_group or \
            frozen["mstar"]["synth_variant"] != REF_V3:
        raise SelfCheckError(f"the frozen M* {frozen['mstar']} is not the one of this script")
    admin, conf = build_admin(paths, report, frozen)
    m_inf = mstar_unbounded(admin.cells, conf)
    for s in m_inf:
        logger.warning("M* with unbounded pairs: %s", s)
    preds = prediction_table(report, frozen)
    pcons = prediction_consistency(report, admin.cells)
    logger.info("synthetic gaps")
    inp = pt.load_inputs(paths.e12_ours, paths.e12_cheap, paths.e12_heavy, None)
    syn = build_synthetic(inp)
    adm_tabs = {"tab_admin.tex": render_admin(admin.cells, "krg", "tab_admin.tex"),
                "tab_admin_lr.tex": render_admin(admin.cells, "lr", "tab_admin_lr.tex")}
    problems = [*syn.problems, *admin.problems]
    numbers = numbers_md(admin.cells, syn.cells, command, stamp, conf)
    out_dir.mkdir(parents=True, exist_ok=True)
    syn.cells.to_csv(out_dir / "cells.csv", index=False, float_format="%.6g")
    admin.cells.to_csv(out_dir / "cells_admin.csv", index=False, float_format="%.10g")
    conf.to_csv(out_dir / "cells_conf.csv", index=False)  # full precision: the report columns are copied exactly
    synth_head = pt._tex_head(len(syn.problems), command, stamp)
    for name, t in syn.tabs.items():
        _write_tex(out_dir, name, t, synth_head)
    for (name, t), base in zip(adm_tabs.items(), ("krg", "lr"), strict=True):
        _write_tex(out_dir, name, t, [f"% generated {stamp} by: {command}", *unjudged_notes(admin.cells, base)])
    _write_tex(out_dir, "tab_predictions.tex", preds, [f"% generated {stamp} by: {command}"])
    (out_dir / "numbers_v3.md").write_text(numbers, encoding="utf-8")
    lines = [f"# paper_tables_v3.py build log ({stamp})", f"command: {command}", "",
             "## !!! M* (GapCal) lines with unbounded pairs: " + (str(len(m_inf)) if m_inf else "none (all 0)"), "",
             *(f"- !!! {s}" for s in m_inf), "",
             f"## Completeness problems: {len(problems)}" + ("" if problems else " (complete)"), "",
             *(f"{i + 1}. {s}" for i, s in enumerate(problems)), "",
             "## Self-checks (all passed; a failure stops the build before anything is written)", "",
             *(f"- {s}" for s in admin.checks), *(f"- Prediction table consistent with cells_admin: {s}" for s in pcons), "",
             "## Administrative tables: pairing exclusions and absent extra rows", "", *(f"- {s}" for s in admin.log), "",
             "## Synthetic tables: notes", "", *syn.notes, "",
             "## Inputs", "",
             (f"- Synthetic gaps: --e12-ours {', '.join(map(str, paths.e12_ours))}; --e12-cheap "
             f"{', '.join(map(str, paths.e12_cheap))}; --e12-heavy {', '.join(map(str, paths.e12_heavy))}"),
             (f"- Administrative gaps 2023: M* and hcp_jk from {paths.dev.fam} (group e17fam), e12_ours.py "
             f"variants from {paths.dev.ours}, competitors from {paths.dev.cheap}, {paths.dev.heavy}"),
             (f"- Confirmation years: numbers from {paths.conf_report} (entry compare / P1–P9), "
             f"deployment-level coverage from {paths.conf_runs}; frozen file {paths.frozen}"), "",
             "## Numbers per table", ""]
    for name, t in {**syn.tabs, **adm_tabs, "tab_predictions.tex": preds}.items():
        lines += [f"### {name}", "", *t.log, *t.comments, ""]
    (out_dir / "build.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("wrote %s (%d problems)", out_dir, len(problems))
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 complete; 1 written with completeness problems; 3 a self-check failed (nothing written).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="every v3 table, cells.csv, cells_admin.csv, numbers_v3.md and build.log")
    p.add_argument("--e12-ours", type=Path, nargs="+", default=[Path("runs/e12_ours")])
    p.add_argument("--e12-cheap", type=Path, nargs="+", default=[Path("runs/e12_cheap")])
    p.add_argument("--e12-heavy", type=Path, nargs="+", default=[Path("runs/e12_heavy")])
    p.add_argument("--dev-fam", type=Path, default=Path("runs/e17_dev/fam"))
    p.add_argument("--dev-ours", type=Path, default=Path("runs/e13_admin/ours"))
    p.add_argument("--dev-cheap", type=Path, default=Path("runs/e13_admin/cheap"))
    p.add_argument("--dev-heavy", type=Path, default=Path("runs/e13_admin/heavy"))
    p.add_argument("--conf-runs", type=Path, default=Path("runs/e17_conf"))
    p.add_argument("--conf-report", type=Path, default=Path("evidence/E17_conf_report.csv"))
    p.add_argument("--frozen", type=Path, default=Path("evidence/E17_frozen.json"))
    p.add_argument("--selection", type=Path, default=Path("evidence/E17_dev_selection.csv"))
    p.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/paper_tables_v3.py", *(argv if argv is not None else sys.argv[1:])])
    forbidden = {(ROOT / "paper" / "tables" / d).resolve() for d in ("results", "")} | {(ROOT / "evidence").resolve()}
    if args.out_dir.resolve() in forbidden:
        logger.error("--out-dir %s is an existing read-only directory", args.out_dir)
        return 2
    paths = Paths(tuple(args.e12_ours), tuple(args.e12_cheap), tuple(args.e12_heavy),
                  DevRoots(args.dev_fam, args.dev_ours, args.dev_cheap, args.dev_heavy), args.conf_runs,
                  args.conf_report, args.frozen, args.selection)
    try:
        return build(paths, args.out_dir, command)
    except SelfCheckError as exc:
        logger.error("self-check failed, nothing written: %s", exc)
        return 3


if __name__ == "__main__":
    sys.exit(main())
