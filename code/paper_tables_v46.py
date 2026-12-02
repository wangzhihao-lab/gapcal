"""Confirmation tables of paper version 4.6, regenerated from the stored outputs (read only; nothing is run).

Five data sets: AQS 2024 (46 states), AQS 2022 (42 states), AURN 2024 (12 regions), EEA 2024 (23 countries), EEA 2025
(23 countries). Two protocols: the frozen one (calibration and test times interleaved; runs/e17_conf/<set>/<group>,
runs/e23_eea/<year>/<group>) and rule R (calibration on the previous block, test on the block, blocks 2-6 pooled per
deployment; runs/e20_time/R_b2..R_b6/<set>/<group>, runs/e23_eea/R_b2..R_b6/eea2024/<group>; not run on EEA 2025).

Outputs (paper/tables/v3/):
1. tab_confirm.tex (kriging predictor) and tab_confirm_lr.tex (linear predictor): full width; per data set Cov.
   (frozen), Roll. (rule R; EEA 2025 has no Roll. column), <85 and Ratio (frozen). 15 rows (CONFIRM_ROWS): the 16 rows
   of BASE_ROWS without loo_t_sc. BASE_ROWS = paper_tables_v3.ADMIN_ROWS in their order, with two rows of
   paper_tables_v3.ADMIN_EXTRA inserted: naive_snap before SW (in the class of SW) and gam_t_global_f01_gw (GapCal-RW,
   label of paper_tables_v3b.ABL_ROWS) before GapCal. loo_t_sc ("Split CP, learned scale", ours group) was not run
   under rule R or on EEA; it left table 1 on 2026-11-18 (TABLE1_LEFT_OUT) and stays row 2 of tab_ablation_conf*.tex,
   in cells_v46.csv and in numbers_v46.md; every BASE_ROWS row is still computed and checked. The naive_snap row is labelled
   "Split CP (per time)": code/e7_opponents.py naive_snapshot is a split conformal interval per test time on the
   monitored sensors (centre = mean of the fitted readings, half-width = conformal quantile of the calibration
   residuals, one interval for every target), not a kriging-variance interval; paper_tables_v3.py and
   e19_weighted_coverage.py call it "Kriging interval", a misnomer kept there because those files are frozen.
2. tab_ablation_conf.tex, tab_ablation_conf_lr.tex: the rows and layout of tab_ablation.tex (paper_tables_v3b.ABL_ROWS)
   on AQS 2024, AURN 2024 and EEA 2024. The AQS and AURN cells come from paper_tables_v3b.ablation_frame (the existing
   cells_admin.csv and evidence/E18_family_*.csv) and must equal the same cells of tab_ablation*.tex string by string.
   EEA 2024: rows of the e17fam, cheap and heavy groups from the frozen-protocol outputs; GapCal-R (fam_pac_t) from
   runs/e23_eea_family through e18_family_report.load / build (section 5, the code that wrote the E18_family csv read
   by the existing table) and paper_tables_v3b.e18_row; the ours rows (2-5) were not run on EEA in the confirmation
   (empty cells) and are filled from E26 when runs/e26_eea_ours is there (item 6).
   tab_ablation_conf_compact.tex (kriging predictor, single column): a subset of tab_ablation_conf.tex with its 11 rows,
   row order and midrules; Pool, Scale, Weights or rule merged into one label (COMPACT_LABELS; the rows with a method
   name carry a superscript letter, COMPACT_MARKS, named in the head comment); Cov. and Ratio of the three data sets. Before anything is written, every number cell is compared string by string with the
   same cell of tab_ablation_conf.tex (check_compact; a mismatch: exit 3, nothing written).
3. tab_eea_rolling.tex: EEA 2024, kriging and linear panels, Interl. / Rolling / Ratio as tab_timeorder.tex
   (e20_report.render_timeorder itself, rows 1-13, 15, 16 of table 1).
4. cells_v46.csv: one line per data set x base x row x protocol (floats %.10g). numbers_v46.md: the numbers for the
   text, the checks and the points left open.
5. Kriging interval (E25, plan/E25_krigvar_design.md; added after the confirmations, not in E5's list of opponents;
   kriging predictor only): every number from code/e25_report.compute (the functions above: e20_report.summarize,
   pool_blocks, paper_tables_v3._shares_of; e19_weighted_coverage for the coverage of all readings). tab_confirm.tex
   gets a first row "Kriging interval" with the section mark, a class of its own followed by a midrule
   (tab_confirm_lr.tex does not); tab_eea_rolling.tex gets the same row first in its kriging panel (followed by
   addlinespace, the panel's
   separator). tab_krigvar.tex (supplement): one row per E25 setting (frozen protocol, then rule R). numbers_v46c.md:
   the E25 numbers for the text. cells_v46.csv, numbers_v46.md and the ablation tables do not change.
   Checks: the E25 numbers equal evidence/E25_krigvar.csv as written there (%.10g); GapCal's numbers of e25_report
   equal this script's GapCal cells; the rule-R deployments pooled are those of e20_report.analyse.
6. E26 (plan/E26_eea_ablation_design.md; added after the confirmations): rows 2-5 of tab_ablation_conf*.tex (ours
   group) on EEA 2024 from --e26-dir (default runs/e26_eea_ours/eea2024/ours, code/e12_ours.py run on the local
   machine). Read only when evidence/E26_acceptance_checks.txt (--e26-accept) holds the line ACCEPTANCE: PASS (else
   exit 3); an absent directory leaves the rows empty as before. The reading (read_ours) is the one of the first
   confirmation's ours rows: e17_conf_report.load_group of the ours group (administrative split), frozen_records
   (e20_report.summarize, paper_tables_v3._shares_of), GapCal of the data set's e17fam rows as the ratio's denominator.
   Two self-checks before anything is written (exit 3 otherwise): (1) the same reading of runs/e17_conf/y2024/ours
   gives rows 2-5 of AQS 2024 in the existing tab_ablation_conf.tex / _lr.tex string by string (and this script's
   AQS 2024 cells within 1e-12); (2) loo_global_sc (SCP-b) of the E26 outputs gives the Cov. string of row 1 (scp_b,
   cloud) of EEA 2024. The E26 cells live in Results.abl_added: tab_confirm*.tex, tab_eea_rolling.tex,
   tab_krigvar.tex, cells_v46.csv, numbers_v46.md and numbers_v46c.md do not change. Subcommand e26-report writes
   evidence/E26_eea_ablation.md and .csv (tables A and B, per-deployment rows) after the same computation and checks.

Every number comes from the functions of the frozen scripts (imported, not changed):
* per-deployment rows: e17_conf_report.load_year (pairing exclusions included), e20_report.line_rows;
* frozen protocol: e20_report.summarize (e17_conf_report.stats and ratio, paper_tables_v3.rule_stats) and
  paper_tables_v3._shares_of, as in e23_conf_report.comparison;
* rule R: e20_report.analyse (pool_blocks, summarize, bootstrap of the pooled coverage, paired difference R - frozen),
  called for AQS / AURN as e20_report.main does and for EEA through e23_conf_report.rule_r_analysis; analyse and the
  table renderer read the module constant e20_report.ROWS, which is set to the 15 rows of table 1 without the ours
  group while they run and restored afterwards (rows_switched); the shares of the pooled rows: pool_blocks again on
  the same inputs and _shares_of;
* cell strings: paper_tables_v3._cov / _ratio, paper_tables.pct0, e20_report.cov_cell / ratio_cell.

Checks (any failure: exit 3, nothing written):
1. Every value that paper/tables/v3/cells_admin.csv (written %.10g), evidence/E20_timeorder.csv and
   evidence/E23_conf_report.csv already hold for the same data set, base, line, protocol and statistic equals the
   recomputed value written the file's way (difference <= 1e-9); counts and largest differences are reported.
2. The numbers computed independently from targets.csv (EXPECTED) agree when rounded as given.
3. Every cell shown has the data set's number of deployments (46, 42, 12, 23, 23).
4. Consistency: analyse's frozen numbers equal the frozen-protocol summaries; the pooled-row shares rest on the same
   deployments and coverage as analyse; GapCal of the GapCal-R run equals GapCal of e17fam (paper_tables_v3b's
   tolerances); the cells shared with tab_admin*.tex, tab_eea.tex, tab_timeorder.tex and tab_ablation*.tex are equal
   string by string.

No directory whose name starts with an underscore and no runs/e24_eea_lag is read (exit 2 if one is given).

Run (from the project root; reads several thousand csv files):
    .venv/bin/python -I code/paper_tables_v46.py build --out-dir paper/tables/v3
    .venv/bin/python -I code/paper_tables_v46.py e26-report


"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import re
import shlex
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_vs_opponents as vo
import e17_conf_report as cr
import e18_family_report as efr
import e20_report as e20r
import e23_conf_report as e23
import e25_report as e25r
import paper_tables as pt
import paper_tables_v3 as v3
import paper_tables_v3b as v3b
import uk_e7_report as er

__all__ = [
    "ABL_SETS",
    "BASE_ROWS",
    "CONFIRM_ROWS",
    "DATASETS",
    "EXPECTED",
    "FROZEN_ROWS",
    "ROLL_ROWS",
    "TABLE1_LEFT_OUT",
    "CheckReport",
    "DataSet",
    "Paths",
    "Results",
    "SelfCheckError",
    "abl_cell",
    "add_e26",
    "build",
    "check_cells_admin",
    "check_compact",
    "check_counts",
    "check_e20",
    "check_e23",
    "check_expected",
    "check_tex",
    "compute",
    "e26_report",
    "main",
    "read_ours",
    "render_ablation_compact",
    "render_ablation_conf",
    "render_confirm",
    "render_rolling",
    "rows_switched",
]

logger = logging.getLogger(__name__)

NAN = float("nan")
BASES: tuple[str, ...] = cr.BASES  # krg, lr
FROZEN, ROLL = "frozen", "R"
ADMIN = "admin"
R_TAGS: tuple[str, ...] = tuple(e20r.tag_of("R", b) for b in e20r.R_BLOCKS_DEFAULT)  # R_b2 .. R_b6
TOL = 1e-9  # check 1: largest difference allowed once written the file's way
CELLS_FMT = "%.10g"  # float format of cells_admin.csv and cells_v46.csv
OUTPUTS: tuple[str, ...] = ("tab_confirm.tex", "tab_confirm_lr.tex", "tab_ablation_conf.tex",
                            "tab_ablation_conf_lr.tex", "tab_ablation_conf_compact.tex", "tab_eea_rolling.tex",
                            "tab_krigvar.tex", "cells_v46.csv", "numbers_v46.md", "numbers_v46c.md")
SET_TOTAL = "set"
GAPCAL_R = "gapcal_r"  # row key of the per-region rule fam_pac_t (cells_v46.csv)


class SelfCheckError(RuntimeError):
    """A check failed; nothing is written."""


# ----------------------------------------------------------------------------- data sets and rows


@dataclass(frozen=True)
class DataSet:
    """One column group of the confirmation tables.

    Attributes:
        key: Key in cells_v46.csv (the block key of cells_admin.csv for AQS / AURN, the E23 year for EEA).
        name: Header name.
        n_expected: Deployments (held-out units) every cell must have.
        source: "e17" (evidence/E17_frozen.json, runs/e17_conf, runs/e20_time) or "e23" (evidence/E23_frozen.json,
            runs/e23_eea, runs/e23_eea_family).
        year: Year label of the frozen file (2024, 2022, aurn2024, eea2024, eea2025).
        rolling: Rule R was run on this data set.
    """

    key: str
    name: str
    n_expected: int
    source: str
    year: str
    rolling: bool


DATASETS: tuple[DataSet, ...] = (
    DataSet("aqs_2024", "AQS 2024", 46, "e17", "2024", True),
    DataSet("aqs_2022", "AQS 2022", 42, "e17", "2022", True),
    DataSet("aurn_2024", "AURN 2024", 12, "e17", "aurn2024", True),
    DataSet("eea2024", "EEA 2024", 23, "e23", "eea2024", True),
    DataSet("eea2025", "EEA 2025", 23, "e23", "eea2025", False),
)
DS = {d.key: d for d in DATASETS}
ABL_SETS: tuple[str, ...] = ("aqs_2024", "aurn_2024", "eea2024")
ROLLING_TABLE_SET = "eea2024"

_BY_KEY: dict[str, v3.AdminRow] = {r.key: r for r in (*v3.ADMIN_ROWS, *v3.ADMIN_EXTRA)}
REF = "gapcal"
GW = "fam_f01_gw"
NAIVE = "naive_snap"
# naive_snap: "Kriging interval" in paper_tables_v3.ADMIN_EXTRA and e19_weighted_coverage.py (frozen files, a
# misnomer); it is the split conformal interval per test time of code/e7_opponents.py naive_snapshot.
NAIVE_LABEL = "Split CP (per time)"
GW_LABEL = next(r.name for r in v3b.ABL_ROWS if r.variant == "gam_t_global_f01_gw")  # \GapCal{}-RW
# Kriging interval (E25): the kriging predictor's own interval, added after the confirmations (kriging tables only)
K_KEY = e25r.K_ROW.key  # krigvar
K_LABEL = r"Kriging interval$^{\S}$"
K_SPEC = replace(e25r.K_ROW, label=K_LABEL)
K_BASE = "krg"
K_NOTE = (r"% $^{\S}$ Kriging interval = E25, added after the confirmations and not in E5's list of opponents: the "
          "kriging predictor's own interval f +- z sigma_OK (ordinary-kriging variance with the nugget, the "
          "predictor's neighbours and covariance, z = Phi^-1(0.95)), no calibration (code/e25_krigvar.py, "
          "plan/E25_krigvar_design.md); numbers by code/e25_report.py (evidence/E25_krigvar.csv) with the statistics "
          "of every other row")


def confirm_rows() -> tuple[v3.AdminRow, ...]:
    """The 16 base rows: ADMIN_ROWS in order, naive_snap before SW and GapCal-RW before GapCal.

    Returns:
        The rows; the two inserted rows take the class of the row they precede and in_table True.
    """
    out: list[v3.AdminRow] = []
    for r in v3.ADMIN_ROWS:
        if r.key == "sw":
            out.append(replace(_BY_KEY[NAIVE], label=NAIVE_LABEL, cls=r.cls, in_table=True))
        if r.key == REF:
            out.append(replace(_BY_KEY[GW], label=GW_LABEL, cls=r.cls, in_table=True))
        out.append(r)
    return tuple(out)


# loo_t_sc (Split CP, learned scale; ours group): not run under rule R or on EEA, so its Roll. and EEA cells were
# empty; left out of table 1 on 2026-11-18, kept as row 2 of tab_ablation_conf*.tex (the authors' request)
TABLE1_LEFT_OUT: frozenset[str] = frozenset({"loo_t_sc"})
BASE_ROWS: tuple[v3.AdminRow, ...] = confirm_rows()  # computed and checked (cells_v46.csv, tab_admin*.tex lines)
CONFIRM_ROWS: tuple[v3.AdminRow, ...] = tuple(r for r in BASE_ROWS if r.key not in TABLE1_LEFT_OUT)  # table 1
ROLL_ROWS: tuple[v3.AdminRow, ...] = tuple(r for r in BASE_ROWS if r.group != "ours")  # not rerun under rule R
FROZEN_ROWS: tuple[v3.AdminRow, ...] = (*BASE_ROWS, *(r for r in v3.ADMIN_EXTRA
                                                       if r.key not in {c.key for c in BASE_ROWS}))
ROW = {r.key: r for r in FROZEN_ROWS}

# Check 2: numbers computed independently from targets.csv (kriging predictor), as given: (data set, row, protocol,
# statistic, value, decimals). Coverage statistics in %, ratios as they are.
EXPECTED: tuple[tuple[str, str, str, str, float, int], ...] = (
    ("eea2024", REF, FROZEN, "cov_mean", 89.99, 2), ("eea2024", REF, ROLL, "cov_mean", 87.58, 2),
    ("eea2024", GW, FROZEN, "cov_mean", 94.51, 2), ("eea2024", GW, FROZEN, "cov_lo", 92.51, 2),
    ("eea2024", GW, FROZEN, "cov_hi", 96.50, 2), ("eea2024", GW, ROLL, "cov_mean", 92.63, 2),
    ("eea2024", GW, ROLL, "cov_lo", 90.21, 2), ("eea2024", GW, ROLL, "cov_hi", 95.04, 2),
    ("eea2024", GW, FROZEN, "ratio_gm", 1.088, 3), ("eea2024", GW, FROZEN, "ratio_lo", 1.043, 3),
    ("eea2024", GW, FROZEN, "ratio_hi", 1.135, 3), ("eea2024", GW, ROLL, "ratio_gm", 1.038, 3),
    ("eea2024", GW, ROLL, "ratio_lo", 0.994, 3), ("eea2024", GW, ROLL, "ratio_hi", 1.084, 3),
    ("eea2024", "hcp", FROZEN, "cov_mean", 94.11, 2), ("eea2024", "hcp", ROLL, "cov_mean", 90.32, 2),
    ("eea2024", "hcp", FROZEN, "ratio_gm", 1.482, 3), ("eea2024", "hcp", ROLL, "ratio_gm", 1.283, 3),
    ("eea2024", "fam_gamma_global", FROZEN, "cov_mean", 86.03, 2),
    ("eea2024", "fam_gamma_global", FROZEN, "cov_lo", 81.30, 2),
    ("eea2024", "fam_gamma_global", FROZEN, "cov_hi", 90.76, 2),
    ("eea2024", "fam_gamma_global", FROZEN, "ratio_gm", 1.259, 3),
    ("eea2024", "fam_gamma_global", FROZEN, "ratio_lo", 1.157, 3),
    ("eea2024", "fam_gamma_global", FROZEN, "ratio_hi", 1.370, 3),
    ("eea2024", "fam_gam_nt_global", FROZEN, "cov_mean", 89.16, 2),
    ("eea2024", "fam_gam_nt_global", FROZEN, "ratio_gm", 0.997, 3),
    ("eea2024", "scp_b", FROZEN, "cov_mean", 76.20, 2), ("eea2024", "scp_b", ROLL, "cov_mean", 70.37, 2),
    ("eea2025", REF, FROZEN, "cov_mean", 89.99, 2), ("eea2025", GW, FROZEN, "cov_mean", 94.44, 2),
    ("eea2025", GW, FROZEN, "ratio_gm", 1.091, 3), ("eea2025", "hcp", FROZEN, "cov_mean", 93.93, 2),
    ("eea2025", "fam_gamma_global", FROZEN, "cov_mean", 86.44, 2),
    ("aqs_2024", GW, ROLL, "cov_mean", 91.99, 2), ("aqs_2022", GW, ROLL, "cov_mean", 91.89, 2),
    ("aurn_2024", GW, ROLL, "cov_mean", 98.04, 2), ("aqs_2024", REF, ROLL, "cov_mean", 91.65, 2),
    ("aqs_2022", REF, ROLL, "cov_mean", 91.76, 2), ("aurn_2024", REF, ROLL, "cov_mean", 89.85, 2),
    ("eea2024", NAIVE, FROZEN, "cov_mean", 83.3, 1), ("eea2024", NAIVE, FROZEN, "cov_lo", 77.5, 1),
    ("eea2024", NAIVE, FROZEN, "cov_hi", 89.2, 1), ("eea2024", NAIVE, FROZEN, "ratio_gm", 1.272, 3),
    ("eea2024", NAIVE, FROZEN, "ratio_lo", 1.125, 3), ("eea2024", NAIVE, FROZEN, "ratio_hi", 1.438, 3),
    ("eea2025", NAIVE, FROZEN, "cov_mean", 84.0, 1), ("eea2025", NAIVE, FROZEN, "ratio_gm", 1.200, 3),
)
EXPECTED_BASE = "krg"


@contextmanager
def rows_switched(rows: Sequence[v3.AdminRow]) -> Iterator[None]:
    """Set e20_report.ROWS to rows while the block runs (analyse, lines_of, render_timeorder); restore afterwards."""
    old = e20r.ROWS
    e20r.ROWS = tuple(rows)
    try:
        yield
    finally:
        e20r.ROWS = old


def _f(x: object) -> float:
    """float of a value; NaN for None, text that is not a number, or an empty string ("True"/"False" as 1 / 0)."""
    if x is None:
        return NAN
    if isinstance(x, str):
        s = x.strip()
        if s.lower() in ("true", "false"):
            return 1.0 if s.lower() == "true" else 0.0
        try:
            return float(s)
        except ValueError:
            return NAN
    try:
        return float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return NAN


# ----------------------------------------------------------------------------- reading and computing

Key = tuple[str, str, str, str]  # (data set, base, row key, protocol)
Rec = dict[str, float]


@dataclass(frozen=True)
class Paths:
    """Every input path (relative paths are taken from the project root)."""

    frozen17: Path = Path("evidence/E17_frozen.json")
    frozen23: Path = Path("evidence/E23_frozen.json")
    conf_runs: Path = Path("runs/e17_conf")
    e20_runs: Path = Path("runs/e20_time")
    e23_runs: Path = Path("runs/e23_eea")
    e23_family: Path = Path("runs/e23_eea_family")
    evidence: Path = Path("evidence")
    cells_admin: Path = Path("paper/tables/v3/cells_admin.csv")
    e20_csv: Path = Path("evidence/E20_timeorder.csv")
    e23_csv: Path = Path("evidence/E23_conf_report.csv")
    tables: Path = Path("paper/tables/v3")
    krigvar: Path = Path("runs/e25_krigvar")
    dev_fam: Path = Path("runs/e17_dev/fam")
    e25_csv: Path = Path("evidence/E25_krigvar.csv")
    e26_dir: Path = Path("runs/e26_eea_ours/eea2024/ours")  # E26 (rows 2-5 on EEA 2024); absent: rows left empty
    e26_accept: Path = Path("evidence/E26_acceptance_checks.txt")  # must hold the line ACCEPTANCE: PASS

    def resolved(self) -> Paths:
        """The same paths made absolute against the project root."""
        return Paths(**{k: (v if v.is_absolute() else ROOT / v) for k, v in self.__dict__.items()})


@dataclass
class Results:
    """Every number of the five tables and what the checks need.

    Attributes:
        cells: (data set, base, row, protocol) -> numbers (e20_report.summarize keys, share_ge90 / share_ge89, and
            cov_pooled_lo / hi, diff_* where analyse gives them); an LR-only row under lr only.
        groups: (data set, protocol) -> output groups that were run (a row of another group is "not run": empty).
        analyses: Data set -> e20_report.Analysis of rule R (frozen and R of ROLL_ROWS).
        abl: (data set, base, ablation row number) -> numbers (paper_tables_v3b.ABL_COLUMNS keys) or None (no result).
        abl_not_run: (data set, ablation row number) not run.
        sources: (data set, row) -> where a row's numbers come from (GapCal-R).
        reads: What was read.
        internal: Lines of the consistency checks that passed.
        problems: Consistency failures (fatal).
        uncertain: Points left open (numbers_v46.md, section Uncertain points).
        krig: The E25 numbers (code/e25_report.compute); None until add_krig.
        krig_checks: Lines of the E25 checks that passed (numbers_v46c.md).
        frames: Data set -> per-deployment rows of the frozen protocol (e17_conf_report YearData.frame), the GapCal
            rows the E26 cells are paired with.
        abl_added: (data set, base, ablation row number) -> numbers of a cell added after the confirmations (E26: rows
            2-5 on EEA 2024); it fills a cell of abl_not_run in the tables (abl_cell) and leaves abl, abl_not_run,
            cells, cells_v46.csv and numbers_v46.md as they were.
        e26: The E26 reading (add_e26); None when runs/e26_eea_ours is absent.
    """

    cells: dict[Key, Rec] = field(default_factory=dict)
    groups: dict[tuple[str, str], frozenset[str]] = field(default_factory=dict)
    analyses: dict[str, e20r.Analysis] = field(default_factory=dict)
    abl: dict[tuple[str, str, int], Rec | None] = field(default_factory=dict)
    abl_not_run: set[tuple[str, int]] = field(default_factory=set)
    sources: dict[tuple[str, str], str] = field(default_factory=dict)
    reads: list[str] = field(default_factory=list)
    internal: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    uncertain: list[str] = field(default_factory=list)
    krig: e25r.Report | None = None
    krig_checks: list[str] = field(default_factory=list)
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    abl_added: dict[tuple[str, str, int], Rec | None] = field(default_factory=dict)
    e26: E26 | None = None

    def get(self, ds: str, spec: v3.AdminRow, base: str, protocol: str) -> Rec | None:
        """The cell of a table row (an LR-only row from the lr base); None without a result."""
        return self.cells.get((ds, spec.used_base(base), spec.key, protocol))

    def ran(self, ds: str, group: str, protocol: str) -> bool:
        """The group was run on the data set under the protocol."""
        return group in self.groups.get((ds, protocol), frozenset())


def _has(rec: Mapping[str, Any] | None) -> bool:
    return rec is not None and _f(rec.get("n_deploy", 0.0)) > 0


def frozen_records(frame: pd.DataFrame, excluded: set[int], cf: pd.DataFrame, rows: Sequence[v3.AdminRow]
                   ) -> dict[tuple[str, str], Rec]:
    """Frozen-protocol numbers of every row and base (an LR-only row under lr only), as e23_conf_report.comparison.

    Args:
        frame: Per-deployment rows (e17_conf_report.YearData.frame).
        excluded: Deployments left out of the pairing of the cheap and heavy rows.
        cf: paper_tables_v3.cov_finite_lookup of the outputs (passed to e20_report.summarize).
        rows: Table rows.

    Returns:
        (row key, base) -> e20_report.summarize output plus share_ge90 / share_ge89 (paper_tables_v3._shares_of);
        rows without any output are left out.
    """
    out: dict[tuple[str, str], Rec] = {}
    for spec in rows:
        for base in BASES:
            if spec.pred == "lr" and base != "lr":
                continue
            r = e20r.line_rows(frame, spec, base, valid=False)
            if r.empty:
                continue
            ref = e20r.line_rows(frame, ROW[REF], base, valid=False)
            rec = e20r.summarize(r, ref, spec.key == REF, set(excluded) if spec.group in cr.OPP_SOURCE else set(), cf)
            rec["share_ge90"], rec["share_ge89"] = v3._shares_of(r)
            out[(spec.key, base)] = rec
    return out


def roll_records(an: e20r.Analysis, tag_frames: Mapping[str, pd.DataFrame], rows: Sequence[v3.AdminRow],
                 res: Results) -> dict[tuple[str, str], Rec]:
    """Rule-R numbers of analyse, with the shares of the pooled rows (pool_blocks on the same inputs).

    Args:
        an: e20_report.analyse output.
        tag_frames: Tag -> per-deployment rows of the rule-R block.
        rows: Rows analysed.
        res: Problems and consistency lines are appended here.

    Returns:
        (row key, base) -> analyse's R record plus share_ge90 / share_ge89.
    """
    out: dict[tuple[str, str], Rec] = {}
    keep = an.used.get(ROLL, [])
    worst = 0.0
    for spec in rows:
        for base in BASES:
            if spec.pred == "lr" and base != "lr":
                continue
            rec = an.cells.get((spec.key, base, ROLL))
            if not _has(rec):
                continue
            assert rec is not None
            parts = [e20r.line_rows(tag_frames.get(t, pd.DataFrame(columns=e20r.FRAME_COLS)), spec, base)
                     for t in an.r_tags]
            pooled = e20r.pool_blocks(parts, keep) if all(len(p) for p in parts) else pd.DataFrame(
                columns=e20r.FRAME_COLS)
            s = cr.stats(pooled)
            d = abs(_f(s["cov_mean"]) - _f(rec["cov_mean"]))
            worst = max(worst, d if math.isfinite(d) else math.inf)
            if int(s["n_deploy"]) != int(_f(rec["n_deploy"])) or not d <= 1e-12:
                res.problems.append(f"{an.block.name} {base} {spec.key}: pooled rows give n {s['n_deploy']}, cov "
                                    f"{s['cov_mean']!r}; analyse {rec['n_deploy']}, {rec['cov_mean']!r}")
            new = dict(rec)
            new["share_ge90"], new["share_ge89"] = v3._shares_of(pooled)
            out[(spec.key, base)] = new
    res.internal.append(f"{an.block.name}: the shares of rule R are computed on the rows where pool_blocks overlap; "
                        f"deployments the same as in analyse, largest coverage difference {worst:.2e}")
    return out


def merge_analysis(res: Results, ds: DataSet, an: e20r.Analysis, frozen: Mapping[tuple[str, str], Rec],
                   tag_frames: Mapping[str, pd.DataFrame]) -> None:
    """Store the R numbers and check that analyse's frozen numbers equal the frozen-protocol summaries.

    analyse's frozen records add cov_pooled_lo / cov_pooled_hi (its bootstrap) to the frozen cells of ROLL_ROWS.
    """
    n, worst = 0, 0.0
    for spec in ROLL_ROWS:
        for base in BASES:
            a, f = an.cells.get((spec.key, base, FROZEN)), frozen.get((spec.key, base))
            if f is None or not _has(a):
                continue
            assert a is not None
            for k in e20r.SUMMARY_KEYS:
                x, y = _f(a[k]), _f(f[k])
                n += 1
                if not ((math.isnan(x) and math.isnan(y)) or x == y):
                    res.problems.append(f"{ds.name} {base} {spec.key} {k}: analyse {x!r}, frozen summary {y!r}")
                elif math.isfinite(x):
                    worst = max(worst, abs(x - y))
            res.cells[(ds.key, base, spec.key, FROZEN)]["cov_pooled_lo"] = a["cov_pooled_lo"]
            res.cells[(ds.key, base, spec.key, FROZEN)]["cov_pooled_hi"] = a["cov_pooled_hi"]
    res.internal.append(f"{ds.name}: the frozen-protocol numbers of analyse are identical value by value to the row-by-row summary ({n} values)")
    for (key, base), rec in roll_records(an, tag_frames, ROLL_ROWS, res).items():
        res.cells[(ds.key, base, key, ROLL)] = rec
    res.analyses[ds.key] = an


def _store_frozen(res: Results, ds: DataSet, recs: Mapping[tuple[str, str], Rec]) -> None:
    for (key, base), rec in recs.items():
        res.cells[(ds.key, base, key, FROZEN)] = rec


def _block(ds: DataSet) -> v3.Block:
    b = next((b for b in v3.BLOCKS if b.key == ds.key), None)
    if b is None or b.n_expected != ds.n_expected or b.year != ds.year:
        raise SelfCheckError(f"{ds.key}: no matching block in paper_tables_v3.BLOCKS")
    return b


def load_e17_set(res: Results, ds: DataSet, frozen17: dict[str, Any], paths: Paths, b: int) -> None:
    """AQS / AURN: frozen protocol (groups of E17_frozen.json, ours included) and rule R (e20_report.load_inputs,
    analyse with ROLL_ROWS)."""
    block = _block(ds)
    y = e20r.year_spec(frozen17, block)
    groups = tuple(frozen17["groups"])
    yd = cr.load_year(y, groups, v3.MSTAR, paths.conf_runs, {})
    excluded = {int(d) for s, d in yd.excluded if s == ADMIN}
    _store_frozen(res, ds, frozen_records(yd.frame, excluded, v3.cov_finite_lookup(yd), FROZEN_ROWS))
    res.groups[(ds.key, FROZEN)] = frozenset(groups)
    res.frames[ds.key] = yd.frame
    res.reads.append(f"- {ds.name} frozen protocol: " + "; ".join(
        f"{g} {len(gr.dirs)} blocks, {len(gr.deploys.get(ADMIN, set()))} deployments" for g, gr in yd.groups.items())
        + f" (`{cr.rel(paths.conf_runs / cr.run_tag(ds.year))}`); {len(excluded)} deployments excluded from the pairing")
    inp = e20r.load_inputs(block, frozen17, paths.e20_runs, paths.conf_runs, R_TAGS)
    res.reads += inp.reads[1:]
    res.groups[(ds.key, ROLL)] = frozenset(e20r.GROUPS)
    with rows_switched(ROLL_ROWS):
        an = e20r.analyse(block, inp, R_TAGS, b)
    frozen = {(k, base): res.cells[(ds.key, base, k, FROZEN)] for (s, base, k, p) in res.cells
              if s == ds.key and p == FROZEN}
    merge_analysis(res, ds, an, frozen, inp.tags)


def _e23_spec(frozen23: dict[str, Any], ds: DataSet) -> dict[str, Any]:
    ys = [y for y in frozen23["years"] if str(y["year"]) == ds.year]
    if len(ys) != 1 or int(ys[0]["n_admin"]) != ds.n_expected or bool(ys[0].get("rule_r")) != ds.rolling:
        raise SelfCheckError(f"{ds.key}: the E23 frozen file does not have one matching year entry")
    return ys[0]


def load_e23_set(res: Results, ds: DataSet, frozen23: dict[str, Any], paths: Paths, b: int) -> e23.EeaYear:
    """EEA: frozen protocol, the GapCal-R outputs and (2024) rule R, read as e23_conf_report.load_eea_year does
    (without the pooled-coverage inputs of E4 / E6, which no table here uses)."""
    spec = _e23_spec(frozen23, ds)
    y = e23.year_dict(spec)
    groups = tuple(frozen23["groups"])
    yd = cr.load_year(y, groups, e23.GAPCAL, paths.e23_runs, {})
    ey = e23.EeaYear(spec, yd, e23.load_family(paths.e23_family / ds.year, spec))
    _store_frozen(res, ds, frozen_records(yd.frame, ey.excluded, v3.cov_finite_lookup(yd), FROZEN_ROWS))
    res.groups[(ds.key, FROZEN)] = frozenset(groups)
    res.frames[ds.key] = yd.frame
    res.reads.append(f"- {ds.name} frozen protocol: " + "; ".join(
        f"{g} {len(gr.dirs)} blocks, {len(gr.deploys.get(ADMIN, set()))} deployments" for g, gr in yd.groups.items())
        + f" (`{cr.rel(paths.e23_runs / ds.year)}`); {len(ey.excluded)} deployments excluded from the pairing; "
          f"GapCal-R {len(ey.family.dirs)} blocks (`{cr.rel(paths.e23_family / ds.year)}`)")
    if spec.get("rule_r"):
        for tag in frozen23.get("r_tags", R_TAGS):
            ov = {(str(spec["year"]), g): [paths.e23_runs / tag / str(spec["year"]) / g] for g in groups}
            ey.r[tag] = cr.load_year(y, groups, e23.GAPCAL, paths.e23_runs, ov)
            res.reads.append(f"- {ds.name} {tag}: " + "; ".join(
                f"{g} {len(gr.dirs)} blocks, {len(gr.deploys.get(ADMIN, set()))} deployments"
                for g, gr in ey.r[tag].groups.items()))
        res.groups[(ds.key, ROLL)] = frozenset(groups)
        with rows_switched(ROLL_ROWS):
            an = e23.rule_r_analysis(ey)
        if an is None:
            raise SelfCheckError(f"{ds.name}: rule R outputs not read")
        frozen = {(k, base): res.cells[(ds.key, base, k, FROZEN)] for (s, base, k, p) in res.cells
                  if s == ds.key and p == FROZEN}
        merge_analysis(res, ds, an, frozen, {t: yd_t.frame for t, yd_t in ey.r.items()})
    return ey


# ----------------------------------------------------------------------------- GapCal-R and the ablation cells

LONG_COLUMNS = ["section", "base", "quantity", "name", "stat", "value"]  # e18_family_report.main's csv


def family_long(root: Path, dataset: str, splits_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """The E18_family long table of one data set, computed in memory as e18_family_report.main writes it.

    The rows go through a csv round trip so that they have the types paper_tables_v3b.load_family reads.

    Args:
        root: Block directories of code/e18_family.py run.
        dataset: Dataset name.
        splits_dir: fam splits directory with admin_units.csv.

    Returns:
        (long table, violations e18_family_report.build reports).

    Raises:
        SelfCheckError: A deployment is missing or failed.
    """
    data = efr.load(root, dataset, splits_dir)
    if not data.complete:
        raise SelfCheckError(f"{root}: GapCal-R outputs incomplete (missing {data.missing}, failed {data.failed})")
    rep = efr.build(data)
    buf = io.StringIO()
    pd.DataFrame(rep.rows, columns=LONG_COLUMNS).to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf), list(rep.problems)


def gapcal_r_rec(fam: pd.DataFrame, base: str) -> Rec:
    """paper_tables_v3b.e18_row of fam_pac_t (section 5) as a record of this script (share_ge89 not available)."""
    r = v3b.e18_row(fam, base, e23.GAPCAL_R)
    rec: Rec = {k: _f(v) for k, v in r.items()}
    rec["share_ge89"] = NAN
    return rec


def add_gapcal_r(res: Results, fams: Mapping[str, pd.DataFrame], eea: Mapping[str, e23.EeaYear], paths: Paths) -> None:
    """GapCal-R (fam_pac_t) of every data set: AQS / AURN from evidence/E18_family_<label>.csv, EEA computed from
    runs/e23_eea_family with e18_family_report; EEA also checked as paper_tables_v3b does (GapCal of the GapCal-R run
    against GapCal of e17fam) and with E7's share (1e-12 slack, e23_conf_report._share).

    Where e18_family_report and the other scripts compute a statistic differently (share >= 90% with 1e-9 or 1e-12
    slack; share below 85% as 1 - share >= 0.85 - 1e-9 or as share < 0.85; ratio to the GapCal of the GapCal-R run or
    to that of e17fam), the table keeps e18_row's value (the existing table's convention) and both values are listed
    under Uncertain points for EEA."""
    alt: list[tuple[str, str, float, float, float, float, float, float]] = []
    for ds in DATASETS:
        if ds.source == "e17":
            lb = next(x for x in v3b.LABELS if x.block == ds.key)
            fam = fams[lb.label]
            src = f"evidence/E18_family_{lb.label}.csv section 5"
        else:
            ey = eea[ds.key]
            fam, probs = family_long(paths.e23_family / ds.year, cr.DATASET, ROOT / str(ey.spec["splits_fam"]))
            src = f"{cr.rel(paths.e23_family / ds.year)} (e18_family_report.load / build section 5)"
            if probs:
                res.uncertain.append(f"{ds.name}: e18_family_report.build reported {len(probs)} violation(s) of a bound "
                                     "or identity (only the rows of section 5 are used; this table is not affected): " + "; ".join(probs[:3]))
        res.sources[(ds.key, GAPCAL_R)] = src
        for base in BASES:
            rec = gapcal_r_rec(fam, base)
            res.cells[(ds.key, base, GAPCAL_R, FROZEN)] = rec
            if ds.source != "e23":
                continue
            ey = eea[ds.key]
            fr, gr = e23.family_rows(ey, base), e23.gapcal_rows(ey, base)
            s7, _k, _n = e23._share(fr, e23.SHARE_LEVEL, e23.TOL)
            rec["share_ge90_e7"] = s7
            alt_b85 = _f(cr.stats(fr)["below85"])
            alt_ratio = cr.ratio(fr, gr, set())[0].mean
            alt.append((ds.name, base, rec["share_ge90"], s7, rec["below85"], alt_b85, rec["ratio_gm"],
                             alt_ratio))
            g18 = v3b.e18_row(fam, base, "gam_t_global_f01")
            g = res.cells.get((ds.key, base, REF, FROZEN))
            dc = abs(_f(g18["cov_mean"]) - _f(g["cov_mean"])) if g else math.inf
            dsh = abs(_f(g18["share_ge90"]) - _f(g["share_ge90"])) if g else math.inf
            line = (f"{ds.name} {base}: GapCal of the GapCal-R run against GapCal of e17fam, coverage difference {dc:.2e} "
                    f"(tolerance {v3b.TOL_COV:g}), difference of the ≥ 90% share {dsh:.4f} (tolerance {v3b.TOL_SHARE:g})")
            if dc <= v3b.TOL_COV and dsh <= v3b.TOL_SHARE:
                res.internal.append(line)
            else:
                res.problems.append(line)
    res.uncertain.append(
        "GapCal-R (`fam_pac_t`) has three quantities that the two scripts compute differently; "
        "the table follows `paper_tables_v3b.e18_row` (convention of the existing ablation "
        "table) and takes the values of section 5 of `e18_family_report.py`: the share with "
        "coverage ≥ 90% (section 5 margin 1e-9; `paper_tables_v3` and E7 margin 1e-12); the "
        "share below 85% (section 5: 1 − share with coverage ≥ 0.85 − 1e-9; "
        "`e17_conf_report.stats`: share with coverage < 0.85); the denominator of the "
        "interval-score ratio (section 5 uses the GapCal computed by the GapCal-R run itself; "
        "the rows of Table 1 use the GapCal of `e17fam`). Values of the two algorithms on EEA: "
        + "; ".join(f"{n} {b}: ≥90% {100 * a:.2f} / {100 * a2:.2f}, <85% "
                   f"{100 * c:.2f} / {100 * c2:.2f}, ratio {r:.6f} / {r2:.6f}" for n, b, a, a2, c, c2, r, r2 in alt)
        + " (the former is the one in the table). For AQS 2024 and AURN 2024 this row is "
        "taken from `evidence/E18_family_*.csv`, whose GapCal is a local run; its coverage "
        "difference from the cloud `e17fam` is in the `ablation_frame` self-check of "
        "section 3.4 (AQS 2024 kriging 7.4e-6); the existing table is kept.")


def ablation_cells(res: Results, cells_admin: pd.DataFrame, fams: dict[str, pd.DataFrame]) -> None:
    """Cells of table 2: AQS / AURN from paper_tables_v3b.ablation_frame (existing cells_admin.csv, E18_family csv);
    EEA from this script's frozen-protocol cells and GapCal-R; rows of a group not run on a data set are not run."""
    try:
        abl, missing, checks = v3b.ablation_frame(cells_admin, fams)
    except v3b.SelfCheckError as exc:
        raise SelfCheckError(f"paper_tables_v3b.ablation_frame: {exc}") from exc
    res.internal += [f"paper_tables_v3b.ablation_frame self-check: {c}" for c in checks
                     if any(lb.name in c for lb in v3b.LABELS if lb.block in ABL_SETS)]
    for key in ABL_SETS:
        ds = DS[key]
        for base in BASES:
            for spec in v3b.ABL_ROWS:
                if ds.source == "e17":
                    lb = next(x for x in v3b.LABELS if x.block == key)
                    row = v3b._abl_line(abl, lb.label, base, spec.no)
                    res.abl[(key, base, spec.no)] = None if row is None else {k: row[k] for k in v3b.ABL_FROM_ADMIN}
                    continue
                if spec.group == "e18":
                    res.abl[(key, base, spec.no)] = res.cells.get((key, base, GAPCAL_R, FROZEN))
                elif not res.ran(key, spec.group, FROZEN):
                    res.abl_not_run.add((key, spec.no))
                else:
                    rec = res.cells.get((key, base, spec.admin_row, FROZEN))
                    res.abl[(key, base, spec.no)] = None if rec is None else {k: rec.get(k, NAN)
                                                                              for k in v3b.ABL_FROM_ADMIN}
    if missing:
        res.uncertain += [f"paper_tables_v3b.ablation_frame: {m}" for m in missing if any(
            lb.name in m for lb in v3b.LABELS if lb.block in ABL_SETS)]


def abl_cell(res: Results, key: str, base: str, no: int) -> tuple[bool, Rec | None]:
    """(run, numbers) of one cell of table 2: a cell added after the confirmations (abl_added) first, then abl /
    abl_not_run; numbers None when the row was not run or has no result."""
    if (key, base, no) in res.abl_added:
        return True, res.abl_added[(key, base, no)]
    if (key, no) in res.abl_not_run:
        return False, None
    return True, res.abl.get((key, base, no))


# ----------------------------------------------------------------------------- E26: the ours rows on EEA 2024

E26_SET = "eea2024"  # the data set whose ours rows E26 fills
E26_CHECK_SET = "aqs_2024"  # first confirmation: the ours outputs the reading is checked on
E26_PASS = "ACCEPTANCE: PASS"  # line of evidence/E26_acceptance_checks.txt (code/e26_accept.py)
E26_DESIGN = "plan/E26_eea_ablation_design.md"
OURS_ABL: tuple[v3b.AblRow, ...] = tuple(s for s in v3b.ABL_ROWS if s.group == "ours")  # rows 2-5
SCPB_KEY = "ours_loo_global_sc"  # loo_global_sc of the ours group = SCP-b (code/e12_ours.py docstring)
SCPB_NO = 1  # ablation row of Split CP (scp_b/abs of the cheap group)
E26_ROWS: tuple[v3.AdminRow, ...] = (*(ROW[s.admin_row] for s in OURS_ABL), ROW[SCPB_KEY])
E26_TABLES = {"krg": "tab_ablation_conf.tex", "lr": "tab_ablation_conf_lr.tex"}


@dataclass
class OursRead:
    """The ours group of one data set read from one directory (read_ours).

    Attributes:
        source: The directory, relative to the project root.
        recs: (row key, base) -> frozen_records output for E26_ROWS.
        rows: (row key, base) -> per-deployment rows (e20_report.line_rows, valid False) of E26_ROWS and GapCal.
        deploys: Deployments of the administrative split in deploy.csv.
        problems: Missing outputs, failures, data sha256 other than the frozen one, deployments other than GapCal's.
    """

    source: str
    recs: dict[tuple[str, str], Rec]
    rows: dict[tuple[str, str], pd.DataFrame]
    deploys: set[int]
    problems: list[str]


@dataclass
class E26:
    """E26 as read for the tables and the evidence files.

    Attributes:
        read: The EEA 2024 reading of runs/e26_eea_ours.
        countries: Deployment -> country code (admin_units.csv and evidence/E23_frozen.json).
        checks: Lines of the two self-checks (passed).
        accept: The acceptance file read, relative to the project root.
    """

    read: OursRead
    countries: dict[int, str]
    checks: list[str]
    accept: str


def read_ours(ours_dir: Path, y: Mapping[str, Any], frame: pd.DataFrame) -> OursRead:
    """Numbers of the ours rows of one data set, read as the first confirmation read the ours group.

    load_e17_set reads runs/e17_conf/<year>/ours through e17_conf_report.load_year with the year entry of
    e20_report.year_spec (synth False): load_group("ours", ..., False, year_profile(y)), then frozen_records (no pairing
    exclusion for the ours group, which is not in e17_conf_report.OPP_SOURCE). The same calls are made here on
    ours_dir; GapCal (the ratio's denominator) comes from frame, the data set's frozen-protocol rows (e17fam).

    Args:
        ours_dir: Block directories of code/e12_ours.py run (or their parent).
        y: Year entry of the frozen file (units, predictions, data_sha256; synth is not used).
        frame: Frozen-protocol rows of the data set (ours rows in it are left out).

    Returns:
        The numbers, the per-deployment rows and the problems found.
    """
    prof = cr.year_profile({**y, "synth": False})
    gr = cr.load_group("ours", [ours_dir], False, prof)
    probs: list[str] = []
    if not gr.dirs:
        probs.append(f"{cr.rel(ours_dir)}: no block directory with deploy.csv")
    if len(gr.failures):
        probs.append(f"{cr.rel(ours_dir)}: {len(gr.failures)} failures in failures.csv")
    probs += cr.config_problems(gr, str(y.get("data_sha256", "")), prof.dataset)
    other = frame[frame["source"] != "ours"] if len(frame) else frame
    parts = [p for p in (gr.frame, other) if len(p)]
    full = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=e20r.FRAME_COLS)
    yd = cr.YearData(dict(y), pd.DataFrame(), {"ours": gr}, gr.frame, pd.DataFrame(), set())
    recs = frozen_records(full, set(), v3.cov_finite_lookup(yd), E26_ROWS)
    rows = {(s.key, base): e20r.line_rows(full, s, base, valid=False) for s in (*E26_ROWS, ROW[REF]) for base in BASES}
    deploys = {int(d) for d in gr.deploys.get(ADMIN, set())}
    for base in BASES:
        ref = {int(d) for d in rows[(REF, base)]["deploy"]} if len(rows[(REF, base)]) else set()
        if deploys != ref:
            probs.append(f"{cr.rel(ours_dir)} {base}: deployments {sorted(deploys)} differ from GapCal's {sorted(ref)}")
    return OursRead(cr.rel(ours_dir), recs, rows, deploys, probs)


def abl_rec(rec: Mapping[str, Any] | None) -> Rec | None:
    """The table-2 numbers of a frozen_records output (paper_tables_v3b.ABL_FROM_ADMIN, as ablation_cells)."""
    return None if rec is None else {k: rec.get(k, NAN) for k in v3b.ABL_FROM_ADMIN}


def tex_cells(tables: Path, base: str, spec: v3b.AblRow, key: str) -> list[str] | None:
    """Cov., <85, >=90, Ratio of one row and data set in the existing tab_ablation_conf*.tex (None: no such row)."""
    p = tables / E26_TABLES[base]
    if not p.is_file():
        return None
    i = ABL_SETS.index(key)
    for _p, com, cells in parse_tex_rows(p.read_text(encoding="utf-8")):
        if com == f"{spec.no} {spec.variant} [{spec.group}]":
            return [c.strip() for c in cells[3 + 4 * i: 7 + 4 * i]]
    return None


def check_read_aqs(rd: OursRead, res: Results, tables: Path) -> list[str]:
    """Self-check 1: the reading on the first confirmation's ours outputs (AQS 2024) gives rows 2-5 of the existing
    tab_ablation_conf*.tex string by string, and the numbers of this script's AQS 2024 cells (equal within 1e-12).

    Returns:
        One line per comparison made.

    Raises:
        SelfCheckError: A string or a number differs, or a row is missing.
    """
    bad, lines, worst, n = list(rd.problems), [], 0.0, 0
    for base in BASES:
        got = []
        for spec in OURS_ABL:
            mine = abl_strings_of(abl_rec(rd.recs.get((spec.admin_row, base))), spec)
            theirs = tex_cells(tables, base, spec, E26_CHECK_SET)
            if theirs != mine:
                bad.append(f"{E26_TABLES[base]} {DS[E26_CHECK_SET].name} row {spec.no}: here {mine}, there {theirs}")
            got.append(f"{spec.no} {spec.variant} {' / '.join(mine)}")
            have = res.cells.get((E26_CHECK_SET, base, spec.admin_row, FROZEN))
            new = rd.recs.get((spec.admin_row, base))
            for k in (*e20r.SUMMARY_KEYS, "share_ge90", "share_ge89"):
                a, o = _f((new or {}).get(k, NAN)), _f((have or {}).get(k, NAN))
                n += 1
                if math.isnan(a) and math.isnan(o):
                    continue
                d = abs(a - o)
                worst = max(worst, d if math.isfinite(d) else math.inf)
                if not d <= 1e-12:
                    bad.append(f"{DS[E26_CHECK_SET].name} {base} {spec.admin_row} {k}: here {a!r}, frozen cell {o!r}")
        lines.append(f"{E26_TABLES[base]}, {DS[E26_CHECK_SET].name} rows 2–5 (Cov. / <85 / ≥90 / Ratio) character for character the same: "
                     + "; ".join(got))
    if bad:
        raise SelfCheckError(f"E26 self-check 1 ({rd.source}): {len(bad)} failures (first: {bad[0]})")
    lines.append(f"the same reading on `{rd.source}` compared with the frozen-protocol cells of this script for {DS[E26_CHECK_SET].name} "
                 f"(already checked against cells_admin.csv) on {n} values, largest difference {worst:.2e} (tolerance 1e-12)")
    return lines


def check_scpb(rd: OursRead, res: Results) -> list[str]:
    """Self-check 2: loo_global_sc of the E26 outputs (SCP-b, code/e12_ours.py docstring) gives the Cov. string of
    row 1 (scp_b/abs, cheap group, cloud) of EEA 2024.

    Returns:
        One line per base.

    Raises:
        SelfCheckError: The strings differ.
    """
    lines, bad = [], []
    for base in BASES:
        mine = v3._cov(abl_rec(rd.recs.get((SCPB_KEY, base))))  # type: ignore[arg-type]
        _run, r1 = abl_cell(res, E26_SET, base, SCPB_NO)
        theirs = v3._cov(r1)  # type: ignore[arg-type]
        d = abs(_f((rd.recs.get((SCPB_KEY, base)) or {}).get("cov_mean", NAN)) - _f((r1 or {}).get("cov_mean", NAN)))
        if mine != theirs or theirs == "--":
            bad.append(f"{base}: loo_global_sc {mine!r}, row 1 {theirs!r}")
        lines.append(f"{E26_TABLES[base]}, {DS[E26_SET].name}: the Cov. computed from `loo_global_sc` of `{rd.source}` is {mine}, character for "
                     f"character the same as {theirs} of row 1 (cloud cheap group `scp_b`/abs); difference of the mean deployment coverage {d:.2e}")
    if bad:
        raise SelfCheckError(f"E26 self-check 2 ({rd.source}): {'; '.join(bad)}")
    return lines


def add_e26(res: Results, paths: Paths, frozen17: dict[str, Any], ey: e23.EeaYear | None) -> None:
    """Rows 2-5 of table 2 on EEA 2024 from runs/e26_eea_ours (code/e12_ours.py run, local machine, added after the
    confirmations; plan/E26_eea_ablation_design.md), into res.abl_added. Nothing is done when the directory is absent
    (the rows stay empty). The reading (read_ours) is first checked on the first confirmation's ours outputs (self-check
    1) and on Split CP (self-check 2).

    Raises:
        SelfCheckError: The acceptance file has no ACCEPTANCE: PASS line, EEA 2024 was not read, a problem of the
            outputs, or a self-check failed.
    """
    if not paths.e26_dir.is_dir():
        logger.info("E26: %s absent; rows 2-5 of EEA 2024 stay empty", paths.e26_dir)
        return
    acc = paths.e26_accept.read_text(encoding="utf-8").splitlines() if paths.e26_accept.is_file() else []
    if E26_PASS not in (x.strip() for x in acc):
        raise SelfCheckError(f"E26: {cr.rel(paths.e26_accept)} has no line {E26_PASS!r}; its outputs are not read")
    if ey is None or E26_SET not in res.frames:
        raise SelfCheckError("E26: EEA 2024 (runs/e23_eea) was not read")
    block = _block(DS[E26_CHECK_SET])
    aqs = read_ours(paths.conf_runs / cr.run_tag(block.year) / "ours", e20r.year_spec(frozen17, block),
                    res.frames[E26_CHECK_SET])
    checks = check_read_aqs(aqs, res, paths.tables)
    rd = read_ours(paths.e26_dir, e23.year_dict(ey.spec), res.frames[E26_SET])
    if rd.problems:
        raise SelfCheckError(f"E26 ({rd.source}): " + "; ".join(rd.problems[:5]))
    checks += check_scpb(rd, res)
    for base in BASES:
        for spec in OURS_ABL:
            res.abl_added[(E26_SET, base, spec.no)] = abl_rec(rd.recs.get((spec.admin_row, base)))
    u = ey.yd.units
    codes = ey.spec.get("countries", {})
    countries = {int(d): str(codes.get(str(i), str(i))) for d, i in zip(u["deploy"], u["unit_id"], strict=True)}
    res.e26 = E26(rd, countries, checks, cr.rel(paths.e26_accept))
    logger.info("E26: rows 2-5 of EEA 2024 from %s (%d deployments)", rd.source, len(rd.deploys))


def e25_paths(paths: Paths) -> e25r.Paths:
    """Inputs of code/e25_report.compute: the shared ones from paths, the others at e25_report's defaults."""
    return e25r.Paths(frozen17=paths.frozen17, frozen23=paths.frozen23, krigvar=paths.krigvar,
                      conf_runs=paths.conf_runs, e20_runs=paths.e20_runs, e23_runs=paths.e23_runs,
                      dev_fam=paths.dev_fam, cells_admin=paths.cells_admin).resolved()


E25_TEXT_COLUMNS = ("setting", "name", "section", "protocol", "data", "dataset", "split", "gapcal_source")
K_GAPCAL_KEYS = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "share_ge90", "share_ge89",
                 "n_pairs", "cov_pooled", "ratio_gm")


def check_e25_csv(rep: e25r.Report, csv_path: Path) -> tuple[int, list[str]]:
    """The E25 numbers against evidence/E25_krigvar.csv as written there (%.10g; text and booleans as text).

    Returns:
        (values compared, mismatches).
    """
    if not csv_path.is_file():
        return 0, [f"{cr.rel(csv_path)} is missing (run code/e25_report.py first)"]
    mine, theirs = e25r.csv_frame(rep), pd.read_csv(csv_path, dtype={c: str for c in E25_TEXT_COLUMNS})
    if list(theirs.columns) != list(mine.columns) or list(theirs["setting"]) != list(mine["setting"]):
        return 0, [f"{cr.rel(csv_path)}: columns or settings differ from e25_report.csv_frame"]
    n, bad = 0, []
    for (_i, a), (_j, t) in zip(mine.iterrows(), theirs.iterrows(), strict=True):
        for c in mine.columns:
            n += 1
            same = (str(a[c]) == str(t[c]) if c in E25_TEXT_COLUMNS or c == "nominal_and_sharper"
                    else e25r.same_written(a[c], t[c]))
            if not same:
                bad.append(f"{cr.rel(csv_path)} {a['setting']} {c}: here {a[c]!r}, there {t[c]!r}")
    return n, bad


def add_krig(res: Results, rep: e25r.Report, csv_path: Path) -> None:
    """Store the E25 numbers: the kriging-interval cells of the administrative settings of DATASETS (frozen and rule
    R, kriging predictor) and the whole report; check them against evidence/E25_krigvar.csv, GapCal of e25_report
    against this script's GapCal cells (equal, or within 1e-12) and the rule-R deployments against analyse's."""
    res.krig = rep
    n, bad = check_e25_csv(rep, csv_path)
    res.problems += bad
    if not bad:
        res.krig_checks.append(f"`{cr.rel(csv_path)}`: {n} values identical one by one to the recomputation by `e25_report.csv_frame` in the format of that file (%.10g)")
    worst, k = 0.0, 0
    for s in e25r.SETTINGS:
        if s.split != ADMIN or s.table_set not in DS:
            continue
        res.cells[(s.table_set, K_BASE, K_KEY, s.protocol)] = dict(rep.records[s.key])
        res.groups[(s.table_set, s.protocol)] = res.groups.get((s.table_set, s.protocol), frozenset()) | {
            K_SPEC.group}
        g, mine = res.cells.get((s.table_set, K_BASE, REF, s.protocol)), rep.gapcal[s.key]
        if g is None:
            res.problems.append(f"{s.key}: no GapCal cell here to compare e25_report's GapCal with")
            continue
        keys = (*K_GAPCAL_KEYS, *(("diff_pp", "diff_lo_pp", "diff_hi_pp") if s.protocol == ROLL else ()))
        for key in keys:
            a, o = _f(mine.get(key, NAN)), _f(g.get(key, NAN))
            k += 1
            if math.isnan(a) and math.isnan(o):
                continue
            d = abs(a - o)
            worst = max(worst, d if math.isfinite(d) else math.inf)
            if not d <= 1e-12:
                res.problems.append(f"{s.key} GapCal {key}: e25_report {a!r}, here {o!r}")
        if s.protocol == ROLL:
            used = res.analyses[s.table_set].used.get(ROLL, []) if s.table_set in res.analyses else []
            if sorted(rep.keep[s.key]) != sorted(used):
                res.problems.append(f"{s.key}: e25_report pooled {len(rep.keep[s.key])} deployments, analyse "
                                    f"{len(used)}")
    res.krig_checks.append("GapCal of `e25_report` compared with the GapCal cells of Table 1 of this script (five groups under the frozen protocol, four under rule R) "
                           f"on {k} values, largest difference {worst:.2e} (tolerance 1e-12); the deployments pooled under rule R are the same as in `e20_report.analyse`")


def compute(paths: Paths, b: int = e20r.B_DEFAULT) -> Results:
    """Read every input and compute every number (nothing is written).

    Args:
        paths: Inputs (absolute).
        b: Bootstrap resamples of the pooled coverage in e20_report.analyse (its default reproduces E20_timeorder.csv).

    Returns:
        The numbers and the consistency lines (failures in Results.problems).
    """
    res = Results()
    for _record in (paths.frozen17, paths.frozen23):
        if not _record.is_file():
            raise SelfCheckError(
                f"freeze record not distributed: {_record.name} is not in this repository (README.md, Frozen records)")
    frozen17 = json.loads(paths.frozen17.read_text(encoding="utf-8"))
    frozen23 = json.loads(paths.frozen23.read_text(encoding="utf-8"))
    if frozen17["mstar"]["variant"] != v3.MSTAR.variant or e23.GAPCAL.variant != v3.MSTAR.variant:
        raise SelfCheckError(f"GapCal of the frozen files {frozen17['mstar']} is not {v3.MSTAR.variant}")
    eea: dict[str, e23.EeaYear] = {}
    for ds in DATASETS:
        logger.info("reading %s", ds.name)
        if ds.source == "e17":
            load_e17_set(res, ds, frozen17, paths, b)
        else:
            eea[ds.key] = load_e23_set(res, ds, frozen23, paths, b)
    logger.info("GapCal-R")
    fams = v3b.load_family(paths.evidence)
    add_gapcal_r(res, fams, eea, paths)
    ablation_cells(res, pd.read_csv(paths.cells_admin), fams)
    add_e26(res, paths, frozen17, eea.get(E26_SET))
    logger.info("Kriging interval (E25)")
    try:
        add_krig(res, e25r.compute(e25_paths(paths)), paths.e25_csv)
    except e25r.SelfCheckError as exc:
        raise SelfCheckError(f"code/e25_report.py: {exc}") from exc
    return res


# ----------------------------------------------------------------------------- tables

SUB_ROLL: tuple[str, ...] = ("Cov.", "Roll.", r"$<$85", "Ratio")
SUB_FROZEN: tuple[str, ...] = ("Cov.", r"$<$85", "Ratio")


def cell_strings(res: Results, ds: DataSet, spec: v3.AdminRow, base: str) -> dict[str, str]:
    """Strings of one row in one data set: cov, b85, ratio (frozen), roll, roll_marked, roll_ratio (rule R).

    A row whose group was not run on the data set (under the protocol) gives empty strings; a row that was run but
    has no result gives "--" (and fails check 3). Formatting: paper_tables_v3._cov / _ratio, paper_tables.pct0,
    e20_report.cov_cell / ratio_cell (the functions of tab_admin.tex and tab_timeorder.tex).
    """
    out: dict[str, str] = {}
    if res.ran(ds.key, spec.group, FROZEN):
        f = res.get(ds.key, spec, base, FROZEN)
        out |= {"cov": v3._cov(f), "b85": pt.pct0(f["below85"]) if f is not None else "--",  # type: ignore[arg-type]
                "ratio": v3._ratio(f, spec.key == REF)}  # type: ignore[arg-type]
    else:
        out |= {"cov": "", "b85": "", "ratio": ""}
    if ds.rolling and res.ran(ds.key, spec.group, ROLL):
        r = res.get(ds.key, spec, base, ROLL)
        out |= {"roll": e20r.cov_cell(r), "roll_marked": e20r.cov_cell(r, diff_mark=True),
                "roll_ratio": e20r.ratio_cell(r, spec.key == REF)}
    else:
        out |= {"roll": "", "roll_marked": "", "roll_ratio": ""}
    return out


def render_confirm(res: Results, base: str) -> list[str]:
    """Table 1 (tab_confirm.tex for krg, tab_confirm_lr.tex for lr): bare booktabs tabular, rows CONFIRM_ROWS."""
    ncol = [len(SUB_ROLL) if d.rolling else len(SUB_FROZEN) for d in DATASETS]
    out = [rf"\begin{{tabular}}{{@{{}}l*{{{sum(ncol)}}}{{r}}@{{}}}}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{{k}}}{{c}}{{{d.name} ({d.n_expected})}}"
                              for d, k in zip(DATASETS, ncol, strict=True)) + r" \\"]
    mids, start = [], 2
    for k in ncol:
        mids.append(rf"\cmidrule(lr){{{start}-{start + k - 1}}}")
        start += k
    out += [" ".join(mids), "Method & " + " & ".join(" & ".join(SUB_ROLL if d.rolling else SUB_FROZEN)
                                                    for d in DATASETS) + r" \\", r"\midrule"]
    if base == K_BASE and has_krig(res):  # the kriging interval (E25): first row, a class of its own
        out += [confirm_line(res, K_SPEC, base), r"\midrule"]
    prev = None
    for spec in CONFIRM_ROWS:
        if prev is not None and spec.cls != prev:
            out.append(r"\midrule")
        prev = spec.cls
        out.append(confirm_line(res, spec, base))
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def confirm_line(res: Results, spec: v3.AdminRow, base: str) -> str:
    """One row of table 1: label, then Cov. (Roll.) <85 Ratio per data set, then the row's code comment."""
    label = spec.label + (pt.LR_MARK if spec.pred == "lr" and base != "lr" else "")
    vals: list[str] = []
    for d in DATASETS:
        s = cell_strings(res, d, spec, base)
        vals += [s["cov"], *([s["roll"]] if d.rolling else []), s["b85"], s["ratio"]]
    return f"{label} & " + " & ".join(vals) + rf" \\ % {spec.method} {spec.score} [{spec.group}]"


def has_krig(res: Results) -> bool:
    """The kriging-interval cells are there (add_krig ran)."""
    return any(key[2] == K_KEY for key in res.cells)


def with_krig_rolling(res: Results, lines: Sequence[str]) -> list[str]:
    """Table 3 with the kriging interval first in its kriging panel (Interl., Rolling with the R - frozen mark, Ratio
    under rule R), followed by \\addlinespace (the panel's separator between classes)."""
    if not has_krig(res):
        return list(lines)
    f = res.cells.get((ROLLING_TABLE_SET, K_BASE, K_KEY, FROZEN))
    r = res.cells.get((ROLLING_TABLE_SET, K_BASE, K_KEY, ROLL))
    vals = [e20r.cov_cell(f), e20r.cov_cell(r, diff_mark=True), e20r.ratio_cell(r, False)]
    line = f"{K_LABEL} & " + " & ".join(vals) + rf" \\ % {K_SPEC.method} {K_SPEC.score} [{K_SPEC.group}]"
    panel = rf"{{\emph{{{e20r.PANEL[K_BASE]}}}}} \\"
    i = next(j for j, x in enumerate(lines) if x.startswith(r"\multicolumn") and x.endswith(panel))
    return [*lines[:i + 1], line, r"\addlinespace[2pt]", *lines[i + 1:]]


def abl_strings_of(row: Mapping[str, Any] | None, spec: v3b.AblRow) -> list[str]:
    """Cov., <85, >=90, Ratio of one ablation record as paper_tables_v3b.render_ablation writes them."""
    return [v3._cov(row), pt.pct0(row["below85"]) if row is not None else "--",  # type: ignore[arg-type]
            pt.pct0(row["share_ge90"]) if row is not None else "--", v3._ratio(row, spec.no == 10)]  # type: ignore[arg-type]


def abl_strings(res: Results, key: str, base: str, spec: v3b.AblRow) -> list[str]:
    """Cov., <85, >=90, Ratio of one ablation cell as paper_tables_v3b.render_ablation writes them; four empty
    strings when the row was not run on the data set (a cell added after the confirmations counts as run)."""
    run, row = abl_cell(res, key, base, spec.no)
    if not run:
        return ["", "", "", ""]
    return abl_strings_of(row, spec)


def render_ablation_conf(res: Results, base: str) -> list[str]:
    """Table 2: the layout of paper_tables_v3b.render_ablation on ABL_SETS (Pool, Scale, Weights or rule, four
    columns per data set, name)."""
    nb = len(ABL_SETS)
    out = [rf"\begin{{tabular}}{{@{{}}lll*{{{4 * nb}}}{{r}}l@{{}}}}", r"\toprule",
           " & & & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{DS[k].name} ({DS[k].n_expected})}}" for k in ABL_SETS)
           + r" & \\", " ".join(rf"\cmidrule(lr){{{4 + 4 * i}-{7 + 4 * i}}}" for i in range(nb)),
           "Pool & Scale & Weights or rule & " + " & ".join([r"Cov.", r"$<$85", r"$\ge$90", "Ratio"] * nb) + r" & \\",
           r"\midrule"]
    prev = None
    for spec in v3b.ABL_ROWS:
        if prev is not None and spec.pool != prev:
            out.append(r"\midrule")
        prev = spec.pool
        vals = [v for k in ABL_SETS for v in abl_strings(res, k, base, spec)]
        out.append(f"{spec.pool} & {spec.scale} & {spec.weights} & " + " & ".join(vals) + f" & {spec.name} \\\\"
                   f" % {spec.no} {spec.variant} [{spec.group}]")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


COMPACT_NAME = "tab_ablation_conf_compact.tex"
COMPACT_BASE = "krg"
# one text label per row of v3b.ABL_ROWS (Pool, Scale, Weights or rule of tab_ablation_conf.tex merged); the method
# names did not fit the column width (252 pt, \scriptsize, \tabcolsep 2pt: 277.7 pt with the names in brackets), so the
# rows with a name carry a superscript letter at the end of the label (COMPACT_MARKS, explained in the head comment)
COMPACT_MARKS: dict[int, str] = {1: "a", 6: "b", 8: "c", 10: "d", 11: "e"}
_COMPACT_TEXT: dict[int, str] = {
    1: "sensors, none",
    2: "sensors, learned",
    3: "masks, none",
    4: "masks, learned",
    5: r"masks, loc.\,$\times$\,learned",
    6: "regions, none, region wts.",
    7: "regions, none",
    8: "regions, learned, region wts.",
    9: r"regions, loc.\,$\times$\,learned",
    10: "regions, learned",
    11: "regions, learned, order stat.",
}
COMPACT_LABELS: dict[int, str] = {k: v + (f"$^{{{COMPACT_MARKS[k]}}}$" if k in COMPACT_MARKS else "")
                                  for k, v in _COMPACT_TEXT.items()}
COMPACT_SUB: tuple[str, ...] = ("Cov.", "Ratio")
_FULL_KEEP = (0, 3)  # Cov. and Ratio among the four cells per data set of tab_ablation_conf.tex


def render_ablation_compact(res: Results, base: str = COMPACT_BASE) -> list[str]:
    """Single-column table 2: the rows, row order and \\midrule of render_ablation_conf, one text label column and
    Cov. / Ratio per data set (cells of abl_strings, the strings of tab_ablation_conf.tex)."""
    nb = len(ABL_SETS)
    k = len(COMPACT_SUB)
    out = [rf"\begin{{tabular}}{{@{{}}l*{{{k * nb}}}{{r}}@{{}}}}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{{k}}}{{c}}{{{DS[x].name} ({DS[x].n_expected})}}" for x in ABL_SETS)
           + r" \\", " ".join(rf"\cmidrule(lr){{{2 + k * i}-{1 + k * (i + 1)}}}" for i in range(nb)),
           "Pool, scale, weights & " + " & ".join(list(COMPACT_SUB) * nb) + r" \\", r"\midrule"]
    prev = None
    for spec in v3b.ABL_ROWS:
        if prev is not None and spec.pool != prev:
            out.append(r"\midrule")
        prev = spec.pool
        vals = [v for x in ABL_SETS for i, v in enumerate(abl_strings(res, x, base, spec)) if i in _FULL_KEEP]
        out.append(f"{COMPACT_LABELS[spec.no]} & " + " & ".join(vals) + f" \\\\ % {spec.no} {spec.variant} "
                   f"[{spec.group}]")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def _layout(text: str) -> list[str]:
    """Body layout of a generated table: "mid" for each \\midrule after the header, the comment of each row."""
    lines = [x for x in text.splitlines() if not x.startswith("%")]
    start = lines.index(r"\midrule")
    out = []
    for x in lines[start + 1:]:
        m = _TEX_ROW.match(x)
        if x == r"\midrule":
            out.append("mid")
        elif m:
            out.append(m.group("comment").strip())
    return out


def check_compact(compact: str, full: str) -> tuple[int, list[str]]:
    """Compare the compact table with tab_ablation_conf.tex: same rows, row order and \\midrule, and every number cell
    (Cov., Ratio of each data set) equal string by string to the same cell of the full table.

    Args:
        compact: Text of tab_ablation_conf_compact.tex.
        full: Text of tab_ablation_conf.tex (same predictor).

    Returns:
        Cells compared and the mismatches (empty when equal).
    """
    bad: list[str] = []
    lc, lf = _layout(compact), _layout(full)
    if lc != lf:
        bad.append(f"layout: compact {lc}, full {lf}")
    full_rows = {com: cells for _p, com, cells in parse_tex_rows(full)}
    n = 0
    k = len(COMPACT_SUB)
    for _p, com, cells in parse_tex_rows(compact):
        theirs = full_rows.get(com)
        if theirs is None:
            bad.append(f"row {com!r} not in the full table")
            continue
        if len(cells) != 1 + k * len(ABL_SETS):
            bad.append(f"row {com!r}: {len(cells)} cells")
            continue
        for i, key in enumerate(ABL_SETS):
            for j, col in enumerate(_FULL_KEEP):
                n += 1
                mine, other = cells[1 + k * i + j].strip(), theirs[3 + 4 * i + col].strip()
                if mine != other:
                    bad.append(f"row {com!r} {DS[key].name} {COMPACT_SUB[j]}: compact {mine!r}, full {other!r}")
    return n, bad


def compact_head(res: Results, stamp: str, command: str, base: str = COMPACT_BASE) -> list[str]:
    """Head comment lines of the compact table 2."""
    hits = abl_unjudged(res, base)
    full = "tab_ablation_conf.tex" if base == "krg" else "tab_ablation_conf_lr.tex"
    return [f"% generated {stamp} by: {command}",
            (f"% {'kriging' if base == 'krg' else 'linear'} predictor; single-column subset of {full}: its 11 rows, row "
             "order and \\midrule; Pool, Scale, Weights or rule merged into one label; Cov. and Ratio of each data set "
             "($<$85 and $\\ge$90 left out)"),
            "% label marks (method names of " + full + "): " + "; ".join(
                f"$^{{{c}}}$ = {next(s.name for s in v3b.ABL_ROWS if s.no == no)}" for no, c in COMPACT_MARKS.items()),
            ("% Cov. = deployment-mean coverage (%), frozen protocol; Ratio = interval-score ratio to \\GapCal{} "
             "(geometric mean over deployments)"),
            RULE_NOTE,
            (r"% $^{\S}$ (GapCal-R, fam_pac_t) computed afterwards on the local machine: AQS 2024 and AURN 2024 from "
             "evidence/E18_family_*.csv section 5, EEA 2024 from runs/e23_eea_family with code/e18_family_report.py "
             "(same section 5)"),
            (f"% every number cell equals the same cell of {full} string by string (checked when generated); "
             + (f"EEA 2024 rows 2-5 (ours group): {res.e26.read.source} (code/e12_ours.py run, local machine, added "
                "after the confirmations)" if res.e26 is not None else "empty = not run on EEA (rows of the ours group)")),
            f"% not compared on interval score: {'; '.join(hits) if hits else 'none'}"]


def abl_unjudged(res: Results, base: str) -> list[str]:
    """Cells of table 2 that were run and are not compared on interval score (unbounded-interval rule)."""
    hits = []
    for key in ABL_SETS:
        for spec in v3b.ABL_ROWS:
            run, row = abl_cell(res, key, base, spec.no)
            if run and v3._unjudged(row):  # type: ignore[arg-type]
                hits.append(f"{DS[key].name} row {spec.no} ({spec.variant})")
    return hits


def render_rolling(an: e20r.Analysis, head: Sequence[str] = ()) -> list[str]:
    """Table 3: e20_report.render_timeorder of one data set with ROLL_ROWS (Interl., Rolling, Ratio; two panels)."""
    with rows_switched(ROLL_ROWS):
        return e20r.render_timeorder([an], head)


def unjudged(res: Results, keys: Sequence[str], rows: Sequence[v3.AdminRow], base: str, protocols: Sequence[str]
             ) -> list[str]:
    """Cells of a table that are not compared on interval score (unbounded share above 5%)."""
    hits = []
    for key in keys:
        for spec in rows:
            for p in protocols:
                rec = res.get(key, spec, base, p)
                if _has(rec) and v3._unjudged(rec):  # type: ignore[arg-type]
                    hits.append(f"{DS[key].name} {spec.key} ({spec.method}/{spec.score}, base {spec.used_base(base)}, "
                                f"{'frozen' if p == FROZEN else 'rule R'}): unbounded "
                                f"{100 * _f(rec['inf_share']):.1f}%")  # type: ignore[index]
    return hits


RULE_NOTE = ("% bold = nominal (deployment mean >= 89% and t 95% upper end >= 90%) and at most 5% unbounded (target, "
             "time) pairs; Ratio -- = more than 5% unbounded pairs or no finite interval score (not compared, Cov. not "
             "bold; unbounded pairs count as covered); $^{\\circ}$ = 95% interval of the ratio contains 1; "
             "$^{\\ast}$ = linear predictor only (its numbers in the kriging table); $^{\\dagger}$ = our adaptation")
NAIVE_NOTE = ("% Split CP (per time) = naive_snap of the heavy group (code/e7_opponents.py naive_snapshot: split "
              "conformal per test time on the monitored sensors, own centre gp); called 'Kriging interval' in "
              "paper_tables_v3.py and e19_weighted_coverage.py")


def confirm_head(res: Results, base: str, stamp: str, command: str) -> list[str]:
    """Head comment lines of table 1."""
    nr = "; ".join(f"{d.name} {len(res.analyses[d.key].used.get(ROLL, []))}/{d.n_expected}"
                   for d in DATASETS if d.key in res.analyses)
    hits = unjudged(res, [d.key for d in DATASETS], CONFIRM_ROWS, base, (FROZEN, ROLL))
    return [f"% generated {stamp} by: {command}",
            (f"% {'kriging' if base == 'krg' else 'linear'} predictor; data not used before the method was frozen; "
             "evidence/E17_frozen.json, evidence/E23_frozen.json"),
            ("% Cov. = deployment-mean coverage (%) under the frozen protocol (calibration and test times interleaved; "
             "= Cov. of tab_admin*.tex, tab_eea.tex); Roll. = deployment-mean coverage under rule R (calibration on "
             "the previous block, test on the block, test pairs of blocks 2-6 pooled per deployment; = Rolling of "
             "tab_timeorder.tex without its marks, E9 of evidence/E23_conf_report.md); $<$85 = share of deployments "
             "below 85% (frozen); Ratio = paired per-deployment interval-score ratio to \\GapCal{} (frozen), "
             "geometric mean"),
            RULE_NOTE,
            ("% not run: rule R on EEA 2025 (no Roll. column); Split CP, learned scale (loo_t_sc, ours group), not "
             "run under rule R or on EEA, is not in this table (its frozen-protocol cells: row 2 of "
             "tab_ablation_conf*.tex)"),
            NAIVE_NOTE,
            *([K_NOTE] if base == K_BASE and has_krig(res) else []),
            ("% sources: runs/e17_conf/{y2024,y2022,aurn2024}/{cheap,heavy,e17fam}, runs/e20_time/R_b2..R_b6/"
             "<set>/{cheap,heavy,e17fam}, runs/e23_eea/{eea2024,eea2025}/{cheap,heavy,e17fam}, runs/e23_eea/"
             "R_b2..R_b6/eea2024/...; numbers by e20_report.summarize / analyse (e17_conf_report.stats, ratio)"),
            f"% deployments pooled under rule R: {nr}",
            f"% not compared on interval score: {'; '.join(hits) if hits else 'none'}"]


def ablation_head(res: Results, base: str, stamp: str, command: str) -> list[str]:
    """Head comment lines of table 2."""
    hits = abl_unjudged(res, base)
    if res.e26 is None:
        eea = "EEA 2024: runs/e23_eea/eea2024 (frozen protocol); empty = not run on EEA (rows of the ours group)"
        e26 = []
    else:
        eea = (f"EEA 2024: rows 1 and 6-10 from runs/e23_eea/eea2024 (frozen protocol, cloud), rows 2-5 (ours group) "
               f"from {res.e26.read.source} (code/e12_ours.py run, frozen protocol, local machine, added after the "
               f"confirmations; {E26_DESIGN})")
        e26 = [(f"% rows 2-5 of EEA 2024 read as the first confirmation read the ours group (load_group, "
                f"frozen_records); checked: the same reading of runs/e17_conf/y2024/ours gives rows 2-5 of AQS 2024 "
                f"string by string, and loo_global_sc (SCP-b) of {res.e26.read.source} gives the Cov. of row 1 of EEA "
                f"2024; acceptance: {res.e26.accept}")]
    return [f"% generated {stamp} by: {command}",
            (f"% {'kriging' if base == 'krg' else 'linear'} predictor; rows and layout of tab_ablation*.tex "
             "(paper_tables_v3b.ABL_ROWS)"),
            ("% Cov. = deployment-mean coverage (%), frozen protocol; $<$85 / $\\ge$90 = share of deployments below "
             "85% / at least 90%; Ratio = interval-score ratio to \\GapCal{} (geometric mean over deployments)"),
            RULE_NOTE, (r"% row 11 ($^{\S}$, GapCal-R, fam_pac_t) computed afterwards on the local machine: AQS 2024 "
                        "and AURN 2024 from evidence/E18_family_*.csv section 5, EEA 2024 from runs/e23_eea_family "
                        "with code/e18_family_report.py (same section 5)"),
            ("% AQS 2024 and AURN 2024: paper_tables_v3b.ablation_frame (cells_admin.csv), equal cell by cell to "
             f"tab_ablation*.tex; {eea}"),
            *e26,
            f"% not compared on interval score: {'; '.join(hits) if hits else 'none'}"]


def rolling_head(res: Results, stamp: str, command: str) -> list[str]:
    """Head comment lines of table 3."""
    an = res.analyses[ROLLING_TABLE_SET]
    hits = [h for base in BASES for h in unjudged(res, [ROLLING_TABLE_SET], ROLL_ROWS, base, (ROLL,))]
    return [f"% generated {stamp} by: {command}",
            "% EEA 2024, rule R (added after the confirmation; E9 of evidence/E23_conf_report.md)",
            ("% Interl. = frozen protocol (= Cov. of tab_eea.tex); Rolling = rule R (calibration on the previous "
             "block, test on the block, blocks 2-6 pooled per deployment); $^{-}$/$^{+}$: paired R - frozen coverage "
             "difference, t 95% interval below/above 0; Ratio = rule-R interval score / \\GapCal{}'s under rule R, "
             "geometric mean over deployments"),
            RULE_NOTE, NAIVE_NOTE, *([K_NOTE + " (kriging panel only)"] if has_krig(res) else []),
            f"% deployments pooled under rule R: {len(an.used.get(ROLL, []))}/{DS[ROLLING_TABLE_SET].n_expected}",
            f"% not compared on interval score (rule R): {'; '.join(dict.fromkeys(hits)) if hits else 'none'}"]


# ----------------------------------------------------------------------------- checks


@dataclass
class FileCheck:
    """Check 1 against one file: values compared, largest raw difference, mismatches."""

    name: str
    n: int = 0
    worst: float = 0.0
    worst_written: float = 0.0
    bad: list[str] = field(default_factory=list)

    def add(self, what: str, mine: object, theirs: object, fmt: str | None = None, tol: float = TOL) -> None:
        """Compare one value; mine is written as the file writes it (fmt) before the comparison."""
        a, o = _f(mine), _f(theirs)
        self.n += 1
        if math.isnan(a) and math.isnan(o):
            return
        if math.isnan(a) or math.isnan(o):
            self.bad.append(f"{what}: here {a!r}, {self.name} {o!r}")
            return
        if math.isfinite(a) and math.isfinite(o):
            self.worst = max(self.worst, abs(a - o))
        w = float(fmt % a) if fmt and math.isfinite(a) else a
        if math.isfinite(w) and math.isfinite(o):
            self.worst_written = max(self.worst_written, abs(w - o))
        if not (w == o or abs(w - o) <= tol):
            self.bad.append(f"{what}: here {a!r}, {self.name} {o!r}")


CA_STATS: tuple[tuple[str, str], ...] = (
    ("n_deploy", "n_deploy"), ("cov_mean", "cov_mean"), ("cov_lo", "cov_lo"), ("cov_hi", "cov_hi"),
    ("nominal", "nominal"), ("below85", "below85"), ("share_ge90", "share_ge90"), ("share_ge89", "share_ge89"),
    ("width", "width_mean"), ("is", "is_mean"), ("ratio_gm", "ratio_gm"), ("ratio_lo", "ratio_lo"),
    ("ratio_hi", "ratio_hi"), ("ratio_n", "ratio_n"), ("ratio_excluded", "ratio_excluded"), ("inf_share", "inf_share"),
    ("judged", "judged"))
E20_STATS: tuple[tuple[str, str], ...] = (
    *((m, c) for m, c in CA_STATS if not m.startswith("share")), ("n_pairs", "n_pairs"), ("cov_pooled", "cov_pooled"),
    ("cov_pooled_lo", "cov_pooled_lo"), ("cov_pooled_hi", "cov_pooled_hi"))
E20_R_STATS: tuple[tuple[str, str], ...] = (("diff_pp", "diff_pp"), ("diff_lo_pp", "diff_lo_pp"),
                                            ("diff_hi_pp", "diff_hi_pp"), ("diff_n", "diff_n"))


def check_cells_admin(cells: Mapping[Key, Rec], ca: pd.DataFrame) -> FileCheck:
    """Check 1, cells_admin.csv: every line of the three confirmation blocks whose row this script computes."""
    fc = FileCheck("cells_admin.csv")
    keys = {d.key for d in DATASETS if d.source == "e17"}
    for r in ca.to_dict("records"):
        if r["block"] not in keys or r["row"] not in ROW or not pt._fin(r["n_deploy"]):
            continue
        rec = cells.get((str(r["block"]), str(r["base"]), str(r["row"]), FROZEN))
        what = f"{r['block']} {r['base']} {r['row']}"
        if rec is None:
            fc.bad.append(f"{what}: in cells_admin.csv, not computed here")
            continue
        for mine, col in CA_STATS:
            fc.add(f"{what} {col}", rec.get(mine, NAN), r[col], CELLS_FMT)
    return fc


def check_e20(cells: Mapping[Key, Rec], e20: pd.DataFrame) -> FileCheck:
    """Check 1, E20_timeorder.csv: quantities frozen and R of every row (full precision in the file)."""
    fc = FileCheck("E20_timeorder.csv")
    keys = {d.key for d in DATASETS if d.source == "e17"}
    for r in e20.to_dict("records"):
        q = str(r["quantity"])
        if r["set"] not in keys or q not in (FROZEN, ROLL) or r["row"] not in ROW or r["status"] != "ok":
            continue
        rec = cells.get((str(r["set"]), str(r["base"]), str(r["row"]), q))
        what = f"{r['set']} {r['base']} {r['row']} {q}"
        if rec is None:
            fc.bad.append(f"{what}: in E20_timeorder.csv, not computed here")
            continue
        for mine, col in (*E20_STATS, *(E20_R_STATS if q == ROLL else ())):
            fc.add(f"{what} {col}", rec.get(mine, NAN), r[col])
    return fc


E23_LINE_ENTRIES = ("compare", "E1", "E2", "E3", "E5", "E6", "E9", "E10")
E23_PREFIX: tuple[tuple[str, str], ...] = (("frozen_", FROZEN), ("R_", ROLL), ("hcp_", FROZEN), ("sw_", FROZEN))
E23_RATIO_ROW = {"E6": "sw", "E10": "hcp"}  # ratio lines of E6 / E10 without a line key
E23_RATIO_METRIC = {"ratio_sw_over_gapcal_gm": "ratio_gm", "ratio_hcp_over_gapcal_gm": "ratio_gm",
                    "ratio_lo": "ratio_lo", "ratio_hi": "ratio_hi", "ratio_n": "ratio_n",
                    "ratio_excluded": "ratio_excluded"}
E7_METRIC = {"share_gapcal_r": (GAPCAL_R, "share"), "n_ge_gapcal_r": (GAPCAL_R, "n_ge"), "n_gapcal_r": (GAPCAL_R, "n"),
             "share_gapcal": (REF, "share"), "n_ge_gapcal": (REF, "n_ge"), "n_gapcal": (REF, "n")}


def _blank(x: object) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x)) or str(x) in ("", "nan")


def check_e23(cells: Mapping[Key, Rec], rep: pd.DataFrame) -> tuple[FileCheck, int]:
    """Check 1, E23_conf_report.csv (read as text; values in full precision): the lines of compare, E1-E3, E5, E6,
    E9 and E10 that are rows of this script (same year, base, group, method, score, predictor; metric prefixes
    frozen_ / R_ / hcp_ / sw_ give the protocol), the ratio lines of E6 and E10, and the shares of E7.

    Returns:
        (the check, lines of the file that are not cells of this script).
    """
    fc = FileCheck("E23_conf_report.csv")
    keys = {d.key for d in DATASETS if d.source == "e23"}
    idx = {(ds, base, s.group, s.method, s.score, s.predictor(base)): s.key
           for ds in keys for s in FROZEN_ROWS for base in BASES if not (s.pred == "lr" and base != "lr")}
    other = 0
    for r in rep.to_dict("records"):
        entry, year, base, metric = str(r["entry"]), str(r["year"]), str(r["base"]), str(r["metric"])
        if year not in keys:
            other += 1
            continue
        if entry == "E7" and metric in E7_METRIC:
            row, kind = E7_METRIC[metric]
            rec = cells.get((year, base, row, FROZEN))
            if rec is None:
                fc.bad.append(f"E7 {year} {base} {metric}: not computed here")
                continue
            n, sh = _f(rec["n_deploy"]), _f(rec["share_ge90"])
            mine = {"share": sh, "n_ge": round(sh * n) if math.isfinite(sh * n) else NAN, "n": n}[kind]
            fc.add(f"E7 {year} {base} {metric}", mine, r["value"])
            continue
        if entry in E23_RATIO_ROW and _blank(r["source"]) and metric in E23_RATIO_METRIC:
            rec = cells.get((year, base, E23_RATIO_ROW[entry], FROZEN))
            if rec is None:
                fc.bad.append(f"{entry} {year} {base} {metric}: not computed here")
                continue
            fc.add(f"{entry} {year} {base} {metric}", rec.get(E23_RATIO_METRIC[metric], NAN), r["value"])
            continue
        if entry not in E23_LINE_ENTRIES or _blank(r["source"]):
            other += 1
            continue
        key = idx.get((year, base, str(r["source"]), str(r["method"]), str(r["score"]), str(r["predictor"])))
        if key is None:
            other += 1
            continue
        proto, stat = FROZEN, metric
        for pre, p in E23_PREFIX:
            if metric.startswith(pre):
                proto, stat = p, metric[len(pre):]
                break
        rec = cells.get((year, base, key, proto))
        if rec is None:
            fc.bad.append(f"{entry} {year} {base} {key} {metric}: not computed here")
            continue
        if stat not in rec:
            other += 1
            continue
        fc.add(f"{entry} {year} {base} {key} {metric}", rec[stat], r["value"])
    return fc, other


def check_expected(cells: Mapping[Key, Rec]) -> list[tuple[str, str, str, bool]]:
    """Check 2: EXPECTED against the cells (kriging predictor), rounded as given.

    Returns:
        (description, given, here, equal) per number.
    """
    out = []
    for ds, row, proto, stat, val, nd in EXPECTED:
        rec = cells.get((ds, EXPECTED_BASE, row, proto))
        scale = 1.0 if stat.startswith("ratio") else 100.0
        got = f"{scale * _f(rec[stat]):.{nd}f}" if rec is not None and stat in rec else "no result"
        want = f"{val:.{nd}f}"
        label = ROW[row].label if row in ROW else row
        what = (f"{DS[ds].name} · {e19_plain(label)} (`{ROW[row].method if row in ROW else row}`) · "
                f"{'frozen' if proto == FROZEN else 'rule R'} · {stat}")
        out.append((what, want, got, got == want))
    return out


def e19_plain(label: str) -> str:
    """LaTeX label in plain text (e19_weighted_coverage._plain)."""
    return e20r.e19._plain(label)


def check_counts(res: Results) -> list[str]:
    """Check 3: every cell shown in the tables has the data set's number of deployments.

    Returns:
        One line per cell that is missing or has another count (empty: all complete).
    """
    bad: list[str] = []

    def one(ds: DataSet, what: str, rec: Mapping[str, Any] | None) -> None:
        n = _f(rec.get("n_deploy", NAN)) if rec is not None else NAN
        if n != ds.n_expected:
            bad.append(f"{ds.name} · {what}: deployments "
                       f"{'no result' if rec is None else int(n) if math.isfinite(n) else n}, should be {ds.n_expected}")

    for ds in DATASETS:
        for spec in BASE_ROWS:  # loo_t_sc too (in cells_v46.csv and tab_ablation_conf*.tex)
            for base in BASES:
                if spec.pred == "lr" and base != "lr":
                    continue
                if res.ran(ds.key, spec.group, FROZEN):
                    one(ds, f"{base} {spec.key} frozen", res.get(ds.key, spec, base, FROZEN))
                if ds.rolling and res.ran(ds.key, spec.group, ROLL):
                    one(ds, f"{base} {spec.key} rule R", res.get(ds.key, spec, base, ROLL))
        if ds.rolling:
            an = res.analyses.get(ds.key)
            n = len(an.used.get(ROLL, [])) if an is not None else 0
            if n != ds.n_expected:
                bad.append(f"{ds.name}: {n} deployments pooled under rule R, should be {ds.n_expected}")
    for key in ABL_SETS:
        for base in BASES:
            for spec in v3b.ABL_ROWS:
                run, row = abl_cell(res, key, base, spec.no)
                if run:
                    one(DS[key], f"{base} ablation row {spec.no} ({spec.variant})", row)
    return bad


# ----------------------------------------------------------------------------- cells shared with existing tables

_TEX_ROW = re.compile(r"^(?P<body>.*?) \\\\ % (?P<comment>.+)$")
_PANEL = re.compile(r"\\emph\{([^}]*)\}")
PANEL_BASE = {v: k for k, v in e20r.PANEL.items()}  # Kriging predictor -> krg


def parse_tex_rows(text: str) -> list[tuple[str, str, list[str]]]:
    """Body rows of a generated table: (panel name or "", trailing comment, cells split at " & ")."""
    out: list[tuple[str, str, list[str]]] = []
    panel = ""
    for line in text.splitlines():
        if line.startswith("%"):
            continue
        if line.startswith(r"\multicolumn") and r"\emph{" in line:
            m = _PANEL.search(line)
            panel = m.group(1) if m else ""
            continue
        m = _TEX_ROW.match(line)
        if m:
            out.append((panel, m.group("comment").strip(), m.group("body").split(" & ")))
    return out


def _line_key(comment: str) -> str | None:
    """Row key of a "method score [group]" comment (tab_admin, tab_eea, tab_timeorder)."""
    m = re.fullmatch(r"(\S+) (\S+) \[(\S+)\]", comment)
    if not m:
        return None
    hit = [s.key for s in BASE_ROWS if (s.method, s.score, s.group) == (m.group(1), m.group(2), m.group(3))]
    return hit[0] if len(hit) == 1 else None


@dataclass
class TexCheck:
    """Cells compared with one existing table."""

    name: str
    n: int = 0
    bad: list[str] = field(default_factory=list)

    def add(self, what: str, mine: str, theirs: str) -> None:
        """Compare one cell string."""
        self.n += 1
        if mine != theirs.strip():
            self.bad.append(f"{self.name} {what}: here {mine!r}, there {theirs.strip()!r}")


def check_tex(res: Results, tables: Path) -> list[TexCheck]:
    """Cells of the five new tables that existing tables already show, compared string by string.

    tab_ablation*.tex: AQS 2024 and AURN 2024 blocks of table 2 (required); tab_admin*.tex: Cov., <85, Ratio of the
    three e17 data sets; tab_eea.tex: the same of EEA 2024 and 2025 (both panels); tab_timeorder.tex: Interl. = Cov.,
    Rolling without its marks = Roll., Ratio = rule-R ratio of table 3's formatting.

    Returns:
        One TexCheck per existing table.
    """
    out: list[TexCheck] = []
    abl_old = ("aqi437_2023", "aqs_pm25_y2024", "aurn_pm25_aurn2024")  # column blocks of tab_ablation*.tex
    by_no = {s.no: s for s in v3b.ABL_ROWS}
    for name, base in (("tab_ablation.tex", "krg"), ("tab_ablation_lr.tex", "lr")):
        tc = TexCheck(name)
        for _p, com, cells in parse_tex_rows((tables / name).read_text(encoding="utf-8")):
            spec = by_no.get(int(com.split()[0])) if com.split()[0].isdigit() else None
            if spec is None:
                continue
            for key in ("aqs_2024", "aurn_2024"):
                lb = next(x for x in v3b.LABELS if x.block == key)
                i = abl_old.index(lb.label)
                theirs = cells[3 + 4 * i: 7 + 4 * i]
                for col, a, t in zip(("Cov.", "<85", ">=90", "Ratio"), abl_strings(res, key, base, spec), theirs,
                                     strict=True):
                    tc.add(f"{DS[key].name} row {spec.no} {col}", a, t)
        out.append(tc)
    blocks = [b.key for b in v3.BLOCKS]
    for name, base in (("tab_admin.tex", "krg"), ("tab_admin_lr.tex", "lr")):
        tc = TexCheck(name)
        for _p, com, cells in parse_tex_rows((tables / name).read_text(encoding="utf-8")):
            key = _line_key(com)
            if key is None:
                continue
            for ds in (d for d in DATASETS if d.source == "e17"):
                i = blocks.index(ds.key)
                s = cell_strings(res, ds, ROW[key], base)
                for col, a, t in zip(("Cov.", "<85", "Ratio"), (s["cov"], s["b85"], s["ratio"]),
                                     cells[1 + 3 * i: 4 + 3 * i], strict=True):
                    tc.add(f"{ds.name} {key} {col}", a, t)
        out.append(tc)
    for name, sets, kind in (("tab_eea.tex", ("eea2024", "eea2025"), "frozen"),
                             ("tab_timeorder.tex", ("aqs_2024", "aqs_2022", "aurn_2024"), "rolling")):
        tc = TexCheck(name)
        for panel, com, cells in parse_tex_rows((tables / name).read_text(encoding="utf-8")):
            key, base = _line_key(com), PANEL_BASE.get(panel)
            if key is None or base is None:
                continue
            for i, k in enumerate(sets):
                s = cell_strings(res, DS[k], ROW[key], base)
                theirs = cells[1 + 3 * i: 4 + 3 * i]
                mine = ((s["cov"], s["b85"], s["ratio"]) if kind == "frozen" else
                        (s["cov"], s["roll"], s["roll_ratio"]))
                theirs = theirs if kind == "frozen" else [theirs[0], theirs[1].replace(e20r.MINUS, "").replace(
                    e20r.PLUS, ""), theirs[2]]
                for col, a, t in zip(("Cov.", "<85" if kind == "frozen" else "Roll.", "Ratio"), mine, theirs,
                                     strict=True):
                    tc.add(f"{DS[k].name} {base} {key} {col}", a, t)
        out.append(tc)
    return out


@dataclass
class CheckReport:
    """Every check (all passed when build writes)."""

    files: list[FileCheck]
    e23_other: int
    expected: list[tuple[str, str, str, bool]]
    counts: list[str]
    tex: list[TexCheck]
    internal: list[str]


def run_checks(res: Results, paths: Paths) -> CheckReport:
    """Checks 1-4 (module docstring).

    Raises:
        SelfCheckError: Any check failed (the message lists the failures).
    """
    fc_ca = check_cells_admin(res.cells, pd.read_csv(paths.cells_admin))
    fc_20 = check_e20(res.cells, pd.read_csv(paths.e20_csv))
    fc_23, other = check_e23(res.cells, pd.read_csv(paths.e23_csv, dtype=str))
    exp = check_expected(res.cells)
    counts = check_counts(res)
    tex = check_tex(res, paths.tables)
    fails = [*(f"check 1: {b}" for f in (fc_ca, fc_20, fc_23) for b in f.bad),
             *(f"check 1: {f.name}: nothing compared" for f in (fc_ca, fc_20, fc_23) if f.n == 0),
             *(f"check 2: {d}: given {w}, here {g}" for d, w, g, ok in exp if not ok),
             *(f"check 3: {c}" for c in counts),
             *(f"check 4: {p}" for p in res.problems),
             *(f"check 4: {b}" for t in tex for b in t.bad)]
    for f in (fc_ca, fc_20, fc_23):
        logger.info("%s: %d values, largest difference %.3g (written as the file: %.3g), %d mismatches", f.name, f.n,
                    f.worst, f.worst_written, len(f.bad))
    if fails:
        for s in fails[:60]:
            logger.error("%s", s)
        raise SelfCheckError(f"{len(fails)} check failures (first: {fails[0]})")
    return CheckReport([fc_ca, fc_20, fc_23], other, exp, counts, tex, list(res.internal))


# ----------------------------------------------------------------------------- cells_v46.csv and numbers_v46.md

CSV_COLUMNS = ["set", "set_name", "n_expected", "base", "row", "label", "group", "method", "score", "predictor",
               "protocol", "in_tables", "source", "n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85",
               "share_ge90", "share_ge89", "inf_share", "judged", "width_mean", "is_mean", "ratio_gm", "ratio_lo",
               "ratio_hi", "ratio_n", "ratio_excluded", "n_pairs", "cov_pooled", "cov_pooled_lo", "cov_pooled_hi",
               "diff_pp", "diff_lo_pp", "diff_hi_pp", "diff_n"]
GAPCAL_R_LABEL = next(r.name for r in v3b.ABL_ROWS if r.group == "e18").replace(v3b.SECT, "")  # \GapCal{}-R
ABL_KEYS = {s.admin_row for s in v3b.ABL_ROWS if s.admin_row}


def _tables_of(key: str) -> str:
    t = []
    if key in {s.key for s in CONFIRM_ROWS}:
        t += ["tab_confirm", "tab_eea_rolling"] if key in {s.key for s in ROLL_ROWS} else ["tab_confirm"]
    if key in ABL_KEYS or key == GAPCAL_R:
        t.append("tab_ablation_conf")
    return ";".join(t)


def cells_frame(res: Results) -> pd.DataFrame:
    """cells_v46.csv: one line per data set x base x row x protocol (an LR-only row under lr only)."""
    out: list[dict[str, object]] = []
    for ds in DATASETS:
        for base in BASES:
            for key in (*ROW, GAPCAL_R):
                for proto in (FROZEN, ROLL):
                    rec = res.cells.get((ds.key, base, key, proto))
                    if rec is None:
                        continue
                    spec = ROW.get(key)
                    line: dict[str, object] = {
                        "set": ds.key, "set_name": ds.name, "n_expected": ds.n_expected, "base": base, "row": key,
                        "label": e19_plain(spec.label if spec else GAPCAL_R_LABEL),
                        "group": spec.group if spec else "e18", "method": spec.method if spec else e23.GAPCAL_R,
                        "score": spec.score if spec else "abs", "predictor": spec.predictor(base) if spec else base,
                        "protocol": proto, "in_tables": _tables_of(key),
                        "source": res.sources.get((ds.key, key), "runs (frozen protocol)" if proto == FROZEN else
                                                  "runs (rule R, blocks 2-6)")}
                    line |= {c: rec.get({"width_mean": "width", "is_mean": "is"}.get(c, c), NAN)
                             for c in CSV_COLUMNS[13:]}
                    out.append(line)
    return pd.DataFrame(out, columns=CSV_COLUMNS)


def _p2(x: object) -> str:
    v = _f(x)
    return f"{100 * v:.2f}" if math.isfinite(v) else "—"


def _ci(rec: Mapping[str, Any], m: str, lo: str, hi: str, pct: bool) -> str:
    f = (lambda x: _p2(x)) if pct else (lambda x: f"{_f(x):.3f}" if math.isfinite(_f(x)) else "—")
    s = f(rec.get(m, NAN))
    if math.isfinite(_f(rec.get(lo, NAN))) and math.isfinite(_f(rec.get(hi, NAN))):
        s += f" [{f(rec[lo])}, {f(rec[hi])}]"
    return s


def _yn(x: object) -> str:
    v = _f(x)
    return "—" if math.isnan(v) else ("yes" if v == 1 else "no")


def _ratio_md(rec: Mapping[str, Any], is_ref: bool) -> str:
    if is_ref:
        return "1 (itself)"
    s = _ci(rec, "ratio_gm", "ratio_lo", "ratio_hi", False)
    n = _f(rec.get("ratio_n", NAN))
    s += f" ({int(n)})" if math.isfinite(n) else ""
    return s + (", not judged" if v3._unjudged(rec) else "")  # type: ignore[arg-type]


def _md_line(name: str, code: str, proto: str, rec: Mapping[str, Any] | None, is_ref: bool) -> str:
    if rec is None:
        return f"| {name} | {code} | {proto} | not run | | | | | | | | |"
    diff = (_ci({k: _f(rec.get(k, NAN)) / 100 for k in ("diff_pp", "diff_lo_pp", "diff_hi_pp")}, "diff_pp",
                "diff_lo_pp", "diff_hi_pp", True) if proto == "rule R" else "")
    return (f"| {name} | {code} | {proto} | {int(_f(rec['n_deploy']))} | {_ci(rec, 'cov_mean', 'cov_lo', 'cov_hi', True)}"
            f" | {_yn(rec.get('nominal'))} | {_p2(rec.get('below85'))} | {_p2(rec.get('share_ge90'))} | "
            f"{_p2(rec.get('inf_share'))} | {_yn(rec.get('judged'))} | {_ratio_md(rec, is_ref)} | {diff} |")


MD_HEAD = [("| row | code name (group, predictor) | protocol | deployments | coverage % "
            "[95%] | nominal | <85% | ≥90% | unbounded % | judged | ratio ÷ GapCal "
            "[95%] (pairs) | R − frozen, percentage points [95%] |"),
           "|---|---|---|---:|---|---|---:|---:|---:|---|---|---|"]


def numbers_md(res: Results, rep: CheckReport, command: str, stamp: str) -> str:
    """numbers_v46.md: every number of the tables, the checks and the open points."""
    L = [f"# List of the numbers of the version 4.6 confirmation tables ({stamp})", "",
         (f"Generating command: `{command}`. Coverage, shares and unbounded shares in % (two decimals); ratio = geometric mean of the per-deployment interval-score ratio "
          "this method ÷ GapCal [95% interval] (pairs), three decimals; the ratio under rule R is against GapCal under rule R; R − frozen = deployment mean of the coverage "
          "difference rule R minus frozen protocol on the same deployment [t 95% interval], percentage points. Nominal = deployment mean ≥ 89% and t 95% interval upper end "
          "≥ 90%; judged = deployment mean of the share of unbounded pairs ≤ 5% and finite interval score. All numbers are also in `cells_v46.csv` in the same directory."), "",
         (f"Row name '{NAIVE_LABEL}' = `naive_snap` of group heavy (predictor gp): `naive_snapshot` of "
          "`code/e7_opponents.py`, a naive split conformal on the monitored sites at each test time; the label 'Kriging "
          "interval' in `paper_tables_v3.py` and `e19_weighted_coverage.py` is a misnomer (both files frozen, not changed)."), "",
         "## 1. Rows of each data group (Table 1 tab_confirm*.tex; rule R of EEA 2024 is also Table 3 tab_eea_rolling.tex)", "",
         ("'Split CP, learned scale' (`loo_t_sc`, group ours) was not run under rule R or on EEA; "
          "since 2026-11-18 it is not in Table 1, only in row 2 of Table 2; its frozen-protocol "
          "numbers are listed below anyway."), ""]
    for ds in DATASETS:
        for base in BASES:
            L += [f"### {ds.name} ({ds.n_expected}) · {'kriging' if base == 'krg' else 'linear'} predictor", "", *MD_HEAD]
            for spec in (*BASE_ROWS, *(ROW[k] for k in ("fam_gamma_global", "fam_gam_nt_global"))):
                if spec.pred == "lr" and base != "lr":
                    continue
                code = f"`{spec.method}`/{spec.score} ({spec.group}, {spec.predictor(base)})"
                name = e19_plain(spec.label)
                for proto, pname in ((FROZEN, "frozen"), (ROLL, "rule R")):
                    if proto == ROLL and not (ds.rolling and res.ran(ds.key, spec.group, ROLL)):
                        continue
                    if not res.ran(ds.key, spec.group, proto):
                        L.append(f"| {name} | {code} | {pname} | not run | | | | | | | | |")
                        continue
                    L.append(_md_line(name, code, pname, res.cells.get((ds.key, base, spec.key, proto)),
                                      spec.key == REF))
            g = res.cells.get((ds.key, base, GAPCAL_R, FROZEN))
            L.append(_md_line(e19_plain(GAPCAL_R_LABEL), f"`{e23.GAPCAL_R}` ({res.sources.get((ds.key, GAPCAL_R), '')})",
                              "frozen", g, False))
            L.append("")
    L += ["## 2. Ablation (Table 2 tab_ablation_conf*.tex)", "",
          ("The two groups AQS 2024 and AURN 2024 are taken from `paper_tables_v3b.ablation_frame` (the "
           "existing `cells_admin.csv` and `evidence/E18_family_*.csv`) and are character for character the "
           "same as the same cell of `tab_ablation*.tex`; EEA 2024 is computed by this script from the run "
           "directories, and GapCal-R by section 5 of `code/e18_family_report.py` on "
           "`runs/e23_eea_family/eea2024`. The four rows of group `ours` were not run on EEA."), "",
          "| data group | predictor | row | pool / scale / weights | code name | deployments | coverage % [95%] | nominal | <85% | ≥90% | ratio [95%] |",
          "|---|---|---:|---|---|---:|---|---|---:|---:|---|"]
    for key in ABL_SETS:
        for base in BASES:
            for spec in v3b.ABL_ROWS:
                pool = f"{spec.pool} / {spec.scale} / {spec.weights}".replace(r"$\times$", "×")
                pre = (f"| {DS[key].name} | {base.upper()} | {spec.no} | {pool} | "
                       f"`{spec.variant}` |")
                if (key, spec.no) in res.abl_not_run:
                    L.append(pre + " not run | | | | | |")
                    continue
                r = res.abl.get((key, base, spec.no))
                if r is None:
                    L.append(pre + " no result | | | | | |")
                    continue
                L.append(pre + f" {int(_f(r['n_deploy']))} | {_ci(r, 'cov_mean', 'cov_lo', 'cov_hi', True)} | "
                         f"{_yn(r['nominal'])} | {_p2(r['below85'])} | {_p2(r['share_ge90'])} | "
                         f"{_ratio_md(r, spec.no == 10)} |")
    L += ["", "## 3. Checks (all passed; if any item fails, the script ends with exit code 3 and writes nothing)", "", "### 3.1 Value-by-value comparison with existing files (item 1)", ""]
    fmt = {"cells_admin.csv": "in the format of that file (%.10g)", "E20_timeorder.csv": "full precision",
           "E23_conf_report.csv": "full precision (numeric columns are text)"}
    for f in rep.files:
        L.append(f"- `{f.name}`: {f.n} values compared, largest difference after writing {fmt.get(f.name, '')} "
                 f"{f.worst_written:.3g} (tolerance {TOL:g}); largest difference before rounding {f.worst:.3g}" + (" (from the rounding of that file at %.10g)" if f.worst > f.worst_written
                                                          else "") + ".")
    L += [("- Rows of `E23_conf_report.csv` that are not cells of this script (other competitor configurations, "
           f"`loo_global_sc`, coverage pooled over readings, per country, E4, E8, etc.): {rep.e23_other}, not compared."), "",
          "### 3.2 Numbers computed another way (item 2, kriging)", "", "| number | given | this script | agree |", "|---|---:|---:|---|"]
    L += [f"| {d} | {w} | {g} | {'yes' if ok else 'no'} |" for d, w, g, ok in rep.expected]
    L += ["", "### 3.3 Deployments (item 3)", "",
          ("Every non-empty cell of the tables (frozen, rule R, ablation) has as many deployments as its group (46, 42, 12, 23, 23), and the pooled deployments of rule R are complete as well."
           if not rep.counts else "; ".join(rep.counts)), "", "### 3.4 Internal consistency and the same cells of existing tables", ""]
    L += [f"- {s}" for s in rep.internal]
    L += [f"- `{t.name}`: {t.n} cells character for character the same" for t in rep.tex]
    L += ["", "## 4. Inputs read", "", *res.reads, "", "## 5. Uncertain points", ""]
    L += [f"- {s}" for s in res.uncertain] or ["- none"]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- the kriging interval (E25)

KV_SUB: tuple[str, ...] = ("Deployments", "Cov.", r"95\% CI", r"$<$85", r"Ratio [95\% CI]", "All readings",
                           r"\GapCal{} Cov.")
KV_PANELS: tuple[tuple[str, tuple[str, ...]], ...] = (("Frozen protocol", ("dev", "confirm", "eea")),
                                                      ("Rule R", ("rule_r",)))
KV_NAME: dict[str, str] = {
    "aqi437_2023": "AQI-437, cities", "aqs_2023": "AQS 2023, states", "aurn_2023": "AURN 2023, regions",
    "aqs_2024": "AQS 2024, states", "aqs_2022": "AQS 2022, states", "aurn_2024": "AURN 2024, regions",
    "aqs_2024_cluster": "AQS 2024, cluster", "aqs_2024_isolated": "AQS 2024, isolated",
    "aurn_2024_random": "AURN 2024, random", "aurn_2024_cluster": "AURN 2024, cluster",
    "aurn_2024_isolated": "AURN 2024, isolated", "eea2024": "EEA 2024, countries", "eea2025": "EEA 2025, countries",
    "aqs_2024_R": "AQS 2024, states", "aqs_2022_R": "AQS 2022, states", "aurn_2024_R": "AURN 2024, regions",
    "eea2024_R": "EEA 2024, countries"}


def _kv_ratio(rec: Mapping[str, Any]) -> str:
    """Ratio [95% CI] (two decimals); -- when not judged or not finite."""
    if v3._unjudged(rec) or not pt._fin(rec.get("ratio_gm", NAN)):  # type: ignore[arg-type]
        return "--"
    s = f"{_f(rec['ratio_gm']):.2f}"
    lo, hi = _f(rec.get("ratio_lo", NAN)), _f(rec.get("ratio_hi", NAN))
    return s + (f" [{lo:.2f}, {hi:.2f}]" if math.isfinite(lo) and math.isfinite(hi) else "")


def krigvar_line(s: e25r.Setting, rec: Mapping[str, Any], g: Mapping[str, Any]) -> str:
    """One row of tab_krigvar.tex."""
    lo, hi, pooled = _f(rec.get("cov_lo", NAN)), _f(rec.get("cov_hi", NAN)), _f(rec.get("cov_pooled", NAN))
    vals = [str(int(_f(rec["n_deploy"]))), v3._cov(rec),  # type: ignore[arg-type]
            f"[{100 * lo:.1f}, {100 * hi:.1f}]" if math.isfinite(lo) and math.isfinite(hi) else "--",
            pt.pct0(rec.get("below85", NAN)), _kv_ratio(rec), f"{100 * pooled:.1f}" if math.isfinite(pooled) else "--",
            v3._cov(g)]  # type: ignore[arg-type]
    return f"{KV_NAME[s.key]} & " + " & ".join(vals) + rf" \\ % {s.key}"


def render_krigvar(rep: e25r.Report) -> list[str]:
    """tab_krigvar.tex: one row per E25 setting, frozen protocol (development data, first confirmation, EEA, separated
    by \\addlinespace), then rule R."""
    ncol = 1 + len(KV_SUB)
    out = [rf"\begin{{tabular}}{{@{{}}l*{{{len(KV_SUB)}}}{{r}}@{{}}}}", r"\toprule",
           "Setting & " + " & ".join(KV_SUB) + r" \\", r"\midrule"]
    for j, (title, sections) in enumerate(KV_PANELS):
        if j:
            out.append(r"\midrule")
        out.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        prev = None
        for s in e25r.SETTINGS:
            if s.section not in sections:
                continue
            if prev is not None and s.section != prev:
                out.append(r"\addlinespace[2pt]")
            prev = s.section
            out.append(krigvar_line(s, rep.records[s.key], rep.gapcal[s.key]))
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def krigvar_head(stamp: str, command: str) -> list[str]:
    """Head comment lines of tab_krigvar.tex."""
    return [f"% generated {stamp} by: {command}",
            ("% Kriging interval (E25; $^{\\S}$ in tab_confirm.tex): the kriging predictor's own interval f +- z "
             "sigma_OK, no calibration (code/e25_krigvar.py, plan/E25_krigvar_design.md); added after the "
             "confirmations, not in E5's list of opponents; numbers by code/e25_report.py (= evidence/E25_krigvar.csv)"),
            ("% Deployments = held-out units or synthetic gaps; Cov. = deployment-mean coverage (%); 95% CI = its t "
             "interval; $<$85 = share of deployments below 85%; Ratio = paired per-deployment interval-score ratio to "
             "\\GapCal{} in the same setting, geometric mean [t 95% interval]; All readings = coverage of all (target, "
             "time) pairs pooled (sum n cov / sum n); \\GapCal{} Cov. = \\GapCal{}'s deployment-mean coverage in the "
             "same setting"),
            ("% bold = nominal (deployment mean >= 89% and t 95% upper end >= 90%) and at most 5% unbounded pairs "
             "(the kriging interval has none); Ratio -- = not compared"),
            ("% frozen protocol: development data (AQI-437 cities, AQS 2023 states, AURN 2023 regions), first "
             "confirmation (administrative hold-outs, then synthetic gaps), EEA; rule R: calibration on the previous "
             "block, test on the block, blocks 2-6 pooled per deployment, ratio to \\GapCal{} under rule R"),
            ("% \\GapCal{}: administrative hold-outs gam_t_global_f01 (e17fam), synthetic gaps gam_t_global (ours), as "
             "in tab_confirm.tex and the synthetic-gap tables")]


def _md_ci(rec: Mapping[str, Any], m: str, lo: str, hi: str, scale: float, nd: int) -> str:
    def f(x: float) -> str:
        return f"{scale * x:.{nd}f}" if math.isfinite(x) else "—"
    a, b = _f(rec.get(lo, NAN)), _f(rec.get(hi, NAN))
    return f(_f(rec.get(m, NAN))) + (f" [{f(a)}, {f(b)}]" if math.isfinite(a) and math.isfinite(b) else "")


def numbers_krig_md(res: Results, command: str, stamp: str) -> str:
    """numbers_v46c.md: every E25 number, the confirmation and rule-R summaries, the EEA shares below 85%,
    nominal_and_sharper, the cells of the tables and the checks."""
    rep = res.krig
    if rep is None:
        raise SelfCheckError("the E25 numbers (code/e25_report.py) were not computed")
    by = {s.key: s for s in e25r.SETTINGS}
    L = [f"# List of the numbers of the kriging variance interval (Kriging interval, E25) (version 4.6c, {stamp})", "",
         (f"Generating command: `{command}`. The numbers are computed by `compute` of `code/e25_report.py` (identical value by value to `evidence/E25_krigvar.csv`, see section 6); the "
          "statistics are the same functions as for the other rows of Table 1. Kriging predictor. Coverage and shares in %; ratio = geometric mean of the per-deployment interval-score ratio "
          "kriging variance interval ÷ GapCal [t 95%]; nominal = deployment mean ≥ 89% and t 95% interval upper end ≥ 90%; judged = share of unbounded pairs ≤ 5% and finite interval score; "
          "nominal_and_sharper = nominal and judged and upper end of the ratio interval < 1. Added after the confirmation, not in the competitor list of E5. Numbers only, no interpretation."), "",
         "## 1. All numbers of each setting", "", e25r.MD_HEAD, "|" + "---|" * 15]
    L += [e25r.md_line(s, rep.records[s.key], rep.gapcal[s.key], rep.n_excluded[s.key]) for s in e25r.SETTINGS]

    def short(keys: Sequence[str], title: str) -> list[str]:
        out = [f"## {title}", "", "| data | coverage % [t 95%] | nominal | ratio ÷ GapCal [95%] (pairs) |", "|---|---|---|---|"]
        for k in keys:
            r = rep.records[k]
            out.append(f"| {by[k].name} | {_md_ci(r, 'cov_mean', 'cov_lo', 'cov_hi', 100.0, 2)} | "
                       f"{e25r._yn(r['nominal'])} | {_md_ci(r, 'ratio_gm', 'ratio_lo', 'ratio_hi', 1.0, 3)} "
                       f"({int(_f(r['ratio_n']))}) |")
        return [*out, ""]

    L += ["", *short(("aqs_2024", "aqs_2022", "aurn_2024", "eea2024", "eea2025"), "2. Five confirmation data groups (frozen protocol, whole states / regions / countries)")]
    L += short(("aqs_2024_R", "aqs_2022_R", "aurn_2024_R", "eea2024_R"), "3. Four groups under rule R")
    L += ["## 4. Share of deployments below 85% in the two EEA years", ""]
    for k in ("eea2024", "eea2025"):
        r = rep.records[k]
        n = _f(r["n_deploy"])
        L.append(f"- {by[k].name}: {100 * _f(r['below85']):.2f}% ({round(_f(r['below85']) * n)} / {int(n)})")
    hits = [s for s in e25r.SETTINGS if rep.records[s.key]["nominal_and_sharper"] == 1.0]
    L += ["", "## 5. Settings with nominal_and_sharper true", ""]
    L += [f"- {e25r.SECTION_NAMES[s.section]} · {s.name}" for s in hits] or ["none"]
    L += ["", "## 6. Cells in the tables", ""]
    cells = []
    for d in DATASETS:
        st = cell_strings(res, d, K_SPEC, K_BASE)
        cells.append(f"{d.name}: Cov. {st['cov']}" + (f", Roll. {st['roll']}" if d.rolling else "")
                     + f", <85 {st['b85']}, Ratio {st['ratio']}")
    L += [f"- First row `{K_LABEL}` of `tab_confirm.tex` (followed by `\\midrule`): " + "; ".join(cells) + ". `tab_confirm_lr.tex` has no such row."]
    f0 = res.cells.get((ROLLING_TABLE_SET, K_BASE, K_KEY, FROZEN))
    r0 = res.cells.get((ROLLING_TABLE_SET, K_BASE, K_KEY, ROLL))
    L += [(f"- First row of the kriging part of `tab_eea_rolling.tex` (followed by `\\addlinespace[2pt]`): Interl. {e20r.cov_cell(f0)}, "
           f"Rolling {e20r.cov_cell(r0, diff_mark=True)}, Ratio {e20r.ratio_cell(r0, False)}; the linear part has no such row."),
          (f"- `tab_krigvar.tex` (supplementary material): {len(e25r.SETTINGS)} rows, {sum(s.protocol == FROZEN for s in e25r.SETTINGS)} "
           f"under the frozen protocol, {sum(s.protocol == ROLL for s in e25r.SETTINGS)} under rule R."),
          "", "## 7. Checks", "", *[f"- {x}" for x in res.krig_checks], *[f"- {x}" for x in rep.checks],
          "- These numbers are computed only after the acceptance (design section 6, four items) has fully passed; the acceptance record is in section 0 of `evidence/E25_krigvar.md`.", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- E26 evidence files

E26_CSV_COLUMNS = ["set", "base", "row_no", "row", "variant", "group", "deploy", "country", "cov", "is", "n_pairs"]
_BASE_NAME = {"krg": "kriging", "lr": "linear"}


def _r3(x: object) -> str:
    v = _f(x)
    return f"{v:.3f}" if math.isfinite(v) else "—"


def _iv(lo: object, hi: object, f: Any) -> str:
    return f"[{f(lo)}, {f(hi)}]" if math.isfinite(_f(lo)) and math.isfinite(_f(hi)) else "—"


def e26_table_a(res: Results, base: str) -> list[str]:
    """Table A of the E26 evidence: EEA 2024 rows 1-11 of table 2, one predictor."""
    out = [f"### Table A ({_BASE_NAME[base]} predictor): EEA 2024 rows 1–11", "",
           ("| row | pool / scale / weights | code name [group] | source | deployments | "
            "coverage % | t 95% interval | nominal | <85% share | ≥90% share | ratio ÷ GapCal "
            "(geometric mean) | ratio 95% interval | unbounded pair share % | judged | cells in "
            "the table (Cov. / <85 / ≥90 / Ratio) |"),
           "|---:|---|---|---|---:|---:|---|---|---:|---:|---:|---|---:|---|---|"]
    for spec in v3b.ABL_ROWS:
        run, r = abl_cell(res, E26_SET, base, spec.no)
        pool = f"{spec.pool} / {spec.scale} / {spec.weights}".replace(r"$\times$", "×")
        src = ("E26" if (E26_SET, base, spec.no) in res.abl_added else "E23 GapCal-R" if spec.group == "e18"
               else "E23" if run else "not run")
        pre = f"| {spec.no} | {pool} | `{spec.variant}` [{spec.group}] | {src} |"
        if not run or r is None:
            out.append(pre + " |" * 11)
            continue
        cells = " / ".join(abl_strings(res, E26_SET, base, spec))
        if spec.no == 10:
            ratio, riv = "1 (itself)", ""
        else:
            ratio, riv = _r3(r.get("ratio_gm")), _iv(r.get("ratio_lo"), r.get("ratio_hi"), _r3)
        out.append(pre + f" {int(_f(r['n_deploy']))} | {_p2(r.get('cov_mean'))} | "
                   f"{_iv(r.get('cov_lo'), r.get('cov_hi'), _p2)} | {_yn(r.get('nominal'))} | "
                   f"{_p2(r.get('below85'))} | {_p2(r.get('share_ge90'))} | {ratio} | {riv} | "
                   f"{_p2(r.get('inf_share'))} | {_yn(r.get('judged'))} | {cells} |")
    return [*out, ""]


@dataclass(frozen=True)
class PairS:
    """Table B numbers of one predictor: S = loo_t_sc (row 2), G = GapCal (row 10)."""

    diff: er.Interval  # paired per-deployment coverage difference S - G (fractions)
    n_low_s: int  # deployments of S below 85%
    n_low_g: int
    n: int  # deployments of S and of G (equal)


def e26_pair(res: Results, base: str) -> PairS:
    """S - G of table B (paired per deployment, e11_vs_opponents.paired_diff and uk_e7_report.t_interval).

    Raises:
        SelfCheckError: E26 was not read, or a count below 85% differs from the table's share.
    """
    if res.e26 is None:
        raise SelfCheckError("E26 was not read")
    s_rows = res.e26.read.rows[("loo_t_sc", base)]
    g_rows = res.e26.read.rows[(REF, base)]
    diff = er.t_interval(vo.paired_diff(s_rows, g_rows, "cov"))
    counts = []
    for rows, no in ((s_rows, 2), (g_rows, 10)):
        c = rows["cov"].to_numpy(dtype=float)
        c = c[[math.isfinite(x) for x in c]]
        k = int((c < cr.LOW).sum())
        _run, r = abl_cell(res, E26_SET, base, no)
        if r is None or k != round(_f(r["below85"]) * _f(r["n_deploy"])):
            raise SelfCheckError(f"E26 {base} row {no}: {k} deployments below 85% against the table's share")
        counts.append(k)
    if len(s_rows) != len(g_rows):
        raise SelfCheckError(f"E26 {base}: {len(s_rows)} deployments of loo_t_sc, {len(g_rows)} of GapCal")
    return PairS(diff, counts[0], counts[1], len(s_rows))


def e26_table_b(res: Results) -> list[str]:
    """Table B of the E26 evidence: S (row 2) against G (GapCal), and rows 3-5, both predictors."""
    out = ["### Table B: S = row 2 (`loo_t_sc`, single-site pool × learned scale) against G = GapCal (row 10)", "",
           ("| predictor | paired deployments | coverage difference S − G (percentage "
            "points, deployment mean) | t 95% interval | S countries below 85% | G "
            "countries below 85% | S ÷ G interval-score ratio | 95% interval | S judged |"),
           "|---|---:|---:|---|---:|---:|---:|---|---|"]
    for base in BASES:
        p = e26_pair(res, base)
        _run, s = abl_cell(res, E26_SET, base, 2)
        assert s is not None
        f2 = (lambda x: f"{100 * _f(x):+.2f}" if math.isfinite(_f(x)) else "—")
        out.append(f"| {_BASE_NAME[base]} | {p.diff.n} | {f2(p.diff.mean)} | {_iv(p.diff.lo, p.diff.hi, f2)} | "
                   f"{p.n_low_s} / {p.n} | {p.n_low_g} / {p.n} | {_r3(s.get('ratio_gm'))} | "
                   f"{_iv(s.get('ratio_lo'), s.get('ratio_hi'), _r3)} | {_yn(s.get('judged'))} |")
    out += ["", "Rows 3, 4, 5 each (against GapCal):", "",
            "| predictor | row | code name | nominal | ratio 95% interval | interval entirely below 1 | judged |", "|---|---:|---|---|---|---|---|"]
    for base in BASES:
        for spec in OURS_ABL[1:]:
            _run, r = abl_cell(res, E26_SET, base, spec.no)
            assert r is not None
            hi = _f(r.get("ratio_hi"))
            below = "— (not judged)" if v3._unjudged(r) else ("yes" if math.isfinite(hi) and hi < 1.0 else "no")  # type: ignore[arg-type]
            out.append(f"| {_BASE_NAME[base]} | {spec.no} | `{spec.variant}` | {_yn(r.get('nominal'))} | "
                       f"{_iv(r.get('ratio_lo'), r.get('ratio_hi'), _r3)} | {below} | {_yn(r.get('judged'))} |")
    return [*out, ""]


def e26_frame(res: Results) -> pd.DataFrame:
    """Per-deployment rows of the four E26 rows under both predictors (23 x 4 x 2 lines)."""
    if res.e26 is None:
        raise SelfCheckError("E26 was not read")
    out: list[dict[str, object]] = []
    for base in BASES:
        for spec in OURS_ABL:
            rows = res.e26.read.rows[(spec.admin_row, base)]
            for r in rows.sort_values("deploy").to_dict("records"):
                d = int(r["deploy"])
                out.append({"set": E26_SET, "base": base, "row_no": spec.no, "row": spec.admin_row,
                            "variant": spec.variant, "group": spec.group, "deploy": d,
                            "country": res.e26.countries.get(d, ""), "cov": r["cov"], "is": r["is"],
                            "n_pairs": r["n_pairs"]})
    return pd.DataFrame(out, columns=E26_CSV_COLUMNS)


def e26_md(res: Results, command: str, stamp: str, csv_name: str, paths: Paths) -> str:
    """evidence/E26_eea_ablation.md: tables A and B, the checks, the inputs and the command."""
    if res.e26 is None:
        raise SelfCheckError("E26 was not read")
    rd = res.e26.read
    L = [f"# E26: the numbers of rows 2–5 of the ablation table on EEA 2024 (group `ours`, added after the confirmation) ({stamp})", "",
         ("Generated by `code/paper_tables_v46.py e26-report`; no number is copied by hand; reading and statistics are the same functions as for "
          "the ablation table `tab_ablation_conf*.tex` (`read_ours`: `e17_conf_report.load_group` + `frozen_records` → `e20_report.summarize`, "
          f"`paper_tables_v3._shares_of`). Design and reading in `{E26_DESIGN}`; this file lists numbers only, no interpretation."), "",
         ("Convention: coverage = mean deployment coverage (%, two decimals), t 95% interval; "
          "nominal = deployment mean ≥ 89% and upper end of the t 95% interval ≥ 90%; <85% / "
          "≥90% share = share of deployments with coverage below 85% / not below 90%; ratio = "
          "per-deployment paired interval-score ratio to GapCal (`gam_t_global_f01`, group "
          "e17fam, cloud `runs/e23_eea/eea2024`), geometric mean and t 95% interval (three "
          "decimals), ° in the table means the interval contains 1; unbounded pair share = "
          "mean over deployments of the share of unbounded (target, time) pairs; judged = "
          "unbounded share ≤ 5% and finite interval score (ratios of methods not judged are "
          "written -- in the table). Row 11 (GapCal-R) follows the convention of the table and "
          "takes section 5 of `e18_family_report` (the denominator of the ratio is the GapCal "
          "of the GapCal-R run itself)."), "",
         "## 1. Table A", ""]
    for base in BASES:
        L += e26_table_a(res, base)
    L += ["## 2. Table B", "", *e26_table_b(res),
          f"The per-deployment coverage, interval score and number of pairs (4 rows × 23 countries × 2 predictors) are in `{csv_name}` in the same directory.", "",
          "## 3. Self-checks (run before the tables are written; if any fails, the script ends with exit code 3 and writes nothing)", ""]
    L += [f"- {x}" for x in res.e26.checks]
    L += [f"- Acceptance: `{res.e26.accept}` contains the line `{E26_PASS}` (otherwise the output of E26 is not read).",
          (f"- `{rd.source}`: {len(rd.deploys)} deployments ({min(rd.deploys)}–{max(rd.deploys)}), failures.csv empty, the data sha256 recorded in "
           "config.json of each block equals the frozen value of EEA 2024 in `evidence/E23_frozen.json`, the deployments are the same as those of GapCal."), "",
          "## 4. Inputs and generating command", "",
          f"- E26 output: `{rd.source}` (`code/e12_ours.py run`, local machine, added after the confirmation)",
          (f"- Other rows of EEA 2024 and GapCal: `{cr.rel(paths.e23_runs / E26_SET)}` (cheap, heavy, e17fam), "
           f"GapCal-R: `{cr.rel(paths.e23_family / E26_SET)}`; frozen file `{cr.rel(paths.frozen23)}`"),
          (f"- Reference of self-check 1: `{cr.rel(paths.conf_runs / 'y2024' / 'ours')}` and "
           f"`{cr.rel(paths.tables / E26_TABLES['krg'])}`, `{cr.rel(paths.tables / E26_TABLES['lr'])}`"),
          "", "```", (f".venv/bin/python -I {command}"), "```", ""]
    return "\n".join(L)


def e26_report(paths: Paths, out_md: Path, out_csv: Path, command: str, b: int = e20r.B_DEFAULT) -> int:
    """Compute and check as build does, then write the E26 evidence files (nothing else).

    Returns:
        0 when written.

    Raises:
        SelfCheckError: A check failed or the E26 outputs were not read (nothing written).
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    res = compute(paths, b)
    if res.e26 is None:
        raise SelfCheckError(f"{cr.rel(paths.e26_dir)} is absent: no E26 numbers")
    run_checks(res, paths)
    render_all(res, stamp, command)  # the compact table's check
    frame = e26_frame(res)
    md = e26_md(res, command, stamp, out_csv.name, paths)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False, float_format=CELLS_FMT)
    out_md.write_text(md, encoding="utf-8")
    logger.info("wrote %s, %s", out_md, out_csv)
    return 0


# ----------------------------------------------------------------------------- build and main


def forbidden_inputs(paths: Paths) -> list[str]:
    """Inputs under a directory whose name starts with an underscore, or runs/e24_eea_lag."""
    bad = []
    for name, p in paths.__dict__.items():
        if not p.resolve().is_relative_to(ROOT):
            continue  # outside the project (test inputs): no project directory to avoid
        parts = p.resolve().relative_to(ROOT).parts
        if any(x.startswith("_") for x in parts) or "e24_eea_lag" in parts:
            bad.append(f"--{name.replace('_', '-')} {p}")
    return bad


def render_all(res: Results, stamp: str, command: str) -> dict[str, str]:
    """The seven tables as text (the compact table 2 checked against tab_ablation_conf.tex).

    Raises:
        SelfCheckError: A number cell of the compact table differs from tab_ablation_conf.tex.
    """
    out: dict[str, str] = {}
    for name, base in (("tab_confirm.tex", "krg"), ("tab_confirm_lr.tex", "lr")):
        out[name] = "\n".join([*confirm_head(res, base, stamp, command), *render_confirm(res, base)]) + "\n"
    for name, base in (("tab_ablation_conf.tex", "krg"), ("tab_ablation_conf_lr.tex", "lr")):
        out[name] = "\n".join([*ablation_head(res, base, stamp, command), *render_ablation_conf(res, base)]) + "\n"
    compact = "\n".join([*compact_head(res, stamp, command), *render_ablation_compact(res)]) + "\n"
    n, bad = check_compact(compact, out["tab_ablation_conf.tex"])
    if bad or n == 0:
        raise SelfCheckError(f"{COMPACT_NAME} against tab_ablation_conf.tex: {len(bad)} mismatches of {n} cells "
                             f"(first: {bad[0] if bad else 'nothing compared'})")
    logger.info("%s: %d number cells equal to tab_ablation_conf.tex string by string", COMPACT_NAME, n)
    out[COMPACT_NAME] = compact
    out["tab_eea_rolling.tex"] = "\n".join(with_krig_rolling(res, render_rolling(
        res.analyses[ROLLING_TABLE_SET], rolling_head(res, stamp, command)))) + "\n"
    if res.krig is None:
        raise SelfCheckError("the E25 numbers (code/e25_report.py) were not computed")
    out["tab_krigvar.tex"] = "\n".join([*krigvar_head(stamp, command), *render_krigvar(res.krig)]) + "\n"
    return out


def build(paths: Paths, out_dir: Path, command: str, b: int = e20r.B_DEFAULT) -> int:
    """Compute, check, then write the seven tables, cells_v46.csv, numbers_v46.md and numbers_v46c.md.

    Returns:
        0 when written.

    Raises:
        SelfCheckError: A check failed (nothing written).
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    res = compute(paths, b)
    rep = run_checks(res, paths)
    texts = render_all(res, stamp, command)
    frame = cells_frame(res)
    md = numbers_md(res, rep, command, stamp)
    md_c = numbers_krig_md(res, command, stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    frame.to_csv(out_dir / "cells_v46.csv", index=False, float_format=CELLS_FMT)
    (out_dir / "numbers_v46.md").write_text(md, encoding="utf-8")
    (out_dir / "numbers_v46c.md").write_text(md_c, encoding="utf-8")
    logger.info("wrote %s", ", ".join(str(out_dir / n) for n in OUTPUTS))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 2 bad options or a forbidden input; 3 a check failed (nothing written).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="the seven tables, cells_v46.csv, numbers_v46c.md and numbers_v46.md")
    q = sub.add_parser("e26-report", help="evidence/E26_eea_ablation.md and .csv (rows 2-5 of table 2 on EEA 2024)")
    d = Paths()
    for sp in (p, q):
        for name, val in d.__dict__.items():
            sp.add_argument(f"--{name.replace('_', '-')}", type=Path, default=val)
        sp.add_argument("--b", type=int, default=e20r.B_DEFAULT, help="bootstrap resamples of e20_report.analyse")
    p.add_argument("--out-dir", type=Path, required=True)
    q.add_argument("--out-md", type=Path, default=Path("evidence/E26_eea_ablation.md"))
    q.add_argument("--out-csv", type=Path, default=Path("evidence/E26_eea_ablation.csv"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/paper_tables_v46.py", *(argv if argv is not None else sys.argv[1:])])
    paths = Paths(**{k: getattr(args, k) for k in d.__dict__}).resolved()
    bad = forbidden_inputs(paths)
    if bad:
        logger.error("forbidden inputs (underscore directories, runs/e24_eea_lag): %s", "; ".join(bad))
        return 2
    if args.cmd == "e26-report":
        out_md, out_csv = (x if x.is_absolute() else ROOT / x for x in (args.out_md, args.out_csv))
        try:
            return e26_report(paths, out_md, out_csv, command, args.b)
        except SelfCheckError as exc:
            logger.error("check failed, nothing written: %s", exc)
            return 3
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if out_dir.resolve() == (ROOT / "evidence").resolve():
        logger.error("--out-dir may not be evidence/")
        return 2
    try:
        return build(paths, out_dir, command, args.b)
    except SelfCheckError as exc:
        logger.error("check failed, nothing written: %s", exc)
        return 3


if __name__ == "__main__":
    sys.exit(main())
