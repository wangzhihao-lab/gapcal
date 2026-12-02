"""E23 external confirmation on the EEA network: freeze the ten predictions before the run, then read the run.

plan/E23_design.md sections 1-3 (data, what is run, the predictions E1-E10 and their criteria, written before the run).
Nothing is run; this script hashes files and reads stored outputs. Every computation is imported from the code that
produced the paper's numbers (nothing is re-implemented):
* per-deployment rows, coverage statistics, nominal rule, paired interval-score ratio: code/e17_conf_report.py
  (load_year, load_group, rows_of, stats, ratio, pred_vs_actual; frozen file of E17, imported, not changed);
* table rows, unbounded-interval rule, shares of deployments >= 90%: code/paper_tables_v3.py (ADMIN_ROWS, rule_stats,
  _shares_of) through code/e20_report.py (ROWS, lines_of, summarize, line_rows, analyse, check_tag);
* coverage of all readings pooled and its paired deployment bootstrap: code/e19_weighted_coverage.py;
* the per-region rule GapCal-R (fam_pac_t): outputs of code/e18_family.py run (compare_refs for the reference rows);
* E5, the opponents and "significantly narrower": code/e17_tally.py (wide_table, attach_rule, check, split_methods,
  best_opponent_table, _sig) on the lines of e17_conf_report.comparison with the unbounded-interval rule of
  paper_tables_v3.conf_cells (rule_stats).

Layout of the outputs (cloud/RUNBOOK and the job lists are written elsewhere):
  frozen rule  <runs-root>/<eea2024|eea2025>/<e17fam|heavy|cheap>/<block>/
  rule R       <runs-root>/R_b2 .. R_b6/eea2024/<group>/<block>/       (2024 only, E9, report only)
  GapCal-R     <family-root>/<eea2024|eea2025>/<block>/                 (code/e18_family.py run, local)

``freeze`` (before the machine is started): writes one JSON file (refuses to overwrite) with the ten predictions
(text of plan/E23_design.md section 3 and machine-readable criteria), the reading, the metrics, per year the data
(npz and meta.json sha256), splits, admin_units.csv, the E8 prediction file and the country codes, and the sha256 of
the manifest splits/e23_eea_SHA256SUMS.txt (every entry verified), the E8 prediction files (csv, md, sha256), the
design, the pre-registration document evidence/E23_preregistration.md and the code files. It checks that the seven
code files of evidence/E17_frozen.json are unchanged. Modules the report only imports are recorded too, checked as
warnings. Beside the sha256 of the bytes it stores, for every code
file, the digest of its statements (code/code_digest.py: unchanged when only docstrings, comments or layout change),
and beside the wording of the predictions and of the reading the English rendering written before the freeze
(E_TEXT_EN, READING_EN; in this repository the wording itself, E_TEMPLATES and READING, is a translation made for
publication).

``report`` (after the run is pulled and GapCal-R computed locally):
1. Verification (exit 2, nothing written): every sha256 the frozen file records (data, manifests and their entries,
   predictions, design, code) is unchanged; every block's config.json records the frozen data sha256 of its year;
   every output file is newer than the freeze.
2. Completeness (exit 1, nothing written, unless --allow-incomplete): per year the 23 deployments of admin_units.csv in
   every group, every table row and the variants E1-E10 need on every deployment, the target counts, no failures.csv
   row, an E8 prediction for every country and base, GapCal-R on every deployment with its reference rows equal to
   the e17fam outputs, and (2024) the five rule-R blocks with their time checks. --allow-incomplete marks the
   outputs and refuses to write under evidence/ or paper/.
3. E1-E10 judged as frozen; the comparison table (rows of tab_admin.tex without the ours group), the per-country
   coverages, the completeness lines. Outputs: <out-dir>/E23_conf_report.{md,csv,sha256},
   <tables-dir>/tab_eea.tex and tab_eea_predictions.tex.

Test-only options (smoke tests on stand-in outputs; marked; not under evidence/ or paper/): freeze --test-only
--test-data-dir YEAR=DIR --test-created ISO_TIME --out PATH.

Run (from the project root):
    .venv/bin/python -I code/e23_conf_report.py freeze
    .venv/bin/python -I code/e23_conf_report.py report --frozen evidence/E23_frozen.json \
    --runs-root runs/e23_eea --family-root runs/e23_eea_family --out-dir evidence --tables-dir paper/tables/v3


"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import code_digest as cdg
import e17_conf_report as cr
import e17_tally as tally
import e18_family as e18
import e19_weighted_coverage as e19
import e20_report as e20r
import paper_tables as pt
import paper_tables_v3 as v3

__all__ = ["E_KEYS", "E_TEMPLATES", "E_TEXT_EN", "GAPCAL", "READING", "READING_EN", "EeaYear", "build_frozen",
           "completeness", "criteria", "judge", "main", "run_freeze", "run_report", "verify_files"]

logger = logging.getLogger(__name__)

er, vo = cr.er, cr.vo
NAN = float("nan")
TOL = 1e-12
SCHEMA = "e23_frozen/1"
DATASET = cr.DATASET  # aqs_pm25: the EEA data keep the AQS dataset name (plan/E23_design.md section 1)
BASES: tuple[str, ...] = cr.BASES
KRG = cr.KRG
ADMIN = "admin"
YEARS: tuple[str, ...] = ("eea2024", "eea2025")  # primary, repeat
YEAR_LABEL = {"eea2024": "EEA 2024", "eea2025": "EEA 2025"}
GROUPS: tuple[str, ...] = ("e17fam", "heavy", "cheap")
R_YEARS: tuple[str, ...] = ("eea2024",)
R_TAGS: tuple[str, ...] = tuple(e20r.tag_of("R", b) for b in e20r.R_BLOCKS_DEFAULT)  # R_b2 .. R_b6
RUNS_ROOT = Path("runs/e23_eea")
FAMILY_ROOT = Path("runs/e23_eea_family")
FAMILY = "family"  # source name of the GapCal-R outputs (code/e18_family.py)
GAPCAL_R = "fam_pac_t"
GAPCAL = cr.MStar("fam", "gam_t_global_f01", "gam_t_global", "ours")  # = v3.MSTAR; no synthetic gaps in E23
SCP_B = cr.SCP_B  # loo_global_sc
HCP = cr.HCP  # hcp_jk
SW = cr.SW  # sw_snap_global
ROWS: tuple[v3.AdminRow, ...] = e20r.ROWS  # tab_admin.tex rows with in_table, without the ours group
ROW = {r.key: r for r in ROWS}
NEED_E17FAM = {(GAPCAL.variant,), (SCP_B,), (HCP,)}
NEED_HEAVY = {(SW, "abs", cr.SNAP)}
NOMINAL_MEAN, NOMINAL_UPPER = cr.e10.NOMINAL_MEAN, cr.e10.NOMINAL_UPPER
POOLED_MIN = 0.89
SHARE_LEVEL = 0.90
SHARE_MIN = 0.80
RHO_MIN = 0.6
B_BOOT = e19.B_DEFAULT
MANIFEST = "splits/e23_eea_SHA256SUMS.txt"
DESIGN = "plan/E23_design.md"
PREREG = "evidence/E23_preregistration.md"  # the statement of the design
E17_FROZEN = "evidence/E17_frozen.json"
PRED_STEM = "evidence/E23_predictions_{y}"  # y = eea2024 / eea2025
CODE_FILES: tuple[str, ...] = (*cr.CODE_FILES, "code/e17_fampool.py", "code/e20_timeorder.py", "code/e18_family.py",
                               "code/e19_weighted_coverage.py", "code/e23_conf_report.py", "code/e23_conf_predict.py",
                               "code/prepare_e23_eea.py", "code/e17_tally.py", "code/e11_vs_opponents.py",
                               "code/e13_admin_report.py")
IMPORT_FILES: tuple[str, ...] = ("code/e20_report.py", "code/paper_tables_v3.py", "code/paper_tables.py",
                                 "code/e12_report.py", "code/uk_e7_report.py", "code/e10_local.py",
                                 "code/e12_deficit_index.py", "code/e17_conf_predict.py", "code/e13_admin_predict.py",
                                 "code/code_digest.py")
INCOMPLETE_BANNER = "**INCOMPLETE, not a conclusion**"
TEST_BANNER = "**Uses test-only parameters or a test frozen file, not a conclusion**"
STATUSES = ("holds", "fails", "undetermined", "report only")


def year_label(y: str) -> str:
    """EEA 2024, EEA 2025 (the label itself for a test year)."""
    return YEAR_LABEL.get(y, y)


def _rel(p: Path | str) -> str:
    return cr.rel(p)


def under(p: Path, top: str) -> bool:
    """The path lies under the project's top-level directory top (evidence, paper)."""
    q = p if p.is_absolute() else Path.cwd() / p
    return q.resolve().is_relative_to((ROOT / top).resolve())


# ----------------------------------------------------------------------------- the predictions, written in advance

# plan/E23_design.md section 3, table "prediction" and "criterion and notes" columns, word for word.
E_TEMPLATES: dict[str, str] = {
    "E1": "E1 (main): GapCal reaches the nominal level on EEA 2024 leave-one-country-out. Criterion and notes: both KRG and LR must reach it; criterion as P1.",
    "E2": "E2: as above, EEA 2025. Criterion and notes: replication; criterion as P2.",
    "E3": ("E3: Split CP does not reach the nominal level in either year. Criterion and "
           "notes: not reached in any year with any predictor; criterion as the first half of "
           "P5, with the same variant `loo_global_sc` (taken from the outputs of group "
           "`e17fam`, identical value by value to those of group `ours`); the `cheap` group's "
           "`scp_b` (the row in the paper tables) is reported as well."),
    "E4": ("E4: the coverage of GapCal pooled over all readings is not "
           "below 89% in either year. Criterion and notes: KRG; turns "
           "the statistic added post hoc on AQS into a prior test; "
           "algorithm as in `code/e19_weighted_coverage.py`."),
    "E5": ("E5: no competitor configuration both reaches the nominal level and is "
           "significantly narrower than GapCal. Criterion and notes: two years × "
           "two predictors, 4 cells; it must hold in every cell. Competitors and "
           "'significantly narrower' are defined as in `code/e17_tally.py`: every "
           "method and score of groups `cheap` and `heavy` that is not one of our "
           "own contrasts, plus the `e17fam` group's `hcp_jk`; if a competitor "
           "reaches the nominal level in a cell, has a share of unbounded intervals "
           "not above 5%, and the upper end of the 95% interval of the "
           "deployment-paired interval-score ratio 'competitor ÷ GapCal' is below "
           "1, this prediction fails in that cell. This is the prior test, on a new "
           "network, of the sentence of the abstract 'no competitor configuration "
           "reaches the nominal level with a significantly lower interval score'."),
    "E6": ("E6 (report only): direct comparison of SW and GapCal. Criterion "
           "and notes: coverage of SW averaged over countries and whether it "
           "reaches the nominal level; paired ratio 'SW ÷ GapCal' and its "
           "interval (convention of P6, KRG); coverage of SW pooled over all "
           "readings and its paired difference from GapCal. Not confident "
           "enough to make a prediction."),
    "E7": ("E7: per-region rule GapCal-R: countries with coverage not below 90% are "
           "at least 80%, and more than with GapCal. Criterion and notes: KRG, every "
           "year; GapCal-R is a variant added after the confirmation (`fam_pac_t`, δ "
           "= 0.1); this is its first prior test."),
    "E8": ("E8: the density deficit orders the Split CP coverage of the "
           "countries: the rank correlation of predicted and actual "
           "values is not below 0.6. Criterion and notes: every year, "
           "every predictor; the prediction uses the line fitted in "
           "2023 and the geometry of the new network, computed and "
           "stored before the machine is started; the difference of the "
           "means is report only, not judged (the line was fitted on "
           "the US networks)."),
    "E9": "E9 (report only): coverage of the methods under rule R (calibration rolled by segment). Criterion and notes: at the freeze there were no E20 results yet, so no prediction.",
    "E10": ("E10: the interval score of HCP-R is higher than that of GapCal. "
            "Criterion and notes: criterion as P9: lower end of the 95% interval of "
            "the paired ratio 'HCP-R ÷ GapCal' above 1 (KRG), every year."),
}
E_KEYS: tuple[str, ...] = tuple(E_TEMPLATES)
READING: tuple[str, ...] = (  # plan/E23_design.md sections 3 and 4
    "Convention of the criteria as in the paper: reaches the nominal level = mean deployment coverage ≥ 89% and upper end of the t-distribution 95% interval ≥ 90%; interval scores are compared only with a share of unbounded intervals ≤ 5%; unbounded intervals count as covering.",
    "'External confirmation passed' = E1 holds. Whether E2–E10 hold is reported as it is, and every one goes into the table of the paper whether it holds or not. In no case may the variant, the lower limit or the criterion be changed after the results have been seen.",
    "The freeze need not wait for E20: E9 is report only, not judged.",
    "Not passed: written as it is into the same place of the main text; how to handle it is for the authors to decide (the variant, the lower limit or the criterion may not be changed after the results have been seen).",
)
VERDICT = {"holds": "external confirmation passed", "fails": "external confirmation failed", "undetermined": "external confirmation undetermined"}

# English renderings of E_TEMPLATES and READING, written before the freeze and stored beside the original wording
# (in this repository E_TEMPLATES and READING are themselves translations made for publication).
# The machine-readable criteria (criteria()) are what the report applies.
E_TEXT_EN: dict[str, str] = {
    "E1": ("E1 (primary): GapCal reaches the nominal level with the countries of EEA 2024 held out. Criterion and "
           "notes: the kriging (KRG) and the linear (LR) predictor must both reach it; same criterion as P1."),
    "E2": "E2: the same on EEA 2025. Criterion and notes: replication; same criterion as P2.",
    "E3": ("E3: Split CP does not reach the nominal level in either year. Criterion and notes: not reached in every "
           "year and for every predictor; same criterion as the first half of P5, with the same variant "
           "`loo_global_sc` (taken from the outputs of the `e17fam` group, equal value by value to that of the `ours` "
           "group); `scp_b` of the `cheap` group (the row of the paper's tables) is reported as well."),
    "E4": ("E4: the coverage of GapCal over all readings pooled is at least 89% in both years. Criterion and notes: "
           "KRG; turns a statistic that was added after the confirmation on AQS into a test fixed in advance; "
           "computed as in `code/e19_weighted_coverage.py`."),
    "E5": ("E5: no opponent configuration both reaches the nominal level and is significantly narrower than GapCal. "
           "Criterion and notes: two years x two predictors, 4 cells, and it must hold in every cell. The opponents "
           "and 'significantly narrower' are defined as in `code/e17_tally.py`: every method and score of the `cheap` "
           "and `heavy` groups that is not one of our own controls, plus `hcp_jk` of `e17fam`; the prediction fails "
           "in a cell when an opponent reaches the nominal level there, has at most 5% unbounded intervals, and the "
           "upper end of the 95% interval of the paired per-deployment interval-score ratio 'opponent / GapCal' is "
           "below 1. This is the test fixed in advance, on a new network, of the abstract's sentence that no "
           "opponent configuration is nominal with a significantly lower interval score."),
    "E6": ("E6 (reported only): SW against GapCal. Criterion and notes: the coverage of SW averaged over countries "
           "and whether it reaches the nominal level; the paired ratio 'SW / GapCal' with its interval (as in P6, "
           "KRG); the coverage of SW over all readings pooled and its paired difference from GapCal. Not confident "
           "enough for a prediction."),
    "E7": ("E7: the per-region rule GapCal-R: at least 80% of the countries have a coverage of at least 90%, and "
           "more countries than under GapCal. Criterion and notes: KRG, each year; GapCal-R is a variant added after "
           "the confirmation (`fam_pac_t`, delta = 0.1), and this is the first test of it fixed in advance."),
    "E8": ("E8: the density deficit ranks the countries by the coverage of Split CP: the rank correlation between "
           "the predicted and the actual values is at least 0.6. Criterion and notes: each year and each predictor; "
           "the predictions use the line fitted on the 2023 data and the geometry of the new network, and are "
           "computed and stored before the run; the difference of the means is reported and not judged (the line "
           "was fitted on the network of the United States)."),
    "E9": ("E9 (reported only): the coverage of every method under rule R (calibration rolled forward block by "
           "block). Criterion and notes: the results of E20 did not exist at the freeze; no prediction."),
    "E10": ("E10: the interval score of HCP-R is above that of GapCal. Criterion and notes: same criterion as P9: the "
            "lower end of the 95% interval of the paired ratio 'HCP-R / GapCal' is above 1 (KRG), each year."),
}
READING_EN: tuple[str, ...] = (
    ("Criteria as in the paper: nominal level = deployment-mean coverage >= 89% and upper end of the t 95% interval "
     ">= 90%; interval scores are compared only when at most 5% of the intervals are unbounded; unbounded intervals "
     "count as covering."),
    ("'External confirmation passed' = E1 holds. E2-E10 are reported as they come out, and every one of them enters "
     "the paper's table whether it holds or not. Under no circumstances are the variant, the floor or the criteria "
     "changed after the results are seen."),
    "The freeze does not wait for E20: E9 is reported and not judged.",
    ("If it does not pass: written as it is at the same place of the paper, and the corresponding author decides "
     "what to do (no change of variant, floor or criteria after the results are seen)."),
)
LANGUAGE_NOTE = ("text and reading are the original wording, translated into English for publication; text_en and "
                 "reading_en are the English renderings written before the freeze; the report applies the "
                 "machine-readable criteria")


def _line(row: v3.AdminRow) -> dict[str, str]:
    return {"row": row.key, "group": row.group, "method": row.method, "score": row.score, "predictor": row.pred}


def criteria(years: Sequence[str] = YEARS, r_years: Sequence[str] = R_YEARS) -> dict[str, dict[str, Any]]:
    """The machine-readable criteria of E1-E10 (what the report computes), years filled in.

    Args:
        years: Primary year, then the repeat year.
        r_years: Years run under rule R (E9).

    Returns:
        Criterion per prediction.
    """
    y1, y2 = years[0], years[1]
    ys, bs = list(years), list(BASES)
    gap, sw, hcp, scpb = _line(ROW["gapcal"]), _line(ROW["sw"]), _line(ROW["hcp"]), _line(ROW["scp_b"])
    unb = (f"interval scores are compared only when both lines are judged by paper_tables_v3.rule_stats (finite "
           f"coverage, finite mean interval score, deployment mean of the share of unbounded pairs <= "
           f"{vo.INF_SHARE_MAX:g}); otherwise the year's ratio part is undecidable (undetermined)")
    nom = (f"e11_dev._nominal through e17_conf_report.stats: at least 2 deployments, deployment mean >= {NOMINAL_MEAN} "
           f"and t 95% upper >= {NOMINAL_UPPER} (1e-12 slack)")
    return {
        "E1": {"kind": "nominal", "same_as": "P1", "line": gap, "cells": [[y1, b] for b in bs],
               "rule": f"GapCal nominal on the {y1} leave-one-country-out cells, KRG and LR; {nom}"},
        "E2": {"kind": "nominal", "same_as": "P2", "line": gap, "cells": [[y2, b] for b in bs],
               "rule": f"GapCal nominal on the {y2} leave-one-country-out cells, KRG and LR; {nom}"},
        "E3": {"kind": "not_nominal", "same_as": "P5 (first half)",
               "line": {"row": "loo_global_sc", "group": "e17fam", "method": SCP_B, "score": "abs", "predictor": "base"},
               "cells": [[y, b] for y in ys for b in bs], "report_also": scpb,
               "rule": f"loo_global_sc of the e17fam group not nominal in every year x base ({nom}); scp_b of the "
                       "cheap group reported, not judged"},
        "E4": {"kind": "pooled_min", "line": gap, "base": KRG, "years": ys, "min": POOLED_MIN, "slack": TOL,
               "algorithm": ("e19_weighted_coverage.read_group / per_deploy / analyse: cov_pooled = sum n cov / sum n "
                             "over the (location, test time) pairs of all deployments; paired deployment bootstrap "
                             f"(B = {B_BOOT}, seed zlib.crc32('<year label>|<base>') % 2**32, year label EEA 2024 / "
                             "EEA 2025) for the 95% percentile interval, reported"),
               "rule": f"GapCal cov_pooled (KRG) >= {POOLED_MIN} (1e-12 slack) in every year"},
        "E5": {"kind": "no_sharper_opponent", "ref": gap, "cells": [[y, b] for y in ys for b in bs],
               "opponents": {"sources": list(tally.OPP_SOURCES), "own_prefixes": list(tally.OWN_PREFIXES),
                             "own_suffixes": list(tally.OWN_SUFFIXES), "extra": list(tally.EXTRA_OPP)},
               "inf_share_max": vo.INF_SHARE_MAX,
               "rule": ("per year x base cell (4 cells): the lines of e17_conf_report.comparison on the frozen-rule "
                        "outputs, every output line whose base is the cell's base (a line with its own predictor, the "
                        "SW family's gp kriging centre, is in both cells; a line that exists only under LR, such as "
                        "LSCP-QR, is in the LR cell only), pivoted by e17_tally.wide_table; inf_share and judged of "
                        "paper_tables_v3.conf_cells (rule_stats) joined by e17_tally.attach_rule; opponents = "
                        "e17_tally.split_methods: every method/score of the cheap and heavy groups that is not one of "
                        "our own controls (method starting with ours_ or fx_, or ending with _jxsub), plus e17fam "
                        "hcp_jk; ratio = paired per-deployment interval-score ratio opponent / GapCal (gam_t_global_f01 "
                        "of the e17fam group, same base), geometric mean and t 95% interval, the cheap and heavy "
                        "deployments whose target sets differ from GapCal's left out. Class of an opponent in a cell: "
                        f"not nominal ({nom}); nominal but not judged (deployment mean of the unbounded-pair share > "
                        f"{vo.INF_SHARE_MAX:g} or no finite interval score; not compared); nominal and judged: "
                        "significantly narrower = ratio_hi < 1, significantly wider = ratio_lo > 1, indistinguishable "
                        "otherwise, no ratio when the ratio is missing (e17_tally._sig). A cell fails when one opponent "
                        "is nominal, judged and significantly narrower; it is undecidable when GapCal has no line "
                        "there, there is no opponent line, or (no opponent narrower) a nominal and judged opponent has "
                        "no ratio or an opponent has fewer than 2 deployments with a coverage (nominal undefined); "
                        "otherwise it holds. Every cell must hold. GapCal's own unbounded share is reported, "
                        "not a condition; the strongest opponent of a cell (e17_tally.best_opponent_table: the nominal "
                        "and judged opponent with the smallest ratio) is reported")},
        "E6": {"kind": "report_sw", "same_as": "P6 (reported)", "sw": sw, "ref": gap, "bases": bs,
               "ratio_base": KRG, "years": ys,
               "rule": (f"report only: SW (heavy sw_snap_global, own kriging centre gp, the same rows under both "
                        f"bases) per-country mean coverage, t 95% interval and nominal flag ({nom}), both bases; paired "
                        "per-deployment interval-score ratio SW / GapCal (KRG) as P6, e13_admin_report.geo_interval "
                        "of e11_vs_opponents.paired_ratio (geometric mean, t 95% interval of the logs), deployments "
                        "whose target sets differ left out, with the unbounded-interval flags of both lines "
                        "(paper_tables_v3.rule_stats); SW cov_pooled and cov_pooled - GapCal cov_pooled (percentage "
                        "points) with the paired deployment bootstrap 95% interval, e19_weighted_coverage.analyse, "
                        "both bases")},
        "E7": {"kind": "per_region", "rule_line": {"source": FAMILY, "variant": GAPCAL_R, "delta": e18.DELTA},
               "ref": gap, "base": KRG, "years": ys, "level": SHARE_LEVEL, "slack": TOL, "min_share": SHARE_MIN,
               "rule": (f"KRG, every year: share of countries whose pooled coverage of GapCal-R ({GAPCAL_R}, "
                        f"code/e18_family.py) is >= {SHARE_LEVEL} (1e-12 slack, as paper_tables_v3 share_ge90) is >= "
                        f"{SHARE_MIN} (1e-12 slack) and strictly larger than the same share of GapCal "
                        "(gam_t_global_f01 of the e17fam outputs); GapCal-R's reference rows must equal the e17fam "
                        "outputs (e18_family.compare_refs)")},
        "E8": {"kind": "rank", "prediction_column": cr.P8_COLUMN, "version": cr.P8_VERSION,
               "actual": {"group": "e17fam", "variant": SCP_B}, "years": ys, "bases": bs, "rho_min": RHO_MIN,
               "rule": (f"per year x base over the countries with both numbers: Spearman rho (e12_deficit_index."
                        f"spearman) of the predicted {cr.P8_COLUMN} (evidence/E23_predictions_<year>.csv) and the "
                        f"actual loo_global_sc coverage (e17fam) >= {RHO_MIN} (1e-12 slack); mean predicted - mean "
                        "actual reported, not judged")},
        "E9": {"kind": "report_rule_r", "years": list(r_years), "tags": list(R_TAGS),
               "rule": ("report only: per deployment the test pairs of the five rule-R blocks pooled "
                        "(e20_report.pool_blocks) on the deployments that have all five for every row, then "
                        "e20_report.summarize per row x base; paired difference R - frozen draw of the per-deployment "
                        "coverage (t 95% interval); time checks e20_report.check_tag")},
        "E10": {"kind": "hcp", "same_as": "P9", "hcp": hcp, "ratio_base": KRG, "years": ys, "unbounded": unb,
                "rule": ("paired per-deployment interval-score ratio hcp_jk / GapCal (KRG; both from the e17fam "
                         "outputs, paired by deployment, none left out; e13_admin_report.geo_interval of "
                         "e11_vs_opponents.paired_ratio), lower end > 1 (strict) in every year; hcp_jk coverage "
                         f"reported for both bases, not judged; {unb}")},
    }


# ----------------------------------------------------------------------------- freeze


def _entry(p: Path | str) -> dict[str, str]:
    q = cr.resolve(str(p)) if not Path(p).is_absolute() else Path(p)
    return {"path": _rel(q), "sha256": cr.sha256_file(q)}


def e17_code_problems(path: Path = ROOT / E17_FROZEN) -> list[str]:
    """The code files recorded in evidence/E17_frozen.json whose sha256 changed (empty: all seven unchanged)."""
    if not path.is_file():
        return [f"{_rel(path)} does not exist"]
    bad = []
    for e in json.loads(path.read_text(encoding="utf-8"))["files"]["code"]:
        p = cr.resolve(e["path"])
        now = cr.sha256_file(p) if p.is_file() else "(missing)"
        if now != e["sha256"]:
            bad.append(f"{e['path']}: sha256 {now[:12]} != {e['sha256'][:12]} recorded in {_rel(path)}")
    return bad


def prediction_files(year: str) -> tuple[Path, Path, Path]:
    """(csv, md, sha256) of the E8 prediction of a year."""
    stem = ROOT / PRED_STEM.format(y=year)
    return stem.with_suffix(".csv"), stem.with_suffix(".md"), stem.with_suffix(".sha256")


def sha_file_problems(sha_file: Path) -> list[str]:
    """Lines of a '<sha256>  <path>' file whose file is missing or differs."""
    if not sha_file.is_file():
        return [f"{_rel(sha_file)} does not exist"]
    try:
        return [f"{_rel(sha_file)}: {b}" for b in cr.manifest_problems(sha_file)]
    except ValueError as exc:
        return [str(exc)]


def year_entry(y: str, role: str, data_dir: Path, entries: dict[str, str], test: bool) -> tuple[dict[str, Any], list[str]]:
    """The frozen entry of one year and the problems found (empty: consistent).

    Args:
        y: eea2024 or eea2025.
        role: primary or repeat.
        data_dir: Data directory whose clean/aqs_pm25.npz the runs must record (data_e23/<y>; test: a fake copy).
        entries: Manifest path -> sha256.
        test: Test-only freeze (the data directory may be a fake-readings copy).

    Returns:
        (entry, problems).
    """
    errs: list[str] = []
    npz = data_dir / "clean" / f"{DATASET}.npz"
    meta = ROOT / f"data_e23/{y}/clean/{DATASET}.meta.json"  # country codes; always the real meta.json (no readings)
    units = ROOT / f"splits/e23_{y}_admin/admin_units.csv"
    csv, md, sha = prediction_files(y)
    for p in (npz, meta, units, csv, md, sha):
        if not p.is_file():
            errs.append(f"{_rel(p)} does not exist")
    if errs:
        return {}, errs
    for p in (npz, meta, units):
        if entries.get(_rel(p)) != cr.sha256_file(p):
            errs.append(f"{_rel(p)}: sha256 {cr.sha256_file(p)[:12]} != manifest {str(entries.get(_rel(p)))[:12]}")
    errs += sha_file_problems(sha)
    u = cr.read_units(units)
    codes = {str(k): v for k, v in _country_codes(meta).items()}
    lack = sorted(set(u["unit_id"].astype(str)) - set(codes))
    if lack:
        errs.append(f"{_rel(meta)}: no country code for units {lack}")
    real_npz = f"data_e23/{y}/clean/{DATASET}.npz"
    if not test and _rel(npz) != real_npz:
        errs.append(f"data directory {_rel(data_dir)} is not data_e23/{y}")
    entry = {"year": y, "label": year_label(y), "role": role, "network": "EEA", "dataset": DATASET,
             "data_dir": _rel(data_dir), "data_key": _rel(npz), "data_sha256": cr.sha256_file(npz),
             "data_is_real": _rel(npz) == real_npz, "meta": _rel(meta), "meta_sha256": cr.sha256_file(meta),
             "units": _rel(units), "units_sha256": cr.sha256_file(units), "n_admin": len(u),
             "splits_admin": f"splits/e23_{y}_admin", "splits_fam": f"splits/e23_{y}_fam",
             "predictions": _rel(csv), "predictions_sha256": cr.sha256_file(csv), "synth": False,
             "rule_r": y in R_YEARS, "countries": {str(i): codes.get(str(i), str(i)) for i in u["unit_id"]}}
    return entry, errs


def _country_codes(meta_json: Path) -> dict[str, str]:
    meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
    return {str(num): str(code) for code, num in meta["rules"]["country_number"].items()}


def build_frozen(years: Sequence[dict[str, Any]], manifest: Path, created: datetime, command: str, test_only: bool,
                 design: Path = ROOT / DESIGN, prereg: Path = ROOT / PREREG) -> dict[str, Any]:
    """The content of the frozen file (every check already passed).

    Args:
        years: Year entries (year_entry), primary first.
        manifest: The split and data manifest (verified by the caller).
        created: Freeze time (timezone aware).
        command: Command line.
        test_only: Test-only freeze.
        design: The design file.
        prereg: The pre-registration document.

    Returns:
        A JSON-ready dict.
    """
    ys = [y["year"] for y in years]
    crit = criteria(ys, [y["year"] for y in years if y["rule_r"]])
    preds = [_entry(p) for y in ys for p in prediction_files(y)]
    data = [_entry(cr.resolve(y[k])) for y in years for k in ("data_key", "meta")]
    return {
        "schema": SCHEMA,
        "created": created.isoformat(timespec="seconds"),
        "created_epoch": created.timestamp(),
        "command": command,
        "test_only": test_only,
        "design": f"{DESIGN} sections 1, 1.1, 2 and 3 (predictions E1-E10); public statement: {PREREG}",
        "method": {"name": "GapCal", "group": GAPCAL.admin_group, "variant": GAPCAL.variant,
                   "per_region": {"name": "GapCal-R", "variant": GAPCAL_R, "source": "code/e18_family.py run"}},
        "groups": list(GROUPS),
        "layout": {"runs_root": str(RUNS_ROOT), "family_root": str(FAMILY_ROOT),
                   "frozen_rule": "<runs_root>/<year>/<group>/<block>/",
                   "rule_r": "<runs_root>/<R_b2..R_b6>/<year>/<group>/<block>/ (years with rule_r)",
                   "family": "<family_root>/<year>/<block>/ (code/e18_family.py run, splits/e23_<year>_fam)"},
        "r_tags": list(R_TAGS),
        "years": list(years),
        "files": {"data": data, "manifests": [_entry(manifest)], "predictions": preds,
                  "design": [_entry(design)], "preregistration": [_entry(prereg)],
                  "code": [_entry(ROOT / c) for c in CODE_FILES], "e17_frozen": [_entry(ROOT / E17_FROZEN)]},
        "imports": [_entry(ROOT / c) for c in IMPORT_FILES if (ROOT / c).is_file()],
        "imports_note": "modules the report imports; a changed sha256 is listed as a warning, not refused",
        "code_ast": cdg.block([ROOT / c for c in (*CODE_FILES, *IMPORT_FILES) if (ROOT / c).is_file()], rel=_rel),
        "code_ast_note": ("digest of the statements of each code file, unchanged when only docstrings, comments or "
                          "layout change (code/code_digest.py); lets a published copy whose usage lines were "
                          "rewritten be checked against this record; the report itself checks the sha256 of the bytes"),
        "e17_code_check": "the seven code files of evidence/E17_frozen.json had their recorded sha256 at the freeze",
        "metrics": {"alpha": cr.ALPHA, "nominal_mean": NOMINAL_MEAN, "nominal_upper": NOMINAL_UPPER,
                    "nominal_rule": "e11_dev._nominal: n >= 2, mean >= 0.89 and t 95% upper >= 0.90 (1e-12 slack)",
                    "inf_share_max": vo.INF_SHARE_MAX,
                    "unbounded_rule": ("paper_tables_v3.rule_stats judged: finite coverage, finite mean interval "
                                       "score, deployment mean of the unbounded-pair share <= 5%; unbounded pairs "
                                       "count as covered"),
                    "ratio": "e13_admin_report.geo_interval of e11_vs_opponents.paired_ratio (interval score)",
                    "low_deploy": cr.LOW, "share_level": SHARE_LEVEL, "pooled": "e19_weighted_coverage.analyse",
                    "bootstrap_b": B_BOOT, "dataset": DATASET, "admin_split": "scheme cluster, deployment >= 1000"},
        "predictions_text": {k: {"text": E_TEMPLATES[k], "text_en": E_TEXT_EN[k], "criterion": crit[k]}
                             for k in E_KEYS},
        "reading": list(READING),
        "reading_en": list(READING_EN),
        "language_note": LANGUAGE_NOTE,
    }


def run_freeze(args: argparse.Namespace, command: str) -> int:
    """freeze subcommand.

    Returns:
        0 written; 2 refused (exists, inconsistent, a sha256 that does not match).
    """
    if (args.test_data_dir or args.test_created) and not args.test_only:
        logger.error("--test-data-dir / --test-created need --test-only")
        return 2
    if args.test_only and (under(args.out, "evidence") or under(args.out, "paper")):
        logger.error("a test-only frozen file may not be written under evidence/ or paper/")
        return 2
    if args.out.exists():
        logger.error("%s exists; a frozen file is never overwritten", args.out)
        return 2
    overrides = {k: Path(v) for k, _s, v in (s.partition("=") for s in args.test_data_dir)}
    bad_keys = sorted(set(overrides) - set(YEARS))
    errors = [f"--test-data-dir: unknown years {bad_keys}"] if bad_keys else []
    errors += [f"E17 code changed: {b}" for b in e17_code_problems()]
    manifest = ROOT / args.manifest
    entries: dict[str, str] = {}
    if not manifest.is_file():
        errors.append(f"manifest {args.manifest} does not exist")
    else:
        errors += [f"manifest {args.manifest}: {b}" for b in cr.manifest_problems(manifest)]
        entries = {n: s for s, n in cr.read_manifest(manifest)}
    years: list[dict[str, Any]] = []
    for i, y in enumerate(YEARS):
        entry, errs = year_entry(y, "primary" if i == 0 else "repeat", overrides.get(y, ROOT / f"data_e23/{y}"),
                                 entries, args.test_only)
        errors += [f"{y}: {e}" for e in errs]
        if entry:
            years.append(entry)
    for c in (*CODE_FILES, DESIGN, PREREG):
        if not (ROOT / c).is_file():
            errors.append(f"{c} does not exist")
    if errors:
        for e in errors:
            logger.error("%s", e)
        return 2
    created = datetime.fromisoformat(args.test_created) if args.test_created else datetime.now(UTC)
    if created.tzinfo is None:
        created = created.astimezone()
    frozen = build_frozen(years, manifest, created, command, args.test_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(frozen, f, ensure_ascii=False, indent=1)
        f.write("\n")
    sys.stdout.write(f"{cr.sha256_file(args.out)}  {args.out}\n")
    return 0


def verify_files(frozen: dict[str, Any]) -> cr.Checks:
    """Every recorded sha256 (refused when it differs), manifest entries, units; imported modules as warnings."""
    ch = cr.Checks()
    for kind, entries in frozen["files"].items():
        for e in entries:
            p = cr.resolve(e["path"])
            now = cr.sha256_file(p) if p.is_file() else "(file missing)"
            if now == e["sha256"]:
                ch.ok.append(f"{kind} `{e['path']}`: sha256 matches ({now[:12]})")
            else:
                ch.errors.append(f"{kind} `{e['path']}`: sha256 now {now[:12]}, at the freeze {e['sha256'][:12]}")
    for e in frozen["files"]["manifests"]:
        p = cr.resolve(e["path"])
        if p.is_file():
            ch.errors += [f"manifest `{e['path']}` entry {b}" for b in cr.manifest_problems(p)]
    for y in frozen["years"]:
        for k in ("units", "predictions"):
            p = cr.resolve(y[k])
            if not p.is_file() or cr.sha256_file(p) != y[f"{k}_sha256"]:
                ch.errors.append(f"`{y[k]}`: sha256 differs from the freeze or the file is missing")
    for e in frozen.get("imports", []):
        p = cr.resolve(e["path"])
        now = cr.sha256_file(p) if p.is_file() else "(file missing)"
        if now != e["sha256"]:
            ch.warnings.append(f"imported module `{e['path']}`: sha256 now {now[:12]}, at the freeze {e['sha256'][:12]}")
    return ch


# ----------------------------------------------------------------------------- report: reading the outputs


@dataclass
class EeaYear:
    """Everything read for one year.

    Attributes:
        spec: The year's entry of the frozen file.
        yd: Frozen-rule outputs of the groups (e17_conf_report.YearData: units, predictions, frame, exclusions).
        family: GapCal-R outputs (code/e18_family.py) read as a targets.csv group (group name e17fam for the loaders,
            frame source FAMILY).
        pooled: (row key, base) -> per-deployment n, cov, is, inf (e19_weighted_coverage.per_deploy) of GapCal and SW.
        r: Rule-R tag -> YearData of its outputs (years with rule_r).
        r_checks: Rule-R tag -> e20_report.TagCheck.
        notes: Reading notes (repeats dropped and similar).
    """

    spec: dict[str, Any]
    yd: cr.YearData
    family: cr.GroupRuns
    pooled: dict[tuple[str, str], pd.DataFrame | None] = field(default_factory=dict)
    r: dict[str, cr.YearData] = field(default_factory=dict)
    r_checks: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def year(self) -> str:
        """eea2024 / eea2025."""
        return str(self.spec["year"])

    @property
    def excluded(self) -> set[int]:
        """Deployments left out of the opponents' pairing (frozen rule)."""
        return {int(d) for s, d in self.yd.excluded if s == ADMIN}


def block_of(spec: dict[str, Any]) -> v3.Block:
    """The year as a paper_tables_v3.Block (for e20_report)."""
    return v3.Block(str(spec["year"]), str(spec.get("label", spec["year"])), DATASET, str(spec["year"]),
                    int(spec["n_admin"]), "country")


def year_dict(spec: dict[str, Any]) -> dict[str, Any]:
    """The frozen year entry as e17_conf_report.load_year reads it (no synthetic gaps)."""
    return {**spec, "synth": False, "dataset": DATASET}


def load_family(root: Path, spec: dict[str, Any]) -> cr.GroupRuns:
    """GapCal-R outputs of one year (block directories under root) as a targets.csv group."""
    fam = cr.load_group("e17fam", [root], False, cr.year_profile(year_dict(spec)))
    if len(fam.frame):
        fam.frame = fam.frame.assign(source=FAMILY)
    return fam


def pooled_inputs(runs_root: Path, spec: dict[str, Any]) -> tuple[dict[tuple[str, str], pd.DataFrame | None], list[str]]:
    """Per-deployment pooled inputs of GapCal and SW (e19_weighted_coverage.read_group / per_deploy)."""
    groups = {g: e19.read_group(g, runs_root / str(spec["year"]) / g, DATASET) for g in ("e17fam", "heavy")}
    notes = [f"{g}: {gd.files} files, identical repeated rows removed: {gd.repeats}" for g, gd in groups.items()]
    out = {(k, b): e19.per_deploy(ROW[k], b, groups) for k in ("gapcal", "sw") for b in BASES}
    return out, notes


def load_eea_year(spec: dict[str, Any], groups: Sequence[str], runs_root: Path, family_root: Path,
                  r_tags: Sequence[str]) -> EeaYear:
    """Read one year: frozen rule, GapCal-R, pooled inputs, rule R (when the year has it)."""
    y = year_dict(spec)
    yd = cr.load_year(y, groups, GAPCAL, runs_root, {})
    ey = EeaYear(spec, yd, load_family(family_root / str(spec["year"]), spec))
    try:
        ey.pooled, ey.notes = pooled_inputs(runs_root, spec)
    except e19.DuplicateMismatch as exc:
        ey.notes.append(f"the inputs of the coverage pooled over readings cannot be read: {exc}")
    if spec.get("rule_r"):
        for tag in r_tags:
            ov = {(str(spec["year"]), g): [runs_root / tag / str(spec["year"]) / g] for g in groups}
            ey.r[tag] = cr.load_year(y, groups, GAPCAL, runs_root, ov)
            ey.r_checks[tag] = e20r.check_tag(runs_root, tag, block_of(spec), None)
    return ey


def all_paths(ey: EeaYear) -> list[Path]:
    """Every output directory given for the year (frozen rule, GapCal-R, rule R)."""
    out = [p for gr in ey.yd.groups.values() for p in gr.paths] + list(ey.family.paths)
    out += [p for yd in ey.r.values() for gr in yd.groups.values() for p in gr.paths]
    return out


def all_groups(ey: EeaYear) -> list[tuple[str, cr.GroupRuns]]:
    """(label, group) of every group read for the year."""
    out = [(g, gr) for g, gr in ey.yd.groups.items()] + [("GapCal-R", ey.family)]
    out += [(f"{t} {g}", gr) for t, yd in ey.r.items() for g, gr in yd.groups.items()]
    return out


# ----------------------------------------------------------------------------- report: completeness


def _fix(s: str) -> str:
    return s.replace("leave-one-state-out", "leave-one-country-out")


def group_lines(gr: cr.GroupRuns, want: set[int], n_t: dict[int, int], need: set[tuple[str, ...]], year: str,
                label: str) -> list[str]:
    """Missing outputs of one group: block directories, deployments, combinations, target counts, failures."""
    out: list[str] = []
    if not gr.dirs:
        out.append(f"`{label}`: no output block read under {', '.join(f'`{_rel(p)}`' for p in gr.paths)}")
    have = gr.deploys.get(ADMIN, set())
    if want - have:
        out.append(f"`{label}`: {len(want - have)} deployment(s) missing ({cr.e12r._ranges(sorted(want - have))}), expected {len(want)}")
    if have - want:
        out.append(f"`{label}`: deployments not in `admin_units.csv`: {cr.e12r._ranges(sorted(have - want))}")
    out += [s.replace(f"`{gr.group}`", f"`{label}`", 1) for s in
            cr._combo_lines(gr, ADMIN, sorted(want & have), need, n_t, year)]
    for r in gr.failures.itertuples(index=False):
        out.append(f"`{label}` failures.csv: No. {int(r.deploy)} ({str(getattr(r, 'error', ''))[:80]})")
    return [_fix(s) for s in out]


def _need(g: str) -> set[tuple[str, ...]]:
    return NEED_E17FAM if g == "e17fam" else (NEED_HEAVY if g == "heavy" else set())


def row_lines(frame: pd.DataFrame, groups: dict[str, cr.GroupRuns], want: set[int], label: str) -> list[str]:
    """Table rows (e20_report.lines_of) that lack a deployment their group has (missing deployments of a whole group
    are listed by group_lines)."""
    out = []
    for spec, base in e20r.lines_of():
        gr = groups.get(spec.group)
        have = want & (gr.deploys.get(ADMIN, set()) if gr is not None else set())
        r = e20r.line_rows(frame, spec, base, valid=False)
        miss = have - set(r["deploy"].astype(int)) if len(r) else have
        if miss:
            out.append(f"{label}`{spec.group}` · {e19._plain(spec.label)} · {base.upper()}: {len(miss)} deployment(s) "
                       f"missing ({cr.e12r._ranges(sorted(miss))})")
    return out


def completeness(ey: EeaYear) -> list[str]:
    """Everything missing in one year (lines of text, prefixed with the year)."""
    out: list[str] = []
    yr, units = ey.year, ey.yd.units
    if len(units) != int(ey.spec["n_admin"]):
        out.append(f"`admin_units.csv` has {len(units)} countries, the frozen count is {ey.spec['n_admin']}")
    want = set(units["deploy"].astype(int))
    n_t = {int(d): int(n) for d, n in zip(units["deploy"], units["n_targets"], strict=True)}
    for g, gr in ey.yd.groups.items():
        out += group_lines(gr, want, n_t, _need(g), yr, g)
    out += row_lines(ey.yd.frame, ey.yd.groups, want, "")
    preds = ey.yd.preds
    for b in BASES:
        p = preds[preds["base"] == b] if len(preds) else preds
        ok = set(p.loc[np.isfinite(p[cr.P8_COLUMN].to_numpy(dtype=np.float64)), "deploy"].astype(int)) if len(p) else set()
        if want - ok:
            out.append(f"E8 prediction · {b.upper()}: {len(want - ok)} countries without `{cr.P8_COLUMN}`")
    out += group_lines(ey.family, want, n_t, {(GAPCAL_R,)}, yr, "GapCal-R")
    fam_t, ref_t = ey.family.targets, ey.yd.groups["e17fam"].targets if "e17fam" in ey.yd.groups else pd.DataFrame()
    if len(fam_t) and len(ref_t):
        out += [f"reference row of GapCal-R differs from the output of `e17fam`: {p}" for p in e18.compare_refs(fam_t, ref_t)]
    if ey.spec.get("rule_r"):
        for tag, yd in ey.r.items():
            for g, gr in yd.groups.items():
                out += group_lines(gr, want, n_t, set(), yr, f"{tag} {g}")
            out += row_lines(yd.frame, yd.groups, want, f"{tag} ")
            chk = ey.r_checks.get(tag)
            out += [f"{tag} time check: {p}" for p in (chk.problems if chk is not None else ["not checked"])]
    if not ey.pooled:
        out.append("the inputs of the coverage pooled over readings (E4, E6) were not read")
    return [f"{year_label(yr)}: {_fix(s)}" for s in out]


# ----------------------------------------------------------------------------- report: judging E1-E10


@dataclass
class EResult:
    """One prediction: frozen text, verdict, lines behind it, csv values, the short result of the paper's table."""

    key: str
    text: str
    status: str
    lines: list[str] = field(default_factory=list)
    values: list[dict[str, Any]] = field(default_factory=list)
    short: str = ""


def _spec(ln: dict[str, str]) -> v3.AdminRow:
    return v3.AdminRow(ln["row"], ln["row"], 0, ln["group"], ln["method"], ln["score"], ln["predictor"])


def rows_line(ey: EeaYear, ln: dict[str, str], base: str) -> pd.DataFrame:
    """Per-deployment rows of a frozen line in the frozen-rule outputs (e20_report.line_rows, every row kept)."""
    return e20r.line_rows(ey.yd.frame, _spec(ln), base, valid=False)


def gapcal_rows(ey: EeaYear, base: str) -> pd.DataFrame:
    """GapCal's per-deployment rows (gam_t_global_f01 of the e17fam group)."""
    return rows_line(ey, _line(ROW["gapcal"]), base)


def judged(rows: pd.DataFrame) -> bool | None:
    """paper_tables_v3.rule_stats judged (None without rows)."""
    if rows is None or rows.empty:
        return None
    return bool(v3.rule_stats(rows, pd.DataFrame())["judged"])


def _val(key: str, year: str, base: str, metric: str, value: object, ln: dict[str, str] | None = None) -> dict[str, Any]:
    ln = ln or {}
    pred = ln.get("predictor", "")
    pred = base if pred == "base" else pred
    return cr._val(key, year, ADMIN, base, metric, value, ln.get("group", ""), ln.get("method", ""),
                   ln.get("score", ""), pred)


def _p(v: float, nd: int = 1) -> str:
    return cr._pct(v, nd)


def _pc(v: float, nd: int = 1) -> str:
    """'x.x%' or '—'."""
    return f"{cr._pct(v, nd)}%" if v is not None and math.isfinite(v) else "—"


def _pp(v: float) -> str:
    """Signed percentage points with two decimals or '—'."""
    return f"{v:+.2f}" if v is not None and math.isfinite(v) else "—"


def _int(v: object) -> int:
    """int of a count (0 for NaN or None)."""
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return int(x) if math.isfinite(x) else 0


def pooled_records(ey: EeaYear, base: str) -> dict[str, dict[str, Any]]:
    """e19_weighted_coverage.analyse of GapCal and SW under a base (empty when the inputs are missing)."""
    per = {k: ey.pooled.get((k, base)) for k in ("gapcal", "sw")}
    if per["gapcal"] is None or e19._valid(per["gapcal"]).empty:
        return {}
    _seed, _idx, recs = e19.analyse(year_label(ey.year), base, per, "gapcal", B_BOOT)
    return recs


def ratio_part(num: pd.DataFrame, den: pd.DataFrame, drop: set[int]) -> tuple[er.Interval, int, bool | None, str]:
    """Paired ratio num / den (e17_conf_report.ratio) and its verdict lower > 1, with the unbounded-interval rule."""
    iv, n_ex = cr.ratio(num, den, drop)
    jn, jd = judged(num), judged(den)
    if jn is False or jd is False:
        return iv, n_ex, None, "share of unbounded intervals above 5% or interval score not finite; interval scores not compared"
    v = None if not math.isfinite(iv.lo) else bool(iv.lo > 1.0)
    return iv, n_ex, v, ""


def _nominal(key: str, c: dict[str, Any], data: dict[str, EeaYear], res: EResult) -> list[bool | None]:
    vals: list[bool | None] = []
    parts = []
    for y, b in c["cells"]:
        ey = data.get(y)
        s = cr.stats(rows_line(ey, c["line"], b)) if ey else cr.stats(pd.DataFrame())
        vals.append(s["nominal"])
        res.lines.append(f"{year_label(y)} · {b.upper()}: GapCal {cr.cov_text(s) if ey else 'this year was not read'}")
        res.values += [_val(key, y, b, k, s[k], c["line"]) for k in ("n_deploy", "cov_mean", "cov_lo", "cov_hi",
                                                                     "nominal")]
        parts.append(_p(s["cov_mean"]))
    res.short = " / ".join(parts)
    return vals


def _not_nominal(key: str, c: dict[str, Any], data: dict[str, EeaYear], res: EResult) -> list[bool | None]:
    vals: list[bool | None] = []
    short: dict[str, list[str]] = {}
    for y, b in c["cells"]:
        ey = data.get(y)
        if ey is None:
            vals.append(None)
            res.lines.append(f"{year_label(y)} · {b.upper()}: this year was not read")
            continue
        s = cr.stats(rows_line(ey, c["line"], b))
        v = None if s["nominal"] is None else not s["nominal"]
        vals.append(v)
        sb = cr.stats(rows_line(ey, c["report_also"], b))
        res.lines.append(f"{year_label(y)} · {b.upper()}: `{SCP_B}` (e17fam) {cr.cov_text(s)} → not at the nominal "
                         f"level {cr._yn(v)}; `scp_b` (cheap, report only) {cr.cov_text(sb)}")
        res.values += [_val(key, y, b, k, s[k], c["line"]) for k in ("n_deploy", "cov_mean", "cov_lo", "cov_hi",
                                                                     "nominal")]
        res.values += [_val(key, y, b, "not_nominal", v, c["line"])]
        res.values += [_val(key, y, b, k, sb[k], c["report_also"]) for k in ("n_deploy", "cov_mean", "nominal")]
        short.setdefault(y, []).append(_p(s["cov_mean"]))
    res.short = "; ".join(" / ".join(v) for v in short.values())
    return vals


def _pooled_min(key: str, c: dict[str, Any], data: dict[str, EeaYear], res: EResult) -> list[bool | None]:
    vals: list[bool | None] = []
    parts = []
    for y in c["years"]:
        ey = data.get(y)
        rec = pooled_records(ey, c["base"]).get("gapcal", {}) if ey else {}
        if rec.get("status") != "ok":
            vals.append(None)
            res.lines.append(f"{year_label(y)} · {c['base'].upper()}: no coverage pooled over readings ({rec.get('status', 'not read')})")
            parts.append("--")
            continue
        v = bool(rec["cov_pooled"] >= c["min"] - c["slack"])
        vals.append(v)
        res.lines.append(f"{year_label(y)} · {c['base'].upper()}: GapCal coverage pooled over all readings "
                         f"{_p(rec['cov_pooled'], 2)}% (bootstrap 95% interval [{rec['cov_lo']:.2f}, {rec['cov_hi']:.2f}], "
                         f"{rec['n_deploy']} deployments, {int(rec['n_pairs'])} pairs) → not below {100 * c['min']:g}% {cr._yn(v)}")
        res.values += [_val(key, y, c["base"], k, rec[k], c["line"]) for k in ("n_deploy", "n_pairs", "cov_mean",
                                                                              "cov_pooled", "cov_lo", "cov_hi")]
        res.values.append(_val(key, y, c["base"], "holds", v, c["line"]))
        parts.append(_p(rec["cov_pooled"]))
    res.short = "; ".join(parts)
    return vals


# E5: the opponents and "significantly narrower" as code/e17_tally.py defines them (its functions are called).
SHARPER, NOT_NOMINAL, NOT_JUDGED, NO_RATIO = tally.SIG_LABEL["sharper"], "not nominal", "not judged", "no ratio"
FEW = "too few deployments"  # nominal undefined (fewer than 2 deployments with a coverage): the cell cannot hold
E5_CLASSES: tuple[str, ...] = (SHARPER, tally.SIG_LABEL["tie"], tally.SIG_LABEL["wider"], NO_RATIO, NOT_NOMINAL,
                               NOT_JUDGED, FEW)


def tally_wide(ey: EeaYear) -> pd.DataFrame:
    """Every output line of the year's frozen-rule outputs, one per (base, source, method, score, predictor).

    The lines of e17_conf_report.comparison (coverage, nominal, paired interval-score ratio to GapCal with the cheap
    and heavy deployments whose target sets differ left out; GapCal flagged is_mstar) pivoted by
    e17_tally.wide_table, with inf_share and judged of paper_tables_v3.conf_cells (rule_stats) joined by
    e17_tally.attach_rule: the same steps that give evidence/E17_conf_tally.md from the E17 report and
    cells_conf.csv. A line is in the cell of its base: a line with its own predictor (gp) is in both cells, a line
    that exists only under LR is in the LR cell only.

    Raises:
        tally.TallyError: No line, or a check of e17_tally failed.
    """
    _md, vals = cr.comparison(ey.yd, GAPCAL)
    if not vals:
        raise tally.TallyError("no output line")
    w = tally.wide_table(pd.DataFrame(vals))
    cc, _msg = v3.conf_cells(ey.yd, w, None)
    return tally.attach_rule(w, cc.astype({k: str for k in tally.KEY}))


def opponent_class(r: pd.Series | dict[str, Any]) -> str:
    """Class of an opponent line in a cell: too few deployments, not nominal, not judged, or e17_tally._sig of its
    ratio interval."""
    if r["nominal"] not in (0, 1):
        return FEW
    if r["nominal"] != 1:
        return NOT_NOMINAL
    if r["judged"] != 1:
        return NOT_JUDGED
    return tally.SIG_LABEL.get(tally._sig(float(r["ratio_lo"]), float(r["ratio_hi"])), NO_RATIO)


@dataclass
class OpponentCell:
    """E5 in one year x base cell.

    Attributes:
        gapcal: GapCal's line (empty when it has none).
        opp: The opponent lines (e17_tally.split_methods) with a column `cls` (E5_CLASSES), sorted by name.
        best: e17_tally.best_opponent_table's line of the cell (empty dict without GapCal).
        holds: True, False, or None (undecidable).
        why: Why the cell is undecidable (empty otherwise).
    """

    gapcal: pd.DataFrame
    opp: pd.DataFrame
    best: dict[str, Any]
    holds: bool | None
    why: str = ""


def opponent_cell(w: pd.DataFrame | None, base: str) -> OpponentCell:
    """E5 in the cell of a base, from the year's tally_wide lines (None: they could not be built)."""
    empty = pd.DataFrame()
    if w is None or w.empty:
        return OpponentCell(empty, empty, {}, None, "the output rows of this year were not read")
    wc = w[w["base"] == base]
    try:
        ms = tally.check(wc)
    except tally.TallyError as exc:
        return OpponentCell(empty, empty, {}, None, f"GapCal has no unique row in this cell ({exc})")
    opp, _var = tally.split_methods(wc)
    opp = opp.sort_values("name").reset_index(drop=True)
    opp["cls"] = [opponent_class(r) for r in opp.to_dict("records")]
    best = tally.best_opponent_table(opp, ms).iloc[0].to_dict() if len(opp) else {}
    if opp.empty:
        return OpponentCell(ms, opp, best, None, "no competitor outputs in this cell")
    if (opp["cls"] == SHARPER).any():
        return OpponentCell(ms, opp, best, False)
    if (opp["cls"] == NO_RATIO).any():
        return OpponentCell(ms, opp, best, None, "a nominal and judged competitor has no ratio")
    if (opp["cls"] == FEW).any():
        return OpponentCell(ms, opp, best, None, "fewer than 2 deployments with competitors; nominal is undefined")
    return OpponentCell(ms, opp, best, True)


def _cov_iv(r: dict[str, Any]) -> str:
    ci = f" [{_p(r['cov_lo'])}, {_p(r['cov_hi'])}]" if math.isfinite(float(r["cov_lo"])) else ""
    return f"{_p(r['cov_mean'])}%{ci} ({_int(r['n_deploy'])} deployments)"


def _flag_yn(v: object) -> str:
    f = float(v)  # type: ignore[arg-type]
    return "—" if math.isnan(f) else ("yes" if f == 1 else "no")


def _ratio_iv(r: dict[str, Any]) -> str:
    return cr.ratio_text(er.Interval(float(r["ratio_gm"]), float(r["ratio_lo"]), float(r["ratio_hi"]),
                                     _int(r["ratio_n"])), _int(r["ratio_excluded"]))


E5_METRICS: tuple[str, ...] = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "inf_share", "judged", "ratio_gm",
                               "ratio_lo", "ratio_hi", "ratio_n", "ratio_excluded")


def _no_sharper(key: str, c: dict[str, Any], data: dict[str, EeaYear], res: EResult) -> list[bool | None]:
    vals: list[bool | None] = []
    short: dict[str, list[str]] = {}
    wides: dict[str, pd.DataFrame | None] = {}
    for y, b in c["cells"]:
        ey = data.get(y)
        if ey is None:
            vals.append(None)
            res.lines.append(f"{year_label(y)} · {b.upper()}: this year was not read")
            short.setdefault(y, []).append("--")
            continue
        if y not in wides:
            try:
                wides[y] = tally_wide(ey)
            except tally.TallyError as exc:
                wides[y] = None
                res.lines.append(f"{year_label(y)}: the output rows cannot be read as the wide table of e17_tally ({exc})")
        oc = opponent_cell(wides[y], b)
        vals.append(oc.holds)
        cell = f"{year_label(y)} · {b.upper()}"
        if oc.gapcal.empty:
            res.lines.append(f"{cell}: undetermined ({oc.why})")
            res.values.append(_val(key, y, b, "holds", None))
            short.setdefault(y, []).append("--")
            continue
        g = oc.gapcal.iloc[0].to_dict()
        n_cls = {k: int((oc.opp["cls"] == k).sum()) if len(oc.opp) else 0 for k in E5_CLASSES}
        n_ok = sum(n_cls[k] for k in E5_CLASSES[:4])
        res.lines.append(f"{cell}: GapCal coverage {_cov_iv(g)}, nominal {_flag_yn(g['nominal'])}, unbounded share "
                         f"{_p(float(g['inf_share']), 2)}% (report only); competitors {len(oc.opp)}: nominal and judged {n_ok} ("
                         + ", ".join(f"{k} {n_cls[k]}" for k in E5_CLASSES[:4]) + f"), {NOT_NOMINAL} "
                         f"{n_cls[NOT_NOMINAL]}, {NOT_JUDGED} {n_cls[NOT_JUDGED]}, {FEW} {n_cls[FEW]}")
        for r in oc.opp.to_dict("records"):
            res.lines.append(f"{cell} · `{r['source']}` `{r['method']}`/{r['score']} (predictor {r['predictor']}): coverage "
                             f"{_cov_iv(r)}, nominal {_flag_yn(r['nominal'])}, unbounded share {_p(float(r['inf_share']), 2)}%, "
                             f"judged {_flag_yn(r['judged'])}, ÷ GapCal {_ratio_iv(r)} → {r['cls']}")
            ln = {"group": str(r["source"]), "method": str(r["method"]), "score": str(r["score"]),
                  "predictor": str(r["predictor"])}
            res.values += [_val(key, y, b, m, r[m], ln) for m in E5_METRICS]
            res.values.append(_val(key, y, b, "class", r["cls"], ln))
        bt = oc.best
        if bt.get("name"):
            res.lines.append(f"{cell}: strongest competitor (smallest ratio among the nominal and judged competitors) "
                             f"`{bt['name']}`, coverage {_p(float(bt['cov_mean']))}%, ÷ GapCal "
                             f"{cr._r(float(bt['ratio_gm']))} [{cr._r(float(bt['ratio_lo']))}, "
                             f"{cr._r(float(bt['ratio_hi']))}] → {tally.SIG_LABEL.get(str(bt['sig']), NO_RATIO)}")
        else:
            res.lines.append(f"{cell}: no nominal and judged competitor with a ratio")
        verdict = cr._yn(oc.holds) if oc.holds is not None else f"undetermined ({oc.why})"
        res.lines.append(f"{cell}: no competitor is nominal, judged and significantly narrower → {verdict}")
        res.values += [_val(key, y, b, k, x) for k, x in (
            ("n_opponents", len(oc.opp)), ("n_nominal_judged", n_ok), ("n_sharper", n_cls[SHARPER]),
            ("n_not_judged", n_cls[NOT_JUDGED]), ("gapcal_inf_share", g["inf_share"]),
            ("best_name", bt.get("name", "")), ("best_ratio_gm", bt.get("ratio_gm", NAN)),
            ("best_ratio_lo", bt.get("ratio_lo", NAN)), ("best_ratio_hi", bt.get("ratio_hi", NAN)),
            ("holds", oc.holds))]
        short.setdefault(y, []).append(f"{n_cls[SHARPER]} ({n_ok})")
    res.short = "; ".join(" / ".join(v) for v in short.values())
    return vals


def _report_sw(key: str, c: dict[str, Any], data: dict[str, EeaYear], res: EResult) -> None:
    parts = []
    for y in c["years"]:
        ey = data.get(y)
        if ey is None:
            res.lines.append(f"{year_label(y)}: this year was not read")
            continue
        cov_k = NAN
        for b in c["bases"]:
            rows = rows_line(ey, c["sw"], b)
            s = cr.stats(rows)
            rs = v3.rule_stats(rows, pd.DataFrame())
            res.lines.append(f"{year_label(y)} · {b.upper()}: SW `{SW}` {cr.cov_text(s)}, unbounded share "
                             f"{_p(float(rs['inf_share']), 2)}%")
            res.values += [_val(key, y, b, f"sw_{k}", s[k], c["sw"]) for k in ("n_deploy", "cov_mean", "cov_lo",
                                                                            "cov_hi", "nominal")]
            res.values.append(_val(key, y, b, "sw_inf_share", rs["inf_share"], c["sw"]))
            if b == c["ratio_base"]:
                cov_k = s["cov_mean"]
        rb = c["ratio_base"]
        iv, n_ex, _v, why = ratio_part(rows_line(ey, c["sw"], rb), gapcal_rows(ey, rb), ey.excluded)
        res.lines.append(f"{year_label(y)} · {rb.upper()}: SW ÷ GapCal interval-score ratio {cr.ratio_text(iv, n_ex)} (report only"
                         + (f"; {why}" if why else "") + ")")
        res.values += [_val(key, y, rb, k, x) for k, x in (("ratio_sw_over_gapcal_gm", iv.mean), ("ratio_lo", iv.lo),
                                                            ("ratio_hi", iv.hi), ("ratio_n", iv.n),
                                                            ("ratio_excluded", n_ex), ("ratio_judged", not why))]
        for b in c["bases"]:
            rec = pooled_records(ey, b).get("sw", {})
            if rec.get("status") != "ok":
                res.lines.append(f"{year_label(y)} · {b.upper()}: SW has no coverage pooled over readings ({rec.get('status', 'not read')})")
                continue
            res.lines.append(f"{year_label(y)} · {b.upper()}: SW coverage pooled over all readings {_p(rec['cov_pooled'], 2)}% "
                             f"([{rec['cov_lo']:.2f}, {rec['cov_hi']:.2f}]), minus GapCal {rec['diff_pp']:+.2f} points (paired "
                             f"bootstrap 95% interval [{rec['diff_lo']:+.2f}, {rec['diff_hi']:+.2f}])")
            res.values += [_val(key, y, b, f"pooled_{k}", rec[k], c["sw"]) for k in (
                "cov_pooled", "cov_lo", "cov_hi", "diff_pp", "diff_lo", "diff_hi", "n_deploy")]
        parts.append(f"{_p(cov_k)}, {cr._r(iv.mean, 2)} [{cr._r(iv.lo, 2)}, {cr._r(iv.hi, 2)}]")
    res.short = "; ".join(parts)


def family_rows(ey: EeaYear, base: str) -> pd.DataFrame:
    """GapCal-R's per-deployment rows."""
    return cr.rows_of(ey.family.frame, ADMIN, base, FAMILY, GAPCAL_R)


def _share(rows: pd.DataFrame, level: float, slack: float) -> tuple[float, int, int]:
    c = rows["cov"].to_numpy(dtype=np.float64) if len(rows) else np.array([])
    c = c[np.isfinite(c)]
    k = int((c >= level - slack).sum())
    return (k / c.size if c.size else NAN), k, int(c.size)


def _per_region(key: str, c: dict[str, Any], data: dict[str, EeaYear], res: EResult) -> list[bool | None]:
    vals: list[bool | None] = []
    parts = []
    b = c["base"]
    for y in c["years"]:
        ey = data.get(y)
        if ey is None:
            vals.append(None)
            res.lines.append(f"{year_label(y)}: this year was not read")
            continue
        sr, kr, nr = _share(family_rows(ey, b), c["level"], c["slack"])
        sg, kg, ng = _share(gapcal_rows(ey, b), c["level"], c["slack"])
        v = None if not (nr and ng) else bool(sr >= c["min_share"] - c["slack"] and sr > sg + c["slack"])
        vals.append(v)
        res.lines.append(f"{year_label(y)} · {b.upper()}: countries with coverage ≥ {100 * c['level']:g}%: GapCal-R "
                         f"{kr}/{nr} ({_pc(sr)}), GapCal {kg}/{ng} ({_pc(sg)}) → not below {100 * c['min_share']:g}% "
                         f"and more than GapCal {cr._yn(v)}")
        res.values += [_val(key, y, b, k, x) for k, x in (("share_gapcal_r", sr), ("n_ge_gapcal_r", kr), ("n_gapcal_r", nr),
                                                           ("share_gapcal", sg), ("n_ge_gapcal", kg), ("n_gapcal", ng),
                                                           ("holds", v))]
        parts.append(f"{_p(sr, 0)} vs {_p(sg, 0)}")
    res.short = "; ".join(parts)
    return vals


def _rank(key: str, c: dict[str, Any], data: dict[str, EeaYear], res: EResult) -> list[bool | None]:
    vals: list[bool | None] = []
    short: dict[str, list[str]] = {}
    for y in c["years"]:
        ey = data.get(y)
        for b in c["bases"]:
            if ey is None:
                vals.append(None)
                res.lines.append(f"{year_label(y)} · {b.upper()}: this year was not read")
                continue
            j, rho, n, diff = cr.pred_vs_actual(ey.yd, b, c["prediction_column"], c["actual"])
            v = None if not math.isfinite(rho) else bool(rho >= c["rho_min"] - TOL)
            vals.append(v)
            res.lines.append(f"{year_label(y)} · {b.upper()}: {n} countries, Spearman ρ = {cr._r(rho)} → ≥ "
                             f"{c['rho_min']} {cr._yn(v)}; predicted mean {_pc(j['pred'].mean() if n else NAN)} − "
                             f"actual mean {_pc(j['cov'].mean() if n else NAN)} = "
                             f"{cr._r(100 * diff, 2) if math.isfinite(diff) else '—'} points (report only)")
            res.values += [_val(key, y, b, k, x, {"group": "e17fam", "method": SCP_B, "score": "abs",
                                                  "predictor": "base"})
                           for k, x in (("n", n), ("rho", rho), ("pred_mean", j["pred"].mean() if n else NAN),
                                        ("actual_mean", j["cov"].mean() if n else NAN), ("mean_diff", diff),
                                        ("holds", v))]
            short.setdefault(y, []).append(cr._r(rho, 2))
    res.short = "; ".join(" / ".join(v) for v in short.values())
    return vals


def rule_r_analysis(ey: EeaYear) -> e20r.Analysis | None:
    """e20_report.analyse of the year's frozen draw and rule-R blocks (None without rule-R outputs)."""
    if not ey.r:
        return None
    inp = e20r.Inputs(ey.yd.frame, ey.excluded, v3.cov_finite_lookup(ey.yd),
                      {t: yd.frame for t, yd in ey.r.items()},
                      {t: {int(d) for s, d in yd.excluded if s == ADMIN} for t, yd in ey.r.items()},
                      sorted(int(d) for d in ey.yd.units["deploy"]))
    return e20r.analyse(block_of(ey.spec), inp, tuple(ey.r), B_BOOT)


def _rule_r(key: str, c: dict[str, Any], data: dict[str, EeaYear], res: EResult) -> None:
    parts = []
    for y in c["years"]:
        ey = data.get(y)
        an = rule_r_analysis(ey) if ey else None
        if an is None:
            res.lines.append(f"{year_label(y)}: the outputs of rule R were not read")
            continue
        res.lines.append(f"{year_label(y)}: deployments with the 5 segments pooled: {len(an.used.get('R', []))}")
        for spec, b in e20r.lines_of():
            r, f = an.cells.get((spec.key, b, "R")), an.cells.get((spec.key, b, "frozen"))
            if r is None or f is None:
                continue
            res.lines.append(f"{year_label(y)} · {b.upper()} · {e19._plain(spec.label)}: frozen rule {_pc(f['cov_mean'])} "
                             f"→ rule R {_pc(r['cov_mean'])} (difference {_pp(r.get('diff_pp', NAN))} points "
                             f"[{_pp(r.get('diff_lo_pp', NAN))}, {_pp(r.get('diff_hi_pp', NAN))}]), nominal under R "
                             f"{cr._yn(None if math.isnan(r['nominal']) else bool(r['nominal']))}, interval-score ratio "
                             f"under R {cr._r(r['ratio_gm'], 3)}")
            for q, rec in (("frozen", f), ("R", r)):
                res.values += [_val(key, y, b, f"{q}_{k}", rec.get(k, NAN), _line(spec)) for k in
                               ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "ratio_gm", "ratio_lo",
                                "ratio_hi", "diff_pp", "diff_lo_pp", "diff_hi_pp") if q == "R" or not k.startswith("diff")]
        g = [an.cells.get(("gapcal", b, "R")) for b in BASES]
        parts.append(" / ".join(_p(x["cov_mean"]) if x else "--" for x in g))
    res.short = "; ".join(parts)


def _hcp(key: str, c: dict[str, Any], data: dict[str, EeaYear], res: EResult) -> list[bool | None]:
    vals: list[bool | None] = []
    parts = []
    for y in c["years"]:
        ey = data.get(y)
        if ey is None:
            vals.append(None)
            res.lines.append(f"{year_label(y)}: this year was not read")
            continue
        for b in BASES:
            s = cr.stats(rows_line(ey, c["hcp"], b))
            res.lines.append(f"{year_label(y)} · {b.upper()}: `{HCP}` {cr.cov_text(s)}, deployments with coverage "
                             f"below 85% {_p(s['below85'])}% (report only)")
            res.values += [_val(key, y, b, f"hcp_{k}", s[k], c["hcp"]) for k in ("n_deploy", "cov_mean", "cov_lo",
                                                                               "cov_hi", "nominal", "below85")]
        rb = c["ratio_base"]
        iv, n_ex, v, why = ratio_part(rows_line(ey, c["hcp"], rb), gapcal_rows(ey, rb), set())
        vals.append(v)
        res.lines.append(f"{year_label(y)} · {rb.upper()}: `{HCP}` ÷ GapCal interval-score ratio {cr.ratio_text(iv, n_ex)} "
                         f"→ lower end > 1 {cr._yn(v) if not why else 'undetermined (' + why + ')'}")
        res.values += [_val(key, y, rb, k, x) for k, x in (("ratio_hcp_over_gapcal_gm", iv.mean), ("ratio_lo", iv.lo),
                                                            ("ratio_hi", iv.hi), ("ratio_n", iv.n),
                                                            ("ratio_excluded", n_ex), ("ratio_lo_gt_1", v))]
        parts.append(f"{cr._r(iv.mean, 2)} [{cr._r(iv.lo, 2)}, {cr._r(iv.hi, 2)}]")
    res.short = "; ".join(parts)
    return vals


JUDGES = {"nominal": _nominal, "not_nominal": _not_nominal, "pooled_min": _pooled_min,
          "no_sharper_opponent": _no_sharper, "per_region": _per_region, "rank": _rank, "hcp": _hcp}
REPORTS = {"report_sw": _report_sw, "report_rule_r": _rule_r}


def judge(frozen: dict[str, Any], data: dict[str, EeaYear]) -> tuple[list[EResult], str]:
    """E1-E10 from the frozen criteria, mechanically.

    Args:
        frozen: The frozen file.
        data: Years read.

    Returns:
        (results in the order E1-E10, overall verdict = E1's status mapped by VERDICT).
    """
    out: list[EResult] = []
    for key in (k for k in E_KEYS if k in frozen["predictions_text"]):
        spec = frozen["predictions_text"][key]
        c = spec["criterion"]
        res = EResult(key, spec["text"], "undetermined")
        if c["kind"] in REPORTS:
            REPORTS[c["kind"]](key, c, data, res)
            res.status = "report only"
        else:
            res.status = cr.combine(JUDGES[c["kind"]](key, c, data, res))
        res.values.append(cr._val(key, "", "", "", "status", res.status))
        out.append(res)
    e1 = next((r.status for r in out if r.key == "E1"), "undetermined")
    return out, VERDICT.get(e1, VERDICT["undetermined"])


# ----------------------------------------------------------------------------- report: tables


def comparison(ey: EeaYear) -> dict[tuple[str, str], dict[str, float]]:
    """(row key, base) -> e20_report.summarize of every table row on the frozen draw, plus share_ge90 / share_ge89."""
    cf = v3.cov_finite_lookup(ey.yd)
    out: dict[tuple[str, str], dict[str, float]] = {}
    for spec, b in e20r.lines_of():
        rows = e20r.line_rows(ey.yd.frame, spec, b, valid=False)
        rec = e20r.summarize(rows, gapcal_rows(ey, b), spec.key == "gapcal",
                             ey.excluded if spec.group in cr.OPP_SOURCE else set(), cf)
        rec["share_ge90"], rec["share_ge89"] = v3._shares_of(rows)
        out[(spec.key, b)] = rec
    return out


CMP_HEAD = ["method", "group", "code name", "deployments", "mean coverage % [95% CI]", "nominal", "unbounded %", "interval score compared", "countries < 85% %",
            "countries ≥ 90% %", "mean width", "mean interval score", "÷ GapCal geometric mean [95% CI] (pairs)", "coverage pooled over readings %"]


def comparison_lines(ey: EeaYear, cmp: dict[tuple[str, str], dict[str, float]]) -> tuple[list[str], list[dict]]:
    """Markdown tables (one per base) and csv rows of the comparison."""
    lines: list[str] = []
    vals: list[dict[str, Any]] = []
    for b in BASES:
        rows = []
        for spec in ROWS:
            rec = cmp.get((spec.key, spec.used_base(b)))
            if rec is None:
                continue
            ci = f" [{_p(rec['cov_lo'])}, {_p(rec['cov_hi'])}]" if math.isfinite(rec["cov_lo"]) else ""
            iv = er.Interval(rec["ratio_gm"], rec["ratio_lo"], rec["ratio_hi"], _int(rec["ratio_n"]))
            rows.append([e19._plain(spec.label) + (" (LR numbers)" if spec.used_base(b) != b else ""), spec.group,
                         f"`{spec.method}`/{spec.score}", _int(rec["n_deploy"]), _p(rec["cov_mean"]) + ci,
                         cr._yn(None if math.isnan(rec["nominal"]) else bool(rec["nominal"])),
                         _p(rec["inf_share"], 2), cr._yn(None if math.isnan(rec["judged"]) else bool(rec["judged"])),
                         _p(rec["below85"], 0), _p(rec["share_ge90"], 0), cr._r(rec["width"], 3), cr._r(rec["is"], 3),
                         "1 (itself)" if spec.key == "gapcal" else cr.ratio_text(iv, _int(rec["ratio_excluded"])),
                         _p(rec["cov_pooled"], 2)])
            if spec.used_base(b) == b:
                vals += [_val("compare", ey.year, b, k, x, _line(spec)) for k, x in rec.items()]
        lines += [f"#### {year_label(ey.year)} · {b.upper()}", "", *cr._table(CMP_HEAD, rows)]
    return lines, vals


COUNTRY_LINES: tuple[tuple[str, str, str | None], ...] = (  # (column, source/group, method); None: prediction
    ("GapCal", "e17fam", GAPCAL.variant), ("GapCal-R", FAMILY, GAPCAL_R), ("HCP-R", "e17fam", HCP),
    ("SW", "heavy", SW), ("Split CP (scp_b)", "cheap", "scp_b"), ("loo_global_sc", "e17fam", SCP_B),
    ("E8 prediction", "", None))


def country_table(ey: EeaYear, base: str) -> pd.DataFrame:
    """Per country: n_targets and the coverage of the COUNTRY_LINES (fractions)."""
    u = ey.yd.units
    codes = ey.spec.get("countries", {})
    t = pd.DataFrame({"deploy": u["deploy"].astype(int), "country": [codes.get(str(i), str(i)) for i in u["unit_id"]],
                      "n_targets": u["n_targets"].astype(int)})
    for col, src, meth in COUNTRY_LINES:
        if meth is None:
            p = ey.yd.preds
            p = p[p["base"] == base][["deploy", cr.P8_COLUMN]] if len(p) else pd.DataFrame(columns=["deploy", cr.P8_COLUMN])
            m = dict(zip(p["deploy"].astype(int), p[cr.P8_COLUMN], strict=True))
        else:
            frame = ey.family.frame if src == FAMILY else ey.yd.frame
            pred = cr.SNAP if src == "heavy" else base
            r = cr.rows_of(frame, ADMIN, base, src, meth, "abs", pred)
            m = dict(zip(r["deploy"].astype(int), r["cov"], strict=True)) if len(r) else {}
        t[col] = [m.get(int(d), NAN) for d in t["deploy"]]
    return t


def country_lines(ey: EeaYear) -> tuple[list[str], list[dict]]:
    """Per-country markdown tables (one per base) and csv rows."""
    lines: list[str] = []
    vals: list[dict[str, Any]] = []
    for b in BASES:
        t = country_table(ey, b)
        head = ["deployment", "country", "target sites", *[c for c, _s, _m in COUNTRY_LINES]]
        rows = [[int(r["deploy"]), r["country"], int(r["n_targets"]), *[_p(r[c]) for c, _s, _m in COUNTRY_LINES]]
                for r in t.to_dict("records")]
        lines += [f"#### {year_label(ey.year)} · {b.upper()} (coverage %; SW uses its own kriging center, the same under both predictors)", "",
                  *cr._table(head, rows)]
        for r in t.to_dict("records"):
            vals += [cr._val("country", ey.year, ADMIN, b, f"cov|{c}", r[c], "", r["country"], "", str(int(r["deploy"])))
                     for c, _s, _m in COUNTRY_LINES]
    return lines, vals


SHORT_TEXT: dict[str, str] = {  # the paper's table; the full wording and the decision rules go to the supplement
    "E1": r"\GapCal{} nominal, countries of EEA 2024 held out",
    "E2": r"\GapCal{} nominal, countries of EEA 2025 held out",
    "E3": r"Split CP not nominal, both years",
    "E4": r"\GapCal{} covers at least 89\% of all readings pooled, both years",
    "E5": r"No opponent nominal and with an interval score significantly below that of \GapCal{}",
    "E6": r"SW against \GapCal{}: coverage, interval-score ratio (reported, not a prediction)",
    "E7": r"\GapCal{}-R: at least 80\% of the countries at 90\% coverage, more than \GapCal{}",
    "E8": r"Density deficit ranks the countries by the coverage of Split CP ($\rho\ge{rho}$)",
    "E9": r"Coverage when calibration precedes the test block, EEA 2024 (reported, not a prediction)",
    "E10": r"HCP-R$^{\dagger}$: interval score above that of \GapCal{}",
}
OUTCOME = {"holds": "holds", "fails": "fails", "report only": "reported", "undetermined": "undecided"}


def _tex_escape(s: str) -> str:
    return s.replace("%", r"\%").replace("—", "--")


def prediction_tex(results: Sequence[EResult], verdict: str, frozen: dict[str, Any], stamp: str) -> list[str]:
    """tab_eea_predictions.tex: Prediction, Outcome, Result (layout of tab_predictions.tex)."""
    rho = frozen["predictions_text"].get("E8", {}).get("criterion", {}).get("rho_min", RHO_MIN)
    out = [stamp, r"\begin{tabular}{@{}p{0.50\columnwidth}lp{0.27\columnwidth}@{}}", r"\toprule",
           r"Prediction & Outcome & Result \\", r"\midrule"]
    for r in results:
        text = SHORT_TEXT[r.key].replace("{rho}", f"{float(rho):g}")
        out.append(f"{r.key}: {text} & {OUTCOME.get(r.status, r.status)} & {_tex_escape(r.short)} \\\\ "
                   f"% status {r.status}")
    out += [r"\bottomrule", r"\end{tabular}",
            (f"% reading: {verdict}; results: year 2024; 2025 (E1, E2: KRG / LR; E3, E8: KRG / LR per year; E4, E7: "
             "KRG; E5: opponents nominal, compared and significantly narrower than GapCal (opponents nominal and "
             "compared), KRG / LR per year; E6: SW mean coverage %, SW / GapCal ratio [95% CI], KRG; E10: ratio to "
             "GapCal, KRG, [95% CI]; E9: GapCal KRG / LR under rule R)")]
    return out


def comparison_tex(data: dict[str, EeaYear], cmps: dict[str, dict[tuple[str, str], dict[str, float]]],
                   stamp: str) -> list[str]:
    """tab_eea.tex: rows of tab_admin.tex (without the ours group) x years x (Cov., <85, Ratio), KRG and LR panels."""
    ys = list(data)
    nb = len(ys)
    ncol = 1 + 3 * nb
    out = [stamp]
    hits = [f"{year_label(y)} {s.key} ({s.method}/{s.score}, base {s.used_base(b)})"
            for y in ys for b in BASES for s in ROWS
            if (rec := cmps[y].get((s.key, s.used_base(b)))) is not None and v3._unjudged(rec)]
    out.append(f"% not compared on interval score (unbounded > {100 * vo.INF_SHARE_MAX:.0f}% or no finite interval "
               f"score; Ratio --, Cov. not bold): {'; '.join(dict.fromkeys(hits)) if hits else 'none'}")
    out += [rf"\begin{{tabular}}{{@{{}}l*{{{3 * nb}}}{{r}}@{{}}}}", r"\toprule",
            " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{year_label(y)} ({len(data[y].yd.units)})}}" for y in ys)
            + r" \\", " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(nb)),
            "Method & " + " & ".join([r"Cov.", r"$<$85", "Ratio"] * nb) + r" \\", r"\midrule"]
    for j, b in enumerate(BASES):
        if j:
            out.append(r"\midrule")
        out.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{e20r.PANEL[b]}}}}} \\")
        prev = None
        for spec in ROWS:
            if prev is not None and spec.cls != prev:
                out.append(r"\midrule")
            prev = spec.cls
            label = spec.label + (pt.LR_MARK if spec.pred == "lr" and b != "lr" else "")
            vals: list[str] = []
            for y in ys:
                rec = cmps[y].get((spec.key, spec.used_base(b)))
                ok = rec is not None and float(rec.get("n_deploy", 0.0)) > 0
                vals += [v3._cov(pd.Series(rec)) if ok else "--", pt.pct0(rec["below85"]) if ok else "--",
                         v3._ratio(pd.Series(rec), spec.key == "gapcal") if ok else "--"]
            out.append(f"{label} & " + " & ".join(vals) + rf" \\ % {spec.method} {spec.score} [{spec.group}]")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


# ----------------------------------------------------------------------------- report: outputs


def _criterion_text(c: dict[str, Any]) -> str:
    return str(c.get("rule", c.get("kind", "")))


def write_report(frozen: dict[str, Any], frozen_path: Path, frozen_sha: str, data: dict[str, EeaYear],
                 checks: cr.Checks, fatal: Sequence[str], banners: Sequence[str], out_dir: Path, tables_dir: Path,
                 command: str) -> list[Path]:
    """Write the markdown, the long csv, the .sha256 file and the two tables; return the written paths."""
    results, verdict = judge(frozen, data)
    e1 = next((r.status for r in results if r.key == "E1"), "undetermined")
    stamp = (f"% generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} by: {command}"
             + ("; " + "; ".join(b.replace("*", "") for b in banners) if banners else ""))
    lines = [f"# E23 external confirmation (EEA): **{verdict}** (E1 {e1})", ""]
    lines += [*banners, ""] if banners else []
    lines += ["| # | prediction (frozen text) | criterion (frozen) | result | holds or not |", "|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.key} | {r.text} | {_criterion_text(frozen['predictions_text'][r.key]['criterion'])} | "
                     f"{r.short or '—'} | **{r.status}** |")
    lines += ["", f"- Frozen file `{_rel(frozen_path)}`, sha256 `{frozen_sha}`, frozen at {frozen['created']}.",
              f"- Methods: GapCal = `{GAPCAL.variant}` (group `{GAPCAL.admin_group}`); GapCal-R = `{GAPCAL_R}` (code/e18_family.py).",
              f"- Generated {datetime.now(UTC).astimezone().isoformat(timespec='seconds')}; command: `{command}`.", "",
              "## Reading (frozen text)", "", *(f"- {s}" for s in frozen["reading"]), ""]
    lines += ["## Checks", "", (f"Passed {len(checks.ok)} items (sha256 of the data, the manifests and their entries, the E8 predictions, the design and the code; "
              "the data sha256 recorded in each block's config.json equals the frozen value of its year; all output files are newer than the freeze time)."),
              "Imported modules that differ from the freeze (warning only): " + ("; ".join(checks.warnings) if checks.warnings else "none") + ".", ""]
    lines += ["## Completeness", ""]
    lines += [f"{i + 1}. {s}" for i, s in enumerate(fatal)] if fatal else [
        (f"Complete: {', '.join(str(len(ey.yd.units)) for ey in data.values())} leave-one-country-out deployments per year, the groups `e17fam`, `heavy`, `cheap` and GapCal-R "
         "all complete, on every deployment the variants the criteria need and every row of the tables present with the right number of targets, an E8 prediction for every "
         "country, the reference row of GapCal-R identical to the output of `e17fam`, all 5 segments of rule R complete and the time check passed, no failure records.")]
    lines += ["", "## Comparison of the methods (report only, frozen rule)", "",
              ("Rows = the methods of tab_admin.tex that are in the table and not in group "
               "`ours`; coverage is the mean over deployments (countries), the 95% CI is the t "
               "interval; nominal = mean ≥ 89% and upper end ≥ 90%; unbounded = mean over "
               "deployments of the share of pairs with unbounded intervals, and interval "
               "scores are not compared when it is > 5%; ratio = deployment by deployment, "
               "interval score of this method ÷ that of GapCal, t interval of the logs, "
               "exponentiated; deployments whose target sets differ between the cheap or heavy "
               "group and GapCal do not enter the pairing; coverage pooled over readings = all "
               "readings taken together."), ""]
    csv_rows: list[dict[str, Any]] = [v for r in results for v in r.values]
    csv_rows.append(cr._val("reading", "", "", "", "verdict", verdict))
    cmps: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    for y, ey in data.items():
        cmps[y] = comparison(ey)
        cl, cv = comparison_lines(ey, cmps[y])
        lines += cl
        csv_rows += cv
        ex = sorted(ey.excluded)
        lines += ["Deployments excluded from the pairing: " + (", ".join(f"#{d}" for d in ex) if ex else "none") + ".", ""]
    lines += ["## Coverage by country", ""]
    for ey in data.values():
        cl, cv = country_lines(ey)
        lines += cl
        csv_rows += cv
    lines += ["## Numbers of E1–E10", ""]
    for r in results:
        lines += [f"### {r.key}: **{r.status}**", "", f"Frozen text: {r.text}", "",
                  f"Criterion: {_criterion_text(frozen['predictions_text'][r.key]['criterion'])}", "",
                  *(f"- {s}" for s in r.lines), ""]
    lines += ["## Inputs", ""]
    for y, ey in data.items():
        for label, gr in all_groups(ey):
            lines.append(f"- {year_label(y)} · `{label}`: {len(gr.dirs)} block directories, paths "
                         + ", ".join(f"`{_rel(p)}`" for p in gr.paths)
                         + f"; {len(gr.deploys.get(ADMIN, set()))} deployments; rows outside leave-one-country-out, not tabulated: {gr.dropped}.")
        lines += [f"- {year_label(y)} · inputs of the coverage pooled over readings: {n}" for n in ey.notes]
    out_dir.mkdir(parents=True, exist_ok=True)
    md, csv, sha = (out_dir / f"E23_conf_report{s}" for s in (".md", ".csv", ".sha256"))
    lines += ["", f"The sha256 of this file and of `{csv.name}` are in `{sha.name}` (same stem).", ""]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(csv_rows, columns=["entry", "year", "split", "base", "source", "method", "score", "predictor",
                                    "metric", "value"]).to_csv(csv, index=False, float_format="%.6g")
    tables_dir.mkdir(parents=True, exist_ok=True)
    t1, t2 = tables_dir / "tab_eea.tex", tables_dir / "tab_eea_predictions.tex"
    t1.write_text("\n".join(comparison_tex(data, cmps, stamp)) + "\n", encoding="utf-8")
    t2.write_text("\n".join(prediction_tex(results, verdict, frozen, stamp)) + "\n", encoding="utf-8")
    text = "".join(f"{cr.sha256_file(p)}  {p.name}\n" for p in (md, csv))
    sha.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return [md, csv, sha, t1, t2]


def run_report(args: argparse.Namespace, command: str) -> int:
    """report subcommand.

    Returns:
        0 written; 1 incomplete (nothing written); 2 refused (bad arguments, a sha256 or time that does not match).
    """
    try:
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    if frozen.get("schema") != SCHEMA:
        logger.error("%s is not a frozen file of this script (schema %r)", args.frozen, frozen.get("schema"))
        return 2
    frozen_sha = cr.sha256_file(args.frozen)
    sys.stdout.write(f"frozen {frozen_sha}  {args.frozen}  created {frozen['created']}\n")
    if args.expect_frozen_sha256 and args.expect_frozen_sha256 != frozen_sha:
        logger.error("frozen file sha256 %s != expected %s", frozen_sha, args.expect_frozen_sha256)
        return 2
    test = bool(frozen.get("test_only"))
    if (test or args.allow_incomplete) and any(under(p, top) for p in (args.out_dir, args.tables_dir)
                                               for top in ("evidence", "paper")):
        logger.error("--allow-incomplete or a test frozen file: outputs may not be written under evidence/ or paper/")
        return 2
    checks = verify_files(frozen)
    if checks.errors:
        for s in checks.errors:
            logger.error("verification: %s", s)
        logger.error("a recorded sha256 differs (%d items): no conclusion, nothing written", len(checks.errors))
        return 2
    data: dict[str, EeaYear] = {}
    for spec in frozen["years"]:
        data[str(spec["year"])] = load_eea_year(spec, frozen["groups"], args.runs_root, args.family_root,
                                                frozen.get("r_tags", R_TAGS))
    for y, ey in data.items():
        for label, gr in all_groups(ey):
            checks.errors += [f"{y} · `{label}`: {s}" for s in cr.config_problems(gr, ey.spec["data_sha256"], DATASET)]
        checks.errors += [f"{y}: {s}" for s in cr.time_problems(all_paths(ey), float(frozen["created_epoch"]))]
    if checks.errors:
        for s in checks.errors:
            logger.error("verification: %s", s)
        logger.error("verification failed (%d items): no conclusion, nothing written", len(checks.errors))
        return 2
    fatal = [s for ey in data.values() for s in completeness(ey)]
    if fatal and not args.allow_incomplete:
        for s in fatal:
            logger.error("missing: %s", s)
        logger.error("incomplete (%d items): nothing written, no conclusion", len(fatal))
        return 1
    banners = ([f"{INCOMPLETE_BANNER}: {len(fatal)} item(s) missing (dry-run output of `--allow-incomplete`). The numbers below represent only the deployments present."]
               if fatal else [])
    if args.allow_incomplete and not fatal:
        banners.append(f"{INCOMPLETE_BANNER}: `--allow-incomplete` was used (complete this time, still treated as a dry run).")
    if test:
        banners.append(TEST_BANNER)
    paths = write_report(frozen, args.frozen, frozen_sha, data, checks, fatal, banners, args.out_dir, args.tables_dir,
                         command)
    logger.info("report written: %s", ", ".join(_rel(p) for p in paths))
    return 0


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        freeze: 0 written, 2 refused; report: 0 written, 1 incomplete, 2 refused.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="freeze E1-E10 and the sha256 of the inputs before the run")
    f.add_argument("--out", type=Path, default=Path("evidence/E23_frozen.json"))
    f.add_argument("--manifest", default=MANIFEST)
    f.add_argument("--test-only", action="store_true", help="test freeze (marked; not under evidence/ or paper/)")
    f.add_argument("--test-data-dir", action="append", default=[], metavar="YEAR=DIR",
                   help="data directory whose npz the stand-in runs record (e.g. eea2024=data_e23/dry2024)")
    f.add_argument("--test-created", default="", metavar="ISO_TIME")
    r = sub.add_parser("report", help="E1-E10 from the pulled run and the local GapCal-R outputs")
    r.add_argument("--frozen", type=Path, default=Path("evidence/E23_frozen.json"))
    r.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    r.add_argument("--family-root", type=Path, default=FAMILY_ROOT)
    r.add_argument("--out-dir", type=Path, default=Path("evidence"))
    r.add_argument("--tables-dir", type=Path, default=Path("paper/tables/v3"))
    r.add_argument("--expect-frozen-sha256", default="")
    r.add_argument("--allow-incomplete", action="store_true", help="dry run only; marked, not under evidence/ or paper/")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/e23_conf_report.py", *(argv if argv is not None else sys.argv[1:])])
    if args.cmd == "freeze":
        bad = [s for s in args.test_data_dir if "=" not in s]
        if bad:
            logger.error("--test-data-dir expects YEAR=DIR, got %s", bad)
            return 2
        return run_freeze(args, command)
    return run_report(args, command)


if __name__ == "__main__":
    sys.exit(main())
