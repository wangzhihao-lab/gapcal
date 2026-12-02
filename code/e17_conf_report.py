"""E17 confirmation stage: freeze M* and the predictions before the run, then read the run mechanically.

plan/E17_design.md sections 3, 3.1 and 4 (P1-P8 and the reading, written before the confirmation run; P9, the
interval score of M* against the published group conformal baseline hcp_jk of the e17fam group, was added after the
development stage and before the freeze and does not enter the overall reading);
cloud/RUNBOOK.md section 19 (outputs runs/e17_conf/y<year>/<group>/<block> and runs/e17_conf/aurn2024/<group>/<block>,
groups ours, e17geo, cheap, heavy, e17fam). Nothing is run; this script only hashes files and reads stored outputs.

The confirmation "years" are 2024 and 2022 (AQS, dataset aqs_pm25, leave-one-state-out, synthetic cluster and
isolated 10-19 in 2024) and the label aurn2024 (AURN 2024, dataset aurn_pm25, leave-one-region-out 1000-1011,
synthetic cluster, isolated and random 30-39; plan/E17_conf_inputs_aurn.md). With aurn2024, P3 is judged as written
(M* nominal on the AURN leave-one-region cells, KRG and LR) and reported as it is; it does not enter the overall
reading, which reads P1 and P2 only (the 4 AQS cells). The AURN synthetic gaps and the opponents go into the
report-only comparison table, and the AURN SCP-b predictions are compared with the actual SCP-b coverage (Spearman
rho, mean difference) report-only, without P8's thresholds (P8 is written for AQS). Without aurn2024, P3 is "not done".

``freeze`` (before the machine is started): writes one JSON file with M* (pool, variant on the administrative gaps,
variant and source group on the synthetic gaps), the text of P1-P9 with M* filled in and their numeric criteria, the
reading of section 4 word for word, the confirmation years of --years (default 2024 2022 aurn2024: admin_units.csv,
number of states or regions, dataset, frozen data sha256, synthetic gaps), whether aurn2024 is among them, the groups
of the run, and the sha256 of the selection result (md and csv), the prediction files (one per year), the split
manifests (splits/e17_conf_SHA256SUMS.txt and splits/e17_conf_fam_SHA256SUMS.txt; with aurn2024 also
splits/e17_conf_aurn_SHA256SUMS.txt; every entry is verified first) and the code files. The frozen AURN data sha256
is the value of plan/E17_conf_inputs_aurn.md (the freeze checks that the plan still carries it) and must equal the
manifest's line. Refuses to overwrite; prints the sha256 of the frozen file.

``report`` (after the run is pulled):
1. Verification (exit 2, nothing written): the prediction files, the manifests (and every entry in them) and the
   selection files still have their frozen sha256 (code files: warning only, listed); every block's config.json
   records the frozen data sha256 of its year (any key ``<dataset>.npz`` with a 64-hex value, e.g.
   environment.input_sha256 or environment.clean_npz_sha256); every file under the group directories is newer than
   the freeze time.
2. Completeness (exit 1, nothing written, unless --allow-incomplete): per year, the leave-one-state (region)
   deployments of every frozen group equal admin_units.csv (46 in 2024, 42 in 2022, 12 in aurn2024) with the frozen
   count; the synthetic gaps of the year (2024: cluster and isolated 10-19; aurn2024: cluster, isolated and random
   30-39) for every group except e17fam; on every deployment of a
   (group, split) every (variant x base) or (method, score, predictor) seen there, the variants P1-P9 need (P9:
   hcp_jk in e17fam on the administrative split, unless the frozen file predates P9), and the
   target count of admin_units.csv; a SCP-b prediction for every state and base; no failures.csv row.
   --allow-incomplete marks the outputs "INCOMPLETE, not a conclusion" and refuses to write under evidence/.
3. Numbers as in code/e17_select.py: per-deployment rows by e11_vs_opponents.e11_frame / opponent_frame (gp rows of
   the heavy group repeated under both bases); coverage of a cell = mean of the per-deployment pooled coverages with
   the t 95% interval; nominal = e11_dev._nominal (mean >= 89% and t 95% upper >= 90%, at least 2 deployments);
   share of deployments below 85%; paired per-deployment interval-score ratio as a geometric mean with the t 95%
   interval of the logs (e13_admin_report.geo_interval); deployments whose target sets differ between M* and the
   opponent runs (e11_vs_opponents.target_set_check) are left out of the pairing of the cheap and heavy groups.
   alpha = 0.1 (the drivers' level).
4. P1-P9 judged as frozen (a prediction the frozen file lacks is not judged and is named once), the overall reading
   (4 cells / 3 cells / 2 or fewer) in the words of section 4, the report-only AURN prediction check (with aurn2024), and a report-only comparison table (year x split x base, every
   method found in the outputs, ratio to M*).

Outputs of report: --out (markdown), the same stem .csv (long table) and .sha256 (sha256 of both, also printed).

Test-only options (smoke tests on stand-in outputs; outputs are marked and may not be written under evidence/):
freeze --test-only, --test-year YEAR=UNITS_CSV,DATA_SHA256,N_STATES[,synth] (YEAR aurn2024 gives an AURN year),
--test-created ISO_TIME, --manifests;
report --test-group-dir YEAR:GROUP=PATH.

Run (from the project root):
    freeze, once M* is fixed (example: M* = fam-f01-global):
    .venv/bin/python -I code/e17_conf_report.py freeze --mstar-pool fam \
    --mstar-variant gam_t_global_f01 --mstar-synth-variant gam_t_global --mstar-synth-source ours \
    --selection evidence/E17_dev_selection.md --predictions evidence/E17_conf_predictions_y2024.csv \
    evidence/E17_conf_predictions_y2022.csv evidence/E17_conf_predictions_aurn2024.csv --years 2024 2022 aurn2024 \
    --groups ours cheap heavy e17fam --out evidence/E17_frozen.json
    report, once runs/e17_conf is pulled and verified (--years defaults to every year of the frozen file):
    .venv/bin/python -I code/e17_conf_report.py report \
    --frozen evidence/E17_frozen.json --runs runs/e17_conf --out evidence/E17_conf_report.md


"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shlex
import sys
from collections.abc import Iterator, Sequence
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

import e10_local as e10
import e11_dev as e11
import e11_vs_opponents as vo
import e12_deficit_index as edi
import e12_report as e12r
import e13_admin_report as e13r
import uk_e7_report as er

__all__ = ["AURN", "CONF_YEARS", "GROUPS", "MStar", "Profile", "YearSpec", "build_frozen", "judge", "load_year", "main",
           "profile", "run_freeze", "run_report"]

logger = logging.getLogger(__name__)

NAN = float("nan")
TOL = 1e-12
SCHEMA = "e17_frozen/1"
ALPHA = e11.ALPHA
BASES: tuple[str, ...] = tuple(e11.BASES)  # krg, lr
KRG = "krg"
DATASET = "aqs_pm25"
ADMIN_SCHEME = e13r.ADMIN_SCHEME  # "cluster"
ADMIN_BASE = e13r.ADMIN_BASE  # 1000
SYNTH_SCHEMES = ("cluster", "isolated")
SYNTH_DEPLOYS: tuple[int, ...] = tuple(range(10, 20))
SPLITS = ("admin", "cluster", "isolated")
SPLIT_NAMES = {"admin": "leave-one-state-out", "cluster": "cluster", "isolated": "isolated", "random": "random"}
GROUPS = ("ours", "e17geo", "cheap", "heavy", "e17fam")
OURS_FORMAT = ("ours", "e17geo", "e17fam")  # targets.csv drivers (e12_ours.py, e17_dev.py)
OPP_SOURCE = {"cheap": "e7", "heavy": "heavy"}  # metrics.csv drivers and their e11_vs_opponents source name
SCP_B = "loo_global_sc"
OLD_MAIN = "gam_nt_global"
SW = e13r.SW_SNAP  # sw_snap_global
SNAP = vo.SNAP_PREDICTOR  # gp
P8_VERSION = "network"
P8_COLUMN = f"pred_{SCP_B}"
RHO_MIN = 0.6
MEAN_DIFF_MAX = 0.03
LOW = e11.LOW_DEPLOY  # 0.85
CAND_RE = re.compile(r"^gam_t_(global|match)_(f01|o25|o50|o75)$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_MANIFESTS = ("splits/e17_conf_SHA256SUMS.txt", "splits/e17_conf_fam_SHA256SUMS.txt")
AURN = "aurn2024"  # the AURN 2024 "year" label (cloud/make_jobs.py E17C_AURN)
AURN_MANIFEST = "splits/e17_conf_aurn_SHA256SUMS.txt"
AURN_INPUTS_PLAN = "plan/E17_conf_inputs_aurn.md"  # where the frozen AURN data sha256 is written
CODE_FILES = ("code/e17_dev.py", "code/e12_ours.py", "code/e11_dev.py", "code/e7_common.py", "code/e12_opponents.py",
              "code/e13_admin.py", "code/e17_conf_report.py")
INCOMPLETE_BANNER = "**INCOMPLETE, not a conclusion**"
TEST_BANNER = "**Uses test-only parameters or a test frozen file, not a conclusion**"


@dataclass(frozen=True)
class Profile:
    """What a confirmation year label means: network, dataset, name of the administrative split, synthetic gaps.

    Attributes:
        network: "AQS" or "AURN".
        dataset: Dataset name in the outputs (aqs_pm25, aurn_pm25).
        admin_name: Name of the administrative split in the report (leave-one-state-out, leave-one-region-out).
        unit_word: The administrative unit (state, region).
        synth_schemes: Synthetic hold-out schemes of the year (when it has synthetic gaps).
        synth_deploys: Synthetic deployments.
    """

    network: str
    dataset: str
    admin_name: str
    unit_word: str
    synth_schemes: tuple[str, ...]
    synth_deploys: tuple[int, ...]


AQS_PROFILE = Profile("AQS", DATASET, "leave-one-state-out", "state", SYNTH_SCHEMES, SYNTH_DEPLOYS)
AURN_PROFILE = Profile("AURN", "aurn_pm25", "leave-one-region-out", "region", ("cluster", "isolated", "random"), tuple(range(30, 40)))


def profile(year: str) -> Profile:
    """Profile of a year label: labels starting with "aurn" are AURN, every other label is AQS."""
    return AURN_PROFILE if str(year).startswith("aurn") else AQS_PROFILE


def year_display(year: str) -> str:
    """"AQS 2024", "AURN 2024"."""
    y = str(year)
    return f"{profile(y).network} {y.removeprefix('aurn')}"


def split_name(year: str, split: str) -> str:
    """Name of a split in the report: leave-one-state-out / leave-one-region-out for admin, else cluster,
    isolated, random."""
    return profile(year).admin_name if split == "admin" else SPLIT_NAMES[split]


def run_tag(year: str) -> str:
    """Directory of a year under --runs: y<year> for four-digit years, the label itself otherwise (aurn2024)."""
    return f"y{year}" if str(year).isdigit() else str(year)


@dataclass(frozen=True)
class YearSpec:
    """One confirmation year: the frozen inputs the report checks against.

    Attributes:
        year: "2024", "2022", "aurn2024" (or a test year).
        units: admin_units.csv of the leave-one-state splits (geometric pool).
        n_admin: Number of states (deployments) expected.
        synth: The synthetic cluster and isolated gaps 10-19 were run on this year.
        data_key: Path of the real data file in the manifest ("" for a test year).
        data_sha256: Frozen sha256 of the year's clean/aqs_pm25.npz.
    """

    year: str
    units: str
    n_admin: int
    synth: bool
    data_key: str
    data_sha256: str

    @property
    def profile(self) -> Profile:
        """The year label's profile."""
        return profile(self.year)


CONF_YEARS: dict[str, YearSpec] = {
    "2024": YearSpec("2024", "splits/e17_conf_y2024_admin/admin_units.csv", 46, True,
                     "data_e17/y2024/clean/aqs_pm25.npz",
                     "69c41647c569bf9ff0219ef6c34cea65d6c35bddbd067be62b9a4e6bc7432efc"),
    "2022": YearSpec("2022", "splits/e17_conf_y2022_admin/admin_units.csv", 42, False,
                     "data_e17/y2022/clean/aqs_pm25.npz",
                     "f96736be6a5361c7df2c65d57c96451c4a68c92a6d678d2bb557e9024d51cfae"),
    AURN: YearSpec(AURN, "splits/e17_conf_aurn2024_admin/admin_units.csv", 12, True,
                   "data_e17/aurn2024/clean/aurn_pm25.npz",
                   "c7aacc6dfb663be2920d345373a8bfd428e1cee5de48b6f104ed2f556797bad5"),
}  # plan/E17_conf_inputs.md sections 1-3; 2024 is the primary year (P1, P4), 2022 the second (P2); AURN 2024:
# plan/E17_conf_inputs_aurn.md sections 2-4 (P3)


def year_profile(y: dict[str, Any]) -> Profile:
    """Profile of a year entry of the frozen file (the recorded dataset and synthetic gaps when present)."""
    base = profile(y["year"])
    return Profile(y.get("network", base.network), y.get("dataset", base.dataset), base.admin_name, base.unit_word,
                   tuple(y.get("synth_schemes", base.synth_schemes)),
                   tuple(int(d) for d in y.get("synth_deploys", base.synth_deploys)))


@dataclass(frozen=True)
class MStar:
    """The frozen method.

    Attributes:
        pool: fam or geo (administrative pool rule).
        variant: Variant name on the administrative gaps (e17_dev.py naming, e.g. gam_t_global_f01).
        synth_variant: Variant name on the synthetic gaps.
        synth_source: Group whose outputs give the synthetic numbers (ours or e17geo).
    """

    pool: str
    variant: str
    synth_variant: str
    synth_source: str

    @property
    def admin_group(self) -> str:
        """Group of the administrative numbers: e17fam for the fam pool, e17geo for the geo pool."""
        return "e17fam" if self.pool == "fam" else "e17geo"

    @property
    def label(self) -> str:
        """pool-floor-calibration as in plan/E17_design.md 2.1 (variant itself if it is not a candidate name)."""
        m = CAND_RE.match(self.variant)
        return f"{self.pool}-{m.group(2)}-{m.group(1)}" if m else f"{self.pool}-{self.variant}"


# ----------------------------------------------------------------------------- small helpers


def sha256_file(path: Path) -> str:
    """sha256 of a file, read in chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path | str) -> str:
    """Path relative to the project root when inside it, else absolute."""
    q = Path(p)
    q = q if q.is_absolute() else (Path.cwd() / q)
    try:
        return str(q.resolve().relative_to(ROOT))
    except ValueError:
        return str(q.resolve())


def resolve(p: str) -> Path:
    """A stored path back to a filesystem path (relative ones against the project root)."""
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def under_evidence(p: Path) -> bool:
    """The path lies under the project's evidence/ directory."""
    q = p if p.is_absolute() else Path.cwd() / p
    return q.resolve().is_relative_to((ROOT / "evidence").resolve())


def read_manifest(path: Path) -> list[tuple[str, str]]:
    """(sha256, path) lines of a shasum -a 256 manifest.

    Raises:
        ValueError: On a line that is not "<64 hex>  <path>".
    """
    out: list[tuple[str, str]] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        sha, _sep, name = line.partition("  ")
        if not HEX64.match(sha) or not name:
            raise ValueError(f"{path}: not a sha256 manifest line: {line!r}")
        out.append((sha, name.lstrip("*")))
    return out


def manifest_problems(path: Path) -> list[str]:
    """Entries of a manifest whose file is missing or has another sha256 (paths relative to the project root)."""
    bad: list[str] = []
    for sha, name in read_manifest(path):
        f = resolve(name)
        if not f.is_file():
            bad.append(f"{name}: missing")
        elif sha256_file(f) != sha:
            bad.append(f"{name}: sha256 differs from {path}")
    return bad


def iter_npz_shas(obj: Any, key: str = DATASET + ".npz") -> Iterator[str]:
    """Every value stored under the key ``aqs_pm25.npz`` anywhere in a parsed config.json."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and isinstance(v, str):
                yield v
            else:
                yield from iter_npz_shas(v, key)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_npz_shas(v, key)


def _pct(v: float, nd: int = 1) -> str:
    return "—" if v is None or not math.isfinite(v) else f"{100 * v:.{nd}f}"


def _r(v: float, nd: int = 3) -> str:
    return "—" if v is None or not math.isfinite(v) else f"{v:.{nd}f}"


def _table(head: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(x) for x in r) + " |" for r in rows), ""]


# ----------------------------------------------------------------------------- predictions written in advance

# plan/E17_design.md section 4, word for word; {M} is M*, {y1} the primary year (2024), {y2} the second (2022).
P_TEMPLATES: dict[str, str] = {
    "P1": "P1 (main): {M} is nominal on AQS {y1} leave-one-state-out (mean deployment coverage ≥ 89% and upper end of the t 95% interval ≥ 90%), with both KRG and LR.",
    "P2": "P2: {M} is nominal on AQS {y2} leave-one-state-out, both predictors.",
    "P3": "P3: {M} is nominal on AURN 2024 leave-one-region-out, both predictors.",
    "P4": "P4: {M} is nominal on the cluster and isolated hold-outs of AQS {y1}, both predictors.",
    "P5": "P5: SCP-b is not nominal on leave-one-state-out of AQS in either year; the mean coverage of the former main method `gam_nt_global` in these two cells is below that of {M}.",
    "P6": "P6: SW is nominal on leave-one-state-out of AQS in both years; the interval score of {M} is below that of SW (lower end of the 95% interval of the paired ratio 'SW ÷ M*' > 1).",
    "P7": "P7 (report only): share of deployments with coverage below 85%, for {M} and for SW.",
    "P8": ("P8 (diagnosis): with the 2023 slope and the geometry of the "
           "new year, the coverage of SCP-b in every state is predicted "
           "before the machine is started; its rank correlation with the "
           "actual coverage is ≥ 0.6 and the difference of the means ≤ 3 "
           "points (the two AQS years computed separately)."),
    # P9 was added by the authors after the development stage and before the freeze (plan/E17_design.md
    # section 4 carries the same sentence and says when and knowing what it was written); it does not enter the
    # overall reading.
    "P9": ("P9 (added on 2026-11-13 after the end of the development "
           "stage and before the freeze; not part of the criterion of "
           "'confirmation passed'): the interval score of {M} is below "
           "that of the published grouped conformal baseline `hcp_jk` "
           "(residuals of the other states held out as whole blocks, "
           "states weighted equally, an atom of 1/(K+1) at +∞, no scale): "
           "on leave-one-state-out of AQS in both years, the lower end of "
           "the 95% interval of the paired ratio 'hcp_jk ÷ M*' > 1 (KRG). "
           "The coverage of `hcp_jk` is reported as it is."),
}
P_KEYS: tuple[str, ...] = tuple(P_TEMPLATES)  # report order
HCP = "hcp_jk"  # the published group conformal baseline of P9 (e17_dev.py, e17fam group)
P9_READING = "P9 fails: the paper cannot write that M* is narrower than the grouped conformal baseline, and the method contribution is narrowed accordingly; for the authors to decide."
READING: tuple[str, ...] = (
    "'Confirmation passed' = P1 and P2 both hold (all 4 cells, AQS two years × two predictors, nominal). Whether P3–P8 hold is reported as it is.",
    "Nominal in 3 of 4 cells: the paper writes 'nominal in 3 of 4 cells' and limits the claim to 'close to nominal'; how to write it is for the authors to decide.",
    "2 cells or fewer: confirmation failed. The paper cannot claim that M* keeps coverage in administrative gaps; switch to 'diagnosis plus evaluation' or change the topic; for the authors to decide.",
    "In no case may the variant, the lower limit or the criterion be changed after the confirmation results have been seen.",
    P9_READING,
)
VERDICTS = ("confirmation passed", "nominal in 3 of 4 cells", "confirmation failed")


P3_NOT_DONE = "AURN 2024 is not among the frozen years (the --years of freeze has no aurn2024); write 'not done', not counted as a failure"


def p_criteria(y1: str, y2: str, aurn: str | None = None) -> dict[str, dict[str, Any]]:
    """The numeric criteria of P1-P9 (what the report computes), years filled in.

    Args:
        y1: Primary AQS year (P1, P4).
        y2: Second AQS year (P2).
        aurn: The AURN year label when it is frozen (P3 judged, report only); None: P3 is "not done".

    Returns:
        Criterion per prediction.
    """
    yrs = [y1, y2]
    p3: dict[str, Any] = ({"kind": "not_done", "reason": P3_NOT_DONE} if aurn is None else
                          {"kind": "nominal", "method": "mstar", "cells": [[aurn, "admin", b] for b in BASES],
                           "verdict": False,
                           "rule": ("M* nominal on the AURN 2024 leave-one-region-out cells, KRG and LR (mean >= 89% "
                                    "and t 95% upper >= 90%); reported as it is, not part of the overall reading "
                                    "('confirmation passed' reads P1 and P2 only)")})
    return {
        "P1": {"kind": "nominal", "method": "mstar", "cells": [[y1, "admin", b] for b in BASES]},
        "P2": {"kind": "nominal", "method": "mstar", "cells": [[y2, "admin", b] for b in BASES]},
        "P3": p3,
        "P4": {"kind": "nominal", "method": "mstar_synth", "cells": [[y1, s, b] for s in SYNTH_SCHEMES for b in BASES]},
        "P5": {"kind": "p5", "years": yrs, "bases": list(BASES), "scp_b": {"group": "ours", "variant": SCP_B},
               "old_main": {"group": "ours", "variant": OLD_MAIN},
               "rule": ("SCP-b not nominal in every year x base; gam_nt_global deployment mean coverage < M* deployment "
                        "mean coverage (strict) in every year x base")},
        "P6": {"kind": "p6", "years": yrs, "bases": list(BASES),
               "sw": {"group": "heavy", "method": SW, "score": "abs", "predictor": SNAP}, "ratio_base": KRG,
               "rule": ("SW nominal in every year x base (its gp rows are the same under both bases); paired "
                        "per-deployment interval-score ratio SW / M* (KRG), geometric mean with the t 95% interval of "
                        "the logs, lower end > 1 (strict) in every year")},
        "P7": {"kind": "report", "years": yrs, "bases": list(BASES), "threshold": LOW,
               "rule": "share of deployments with coverage < 85%, M* and SW, leave-one-state, every year x base"},
        "P8": {"kind": "p8", "years": yrs, "bases": list(BASES), "prediction_column": P8_COLUMN,
               "version": P8_VERSION, "actual": {"group": "ours", "variant": SCP_B}, "rho_min": RHO_MIN,
               "mean_diff_max": MEAN_DIFF_MAX,
               "rule": ("per year x base over the states with both numbers: Spearman rho(predicted, actual) >= 0.6 "
                        "and |mean predicted - mean actual| <= 0.03 (coverage as a fraction)")},
        "P9": {"kind": "p9", "years": yrs, "bases": list(BASES), "hcp": {"group": "e17fam", "variant": HCP},
               "ratio_base": KRG,
               "rule": ("paired per-deployment interval-score ratio hcp_jk / M* on the leave-one-state-out cells "
                        "(KRG; both taken from their own targets.csv, paired by deployment, no deployment left out, "
                        "as in the comparison table; computed as P6's SW / M*: ratio(), geometric mean with the t 95% "
                        "interval of the logs), lower end > 1 (strict) in every AQS year (2 years; a year without "
                        "numbers makes P9 undecidable); hcp_jk coverage (deployment mean, t 95% interval, nominal, "
                        "share of deployments below 85%) reported for both bases, not judged; AURN 2024 not used; "
                        "added after the development stage and before the freeze, not part of the overall reading "
                        "('confirmation passed' reads P1 and P2 only)")},
    }


def mstar_text(m: MStar) -> str:
    """How M* is named in the frozen texts."""
    return (f"M* (`{m.label}`: administrative-gap variant `{m.variant}`, from group `{m.admin_group}`; "
            f"synthetic-gap variant `{m.synth_variant}`, from group `{m.synth_source}`)")


# ----------------------------------------------------------------------------- freeze


def mstar_problems(m: MStar, groups: Sequence[str]) -> list[str]:
    """Inconsistencies between M*, its synthetic source and the groups of the run (empty: fine)."""
    out: list[str] = []
    cm = CAND_RE.match(m.variant)
    if m.pool not in ("fam", "geo"):
        out.append(f"--mstar-pool {m.pool!r} is not fam or geo")
    if not cm:
        out.append(f"--mstar-variant {m.variant!r} is not one of the 16 candidates gam_t_<global|match>_<f01|o25|o50|o75>")
    if m.synth_source not in ("ours", "e17geo"):
        out.append(f"--mstar-synth-source {m.synth_source!r} is not ours or e17geo")
    if cm:
        cal, floor = cm.group(1), cm.group(2)
        if floor != "f01" and m.synth_source != "e17geo":
            out.append(f"M* has a floor ({floor}); its synthetic numbers must come from e17geo (plan/E17_design.md 3.1)")
        if m.synth_source == "ours" and m.synth_variant != f"gam_t_{cal}":
            out.append(f"synthetic variant of {m.variant} in the ours group is gam_t_{cal}, not {m.synth_variant}")
        if m.synth_source == "e17geo" and m.synth_variant != m.variant:
            out.append(f"synthetic variant in the e17geo group must be {m.variant}, not {m.synth_variant}")
    unknown = sorted(set(groups) - set(GROUPS))
    if unknown:
        out.append(f"unknown groups {unknown} (known: {', '.join(GROUPS)})")
    need = {"ours", "heavy", "e17fam", m.admin_group, m.synth_source}  # e17fam: P9's hcp_jk, whatever M*'s pool
    if not need <= set(groups):
        out.append(f"--groups lacks {sorted(need - set(groups))} (needed for P1-P9 with this M*)")
    return out


def selection_problems(md: Path, m: MStar) -> list[str]:
    """Differences between the selection result (md and same-stem csv of code/e17_select.py) and M*."""
    csv = md.with_suffix(".csv")
    out: list[str] = []
    for p in (md, csv):
        if not p.is_file():
            out.append(f"{p} does not exist")
    if out:
        return out
    if "not to be used for selection" in md.read_text():
        out.append(f"{md} says it cannot be used for the selection (incomplete or test run)")
    t = pd.read_csv(csv, dtype=str, keep_default_na=False)
    sel = t[t["entry"] == "selection"] if "entry" in t.columns else t.iloc[0:0]
    got = dict(zip(sel.get("metric", []), sel.get("value", []), strict=True))
    want = {"kind": "M*", "chosen": m.label, "chosen_variant": m.variant}
    for k, v in want.items():
        if got.get(k) != v:
            out.append(f"selection {k} = {got.get(k)!r} in {csv}, M* gives {v!r}")
    return out


def prediction_year(spec: str) -> tuple[str, Path]:
    """YEAR=PATH, or PATH whose name carries _y<year> (AQS) or _aurn<year> (the label aurn<year>).

    Raises:
        ValueError: If no year can be read.
    """
    if "=" in spec:
        y, _s, p = spec.partition("=")
        return y, Path(p)
    m = re.search(r"_y(\d{4})", Path(spec).name)
    if m:
        return m.group(1), Path(spec)
    m = re.search(r"_(aurn\d{4})", Path(spec).name)
    if not m:
        raise ValueError(f"cannot read the year of the prediction file {spec} (use YEAR=PATH)")
    return m.group(1), Path(spec)


def aurn_plan_problems(y: YearSpec, plan: Path = ROOT / AURN_INPUTS_PLAN) -> list[str]:
    """The frozen AURN data sha256 must be the one written in plan/E17_conf_inputs_aurn.md (empty: it is)."""
    if not plan.is_file():
        return [f"{rel(plan)} does not exist (the frozen AURN data sha256 is taken from it)"]
    if y.data_sha256 not in plan.read_text(encoding="utf-8"):
        return [f"{rel(plan)} does not carry the frozen AURN data sha256 {y.data_sha256}"]
    return []


def parse_test_year(spec: str) -> YearSpec:
    """YEAR=UNITS_CSV,DATA_SHA256,N_STATES[,synth] (test only).

    Raises:
        ValueError: On a malformed specification.
    """
    y, sep, rest = spec.partition("=")
    parts = rest.split(",")
    if not sep or len(parts) not in (3, 4) or not HEX64.match(parts[1]) or (len(parts) == 4 and parts[3] != "synth"):
        raise ValueError(f"--test-year expects YEAR=UNITS_CSV,DATA_SHA256,N_STATES[,synth], got {spec!r}")
    return YearSpec(y, rel(parts[0]), int(parts[2]), len(parts) == 4, "", parts[1])


def _file_entry(p: Path) -> dict[str, str]:
    return {"path": rel(p), "sha256": sha256_file(p)}


def build_frozen(m: MStar, groups: Sequence[str], selection: Path, predictions: dict[str, Path],
                 manifests: Sequence[Path], years: Sequence[YearSpec], created: datetime, command: str,
                 test_only: bool, selection_note: str) -> dict[str, Any]:
    """The content of the frozen file (every check already passed).

    Args:
        m: M*.
        groups: Groups of the confirmation run.
        selection: Selection md (its same-stem csv is recorded too); may be missing in a test-only freeze.
        predictions: Prediction csv per year.
        manifests: Split manifests (verified by the caller).
        years: Confirmation years in role order (primary first).
        created: Freeze time (timezone aware).
        command: Command line.
        test_only: Test-only freeze.
        selection_note: Why M* differs from the selection result ("" when it does not).

    Returns:
        A JSON-ready dict.
    """
    aqs = [y for y in years if y.profile.network == "AQS"]
    aurn = [y for y in years if y.profile.network == "AURN"]
    y1 = aqs[0].year if aqs else "(no main year)"
    y2 = aqs[1].year if len(aqs) > 1 else "(no second year)"
    sel_files = [_file_entry(p) for p in (selection, selection.with_suffix(".csv")) if p.is_file()]
    texts = {k: v.format(M=mstar_text(m), y1=y1, y2=y2) for k, v in P_TEMPLATES.items()}
    crit = p_criteria(y1, y2, aurn[0].year if aurn else None)
    roles = {y.year: ("primary" if i == 0 else "second") for i, y in enumerate(aqs)} | {y.year: "aurn" for y in aurn}
    out = {
        "schema": SCHEMA,
        "created": created.isoformat(timespec="seconds"),
        "created_epoch": created.timestamp(),
        "command": command,
        "test_only": test_only,
        "design": "plan/E17_design.md sections 2.1, 3, 3.1 and 4; cloud/RUNBOOK.md section 19",
        "mstar": {"pool": m.pool, "variant": m.variant, "synth_variant": m.synth_variant,
                  "synth_source": m.synth_source, "admin_group": m.admin_group, "label": m.label},
        "selection_note": selection_note,
        "groups": list(groups),
        "aurn2024_included": bool(aurn),
        "years": [{"year": y.year, "role": roles[y.year], "network": y.profile.network, "dataset": y.profile.dataset,
                   "units": y.units, "units_sha256": sha256_file(resolve(y.units)), "n_admin": y.n_admin,
                   "synth": y.synth, "synth_schemes": list(y.profile.synth_schemes),
                   "synth_deploys": list(y.profile.synth_deploys), "data_key": y.data_key,
                   "data_sha256": y.data_sha256, "predictions": rel(predictions[y.year]),
                   "predictions_sha256": sha256_file(predictions[y.year])} for y in years],
        "files": {"selection": sel_files,
                  "predictions": [_file_entry(predictions[y.year]) for y in years],
                  "manifests": [_file_entry(p) for p in manifests],
                  "code": [_file_entry(ROOT / c) for c in CODE_FILES]},
        "metrics": {"alpha": ALPHA, "nominal_mean": e10.NOMINAL_MEAN, "nominal_upper": e10.NOMINAL_UPPER,
                    "nominal_rule": "e11_dev._nominal: n >= 2, mean >= 0.89 and t 95% upper >= 0.90 (1e-12 slack)",
                    "low_deploy": LOW, "dataset": DATASET, "synth_deploys": list(SYNTH_DEPLOYS),
                    "ratio": "e13_admin_report.geo_interval of e11_vs_opponents.paired_ratio (interval score)"},
        "predictions_text": {k: {"text": texts[k], "criterion": crit[k]} for k in P_TEMPLATES},
        "reading": list(READING),
    }
    if aurn:
        out["report_only"] = {"aurn_scp_b_prediction": {
            "year": aurn[0].year, "bases": list(BASES), "prediction_column": P8_COLUMN,
            "actual": {"group": "ours", "variant": SCP_B},
            "rule": ("AURN 2024 leave-one-region-out, per base over the regions with both numbers: Spearman rho "
                     "(predicted, actual SCP-b coverage) and mean predicted - mean actual; reported only, P8's "
                     "thresholds (written for AQS) are not applied")}}
    return out


def run_freeze(args: argparse.Namespace, command: str) -> int:
    """freeze subcommand.

    Returns:
        0 written; 2 refused (exists, inconsistent, a sha256 that does not match).
    """
    test_opts = bool(args.test_year or args.test_created)
    if test_opts and not args.test_only:
        logger.error("--test-year / --test-created need --test-only")
        return 2
    if args.test_year and args.years is not None:
        logger.error("--years selects among the real confirmation years; with --test-year the test years are the years")
        return 2
    if args.test_only and under_evidence(args.out):
        logger.error("a test-only frozen file may not be written under evidence/")
        return 2
    if args.out.exists():
        logger.error("%s exists; a frozen file is never overwritten", args.out)
        return 2
    m = MStar(args.mstar_pool, args.mstar_variant, args.mstar_synth_variant, args.mstar_synth_source)
    errors = mstar_problems(m, args.groups)
    try:
        preds = dict(prediction_year(s) for s in args.predictions)
        years = ([parse_test_year(s) for s in args.test_year] if args.test_year else
                 [CONF_YEARS[y] for y in CONF_YEARS if args.years is None or y in args.years])
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    if not any(y.profile.network == "AQS" for y in years):
        errors.append("no AQS year: P1 and P2 (the overall reading) need the AQS years")
    if set(preds) != {y.year for y in years}:
        errors.append(f"prediction files for years {sorted(preds)}, expected {sorted(y.year for y in years)}")
    for y, p in preds.items():
        if not p.is_file():
            errors.append(f"prediction file {p} ({y}) does not exist")
    has_aurn = any(y.profile.network == "AURN" for y in years)
    manifests = [Path(p) for p in (args.manifests or (*DEFAULT_MANIFESTS, *((AURN_MANIFEST,) if has_aurn else ())))]
    entries: dict[str, str] = {}
    for mf in manifests:
        if not mf.is_file():
            errors.append(f"manifest {mf} does not exist")
            continue
        errors += [f"manifest {mf}: {b}" for b in manifest_problems(mf)]
        entries.update({n: s for s, n in read_manifest(mf)})
    for y in years:
        if not resolve(y.units).is_file():
            errors.append(f"{y.units} does not exist")
        if y.data_key and entries.get(y.data_key) != y.data_sha256:
            errors.append(f"{y.data_key}: manifest sha256 {entries.get(y.data_key)} != frozen {y.data_sha256}")
        if y.data_key and y.profile.network == "AURN":
            errors += aurn_plan_problems(y)
        p = preds.get(y.year)
        if p is not None and p.is_file() and rel(p) in entries and entries[rel(p)] != sha256_file(p):
            errors.append(f"{p}: sha256 differs from the manifest")
    for c in CODE_FILES:
        if not (ROOT / c).is_file():
            errors.append(f"code file {c} does not exist")
    sel_issues = selection_problems(args.selection, m)
    if sel_issues and not args.selection_note and not args.test_only:
        errors += [f"selection: {s} (give --selection-note to freeze anyway; the note is recorded)" for s in sel_issues]
    if errors:
        for e in errors:
            logger.error("%s", e)
        return 2
    created = datetime.fromisoformat(args.test_created) if args.test_created else datetime.now(UTC)
    if created.tzinfo is None:
        created = created.astimezone()
    note = args.selection_note or ("; ".join(sel_issues) if sel_issues else "")
    frozen = build_frozen(m, args.groups, args.selection, preds, manifests, years, created, command, args.test_only,
                          note)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(frozen, f, ensure_ascii=False, indent=1)
        f.write("\n")
    sys.stdout.write(f"{sha256_file(args.out)}  {args.out}\n")
    return 0


# ----------------------------------------------------------------------------- report: reading the outputs


def split_of(df: pd.DataFrame, synth: bool, prof: Profile = AQS_PROFILE) -> np.ndarray:
    """Split of every row of the profile's dataset: admin (cluster, deployment >= 1000), a synthetic scheme of the
    profile (its deployments, if synth; AQS: cluster / isolated 10-19), else ""."""
    if df.empty or not {"dataset", "scheme", "deploy"} <= set(df.columns):
        return np.full(len(df), "", dtype=object)
    ds = (df["dataset"].astype(str) == prof.dataset).to_numpy()
    sch = df["scheme"].astype(str).to_numpy()
    dep = df["deploy"].astype(np.int64).to_numpy()
    admin = ds & (sch == ADMIN_SCHEME) & (dep >= ADMIN_BASE)
    syn = ds & np.isin(sch, prof.synth_schemes) & np.isin(dep, prof.synth_deploys) & synth
    return np.where(admin, "admin", np.where(syn, sch, "")).astype(object)


@dataclass
class GroupRuns:
    """The kept rows of one group in one year.

    Attributes:
        group: ours, e17geo, cheap, heavy or e17fam.
        paths: Paths given (block directories or their parents).
        dirs: Block directories read.
        frame: Per-deployment rows (vo.COLUMNS, source = group) with a split column.
        targets: targets.csv rows kept (targets.csv drivers) with a split column.
        sites: sites.csv rows kept (metrics.csv drivers).
        deploys: Deployments per split (deploy.csv for targets.csv drivers, metrics.csv otherwise).
        failures: failures.csv rows kept.
        dropped: Rows of targets.csv / metrics.csv outside the splits of this year.
    """

    group: str
    paths: tuple[Path, ...]
    dirs: tuple[Path, ...] = ()
    frame: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=[*vo.COLUMNS, "split"]))
    targets: pd.DataFrame = field(default_factory=pd.DataFrame)
    sites: pd.DataFrame = field(default_factory=pd.DataFrame)
    deploys: dict[str, set[int]] = field(default_factory=dict)
    failures: pd.DataFrame = field(default_factory=pd.DataFrame)
    dropped: int = 0


def _with_split(df: pd.DataFrame, synth: bool, prof: Profile = AQS_PROFILE) -> pd.DataFrame:
    sp = split_of(df, synth, prof)
    out = df[sp != ""].copy()
    out["split"] = sp[sp != ""]
    if len(out):
        out["deploy"] = out["deploy"].astype(np.int64)
    return out.reset_index(drop=True)


def _deploys(df: pd.DataFrame) -> dict[str, set[int]]:
    if df.empty:
        return {}
    return {str(s): set(g["deploy"].astype(int)) for s, g in df.groupby("split")}


def load_group(group: str, paths: Sequence[Path], synth: bool, prof: Profile = AQS_PROFILE) -> GroupRuns:
    """Read one group of one year (rows of other datasets, splits or deployments are counted and left out).

    Args:
        group: Group name.
        paths: Block directories or their parents.
        synth: The synthetic gaps belong to this year and group.
        prof: The year's profile (dataset, synthetic schemes and deployments).

    Returns:
        The group's rows.
    """
    paths = tuple(Path(p) for p in paths)
    if group in OURS_FORMAT:
        try:
            t, dep, fails, dirs = e10.load_runs(list(paths))
        except FileNotFoundError as exc:
            logger.warning("%s: %s", group, exc)
            return GroupRuns(group, paths)
        tk = _with_split(t, synth, prof)
        frame = vo.e11_frame(tk, sorted(set(tk["variant"].astype(str)))) if len(tk) else pd.DataFrame(
            columns=vo.COLUMNS)
        frame = _with_split(frame.assign(source=group), synth, prof)
        return GroupRuns(group, paths, tuple(dirs), frame, tk, pd.DataFrame(), _deploys(_with_split(dep, synth, prof)),
                         _with_split(fails, synth, prof), len(t) - len(tk))
    g = er.read_group(group, list(paths))
    m = _with_split(g.metrics, synth, prof)
    frame = vo.opponent_frame(m, OPP_SOURCE[group]).assign(source=group) if len(m) else pd.DataFrame(
        columns=vo.COLUMNS)
    frame = _with_split(frame, synth, prof)
    return GroupRuns(group, paths, tuple(g.dirs), frame, pd.DataFrame(), _with_split(g.sites, synth, prof), _deploys(m),
                     _with_split(g.failures, synth, prof), len(g.metrics) - len(m))


def config_problems(gr: GroupRuns, data_sha: str, dataset: str = DATASET) -> list[str]:
    """Blocks whose config.json does not record exactly the frozen data sha256 of the year (key <dataset>.npz)."""
    out: list[str] = []
    for d in gr.dirs:
        p = d / "config.json"
        if not p.is_file():
            out.append(f"`{rel(d)}`: no config.json, the data sha256 cannot be checked")
            continue
        try:
            shas = set(iter_npz_shas(json.loads(p.read_text()), dataset + ".npz"))
        except json.JSONDecodeError as exc:
            out.append(f"`{rel(p)}` cannot be read ({exc})")
            continue
        if not shas:
            out.append(f"`{rel(p)}` records no sha256 of `{dataset}.npz`")
        elif shas != {data_sha}:
            out.append(f"`{rel(p)}` records the data sha256 {', '.join(s[:12] for s in sorted(shas))}, the frozen value is {data_sha[:12]}")
    return out


def time_problems(paths: Sequence[Path], epoch: float) -> list[str]:
    """Files under the paths whose modification time is not later than the freeze time."""
    old: list[Path] = []
    for p in paths:
        files = [p] if p.is_file() else ([f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [])
        old += [f for f in files if os.stat(f).st_mtime <= epoch]
    if not old:
        return []
    show = ", ".join(f"`{rel(f)}`" for f in sorted(old)[:8])
    return [f"{len(old)} output file(s) modified no later than the freeze: {show}" + ("……" if len(old) > 8 else "")]


def read_units(path: Path, dataset: str = DATASET) -> pd.DataFrame:
    """admin_units.csv rows of the dataset (unit_id as text)."""
    u = pd.read_csv(path, dtype={"unit_id": str})
    u = u[u["dataset"].astype(str) == dataset].reset_index(drop=True)
    u["deploy"] = u["deploy"].astype(np.int64)
    return u


def read_predictions(path: Path, dataset: str = DATASET) -> pd.DataFrame:
    """Rows of the dataset of a prediction csv (code/e17_conf_predict.py, code/e17_conf_predict_aurn.py format)."""
    p = pd.read_csv(path, dtype={"unit_id": str})
    p = p[p["dataset"].astype(str) == dataset].reset_index(drop=True)
    p["deploy"] = p["deploy"].astype(np.int64)
    return p


# ----------------------------------------------------------------------------- report: completeness


def _expected(y: dict[str, Any], units: pd.DataFrame, group: str) -> dict[str, set[int]]:
    exp = {"admin": set(units["deploy"].astype(int))}
    if y["synth"] and group != "e17fam":
        prof = year_profile(y)
        exp.update({s: set(prof.synth_deploys) for s in prof.synth_schemes})
    return exp


def required(group: str, split: str, m: MStar, p9: bool = True) -> set[tuple[str, ...]]:
    """What P1-P9 need from a group in a split: variants (targets.csv drivers) or (method, score, predictor).

    Args:
        group: Group name.
        split: admin or a synthetic scheme.
        m: M*.
        p9: The frozen file has P9 (hcp_jk of the e17fam group on the administrative split is then needed; a frozen
            file written before P9 was added does not ask for it).

    Returns:
        The needed combinations (without the base).
    """
    need: set[tuple[str, ...]] = set()
    if group == "ours" and split == "admin":
        need |= {(SCP_B,), (OLD_MAIN,)}
    if p9 and group == "e17fam" and split == "admin":
        need.add((HCP,))
    if group == m.admin_group and split == "admin":
        need.add((m.variant,))
    if group == m.synth_source and split != "admin":
        need.add((m.synth_variant,))
    if group == "heavy" and split == "admin":
        need.add((SW, "abs", SNAP))
    return need


def _combo_lines(gr: GroupRuns, split: str, deps: Sequence[int], need: set[tuple[str, ...]],
                 n_targets: dict[int, int] | None, year: str = "") -> list[str]:
    """Per deployment: every combination seen in (group, split) and every needed one, under both bases."""
    out: list[str] = []
    got: dict[tuple[int, tuple[str, ...]], int]
    if gr.group in OURS_FORMAT:
        t = gr.targets[gr.targets["split"] == split] if len(gr.targets) else pd.DataFrame(
            columns=[*e11.TARGET_COLUMNS, "split"])
        cnt = t.groupby(["deploy", "variant", "base"])["sensor"].nunique() if len(t) else pd.Series(dtype=float)
        got = {(int(d), (str(v), str(b))): int(n) for (d, v, b), n in cnt.items()}
    else:
        f = gr.frame[gr.frame["split"] == split]
        got = {(int(d), (str(a), str(s), str(p), str(b))): 1 for d, a, s, p, b in
               zip(f["deploy"], f["method"], f["score"], f["predictor"], f["base"], strict=True)}
    combos = {k for _d, k in got} | {(*k, b) for k in need for b in BASES}
    by_miss: dict[str, list[int]] = {}
    bad: list[str] = []
    for d in deps:
        miss = sorted(" · ".join(k) for k in combos if (d, k) not in got)
        if miss:
            by_miss.setdefault(", ".join(miss), []).append(d)
        if gr.group in OURS_FORMAT:
            ns = {got[(d, k)] for k in combos if (d, k) in got}
            want = n_targets.get(d) if n_targets is not None else None
            if (want is not None and ns - {want}) or len(ns) > 1:
                bad.append(f"{d} (targets {sorted(ns)}" + (f", expected {want}" if want is not None else "") + ")")
    for miss, ds in by_miss.items():
        out.append(f"`{gr.group}` · {split_name(year, split)} deployments {e12r._ranges(ds)}: missing {miss}")
    if bad:
        out.append(f"`{gr.group}` · {split_name(year, split)} wrong number of targets: " + "; ".join(bad))
    return out


def completeness(y: dict[str, Any], units: pd.DataFrame, groups: dict[str, GroupRuns], preds: pd.DataFrame,
                 m: MStar, p9: bool = True) -> list[str]:
    """Everything missing in one year (lines of text, prefixed with the year); p9 as in required()."""
    out: list[str] = []
    yr, word = str(y["year"]), year_profile(y).unit_word
    if len(units) != int(y["n_admin"]):
        out.append(f"`admin_units.csv` has {len(units)} {word}(s), the frozen count is {y['n_admin']}")
    n_t = {int(d): int(n) for d, n in zip(units["deploy"], units["n_targets"], strict=True)}
    for g, gr in groups.items():
        if not gr.dirs:
            out.append(f"`{g}`: no output block read under {', '.join(f'`{rel(p)}`' for p in gr.paths)}")
        for split, want in _expected(y, units, g).items():
            have = gr.deploys.get(split, set())
            if want - have:
                out.append(f"`{g}` · {split_name(yr, split)}: {len(want - have)} deployment(s) missing "
                           f"({e12r._ranges(sorted(want - have))}), expected {len(want)}")
            if have - want:
                out.append(f"`{g}` · {split_name(yr, split)}: deployments not in `admin_units.csv`: {e12r._ranges(sorted(have - want))}")
            out += _combo_lines(gr, split, sorted(want & have), required(g, split, m, p9),
                                n_t if split == "admin" else None, yr)
        for r in gr.failures.itertuples(index=False):
            out.append(f"`{g}` failures.csv: {r.scheme} No. {int(r.deploy)} ({str(getattr(r, 'error', ''))[:80]})")
    for b in BASES:
        p = preds[preds["base"] == b] if len(preds) else preds
        ok = set(p.loc[np.isfinite(p[P8_COLUMN].to_numpy(dtype=np.float64)), "deploy"].astype(int)) if len(p) else set()
        lack = set(units["deploy"].astype(int)) - ok
        if lack:
            out.append(f"prediction file · {b.upper()}: {len(lack)} {word}(s) without `{P8_COLUMN}` ({e12r._ranges(sorted(lack))})")
    return [f"{y['year']}: {s}" for s in out]


# ----------------------------------------------------------------------------- report: numbers


@dataclass
class YearData:
    """Everything read for one year."""

    spec: dict[str, Any]
    units: pd.DataFrame
    groups: dict[str, GroupRuns]
    frame: pd.DataFrame
    preds: pd.DataFrame
    excluded: set[tuple[str, int]]


def load_year(y: dict[str, Any], groups: Sequence[str], m: MStar, runs: Path,
              overrides: dict[tuple[str, str], list[Path]]) -> YearData:
    """Read the outputs of one year (default directories runs/y<year>/<group> or runs/aurn2024/<group>, or the test
    overrides)."""
    prof = year_profile(y)
    units = read_units(resolve(y["units"]), prof.dataset)
    preds = read_predictions(resolve(y["predictions"]), prof.dataset)
    gs = {g: load_group(g, overrides.get((y["year"], g), [runs / run_tag(y["year"]) / g]),
                        bool(y["synth"]) and g != "e17fam", prof)
          for g in groups}
    parts = [gr.frame for gr in gs.values() if len(gr.frame)]
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*vo.COLUMNS, "split"])
    t = []
    if m.admin_group in gs and len(gs[m.admin_group].targets):
        a = gs[m.admin_group].targets
        t.append(a[a["split"] == "admin"])
    if m.synth_source in gs and len(gs[m.synth_source].targets):
        s = gs[m.synth_source].targets
        t.append(s[s["split"] != "admin"])
    tt = pd.concat(t, ignore_index=True) if t else pd.DataFrame()
    sites = [gs[g].sites for g in OPP_SOURCE if g in gs and len(gs[g].sites)]
    ex: set[tuple[str, int]] = set()
    if len(tt) and sites:
        ts = vo.target_set_check(tt, sites)
        ex = {("admin" if int(d) >= ADMIN_BASE else str(s), int(d))
              for s, d, ok in zip(ts["scheme"], ts["deploy"], ts["same"], strict=True) if not ok}
    return YearData(y, units, gs, frame, preds, ex)


def rows_of(f: pd.DataFrame, split: str, base: str, source: str, method: str, score: str = "abs",
            predictor: str | None = None) -> pd.DataFrame:
    """Per-deployment rows of one method in one cell (predictor defaults to the base)."""
    if f.empty:
        return f
    sel = ((f["split"] == split) & (f["base"] == base) & (f["source"] == source) & (f["method"] == method)
           & (f["score"] == score) & (f["predictor"] == (base if predictor is None else predictor)))
    return f[sel].drop_duplicates("deploy").sort_values("deploy")


def mstar_rows(yd: YearData, m: MStar, split: str, base: str) -> pd.DataFrame:
    """M* rows: the administrative variant of its pool's group, or the synthetic variant of its source group."""
    if split == "admin":
        return rows_of(yd.frame, split, base, m.admin_group, m.variant)
    return rows_of(yd.frame, split, base, m.synth_source, m.synth_variant)


def stats(rows: pd.DataFrame) -> dict[str, Any]:
    """n, coverage mean and t 95% interval, nominal (None below 2 deployments), share < 85%, width, interval score."""
    covs = rows["cov"].to_numpy(dtype=np.float64) if len(rows) else np.array([])
    fin = covs[np.isfinite(covs)]
    nominal, iv = e12r._nominal_or_none(pd.DataFrame({"cov": fin}))
    return {"n_deploy": iv.n, "cov_mean": iv.mean, "cov_lo": iv.lo, "cov_hi": iv.hi, "nominal": nominal,
            "below85": float(np.mean(fin < LOW)) if fin.size else NAN,
            "width": e10._mean(rows["width"]) if len(rows) else NAN, "is": e10._mean(rows["is"]) if len(rows) else NAN}


def ratio(num: pd.DataFrame, den: pd.DataFrame, drop: set[int]) -> tuple[er.Interval, int]:
    """Paired per-deployment interval-score ratio num / den (geometric mean, t 95%), deployments in drop left out."""
    if num.empty or den.empty:
        return er.t_interval([]), 0
    n_ex = len(set(num["deploy"].astype(int)) & set(den["deploy"].astype(int)) & drop)
    keep_n = num[~num["deploy"].astype(int).isin(list(drop))]
    keep_d = den[~den["deploy"].astype(int).isin(list(drop))]
    return e13r.geo_interval(vo.paired_ratio(keep_n, keep_d, "is")), n_ex


def _yn(v: bool | None) -> str:
    return "too few deployments" if v is None else ("yes" if v else "no")


def cov_text(s: dict[str, Any]) -> str:
    """mean % [lo, hi] (n), nominal yes/no."""
    if not s["n_deploy"]:
        return "no result"
    ci = f" [{_pct(s['cov_lo'])}, {_pct(s['cov_hi'])}]" if math.isfinite(s["cov_lo"]) else ""
    return f"{_pct(s['cov_mean'])}%{ci} ({s['n_deploy']}), nominal {_yn(s['nominal'])}"


def ratio_text(iv: er.Interval, n_ex: int) -> str:
    """geometric mean [lo, hi] (pairs, excluded)."""
    if not iv.n:
        return "—"
    ci = f" [{_r(iv.lo)}, {_r(iv.hi)}]" if math.isfinite(iv.lo) else ""
    return f"{_r(iv.mean)}{ci} ({iv.n}" + (f", excluded {n_ex}" if n_ex else "") + ")"


def combine(vals: Sequence[bool | None]) -> str:
    """fails if any fails, holds if all hold, otherwise undetermined."""
    if any(v is False for v in vals):
        return "fails"
    return "holds" if vals and all(v is True for v in vals) else "undetermined"


@dataclass
class PResult:
    """One prediction: its frozen text, the verdict and the numbers behind it."""

    key: str
    text: str
    status: str
    lines: list[str]
    values: list[dict[str, Any]] = field(default_factory=list)


def _cellname(year: str, split: str, base: str) -> str:
    return f"{year_display(year)} {split_name(year, split)} · {base.upper()}"


def _val(entry: str, year: str, split: str, base: str, metric: str, value: object, source: str = "",
         method: str = "", score: str = "", predictor: str = "") -> dict[str, Any]:
    return {"entry": entry, "year": year, "split": split, "base": base, "source": source, "method": method,
            "score": score, "predictor": predictor, "metric": metric, "value": value}


def judge(frozen: dict[str, Any], years: dict[str, YearData]) -> tuple[list[PResult], tuple[str, str, list[bool | None]]]:
    """P1-P9 and the overall reading, mechanically, from the frozen criteria.

    A prediction the frozen file does not have (P9 in a frozen file written before it was added) is neither judged nor
    listed.

    Args:
        frozen: The frozen file.
        years: Data per year read.

    Returns:
        (the results in the order P1-P9, (verdict, reading line, the four P1/P2 cell values)).
    """
    m = MStar(**{k: frozen["mstar"][k] for k in ("pool", "variant", "synth_variant", "synth_source")})
    out: list[PResult] = []
    p1p2: list[bool | None] = []
    for key in (k for k in P_KEYS if k in frozen["predictions_text"]):
        spec = frozen["predictions_text"][key]
        c = spec["criterion"]
        pr = PResult(key, spec["text"], "undetermined", [])
        if c["kind"] == "not_done":
            pr.status, pr.lines = "not done", [c["reason"]]
        elif c["kind"] == "nominal":
            vals: list[bool | None] = []
            for y, split, b in c["cells"]:
                yd = years.get(y)
                s = stats(mstar_rows(yd, m, split, b)) if yd else stats(pd.DataFrame())
                vals.append(s["nominal"])
                pr.lines.append(f"{_cellname(y, split, b)}: {cov_text(s) if yd else 'this year was not read'}")
                pr.values += [_val(key, y, split, b, k, s[k], m.admin_group if split == "admin" else m.synth_source,
                                   m.variant if split == "admin" else m.synth_variant, "abs", b)
                              for k in ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal")]
            pr.status = combine(vals)
            if key in ("P1", "P2"):
                p1p2 += vals
        elif c["kind"] == "p5":
            vals = []
            for y in c["years"]:
                yd = years.get(y)
                for b in c["bases"]:
                    if yd is None:
                        vals += [None, None]
                        pr.lines.append(f"{_cellname(y, 'admin', b)}: this year was not read")
                        continue
                    sc = stats(rows_of(yd.frame, "admin", b, "ours", SCP_B))
                    gm = stats(rows_of(yd.frame, "admin", b, "ours", OLD_MAIN))
                    ms = stats(mstar_rows(yd, m, "admin", b))
                    v1 = None if sc["nominal"] is None else not sc["nominal"]
                    v2 = (None if not (math.isfinite(gm["cov_mean"]) and math.isfinite(ms["cov_mean"]))
                          else gm["cov_mean"] < ms["cov_mean"])
                    vals += [v1, v2]
                    pr.lines.append(f"{_cellname(y, 'admin', b)}: SCP-b `{SCP_B}` {cov_text(sc)} → not nominal "
                                    f"{_yn(v1)}; `{OLD_MAIN}` mean {_pct(gm['cov_mean'])}% vs M* {_pct(ms['cov_mean'])}"
                                    f"% → below M* {_yn(v2)}")
                    pr.values += [_val(key, y, "admin", b, "scp_b_not_nominal", v1, "ours", SCP_B),
                                  _val(key, y, "admin", b, "scp_b_cov_mean", sc["cov_mean"], "ours", SCP_B),
                                  _val(key, y, "admin", b, "old_main_cov_mean", gm["cov_mean"], "ours", OLD_MAIN),
                                  _val(key, y, "admin", b, "mstar_cov_mean", ms["cov_mean"]),
                                  _val(key, y, "admin", b, "old_main_below_mstar", v2)]
            pr.status = combine(vals)
        elif c["kind"] == "p6":
            vals = []
            sw = c["sw"]
            for y in c["years"]:
                yd = years.get(y)
                if yd is None:
                    vals.append(None)
                    pr.lines.append(f"AQS {y}: this year was not read")
                    continue
                for b in c["bases"]:
                    s = stats(rows_of(yd.frame, "admin", b, sw["group"], sw["method"], sw["score"], sw["predictor"]))
                    vals.append(s["nominal"])
                    pr.lines.append(f"{_cellname(y, 'admin', b)}: SW `{sw['method']}` {cov_text(s)}")
                    pr.values.append(_val(key, y, "admin", b, "sw_nominal", s["nominal"], sw["group"], sw["method"]))
                rb = c["ratio_base"]
                drop = {d for s_, d in yd.excluded if s_ == "admin"}
                iv, n_ex = ratio(rows_of(yd.frame, "admin", rb, sw["group"], sw["method"], sw["score"], sw["predictor"]),
                                 mstar_rows(yd, m, "admin", rb), drop)
                v = None if not math.isfinite(iv.lo) else iv.lo > 1.0
                vals.append(v)
                pr.lines.append(f"AQS {y} leave-one-state-out · {rb.upper()}: SW ÷ M* interval-score ratio {ratio_text(iv, n_ex)} → lower end > 1 {_yn(v)}")
                pr.values += [_val(key, y, "admin", rb, k, x) for k, x in
                              (("ratio_sw_over_mstar_gm", iv.mean), ("ratio_lo", iv.lo), ("ratio_hi", iv.hi),
                               ("ratio_n", iv.n), ("ratio_excluded", n_ex), ("ratio_lo_gt_1", v))]
            pr.status = combine(vals)
        elif c["kind"] == "report":
            pr.status = "report only"
            sw = frozen["predictions_text"]["P6"]["criterion"]["sw"]
            for y in c["years"]:
                yd = years.get(y)
                for b in c["bases"]:
                    if yd is None:
                        pr.lines.append(f"{_cellname(y, 'admin', b)}: this year was not read")
                        continue
                    a = stats(mstar_rows(yd, m, "admin", b))
                    s = stats(rows_of(yd.frame, "admin", b, sw["group"], sw["method"], sw["score"], sw["predictor"]))
                    pr.lines.append(f"{_cellname(y, 'admin', b)}: M* {_pct(a['below85'])}% ({a['n_deploy']}), "
                                    f"SW {_pct(s['below85'])}% ({s['n_deploy']})")
                    pr.values += [_val(key, y, "admin", b, "mstar_below85", a["below85"]),
                                  _val(key, y, "admin", b, "sw_below85", s["below85"], sw["group"], sw["method"])]
        elif c["kind"] == "p8":
            vals = []
            for y in c["years"]:
                yd = years.get(y)
                for b in c["bases"]:
                    if yd is None:
                        vals.append(None)
                        pr.lines.append(f"{_cellname(y, 'admin', b)}: this year was not read")
                        continue
                    j, rho, n, diff = pred_vs_actual(yd, b, c["prediction_column"], c["actual"])
                    v = (None if not (math.isfinite(rho) and math.isfinite(diff))
                         else bool(rho >= c["rho_min"] - TOL and abs(diff) <= c["mean_diff_max"] + TOL))
                    vals.append(v)
                    pr.lines.append(f"{_cellname(y, 'admin', b)}: {n} states, Spearman ρ = {_r(rho)}, predicted mean "
                                    f"{_pct(j['pred'].mean() if n else NAN)}% − actual mean {_pct(j['cov'].mean() if n else NAN)}% "
                                    f"= {_r(100 * diff, 2) if math.isfinite(diff) else '—'} points → holds {_yn(v)}")
                    pr.values += [_val(key, y, "admin", b, k, x, "ours", SCP_B) for k, x in
                                  (("n", n), ("rho", rho), ("pred_mean", j["pred"].mean() if n else NAN),
                                   ("actual_mean", j["cov"].mean() if n else NAN), ("mean_diff", diff), ("holds", v))]
            pr.status = combine(vals)
        elif c["kind"] == "p9":
            vals = []
            hg, hv = c["hcp"]["group"], c["hcp"]["variant"]
            for y in c["years"]:
                yd = years.get(y)
                if yd is None:
                    vals.append(None)
                    pr.lines.append(f"AQS {y}: this year was not read")
                    continue
                for b in c["bases"]:  # coverage: reported only
                    s = stats(rows_of(yd.frame, "admin", b, hg, hv))
                    pr.lines.append(f"{_cellname(y, 'admin', b)}: `{hv}` {cov_text(s)}, deployments with coverage "
                                    f"below 85% {_pct(s['below85'])}% (report only)")
                    pr.values += [_val(key, y, "admin", b, f"hcp_{k}", s[k], hg, hv) for k in
                                  ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85")]
                rb = c["ratio_base"]
                iv, n_ex = ratio(rows_of(yd.frame, "admin", rb, hg, hv), mstar_rows(yd, m, "admin", rb), set())
                v = None if not math.isfinite(iv.lo) else iv.lo > 1.0
                vals.append(v)
                pr.lines.append(f"AQS {y} leave-one-state-out · {rb.upper()}: `{hv}` ÷ M* interval-score ratio "
                                f"{ratio_text(iv, n_ex)} → lower end > 1 {_yn(v)}")
                pr.values += [_val(key, y, "admin", rb, k, x) for k, x in
                              (("ratio_hcp_over_mstar_gm", iv.mean), ("ratio_lo", iv.lo), ("ratio_hi", iv.hi),
                               ("ratio_n", iv.n), ("ratio_excluded", n_ex), ("ratio_lo_gt_1", v))]
            pr.status = combine(vals)
        pr.values.append(_val(key, "", "", "", "status", pr.status))
        out.append(pr)
    if len(p1p2) != 4 or any(v is None for v in p1p2):
        overall = ("undetermined", "Some of the 4 cells of P1, P2 have no numbers (incomplete or missing year); no reading given.", p1p2)
    else:
        k = sum(bool(v) for v in p1p2)
        i = 0 if k == 4 else (1 if k == 3 else 2)
        overall = (VERDICTS[i], frozen["reading"][i], p1p2)
    return out, overall


def pred_vs_actual(yd: YearData, base: str, column: str, actual: dict[str, str]
                   ) -> tuple[pd.DataFrame, float, int, float]:
    """Predicted against actual administrative coverage per unit: (joined rows, Spearman rho, n, mean difference).

    Args:
        yd: The year's data.
        base: krg or lr.
        column: Prediction column (pred_loo_global_sc).
        actual: {"group", "variant"} of the actual coverage.

    Returns:
        The rows with both finite numbers (columns deploy, pred, cov), rho, their number and mean pred - mean cov.
    """
    p = yd.preds[yd.preds["base"] == base][["deploy", column]].rename(columns={column: "pred"})
    a = rows_of(yd.frame, "admin", base, actual["group"], actual["variant"])[["deploy", "cov"]]
    j = p.merge(a, on="deploy", how="inner")
    j = j[np.isfinite(j["pred"].to_numpy(dtype=float)) & np.isfinite(j["cov"].to_numpy(dtype=float))]
    rho, _pv, n = edi.spearman(j["pred"].to_numpy(), j["cov"].to_numpy())
    diff = float(j["pred"].mean() - j["cov"].mean()) if n else NAN
    return j, rho, n, diff


def report_only_predictions(frozen: dict[str, Any], years: dict[str, YearData]) -> tuple[list[str], list[dict[str, Any]]]:
    """The report-only AURN check of the SCP-b predictions (frozen["report_only"]; empty without aurn2024).

    Returns:
        Markdown lines (a section) and csv rows (entry aurn_pred).
    """
    spec = frozen.get("report_only", {}).get("aurn_scp_b_prediction")
    if not spec:
        return [], []
    y = spec["year"]
    yd = years.get(y)
    lines = [f"## {year_display(y)}: predicted and actual SCP-b (report only, P8 criterion not applied)", "",
             f"Criterion: {json.dumps(spec['rule'], ensure_ascii=False)}", ""]
    vals: list[dict[str, Any]] = []
    for b in spec["bases"]:
        if yd is None:
            lines.append(f"- {_cellname(y, 'admin', b)}: this year was not read")
            continue
        j, rho, n, diff = pred_vs_actual(yd, b, spec["prediction_column"], spec["actual"])
        unit = year_profile(yd.spec).unit_word
        lines.append(f"- {_cellname(y, 'admin', b)}: {n} {unit}(s), Spearman ρ = {_r(rho)}, predicted mean "
                     f"{_pct(j['pred'].mean() if n else NAN)}% − actual mean {_pct(j['cov'].mean() if n else NAN)}% "
                     f"= {_r(100 * diff, 2) if math.isfinite(diff) else '—'} points (report only)")
        vals += [_val("aurn_pred", y, "admin", b, k, x, spec["actual"]["group"], spec["actual"]["variant"]) for k, x in
                 (("n", n), ("rho", rho), ("pred_mean", j["pred"].mean() if n else NAN),
                  ("actual_mean", j["cov"].mean() if n else NAN), ("mean_diff", diff))]
    return [*lines, ""], vals


# ----------------------------------------------------------------------------- report: comparison table and outputs

GROUP_ORDER = {"ours": 0, "e17fam": 1, "e17geo": 2, "cheap": 3, "heavy": 4}
CMP_HEAD = ["group", "method", "score", "predictor", "deployments", "mean coverage % [95% CI]", "nominal", "deployments < 85% %", "mean width",
            "mean interval score", "interval-score ratio ÷ M* geometric mean [95% CI] (pairs)"]


def _g(v: float) -> str:
    return "—" if not math.isfinite(v) else f"{v:.4g}"


def comparison(yd: YearData, m: MStar) -> tuple[list[str], list[dict[str, Any]]]:
    """Report-only table of every method found, per split x base, with the paired ratio to M*."""
    lines: list[str] = []
    vals: list[dict[str, Any]] = []
    y = yd.spec["year"]
    splits = ("admin", *year_profile(yd.spec).synth_schemes) if yd.spec["synth"] else ("admin",)
    for split in splits:
        for b in BASES:
            cell = yd.frame[(yd.frame["split"] == split) & (yd.frame["base"] == b)] if len(yd.frame) else yd.frame
            lines += [f"#### {_cellname(y, split, b)}", ""]
            if cell.empty:
                lines += ["No result.", ""]
                continue
            meths = sorted({tuple(map(str, r)) for r in
                            cell[["source", "method", "score", "predictor"]].drop_duplicates().itertuples(index=False)},
                           key=lambda r: (GROUP_ORDER.get(r[0], 9), r[1], r[2], r[3]))
            ref = mstar_rows(yd, m, split, b)
            ref_key = ((m.admin_group, m.variant) if split == "admin" else (m.synth_source, m.synth_variant))
            drop = {d for s, d in yd.excluded if s == split}
            rows = []
            for src, meth, score, pred in meths:
                r = rows_of(cell, split, b, src, meth, score, pred)
                s = stats(r)
                is_ref = (src, meth) == ref_key and score == "abs" and pred == b
                iv, n_ex = (er.t_interval([]), 0) if is_ref else ratio(r, ref, drop if src in OPP_SOURCE else set())
                rows.append([src, f"**`{meth}` (M*)**" if is_ref else f"`{meth}`", score, pred, s["n_deploy"],
                             _pct(s["cov_mean"]) + (f" [{_pct(s['cov_lo'])}, {_pct(s['cov_hi'])}]"
                                                    if math.isfinite(s["cov_lo"]) else ""),
                             _yn(s["nominal"]), _pct(s["below85"]), _g(s["width"]), _g(s["is"]),
                             "1 (itself)" if is_ref else ratio_text(iv, n_ex)])
                vals += [_val("compare", y, split, b, k, x, src, meth, score, pred) for k, x in
                         (("n_deploy", s["n_deploy"]), ("cov_mean", s["cov_mean"]), ("cov_lo", s["cov_lo"]),
                          ("cov_hi", s["cov_hi"]), ("nominal", s["nominal"]), ("below85", s["below85"]),
                          ("width", s["width"]), ("is", s["is"]), ("ratio_to_mstar_gm", 1.0 if is_ref else iv.mean),
                          ("ratio_lo", iv.lo), ("ratio_hi", iv.hi), ("ratio_n", iv.n), ("ratio_excluded", n_ex),
                          ("is_mstar", is_ref))]
            lines += _table(CMP_HEAD, rows)
    return lines, vals


@dataclass
class Checks:
    """Results of the verification step."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    ok: list[str] = field(default_factory=list)


def verify_files(frozen: dict[str, Any]) -> Checks:
    """sha256 of the frozen predictions, manifests (and their entries), selection files and code files."""
    ch = Checks()
    for kind in ("predictions", "manifests", "selection", "code"):
        for e in frozen["files"][kind]:
            p = resolve(e["path"])
            now = sha256_file(p) if p.is_file() else "(file missing)"
            if now == e["sha256"]:
                ch.ok.append(f"{kind} `{e['path']}`: sha256 matches ({now[:12]})")
            elif kind == "code":
                ch.warnings.append(f"code `{e['path']}`: sha256 now {now[:12]}, at the freeze {e['sha256'][:12]}")
            else:
                ch.errors.append(f"{kind} `{e['path']}`: sha256 now {now[:12]}, at the freeze {e['sha256'][:12]}")
        if kind == "manifests":
            for e in frozen["files"]["manifests"]:
                p = resolve(e["path"])
                if p.is_file():
                    ch.errors += [f"manifest `{e['path']}` entry {b}" for b in manifest_problems(p)]
    for y in frozen["years"]:
        p = resolve(y["units"])
        if not p.is_file() or sha256_file(p) != y["units_sha256"]:
            ch.errors.append(f"`{y['units']}`: sha256 differs from the freeze or the file is missing")
    return ch


def parse_overrides(items: Sequence[str]) -> dict[tuple[str, str], list[Path]]:
    """YEAR:GROUP=PATH (repeatable; several paths of one group accumulate).

    Raises:
        ValueError: On a malformed item or an unknown group.
    """
    out: dict[tuple[str, str], list[Path]] = {}
    for it in items:
        key, sep, path = it.partition("=")
        y, sep2, g = key.partition(":")
        if not sep or not sep2 or not path or g not in GROUPS:
            raise ValueError(f"--test-group-dir expects YEAR:GROUP=PATH with GROUP in {GROUPS}, got {it!r}")
        out.setdefault((y, g), []).append(Path(path))
    return out


def write_report(frozen: dict[str, Any], frozen_path: Path, frozen_sha: str, years: dict[str, YearData],
                 checks: Checks, fatal: Sequence[str], banners: Sequence[str], out: Path, command: str) -> None:
    """Write the markdown, the long csv and the .sha256 file; print the two sha256."""
    m = MStar(**{k: frozen["mstar"][k] for k in ("pool", "variant", "synth_variant", "synth_source")})
    results, (verdict, reading, cells) = judge(frozen, years)
    lines = ["# E17 confirmation-stage report (generated by `code/e17_conf_report.py report`, following section 4 of `plan/E17_design.md`)", ""]
    lines += [*(f"{b}" for b in banners), ""] if banners else []
    lines += [f"- Frozen file `{rel(frozen_path)}`, sha256 `{frozen_sha}`, frozen at {frozen['created']}.",
              (f"- M* = `{m.label}`: administrative gaps `{m.variant}` (group `{m.admin_group}`), synthetic gaps "
              f"`{m.synth_variant}` (group `{m.synth_source}`). Frozen groups: {', '.join(f'`{g}`' for g in frozen['groups'])}."),
              f"- Generated {datetime.now(UTC).astimezone().isoformat(timespec='seconds')}; command: `{command}`.", ""]
    lines += ["## Checks", "", (f"Passed {len(checks.ok)} items (sha256 of the prediction files, the manifests and their entries, the selection result and the code; "
              "the data sha256 recorded in each block's config.json equals the frozen value of its year; all output files are newer than the freeze time)."), ""]
    lines += ["Code files that differ from the freeze (warning only): " + ("; ".join(checks.warnings) if checks.warnings else "none") + ".", ""]
    lines += ["## Completeness", ""]
    aurn_years = [y for y in years if profile(y).network == "AURN"]
    lines += [f"{i + 1}. {s}" for i, s in enumerate(fatal)] if fatal else [
        ("Complete: the leave-one-state-out deployments of every frozen group of "
        "every year match `admin_units.csv` one to one, the main year has 10 "
        "cluster and 10 isolated deployments (numbers 10–19), every deployment "
        "has all variants × both predictors with the right numbers of targets, "
        "the P8 predictions exist for every state, no failure records."
         + "".join(f" {year_display(y)}: the leave-one-region-out deployments match its `admin_units.csv` one to one, 10 "
                   "each of cluster, isolated, random (numbers 30–39), a prediction for every region." for y in aurn_years))]
    lines += ["", "## Conclusion (reading of section 4)", "", f"**{verdict}**. The 4 cells of P1, P2 nominal: "
              + ", ".join(_yn(v) for v in cells) + ".", "", reading, "", frozen["reading"][3], ""]
    if any(pr.key == "P9" and pr.status == "fails" for pr in results):
        lines += [next((s for s in frozen["reading"] if s.startswith("P9 fails")), P9_READING), ""]
    lines += [f"## P1–{results[-1].key if results else 'P8'} (frozen text → actual → holds or not)", ""]
    absent = [k for k in P_KEYS if k not in frozen["predictions_text"]]
    lines += [f"There is no {', '.join(absent)} in the frozen file (these predictions were added after this frozen file was written); not judged, not listed.", ""] if absent else []
    for pr in results:
        lines += [f"### {pr.key}: **{pr.status}**", "", f"Frozen text: {pr.text}", "",
                  f"Criterion: {json.dumps(frozen['predictions_text'][pr.key]['criterion'].get('rule', pr.key), ensure_ascii=False)}"
                  if "rule" in frozen["predictions_text"][pr.key]["criterion"] else "Criterion: see the original text.", "",
                  *(f"- {s}" for s in pr.lines), ""]
    ro_lines, ro_vals = report_only_predictions(frozen, years)
    lines += ro_lines
    lines += ["## Comparison table (report only, not part of the verdict)", "",
              ("Every year × split × predictor, all methods present in the "
               "outputs (the rows of gp with its own center are listed once "
               "under each predictor); ratio = deployment by deployment, "
               "interval score of this method ÷ that of M*, t 95% interval of "
               "the logs, then exponentiated; deployments whose target sets "
               "differ between the cheap or heavy group and M* do not enter the "
               "pairing."), ""]
    csv_rows: list[dict[str, Any]] = [v for pr in results for v in pr.values]
    csv_rows.append(_val("reading", "", "", "", "verdict", verdict))
    csv_rows += ro_vals
    for y, yd in years.items():
        lines += [f"### {year_display(y)}", ""]
        ex = sorted(yd.excluded)
        lines += ["Deployments excluded from the pairing: " + (", ".join(f"{split_name(y, s)} #{d}" for s, d in ex) if ex else "none") + ".", ""]
        cl, cv = comparison(yd, m)
        lines += cl
        csv_rows += cv
    lines += ["## Inputs", ""]
    for y, yd in years.items():
        for g, gr in yd.groups.items():
            lines.append(f"- {y} · `{g}`: {len(gr.dirs)} block directories, paths " + ", ".join(f"`{rel(p)}`" for p in gr.paths)
                         + "; deployments " + ", ".join(f"{split_name(y, s)} {len(v)}" for s, v in sorted(gr.deploys.items()))
                         + f"; rows outside this year's splits, not tabulated: {gr.dropped}.")
    csv_path, sha_path = out.with_suffix(".csv"), out.with_suffix(".sha256")
    lines += ["", f"The sha256 of this file and of `{csv_path.name}` are in `{sha_path.name}` (same stem).", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(csv_rows, columns=["entry", "year", "split", "base", "source", "method", "score", "predictor",
                                    "metric", "value"]).to_csv(csv_path, index=False, float_format="%.6g")
    text = "".join(f"{sha256_file(p)}  {p.name}\n" for p in (out, csv_path))
    sha_path.write_text(text)
    sys.stdout.write(text)


def run_report(args: argparse.Namespace, command: str) -> int:
    """report subcommand.

    Returns:
        0 written; 1 incomplete (nothing written); 2 refused (bad arguments, a sha256 or time that does not match).
    """
    try:
        overrides = parse_overrides(args.test_group_dir)
        frozen = json.loads(args.frozen.read_text())
    except (ValueError, OSError) as exc:
        logger.error("%s", exc)
        return 2
    if frozen.get("schema") != SCHEMA:
        logger.error("%s is not a frozen file of this script (schema %r)", args.frozen, frozen.get("schema"))
        return 2
    frozen_sha = sha256_file(args.frozen)
    sys.stdout.write(f"frozen {frozen_sha}  {args.frozen}  created {frozen['created']}\n")
    if args.expect_frozen_sha256 and args.expect_frozen_sha256 != frozen_sha:
        logger.error("frozen file sha256 %s != expected %s", frozen_sha, args.expect_frozen_sha256)
        return 2
    test = bool(overrides) or bool(frozen.get("test_only"))
    if (test or args.allow_incomplete) and under_evidence(args.out):
        logger.error("--allow-incomplete, test options or a test frozen file: outputs may not be written under evidence/")
        return 2
    checks = verify_files(frozen)
    fy = {y["year"]: y for y in frozen["years"]}
    if args.years is None:
        args.years = list(fy)
    unknown = [y for y in args.years if y not in fy]
    if unknown:
        logger.error("years %s are not in the frozen file (%s)", unknown, sorted(fy))
        return 2
    m = MStar(**{k: frozen["mstar"][k] for k in ("pool", "variant", "synth_variant", "synth_source")})
    years: dict[str, YearData] = {}
    for y in args.years:
        if resolve(fy[y]["units"]).is_file() and resolve(fy[y]["predictions"]).is_file():
            years[y] = load_year(fy[y], frozen["groups"], m, args.runs, overrides)
    for y, yd in years.items():
        for g, gr in yd.groups.items():
            checks.errors += [f"{y} · `{g}`: {s}" for s in
                              config_problems(gr, fy[y]["data_sha256"], year_profile(fy[y]).dataset)]
            checks.errors += [f"{y} · `{g}`: {s}" for s in time_problems(gr.paths, float(frozen["created_epoch"]))]
    if checks.errors:
        for s in checks.errors:
            logger.error("verification: %s", s)
        logger.error("verification failed (%d items): no conclusion, nothing written", len(checks.errors))
        return 2
    fatal = [f"year {y} of the frozen file was not read (--years)" for y in fy if y not in args.years]
    for y, yd in years.items():
        fatal += completeness(fy[y], yd.units, yd.groups, yd.preds, m, "P9" in frozen["predictions_text"])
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
    write_report(frozen, args.frozen, frozen_sha, years, checks, fatal, banners, args.out, command)
    logger.info("report written to %s", args.out)
    return 0


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        freeze: 0 written, 2 refused; report: 0 written, 1 incomplete, 2 refused.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="freeze M*, P1-P9 and the sha256 of the inputs before the run")
    f.add_argument("--mstar-pool", choices=("fam", "geo"), required=True)
    f.add_argument("--mstar-variant", required=True)
    f.add_argument("--mstar-synth-variant", required=True)
    f.add_argument("--mstar-synth-source", choices=("ours", "e17geo"), required=True)
    f.add_argument("--selection", type=Path, default=Path("evidence/E17_dev_selection.md"))
    f.add_argument("--selection-note", default="", help="freeze although M* differs from the selection (recorded)")
    f.add_argument("--predictions", nargs="+", required=True, help="PATH (year from _y<year>) or YEAR=PATH")
    f.add_argument("--groups", nargs="+", required=True)
    f.add_argument("--years", nargs="+", choices=list(CONF_YEARS), default=None,
                   help="confirmation years to freeze (default all: 2024 2022 aurn2024); P3 is judged only with aurn2024")
    f.add_argument("--manifests", nargs="+", default=None, help=f"default {' '.join(DEFAULT_MANIFESTS)}")
    f.add_argument("--out", type=Path, default=Path("evidence/E17_frozen.json"))
    f.add_argument("--test-only", action="store_true", help="test freeze (marked; not under evidence/)")
    f.add_argument("--test-year", action="append", default=[], metavar="YEAR=UNITS,SHA,N[,synth]")
    f.add_argument("--test-created", default="", metavar="ISO_TIME")
    r = sub.add_parser("report", help="P1-P9 and the reading from the pulled confirmation run")
    r.add_argument("--frozen", type=Path, default=Path("evidence/E17_frozen.json"))
    r.add_argument("--runs", type=Path, default=Path("runs/e17_conf"))
    r.add_argument("--years", nargs="+", default=None, help="years to read (default every year of the frozen file)")
    r.add_argument("--out", type=Path, default=Path("evidence/E17_conf_report.md"))
    r.add_argument("--expect-frozen-sha256", default="")
    r.add_argument("--allow-incomplete", action="store_true", help="dry run only; marked, not under evidence/")
    r.add_argument("--test-group-dir", action="append", default=[], metavar="YEAR:GROUP=PATH")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/e17_conf_report.py", *(argv if argv is not None else sys.argv[1:])])
    return run_freeze(args, command) if args.cmd == "freeze" else run_report(args, command)


if __name__ == "__main__":
    sys.exit(main())
