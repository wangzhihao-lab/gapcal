"""Write the job list of the E11 runs on the cloud machine (one job = one dataset x scheme x deployment range).

Each line of the list is ``<job id><TAB><command>``; the command is run by cloud/run_pool.sh from the project root
(``~/gapcal`` on the cloud machine). It runs ``code/e11_dev.py run`` on one chunk of deployments and then
``cloud/check_chunk.py``, which fails the job when the chunk's deploy.csv does not hold every deployment of the
chunk or failures.csv is not empty (e11_dev.py logs a failed deployment and still exits 0). ``${POOL_RESUME:-}`` is
empty on the first attempt and ``--resume`` when run_pool.sh starts the job again.

Phases:
* ``dev``: the development set of plan/E11_design.md section 1 (aqi36, aqi437, aurn_pm25, nrel_al deployments
  0-29 of every scheme; aqs_pm25 0-9; metr_la, pems_bay 0-19); output runs/e11_dev/<dataset>_<scheme>_<a>_<b>
  (b exclusive), log logs/e11_dev_<same name>.log.
* ``full``: the reporting set of plan/E11_design.md section 1 (aqi36 deployments 30-299 of every scheme; aqi437
  30-199; aurn_pm25, nrel_al 30-149; aqs_pm25 10-49; metr_la, pems_bay 20-149); output runs/e11_full/<dataset>_
  <scheme>_<a>_<b> (b exclusive), log logs/e11_full_<same name>.log. Same as ``custom`` with these ranges.
* ``custom``: datasets, schemes, deployment range and output prefix from the command line;
  either ``--datasets`` with one ``--deploy-start``/``--deploy-end`` for all of them, or ``--ranges ds:a:b ...``
  with one range per dataset.

Chunk size: as many deployments as fit in CHUNK_MAX_SEC (15 minutes on one local core) at the per-deployment
estimate of SEC_PER_DEPLOY, then the range is split into that many near-equal chunks (10-15 minutes each for the
development set). The list is sorted by estimated duration, longest first.

* ``e12``: the E12 runs of plan/E12_design.md section 2, for cloud/run_pool_mem.py. Each line is
  ``<job id><TAB><class><TAB><command>``; class ``<driver>_<dataset>`` with driver ``ours`` (code/e12_ours.py run,
  the 14 E11 variants plus the ablation), ``cheap`` or ``heavy`` (code/e12_opponents.py cheap / heavy; heavy with
  the method groups of heavy_method_set). Deployments: the opponents on every reporting deployment (E12_OPP_RANGES),
  ours on the first 50 of every cell (E12_OURS_RANGES, aqs_pm25 20); three schemes. A chunk is one dataset, one
  scheme, one run of consecutive deployments, about E12_CHUNK_TARGET_SEC (8 minutes) at E12_SEC_PER_DEPLOY. The
  first two deployments of the cluster scheme of every class are probe chunks of one deployment each, placed first
  and interleaved over the classes (first probes of all classes, then the second probes), so that the pool measures
  the memory peak of every class within minutes; then the other chunks, longest estimate first. Every command
  ends with ``&& cloud/check_chunk.py --kind <driver> ...``. Output ``<out root>/e12_<driver>/<block>`` (out root
  default ``runs``), log ``logs/<log stem>_<driver>_<block>.log`` (log stem default ``e12``), block
  ``<dataset>_<scheme>_<a>_<b>`` (b exclusive), job id ``<driver>_<block>``. For a short local dry run:
  ``--only-datasets ...`` and ``--limit-per-cell N`` (first N deployments of every cell and driver). The summary
  (per class and in total: chunks, deployments, estimated CPU hours; probe chunks) goes to standard output.

* ``e13_admin``: E13-B (plan/E13_design.md section 2), the administrative deployments of code/e13_admin.py
  (hold-out "cluster", deployments 1000 + j) for cloud/run_pool_mem.py. The deployments of every dataset are read
  from ``<admin splits dir>/admin_units.csv`` (``--admin-splits-dir``, default E13_ADMIN_SPLITS_DIR). Three columns
  as ``e12``; class ``<driver>_<dataset>``; drivers ``ours`` (code/e12_ours.py run, with the ablation), ``cheap``
  (code/e12_opponents.py cheap) and ``heavy`` (code/e13_admin.py heavy, the groups of heavy_method_set), all with
  ``--splits-dir <admin splits dir>``. Chunks: ours one deployment each; cheap and heavy about E12_CHUNK_TARGET_SEC
  at E12_SEC_PER_DEPLOY. The first two deployments of every class are probe chunks (one deployment each), placed
  first and interleaved as in ``e12``; then the rest, longest estimate first. Output
  ``runs/e13_admin/<driver>/<block>``, log ``logs/e13_admin_<driver>_<block>.log``, block
  ``<dataset>_cluster_<a>_<b>``, job id ``adm_<driver>_<block>`` (prefixed so that the ids stay distinct from those
  of the other E13 list when both lists run in the same status directory); every command ends with
  ``&& cloud/check_chunk.py --kind <driver> ...``. ``--only-datasets`` and ``--limit-per-cell N`` (first N
  deployments of every dataset and driver) for the local dry run; ``--out-root`` and ``--log-stem`` move the
  output (default ``runs/e13_admin`` and ``e13_admin``). Summary as ``e12``.

* ``e13_alpha``: E13-D (plan/E13_design.md section 4), the three E12 drivers at alpha = E13_ALPHA (0.05) through
  code/e13_alpha.py, on the frozen splits (E12_SPLITS_DIR), for cloud/run_pool_mem.py. Datasets E13_ALPHA_DATASETS
  (the five environment networks), three schemes, the first 20 reporting deployments of every cell
  (E13_ALPHA_RANGES: 30-49; aqs_pm25 10-19). Three columns as ``e12``; class ``<driver>a05_<dataset>``; drivers
  ``ours`` (e12_ours run, with the ablation), ``cheap``, ``heavy`` (method groups E13_ALPHA_HEAVY_SET = snap jx).
  Chunks, probe chunks (first two cluster deployments of every class, interleaved) and order as ``e12``. Output
  ``runs/e13_alpha/<driver>/<block>``, log ``logs/e13_alpha_<driver>_<block>.log``, job id
  ``a05_<driver>_<block>``; every command ends with ``&& cloud/check_chunk.py --kind <driver> ...`` (heavy with
  ``--method-set snap jx``). ``--only-datasets``, ``--limit-per-cell``, ``--out-root``, ``--log-stem`` as ``e13_admin``.
  The heavy estimates are E12's (all groups), so its CPU hours are an upper bound.

* ``e14_sens``: E14, sensitivity of our method to fewer Gamma masks (F) and fewer calibration times (G) through
  code/e14_sens.py run (e12_ours run with the ablation; Gamma per type, the default), on the frozen splits
  (E12_SPLITS_DIR), for cloud/run_pool_mem.py. Datasets E14_SENS_DATASETS (aqi437, aqi36), hold-out ``cluster``
  only, deployments E14_SENS_RANGE (30-49), settings E14_SENS_SETTINGS (F, G, calibration take) = (0.25, 1),
  (0.5, 1), (1, 0.25), (1, 0.5) with the latest calibration times (the default of e14_sens.py, no --cal-take in the
  command) and (1, 0.25), (1, 0.5) with ``--cal-take uniform`` (times spread over the whole calibration span). Three
  columns as ``e12``; setting tag ``f025g100`` etc., ``u`` appended for uniform (``f100g025u``;
  e14_sens.setting_tag); class
  ``sens_<tag>_<dataset>``; job id ``sens_<tag>_<block>``; output ``runs/e14_sens/<tag>/<block>``, log
  ``logs/e14_sens_<tag>_<block>.log``. Chunks as ``e12`` at E12_SEC_PER_DEPLOY["ours"] (the full-size estimate, an
  upper bound for the reduced runs); the first two deployments of every class are probe chunks (one deployment
  each), interleaved, then the rest, longest first. Every command ends with
  ``&& cloud/check_chunk.py --kind sens --gamma-frac F --cal-frac G [--cal-take uniform] ...``. ``--only-datasets``,
  ``--limit-per-cell`` (first N deployments of every class), ``--out-root``, ``--log-stem`` as ``e13_admin``.

* ``e13_deep``: E13-C (plan/E13_design.md section 8), the IGNNK base with the six calibration variants through
  code/e13_deep.py run, for cloud/run_pool_mem.py. Cells E13_DEEP_CELLS (split, dataset, scheme, [start, end)):
  aqi437 cluster and random 30-49 and aqi36 cluster, isolated and random 30-49 on the frozen splits (split
  ``frozen`` = E12_SPLITS_DIR), aqi437 administrative deployments 1000-1039 (split ``admin`` = E13_ADMIN_SPLITS_DIR,
  hold-out name ``cluster``; the range is checked against its admin_units.csv). Three columns as ``e12``; class
  ``deep_<dataset>`` (frozen and admin cells of a dataset share it); job id ``deep_<split>_<block>``; output
  ``runs/e13_deep/<split>/<block>``, log ``logs/e13_deep_<split>_<block>.log``. Chunks of E13_DEEP_PER_CHUNK (2)
  deployments; the first two deployments of the first cluster cell of every class are probe chunks (one deployment
  each), interleaved, then the rest, longest first. Estimates E13_DEEP_SEC_PER_DEPLOY. Every command ends with
  ``&& cloud/check_chunk.py --kind deep ...``. One thread per process: run_pool_mem.py sets OMP / OPENBLAS / MKL /
  VECLIB to 1, e13_deep.py sets torch's intra- and inter-op threads to 1 and runs under threadpool_limits(1).
  ``--schemes`` keeps only the cells of these schemes; ``--only-datasets``, ``--limit-per-cell`` (first N
  deployments of every cell), ``--out-root``, ``--log-stem`` as ``e13_admin`` (defaults ``runs/e13_deep``,
  ``e13_deep``). The external IGNNK file must be on the machine (cloud/push.sh with PUSH_IGNNK=1).

* ``e15_loo``: E15 (plan/E13_design.md section 16), the leave-one-out pool with an extrapolating location scale
  through code/e15_loo_scale.py run (variants loo_global_sc, loo_t_sc, loo_d1_sc, loo_n_sc, loo_nt_sc; KRG and LR),
  on the frozen splits (E12_SPLITS_DIR), for cloud/run_pool_mem.py. Datasets E15_LOO_DATASETS (the five environment
  networks), three schemes, the deployments of E12_OURS_RANGES (the ablation subset: first 50 of every cell, aqs_pm25
  first 20). Three columns as ``e12``; class ``e15_<dataset>``; job id ``loo_<block>``; output
  ``runs/e15_loo/<block>``, log ``logs/e15_loo_<block>.log``. Chunks about E12_CHUNK_TARGET_SEC at
  E15_LOO_SEC_PER_DEPLOY (an estimate: E12_SEC_PER_DEPLOY["ours"] x E15_LOO_SEC_FACTOR = 0.5, not measured on the
  cloud machine); the first two cluster deployments of every class are probe chunks (one deployment each),
  interleaved, then the rest, longest first. Every command ends with ``&& cloud/check_chunk.py --kind e15 ...``.
  ``--only-datasets``, ``--limit-per-cell`` (first N deployments of every cell), ``--out-root``, ``--log-stem`` as
  ``e13_admin`` (defaults ``runs/e15_loo``, ``e15_loo``).

* ``e17_dev``: E17 development stage (plan/E17_design.md sections 2 and 2.1), code/e17_dev.py run (the S floors
  gam_t_<cal>_fXX, the O floors gam_t_<cal>_oXX, loo_global_sc, gam_nt_global, gamma_global, g; KRG and LR), for
  cloud/run_pool_mem.py. Three splits: ``admin`` (E13_ADMIN_SPLITS_DIR, the geometric pool, hold-out name
  ``cluster``; the deployments of E17_ADMIN_RANGES: aqi437 1000-1039, aqs_pm25 1000-1043, aurn_pm25 1000-1011,
  checked against its admin_units.csv), ``fam`` (E17_FAM_SPLITS_DIR, the pool of the other administrative units of
  code/e17_fampool.py, same deployments and check, command with ``--fold-by mask``) and ``synth`` (E12_SPLITS_DIR;
  schemes cluster and isolated, E17_SYNTH_RANGES: aqi36, aqi437, aurn_pm25 30-39, aqs_pm25 10-19). Three columns as
  ``e12``; class ``e17_<dataset>`` for admin and synth (they share it), ``e17fam_<dataset>`` for fam (a lighter pool:
  11-43 masks instead of 250); job id ``e17_<split>_<block>``; output ``runs/e17_dev/<split>/<block>``, log
  ``logs/e17_dev_<split>_<block>.log``. Chunks and estimates as E12 ``ours`` (E12_SEC_PER_DEPLOY["ours"]; fam uses
  the same seconds as admin until measured): admin and fam one deployment per chunk (as e13_admin ours), synth about
  E12_CHUNK_TARGET_SEC (one deployment per chunk on aqi437 and aqs_pm25). The first two deployments of every class
  are probe chunks (the first cell of the class: admin when the dataset has one, else its synth cluster cell; fam for
  the fam classes), interleaved, then the rest, longest first. Every command ends with ``&& cloud/check_chunk.py
  --kind e17 ...``. ``--schemes`` filters the synth cells only; ``--only-datasets``, ``--limit-per-cell`` (first N
  deployments of every cell), ``--out-root``, ``--log-stem`` as ``e13_admin`` (defaults ``runs/e17_dev``,
  ``e17_dev``).

* ``e17_conf``: E17 confirmation stage (plan/E17_design.md sections 3, 3.1 and 4), AQS hourly PM2.5 of the
  confirmation years E17C_YEARS (2024, 2022; data ``data_e17/y<year>``, dataset name ``aqs_pm25``), for
  cloud/run_pool_mem.py. Cells (year x split x group): split ``admin`` (``splits/e17_conf_y<year>_admin``, the
  leave-one-state-out deployments of code/e13_admin.py make-splits with the geometric pool, hold-out name
  ``cluster``, deployments E17C_ADMIN_RANGES: 2024 1000-1045, 2022 1000-1041, checked against its admin_units.csv)
  with groups ``ours`` (code/e12_ours.py run, with the ablation), ``e17geo`` (code/e17_dev.py run, default folds),
  ``cheap`` (code/e12_opponents.py cheap) and ``heavy`` (code/e13_admin.py heavy with the method groups of
  heavy_method_set, exactly the E13-B command); split ``fam`` (``splits/e17_conf_y<year>_fam``, code/e17_fampool.py
  make-splits of the admin directory: the pool of the other states; same deployments and check) with group ``e17fam``
  (code/e17_dev.py run --fold-by mask); split ``synth`` (2024 only, ``splits/e17_conf_y2024_synth``, code/e12_splits.py
  dump; schemes cluster and isolated, deployments 10-19) with groups ``ours``, ``e17geo``, ``cheap`` and ``heavy``
  (heavy through code/e12_opponents.py heavy, as E12 on the synthetic splits; same method groups). Three columns as
  ``e12``; class ``c17<group>_y<year>`` (admin, fam and synth cells of a group and year share it); job id
  ``c17_y<year>_<group>_<block>``; output ``runs/e17_conf/y<year>/<group>/<block>``, log
  ``logs/e17_conf_y<year>_<group>_<block>.log``. Chunks: ours, e17geo, e17fam one deployment per chunk on the admin and
  fam splits (as e13_admin ours), everything else about E12_CHUNK_TARGET_SEC (e12_chunk_ranges). The first two
  deployments of every class are probe chunks (the class's admin or fam cell), interleaved, then the rest, longest
  first. Every command ends with ``&& cloud/check_chunk.py --kind ours|e17|cheap|heavy ...`` (the existing kinds: the
  check reads only the chunk's output directory). Estimates (E17C_SEC_2023, ESTIMATES, not measured on these years):
  the 2023 cloud seconds per deployment of the same job type (cloud_status/jobs.tsv of the E12 and E13-B runs; e17geo
  as ours, an upper bound; e17fam the local acceptance run of plan/E17_design.md 2.1) times (n_year / 778)^2, n the
  station count (2024 860, 2022 728, 2023 778). AURN 2024 (added 2026-11-12, plan/E17_conf_inputs_aurn.md) is the
  third "year" label ``aurn2024``: dataset ``aurn_pm25``, data ``data_e17/aurn2024``; split ``admin``
  (``splits/e17_conf_aurn2024_admin``, leave-one-region-out 1000-1011, checked against its admin_units.csv) with
  ``ours``, ``e17geo``, ``cheap``, ``heavy`` (the E13-B command for AURN: heavy through code/e13_admin.py heavy,
  heavy_method_set("aurn_pm25")); split ``fam`` (``splits/e17_conf_aurn2024_fam``, 11 masks per deployment) with
  ``e17fam``; split ``synth`` (``splits/e17_conf_aurn2024_synth``, schemes cluster, isolated and random, deployments
  30-39) with ``ours``, ``e17geo``, ``cheap``, ``heavy`` (as E12 on the AURN synthetic splits). Its tag replaces
  ``y<year>`` everywhere: class ``c17<group>_aurn2024``, job id ``c17_aurn2024_<group>_<block>``, output
  ``runs/e17_conf/aurn2024/<group>/<block>``, log ``logs/e17_conf_aurn2024_<group>_<block>.log``. Its estimate is
  the 2023 cloud seconds of the same AURN job type (E17C_SEC_2023_AURN) times (106 / 98)^2. The AQS lines are the
  same, line for line, with or without aurn2024. ``--years`` (``2024 2022 aurn2024``, default all three) and
  ``--groups`` keep only those years and groups; ``--schemes`` filters the synth cells only (random exists only for
  AURN); ``--limit-per-cell`` (first N deployments of every cell), ``--out-root``, ``--log-stem`` as ``e13_admin``
  (defaults ``runs/e17_conf``, ``e17_conf``). Before writing, the splits and data files of every cell must exist
  (they reach the cloud machine only with PUSH_E17_CONF=1 cloud/push.sh); nothing is read from the data files.

Run (from the project root):
    .venv/bin/python -I cloud/make_jobs.py --phase dev \
    --out cloud/jobs_e11_dev.txt
    (full phase: --phase full --out cloud_status/jobs_e11_full.txt;
    E12: --phase e12 --out cloud_status/jobs_e12.txt;
    E12 local dry run: --phase e12 --out cloud_status/jobs_e12_dry.txt --only-datasets aqi36 aurn_pm25
    --limit-per-cell 2 --out-root runs/_e12_dryrun --log-stem e12_dryrun;
    E13-B: --phase e13_admin --out cloud_status/jobs_e13_admin.txt;
    E13-D: --phase e13_alpha --out cloud_status/jobs_e13_alpha.txt;
    E14: --phase e14_sens --out cloud_status/jobs_e14_sens.txt;
    E13-C: --phase e13_deep --out cloud_status/jobs_e13_deep.txt;
    E15: --phase e15_loo --out cloud_status/jobs_e15_loo.txt;
    E17 development: --phase e17_dev --out cloud_status/jobs_e17_dev.txt;
    E17 confirmation: --phase e17_conf --out cloud_status/jobs_e17_conf.txt [--years 2024 2022 aurn2024]
    [--groups ours e17fam])
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["DEV_RANGES", "E12_CHUNK_TARGET_SEC", "E12_DRIVERS", "E12_OPP_RANGES", "E12_OURS_RANGES", "E12_RANGES",
           "E12_SEC_PER_DEPLOY", "E13_ADMIN_SPLITS_DIR", "E13_ALPHA", "E13_ALPHA_DATASETS", "E13_ALPHA_HEAVY_SET",
           "E13_ALPHA_RANGES", "E13_DEEP_CELLS", "E13_DEEP_PER_CHUNK", "E13_DEEP_SEC_PER_DEPLOY", "E13_DEEP_SPLITS",
           "E14_CAL_TAKES", "E14_SENS_DATASETS", "E14_SENS_RANGE", "E14_SENS_SETTINGS", "E15_LOO_DATASETS",
           "E15_LOO_SEC_PER_DEPLOY", "E17C_ADMIN_RANGES", "E17C_ALL_SYNTH_SCHEMES", "E17C_AQS_YEARS", "E17C_AURN",
           "E17C_AURN_N_SENSORS", "E17C_DATASETS", "E17C_GROUPS", "E17C_N_SENSORS", "E17C_SEC_2023",
           "E17C_SEC_2023_AURN", "E17C_SPLIT_GROUPS", "E17C_SYNTH", "E17C_SYNTH_RANGE", "E17C_SYNTH_SCHEMES",
           "E17C_SYNTH_YEARS", "E17C_YEARS",
           "E17_ADMIN_RANGES", "E17_SYNTH_RANGES", "E17_SYNTH_SCHEMES", "FULL_RANGES",
           "PHASE_DEFAULTS", "SCHEMES", "SEC_PER_DEPLOY", "E12Job", "E13AdminJob", "E13AlphaJob", "E13DeepJob",
           "E14SensJob", "E15LooJob", "E17ConfJob", "E17DevJob", "Job", "admin_deploys", "check_e13_deep_admin",
           "check_e17_conf_inputs", "chunk_ranges", "e12_chunk_ranges", "e12_summary", "e13_alpha_summary",
           "e13_deep_summary", "e14_sens_summary", "e14_setting_tag", "e15_loo_summary", "e17_conf_cells",
           "e17_conf_sec", "e17_conf_summary", "e17_dev_summary", "e17c_data_dir", "e17c_splits_dir",
           "e17c_tag", "heavy_method_set", "main", "make_e12_jobs", "make_e13_admin_jobs", "make_e13_alpha_jobs",
           "make_e13_deep_jobs", "make_e14_sens_jobs", "make_e15_loo_jobs", "make_e17_conf_jobs", "make_e17_dev_jobs",
           "make_jobs"]

# Seconds per deployment of code/e11_dev.py on one local core (M5, smoke 2026-11-11 and E10 timings).
SEC_PER_DEPLOY: dict[str, float] = {
    "aqi36": 60.0,
    "aurn_pm25": 85.0,
    "nrel_al": 90.0,
    "metr_la": 120.0,
    "pems_bay": 175.0,
    "aqi437": 215.0,
    "aqs_pm25": 310.0,
}
SCHEMES: tuple[str, ...] = ("random", "cluster", "isolated")  # code/e7_assumptions.SCHEMES
# plan/E11_design.md section 1: the development deployments [start, end) of every scheme.
DEV_RANGES: dict[str, tuple[int, int]] = {
    "aqi36": (0, 30), "aqi437": (0, 30), "aurn_pm25": (0, 30), "nrel_al": (0, 30),
    "aqs_pm25": (0, 10), "metr_la": (0, 20), "pems_bay": (0, 20),
}
# plan/E11_design.md section 1: the reporting deployments [start, end) of every scheme (disjoint from DEV_RANGES).
FULL_RANGES: dict[str, tuple[int, int]] = {
    "aqi36": (30, 300), "aqi437": (30, 200), "aurn_pm25": (30, 150), "nrel_al": (30, 150),
    "aqs_pm25": (10, 50), "metr_la": (20, 150), "pems_bay": (20, 150),
}
# phase -> (ranges, output root, log stem)
PHASE_DEFAULTS: dict[str, tuple[dict[str, tuple[int, int]], str, str]] = {
    "dev": (DEV_RANGES, "runs/e11_dev", "e11_dev"),
    "full": (FULL_RANGES, "runs/e11_full", "e11_full"),
}
CHUNK_MAX_SEC = 900.0
PYTHON = ".venv/bin/python"

# ----------------------------------------------------------------------------- E12 constants

E12_DRIVERS: tuple[str, ...] = ("ours", "cheap", "heavy")
E12_SPLITS_DIR = "splits/cloud_c9i_20261111"
# plan/E12_design.md sections 1, 2.1, 2.2: the opponents on every reporting deployment [start, end) of every scheme.
E12_OPP_RANGES: dict[str, tuple[int, int]] = dict(FULL_RANGES)
# plan/E12_design.md 2.3 (task of 2026-11-11): ours + ablation on the first 50 reporting deployments of every cell
# (aqs_pm25: the first 20).
E12_OURS_RANGES: dict[str, tuple[int, int]] = {
    "aqi36": (30, 80), "aqi437": (30, 80), "aurn_pm25": (30, 80), "nrel_al": (30, 80),
    "aqs_pm25": (10, 30), "metr_la": (20, 70), "pems_bay": (20, 70),
}
E12_RANGES: dict[str, dict[str, tuple[int, int]]] = {
    "ours": E12_OURS_RANGES, "cheap": E12_OPP_RANGES, "heavy": E12_OPP_RANGES,
}
# Estimated seconds per deployment on one core, per driver. Estimates from plan/E12_design.md section 4 and
# plan/E12_facts.md section 5 (ours: E11 cloud timings x 1.8 for the ablation; cheap: E7/E6 local means; heavy: E7
# group seconds with LSCP-JX scaled to 2,000 test times, aqs_pm25 not measured). The real values are the ones measured
# on the cloud machine; only the chunk sizes and the order of the list depend on these numbers.
E12_SEC_PER_DEPLOY: dict[str, dict[str, float]] = {
    "ours": {"aqi36": 80.0, "aurn_pm25": 145.0, "nrel_al": 180.0, "metr_la": 245.0, "pems_bay": 365.0,
             "aqi437": 590.0, "aqs_pm25": 560.0},
    "cheap": {"aqi36": 3.5, "aurn_pm25": 12.0, "nrel_al": 13.0, "metr_la": 21.0, "pems_bay": 47.0,
              "aqi437": 110.0, "aqs_pm25": 122.0},
    "heavy": {"aqi36": 25.0, "aurn_pm25": 80.0, "nrel_al": 100.0, "metr_la": 60.0, "pems_bay": 110.0,
              "aqi437": 150.0, "aqs_pm25": 350.0},
}
E12_CHUNK_TARGET_SEC = 480.0  # about 8 minutes per chunk
E12_PROBES_PER_CLASS = 2  # probe chunks (one deployment each) per class
E12_PROBE_SCHEME = "cluster"
# Method groups of code/e12_opponents.py heavy (its OPEN_ALL on every dataset, OPEN_AQI on the AQI networks).
HEAVY_GROUPS_ALL: tuple[str, ...] = ("snap", "condconf", "jx", "jx_dist")
HEAVY_GROUPS_AQI: tuple[str, ...] = ("sw_pool", "fx")
HEAVY_AQI: tuple[str, ...] = ("aqi36", "aqi437")
# driver -> (script, subcommand)
E12_SCRIPT: dict[str, tuple[str, str]] = {
    "ours": ("code/e12_ours.py", "run"), "cheap": ("code/e12_opponents.py", "cheap"),
    "heavy": ("code/e12_opponents.py", "heavy"),
}

# ----------------------------------------------------------------------------- E13-B constants

E13_ADMIN_SPLITS_DIR = "splits/admin_20261111"
E13_ADMIN_SCHEME = "cluster"  # the administrative deployments are stored under the hold-out name "cluster"
E13_ADMIN_ID_PREFIX = "adm_"
# driver -> (script, subcommand); heavy goes through code/e13_admin.py, which opens the group caps beyond 300
E13_ADMIN_SCRIPT: dict[str, tuple[str, str]] = {
    "ours": ("code/e12_ours.py", "run"), "cheap": ("code/e12_opponents.py", "cheap"),
    "heavy": ("code/e13_admin.py", "heavy"),
}

# ----------------------------------------------------------------------------- E13-D constants

E13_ALPHA = 0.05  # plan/E13_design.md section 4: the second level (95%)
E13_ALPHA_SCRIPT = "code/e13_alpha.py"
E13_ALPHA_DATASETS: tuple[str, ...] = ("aqi36", "aqi437", "aurn_pm25", "nrel_al", "aqs_pm25")
# The first 20 reporting deployments of every cell (aqs_pm25: the first 10), within FULL_RANGES.
E13_ALPHA_RANGES: dict[str, tuple[int, int]] = {
    "aqi36": (30, 50), "aqi437": (30, 50), "aurn_pm25": (30, 50), "nrel_al": (30, 50), "aqs_pm25": (10, 20),
}
E13_ALPHA_HEAVY_SET: tuple[str, ...] = ("snap", "jx")

# ----------------------------------------------------------------------------- E14 constants

E14_SENS_SCRIPT = "code/e14_sens.py"
E14_SENS_DATASETS: tuple[str, ...] = ("aqi437", "aqi36")
E14_SENS_SCHEME = "cluster"
E14_SENS_RANGE: tuple[int, int] = (30, 50)  # deployments [start, end) of every dataset and setting
# (gamma_frac F, cal_frac G, cal_take): fewer Gamma masks at all calibration times; fewer calibration times with all
# masks, either the latest ones (shorter, later span) or spread evenly over the whole span (same span, fewer times)
E14_SENS_SETTINGS: tuple[tuple[float, float, str], ...] = (
    (0.25, 1.0, "latest"), (0.5, 1.0, "latest"), (1.0, 0.25, "latest"), (1.0, 0.5, "latest"),
    (1.0, 0.25, "uniform"), (1.0, 0.5, "uniform"))
E14_CAL_TAKES: tuple[str, ...] = ("latest", "uniform")  # code/e14_sens.CAL_TAKES
E14_SENS_ID_PREFIX = "sens_"

# ----------------------------------------------------------------------------- E13-C constants

PROJECT_ROOT = Path(__file__).resolve().parents[1]
E13_DEEP_SCRIPT = "code/e13_deep.py"
E13_DEEP_ID_PREFIX = "deep_"
E13_DEEP_DRIVER = "deep"
# split -> --splits-dir of code/e13_deep.py
E13_DEEP_SPLITS: dict[str, str] = {"frozen": E12_SPLITS_DIR, "admin": E13_ADMIN_SPLITS_DIR}
# plan/E13_design.md section 8, decision 2 (task of 2026-11-11): (split, dataset, scheme, start, end), end exclusive.
E13_DEEP_CELLS: tuple[tuple[str, str, str, int, int], ...] = (
    ("frozen", "aqi437", "cluster", 30, 50), ("frozen", "aqi437", "random", 30, 50),
    ("admin", "aqi437", E13_ADMIN_SCHEME, 1000, 1040),
    ("frozen", "aqi36", "cluster", 30, 50), ("frozen", "aqi36", "isolated", 30, 50),
    ("frozen", "aqi36", "random", 30, 50),
)
# Seconds per deployment of code/e13_deep.py on one core (task of 2026-11-11). plan/E13C_facts.md has no measured
# full deployment: its section 6 extrapolates about 2.5 min for the AQI-437 base part plus about half of E12's
# calibration seconds (unmeasured), section 1.5 measures about 45 s for the AQI-36 base part (E5). Only chunk order
# and the CPU-hour summary depend on these numbers.
E13_DEEP_SEC_PER_DEPLOY: dict[str, float] = {"aqi437": 360.0, "aqi36": 90.0}
E13_DEEP_PER_CHUNK = 2

# ----------------------------------------------------------------------------- E15 constants

E15_LOO_SCRIPT = "code/e15_loo_scale.py"
E15_LOO_ID_PREFIX = "loo_"
E15_LOO_DRIVER = "e15"
E15_LOO_DATASETS: tuple[str, ...] = ("aqi36", "aqi437", "aurn_pm25", "nrel_al", "aqs_pm25")
# Estimate (task of 2026-11-12): half of E12's ours seconds; the leave-one-out pool skips Gamma's scores and GBMs.
# Not measured on the cloud machine (locally, AQI-36 cluster #30 took 4.4 s here against 33.8 s for e12_ours run,
# runs/_e15_accept_20261112_002527), so the CPU hours are likely an over-estimate; only chunk sizes, order and the
# summary depend on it.
E15_LOO_SEC_FACTOR = 0.5
E15_LOO_SEC_PER_DEPLOY: dict[str, float] = {
    ds: E12_SEC_PER_DEPLOY["ours"][ds] * E15_LOO_SEC_FACTOR for ds in E15_LOO_DATASETS}

# ----------------------------------------------------------------------------- E17 constants

E17_SCRIPT = "code/e17_dev.py"
E17_DRIVER = "e17"
E17_ID_PREFIX = "e17_"
E17_FAM_SPLITS_DIR = "splits/admin_fam_20261112"  # code/e17_fampool.py make-splits of E13_ADMIN_SPLITS_DIR
# split -> --splits-dir of code/e17_dev.py
E17_SPLITS: dict[str, str] = {"admin": E13_ADMIN_SPLITS_DIR, "fam": E17_FAM_SPLITS_DIR, "synth": E12_SPLITS_DIR}
# split -> --fold-by of code/e17_dev.py (None: the driver's default, sensor; the command does not carry the flag)
E17_FOLD_BY: dict[str, str | None] = {"admin": None, "fam": "mask", "synth": None}
# split -> memory class prefix (fam: a separate, lighter class)
E17_CLASS_PREFIX: dict[str, str] = {"admin": "e17_", "fam": "e17fam_", "synth": "e17_"}
E17_SPLIT_NAMES: tuple[str, ...] = ("admin", "fam", "synth")
# plan/E17_design.md section 2: the administrative gaps of 2023 [start, end) (checked against admin_units.csv) and the
# synthetic cluster / isolated deployments [start, end)
E17_ADMIN_RANGES: dict[str, tuple[int, int]] = {
    "aqi437": (1000, 1040), "aqs_pm25": (1000, 1044), "aurn_pm25": (1000, 1012)}
E17_SYNTH_RANGES: dict[str, tuple[int, int]] = {
    "aqi36": (30, 40), "aqi437": (30, 40), "aurn_pm25": (30, 40), "aqs_pm25": (10, 20)}
E17_SYNTH_SCHEMES: tuple[str, ...] = ("cluster", "isolated")

# ----------------------------------------------------------------------------- E17 confirmation constants

E17C_ID_PREFIX = "c17_"
E17C_DATASET = "aqs_pm25"  # the AQS confirmation years keep the dataset name (data_e17/README.md)
E17C_AURN = "aurn2024"  # the AURN 2024 "year" label (plan/E17_conf_inputs_aurn.md; data_e17/README_aurn.md)
E17C_AQS_YEARS: tuple[int, ...] = (2024, 2022)
E17C_YEARS: tuple[int | str, ...] = (*E17C_AQS_YEARS, E17C_AURN)
# year label -> dataset name (the data file is <data dir>/clean/<dataset>.npz)
E17C_DATASETS: dict[int | str, str] = {2024: E17C_DATASET, 2022: E17C_DATASET, E17C_AURN: "aurn_pm25"}
E17C_GROUPS: tuple[str, ...] = ("ours", "e17geo", "cheap", "heavy", "e17fam")
# split -> groups run on it (plan/E17_design.md 3.1: the E13-B groups on the geometric pool, e17_dev on both pools)
E17C_SPLIT_GROUPS: dict[str, tuple[str, ...]] = {
    "admin": ("ours", "e17geo", "cheap", "heavy"), "fam": ("e17fam",), "synth": ("ours", "e17geo", "cheap", "heavy")}
# plan/E17_design.md 3.1 / plan/E17_conf_inputs.md section 2 / plan/E17_conf_inputs_aurn.md section 4: the
# leave-one-state (region) deployments [start, end), checked against admin_units.csv of the admin and the fam
# directory when the list is written
E17C_ADMIN_RANGES: dict[int | str, tuple[int, int]] = {2024: (1000, 1046), 2022: (1000, 1042), E17C_AURN: (1000, 1012)}
E17C_SYNTH_YEARS: tuple[int | str, ...] = (2024, E17C_AURN)
E17C_SYNTH_RANGE: tuple[int, int] = (10, 20)  # AQS 2024
E17C_SYNTH_SCHEMES: tuple[str, ...] = ("cluster", "isolated")  # AQS 2024
E17C_ALL_SYNTH_SCHEMES: tuple[str, ...] = ("cluster", "isolated", "random")
# year label -> (synthetic schemes, deployments [start, end)); AURN: plan/E17_design.md section 3, 30-39 as 2023 E17
E17C_SYNTH: dict[int | str, tuple[tuple[str, ...], tuple[int, int]]] = {
    2024: (E17C_SYNTH_SCHEMES, E17C_SYNTH_RANGE), E17C_AURN: (E17C_ALL_SYNTH_SCHEMES, (30, 40))}
# Stations of the AQS network per year (plan/E17_design.md 3.1); 2023 is the year the seconds were measured on.
E17C_N_SENSORS: dict[int, int] = {2023: 778, 2024: 860, 2022: 728}
# ESTIMATES. Seconds per deployment in 2023 per (group, "admin" or synthetic scheme): mean wall seconds of the
# succeeded jobs of the same type on the 64-vCPU cloud machine (cloud_status/jobs.tsv: E13-B adm_<driver>_aqs_pm25
# for "admin", E12 <driver>_aqs_pm25_<scheme> for the synthetic schemes; pulled 2026-11-12), rounded. e17geo has no
# cloud measurement: the ours seconds (an upper bound; the dev list does the same). e17fam: the local single-core
# acceptance run of plan/E17_design.md 2.1 (AQS #1034 with --fold-by mask, 69 s; cloud/RUNBOOK.md 18.2). The
# confirmation estimate multiplies by (n_year / n_2023)^2 (e17_conf_sec).
E17C_SEC_2023: dict[tuple[str, str], float] = {
    ("ours", "admin"): 463.0, ("ours", "cluster"): 500.0, ("ours", "isolated"): 444.0,
    ("e17geo", "admin"): 463.0, ("e17geo", "cluster"): 500.0, ("e17geo", "isolated"): 444.0,
    ("cheap", "admin"): 101.0, ("cheap", "cluster"): 230.0, ("cheap", "isolated"): 228.0,
    ("heavy", "admin"): 214.0, ("heavy", "cluster"): 321.0, ("heavy", "isolated"): 348.0,
    ("e17fam", "admin"): 69.0,
}
# AURN: stations in 2023 (data/clean/aurn_pm25.npz) and 2024 (plan/E17_conf_inputs_aurn.md section 2).
E17C_AURN_N_SENSORS: dict[int | str, int] = {2023: 98, E17C_AURN: 106}
# ESTIMATES. Seconds per AURN deployment in 2023, the same way as E17C_SEC_2023 (total wall seconds / deployments of
# the succeeded jobs in cloud_status/jobs.tsv: E13-B adm_<driver>_aurn_pm25 for "admin", E12
# <driver>_aurn_pm25_<scheme>; computed 2026-11-12, rounded). e17geo = ours (upper bound). e17fam has no AURN
# measurement on the cloud machine: the ours admin seconds (upper bound, as the e17_dev list does for fam).
E17C_SEC_2023_AURN: dict[tuple[str, str], float] = {
    ("ours", "admin"): 131.0, ("ours", "cluster"): 129.0, ("ours", "isolated"): 136.0, ("ours", "random"): 136.0,
    ("e17geo", "admin"): 131.0, ("e17geo", "cluster"): 129.0, ("e17geo", "isolated"): 136.0,
    ("e17geo", "random"): 136.0,
    ("cheap", "admin"): 9.0, ("cheap", "cluster"): 11.0, ("cheap", "isolated"): 16.0, ("cheap", "random"): 15.0,
    ("heavy", "admin"): 26.0, ("heavy", "cluster"): 45.0, ("heavy", "isolated"): 46.0, ("heavy", "random"): 47.0,
    ("e17fam", "admin"): 131.0,
}
# group -> (script, subcommand, check kind); heavy on the admin split goes through code/e13_admin.py heavy
E17C_SCRIPT: dict[str, tuple[str, str, str]] = {
    "ours": ("code/e12_ours.py", "run", "ours"), "e17geo": (E17_SCRIPT, "run", E17_DRIVER),
    "e17fam": (E17_SCRIPT, "run", E17_DRIVER), "cheap": ("code/e12_opponents.py", "cheap", "cheap"),
    "heavy": ("code/e12_opponents.py", "heavy", "heavy"),
}


@dataclass(frozen=True)
class Job:
    """One chunk of deployments.

    Attributes:
        name: Job id and directory name, ``<dataset>_<scheme>_<start>_<end>``.
        dataset: Dataset name of code/e11_dev.py.
        scheme: Hold-out scheme.
        start: First deployment.
        end: One past the last deployment.
        out_dir: Output directory (relative to the project root).
        log_file: Log file of e11_dev.py (relative to the project root).
        est_sec: Estimated seconds on one local core.
    """

    name: str
    dataset: str
    scheme: str
    start: int
    end: int
    out_dir: str
    log_file: str
    est_sec: float

    def command(self) -> str:
        """The shell command of this job (run from the project root)."""
        run = [PYTHON, "-I", "code/e11_dev.py", "run", "--data-dir", "data", "--out-dir", self.out_dir,
               "--log-file", self.log_file, "--datasets", self.dataset, "--schemes", self.scheme,
               "--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        check = [PYTHON, "-I", "cloud/check_chunk.py", "--out-dir", self.out_dir, "--dataset", self.dataset,
                 "--scheme", self.scheme, "--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"

    def line(self) -> str:
        """The job-list line: id, TAB, command."""
        return f"{self.name}\t{self.command()}"


def chunk_ranges(start: int, end: int, sec_per_deploy: float, max_sec: float = CHUNK_MAX_SEC,
                 per_chunk: int | None = None) -> list[tuple[int, int]]:
    """Split [start, end) into near-equal consecutive chunks.

    Args:
        start: First deployment.
        end: One past the last deployment.
        sec_per_deploy: Estimated seconds per deployment.
        max_sec: Longest chunk in estimated seconds (ignored when per_chunk is given).
        per_chunk: Largest number of deployments per chunk (overrides max_sec).

    Returns:
        The chunks as (start, end) pairs, in order, covering [start, end) once.

    Raises:
        ValueError: If the range is empty or the sizes are not positive.
    """
    if end <= start:
        raise ValueError(f"empty deployment range [{start}, {end})")
    if sec_per_deploy <= 0 or max_sec <= 0:
        raise ValueError("seconds must be positive")
    cap = per_chunk if per_chunk is not None else max(1, math.floor(max_sec / sec_per_deploy))
    if cap < 1:
        raise ValueError("per_chunk must be >= 1")
    n = end - start
    k = math.ceil(n / cap)
    base, extra = divmod(n, k)
    out: list[tuple[int, int]] = []
    a = start
    for i in range(k):
        b = a + base + (1 if i < extra else 0)
        out.append((a, b))
        a = b
    return out


def make_jobs(ranges: dict[str, tuple[int, int]], schemes: Sequence[str], out_root: str, log_stem: str,
              per_chunk: int | None = None, max_sec: float = CHUNK_MAX_SEC) -> list[Job]:
    """All chunks of the given datasets and schemes, longest estimated duration first.

    Args:
        ranges: Deployment range [start, end) per dataset.
        schemes: Hold-out schemes.
        out_root: Directory of the chunk directories (relative to the project root).
        log_stem: Log files are logs/<log_stem>_<job name>.log.
        per_chunk: Largest number of deployments per chunk (default from max_sec).
        max_sec: Longest chunk in estimated seconds.

    Returns:
        The jobs, sorted by estimated seconds (descending), then by name.

    Raises:
        ValueError: For an unknown dataset or scheme.
    """
    jobs: list[Job] = []
    for ds, (start, end) in ranges.items():
        if ds not in SEC_PER_DEPLOY:
            raise ValueError(f"unknown dataset {ds}")
        for scheme in schemes:
            if scheme not in SCHEMES:
                raise ValueError(f"unknown scheme {scheme}")
            for a, b in chunk_ranges(start, end, SEC_PER_DEPLOY[ds], max_sec, per_chunk):
                name = f"{ds}_{scheme}_{a}_{b}"
                jobs.append(Job(name=name, dataset=ds, scheme=scheme, start=a, end=b,
                                out_dir=f"{out_root.rstrip('/')}/{name}", log_file=f"logs/{log_stem}_{name}.log",
                                est_sec=(b - a) * SEC_PER_DEPLOY[ds]))
    jobs.sort(key=lambda j: (-j.est_sec, j.name))
    return jobs


def summary(jobs: Sequence[Job]) -> str:
    """Chunk count and local single-core CPU hours, in total and per dataset."""
    total_h = sum(j.est_sec for j in jobs) / 3600
    lines = [f"chunks {len(jobs)}; deployments {sum(j.end - j.start for j in jobs)}; local single-core CPU hours "
             + f"{total_h:.2f}"]
    for ds in SEC_PER_DEPLOY:
        sub = [j for j in jobs if j.dataset == ds]
        if sub:
            lines.append(f"  {ds}: chunks {len(sub)}, deployments {sum(j.end - j.start for j in sub)}, "
                         f"CPU hours {sum(j.est_sec for j in sub) / 3600:.2f}, longest chunk "
                         f"{max(j.est_sec for j in sub) / 60:.1f} min")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- E12


def heavy_method_set(dataset: str) -> tuple[str, ...]:
    """Method groups of the heavy opponents on a dataset (sw_pool and fx only on the AQI networks)."""
    return HEAVY_GROUPS_ALL + (HEAVY_GROUPS_AQI if dataset in HEAVY_AQI else ())


@dataclass(frozen=True)
class E12Job:
    """One E12 chunk: one driver, dataset, scheme and run of consecutive deployments.

    Attributes:
        driver: "ours", "cheap" or "heavy".
        dataset: Dataset name.
        scheme: Hold-out scheme.
        start: First deployment.
        end: One past the last deployment.
        out_dir: Output directory (relative to the project root).
        log_file: Log file of the driver (relative to the project root).
        est_sec: Estimated seconds on one core.
        probe: Whether this is a probe chunk (placed first in the list).
    """

    driver: str
    dataset: str
    scheme: str
    start: int
    end: int
    out_dir: str
    log_file: str
    est_sec: float
    probe: bool = False

    @property
    def block(self) -> str:
        """Chunk name inside the driver: ``<dataset>_<scheme>_<start>_<end>``."""
        return f"{self.dataset}_{self.scheme}_{self.start}_{self.end}"

    @property
    def name(self) -> str:
        """Job id: ``<driver>_<block>``."""
        return f"{self.driver}_{self.block}"

    @property
    def cls(self) -> str:
        """Memory class of the pool: ``<driver>_<dataset>``."""
        return f"{self.driver}_{self.dataset}"

    @property
    def method_set(self) -> tuple[str, ...]:
        """Method groups (heavy only; empty for the other drivers)."""
        return heavy_method_set(self.dataset) if self.driver == "heavy" else ()

    def command(self) -> str:
        """The shell command of this job (run from the project root): driver, then cloud/check_chunk.py."""
        script, sub = E12_SCRIPT[self.driver]
        rng = ["--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        run = [PYTHON, "-I", script, sub, "--splits-dir", E12_SPLITS_DIR, "--data-dir", "data", "--out-dir",
               self.out_dir, "--log-file", self.log_file, "--datasets", self.dataset, "--schemes", self.scheme, *rng]
        check = [PYTHON, "-I", "cloud/check_chunk.py", "--kind", self.driver, "--out-dir", self.out_dir,
                 "--dataset", self.dataset, "--scheme", self.scheme, *rng]
        if self.method_set:
            run += ["--method-set", *self.method_set]
            check += ["--method-set", *self.method_set]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"

    def line(self) -> str:
        """The job-list line of cloud/run_pool_mem.py: id, TAB, class, TAB, command."""
        return f"{self.name}\t{self.cls}\t{self.command()}"


def e12_chunk_ranges(start: int, end: int, sec_per_deploy: float,
                     target_sec: float = E12_CHUNK_TARGET_SEC) -> list[tuple[int, int]]:
    """Split [start, end) into near-equal consecutive chunks of about target_sec each.

    The number of chunks is the rounded total estimate over target_sec (at least 1, at most one per deployment), so
    chunks are within about 0.67-1.5 x target_sec unless one deployment alone is longer.

    Args:
        start: First deployment.
        end: One past the last deployment.
        sec_per_deploy: Estimated seconds per deployment.
        target_sec: Target seconds per chunk.

    Returns:
        The chunks as (start, end) pairs, in order, covering [start, end) once.

    Raises:
        ValueError: If the range is empty or the seconds are not positive.
    """
    if end <= start:
        raise ValueError(f"empty deployment range [{start}, {end})")
    if sec_per_deploy <= 0 or target_sec <= 0:
        raise ValueError("seconds must be positive")
    n = end - start
    k = min(n, max(1, math.floor(n * sec_per_deploy / target_sec + 0.5)))
    base, extra = divmod(n, k)
    out: list[tuple[int, int]] = []
    a = start
    for i in range(k):
        b = a + base + (1 if i < extra else 0)
        out.append((a, b))
        a = b
    return out


def make_e12_jobs(datasets: Sequence[str] | None = None, schemes: Sequence[str] = SCHEMES,
                  limit_per_cell: int | None = None, out_root: str = "runs", log_stem: str = "e12",
                  drivers: Sequence[str] = E12_DRIVERS) -> list[E12Job]:
    """All E12 chunks: probe chunks first (interleaved over the classes), then the rest, longest first.

    Args:
        datasets: Datasets (default all seven, in E12_OPP_RANGES order).
        schemes: Hold-out schemes.
        limit_per_cell: Only the first N deployments of every dataset x scheme range of every driver.
        out_root: Chunk directories are <out_root>/e12_<driver>/<block>.
        log_stem: Log files are logs/<log_stem>_<driver>_<block>.log.
        drivers: Drivers.

    Returns:
        The jobs in list order.

    Raises:
        ValueError: For an unknown dataset, scheme or driver, or limit_per_cell < 1.
    """
    names = list(E12_OPP_RANGES) if datasets is None else list(datasets)
    bad = ([d for d in names if d not in E12_OPP_RANGES] + [s for s in schemes if s not in SCHEMES]
           + [d for d in drivers if d not in E12_DRIVERS])
    if bad:
        raise ValueError(f"unknown dataset, scheme or driver: {bad}")
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    probe_scheme = E12_PROBE_SCHEME if E12_PROBE_SCHEME in schemes else schemes[0]
    root = out_root.rstrip("/")
    probes: list[list[E12Job]] = []
    rest: list[E12Job] = []
    for driver in drivers:
        for ds in names:
            sec = E12_SEC_PER_DEPLOY[driver][ds]
            a, b = E12_RANGES[driver][ds]
            if limit_per_cell is not None:
                b = min(b, a + limit_per_cell)

            def job(scheme: str, lo: int, hi: int, probe: bool, driver: str = driver, ds: str = ds,
                    sec: float = sec) -> E12Job:
                block = f"{ds}_{scheme}_{lo}_{hi}"
                return E12Job(driver=driver, dataset=ds, scheme=scheme, start=lo, end=hi,
                              out_dir=f"{root}/e12_{driver}/{block}", log_file=f"logs/{log_stem}_{driver}_{block}.log",
                              est_sec=(hi - lo) * sec, probe=probe)

            cls_probes: list[E12Job] = []
            for scheme in schemes:
                lo = a
                if scheme == probe_scheme:
                    n_probe = min(E12_PROBES_PER_CLASS, b - a)
                    cls_probes = [job(scheme, a + k, a + k + 1, True) for k in range(n_probe)]
                    lo = a + n_probe
                if lo < b:
                    rest.extend(job(scheme, x, y, False) for x, y in e12_chunk_ranges(lo, b, sec))
            probes.append(cls_probes)
    # classes with the longest probe first; round r holds the r-th probe of every class
    probes.sort(key=lambda p: -p[0].est_sec if p else 0.0)
    ordered = [p[r] for r in range(E12_PROBES_PER_CLASS) for p in probes if r < len(p)]
    rest.sort(key=lambda j: (-j.est_sec, j.name))
    return ordered + rest


def e12_summary(jobs: Sequence[E12Job]) -> str:
    """Chunks, deployments and estimated CPU hours per class and in total; probe chunks."""
    lines = []
    for driver in E12_DRIVERS:
        for ds in E12_OPP_RANGES:
            sub = [j for j in jobs if j.driver == driver and j.dataset == ds]
            if sub:
                lines.append(f"  {driver}_{ds}: chunks {len(sub)}, deployments {sum(j.end - j.start for j in sub)}, "
                             f"CPU hours {sum(j.est_sec for j in sub) / 3600:.2f}, longest chunk "
                             f"{max(j.est_sec for j in sub) / 60:.1f} min")
        sub = [j for j in jobs if j.driver == driver]
        if sub:
            lines.append(f"  {driver} total: chunks {len(sub)}, deployments {sum(j.end - j.start for j in sub)}, "
                         f"CPU hours {sum(j.est_sec for j in sub) / 3600:.2f}")
    lines.append(f"total: classes {len({j.cls for j in jobs})}, chunks {len(jobs)}, deployments "
                 f"{sum(j.end - j.start for j in jobs)}, CPU hours {sum(j.est_sec for j in jobs) / 3600:.2f}; "
                 f"probe chunks {sum(j.probe for j in jobs)}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- E13-B (administrative gaps)


@dataclass(frozen=True)
class E13AdminJob(E12Job):
    """One E13-B chunk: as E12Job, with the administrative splits, code/e13_admin.py for heavy and a prefixed id.

    Attributes:
        splits_dir: Splits directory passed to the driver (relative to the project root).
    """

    splits_dir: str = E13_ADMIN_SPLITS_DIR

    @property
    def name(self) -> str:
        """Job id: ``adm_<driver>_<block>``."""
        return f"{E13_ADMIN_ID_PREFIX}{self.driver}_{self.block}"

    def command(self) -> str:
        """The shell command of this job (run from the project root): driver, then cloud/check_chunk.py."""
        script, sub = E13_ADMIN_SCRIPT[self.driver]
        rng = ["--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        run = [PYTHON, "-I", script, sub, "--splits-dir", self.splits_dir, "--data-dir", "data", "--out-dir",
               self.out_dir, "--log-file", self.log_file, "--datasets", self.dataset, "--schemes", self.scheme, *rng]
        check = [PYTHON, "-I", "cloud/check_chunk.py", "--kind", self.driver, "--out-dir", self.out_dir,
                 "--dataset", self.dataset, "--scheme", self.scheme, *rng]
        if self.method_set:
            run += ["--method-set", *self.method_set]
            check += ["--method-set", *self.method_set]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"


def admin_deploys(admin_units_csv: Path) -> dict[str, list[int]]:
    """Administrative deployments per dataset from admin_units.csv (code/e13_admin.py), ascending.

    Args:
        admin_units_csv: Path of admin_units.csv.

    Returns:
        {dataset: sorted deployment numbers}, datasets in order of first appearance.

    Raises:
        ValueError: If a dataset's deployments are not one run of consecutive numbers or a dataset is unknown.
    """
    out: dict[str, list[int]] = {}
    with Path(admin_units_csv).open(newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["dataset"], []).append(int(r["deploy"]))
    for ds, deps in out.items():
        deps.sort()
        if ds not in E12_OPP_RANGES:
            raise ValueError(f"unknown dataset {ds} in {admin_units_csv}")
        if deps != list(range(deps[0], deps[0] + len(deps))):
            raise ValueError(f"{admin_units_csv}: deployments of {ds} are not consecutive")
    return out


def make_e13_admin_jobs(admin_units_csv: Path, datasets: Sequence[str] | None = None,
                        limit_per_cell: int | None = None, out_root: str = "runs/e13_admin",
                        log_stem: str = "e13_admin", splits_dir: str = E13_ADMIN_SPLITS_DIR,
                        drivers: Sequence[str] = E12_DRIVERS) -> list[E13AdminJob]:
    """All E13-B chunks: probe chunks first (interleaved over the classes), then the rest, longest first.

    Args:
        admin_units_csv: admin_units.csv of the administrative splits (deployments per dataset).
        datasets: Only these datasets (default all of the file).
        limit_per_cell: Only the first N deployments of every dataset and driver.
        out_root: Chunk directories are <out_root>/<driver>/<block>.
        log_stem: Log files are logs/<log_stem>_<driver>_<block>.log.
        splits_dir: --splits-dir of the drivers.
        drivers: Drivers.

    Returns:
        The jobs in list order.

    Raises:
        ValueError: For a dataset not in the file, an unknown driver, or limit_per_cell < 1.
    """
    deps = admin_deploys(admin_units_csv)
    names = list(deps) if datasets is None else list(datasets)
    bad = [d for d in names if d not in deps] + [d for d in drivers if d not in E12_DRIVERS]
    if bad:
        raise ValueError(f"dataset not in {admin_units_csv} or unknown driver: {bad}")
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    root = out_root.rstrip("/")
    scheme = E13_ADMIN_SCHEME
    probes: list[list[E13AdminJob]] = []
    rest: list[E13AdminJob] = []
    for driver in drivers:
        for ds in names:
            sec = E12_SEC_PER_DEPLOY[driver][ds]
            a, b = deps[ds][0], deps[ds][-1] + 1
            if limit_per_cell is not None:
                b = min(b, a + limit_per_cell)

            def job(lo: int, hi: int, probe: bool, driver: str = driver, ds: str = ds, sec: float = sec
                    ) -> E13AdminJob:
                block = f"{ds}_{scheme}_{lo}_{hi}"
                return E13AdminJob(driver=driver, dataset=ds, scheme=scheme, start=lo, end=hi,
                                   out_dir=f"{root}/{driver}/{block}", log_file=f"logs/{log_stem}_{driver}_{block}.log",
                                   est_sec=(hi - lo) * sec, probe=probe, splits_dir=splits_dir)

            n_probe = min(E12_PROBES_PER_CLASS, b - a)
            probes.append([job(a + k, a + k + 1, True) for k in range(n_probe)])
            lo = a + n_probe
            if lo < b:
                ranges = ([(x, x + 1) for x in range(lo, b)] if driver == "ours"
                          else e12_chunk_ranges(lo, b, sec))
                rest.extend(job(x, y, False) for x, y in ranges)
    probes.sort(key=lambda p: -p[0].est_sec if p else 0.0)
    ordered = [p[r] for r in range(E12_PROBES_PER_CLASS) for p in probes if r < len(p)]
    rest.sort(key=lambda j: (-j.est_sec, j.name))
    return ordered + rest


# ----------------------------------------------------------------------------- E13-D (second level, alpha = 0.05)


def _alpha_tag(alpha: float) -> str:
    """``a05`` for alpha = 0.05 (two digits of 100 alpha)."""
    return f"a{round(100 * alpha):02d}"


@dataclass(frozen=True)
class E13AlphaJob(E12Job):
    """One E13-D chunk: as E12Job, run through code/e13_alpha.py at level alpha; heavy with E13_ALPHA_HEAVY_SET.

    Attributes:
        alpha: Miscoverage level passed as --alpha.
    """

    alpha: float = E13_ALPHA

    @property
    def name(self) -> str:
        """Job id: ``a05_<driver>_<block>``."""
        return f"{_alpha_tag(self.alpha)}_{self.driver}_{self.block}"

    @property
    def cls(self) -> str:
        """Memory class of the pool: ``<driver>a05_<dataset>``."""
        return f"{self.driver}{_alpha_tag(self.alpha)}_{self.dataset}"

    @property
    def method_set(self) -> tuple[str, ...]:
        """Method groups (heavy only)."""
        return E13_ALPHA_HEAVY_SET if self.driver == "heavy" else ()

    def command(self) -> str:
        """The shell command of this job (run from the project root): e13_alpha.py, then cloud/check_chunk.py."""
        rng = ["--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        run = [PYTHON, "-I", E13_ALPHA_SCRIPT, self.driver, "--alpha", f"{self.alpha:g}", "--splits-dir",
               E12_SPLITS_DIR, "--data-dir", "data", "--out-dir", self.out_dir, "--log-file", self.log_file,
               "--datasets", self.dataset, "--schemes", self.scheme, *rng]
        check = [PYTHON, "-I", "cloud/check_chunk.py", "--kind", self.driver, "--out-dir", self.out_dir,
                 "--dataset", self.dataset, "--scheme", self.scheme, *rng]
        if self.method_set:
            run += ["--method-set", *self.method_set]
            check += ["--method-set", *self.method_set]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"


def make_e13_alpha_jobs(datasets: Sequence[str] | None = None, schemes: Sequence[str] = SCHEMES,
                        limit_per_cell: int | None = None, out_root: str = "runs/e13_alpha",
                        log_stem: str = "e13_alpha", alpha: float = E13_ALPHA,
                        drivers: Sequence[str] = E12_DRIVERS) -> list[E13AlphaJob]:
    """All E13-D chunks: probe chunks first (interleaved over the classes), then the rest, longest first (as e12).

    Args:
        datasets: Datasets (default E13_ALPHA_DATASETS).
        schemes: Hold-out schemes.
        limit_per_cell: Only the first N deployments of every dataset x scheme range of every driver.
        out_root: Chunk directories are <out_root>/<driver>/<block>.
        log_stem: Log files are logs/<log_stem>_<driver>_<block>.log.
        alpha: Level passed to code/e13_alpha.py.
        drivers: Drivers.

    Returns:
        The jobs in list order.

    Raises:
        ValueError: For a dataset outside E13_ALPHA_RANGES, an unknown scheme or driver, or limit_per_cell < 1.
    """
    names = list(E13_ALPHA_DATASETS) if datasets is None else list(datasets)
    bad = ([d for d in names if d not in E13_ALPHA_RANGES] + [s for s in schemes if s not in SCHEMES]
           + [d for d in drivers if d not in E12_DRIVERS])
    if bad:
        raise ValueError(f"unknown dataset, scheme or driver: {bad}")
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    probe_scheme = E12_PROBE_SCHEME if E12_PROBE_SCHEME in schemes else schemes[0]
    root = out_root.rstrip("/")
    probes: list[list[E13AlphaJob]] = []
    rest: list[E13AlphaJob] = []
    for driver in drivers:
        for ds in names:
            sec = E12_SEC_PER_DEPLOY[driver][ds]
            a, b = E13_ALPHA_RANGES[ds]
            if limit_per_cell is not None:
                b = min(b, a + limit_per_cell)

            def job(scheme: str, lo: int, hi: int, probe: bool, driver: str = driver, ds: str = ds,
                    sec: float = sec) -> E13AlphaJob:
                block = f"{ds}_{scheme}_{lo}_{hi}"
                return E13AlphaJob(driver=driver, dataset=ds, scheme=scheme, start=lo, end=hi,
                                   out_dir=f"{root}/{driver}/{block}", log_file=f"logs/{log_stem}_{driver}_{block}.log",
                                   est_sec=(hi - lo) * sec, probe=probe, alpha=alpha)

            cls_probes: list[E13AlphaJob] = []
            for scheme in schemes:
                lo = a
                if scheme == probe_scheme:
                    n_probe = min(E12_PROBES_PER_CLASS, b - a)
                    cls_probes = [job(scheme, a + k, a + k + 1, True) for k in range(n_probe)]
                    lo = a + n_probe
                if lo < b:
                    rest.extend(job(scheme, x, y, False) for x, y in e12_chunk_ranges(lo, b, sec))
            probes.append(cls_probes)
    probes.sort(key=lambda p: -p[0].est_sec if p else 0.0)
    ordered = [p[r] for r in range(E12_PROBES_PER_CLASS) for p in probes if r < len(p)]
    rest.sort(key=lambda j: (-j.est_sec, j.name))
    return ordered + rest


def e13_alpha_summary(jobs: Sequence[E13AlphaJob]) -> str:
    """Chunks, deployments and estimated CPU hours per class, per driver and in total; probe chunks."""
    lines = []
    for driver in E12_DRIVERS:
        sub_d = [j for j in jobs if j.driver == driver]
        for cls in dict.fromkeys(j.cls for j in sub_d):
            sub = [j for j in sub_d if j.cls == cls]
            lines.append(f"  {cls}: chunks {len(sub)}, deployments {sum(j.end - j.start for j in sub)}, "
                         f"CPU hours {sum(j.est_sec for j in sub) / 3600:.2f}, longest chunk "
                         f"{max(j.est_sec for j in sub) / 60:.1f} min")
        if sub_d:
            lines.append(f"  {driver} total: chunks {len(sub_d)}, deployments {sum(j.end - j.start for j in sub_d)}, "
                         f"CPU hours {sum(j.est_sec for j in sub_d) / 3600:.2f}")
    lines.append(f"total: classes {len({j.cls for j in jobs})}, chunks {len(jobs)}, deployments "
                 f"{sum(j.end - j.start for j in jobs)}, CPU hours {sum(j.est_sec for j in jobs) / 3600:.2f}; "
                 f"probe chunks {sum(j.probe for j in jobs)}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- E14 (sensitivity: fewer masks / times)


def e14_setting_tag(gamma_frac: float, cal_frac: float, cal_take: str = "latest") -> str:
    """``f025g100`` for F = 0.25, G = 1; ``u`` appended for cal_take "uniform" (as code/e14_sens.setting_tag)."""
    tag = f"f{round(100 * gamma_frac):03d}g{round(100 * cal_frac):03d}"
    return tag + "u" if cal_take == "uniform" else tag


@dataclass(frozen=True)
class E14SensJob(E12Job):
    """One E14 chunk: code/e14_sens.py run (e12_ours run) at one setting (F, G) on the frozen splits.

    Attributes:
        gamma_frac: --gamma-frac F.
        cal_frac: --cal-frac G.
        cal_take: --cal-take ("latest", the default of the driver, is not written into the command).
    """

    gamma_frac: float = 1.0
    cal_frac: float = 1.0
    cal_take: str = "latest"

    @property
    def tag(self) -> str:
        """Setting tag, e.g. ``f025g100``, ``f100g025u``."""
        return e14_setting_tag(self.gamma_frac, self.cal_frac, self.cal_take)

    @property
    def name(self) -> str:
        """Job id: ``sens_<tag>_<block>``."""
        return f"{E14_SENS_ID_PREFIX}{self.tag}_{self.block}"

    @property
    def cls(self) -> str:
        """Memory class of the pool: ``sens_<tag>_<dataset>``."""
        return f"{E14_SENS_ID_PREFIX}{self.tag}_{self.dataset}"

    def command(self) -> str:
        """The shell command of this job (run from the project root): e14_sens.py run, then cloud/check_chunk.py."""
        rng = ["--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        fg = ["--gamma-frac", f"{self.gamma_frac:g}", "--cal-frac", f"{self.cal_frac:g}"]
        if self.cal_take != "latest":
            fg += ["--cal-take", self.cal_take]
        run = [PYTHON, "-I", E14_SENS_SCRIPT, "run", *fg, "--splits-dir", E12_SPLITS_DIR, "--data-dir", "data",
               "--out-dir", self.out_dir, "--log-file", self.log_file, "--datasets", self.dataset, "--schemes",
               self.scheme, *rng]
        check = [PYTHON, "-I", "cloud/check_chunk.py", "--kind", "sens", *fg, "--out-dir", self.out_dir,
                 "--dataset", self.dataset, "--scheme", self.scheme, *rng]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"


def make_e14_sens_jobs(datasets: Sequence[str] | None = None, limit_per_cell: int | None = None,
                       out_root: str = "runs/e14_sens", log_stem: str = "e14_sens",
                       settings: Sequence[tuple[float | str, ...]] = E14_SENS_SETTINGS
                       ) -> list[E14SensJob]:
    """All E14 chunks: probe chunks first (interleaved over the classes), then the rest, longest first (as e12).

    Args:
        datasets: Datasets (default E14_SENS_DATASETS).
        limit_per_cell: Only the first N deployments of every dataset and setting.
        out_root: Chunk directories are <out_root>/<tag>/<block>.
        log_stem: Log files are logs/<log_stem>_<tag>_<block>.log.
        settings: (F, G, cal_take) triples; a (F, G) pair means cal_take "latest".

    Returns:
        The jobs in list order.

    Raises:
        ValueError: For a dataset outside E14_SENS_DATASETS, a fraction outside (0, 1], an unknown cal_take, a
            repeated setting tag, or limit_per_cell < 1.
    """
    names = list(E14_SENS_DATASETS) if datasets is None else list(datasets)
    bad: list[object] = [d for d in names if d not in E14_SENS_DATASETS]
    full: list[tuple[float, float, str]] = []
    for st in settings:
        f0, g0, take0 = (*st, "latest") if len(st) == 2 else st
        if not (isinstance(f0, float | int) and isinstance(g0, float | int) and 0.0 < f0 <= 1.0
                and 0.0 < g0 <= 1.0 and take0 in E14_CAL_TAKES):
            bad.append(st)
            continue
        full.append((float(f0), float(g0), str(take0)))
    tags = [e14_setting_tag(*st) for st in full]
    bad += sorted({t for t in tags if tags.count(t) > 1})
    if bad:
        raise ValueError(f"unknown dataset or bad setting: {bad}")
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    root = out_root.rstrip("/")
    scheme = E14_SENS_SCHEME
    probes: list[list[E14SensJob]] = []
    rest: list[E14SensJob] = []
    for f, g, take in full:
        tag = e14_setting_tag(f, g, take)
        for ds in names:
            sec = E12_SEC_PER_DEPLOY["ours"][ds]
            a, b = E14_SENS_RANGE
            if limit_per_cell is not None:
                b = min(b, a + limit_per_cell)

            def job(lo: int, hi: int, probe: bool, ds: str = ds, sec: float = sec, f: float = f, g: float = g,
                    tag: str = tag, take: str = take) -> E14SensJob:
                block = f"{ds}_{scheme}_{lo}_{hi}"
                return E14SensJob(driver="ours", dataset=ds, scheme=scheme, start=lo, end=hi,
                                  out_dir=f"{root}/{tag}/{block}", log_file=f"logs/{log_stem}_{tag}_{block}.log",
                                  est_sec=(hi - lo) * sec, probe=probe, gamma_frac=f, cal_frac=g, cal_take=take)

            n_probe = min(E12_PROBES_PER_CLASS, b - a)
            probes.append([job(a + k, a + k + 1, True) for k in range(n_probe)])
            lo = a + n_probe
            if lo < b:
                rest.extend(job(x, y, False) for x, y in e12_chunk_ranges(lo, b, sec))
    probes.sort(key=lambda p: -p[0].est_sec if p else 0.0)
    ordered = [p[r] for r in range(E12_PROBES_PER_CLASS) for p in probes if r < len(p)]
    rest.sort(key=lambda j: (-j.est_sec, j.name))
    return ordered + rest


def e14_sens_summary(jobs: Sequence[E14SensJob]) -> str:
    """Chunks, deployments and estimated CPU hours per class and in total; probe chunks."""
    lines = []
    for cls in dict.fromkeys(j.cls for j in jobs):
        sub = [j for j in jobs if j.cls == cls]
        lines.append(f"  {cls}: chunks {len(sub)}, deployments {sum(j.end - j.start for j in sub)}, "
                     f"CPU hours {sum(j.est_sec for j in sub) / 3600:.2f}, longest chunk "
                     f"{max(j.est_sec for j in sub) / 60:.1f} min")
    lines.append(f"total: classes {len({j.cls for j in jobs})}, chunks {len(jobs)}, deployments "
                 f"{sum(j.end - j.start for j in jobs)}, CPU hours {sum(j.est_sec for j in jobs) / 3600:.2f}; "
                 f"probe chunks {sum(j.probe for j in jobs)}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- E15 (leave-one-out location scale)


@dataclass(frozen=True)
class E15LooJob(E12Job):
    """One E15 chunk: code/e15_loo_scale.py run on the frozen splits (driver "e15")."""

    @property
    def name(self) -> str:
        """Job id: ``loo_<block>``."""
        return f"{E15_LOO_ID_PREFIX}{self.block}"

    @property
    def cls(self) -> str:
        """Memory class of the pool: ``e15_<dataset>``."""
        return f"{E15_LOO_DRIVER}_{self.dataset}"

    def command(self) -> str:
        """The shell command of this job (run from the project root): e15_loo_scale.py run, then check_chunk.py."""
        rng = ["--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        run = [PYTHON, "-I", E15_LOO_SCRIPT, "run", "--splits-dir", E12_SPLITS_DIR, "--data-dir", "data",
               "--out-dir", self.out_dir, "--log-file", self.log_file, "--datasets", self.dataset, "--schemes",
               self.scheme, *rng]
        check = [PYTHON, "-I", "cloud/check_chunk.py", "--kind", E15_LOO_DRIVER, "--out-dir", self.out_dir,
                 "--dataset", self.dataset, "--scheme", self.scheme, *rng]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"


def make_e15_loo_jobs(datasets: Sequence[str] | None = None, schemes: Sequence[str] = SCHEMES,
                      limit_per_cell: int | None = None, out_root: str = "runs/e15_loo",
                      log_stem: str = "e15_loo") -> list[E15LooJob]:
    """All E15 chunks: probe chunks first (interleaved over the classes), then the rest, longest first (as e12).

    Args:
        datasets: Datasets (default E15_LOO_DATASETS).
        schemes: Hold-out schemes.
        limit_per_cell: Only the first N deployments of every dataset x scheme range.
        out_root: Chunk directories are <out_root>/<block>.
        log_stem: Log files are logs/<log_stem>_<block>.log.

    Returns:
        The jobs in list order.

    Raises:
        ValueError: For a dataset outside E15_LOO_DATASETS, an unknown scheme, or limit_per_cell < 1.
    """
    names = list(E15_LOO_DATASETS) if datasets is None else list(datasets)
    bad = [d for d in names if d not in E15_LOO_DATASETS] + [s for s in schemes if s not in SCHEMES]
    if bad:
        raise ValueError(f"unknown dataset or scheme: {bad}")
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    probe_scheme = E12_PROBE_SCHEME if E12_PROBE_SCHEME in schemes else schemes[0]
    root = out_root.rstrip("/")
    probes: list[list[E15LooJob]] = []
    rest: list[E15LooJob] = []
    for ds in names:
        sec = E15_LOO_SEC_PER_DEPLOY[ds]
        a, b = E12_OURS_RANGES[ds]
        if limit_per_cell is not None:
            b = min(b, a + limit_per_cell)

        def job(scheme: str, lo: int, hi: int, probe: bool, ds: str = ds, sec: float = sec) -> E15LooJob:
            block = f"{ds}_{scheme}_{lo}_{hi}"
            return E15LooJob(driver=E15_LOO_DRIVER, dataset=ds, scheme=scheme, start=lo, end=hi,
                             out_dir=f"{root}/{block}", log_file=f"logs/{log_stem}_{block}.log",
                             est_sec=(hi - lo) * sec, probe=probe)

        cls_probes: list[E15LooJob] = []
        for scheme in schemes:
            lo = a
            if scheme == probe_scheme:
                n_probe = min(E12_PROBES_PER_CLASS, b - a)
                cls_probes = [job(scheme, a + k, a + k + 1, True) for k in range(n_probe)]
                lo = a + n_probe
            if lo < b:
                rest.extend(job(scheme, x, y, False) for x, y in e12_chunk_ranges(lo, b, sec))
        probes.append(cls_probes)
    probes.sort(key=lambda p: -p[0].est_sec if p else 0.0)
    ordered = [p[r] for r in range(E12_PROBES_PER_CLASS) for p in probes if r < len(p)]
    rest.sort(key=lambda j: (-j.est_sec, j.name))
    return ordered + rest


def e15_loo_summary(jobs: Sequence[E15LooJob]) -> str:
    """Chunks, deployments and estimated CPU hours per class and in total; probe chunks."""
    return e14_sens_summary(jobs) + f"\n(estimated seconds: E12 ours x {E15_LOO_SEC_FACTOR:g}, not measured)"


# ----------------------------------------------------------------------------- E17 (development stage, floors)


@dataclass(frozen=True)
class E17DevJob(E12Job):
    """One E17 development chunk: code/e17_dev.py run on one cell (split, dataset, scheme) and a run of deployments.

    Attributes:
        split: "admin" (E13_ADMIN_SPLITS_DIR), "fam" (E17_FAM_SPLITS_DIR) or "synth" (E12_SPLITS_DIR).
    """

    split: str = "synth"

    @property
    def name(self) -> str:
        """Job id: ``e17_<split>_<block>``."""
        return f"{E17_ID_PREFIX}{self.split}_{self.block}"

    @property
    def cls(self) -> str:
        """Memory class of the pool: ``e17_<dataset>`` (admin, synth) or ``e17fam_<dataset>`` (fam)."""
        return f"{E17_CLASS_PREFIX[self.split]}{self.dataset}"

    @property
    def splits_dir(self) -> str:
        """--splits-dir of the driver."""
        return E17_SPLITS[self.split]

    def command(self) -> str:
        """The shell command of this job (run from the project root): e17_dev.py run, then cloud/check_chunk.py."""
        rng = ["--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        fold = E17_FOLD_BY[self.split]
        run = [PYTHON, "-I", E17_SCRIPT, "run", "--splits-dir", self.splits_dir, "--data-dir", "data",
               *(["--fold-by", fold] if fold else []),
               "--out-dir", self.out_dir, "--log-file", self.log_file, "--datasets", self.dataset, "--schemes",
               self.scheme, *rng]
        check = [PYTHON, "-I", "cloud/check_chunk.py", "--kind", E17_DRIVER, "--out-dir", self.out_dir,
                 "--dataset", self.dataset, "--scheme", self.scheme, *rng]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"


def e17_dev_cells(datasets: Sequence[str] | None = None, schemes: Sequence[str] = E17_SYNTH_SCHEMES
                  ) -> list[tuple[str, str, str, int, int]]:
    """The (split, dataset, scheme, start, end) cells of the E17 development stage: per dataset admin, fam, synth.

    Args:
        datasets: Only these datasets (default all of E17_ADMIN_RANGES and E17_SYNTH_RANGES).
        schemes: Synthetic schemes kept (the admin cells are always kept).

    Returns:
        The cells.

    Raises:
        ValueError: For an unknown dataset or a scheme outside E17_SYNTH_SCHEMES.
    """
    known = list(dict.fromkeys([*E17_SYNTH_RANGES, *E17_ADMIN_RANGES]))
    names = known if datasets is None else list(datasets)
    bad = [d for d in names if d not in known] + [s for s in schemes if s not in E17_SYNTH_SCHEMES]
    if bad:
        raise ValueError(f"unknown dataset or scheme for e17_dev: {bad}")
    cells: list[tuple[str, str, str, int, int]] = []
    for ds in names:
        if ds in E17_ADMIN_RANGES:
            cells.append(("admin", ds, E13_ADMIN_SCHEME, *E17_ADMIN_RANGES[ds]))
            cells.append(("fam", ds, E13_ADMIN_SCHEME, *E17_ADMIN_RANGES[ds]))
        if ds in E17_SYNTH_RANGES:
            cells.extend(("synth", ds, sch, *E17_SYNTH_RANGES[ds]) for sch in E17_SYNTH_SCHEMES if sch in schemes)
    return cells


def make_e17_dev_jobs(datasets: Sequence[str] | None = None, schemes: Sequence[str] = E17_SYNTH_SCHEMES,
                      limit_per_cell: int | None = None, out_root: str = "runs/e17_dev",
                      log_stem: str = "e17_dev") -> list[E17DevJob]:
    """All E17 development chunks: probe chunks first (interleaved over the classes), then the rest, longest first.

    Args:
        datasets: Only these datasets.
        schemes: Synthetic schemes kept.
        limit_per_cell: Only the first N deployments of every cell.
        out_root: Chunk directories are <out_root>/<split>/<block>.
        log_stem: Log files are logs/<log_stem>_<split>_<block>.log.

    Returns:
        The jobs in list order.

    Raises:
        ValueError: For an unknown dataset or scheme, or limit_per_cell < 1.
    """
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    cells = e17_dev_cells(datasets, schemes)
    root = out_root.rstrip("/")
    probes: list[list[E17DevJob]] = []
    rest: list[E17DevJob] = []
    for cls in dict.fromkeys(f"{E17_CLASS_PREFIX[c[0]]}{c[1]}" for c in cells):
        mine = [c for c in cells if f"{E17_CLASS_PREFIX[c[0]]}{c[1]}" == cls]
        ds = mine[0][1]
        sec = E12_SEC_PER_DEPLOY["ours"][ds]  # fam: the admin seconds until measured
        cls_probes: list[E17DevJob] = []
        for k, (split, _ds, scheme, a, b) in enumerate(mine):
            if limit_per_cell is not None:
                b = min(b, a + limit_per_cell)

            def job(lo: int, hi: int, probe: bool, split: str = split, scheme: str = scheme, ds: str = ds,
                    sec: float = sec) -> E17DevJob:
                block = f"{ds}_{scheme}_{lo}_{hi}"
                return E17DevJob(driver=E17_DRIVER, dataset=ds, scheme=scheme, start=lo, end=hi,
                                 out_dir=f"{root}/{split}/{block}", log_file=f"logs/{log_stem}_{split}_{block}.log",
                                 est_sec=(hi - lo) * sec, probe=probe, split=split)

            lo = a
            if k == 0:  # the first cell of the class: admin (or fam), else the first synthetic cell (cluster)
                n_probe = min(E12_PROBES_PER_CLASS, b - a)
                cls_probes = [job(a + i, a + i + 1, True) for i in range(n_probe)]
                lo = a + n_probe
            if lo < b:
                ranges = ([(x, x + 1) for x in range(lo, b)] if split in ("admin", "fam")
                          else e12_chunk_ranges(lo, b, sec))
                rest.extend(job(x, y, False) for x, y in ranges)
        probes.append(cls_probes)
    probes.sort(key=lambda p: -p[0].est_sec if p else 0.0)
    ordered = [p[r] for r in range(E12_PROBES_PER_CLASS) for p in probes if r < len(p)]
    rest.sort(key=lambda j: (-j.est_sec, j.name))
    return ordered + rest


def check_e17_admin(admin_units_csv: Path, ranges: dict[str, tuple[int, int]] | None = None) -> list[str]:
    """E17_ADMIN_RANGES must name exactly the deployments of their dataset in admin_units.csv.

    Args:
        admin_units_csv: admin_units.csv of E13_ADMIN_SPLITS_DIR or of E17_FAM_SPLITS_DIR (a copy of it).
        ranges: Ranges to check (default E17_ADMIN_RANGES).

    Returns:
        Problems (empty when every range matches).
    """
    cells = [("admin", ds, E13_ADMIN_SCHEME, a, b) for ds, (a, b) in (ranges or E17_ADMIN_RANGES).items()]
    return check_e13_deep_admin(admin_units_csv, cells)


def e17_dev_summary(jobs: Sequence[E17DevJob]) -> str:
    """Chunks, deployments and estimated CPU hours per class and split and in total; probe chunks."""
    lines = []
    for split in dict.fromkeys(j.split for j in jobs):
        sub = [j for j in jobs if j.split == split]
        lines.append(f"  {split}: chunks {len(sub)}, deployments {sum(j.end - j.start for j in sub)}, "
                     f"CPU hours {sum(j.est_sec for j in sub) / 3600:.2f}")
    return (e13_deep_summary(jobs) + "\n" + "\n".join(lines)
            + "\n(estimated seconds: E12 ours, which also fits the leave-one-out GBM; e17 does not; fam: the admin "
              "seconds, not yet measured)")


# ----------------------------------------------------------------------------- E17 confirmation (2024, 2022)


def e17c_tag(year: int | str) -> str:
    """Directory and name tag of a confirmation year: ``y<year>`` for the AQS years, the label itself for aurn2024."""
    return f"y{year}" if isinstance(year, int) else str(year)


def e17c_data_dir(year: int | str) -> str:
    """--data-dir of a confirmation year: ``data_e17/y<year>`` (``data_e17/aurn2024`` for AURN)."""
    return f"data_e17/{e17c_tag(year)}"


def e17c_splits_dir(year: int | str, split: str) -> str:
    """--splits-dir of a confirmation year and split: ``splits/e17_conf_<tag>_<split>``."""
    return f"splits/e17_conf_{e17c_tag(year)}_{split}"


def e17_conf_sec(group: str, kind: str, year: int | str) -> float:
    """Estimated seconds per deployment: the 2023 seconds of the same network times (n_year / n_2023)^2.

    Args:
        group: One of E17C_GROUPS.
        kind: "admin" (admin and fam splits) or the synthetic scheme.
        year: Confirmation year (2024, 2022: AQS, E17C_SEC_2023; aurn2024: AURN, E17C_SEC_2023_AURN).

    Returns:
        The estimate (seconds on one core of the cloud machine).
    """
    if year == E17C_AURN:
        ratio = E17C_AURN_N_SENSORS[year] / E17C_AURN_N_SENSORS[2023]
        return E17C_SEC_2023_AURN[(group, kind)] * ratio * ratio
    ratio = E17C_N_SENSORS[year] / E17C_N_SENSORS[2023]
    return E17C_SEC_2023[(group, kind)] * ratio * ratio


@dataclass(frozen=True)
class E17ConfJob(E12Job):
    """One E17 confirmation chunk: one year, split, group, scheme and run of deployments (driver = group).

    Attributes:
        year: Confirmation year (2024, 2022: data_e17/y<year>) or the label aurn2024 (data_e17/aurn2024).
        split: "admin", "fam" or "synth" (splits/e17_conf_<tag>_<split>).
    """

    year: int | str = 2024
    split: str = "admin"

    @property
    def group(self) -> str:
        """The group (stored as driver)."""
        return self.driver

    @property
    def tag(self) -> str:
        """``y<year>`` (AQS) or ``aurn2024``."""
        return e17c_tag(self.year)

    @property
    def name(self) -> str:
        """Job id: ``c17_<tag>_<group>_<block>``."""
        return f"{E17C_ID_PREFIX}{self.tag}_{self.group}_{self.block}"

    @property
    def cls(self) -> str:
        """Memory class of the pool: ``c17<group>_<tag>``."""
        return f"c17{self.group}_{self.tag}"

    @property
    def method_set(self) -> tuple[str, ...]:
        """Method groups (heavy only, heavy_method_set as in E13-B; empty for the other groups)."""
        return heavy_method_set(self.dataset) if self.group == "heavy" else ()

    @property
    def splits_dir(self) -> str:
        """--splits-dir of the driver."""
        return e17c_splits_dir(self.year, self.split)

    @property
    def data_dir(self) -> str:
        """--data-dir of the driver."""
        return e17c_data_dir(self.year)

    def command(self) -> str:
        """The shell command of this job (run from the project root): driver, then cloud/check_chunk.py."""
        script, sub, kind = E17C_SCRIPT[self.group]
        if self.group == "heavy" and self.split == "admin":
            script, sub = E13_ADMIN_SCRIPT["heavy"]  # opens the group caps to the admin deployments (E13-B)
        rng = ["--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        run = [PYTHON, "-I", script, sub, "--splits-dir", self.splits_dir, "--data-dir", self.data_dir,
               *(["--fold-by", "mask"] if self.group == "e17fam" else []),
               "--out-dir", self.out_dir, "--log-file", self.log_file, "--datasets", self.dataset, "--schemes",
               self.scheme, *rng]
        check = [PYTHON, "-I", "cloud/check_chunk.py", "--kind", kind, "--out-dir", self.out_dir,
                 "--dataset", self.dataset, "--scheme", self.scheme, *rng]
        if self.method_set:
            run += ["--method-set", *self.method_set]
            check += ["--method-set", *self.method_set]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"


def e17_conf_cells(years: Sequence[int | str] | None = None, groups: Sequence[str] | None = None,
                   schemes: Sequence[str] = E17C_ALL_SYNTH_SCHEMES
                   ) -> list[tuple[int | str, str, str, str, int, int]]:
    """The (year, split, group, scheme, start, end) cells of the E17 confirmation stage.

    Args:
        years: Only these years (default E17C_YEARS: 2024, 2022, aurn2024).
        groups: Only these groups (default E17C_GROUPS).
        schemes: Synthetic schemes kept (the admin and fam cells are always kept; a year keeps only its own
            schemes of E17C_SYNTH, so random exists only for aurn2024).

    Returns:
        The cells, per year: admin (the groups in E17C_GROUPS order), fam, then synth (2024 and aurn2024).

    Raises:
        ValueError: For an unknown year, group or scheme.
    """
    ys = list(E17C_YEARS) if years is None else list(years)
    gs = list(E17C_GROUPS) if groups is None else list(groups)
    bad = ([y for y in ys if y not in E17C_YEARS] + [g for g in gs if g not in E17C_GROUPS]
           + [s for s in schemes if s not in E17C_ALL_SYNTH_SCHEMES])
    if bad:
        raise ValueError(f"unknown year, group or scheme for e17_conf: {bad}")
    cells: list[tuple[int | str, str, str, str, int, int]] = []
    for y in ys:
        for split in ("admin", "fam"):
            cells.extend((y, split, g, E13_ADMIN_SCHEME, *E17C_ADMIN_RANGES[y])
                         for g in E17C_GROUPS if g in gs and g in E17C_SPLIT_GROUPS[split])
        if y in E17C_SYNTH_YEARS:
            y_schemes, y_range = E17C_SYNTH[y]
            cells.extend((y, "synth", g, sch, *y_range) for g in E17C_GROUPS
                         if g in gs and g in E17C_SPLIT_GROUPS["synth"] for sch in y_schemes if sch in schemes)
    return cells


def make_e17_conf_jobs(years: Sequence[int | str] | None = None, groups: Sequence[str] | None = None,
                       schemes: Sequence[str] = E17C_ALL_SYNTH_SCHEMES, limit_per_cell: int | None = None,
                       out_root: str = "runs/e17_conf", log_stem: str = "e17_conf") -> list[E17ConfJob]:
    """All E17 confirmation chunks: probe chunks first (interleaved over the classes), then the rest, longest first.

    Args:
        years: Only these years (2024, 2022, "aurn2024").
        groups: Only these groups.
        schemes: Synthetic schemes kept.
        limit_per_cell: Only the first N deployments of every cell.
        out_root: Chunk directories are <out_root>/<tag>/<group>/<block> (tag y<year> or aurn2024).
        log_stem: Log files are logs/<log_stem>_<tag>_<group>_<block>.log.

    Returns:
        The jobs in list order. The order is a total order on the job fields, so the AQS jobs of a list with
        aurn2024 are, in the same order, the jobs of the AQS-only list.

    Raises:
        ValueError: For an unknown year, group or scheme, or limit_per_cell < 1.
    """
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    cells = e17_conf_cells(years, groups, schemes)
    root = out_root.rstrip("/")
    probes: list[list[E17ConfJob]] = []
    rest: list[E17ConfJob] = []
    for cls in dict.fromkeys((c[0], c[2]) for c in cells):
        mine = [c for c in cells if (c[0], c[2]) == cls]
        cls_probes: list[E17ConfJob] = []
        for k, (year, split, group, scheme, a, b) in enumerate(mine):
            if limit_per_cell is not None:
                b = min(b, a + limit_per_cell)
            sec = e17_conf_sec(group, "admin" if split in ("admin", "fam") else scheme, year)
            ds = E17C_DATASETS[year]
            tag = e17c_tag(year)

            def job(lo: int, hi: int, probe: bool, year: int | str = year, split: str = split, group: str = group,
                    scheme: str = scheme, sec: float = sec, ds: str = ds, tag: str = tag) -> E17ConfJob:
                block = f"{ds}_{scheme}_{lo}_{hi}"
                return E17ConfJob(driver=group, dataset=ds, scheme=scheme, start=lo, end=hi,
                                  out_dir=f"{root}/{tag}/{group}/{block}",
                                  log_file=f"logs/{log_stem}_{tag}_{group}_{block}.log",
                                  est_sec=(hi - lo) * sec, probe=probe, year=year, split=split)

            lo = a
            if k == 0:  # the first cell of the class: admin (fam for e17fam)
                n_probe = min(E12_PROBES_PER_CLASS, b - a)
                cls_probes = [job(a + i, a + i + 1, True) for i in range(n_probe)]
                lo = a + n_probe
            if lo < b:
                one_each = split in ("admin", "fam") and group in ("ours", "e17geo", "e17fam")
                ranges = [(x, x + 1) for x in range(lo, b)] if one_each else e12_chunk_ranges(lo, b, sec)
                rest.extend(job(x, y, False) for x, y in ranges)
        probes.append(cls_probes)
    probes.sort(key=lambda p: -p[0].est_sec if p else 0.0)
    ordered = [p[r] for r in range(E12_PROBES_PER_CLASS) for p in probes if r < len(p)]
    rest.sort(key=lambda j: (-j.est_sec, j.name))
    return ordered + rest


def check_e17_conf_inputs(jobs: Sequence[E17ConfJob], root: Path = PROJECT_ROOT) -> list[str]:
    """The inputs of every job exist and the admin and fam ranges equal their admin_units.csv.

    Only the presence of the data file is checked; it is not opened.

    Args:
        jobs: The jobs that will be written.
        root: Project root the relative paths are resolved against.

    Returns:
        Problems (empty when everything is in place).
    """
    problems: list[str] = []
    for year, split in dict.fromkeys((j.year, j.split) for j in jobs):
        ds = E17C_DATASETS[year]
        sd = root / e17c_splits_dir(year, split)
        if not sd.is_dir() or not any(sd.glob(f"splits_{ds}_*.npz")):
            problems.append(f"{sd} missing or without splits files (push with PUSH_E17_CONF=1 cloud/push.sh)")
            continue
        if split in ("admin", "fam"):
            a, b = E17C_ADMIN_RANGES[year]
            problems += check_e13_deep_admin(sd / "admin_units.csv", [("admin", ds, E13_ADMIN_SCHEME, a, b)])
    for year in dict.fromkeys(j.year for j in jobs):
        npz = root / e17c_data_dir(year) / "clean" / f"{E17C_DATASETS[year]}.npz"
        if not npz.is_file():
            problems.append(f"{npz} missing (push with PUSH_E17_CONF=1 cloud/push.sh)")
    return problems


def _e17c_total(label: str, sub: Sequence[E17ConfJob]) -> str:
    return (f"  {label}: chunks {len(sub)}, deployments {sum(j.end - j.start for j in sub)}, "
            f"CPU hours {sum(j.est_sec for j in sub) / 3600:.2f}")


def e17_conf_summary(jobs: Sequence[E17ConfJob]) -> str:
    """Chunks, deployments and estimated CPU hours per class, per year and group and in total; probe chunks.

    With both networks in the list, two more lines give the AQS years and AURN 2024 separately (before the total).
    """
    lines = []
    for year in dict.fromkeys(j.year for j in jobs):
        tag = e17c_tag(year)
        sub_y = [j for j in jobs if j.year == year]
        for group in dict.fromkeys(j.group for j in sub_y):
            sub = [j for j in sub_y if j.group == group]
            splits = ", ".join(f"{s} {sum(j.end - j.start for j in sub if j.split == s)}"
                               for s in dict.fromkeys(j.split for j in sub))
            lines.append(f"  {tag} {group} (class c17{group}_{tag}): chunks {len(sub)}, deployments "
                         f"{sum(j.end - j.start for j in sub)} ({splits}), CPU hours "
                         f"{sum(j.est_sec for j in sub) / 3600:.2f}, longest chunk "
                         f"{max(j.est_sec for j in sub) / 60:.1f} min")
        lines.append(_e17c_total(f"{tag} total", sub_y))
    for group in dict.fromkeys(j.group for j in jobs):
        lines.append(_e17c_total(f"{group} all years", [j for j in jobs if j.group == group]))
    aqs = [j for j in jobs if j.year != E17C_AURN]
    aurn = [j for j in jobs if j.year == E17C_AURN]
    if aqs and aurn:
        lines.append(_e17c_total("AQS (" + " ".join(e17c_tag(y) for y in dict.fromkeys(j.year for j in aqs))
                                 + ") total", aqs))
        lines.append(_e17c_total(f"AURN ({E17C_AURN}) total", aurn))
    lines.append(f"total: classes {len({j.cls for j in jobs})}, chunks {len(jobs)}, deployments "
                 f"{sum(j.end - j.start for j in jobs)}, CPU hours {sum(j.est_sec for j in jobs) / 3600:.2f}; "
                 f"probe chunks {sum(j.probe for j in jobs)}")
    n0 = E17C_N_SENSORS[2023]
    factors = [f"{y} x{(E17C_N_SENSORS[y] / n0) ** 2:.4f}" for y in dict.fromkeys(j.year for j in aqs)]
    if aqs:
        lines.append(f"(ESTIMATED seconds: 2023 cloud seconds of the same job type x (stations / {n0})^2: "
                     f"{', '.join(factors)}; e17geo = ours seconds (upper bound), e17fam = local acceptance seconds; "
                     "not measured on these years)")
    if aurn:
        a0, a1 = E17C_AURN_N_SENSORS[2023], E17C_AURN_N_SENSORS[E17C_AURN]
        lines.append(f"(ESTIMATED seconds, AURN: 2023 AURN cloud seconds of the same job type x ({a1} / {a0})^2 = "
                     f"x{(a1 / a0) ** 2:.4f}; e17geo and e17fam = ours seconds (upper bounds); not measured on 2024)")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- E13-C (IGNNK base)


@dataclass(frozen=True)
class E13DeepJob(E12Job):
    """One E13-C chunk: code/e13_deep.py run on one cell (split, dataset, scheme) and a run of deployments.

    Attributes:
        split: "frozen" (E12_SPLITS_DIR) or "admin" (E13_ADMIN_SPLITS_DIR).
    """

    split: str = "frozen"

    @property
    def name(self) -> str:
        """Job id: ``deep_<split>_<block>``."""
        return f"{E13_DEEP_ID_PREFIX}{self.split}_{self.block}"

    @property
    def cls(self) -> str:
        """Memory class of the pool: ``deep_<dataset>``."""
        return f"{E13_DEEP_ID_PREFIX}{self.dataset}"

    @property
    def splits_dir(self) -> str:
        """--splits-dir of the driver."""
        return E13_DEEP_SPLITS[self.split]

    def command(self) -> str:
        """The shell command of this job (run from the project root): e13_deep.py run, then cloud/check_chunk.py."""
        rng = ["--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        run = [PYTHON, "-I", E13_DEEP_SCRIPT, "run", "--splits-dir", self.splits_dir, "--data-dir", "data",
               "--out-dir", self.out_dir, "--log-file", self.log_file, "--datasets", self.dataset, "--schemes",
               self.scheme, *rng]
        check = [PYTHON, "-I", "cloud/check_chunk.py", "--kind", E13_DEEP_DRIVER, "--out-dir", self.out_dir,
                 "--dataset", self.dataset, "--scheme", self.scheme, *rng]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"


def make_e13_deep_jobs(datasets: Sequence[str] | None = None, schemes: Sequence[str] = SCHEMES,
                       limit_per_cell: int | None = None, out_root: str = "runs/e13_deep",
                       log_stem: str = "e13_deep",
                       cells: Sequence[tuple[str, str, str, int, int]] = E13_DEEP_CELLS) -> list[E13DeepJob]:
    """All E13-C chunks: probe chunks first (interleaved over the classes), then the rest, longest first.

    Args:
        datasets: Only the cells of these datasets (default all of cells).
        schemes: Only the cells of these hold-out schemes.
        limit_per_cell: Only the first N deployments of every cell.
        out_root: Chunk directories are <out_root>/<split>/<block>.
        log_stem: Log files are logs/<log_stem>_<split>_<block>.log.
        cells: (split, dataset, scheme, start, end) cells.

    Returns:
        The jobs in list order.

    Raises:
        ValueError: For a dataset without cells, an unknown scheme or split, an empty range, no cell left, or
            limit_per_cell < 1.
    """
    names = list(dict.fromkeys(c[1] for c in cells)) if datasets is None else list(datasets)
    bad = ([d for d in names if d not in {c[1] for c in cells} or d not in E13_DEEP_SEC_PER_DEPLOY]
           + [s for s in schemes if s not in SCHEMES] + [c[0] for c in cells if c[0] not in E13_DEEP_SPLITS])
    if bad:
        raise ValueError(f"unknown dataset, scheme or split for e13_deep: {bad}")
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    chosen = [c for c in cells if c[1] in names and c[2] in schemes]
    if not chosen:
        raise ValueError("no e13_deep cell left after --only-datasets / --schemes")
    root = out_root.rstrip("/")
    probes: list[list[E13DeepJob]] = []
    rest: list[E13DeepJob] = []
    for ds in names:
        sec = E13_DEEP_SEC_PER_DEPLOY[ds]
        mine = [c for c in chosen if c[1] == ds]
        if not mine:
            continue
        probe_cell = next((c for c in mine if c[2] == E12_PROBE_SCHEME), mine[0])
        cls_probes: list[E13DeepJob] = []
        for cell in mine:
            split, _ds, scheme, a, b = cell
            if b <= a:
                raise ValueError(f"empty deployment range in cell {cell}")
            if limit_per_cell is not None:
                b = min(b, a + limit_per_cell)

            def job(lo: int, hi: int, probe: bool, split: str = split, scheme: str = scheme, ds: str = ds,
                    sec: float = sec) -> E13DeepJob:
                block = f"{ds}_{scheme}_{lo}_{hi}"
                return E13DeepJob(driver=E13_DEEP_DRIVER, dataset=ds, scheme=scheme, start=lo, end=hi,
                                  out_dir=f"{root}/{split}/{block}", log_file=f"logs/{log_stem}_{split}_{block}.log",
                                  est_sec=(hi - lo) * sec, probe=probe, split=split)

            lo = a
            if cell == probe_cell:
                n_probe = min(E12_PROBES_PER_CLASS, b - a)
                cls_probes = [job(a + k, a + k + 1, True) for k in range(n_probe)]
                lo = a + n_probe
            if lo < b:
                rest.extend(job(x, y, False) for x, y in chunk_ranges(lo, b, sec, per_chunk=E13_DEEP_PER_CHUNK))
        probes.append(cls_probes)
    probes.sort(key=lambda p: -p[0].est_sec if p else 0.0)
    ordered = [p[r] for r in range(E12_PROBES_PER_CLASS) for p in probes if r < len(p)]
    rest.sort(key=lambda j: (-j.est_sec, j.name))
    return ordered + rest


def check_e13_deep_admin(admin_units_csv: Path, cells: Sequence[tuple[str, str, str, int, int]]) -> list[str]:
    """The admin cells must name exactly the deployments of their dataset in admin_units.csv.

    Args:
        admin_units_csv: admin_units.csv of E13_ADMIN_SPLITS_DIR.
        cells: The cells that will be written (only those of split "admin" are checked).

    Returns:
        Problems (empty when every admin cell matches or there is none).
    """
    admin = [c for c in cells if c[0] == "admin"]
    if not admin:
        return []
    if not admin_units_csv.exists():
        return [f"{admin_units_csv} missing (the administrative splits; generate with code/e13_admin.py make-splits)"]
    try:
        deps = admin_deploys(admin_units_csv)
    except ValueError as exc:
        return [str(exc)]
    problems = []
    for _split, ds, _scheme, a, b in admin:
        have = deps.get(ds, [])
        if have != list(range(a, b)):
            got = f"{have[0]}-{have[-1] + 1}" if have else "none"
            problems.append(f"admin cell {ds} {a}-{b} differs from {admin_units_csv} ({got})")
    return problems


def e13_deep_summary(jobs: Sequence[E13DeepJob]) -> str:
    """Chunks, deployments and estimated CPU hours per class and split and in total; probe chunks."""
    lines = []
    for cls in dict.fromkeys(j.cls for j in jobs):
        sub_c = [j for j in jobs if j.cls == cls]
        for split in dict.fromkeys(j.split for j in sub_c):
            sub = [j for j in sub_c if j.split == split]
            lines.append(f"  {cls} {split}: chunks {len(sub)}, deployments {sum(j.end - j.start for j in sub)}, "
                         f"CPU hours {sum(j.est_sec for j in sub) / 3600:.2f}, longest chunk "
                         f"{max(j.est_sec for j in sub) / 60:.1f} min")
        lines.append(f"  {cls} total: chunks {len(sub_c)}, deployments {sum(j.end - j.start for j in sub_c)}, "
                     f"CPU hours {sum(j.est_sec for j in sub_c) / 3600:.2f}")
    lines.append(f"total: classes {len({j.cls for j in jobs})}, chunks {len(jobs)}, deployments "
                 f"{sum(j.end - j.start for j in jobs)}, CPU hours {sum(j.est_sec for j in jobs) / 3600:.2f}; "
                 f"probe chunks {sum(j.probe for j in jobs)}")
    return "\n".join(lines)


def _main_e13_deep(args: argparse.Namespace) -> int:
    """Write the E13-C job list and print its summary to standard output."""
    extra = [o for o, v in (("--datasets", args.datasets), ("--deploy-start", args.deploy_start),
                            ("--deploy-end", args.deploy_end), ("--ranges", args.ranges),
                            ("--per-chunk", args.per_chunk)) if v is not None]
    if extra:
        logger.error("--phase e13_deep does not take %s (use --only-datasets / --limit-per-cell)", " ".join(extra))
        return 2
    try:
        jobs = make_e13_deep_jobs(args.only_datasets, args.schemes, args.limit_per_cell,
                                  args.out_root or "runs/e13_deep", args.log_stem or "e13_deep")
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    used = [c for c in E13_DEEP_CELLS if any((j.split, j.dataset, j.scheme) == c[:3] for j in jobs)]
    problems = check_e13_deep_admin(PROJECT_ROOT / E13_ADMIN_SPLITS_DIR / "admin_units.csv", used)
    if problems:
        for msg in problems:
            logger.error("%s", msg)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{e13_deep_summary(jobs)}\n")
    return 0


def _main_e14_sens(args: argparse.Namespace) -> int:
    """Write the E14 job list and print its summary to standard output."""
    extra = [o for o, v in (("--datasets", args.datasets), ("--deploy-start", args.deploy_start),
                            ("--deploy-end", args.deploy_end), ("--ranges", args.ranges),
                            ("--per-chunk", args.per_chunk)) if v is not None]
    if extra:
        logger.error("--phase e14_sens does not take %s (use --only-datasets / --limit-per-cell)", " ".join(extra))
        return 2
    try:
        jobs = make_e14_sens_jobs(args.only_datasets, args.limit_per_cell, args.out_root or "runs/e14_sens",
                                  args.log_stem or "e14_sens")
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{e14_sens_summary(jobs)}\n")
    return 0


def _main_e15_loo(args: argparse.Namespace) -> int:
    """Write the E15 job list and print its summary to standard output."""
    extra = [o for o, v in (("--datasets", args.datasets), ("--deploy-start", args.deploy_start),
                            ("--deploy-end", args.deploy_end), ("--ranges", args.ranges),
                            ("--per-chunk", args.per_chunk)) if v is not None]
    if extra:
        logger.error("--phase e15_loo does not take %s (use --only-datasets / --limit-per-cell)", " ".join(extra))
        return 2
    try:
        jobs = make_e15_loo_jobs(args.only_datasets, args.schemes, args.limit_per_cell,
                                 args.out_root or "runs/e15_loo", args.log_stem or "e15_loo")
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{e15_loo_summary(jobs)}\n")
    return 0


def _main_e17_dev(args: argparse.Namespace) -> int:
    """Write the E17 development job list and print its summary to standard output."""
    extra = [o for o, v in (("--datasets", args.datasets), ("--deploy-start", args.deploy_start),
                            ("--deploy-end", args.deploy_end), ("--ranges", args.ranges),
                            ("--per-chunk", args.per_chunk)) if v is not None]
    if extra:
        logger.error("--phase e17_dev does not take %s (use --only-datasets / --limit-per-cell)", " ".join(extra))
        return 2
    schemes = [s for s in args.schemes if s in E17_SYNTH_SCHEMES]
    try:
        jobs = make_e17_dev_jobs(args.only_datasets, schemes, args.limit_per_cell,
                                 args.out_root or "runs/e17_dev", args.log_stem or "e17_dev")
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    problems: list[str] = []
    for split in ("admin", "fam"):
        if any(j.split == split for j in jobs):
            problems += check_e17_admin(PROJECT_ROOT / E17_SPLITS[split] / "admin_units.csv",
                                        {d: r for d, r in E17_ADMIN_RANGES.items()
                                         if any(j.dataset == d and j.split == split for j in jobs)})
    if problems:
        for msg in problems:
            logger.error("%s", msg)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{e17_dev_summary(jobs)}\n")
    return 0


def _main_e17_conf(args: argparse.Namespace) -> int:
    """Write the E17 confirmation job list and print its summary to standard output."""
    extra = [o for o, v in (("--datasets", args.datasets), ("--deploy-start", args.deploy_start),
                            ("--deploy-end", args.deploy_end), ("--ranges", args.ranges),
                            ("--per-chunk", args.per_chunk), ("--only-datasets", args.only_datasets))
             if v is not None]
    if extra:
        logger.error("--phase e17_conf does not take %s (use --years / --groups / --limit-per-cell)", " ".join(extra))
        return 2
    schemes = [s for s in args.schemes if s in E17C_ALL_SYNTH_SCHEMES]
    try:
        jobs = make_e17_conf_jobs(args.years, args.groups, schemes, args.limit_per_cell,
                                  args.out_root or "runs/e17_conf", args.log_stem or "e17_conf")
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    if not jobs:
        logger.error("no job for these filters")
        return 2
    problems = check_e17_conf_inputs(jobs, PROJECT_ROOT)
    if problems:
        for msg in problems:
            logger.error("%s", msg)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{e17_conf_summary(jobs)}\n")
    return 0


def _main_e13_alpha(args: argparse.Namespace) -> int:
    """Write the E13-D job list and print its summary to standard output."""
    extra = [o for o, v in (("--datasets", args.datasets), ("--deploy-start", args.deploy_start),
                            ("--deploy-end", args.deploy_end), ("--ranges", args.ranges),
                            ("--per-chunk", args.per_chunk)) if v is not None]
    if extra:
        logger.error("--phase e13_alpha does not take %s (use --only-datasets / --limit-per-cell)", " ".join(extra))
        return 2
    try:
        jobs = make_e13_alpha_jobs(args.only_datasets, args.schemes, args.limit_per_cell,
                                   args.out_root or "runs/e13_alpha", args.log_stem or "e13_alpha")
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{e13_alpha_summary(jobs)}\n")
    return 0


def _main_e13_admin(args: argparse.Namespace) -> int:
    """Write the E13-B job list and print its summary to standard output."""
    extra = [o for o, v in (("--datasets", args.datasets), ("--deploy-start", args.deploy_start),
                            ("--deploy-end", args.deploy_end), ("--ranges", args.ranges),
                            ("--per-chunk", args.per_chunk)) if v is not None]
    if extra:
        logger.error("--phase e13_admin does not take %s (use --only-datasets / --limit-per-cell)", " ".join(extra))
        return 2
    splits_dir = args.admin_splits_dir or E13_ADMIN_SPLITS_DIR
    csv_path = Path(splits_dir) / "admin_units.csv"
    if not csv_path.exists():
        logger.error("%s missing (generate it with code/e13_admin.py make-splits)", csv_path)
        return 2
    try:
        jobs = make_e13_admin_jobs(csv_path, args.only_datasets, args.limit_per_cell,
                                   args.out_root or "runs/e13_admin", args.log_stem or "e13_admin", splits_dir)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{e12_summary(jobs)}\n")
    return 0


def _main_e12(args: argparse.Namespace) -> int:
    """Write the E12 job list and print its summary to standard output."""
    extra = [o for o, v in (("--datasets", args.datasets), ("--deploy-start", args.deploy_start),
                            ("--deploy-end", args.deploy_end), ("--ranges", args.ranges),
                            ("--per-chunk", args.per_chunk)) if v is not None]
    if extra:
        logger.error("--phase e12 does not take %s (use --only-datasets / --limit-per-cell)", " ".join(extra))
        return 2
    try:
        jobs = make_e12_jobs(args.only_datasets, args.schemes, args.limit_per_cell, args.out_root or "runs",
                             args.log_stem or "e12")
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{e12_summary(jobs)}\n")
    return 0


def _parse_ranges(items: Sequence[str]) -> dict[str, tuple[int, int]]:
    """Parse ``dataset:start:end`` items.

    Args:
        items: The items.

    Returns:
        Range per dataset.

    Raises:
        ValueError: For a malformed item, an unknown or repeated dataset.
    """
    out: dict[str, tuple[int, int]] = {}
    for item in items:
        parts = item.split(":")
        if len(parts) != 3 or parts[0] not in SEC_PER_DEPLOY or parts[0] in out:
            raise ValueError(f"bad range {item!r} (want dataset:start:end, each dataset once)")
        out[parts[0]] = (int(parts[1]), int(parts[2]))
    return out


def _year_arg(text: str) -> int | str:
    """--years item: a four-digit AQS year as int, anything else (aurn2024) as text (argparse checks the choices)."""
    return int(text) if text.isdigit() else text


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--phase", choices=("dev", "full", "custom", "e12", "e13_admin", "e13_alpha", "e14_sens",
                                       "e13_deep", "e15_loo", "e17_dev", "e17_conf"),
                   required=True)
    p.add_argument("--out", type=Path, required=True, help="job list to write")
    p.add_argument("--datasets", nargs="+", choices=list(SEC_PER_DEPLOY), help="custom: datasets")
    p.add_argument("--schemes", nargs="+", choices=list(SCHEMES), default=list(SCHEMES))
    p.add_argument("--deploy-start", type=int, help="custom: first deployment")
    p.add_argument("--deploy-end", type=int, help="custom: one past the last deployment")
    p.add_argument("--ranges", nargs="+", default=None, metavar="DS:A:B",
                   help="custom: one range [A, B) per dataset instead of --datasets/--deploy-start/--deploy-end")
    p.add_argument("--out-root", default=None,
                   help="custom: chunk directories (default runs/e11_dev for dev, runs/e11_full for full); "
                        "e12: root of the e12_<driver> directories (default runs)")
    p.add_argument("--log-stem", default=None,
                   help="custom: logs/<stem>_<job>.log (default e11_dev for dev, e11_full for full); "
                        "e12: logs/<stem>_<driver>_<block>.log (default e12)")
    p.add_argument("--per-chunk", type=int, default=None, help="largest number of deployments per chunk")
    p.add_argument("--only-datasets", nargs="+", choices=list(E12_OPP_RANGES), default=None,
                   help="e12: only these datasets (local dry run)")
    p.add_argument("--limit-per-cell", type=int, default=None,
                   help="e12: only the first N deployments of every dataset x scheme range of every driver")
    p.add_argument("--admin-splits-dir", default=None,
                   help=f"e13_admin: administrative splits directory with admin_units.csv (default "
                        f"{E13_ADMIN_SPLITS_DIR}); also the drivers' --splits-dir")
    p.add_argument("--years", nargs="+", type=_year_arg, choices=list(E17C_YEARS), default=None,
                   help="e17_conf: only these confirmation years: 2024 2022 aurn2024 (default all three)")
    p.add_argument("--groups", nargs="+", choices=list(E17C_GROUPS), default=None,
                   help="e17_conf: only these groups (default all)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Write the job list and print the summary.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args(argv)
    if args.phase != "e13_admin" and args.admin_splits_dir is not None:
        logger.error("--admin-splits-dir is an option of --phase e13_admin")
        return 2
    if args.phase != "e17_conf" and (args.years is not None or args.groups is not None):
        logger.error("--years and --groups are options of --phase e17_conf")
        return 2
    if args.phase == "e17_conf":
        return _main_e17_conf(args)
    if args.phase == "e12":
        return _main_e12(args)
    if args.phase == "e13_admin":
        return _main_e13_admin(args)
    if args.phase == "e13_alpha":
        return _main_e13_alpha(args)
    if args.phase == "e14_sens":
        return _main_e14_sens(args)
    if args.phase == "e13_deep":
        return _main_e13_deep(args)
    if args.phase == "e15_loo":
        return _main_e15_loo(args)
    if args.phase == "e17_dev":
        return _main_e17_dev(args)
    if args.only_datasets is not None or args.limit_per_cell is not None:
        logger.error("--only-datasets and --limit-per-cell are options of --phase e12, e13_admin, e13_alpha, "
                     "e14_sens, e13_deep, e15_loo and e17_dev")
        return 2
    if args.phase in PHASE_DEFAULTS:
        base_ranges, base_root, base_stem = PHASE_DEFAULTS[args.phase]
        ranges = dict(base_ranges)
        out_root = args.out_root or base_root
        log_stem = args.log_stem or base_stem
    else:
        need = [("--out-root", args.out_root), ("--log-stem", args.log_stem)]
        if args.ranges is None:
            need += [("--datasets", args.datasets), ("--deploy-start", args.deploy_start),
                     ("--deploy-end", args.deploy_end)]
        missing = [o for o, v in need if v is None]
        if missing:
            logger.error("custom phase needs %s", " ".join(missing))
            return 2
        try:
            ranges = (_parse_ranges(args.ranges) if args.ranges is not None
                      else {ds: (args.deploy_start, args.deploy_end) for ds in args.datasets})
        except ValueError as exc:
            logger.error("%s", exc)
            return 2
        out_root, log_stem = args.out_root, args.log_stem
    jobs = make_jobs(ranges, args.schemes, out_root, log_stem, per_chunk=args.per_chunk)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    logger.info("wrote %s\n%s", args.out, summary(jobs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
