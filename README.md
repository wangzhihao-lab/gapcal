# Prediction Intervals in Sensor Gaps: Pseudo-Deployment Calibration for Sparse Monitoring Networks

Zhihao Wang, Min Ren, Xia Liang, Gaoyong Li, Ding Ding (manuscript under review)

This repository holds the code and data of the paper: the method (GapCal), the competing methods, the hold-out
protocols, the deployment splits, the predictions written before the confirmation runs, and the scripts that produce
every table and figure.

A monitoring network has sensors at some locations and none at others. GapCal builds prediction intervals for
locations without a sensor, including locations inside sensor gaps, with a coverage target set by conformal
prediction: it calibrates on pseudo-deployments drawn from the family of regions the gap belongs to, and it learns a
time-varying scale on them.

```
git clone https://github.com/wangzhihao-lab/gapcal.git
cd gapcal
```

## Layout

| Path | Content |
|---|---|
| `code/` | The method, the competing methods, the experiment drivers, the report and table scripts, and the data preparation (`prepare_*.py`); `code/e33_export.R` is the R script of the check against the code of Sen and Saha (see External code). |
| `code/fetch/` | Download helpers for the air-quality data (see `DATA.md`). |
| `code/tests/` | Tests (pytest); `code/tests/fixtures/e33_sw/` holds rows exported from the code and data of Sen and Saha, with their source and licence in `NOTICE`. |
| `cloud/` | Job pool (`run_pool_mem.py`), job-list generators (`make_jobs*.py`), per-chunk output checks. |
| `cloud_status/` | The job lists that produced the outputs read by the tables (one shell command per line). |
| `splits/` | The deployment splits used in the paper, with checksum lists (`*_SHA256SUMS.txt`). |
| `evidence/` | Summary tables of the experiments (CSV), which the table and figure scripts read; among them the selection table and the predictions written before the confirmation runs, with their checksums. `evidence/E23_timestamps/` and `evidence/E31_timestamps/` hold the time-stamp tokens of the second and third frozen records. |
| `paper/figures/` | Figure scripts; `paper/figures/data/` holds the data behind Fig. 1 and the coverage figures (Fig. 4 and Fig. S3). |
| `paper/tables/` | Generated LaTeX tables and the CSV files behind them, and the copies of eleven of them as the paper prints them (written by `code/paper_tables_printed.py`; see `REPRODUCE.md`). |
| `DATA.md` | The data sets: source, licence, download and cleaning scripts, sha256 of the cleaned files. |
| `REPRODUCE.md` | The script and command behind every table and figure, the names of the methods in the outputs, and the job lists of the experiments. |
| `MANIFEST.sha256` | sha256 of every file. |

Every Python file states its run command at the end of its module docstring. Commands are run from the repository
root. Comments and docstrings cite design notes (`plan/`) and reports (`evidence/*.md`) of the project by file name;
these working documents are not part of this repository, and the protocol is given in the supplementary material of
the paper.

## Environment

Python 3.12 (`requires-python = ">=3.12,<3.13"` in `pyproject.toml`). The pinned dependencies are numpy 2.5.4,
scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1 and torch 2.15.0; the development tools are pytest (>= 9.2.0) and
ruff (>= 0.17.4). `uv.lock` fixes every transitive version.

With uv:

```
uv sync
```

With pip (the same top-level pins; transitive versions are not fixed this way):

```
python3.12 -m venv .venv
.venv/bin/pip install numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1 pandas==3.1.1 torch==2.15.0 "pytest>=9.2.0" "ruff>=0.17.4"
```

The job lists call `.venv/bin/python`, so keep the environment in `.venv`. The figure scripts also need matplotlib,
which is not part of the lock file; their docstrings show how they were run with `uv run --with matplotlib`. The two
map figures (Fig. 1 and Fig. 4) also need geopandas (`--with geopandas`) and the boundary files below.

## Data

The raw and cleaned data are not part of this repository. `DATA.md` lists each data set with its source, licence,
download script, cleaning script and the sha256 of our cleaned file.

The per-deployment outputs of the experiments (`runs/`, about 2.1 GiB) are not included either; they are available
from the authors on request. The summary tables computed from them are in `evidence/` (see `REPRODUCE.md`).

## Map boundaries

The maps of Fig. 1 (country borders) and Fig. 4 (state and country borders) are drawn from two public-domain boundary
files, which are not part of this repository. The figure scripts read them from the zip archives under
`external/geo/`:

```
mkdir -p external/geo/census_states_2023 external/geo/naturalearth_50m_admin0
curl -L -o external/geo/census_states_2023/cb_2023_us_state_20m.zip https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip
curl -L -o external/geo/naturalearth_50m_admin0/ne_50m_admin_0_countries.zip https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip
```

The files we used, downloaded on 2026-11-28, have the sha256 below; Natural Earth may serve a later version at the
same address.

| File | Source | sha256 |
|---|---|---|
| `cb_2023_us_state_20m.zip` | US Census Bureau, cartographic boundary file of the states, 2023, 1:20,000,000 | `0fd2d6562708ff8182c00d5d25b5556d049ecf2794d97b89ed2dac4d5e9e2c8d` |
| `ne_50m_admin_0_countries.zip` | Natural Earth, Admin 0 countries, 1:50m | `5fed433373581fa648920435f937d95f2d3c0200e067409c6478dcdf1b853139` |

## Tests

```
.venv/bin/python -m pytest -q code/tests
```

Tests whose inputs are not part of this repository are skipped; most of them need the cleaned data, others the run
outputs, the IGNNK or KITS code or the frozen records. Some slow tests run only when an environment variable is set, and the
test that compares the code files with the sha256 stored in the first frozen record is always skipped (see Frozen
records). `-rs` lists every skipped test with its reason.

## Reproducing the paper

`REPRODUCE.md` maps every table and figure to the script and command that produce it and to the files it reads. It
also gives the names of the methods in the outputs, the job lists of the experiments, and the inputs that are not
part of this repository.

## Frozen records

Three analyses were frozen before their runs started: the method, its settings and the predictions were written
down in a record, together with the sha256 of every file involved.

| Record | sha256 of the record | Test |
|---|---|---|
| `E17_frozen.json` (first record) | `b2a540f77872ecfc0d5458d5736cea510d3c6ae63793b4812cc1d692851e78f1` | US EPA AQS 2024 and 2022, UK AURN 2024 |
| `E23_frozen.json` (second record) | `f5191e28ba0edd58b8519c05217ed61e1d85c1ed726d6776dfc122d25ac38fdc` | EEA network, 2024 and 2025 |
| `E31_frozen.json` (third record) | `0b03d2c4d401c353ad414c2e8aa2ca325b3bc779e71fd3a19e2b12ba15955df2` | EEA network, 2025, each month calibrated on the month before |

The records are not part of this repository; they are available from the authors on request, and the sha256 above
identifies them. Of the files the first two fix, this repository holds the selection table and the prediction tables
(CSV files under `evidence/`) and the deployment splits (`splits/`), all byte for byte, and the code. In the code
files, comments, docstrings and message strings were edited for publication and translated into English where
needed; a file changed in this way no longer has the recorded sha256, and no statement was changed otherwise. The
third record fixes its job list (`cloud_status/jobs_e31_eea2025_R.txt`) and the deployment splits it uses, both
published byte for byte, and it lists the sha256 of every code file of the project when it was made, so that a later
change would be visible; it does not fix their statements. The code files of this repository are among them, edited
as above, and eight of them also had statements edited for publication: `code/paper_tables_v46.py`,
`code/paper_tables_v3b.py`, `code/e25_report.py`, `code/e27_gaplikeness.py` and `code/fig_deploy_data.py` stop
with a message where a frozen record is missing; `code/paper_tables_v3b.py`, `code/paper_tables_w.py`,
`code/paper_tables_w_eea.py` and `code/paper_tables_supp_v3.py` take the number of administrative units of each
data set from `evidence/E18_k_plus_1.csv` instead of a working report, and the last of them skips its comparisons
with such reports; `code/paper_tables_v46.py` writes the command of one report without a local wrapper. The cleaned
data, the working documents and the other code files of the project that the records also name are not included.

The checksum lists check the published files (files that are not included are passed over):

```
sha256sum -c MANIFEST.sha256
sha256sum -c --ignore-missing splits/*_SHA256SUMS.txt
```

On macOS without `sha256sum`, `shasum -a 256 -c` replaces `sha256sum -c`.

The sha256 of the second and of the third record were each signed by two RFC 3161 time-stamping authorities
(DigiCert and Sectigo) before the runs started; only the sha256 was sent to them. The requests (`.tsq`), the signed
tokens (`.tsr`) and their text dumps are in `evidence/E23_timestamps/` and `evidence/E31_timestamps/`. A token can be
checked against the sha256 alone, given a file of trusted root certificates (for example the system bundle):

```
openssl ts -verify -digest f5191e28ba0edd58b8519c05217ed61e1d85c1ed726d6776dfc122d25ac38fdc -in evidence/E23_timestamps/E23_frozen.json.digicert.tsr -CAfile /etc/ssl/cert.pem
openssl ts -verify -digest f5191e28ba0edd58b8519c05217ed61e1d85c1ed726d6776dfc122d25ac38fdc -in evidence/E23_timestamps/E23_frozen.json.sectigo.tsr -CAfile /etc/ssl/cert.pem
openssl ts -verify -digest 0b03d2c4d401c353ad414c2e8aa2ca325b3bc779e71fd3a19e2b12ba15955df2 -in evidence/E31_timestamps/E31_frozen.json.digicert.tsr -CAfile /etc/ssl/cert.pem
openssl ts -verify -digest 0b03d2c4d401c353ad414c2e8aa2ca325b3bc779e71fd3a19e2b12ba15955df2 -in evidence/E31_timestamps/E31_frozen.json.sectigo.tsr -CAfile /etc/ssl/cert.pem
```

All four print `Verification: OK` with OpenSSL 4.1.0; the LibreSSL at `/usr/bin/openssl` on macOS did not find the
issuer certificate in our test.

## External code

Two predictors use their authors' code, which is not included here: IGNNK, whose repository has no licence file, and
KITS, whose repository is under the S-Lab License 1.0 (non-commercial use). Clone them into `external/` and check out
the commits we used; `code/e5_ignnk.py` and `code/e5_kits.py` load the model files from there and check their sha256:

```
git clone https://github.com/Kaimaoge/IGNNK.git external/IGNNK
git -C external/IGNNK checkout 09fbcee3789de13ff2767f7244b9dcd81db12e90
git clone https://github.com/Sam1224/KITS.git external/KITS
git -C external/KITS checkout 957e20179758ea97cce17cf40bc08c668287724f
```

The supplementary material compares our implementations of SW, GSCP and sLSCP with the code of Sen and Saha (the
repository of SW, MIT licence) on their PM2.5 data. The R script `code/e33_export.R` runs their functions on the 20
random folds of their application and exports every fold's monitors, residuals, covariance parameters and intervals;
`code/e33_sw_compare.py compare` recomputes the intervals with `code/e7_opponents.py`. It needs R with the packages
ranger, BRISC, RANN and readr, and the package scp of Mao, Martin and Reich (GPL-3), which their code loads. We used R
4.5.3 with ranger 0.18.0, BRISC 1.0.6, RANN 2.6.2, readr 2.2.0, and scp 0.1.0 with its imports geoR 1.9-6, fields
17.3, viridis 0.6.5 and dplyr 1.2.1:

```
git clone https://github.com/ArkajyotiSaha/spatial-conformal-whitening.git external/sw
git -C external/sw checkout 8d5d6de50ffe7d602752f873a6b49d06743ac713
git clone https://github.com/mhuiying/scp.git external/scp
git -C external/scp checkout ded3b15ce8326f2df086996d6451a51930b2ceb9
R CMD INSTALL external/scp
R_RANGER_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript --vanilla code/e33_export.R external/sw runs/e33_sw_repro/export
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .venv/bin/python -I code/e33_sw_compare.py compare --export runs/e33_sw_repro/export --out runs/e33_sw_repro/compare
```

The export reads their script `Real_data_codes/Real_data_analysis.R` and evaluates only the statements before its
first run section, and writes only under its output directory. Neither repository is included; the test of the
comparison (`code/tests/test_e33_sw_compare.py`) runs on the rows of the first fold in `code/tests/fixtures/e33_sw/`.

`code/e32_di_opp.py xauthor --author-dir DIR` checks our implementation of the three dissimilarity-conditioned methods
against the author's files `code/conformal.py` and `code/aoa.py` of https://github.com/sana9145/spatial-conformal at
commit 4d56cf2d34259b68b2d72075e2a467cc4cca742f, put in `DIR`; they are not included either.

## Licence

The code is released under the MIT licence (`LICENSE`). The data sets keep their own licences (see `DATA.md`).

## Citation

If you use this code, please cite the paper:

Z. Wang, M. Ren, X. Liang, G. Li, and D. Ding, "Prediction Intervals in Sensor Gaps: Pseudo-Deployment Calibration for Sparse Monitoring Networks," manuscript under review.

Questions, problem reports and requests for the files that are not included: please open an issue at https://github.com/wangzhihao-lab/gapcal/issues.
