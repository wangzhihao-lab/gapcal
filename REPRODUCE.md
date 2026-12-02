# Reproducing the tables and figures

All commands are run from the repository root with the environment of `README.md`. The experiment drivers write one
directory per chunk of deployments under `runs/`; the report scripts summarise them into `evidence/`; the table and
figure scripts read `evidence/` and `runs/` and write `paper/tables/` and `paper/figures/out/`. Each script's
docstring states its inputs in full and its command; the commands below are those of the docstrings, shortened to
`python`. The figure scripts need matplotlib (`uv run --offline --no-project --python .venv/bin/python --with
matplotlib python -I <script>`, as in their docstrings); the two map figures, Fig. 1 and Fig. 4, also need geopandas
(`--with geopandas`) and the boundary files of `README.md` (Map boundaries).

The per-deployment outputs under `runs/` are not part of this repository (the directories of the job lists below
hold about 2.1 GiB in some 39,000 files); they are available from the authors on request. The summary tables under
`evidence/` are, so the tables and figures that read only `evidence/` can be rebuilt without rerunning the
experiments. The last section lists the inputs that are not part of this repository.

## Method names

The outputs and the summary tables name a method by its group (column `group` or `source`) and its code name (column
`method`):

| Name in the paper | Group | Code name |
|---|---|---|
| GapCal | `e17fam` | `gam_t_global_f01` |
| GapCal-RW | `e17fam` | `gam_t_global_f01_gw` |
| GapCal-R | outputs of `code/e18_family.py` | `fam_pac_t` |
| HCP-R | `e17fam` | `hcp_jk` |
| Split CP, learned scale | `ours` | `loo_t_sc` |
| Split CP | `cheap` | `scp_b` (score `abs`) |
| Split CP (scaled) | `cheap` | `scp_a` (score `norm`) |
| Split CP (per time) | `heavy` | `naive_snap` |
| GeoCP | `cheap` | `geocp_alg1` |
| Cluster-aware CP | `cheap` | `clustercp` |
| LSCP-QR | `heavy` | `lscp_jx` |
| OmniST-M | `cheap` | `omnist` |
| Conditional CP | `heavy` | `condconf` |
| SW | `heavy` | `sw_snap_global` |
| GSCP | `heavy` | `gscp_snap_global` |
| sLSCP | `heavy` | `slscp_snap_global` |
| DM-Mask | `cheap` | `cpmda_radius` |
| Kriging interval | `krigvar` | `krig_int` |
| HCP-R (scaled), HCP-R with scores scaled by the kriging standard error | `e35` | `hcp_ks` |
| regions, kriging SE (the same scores with the weights of GapCal; Table V) | `e35` | `reg_ks` |

The predictors are `krg` (kriging) and `lr` (linear); the four methods with a per-time split (SW, GSCP, sLSCP and
Split CP (per time)) carry `gp` in the column `predictor`. In the outputs of the IGNNK predictor
(`code/e17_deep.py`), Split CP is `loo_global_sc`. The rows of the tables are defined in `code/paper_tables_v3.py`
(`ADMIN_ROWS`, `ADMIN_EXTRA`).

## Paper (main text)

Table I (related methods) is written in the LaTeX source of the paper; every other table and figure of the paper is
listed here.

| Table or figure | Script and command | Inputs |
|---|---|---|
| Fig. 1 (`fig1_motivation.pdf`) | `python paper/figures/fig1_motivation.py` (also needs geopandas) | `paper/figures/data/fig1_example.csv` and `.json` (written by `python code/fig1_example.py` from `runs/e23_eea/eea2024/{cheap,e17fam}`, `splits/e23_eea2024_fam` and `data_e23/eea2024`); `paper/figures/data/fig1c_distances.csv` and `.json`, the distances of panel (c) (written by `python code/fig1c_distances.py` from `data_e23/eea2024/clean/aqs_pm25.npz` and `splits/e23_eea2024_admin`); `data_e23/eea2024/clean/aqs_pm25.npz`; the Natural Earth country borders (`README.md`, Map boundaries) |
| Fig. 2 (`fig2_framework.pdf`) | `python paper/figures/fig2_framework.py` | none (schematic) |
| Table II (`tables/v3/tab_datasets_compact_marked.tex`) | `python code/paper_tables_compact.py`, which writes `tables/v3/tab_datasets_compact.tex`; then `python code/paper_tables_printed.py` (the printed copy, see below) | `paper/tables/datasets/tab_datasets.tex` (Table SIII, below) |
| Fig. 3 (`fig_rq2.pdf`; the 95% version `fig_rq2_level95.pdf` is Fig. S2) | `python paper/figures/fig_rq2.py` | `evidence/E12_deficit_index_deciles_v3.csv`, `evidence/E12_deficit_index_deciles.csv`, `evidence/E12_deficit_opponents_cells_v3.csv`, `evidence/E12_deficit_opponents_cells.csv`, `evidence/E13_admin_compare.csv`, `evidence/E13_admin_predictions.csv`, `evidence/E13_alpha_predcheck.csv`, `evidence/E17_conf_predictions_y2024.csv`, `evidence/E17_conf_predictions_y2022.csv`, `evidence/E17_conf_report.csv`, `runs/e17_conf/y<year>/ours` |
| Table III (`tables/v3/tab_best_all.tex`) | `python code/paper_tables_v3.py build --out-dir paper/tables/v3` | as the synthetic-gap tables (Tables SIX and SX, below) |
| Table IV (`tables/v3/tab_confirm_v411_shaded.tex`) | `python code/paper_tables_v46.py build --out-dir paper/tables/v3`, which writes `tables/v3/tab_confirm.tex`; `python code/tab_confirm_v411.py`, which adds the column Roll. of EEA 2025 (the third prespecified test) and writes `tab_confirm_v411.tex`; `python code/e35_table.py`, which writes the row of HCP-R with scaled scores (`tables/v3/e35_row_confirm.tex`); then `python code/paper_tables_printed.py` (the printed copy, see below) | `evidence/E31_eea2025_R.csv` (the added column), `evidence/E35_hcp_scaled.csv` (the added row; Table SXLVI, below) and, for `tab_confirm.tex`: `runs/e17_conf`, `runs/e17_dev/fam`, `runs/e20_time`, `runs/e23_eea`, `runs/e23_eea_family`, `runs/e24_eea_lag`, `runs/e25_krigvar`, `runs/e26_eea_ours`, `evidence/E17_frozen.json`, `evidence/E23_frozen.json`, `evidence/E18_family_*.csv`, `evidence/E20_timeorder.csv`, `evidence/E23_conf_report.csv`, `evidence/E25_krigvar.csv`, `evidence/E26_eea_ablation.csv`, `evidence/E26_acceptance_checks.txt` (not included; see the last section) |
| Fig. 4 (`fig_deploy_map.pdf`), coverage of every held-out state of AQS 2024 and country of EEA 2024 on a map | `python paper/figures/fig_deploy_map.py` (also needs geopandas) | `paper/figures/data/fig_deploy.csv` and `.json` (written by `python code/fig_deploy_data.py`; see Fig. S3, below), `evidence/E27_gaplikeness.csv` (the area code of each deployment), and the boundary files of the US Census Bureau and Natural Earth (`README.md`, Map boundaries) |
| Fig. 5 (`fig_rules.pdf`), calibration rules by month and easiness gap | `python paper/figures/fig_rules.py` (uses the functions of `paper/figures/fig_months.py` and `fig_easiness.py`) | `runs/e23_eea` (rule R, through `code/paper_tables_e24.py`), `paper/tables/v3/accounting_w8.csv`; checked against `tables/v3/tab_eea_months.tex` and `tab_accounting_w_all8.tex` |
| Table V (`tables/v3/tab_ablation_conf_compact_shaded.tex`) | `python code/paper_tables_v46.py build --out-dir paper/tables/v3`, which writes `tables/v3/tab_ablation_conf_compact.tex`; `python code/e35_table.py`, which writes the row with the kriging standard error and the weights of GapCal (`tables/v3/e35_rows_ablation.tex`); then `python code/paper_tables_printed.py` (the printed copy, see below) | as `tab_confirm.tex`, and `evidence/E35_hcp_scaled.csv` |

## Supplement

Tables SII, SV, SVII, SXIV and SL are written in the LaTeX source of the supplement; the other tables and the figures
are listed here, in the order of their first number.

| Table or figure | Script and command | Inputs |
|---|---|---|
| Table SI, easiness-gap parts (`tables/v3/tab_eps_parts.tex`); Table SXIX, competitor tally (`tab_tally.tex`); Table SXXXI, IGNNK (`tab_deep.tex`) | `python code/paper_tables_supp_v3.py build --out-dir paper/tables/v3` | `evidence/E17_conf_tally.csv`, `evidence/E17_deep_results.csv`, `evidence/E18_k_plus_1.csv` and the inputs named in the script's docstring |
| Fig. S1, hold-outs (`fig_holdouts.pdf`) | `python paper/figures/fig_holdouts.py` | `data/clean/aqi437.npz`, `splits/admin_20261111`, `splits/cloud_c9i_20261111` |
| Table SIII, data sets in full (`tables/datasets/tab_datasets.tex`) | `python code/paper_datasets.py build --data-dir data/clean --splits-dir splits/cloud_c9i_20261111 --admin-dir splits/admin_20261111 --out-dir paper/tables/datasets` | `data/clean/*.npz`, `splits/cloud_c9i_20261111`, `splits/admin_20261111` |
| Table SIV, selection (`tables/v3/tab_selection.tex`) | `python code/paper_tables_v3b.py build --out-dir paper/tables/v3` | `runs/e12_ours`, `runs/e13_alpha/{ours,heavy}`, `runs/e17_conf/y2024/{ours,e17fam}`, `runs/e17_conf/aurn2024/e17fam`, `runs/e17_dev/fam`, `evidence/E17_dev_alpha05.csv`, `evidence/E17_dev_selection.csv`, `evidence/E18_pool_index.csv`, `evidence/E18_family_*.csv`, `evidence/E17_frozen.json`, and reports that are not included (see the last section) |
| Table SVI, predictions of the first confirmation (`tables/v3/tab_predictions.tex`) | `python code/paper_tables_v3.py build --out-dir paper/tables/v3` | `runs/e13_admin/{ours,cheap,heavy}`, `runs/e17_conf`, `runs/e17_dev/fam`, `evidence/E17_conf_report.csv`, `evidence/E17_dev_selection.csv`, `evidence/E17_frozen.json` |
| Table SVIII, predictions of the second confirmation (`tables/v3/tab_eea_predictions.tex`, printed as `tab_eea_predictions_lbl.tex`); Table SXXXIX, its outcome (`tab_eea.tex`) | `python code/e23_conf_report.py report --frozen evidence/E23_frozen.json --runs-root runs/e23_eea --family-root runs/e23_eea_family --out-dir evidence --tables-dir paper/tables/v3 --expect-frozen-sha256 f5191e28ba0edd58b8519c05217ed61e1d85c1ed726d6776dfc122d25ac38fdc` (needs the second frozen record, and does not accept the code files as published here; see the last section); then `python code/paper_tables_printed.py` for the printed copy | `runs/e23_eea`, `runs/e23_eea_family`, `evidence/E23_frozen.json` and the files it names |
| Tables SIX and SX, synthetic gaps (`tables/v3/tab_main.tex`, `tab_main_lr.tex`); Table SXI, random hold-outs (`tab_random.tex`); Table SXII, traffic (`tab_traffic.tex`); Table SXIII, best competitors, linear predictor (`tab_best_all_lr.tex`; the kriging version `tab_best_all.tex` is Table III); Tables SXVI and SXVII, administrative gaps (`tab_admin.tex`, `tab_admin_lr.tex`) | `python code/paper_tables_v3.py build --out-dir paper/tables/v3` | `runs/e12_{ours,cheap,heavy}`, `runs/e13_admin/{ours,cheap,heavy}`, `runs/e17_conf`, `runs/e17_dev/fam`, `evidence/E17_conf_report.csv`, `evidence/E17_dev_selection.csv` |
| Table SXV, radius of the diagnosis halved and doubled (`tables/v3/tab_rsens.tex`) | `python code/e28_table.py` | `evidence/E28_rsens.csv` (written by `python code/e28_report.py --runs runs/e28_rsens --out evidence/E28_rsens.md` from the outputs of `python code/e28_rsens.py run --out-dir runs/e28_rsens --workers 4` (cleaned data and splits), `runs/e12_ours`, `runs/e12_cheap`, `runs/e12_heavy`, `runs/e17_conf`, `runs/_e12_deficit_20261111_224951` and `evidence/E17_frozen.json`) |
| Fig. S2, Fig. 3 at 95% (`fig_rq2_level95.pdf`) | `python paper/figures/fig_rq2.py` | as Fig. 3 |
| Table SXVIII, confirmations, linear predictor (`tables/v3/tab_confirm_lr.tex`); Tables SXXV and SXXVIII, ablation on the confirmation data (`tab_ablation_conf.tex`, `tab_ablation_conf_lr.tex`, printed as `tab_ablation_conf_pairs.tex`, `tab_ablation_conf_lr_pairs.tex`); Table SXLII, rolling calibration on EEA 2024 (`tab_eea_rolling.tex`); Table SXLIV, kriging interval (`tab_krigvar.tex`, printed as `tab_krigvar_lbl.tex`) | `python code/paper_tables_v46.py build --out-dir paper/tables/v3`; then `python code/paper_tables_printed.py` for the printed copies | as `tab_confirm.tex` (Table IV, above) |
| Fig. S3, coverage of every held-out area (`fig_deploy.pdf`) | `python code/fig_deploy_data.py`, then `python paper/figures/fig_deploy.py` | `runs/e17_conf`, `runs/e23_eea`, `evidence/E17_frozen.json`, `evidence/E23_frozen.json` (read by `code/fig_deploy_data.py`, which writes `paper/figures/data/fig_deploy.csv` and `.json`, the only inputs of the figure script) |
| Fig. S4, held-out states (`fig_states.pdf`) | `python paper/figures/fig_states.py` | `runs/e17_conf`, `evidence/E17_conf_report.csv`, `evidence/E17_frozen.json` |
| Table SXX, mean interval width on the confirmation data (`tables/v3/tab_width_conf.tex`) | `python code/paper_tables_width.py` | `evidence/E17_conf_report.csv`, `evidence/E23_conf_report.csv`, `evidence/E18_family_eea2024.csv`, `evidence/E18_family_eea2025.csv`, `evidence/E25_krigvar.csv`, `paper/tables/v3/cells_v46.csv`, `paper/tables/v3/tab_confirm.tex`, `runs/e17_conf`, `runs/e23_eea`, `evidence/E23_frozen.json`, and two reports that are not included (see the last section) |
| Tables SXXI and SXXII, accounting on the eight data sets (`tables/v3/tab_accounting_w_all8.tex`, `tab_accounting_all8.tex`) | `python code/paper_tables_w_eea.py build --out-dir paper/tables/v3` | `evidence/E18_family_*.csv`, `evidence/E18_k_plus_1.csv`, `runs/e23_eea`, `runs/e23_eea_family`, `runs/e24_eea_lag` |
| Tables SXXIII and SXXIV, readings-weighted coverage (`tables/v3/tab_weighted.tex`, `tab_weighted_lr.tex`) | `python code/e19_weighted_coverage.py` | `runs/e13_admin/{ours,cheap,heavy}`, `runs/e17_conf`, `runs/e17_dev/fam` |
| Tables SXXVI and SXXVII, ablation (`tables/v3/tab_ablation.tex`, `tab_ablation_lr.tex`, printed as `tab_ablation_pairs.tex`, `tab_ablation_lr_pairs.tex`); Table SXXIX, pool index (`tab_poolindex.tex`); Table SXXX, alpha 0.05 (`tab_alpha05.tex`) | `python code/paper_tables_v3b.py build --out-dir paper/tables/v3`; then `python code/paper_tables_printed.py` for the printed copies | as the selection table (Table SIV) |
| Table SXXXII, IGNNK diagnostic (`tables/v3/tab_e29_diag.tex`) | `python code/e29_diag_table.py` | `evidence/E29_diag.csv` (written by `python code/e29_diag.py summarize` after `python code/e29_diag.py run` for each of the six states, which reruns `code/e29_ignnk_opp.py` with the IGNNK code on `data_e17/y2024` and compares the result with `runs/e29_ignnk_opp/y2024`) |
| Table SXXXIII, IGNNK with the competitors (`tables/v3/tab_ignnk_opp.tex`) | `python code/e29_table.py` | `evidence/E29_ignnk_opp.csv` (written by `python code/e29_report.py` from `runs/e29_ignnk_opp` and `runs/e22_deep`) and `evidence/E22_ignnk_conf.csv` (written by `python code/e22_report.py` from `runs/e22_deep` and `paper/tables/v3/cells_admin.csv`) |
| Table SXXXIV, KITS on AURN 2024 (`tables/v3/tab_kits_conf.tex`) | `python code/e30_table.py` | `evidence/E30_kits_conf.csv` (written by `python code/e30_report.py` from `runs/e30_kits/aurn2024` and `data_e17/aurn2024`; the runs need the KITS code, `README.md`, External code) |
| Fig. S5, sensitivity (`fig_sens.pdf`) | `python paper/figures/fig_sens.py` | `evidence/E21_sens.csv` |
| Tables SXXXV and SXXXVI, time-ordered calibration (`tables/v3/tab_timeorder.tex`, `tab_timeorder_lag.tex`) | `python code/e20_report.py` | `runs/e20_time`, `runs/e17_conf`, `evidence/E17_frozen.json`, `evidence/E20_precheck.csv`, `paper/tables/v3/cells_admin.csv` |
| Table SXXXVII, sensitivity (`tables/v3/tab_sens.tex`) | `python code/e21_report.py` | `runs/e21_sens`, `runs/e17_dev/fam`, `paper/tables/v3/cells_admin.csv` |
| Table SXXXVIII, EEA by country (`tables/v3/tab_eea_countries.tex`); Table SXL, scale index (`tab_eea_scale_index.tex`); Table SXLIII, EEA by month (`tab_eea_months.tex`) | `python code/paper_tables_e24.py` | `evidence/E23_conf_report.csv`, `evidence/E24_scale_index.csv`, `runs/e23_eea`, `runs/e24_eea_lag` |
| Table SXLI, third prespecified test (`tables/v3/tab_eea2025_rolling.tex`) | `python code/e31_table.py` | `evidence/E31_eea2025_R.csv` (written by `python code/e31_report.py report` from `runs/e31_eea2025_R`, `runs/e23_eea` and the second and third frozen records; `python code/e31_report.py validate` first checks the code path on EEA 2024) |
| Table SXLV, dissimilarity-conditioned methods (`tables/v3/tab_dicp.tex`) | `python code/e32_table.py` | `evidence/E32_di_opp.csv` (written by `python code/e32_report.py` from `runs/e32_dicp`, the GapCal outputs of `runs/e17_conf` and `runs/e23_eea`, the first two frozen records, the log of the job pool `logs/pool_local_e32_dicp.out` and three deployments recomputed before the batch, `runs/_e32_accept_v2`) |
| Table SXLVI, HCP-R with scaled scores (`tables/v3/tab_e35_supp.tex`; its rows in Tables IV and V are `e35_row_confirm.tex` and `e35_rows_ablation.tex`) | `python code/e35_table.py` | `evidence/E35_hcp_scaled.csv` (written by `python code/e35_report.py` from `runs/e35_hcp_scaled`, `runs/e17_conf`, `runs/e17_dev/fam`, `runs/e20_time`, `runs/e23_eea`, `runs/e31_eea2025_R`, the first two frozen records, `paper/tables/v3/cells_v46.csv`, `cells_admin.csv` and `tab_eea_months.tex`, `evidence/E25_krigvar.csv`, `evidence/E31_eea2025_R.csv`, `cloud_status/jobs_e35.txt`, and the logs and the list of recomputed jobs of its acceptance step; see the last section); `e35_table.py` checks its formatting against the reference rows of `tab_confirm_v411.tex` and `tab_ablation_conf_compact.tex` |
| Table SXLVII, coverage against the distance of the held-out area from the monitored sensors (`tables/v3/tab_gaplike.tex`; per area `evidence/E27_gaplikeness.csv`) | `python code/e27_gaplikeness.py` | `paper/figures/data/fig_deploy.csv`, `paper/tables/v3/tab_confirm_lr.tex`, `runs/e17_conf`, `runs/e23_eea` (the 2024 outputs), `evidence/E17_frozen.json`, `evidence/E23_frozen.json`, and the cleaned data and splits named in the runs' `config.json` (to recompute the distances) |
| Table SXLVIII, cost (`tables/rq6/tab_cost.tex`); Tables SLI to SLIII, location-level results (`tab_location.tex`, `tab_location_lr.tex`, `tab_location_other.tex`) | `python code/paper_tables_rq6.py build --ours runs/e12_ours --cheap runs/e12_cheap --heavy runs/e12_heavy --status-dir cloud_status --out-dir paper/tables/rq6` | `runs/e12_{ours,cheap,heavy}`; `cloud_status/mem.tsv` (memory log of the job pool) |
| Table SXLIX, centre error (`tables/e16/tab_center.tex`, printed as `tab_center_lbl.tex`) | `python code/e16_center_error.py --data-dir data --splits-dir splits/cloud_c9i_20261111 --out-dir runs/e16_center_error_<stamp> --workers 2`; then `python code/paper_tables_printed.py` for the printed copy | `data/clean`, `splits/cloud_c9i_20261111` |
| Table SLIV, frozen-rule check on the earlier development runs (`tables/frozen/tab_frozen.tex`, printed as `tab_frozen_lbl.tex`) | `python code/paper_tables_frozen.py build --full runs/e11_full --out-dir paper/tables/frozen`; then `python code/paper_tables_printed.py` for the printed copy | `runs/e11_full` |

Eleven tables are printed from copies that `python code/paper_tables_printed.py` writes from the generated tables
beside them (`--tables` and `--out` choose other directories): Table II (`tab_datasets_compact_marked.tex`: the mark
of NREL-AL is a), Tables IV and V (`tab_confirm_v411_shaded.tex`, `tab_ablation_conf_compact_shaded.tex`: the row of
GapCal on a grey background, the rows of `code/e35_table.py` added, the post hoc mark on the columns and cells
computed after a freeze), Tables SXXV to SXXVIII (`*_pairs.tex`: the weights of the two single-sensor rows read sensor-time
pairs, since these rows pool all (sensor, time) scores with equal weight) and Tables SVIII, SXLIV, SXLIX and SLIV (`*_lbl.tex`: the labels of the outputs
replaced by the terms of the paper). The numbers are those of the generated tables. Each copy names its source in its
first line; run the script again after regenerating a source table. `code/tests/test_paper_tables_printed.py` checks
that the copies in this repository are what the script writes.

Three generated tables (`tab_tally.tex`, `tab_weighted.tex`, `tab_weighted_lr.tex`) carry a corrected row label: their
generators call the method `naive_snap` "Kriging interval", and `python code/paper_tables_relabel.py` rewrites that
label to "Split CP (per time)" after them (numbers unchanged; run it again after regenerating one of the three).

The summary tables under `evidence/` come from the report scripts: `code/e17_conf_report.py` (`E17_conf_report.csv`),
`code/e17_tally.py` (`E17_conf_tally.csv`), `code/e17_select.py` (`E17_dev_selection.csv`), `code/e18_family.py` and
`code/e18_family_report.py` (`E18_family_*.csv`), `code/e18_pool_index.py` (`E18_pool_index.csv`),
`code/e17_deep_report.py` (`E17_deep_results.csv`), `code/e17_alpha_report.py` (`E17_dev_alpha05.csv`),
`code/e12_deficit_deciles_v3.py` and `code/e12_deficit_opponents.py` (`E12_deficit_*.csv`), `code/e13_admin_report.py`
(`E13_admin_compare.csv`), `code/e13_alpha_predcheck.py` (`E13_alpha_predcheck.csv`), `code/e20_report.py`
(`E20_timeorder.csv`), `code/e21_report.py` (`E21_sens.csv`), `code/e22_report.py` (`E22_ignnk_conf.csv`),
`code/e23_conf_report.py report` (`E23_conf_report.csv`), `code/e24_posthoc.py` (`E24_scale_index*.csv`),
`code/e25_report.py` (`E25_krigvar.csv`), `code/paper_tables_v46.py e26-report` (`E26_eea_ablation.csv`),
`code/e27_gaplikeness.py` (`E27_gaplikeness.csv`, a post hoc analysis of the run outputs), `code/e12_di_baseline.py`
(`E12_di_baseline.csv`), `code/e28_report.py` (`E28_rsens.csv`), `code/e29_report.py` (`E29_ignnk_opp.csv`),
`code/e29_diag.py summarize` (`E29_diag.csv`), `code/e30_report.py` (`E30_kits_conf.csv`), `code/e31_report.py report`
(`E31_eea2025_R.csv`), `code/e32_report.py` (`E32_di_opp.csv`), `code/e35_report.py` (`E35_hcp_scaled.csv`),
`code/e12_deficit_vs_distance.py` (`E12_deficit_vs_distance.csv`) and `code/e34_distance_line.py`
(`E34_distance_line.csv`). Beside its CSV file each
report script writes a report (`.md`), which is not part of this repository. `code/e17_conf_predict_aurn.py` wrote the
AURN predictions of the first confirmation (`E17_conf_predictions_aurn2024.csv`), as `code/e17_conf_predict.py` the
AQS ones. `evidence/E18_k_plus_1.csv` gives the
number of administrative units of each data set; it was taken from the reports of `code/e18_family_report.py`, and no
script here writes it. Each script's docstring gives its command.

## Analyses quoted in the text

| Analysis | Script and command | Inputs |
|---|---|---|
| Density deficit against the distance to the nearest monitored sensor (`evidence/E12_deficit_vs_distance.csv`) | `python code/e12_deficit_vs_distance.py` | `evidence/E12_di_baseline.csv` (written by `python code/e12_di_baseline.py`), `evidence/E13_admin_compare.csv`, `evidence/E17_frozen.json`, `runs/e12_ours`, `runs/_e12_deficit_20261111_224951`, `runs/e17_conf`, the cleaned data and the splits |
| A distance line against the frozen predictions of the state coverages (`evidence/E34_distance_line.csv`) | `python code/e34_distance_line.py` | `evidence/E17_conf_predictions_y2024.csv`, `evidence/E17_conf_predictions_y2022.csv`, `evidence/E13_admin_compare.csv`, `evidence/E17_frozen.json`, `runs/e12_ours`, `runs/_e12_deficit_20261111_224951`, `runs/e17_conf`, the cleaned data and the splits |
| GapCal-RW against HCP-R on the European network | `python code/e23_rw_vs_hcp.py` | `runs/e23_eea`, `evidence/E23_frozen.json`; it writes a report only |
| Agreement of SW, GSCP and sLSCP with the code of Sen and Saha | `python code/e33_sw_compare.py compare` | the export of `code/e33_export.R` (`README.md`, External code) |

## Running the experiments

Each job list under `cloud_status/` has one shell command per line: a driver run on one chunk of deployments followed
by a check of its output. `cloud/run_pool_mem.py` runs a list in parallel within a memory budget; the lists can also be
run line by line. Most lists are generated by `cloud/make_jobs*.py`; `jobs_e25_krigvar.txt` by
`python code/e25_krigvar.py jobs`; `jobs_e29_ignnk_opp.txt` by `python code/e29_ignnk_opp.py make-jobs --out
cloud_status/jobs_e29_ignnk_opp.txt`; `jobs_e30_kits.txt` by `python code/e30_kits_conf.py jobs` with the rules named
in its first line; `jobs_e31_eea2025_R.txt` by `python code/e31_jobs.py`; `jobs_e32_dicp.txt` by
`python code/e32_di_opp.py jobs`; `jobs_e35.txt` by `python code/e35_hcp_scaled.py jobs`; `jobs_e24_eea_lag.txt`
and `jobs_e26_eea_ours.txt` were written directly in the same format. The runs of the radius check (`runs/e28_rsens`)
have no job list: `code/e28_rsens.py run` starts its own process pool.

| Job list | Jobs | Output directory |
|---|---:|---|
| `jobs_e11_full.txt` | 450 | `runs/e11_full` |
| `jobs_e12.txt` | 1350 | `runs/e12_{ours,cheap,heavy}` |
| `jobs_e13_admin.txt` | 174 | `runs/e13_admin` |
| `jobs_e13_alpha.txt` | 258 | `runs/e13_alpha` |
| `jobs_e13_deep.txt` | 72 | `runs/e13_deep` |
| `jobs_e14_sens.txt` | 150 | `runs/e14_sens` |
| `jobs_e15_loo.txt` | 199 | `runs/e15_loo` |
| `jobs_e17_dev_fam.txt` | 96 | `runs/e17_dev/fam` |
| `jobs_e17_conf.txt` | 336 | `runs/e17_conf` |
| `jobs_e17_session.txt` | 432 | the jobs of `jobs_e17_conf.txt` and `jobs_e17_dev_fam.txt` in one list (read by `cloud/make_jobs_e20.py` and `cloud/make_jobs_e23.py`) |
| `jobs_e17_a05_fam_local.txt` | 96 | `runs/e17_alpha05_local/fam` |
| `jobs_e17_deep_local.txt` | 93 | `runs/e17_deep_local` |
| `jobs_e18_family_local.txt` | 196 | `runs/e18_family` |
| `jobs_e18_typepool_local.txt` | 170 | `runs/e18_typepool` |
| `jobs_e18_typepool_sf_2023_local.txt` | 120 | `runs/e18_typepool_sf/y2023` |
| `jobs_e18_typepool_sf_2024_local.txt` | 50 | `runs/e18_typepool_sf` |
| `jobs_e20_time.txt` | 1204 | `runs/e20_time` |
| `jobs_e21_sens.txt` | 948 | `runs/e21_sens` |
| `jobs_e22_deep.txt` | 58 | `runs/e22_deep` |
| `jobs_e23_eea.txt` | 483 | `runs/e23_eea` |
| `jobs_e24_eea_lag.txt` | 46 | `runs/e24_eea_lag` |
| `jobs_e25_krigvar.txt` | 886 | `runs/e25_krigvar` |
| `jobs_e26_eea_ours.txt` | 23 | `runs/e26_eea_ours` |
| `jobs_e29_ignnk_opp.txt` | 58 | `runs/e29_ignnk_opp` |
| `jobs_e30_kits.txt` | 13 | `runs/e30_kits` (12 deployments on a GPU) and one recomputed deployment in `runs/_e30_recheck` |
| `jobs_e31_eea2025_R.txt` | 115 | `runs/e31_eea2025_R` |
| `jobs_e32_dicp.txt` | 146 | `runs/e32_dicp` |
| `jobs_e35.txt` | 972 | `runs/e35_hcp_scaled` |

Compute that was recorded (single-core hours, estimates from timed samples): the time-ordered rerun about 57 for its
1,204 jobs and the sensitivity runs about 24 for their 948 jobs; IGNNK on AQS 2024 about 20.5 minutes per deployment,
about 15.7 hours for its 46 deployments; the EEA confirmation about 25 on a laptop core (about 54 estimated on the
cloud machine). For the other lists no total was recorded.

## Inputs that are not included

A script that needs one of the following stops when it reaches it. The run outputs, the records and the documents are
available from the authors on request; the data are rebuilt from their sources.

- The cleaned data: `DATA.md` gives the sources and the cleaning scripts.
- The run outputs under `runs/`: they come from the job lists above.
- The three frozen records, `evidence/E17_frozen.json`, `evidence/E23_frozen.json` and `evidence/E31_frozen.json`
  (`README.md`, Frozen records). Some scripts that read one stop with the message `freeze record not distributed`
  (`code/paper_tables_v46.py`, `code/paper_tables_v3b.py`, `code/e25_report.py`, `code/e27_gaplikeness.py`,
  `code/fig_deploy_data.py`, `paper/figures/fig_states.py`, `paper/figures/fig_rq2.py`); the others stop with the
  system message for a missing file (`code/e17_conf_report.py`, `code/e23_conf_report.py`, `code/e20_report.py`,
  `code/paper_tables_v3.py build`, `code/paper_tables_width.py`, `code/e31_freeze.py`, `code/e31_report.py`,
  `code/e23_rw_vs_hcp.py`, and, after the run outputs or logs they read first, `code/e12_deficit_vs_distance.py`,
  `code/e28_report.py`, `code/e32_report.py`, `code/e34_distance_line.py` and `code/e35_report.py`), and
  `code/e17_alpha.py` and
  `code/e20_timeorder.py` run on and note it in their run records. With the records in place, the report scripts of
  the first two confirmations still compare the code files with the sha256 stored in the record, which most files
  published here no longer have (`README.md`, Frozen records): `code/e23_conf_report.py report` refuses to run, and
  `code/e17_conf_report.py report` lists the files as warnings.
- The reports (`evidence/*.md`) and the logs of the acceptance checks (`evidence/E25_acceptance_checks.txt`,
  `evidence/E26_acceptance_checks.txt`) that the scripts write beside their CSV files, the design notes under
  `plan/`, and the logs of three local job pools (`logs/pool_local_e25_krigvar.out`, `logs/pool_local_e32_dicp.out`,
  `logs/pool_local_e35.out`). `code/paper_tables_v3b.py`, `code/paper_tables_v46.py`, `code/e25_report.py`,
  `code/e32_report.py`, the report scripts of the first two confirmations and `code/paper_tables_width.py` (which
  compares its widths with the reports of the two confirmations) read some of them; `code/e29_report.py` quotes the
  reading written in a design note and checks the quotation against it, and `code/e31_freeze.py` records the sha256 of
  a design note. The acceptance step of `code/e35_report.py` reads its pool log, the list of recomputed jobs
  `plan/E35_repro_jobs.txt` and the log of their run, and runs the comparison script `code/e23_repro_check.py` on
  their outputs (`runs/_e35_repro_20261201`), which is not included either.
- The code of IGNNK and KITS, and the repositories of Sen and Saha and of the package scp (`README.md`, External
  code).
- The boundary files of the maps of Fig. 1 and Fig. 4, from the US Census Bureau and Natural Earth (`README.md`, Map
  boundaries).
