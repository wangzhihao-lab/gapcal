# Data

No raw or cleaned data are distributed with this repository. Each data set below can be downloaded from its source and
cleaned with the script named. The sha256 is that of our cleaned file; the cleaning scripts also write a provenance
file (`<name>.meta.json`) with the sha256 of every input.

The cleaned files go to `data/clean/` (development data), `data_e17/<year>/clean/` (first confirmation) and
`data_e23/<year>/clean/` (second confirmation). The split files in `splits/` refer to these paths.

## Air quality and solar networks

| Data set | Cleaned file | sha256 of the cleaned file |
|---|---|---|
| US EPA AQS hourly PM2.5, 2023 | `data/clean/aqs_pm25.npz` | `49cdf6f7a2f7674c587e426a9c39c27881b3b4cf33331ca4d83bcabdfd36d497` |
| US EPA AQS hourly PM2.5, 2024 | `data_e17/y2024/clean/aqs_pm25.npz` | `69c41647c569bf9ff0219ef6c34cea65d6c35bddbd067be62b9a4e6bc7432efc` |
| US EPA AQS hourly PM2.5, 2022 | `data_e17/y2022/clean/aqs_pm25.npz` | `f96736be6a5361c7df2c65d57c96451c4a68c92a6d678d2bb557e9024d51cfae` |
| UK AURN hourly PM2.5, 2023 | `data/clean/aurn_pm25.npz` | `cd78350fa08dc030a5dd53da03cfcb06544b12cd874bace5b17cb909a5ab7b9c` |
| UK AURN hourly PM2.5, 2024 | `data_e17/aurn2024/clean/aurn_pm25.npz` | `c7aacc6dfb663be2920d345373a8bfd428e1cee5de48b6f104ed2f556797bad5` |
| EEA hourly PM2.5 (E1a verified), 2024 | `data_e23/eea2024/clean/aqs_pm25.npz` | `4998037b721d451268790a6670077ceb1c7325522029f6c73c60861b99ec6553` |
| EEA hourly PM2.5 (E1a verified), 2025 | `data_e23/eea2025/clean/aqs_pm25.npz` | `7011ab17b8bbeb40f8ff19d73537d2f13e8a0abc162afc23f6816ae91ea67bd0` |
| NREL-AL solar power (simulated), 2006 | `data/clean/nrel_al.npz` | `ddacbadb76b687fabf59008196d10118c7963de378f21519b24abec94a88b202` |
| AQI-36 | `data/clean/aqi36.npz` | `299cd3f75a2af16d107eb299cf846205a8d903af38a69a1a7325804133567954` |
| AirQuality-437 | `data/clean/aqi437.npz` | `15e338be69c3328be7767c76673da32cd9dc2df27fc05571f60505ded52f7986` |

The EEA files keep the name `aqs_pm25.npz` because they use the same layout as the AQS files.

### US EPA AQS hourly PM2.5

- Source: the pre-generated files of the EPA Air Quality System,
  https://aqs.epa.gov/aqsweb/airdata/download_files.html: `hourly_88101_<year>.zip` (PM2.5 FRM/FEM, parameter
  88101) for 2023, 2024 and 2022, and the site table `aqs_sites.zip` from the same page. File format:
  https://aqs.epa.gov/aqsweb/airdata/FileFormats.html.
- Licence: the download page states no licence or terms of use. Its own wording is that the files are "intended for
  use by people who understand the EPA ambient air quality monitoring program and data".
- Download: no script; the files were fetched directly from the page above.
- Cleaning: `code/prepare_e6.py` (2023), `code/prepare_e17.py` (2024, 2022; the same rules with the year as a
  parameter).

### UK AURN hourly PM2.5

- Source: UK-AIR (Defra), pre-formatted site files
  `https://uk-air.defra.gov.uk/datastore/data_files/site_data/<site>_<year>.csv?v=1` and the site-information pages
  `https://uk-air.defra.gov.uk/networks/site-info?site_id=<site>` (coordinates, environment type, region).
- Licence: Open Government Licence v3.0. The UK-AIR data page states: "Information on uk-air.defra.gov.uk is published
  by Defra and the Devolved Administrations under the Open Government Licence (OGL)".
- Download: `code/fetch/fetch_aurn_siteinfo.py` (site pages), `code/fetch/fetch_aurn_2023.py` and
  `code/fetch/fetch_aurn_year.py` (site files of a year).
- Cleaning: `code/prepare_e6.py` (2023), `code/prepare_e17_aurn.py` (2024).

### EEA hourly PM2.5

- Source: European Environment Agency, Air Quality Download Service, E1a verified data, PM2.5, hourly, 2024 and 2025;
  the station metadata `https://ereporting.blob.core.windows.net/downloadservice/metadata.csv`; missing coordinates
  from the EEA station layer
  (`https://air.discomap.eea.europa.eu/arcgis/rest/services/AirQuality/AirQualityDownloadServiceEUMonitoringStations/MapServer/0`).
- Licence: CC BY 4.0, source: European Environment Agency.
- Download: `code/fetch/eea_e23/` (`dl.sh`, `dl2.sh`, `chain.sh`, `post.py`, request bodies `body_2024.json` and
  `body_2025.json`; see its `README.md`). These are the scripts as they were run, with their working directories
  replaced by placeholders.
- Cleaning: `code/prepare_e23_eea.py`.

### NREL-AL solar power

- Source: Zenodo record 4656144, "Solar Dataset (10 Minutes Observations)" (137 simulated photovoltaic plants in
  Alabama, 2006, derived from NREL's Solar Power Data for Integration Studies). The data are simulated, not measured.
  The Zenodo file has no coordinates; they are read from the NREL file names recorded in the IGNNK repository
  (commit 09fbcee, see `README.md`).
- Licence: the Zenodo record states "Creative Commons Attribution 4.0 International". Whether this covers the rights in
  NREL's original data, and under which terms NREL released them, was not verified.
- Download: no script; the zip file of the Zenodo record.
- Cleaning: `code/prepare_e6.py`.

### AQI-36 and AirQuality-437

- Source: Microsoft Urban Air (Beijing air quality), in the processed archive `air/air_quality.zip` of the Hugging Face
  data set `TorchSpatiotemporal/ProcessedDatasets`, revision v1.0.0.
- Licence: the Urban Air project page says the data are "released for research purposes"; a licence text was not
  found.
- Download: no script; the archive named above.
- Cleaning: `code/prepare_data.py` (AQI-36), `code/prepare_gate1.py` (AirQuality-437).

## Traffic networks (comparison only)

| Data set | Cleaned files | sha256 of the cleaned files |
|---|---|---|
| METR-LA | `data/clean/metr_la.npz`, `data/clean/metr_la_road.npz` | `bd814522a23fbd2ace3cb745aa28f118ce46d472276b909333965891d95b2b25`, `4eaa809bde26ccd3e22188fe82207be6798b382994362d4f7f2f1c65c23b7da9` |
| PEMS-BAY | `data/clean/pems_bay.npz`, `data/clean/pems_bay_road.npz` | `be56feaf9f5924f51ed10276b7ed9dc26e3f2f561333620aa2c0a709926b6b36`, `8098bfef24ba5b083f50b6bcb417720720dff5918ca9cd9e8d1ab60a874b64c6` |

- Source: `traffic/metr_la.zip` and `traffic/pems_bay.zip` of the Hugging Face data set
  `TorchSpatiotemporal/ProcessedDatasets`, revision v1.0.0.
- Licence: none found in our records; not verified.
- Download: no script; the archives named above.
- Cleaning: `code/prepare_data.py`.

The sha256 values above are those recorded in the provenance files of the cleaning scripts and in the metadata of the
split files (`splits/*/meta*.json`, field `files_sha256`), and, for the confirmation data, in the checksum lists
`splits/e17_conf_SHA256SUMS.txt`, `splits/e17_conf_aurn_SHA256SUMS.txt` and `splits/e23_eea_SHA256SUMS.txt`.
