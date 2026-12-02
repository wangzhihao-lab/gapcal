# EEA download scripts

The scripts that downloaded the EEA data (see `DATA.md`), as they were run. `S` in the scripts is their working
directory and `D` the download directory.

- `body_2024.json`, `body_2025.json`: request bodies of the two POST calls to the EEA download service, one per
  year; each call returned the URL of a zip archive, which was saved as `resp_<year>.txt` in the working directory.
- `dl.sh`: downloads the two archives, the station metadata (`metadata.csv`) and the pages of the station layer, with
  size limits.
- `dl2.sh`: downloads `metadata.csv` again from byte 0 (the server had cut the first transfer and does not resume)
  and the four pages of the station layer, then runs `post.py`.
- `chain.sh`: waits for `dl.sh` and runs `post.py`.
- `post.py`: sizes, sha256, archive listing and extraction with path checks, header of `metadata.csv`, counts of the
  station layer; it writes a summary (`DOWNLOAD.md`) and opens no parquet file.
