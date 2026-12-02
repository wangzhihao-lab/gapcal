"""Clean the E6 datasets (plan/E6_data_candidates.md) into data/clean/<name>.npz in the layout of prepare_data.py.

Every output has values (T x N, float32), valid (T x N, bool), lat, lon (N, degrees), ids (N, str) and t_ns (T, int64
nanoseconds since 1970), plus dataset-specific extra arrays; nothing is pickled (np.load(..., allow_pickle=False)
reads it). A provenance file data/clean/<name>.meta.json records the inputs with their sha256, the rules and the
checks. Downloaded files are only read as data.

nrel_al - NREL "Solar Power Data for Integration Studies", Alabama 2006, in the Zenodo version 4656144 (CC BY 4.0;
Monash "Solar Dataset (10 Minutes Observations)": 137 simulated plants, 10-minute means of NREL's 5-minute output in
MW). The Zenodo file has no coordinates. They come from NREL's file names
(Actual_<lat>_<lon>_2006_<UPV|DPV>_<cap>MW_5_Min.csv) as recorded in the IGNNK repository (external/IGNNK/data/nrel,
commit 09fbcee; used locally, not redistributed):
  * nerl_file_infos.pkl is read only with pickletools.genops, a disassembler: nothing is constructed, imported or
    called. The 137 file-name strings are kept in row order.
  * Check 1: the haversine distances of the parsed coordinates (m, R = 6371 km, IGNNK's utils.haversine) equal the
    matrix in nrel_dist_mx_lonlat.mat within 1e-6 m, so the rows are in the same order.
  * Check 2: every Zenodo series equals, within 1e-9 MW, the means of consecutive 5-minute pairs of exactly one row
    of nerl_X.npy (read from its zip with allow_pickle=False). The map is a bijection and the second-best row is at
    least 1e-3 MW away. Each series then takes the coordinates of its row.
  values is the capacity factor, output / capacity (from the file name; the plants range 10-100 MW, so raw MW would
  put plant size into the spatial field); the MW series are kept as values_mw. Rows (10-minute steps) where the median
  plant output is 0 are night: valid is False on the whole row. The series have no missing values, so valid is True
  elsewhere (a zero at dawn or dusk counts). Extra arrays: values_mw, capacity_mw, pv_type, nrel_file.

aqs_pm25 - US EPA AQS pre-generated file hourly_88101_2023 (PM2.5 FRM/FEM mass, all FEM in 2023; no licence text on
the download page, see data/dl_aqs/DOWNLOAD.md). Rules:
  * drop method codes 236 and 238 (the original T640/T640X data), as the EPA data advisory of 2024-08-26
    (Data_Advisory_PM25_88101_Pregen_Files.pdf) recommends; their corrected versions 736/738 and 636/638 stay;
  * contiguous United States and DC only (state FIPS codes 01-56 without 02 Alaska and 15 Hawaii);
  * the time axis is GMT, 2023-01-01 00:00 to 2023-12-31 23:00 (8,760 hours), so all time zones are simultaneous;
    rows outside it are dropped;
  * values below -10 ug/m3 are dropped (small negatives are instrument noise and stay);
  * a site-hour is the mean of the site's remaining instruments (POC) in that hour; valid = at least one;
  * sites with valid readings in fewer than half of the hours are dropped;
  * coordinates are the site's entry in aqs_sites.csv (WGS84 and NAD83 differ by metres; the largest distance to the
    coordinates in the hourly rows is recorded).
  Extra arrays: n_poc (instruments used), location_setting (URBAN AND CENTER CITY / SUBURBAN / RURAL from
  aqs_sites.csv).

aurn_pm25 - UK DEFRA AURN, hourly PM2.5 of 2023 (Open Government Licence v3.0; attribution "© Crown 2026 copyright
Defra via uk-air.defra.gov.uk, licenced under the Open Government Licence (OGL)", https://uk-air.defra.gov.uk/data/).
One file per site, data/dl_aurn/site_data/<site>_2023.csv (UK-AIR's pre-formatted site files: four lines of notes, a
header "Date,time,<pollutant>,status,unit,...", GMT hour ending 01:00-24:00). Rules:
  * the column "PM<sub>2.5</sub> particulate matter (Hourly measured)"; a site without it has no PM2.5 in 2023;
  * hour ending h of day d is GMT hour index 24 d + h - 1 (the hour beginning, as the GMT hours of aqs_pm25);
  * empty cells are missing; values below -10 ug/m3 are dropped; the status (R ratified, P provisional) is counted;
  * sites with valid readings in fewer than half of the 8,760 hours are dropped;
  * coordinates, environment type and region from the site-information pages (data/dl_aurn/sites/aurn_siteinfo.csv).
  Extra arrays: env_type, region, unit (the unit text of the PM2.5 column, e.g. "ugm-3 (Ref.eq)", "ugm-3 (BAM)").

Run (from the project root; one process, BLAS 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I code/prepare_e6.py --data-dir data \
    --datasets nrel_al aqs_pm25 aurn_pm25
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import pickletools
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
IGNNK_NREL = ROOT / "external" / "IGNNK" / "data" / "nrel"
NREL_FILE = re.compile(r"^Actual_(-?\d+\.\d+)_(-?\d+\.\d+)_2006_(UPV|DPV)_(\d+)MW_5_Min\.csv$")
EARTH_RADIUS_M = 6371.0 * 1000.0
DIST_TOL_M = 1e-6
MATCH_TOL_MW = 1e-9
MATCH_MARGIN_MW = 1e-3
AQS_EXCLUDE_METHODS = ("236", "238")  # EPA data advisory 2024-08-26
AQS_OUTSIDE_CONUS = ("02", "15")  # Alaska, Hawaii (codes above 56 are territories, Mexico, Canada)
AQS_MIN_VALUE = -10.0
AQS_YEAR_START = np.datetime64("2023-01-01T00", "h")
AQS_HOURS = 8760
MIN_VALID_SHARE = 0.5
AURN_PM25 = "PM<sub>2.5</sub> particulate matter (Hourly measured)"
AURN_YEAR_START = np.datetime64("2023-01-01", "D")


@dataclass(frozen=True)
class TsfData:
    """A Monash .tsf file with equal-length series."""

    names: list[str]
    start: str
    frequency: str
    values: np.ndarray  # (series, steps)


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_tsf(path: Path) -> TsfData:
    """Read a Monash .tsf file whose series all start at the same time and have the same length.

    Args:
        path: The .tsf file.

    Returns:
        Names, the common start timestamp (as written), the frequency and the values (series x steps).

    Raises:
        ValueError: If the series differ in start or length, or a value is missing ("?").
    """
    names: list[str] = []
    starts: set[str] = set()
    rows: list[np.ndarray] = []
    frequency = ""
    in_data = False
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if line.lower().startswith("@frequency"):
                    frequency = line.split(maxsplit=1)[1]
                in_data = line.lower() == "@data"
                continue
            name, start, vals = line.split(":", 2)
            if "?" in vals:
                raise ValueError(f"{path}: missing values in {name}")
            names.append(name)
            starts.add(start)
            rows.append(np.array(vals.split(","), dtype=np.float64))
    if len(starts) != 1 or len({r.size for r in rows}) != 1:
        raise ValueError(f"{path}: series differ in start ({len(starts)}) or length")
    return TsfData(names=names, start=starts.pop(), frequency=frequency, values=np.vstack(rows))


def pickle_strings(path: Path) -> list[str]:
    """All string arguments of the opcodes of a pickle, in order, by disassembly only (nothing is executed).

    Args:
        path: The pickle file.

    Returns:
        The strings (unicode opcodes) in the order they occur.
    """
    return [arg for _op, arg, _pos in pickletools.genops(path.read_bytes()) if isinstance(arg, str)]


def npy_from_zip(path: Path) -> np.ndarray:
    """The single .npy member of a zip archive, read without pickles.

    Args:
        path: Zip archive with exactly one member.

    Returns:
        The array.

    Raises:
        ValueError: If the archive has more than one member or a member name is unsafe.
    """
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != 1 or names[0].startswith("/") or ".." in names[0] or not names[0].endswith(".npy"):
            raise ValueError(f"{path}: unexpected members {names}")
        return np.load(io.BytesIO(z.read(names[0])), allow_pickle=False)


def haversine_m(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distances in metres (IGNNK's utils.haversine, R = 6371 km).

    Args:
        lat: Latitudes in degrees.
        lon: Longitudes in degrees.

    Returns:
        Matrix (N, N) of distances in metres.
    """
    la, lo = np.radians(lat), np.radians(lon)
    dla = la[:, None] - la[None, :]
    dlo = lo[:, None] - lo[None, :]
    a = np.sin(dla / 2.0) ** 2 + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin(dlo / 2.0) ** 2
    return 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))) * EARTH_RADIUS_M


def match_rows(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every row of z the row of y with the smallest max-abs difference, that difference and the second smallest.

    Args:
        z: (n, T) series to place.
        y: (m, T) candidate series.

    Returns:
        (best index, best error, second-best error), each of length n.
    """
    best = np.empty(z.shape[0], dtype=int)
    err1 = np.empty(z.shape[0])
    err2 = np.empty(z.shape[0])
    for i in range(z.shape[0]):
        err = np.abs(y - z[i]).max(axis=1)
        order = np.argsort(err)
        best[i], err1[i], err2[i] = order[0], err[order[0]], err[order[1]]
    return best, err1, err2


def prepare_nrel_al(data_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """NREL-AL from the Zenodo .tsf with coordinates from NREL's file names (see the module docstring).

    Args:
        data_dir: The project's data directory.

    Returns:
        (arrays for the .npz, provenance for the .meta.json).

    Raises:
        ValueError: If a check of the module docstring fails.
    """
    tsf_path = data_dir / "raw_nrel" / "zenodo" / "solar_10_minutes_dataset.tsf"
    zip_path = data_dir / "dl_nrel" / "zenodo" / "solar_10_minutes_dataset.zip"
    tsf = read_tsf(tsf_path)
    if tsf.frequency != "10_minutes" or tsf.values.shape != (137, 365 * 144):
        raise ValueError(f"unexpected tsf: frequency {tsf.frequency}, shape {tsf.values.shape}")

    files = [s for s in pickle_strings(IGNNK_NREL / "nerl_file_infos.pkl") if NREL_FILE.match(s)]
    if len(files) != 137 or len(set(files)) != 137:
        raise ValueError(f"expected 137 distinct NREL file names, found {len(files)} ({len(set(files))} distinct)")
    parsed = [NREL_FILE.match(f) for f in files]
    lat_r = np.array([float(m.group(1)) for m in parsed])
    lon_r = np.array([float(m.group(2)) for m in parsed])
    pv_r = np.array([m.group(3) for m in parsed])
    cap_r = np.array([int(m.group(4)) for m in parsed])

    dist = scipy.io.loadmat(IGNNK_NREL / "nrel_dist_mx_lonlat.mat")["nrel_dist_mx_lonlat"]
    dist_err = float(np.abs(haversine_m(lat_r, lon_r) - dist).max())
    if dist_err > DIST_TOL_M:
        raise ValueError(f"check 1 failed: max |haversine - IGNNK distance| = {dist_err} m")

    x5 = npy_from_zip(IGNNK_NREL / "nerl_X.zip")
    if x5.shape != (137, 365 * 288):
        raise ValueError(f"unexpected nerl_X shape {x5.shape}")
    y10 = 0.5 * (x5[:, 0::2] + x5[:, 1::2])
    row, err1, err2 = match_rows(tsf.values, y10)
    if err1.max() > MATCH_TOL_MW or np.unique(row).size != row.size or err2.min() < MATCH_MARGIN_MW:
        raise ValueError(f"check 2 failed: max err {err1.max()}, bijective {np.unique(row).size == row.size}, "
                         f"min margin {err2.min()}")

    values_mw = tsf.values.T  # (steps, plants), plants in Zenodo order T1..T137
    cap = cap_r[row].astype(np.float64)
    peak_ratio = values_mw.max(axis=0) / cap
    if peak_ratio.max() > 1.05:
        raise ValueError(f"output above 1.05 x capacity at plant {tsf.names[int(peak_ratio.argmax())]}")
    values = values_mw / cap[None, :]
    day = np.median(values_mw, axis=1) > 0.0
    valid = np.repeat(day[:, None], values.shape[1], axis=1)
    start = np.datetime64(tsf.start[:10] + "T" + tsf.start[11:].replace("-", ":"), "ns")
    t_ns = (start + np.arange(values.shape[0]) * np.timedelta64(600, "s")).astype("datetime64[ns]").astype(np.int64)
    lat, lon = lat_r[row], lon_r[row]
    _, n_at = np.unique(np.stack([lat, lon], axis=1), axis=0, return_counts=True)
    arrays = {
        "values": values.astype(np.float32), "valid": valid, "lat": lat, "lon": lon,
        "ids": np.array(tsf.names), "t_ns": t_ns, "values_mw": values_mw.astype(np.float32),
        "capacity_mw": cap_r[row], "pv_type": pv_r[row],
        "nrel_file": np.array(files)[row],
    }
    meta = {
        "dataset": "nrel_al",
        "sources": {
            "values": {"what": "Zenodo 4656144, Solar Dataset (10 Minutes Observations), CC BY 4.0",
                       "zip": str(zip_path.relative_to(ROOT)), "zip_sha256": sha256(zip_path),
                       "tsf": str(tsf_path.relative_to(ROOT)), "tsf_sha256": sha256(tsf_path),
                       "start_as_written": tsf.start},
            "coordinates": {"what": "NREL file names recorded in IGNNK (commit 09fbcee), read by disassembly",
                            **{f: sha256(IGNNK_NREL / f) for f in
                               ("nerl_file_infos.pkl", "nrel_dist_mx_lonlat.mat", "nerl_X.zip")}},
        },
        "checks": {"max_abs_distance_error_m": dist_err, "max_match_error_mw": float(err1.max()),
                   "min_second_best_mw": float(err2.min()), "bijective": True},
        "rules": {"night": "row with median plant output 0 -> valid False on the whole row",
                  "values": "capacity factor = MW / capacity from the NREL file name (values_mw keeps MW)",
                  "step": "10 minutes"},
        "counts": {"steps": int(values.shape[0]), "plants": int(values.shape[1]), "day_steps": int(day.sum()),
                   "plants_sharing_a_location": int(n_at[n_at > 1].sum()), "zero_share_day":
                   float((values[day] == 0.0).mean()), "upv": int((pv_r[row] == "UPV").sum()),
                   "dpv": int((pv_r[row] == "DPV").sum()), "peak_over_capacity_max": float(peak_ratio.max()),
                   "peak_over_capacity_min": float(peak_ratio.min())},
        "zenodo_to_ignnk_row": row.tolist(),
    }
    return arrays, meta


def prepare_aqs_pm25(data_dir: Path, chunk_rows: int = 1_000_000) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """US EPA AQS hourly PM2.5 2023, contiguous US, GMT hours (rules in the module docstring).

    Args:
        data_dir: The project's data directory.
        chunk_rows: Rows of the hourly CSV read at a time.

    Returns:
        (arrays for the .npz, provenance for the .meta.json).

    Raises:
        ValueError: If a kept site has no entry in aqs_sites.csv.
    """
    csv_path = data_dir / "raw_aqs" / "hourly_88101_2023.csv"
    sites_path = data_dir / "raw_aqs" / "aqs_sites.csv"
    zip_paths = [data_dir / "dl_aqs" / f for f in ("hourly_88101_2023.zip", "aqs_sites.zip")]
    cols = {"State Code": str, "County Code": str, "Site Num": str, "POC": str, "Latitude": np.float64,
            "Longitude": np.float64, "Date GMT": str, "Time GMT": str, "Sample Measurement": np.float64,
            "Method Code": str}
    site_index: dict[str, int] = {}
    row_coords: dict[str, tuple[float, float]] = {}
    max_sites = 4000
    sums = np.zeros(max_sites * AQS_HOURS)
    counts = np.zeros(max_sites * AQS_HOURS, dtype=np.int64)
    pocs: dict[str, set[str]] = {}
    n = {"rows": 0, "method_236_238": 0, "outside_conus": 0, "below_min": 0, "outside_year": 0, "kept_rows": 0}
    day0 = AQS_YEAR_START.astype("datetime64[D]")
    for chunk in pd.read_csv(csv_path, usecols=list(cols), dtype=cols, chunksize=chunk_rows):
        n["rows"] += len(chunk)
        bad_method = chunk["Method Code"].isin(AQS_EXCLUDE_METHODS).to_numpy()
        state = pd.to_numeric(chunk["State Code"], errors="coerce").to_numpy()
        outside = ~((state >= 1) & (state <= 56)) | chunk["State Code"].isin(AQS_OUTSIDE_CONUS).to_numpy()
        low = (chunk["Sample Measurement"] < AQS_MIN_VALUE).to_numpy()
        n["method_236_238"] += int(bad_method.sum())
        n["outside_conus"] += int((outside & ~bad_method).sum())
        n["below_min"] += int((low & ~bad_method & ~outside).sum())
        c = chunk.loc[~(bad_method | outside | low)]
        days = c["Date GMT"].to_numpy().astype("datetime64[D]")
        hour = ((days - day0).astype(np.int64) * 24 + c["Time GMT"].str.slice(0, 2).astype(np.int64).to_numpy())
        in_year = (hour >= 0) & (hour < AQS_HOURS)
        n["outside_year"] += int((~in_year).sum())
        c, hour = c.loc[in_year], hour[in_year]
        sid = (c["State Code"] + "-" + c["County Code"] + "-" + c["Site Num"]).to_numpy()
        first = pd.DataFrame({"sid": sid, "lat": c["Latitude"].to_numpy(), "lon": c["Longitude"].to_numpy(),
                              "poc": c["POC"].to_numpy()})
        for s_id, g in first.groupby("sid", sort=False):
            if s_id not in site_index:
                site_index[s_id] = len(site_index)
                row_coords[s_id] = (float(g["lat"].iloc[0]), float(g["lon"].iloc[0]))
                pocs[s_id] = set()
            pocs[s_id].update(g["poc"].tolist())
        if len(site_index) > max_sites:
            raise ValueError(f"more than {max_sites} sites")
        flat = pd.Series(sid).map(site_index).to_numpy(dtype=np.int64) * AQS_HOURS + hour
        sums += np.bincount(flat, weights=c["Sample Measurement"].to_numpy(), minlength=sums.size)
        counts += np.bincount(flat, minlength=counts.size)
        n["kept_rows"] += int(flat.size)
    n_sites = len(site_index)
    sums = sums[: n_sites * AQS_HOURS].reshape(n_sites, AQS_HOURS)
    counts = counts[: n_sites * AQS_HOURS].reshape(n_sites, AQS_HOURS)
    ids_all = np.array(sorted(site_index, key=site_index.get))
    share = (counts > 0).mean(axis=1)
    keep = share >= MIN_VALID_SHARE
    order = np.argsort(ids_all[keep])  # sites sorted by id
    ids = ids_all[keep][order]
    rows = np.flatnonzero(keep)[order]
    valid = (counts[rows] > 0).T
    values = np.where(valid, sums[rows].T / np.maximum(counts[rows].T, 1), np.nan)

    meta_cols = {"State Code": str, "County Code": str, "Site Number": str, "Latitude": np.float64,
                 "Longitude": np.float64, "Location Setting": str}
    sites = pd.read_csv(sites_path, usecols=list(meta_cols), dtype=meta_cols)
    sites.index = sites["State Code"] + "-" + sites["County Code"] + "-" + sites["Site Number"]
    missing = [i for i in ids if i not in sites.index]
    if missing:
        raise ValueError(f"{len(missing)} kept sites missing from aqs_sites.csv, e.g. {missing[:3]}")
    lat = sites.loc[ids, "Latitude"].to_numpy(dtype=np.float64)
    lon = sites.loc[ids, "Longitude"].to_numpy(dtype=np.float64)
    rc = np.array([row_coords[i] for i in ids])
    dev_km = np.diag(haversine_m(np.concatenate([lat, rc[:, 0]]), np.concatenate([lon, rc[:, 1]]))[: ids.size,
                                                                                                    ids.size:]) / 1e3
    _, n_at = np.unique(np.round(np.stack([lat, lon], axis=1), 6), axis=0, return_counts=True)
    t_ns = (AQS_YEAR_START + np.arange(AQS_HOURS) * np.timedelta64(1, "h")).astype("datetime64[ns]").astype(np.int64)
    arrays = {
        "values": np.nan_to_num(values, nan=0.0).astype(np.float32), "valid": valid, "lat": lat, "lon": lon,
        "ids": ids, "t_ns": t_ns, "n_poc": np.array([len(pocs[i]) for i in ids]),
        "location_setting": sites.loc[ids, "Location Setting"].fillna("").to_numpy().astype(str),
    }
    meta = {
        "dataset": "aqs_pm25",
        "sources": {"what": "US EPA AQS pre-generated hourly_88101_2023 and aqs_sites (no licence text on the page)",
                    **{str(p.relative_to(ROOT)): sha256(p) for p in zip_paths},
                    str(csv_path.relative_to(ROOT)): sha256(csv_path),
                    str(sites_path.relative_to(ROOT)): sha256(sites_path)},
        "rules": {"exclude_method_codes": list(AQS_EXCLUDE_METHODS), "region": "contiguous US + DC (FIPS 01-56 "
                  "without 02, 15)", "time": "GMT hours of 2023", "min_value": AQS_MIN_VALUE,
                  "site_hour": "mean over the site's instruments (POC)", "min_valid_share": MIN_VALID_SHARE,
                  "coordinates": "aqs_sites.csv", "units": "ug/m3 (LC)"},
        "counts": {**n, "sites_before_share_filter": int(n_sites), "sites": int(ids.size),
                   "valid_share": float(valid.mean()), "max_coordinate_deviation_km": float(dev_km.max()),
                   "sites_sharing_a_location": int(n_at[n_at > 1].sum()),
                   "site_hours_with_several_poc": int((counts[rows] > 1).sum())},
    }
    return arrays, meta


def read_aurn_site(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int], str] | None:
    """PM2.5 of one UK-AIR pre-formatted site file of 2023 on the GMT hours of the year.

    Args:
        path: data/dl_aurn/site_data/<site>_2023.csv.

    Returns:
        (values (8760,), valid (8760,), status counts of the valid cells, unit text) or None without a PM2.5 column.

    Raises:
        ValueError: If the header row is missing or a date lies outside 2023.
    """
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))
    head = next((i for i, r in enumerate(rows) if len(r) > 1 and r[0] == "Date" and r[1] == "time"), None)
    if head is None:
        raise ValueError(f"{path}: no Date,time header")
    if AURN_PM25 not in rows[head]:
        return None
    c = rows[head].index(AURN_PM25)
    values = np.zeros(AQS_HOURS)
    valid = np.zeros(AQS_HOURS, dtype=bool)
    status: dict[str, int] = {}
    units: dict[str, int] = {}
    for r in rows[head + 1:]:
        if len(r) <= c + 2 or not r[0].strip() or not r[c].strip():
            continue
        day = np.datetime64(f"{r[0][6:10]}-{r[0][3:5]}-{r[0][0:2]}", "D")
        hour = int((day - AURN_YEAR_START).astype(np.int64)) * 24 + int(r[1][:2]) - 1
        if not 0 <= hour < AQS_HOURS:
            raise ValueError(f"{path}: hour {r[0]} {r[1]} outside 2023")
        v = float(r[c])
        if v < AQS_MIN_VALUE:
            continue
        values[hour], valid[hour] = v, True
        status[r[c + 1]] = status.get(r[c + 1], 0) + 1
        units[r[c + 2]] = units.get(r[c + 2], 0) + 1
    unit = max(units, key=units.get) if units else ""
    return values, valid, status, unit


def prepare_aurn_pm25(data_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """UK AURN hourly PM2.5 2023 (rules in the module docstring).

    Args:
        data_dir: The project's data directory.

    Returns:
        (arrays for the .npz, provenance for the .meta.json).

    Raises:
        ValueError: If a kept site has no coordinates.
    """
    site_dir = data_dir / "dl_aurn" / "site_data"
    info_path = data_dir / "dl_aurn" / "sites" / "aurn_siteinfo.csv"
    info = {r["site_id"]: r for r in csv.DictReader(info_path.open(newline=""))}
    files = sorted(site_dir.glob("*_2023.csv"))
    kept: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    no_pm25, too_short = [], []
    status_all: dict[str, int] = {}
    for path in files:
        sid = path.name[: -len("_2023.csv")]
        got = read_aurn_site(path)
        if got is None:
            no_pm25.append(sid)
            continue
        vals, ok, status, unit = got
        if ok.mean() < MIN_VALID_SHARE:
            too_short.append(sid)
            continue
        for k, v in status.items():
            status_all[k] = status_all.get(k, 0) + v
        kept.append((sid, vals, ok, unit))
    ids = np.array([k[0] for k in kept])
    missing = [i for i in ids if not (info.get(i, {}).get("latitude") and info.get(i, {}).get("longitude"))]
    if missing:
        raise ValueError(f"no coordinates for {missing}")
    lat = np.array([float(info[i]["latitude"]) for i in ids])
    lon = np.array([float(info[i]["longitude"]) for i in ids])
    values = np.stack([k[1] for k in kept], axis=1)
    valid = np.stack([k[2] for k in kept], axis=1)
    _, n_at = np.unique(np.round(np.stack([lat, lon], axis=1), 6), axis=0, return_counts=True)
    t_ns = (AQS_YEAR_START + np.arange(AQS_HOURS) * np.timedelta64(1, "h")).astype("datetime64[ns]").astype(np.int64)
    arrays = {
        "values": values.astype(np.float32), "valid": valid, "lat": lat, "lon": lon, "ids": ids, "t_ns": t_ns,
        "env_type": np.array([info[i]["env_type"] for i in ids]), "region": np.array([info[i]["region"] for i in ids]),
        "unit": np.array([k[3] for k in kept]),
    }
    meta = {
        "dataset": "aurn_pm25",
        "sources": {"what": "UK-AIR pre-formatted site files of 2023 (OGL v3.0) and site-information pages",
                    "site_files_sha256": {p.name: sha256(p) for p in files}, str(info_path.relative_to(ROOT)):
                    sha256(info_path)},
        "rules": {"column": AURN_PM25, "time": "GMT hour beginning (file: hour ending)", "min_value": AQS_MIN_VALUE,
                  "min_valid_share": MIN_VALID_SHARE, "coordinates": "site-information pages",
                  "attribution": "© Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the Open "
                                 "Government Licence (OGL)"},
        "counts": {"site_files": len(files), "without_pm25": len(no_pm25), "below_valid_share": len(too_short),
                   "sites": int(ids.size), "valid_share": float(valid.mean()), "status_of_valid_cells": status_all,
                   "sites_sharing_a_location": int(n_at[n_at > 1].sum()),
                   "env_type": {e: int((arrays["env_type"] == e).sum()) for e in sorted(set(arrays["env_type"]))},
                   "unit": {u: int((arrays["unit"] == u).sum()) for u in sorted(set(arrays["unit"]))}},
        "dropped": {"without_pm25": no_pm25, "below_valid_share": too_short},
    }
    return arrays, meta


PREPARERS = {"nrel_al": prepare_nrel_al, "aqs_pm25": prepare_aqs_pm25, "aurn_pm25": prepare_aurn_pm25}


def main() -> None:
    """Prepare the requested datasets and write data/clean/<name>.npz and <name>.meta.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--datasets", nargs="+", default=list(PREPARERS), choices=list(PREPARERS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data_dir = args.data_dir.resolve()
    out_dir = data_dir / "clean"
    for name in args.datasets:
        arrays, meta = PREPARERS[name](data_dir)
        out = out_dir / f"{name}.npz"
        np.savez_compressed(out, **arrays)
        meta["output_sha256"] = sha256(out)
        (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        v, ok = arrays["values"], arrays["valid"]
        logger.info("%s: %d steps x %d sensors, valid share %.3f, sha256 %s -> %s", name, v.shape[0], v.shape[1],
                    ok.mean(), meta["output_sha256"][:12], out)


if __name__ == "__main__":
    main()
