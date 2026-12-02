"""Clean US EPA AQS hourly PM2.5 of other years (E17 confirmation data) with the rules of aqs_pm25 (2023).

The rules are those of prepare_e6.prepare_aqs_pm25 and data/clean/aqs_pm25.meta.json, one for one; only the year is a
parameter (8,784 GMT hours in a leap year):
  * drop method codes 236 and 238 (EPA data advisory 2024-08-26);
  * contiguous United States and DC only (state FIPS codes 01-56 without 02 Alaska and 15 Hawaii);
  * the time axis is the GMT hours of the year; rows outside it are dropped;
  * values below -10 ug/m3 are dropped;
  * a site-hour is the mean of the site's remaining instruments (POC) in that hour; valid = at least one;
  * sites with valid readings in fewer than half of the hours are dropped;
  * coordinates and location setting from aqs_sites.csv (the 2023 copy in data/raw_aqs, not downloaded again).
The constants and helpers (method codes, region, minimum value, share, sha256, haversine) are imported from
prepare_e6, so they cannot drift apart. code/tests/test_prepare_e17.py runs this code on the 2023 file and checks that
every array equals data/clean/aqs_pm25.npz.

Inputs: data/raw_aqs_e17/hourly_88101_<year>.csv (unzipped from data/dl_aqs_e17/hourly_88101_<year>.zip).
Outputs: data/clean_e17/aqs_pm25_<year>.npz and .meta.json; with --readme, data/clean_e17/README.md (metadata only:
site counts, valid share, sites per state, overlap with the 2023 site set, nearest-site distance; no prediction,
calibration or coverage is computed: these years are held out for the confirmatory test).

Run (from the project root; one process, BLAS 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I code/prepare_e17.py --data-dir data \
    --years 2024 2022 --readme
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from prepare_e6 import (
    AQS_EXCLUDE_METHODS,
    AQS_MIN_VALUE,
    AQS_OUTSIDE_CONUS,
    MIN_VALID_SHARE,
    haversine_m,
    sha256,
)

logger = logging.getLogger(__name__)

ROOT = CODE_DIR.parent
MAX_SITES = 4000
CSV_COLS = {"State Code": str, "County Code": str, "Site Num": str, "POC": str, "Latitude": np.float64,
            "Longitude": np.float64, "Date GMT": str, "Time GMT": str, "Sample Measurement": np.float64,
            "Method Code": str}
SITE_COLS = {"State Code": str, "County Code": str, "Site Number": str, "Latitude": np.float64,
             "Longitude": np.float64, "Location Setting": str, "State Name": str}


def year_hours(year: int) -> tuple[np.datetime64, int]:
    """First GMT hour of the year and the number of hours in it (8,784 in a leap year)."""
    start = np.datetime64(f"{year}-01-01T00", "h")
    end = np.datetime64(f"{year + 1}-01-01T00", "h")
    return start, int((end - start).astype(np.int64))


def _rel(path: Path) -> str:
    """Path relative to the project root when inside it, else the absolute path."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def prepare_aqs_year(
    csv_path: Path, sites_path: Path, year: int, source_paths: list[Path] | None = None, chunk_rows: int = 1_000_000
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """US EPA AQS hourly PM2.5 of one year, contiguous US, GMT hours (rules in the module docstring).

    Args:
        csv_path: The unzipped hourly_88101_<year>.csv.
        sites_path: aqs_sites.csv.
        year: Calendar year of the GMT time axis.
        source_paths: Further input files (the zips) whose sha256 is recorded, before the two CSVs.
        chunk_rows: Rows of the hourly CSV read at a time.

    Returns:
        (arrays for the .npz, provenance for the .meta.json), in the layout of data/clean/aqs_pm25.*.

    Raises:
        ValueError: If there are more than MAX_SITES sites or a kept site has no entry in aqs_sites.csv.
    """
    start, n_hours = year_hours(year)
    site_index: dict[str, int] = {}
    row_coords: dict[str, tuple[float, float]] = {}
    sums = np.zeros(MAX_SITES * n_hours)
    counts = np.zeros(MAX_SITES * n_hours, dtype=np.int64)
    pocs: dict[str, set[str]] = {}
    method_rows: dict[str, int] = {}
    n = {"rows": 0, "method_236_238": 0, "outside_conus": 0, "below_min": 0, "outside_year": 0, "kept_rows": 0}
    day0 = start.astype("datetime64[D]")
    for chunk in pd.read_csv(csv_path, usecols=list(CSV_COLS), dtype=CSV_COLS, chunksize=chunk_rows):
        n["rows"] += len(chunk)
        for code, k in chunk["Method Code"].value_counts().items():
            method_rows[str(code)] = method_rows.get(str(code), 0) + int(k)
        bad_method = chunk["Method Code"].isin(AQS_EXCLUDE_METHODS).to_numpy()
        state = pd.to_numeric(chunk["State Code"], errors="coerce").to_numpy()
        outside = ~((state >= 1) & (state <= 56)) | chunk["State Code"].isin(AQS_OUTSIDE_CONUS).to_numpy()
        low = (chunk["Sample Measurement"] < AQS_MIN_VALUE).to_numpy()
        n["method_236_238"] += int(bad_method.sum())
        n["outside_conus"] += int((outside & ~bad_method).sum())
        n["below_min"] += int((low & ~bad_method & ~outside).sum())
        c = chunk.loc[~(bad_method | outside | low)]
        days = c["Date GMT"].to_numpy().astype("datetime64[D]")
        hour = (days - day0).astype(np.int64) * 24 + c["Time GMT"].str.slice(0, 2).astype(np.int64).to_numpy()
        in_year = (hour >= 0) & (hour < n_hours)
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
        if len(site_index) > MAX_SITES:
            raise ValueError(f"more than {MAX_SITES} sites")
        flat = pd.Series(sid).map(site_index).to_numpy(dtype=np.int64) * n_hours + hour
        sums += np.bincount(flat, weights=c["Sample Measurement"].to_numpy(), minlength=sums.size)
        counts += np.bincount(flat, minlength=counts.size)
        n["kept_rows"] += int(flat.size)
    n_sites = len(site_index)
    sums = sums[: n_sites * n_hours].reshape(n_sites, n_hours)
    counts = counts[: n_sites * n_hours].reshape(n_sites, n_hours)
    ids_all = np.array(sorted(site_index, key=site_index.get))
    share = (counts > 0).mean(axis=1)
    keep = share >= MIN_VALID_SHARE
    order = np.argsort(ids_all[keep])  # sites sorted by id
    ids = ids_all[keep][order]
    rows = np.flatnonzero(keep)[order]
    valid = (counts[rows] > 0).T
    values = np.where(valid, sums[rows].T / np.maximum(counts[rows].T, 1), np.nan)

    sites = read_sites(sites_path)
    missing = [i for i in ids if i not in sites.index]
    if missing:
        raise ValueError(f"{len(missing)} kept sites missing from aqs_sites.csv, e.g. {missing[:3]}")
    lat = sites.loc[ids, "Latitude"].to_numpy(dtype=np.float64)
    lon = sites.loc[ids, "Longitude"].to_numpy(dtype=np.float64)
    rc = np.array([row_coords[i] for i in ids])
    dev_km = np.diag(haversine_m(np.concatenate([lat, rc[:, 0]]), np.concatenate([lon, rc[:, 1]]))[: ids.size,
                                                                                                    ids.size:]) / 1e3
    _, n_at = np.unique(np.round(np.stack([lat, lon], axis=1), 6), axis=0, return_counts=True)
    t_ns = (start + np.arange(n_hours) * np.timedelta64(1, "h")).astype("datetime64[ns]").astype(np.int64)
    arrays = {
        "values": np.nan_to_num(values, nan=0.0).astype(np.float32), "valid": valid, "lat": lat, "lon": lon,
        "ids": ids, "t_ns": t_ns, "n_poc": np.array([len(pocs[i]) for i in ids]),
        "location_setting": sites.loc[ids, "Location Setting"].fillna("").to_numpy().astype(str),
    }
    inputs = [*(source_paths or []), csv_path, sites_path]
    meta = {
        "dataset": f"aqs_pm25_{year}",
        "sources": {"what": f"US EPA AQS pre-generated hourly_88101_{year} and aqs_sites (no licence text on the "
                            "page)",
                    **{_rel(p): sha256(p) for p in inputs}},
        "rules": {"exclude_method_codes": list(AQS_EXCLUDE_METHODS), "region": "contiguous US + DC (FIPS 01-56 "
                  "without 02, 15)", "time": f"GMT hours of {year}", "min_value": AQS_MIN_VALUE,
                  "site_hour": "mean over the site's instruments (POC)", "min_valid_share": MIN_VALID_SHARE,
                  "coordinates": "aqs_sites.csv", "units": "ug/m3 (LC)"},
        "counts": {**n, "sites_before_share_filter": int(n_sites), "sites": int(ids.size),
                   "valid_share": float(valid.mean()), "max_coordinate_deviation_km": float(dev_km.max()),
                   "sites_sharing_a_location": int(n_at[n_at > 1].sum()),
                   "site_hours_with_several_poc": int((counts[rows] > 1).sum()),
                   "method_code_rows": dict(sorted(method_rows.items()))},
    }
    return arrays, meta


def read_sites(sites_path: Path) -> pd.DataFrame:
    """aqs_sites.csv indexed by the site id State-County-Site."""
    sites = pd.read_csv(sites_path, usecols=list(SITE_COLS), dtype=SITE_COLS)
    sites.index = sites["State Code"] + "-" + sites["County Code"] + "-" + sites["Site Number"]
    return sites


def unzip_single(zip_path: Path, out_dir: Path) -> Path:
    """Extract the one CSV of a downloaded zip after checking its member name.

    Args:
        zip_path: The downloaded zip.
        out_dir: Directory to extract into.

    Returns:
        The extracted file.

    Raises:
        ValueError: If the zip does not hold exactly one plain file name ending in .csv.
    """
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if len(names) != 1 or "/" in names[0] or "\\" in names[0] or ".." in names[0] or not names[0].endswith(".csv"):
            raise ValueError(f"{zip_path}: unexpected members {names}")
        out = out_dir / names[0]
        if not out.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
            z.extract(names[0], out_dir)
    return out


def nearest_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Distance (km) from every site to the nearest other site."""
    d = haversine_m(lat, lon) / 1e3
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def summary(npz_path: Path, sites: pd.DataFrame, ref_ids: np.ndarray) -> dict[str, object]:
    """Metadata of one cleaned year (no values are used beyond the valid mask).

    Args:
        npz_path: A cleaned .npz.
        sites: aqs_sites.csv from read_sites (for state names).
        ref_ids: Site ids of the 2023 set.

    Returns:
        Site count, valid share, sites per state, overlap with ref_ids, median nearest-site distance.
    """
    with np.load(npz_path, allow_pickle=False) as z:
        ids, valid, lat, lon = z["ids"], z["valid"], z["lat"], z["lon"]
    states = pd.Series(sites.loc[ids, "State Name"].to_numpy()).value_counts()
    states = states.sort_index().sort_values(ascending=False, kind="stable")
    return {"sites": int(ids.size), "hours": int(valid.shape[0]), "valid_share": float(valid.mean()),
            "per_state": {str(k): int(v) for k, v in states.items()}, "states": int(states.size),
            "states_ge5": int((states >= 5).sum()), "shared_with_2023": int(np.isin(ids, ref_ids).sum()),
            "nn_median_km": float(np.median(nearest_km(lat, lon))), "ids": ids}


def write_readme(out_dir: Path, years: list[int], data_dir: Path) -> None:
    """Write out_dir/README.md with the metadata of each cleaned year and of the 2023 set for reference."""
    sites = read_sites(data_dir / "raw_aqs" / "aqs_sites.csv")
    ref = data_dir / "clean" / "aqs_pm25.npz"
    with np.load(ref, allow_pickle=False) as z:
        ref_ids = z["ids"]
    paths = {y: out_dir / f"aqs_pm25_{y}.npz" for y in years}
    paths[2023] = ref
    cols = sorted(paths)
    s = {y: summary(paths[y], sites, ref_ids) for y in cols}
    lines = [
        "# E17 confirmation data: AQS hourly PM2.5 of other years (metadata only)",
        "",
        ("Produced by `code/prepare_e17.py` with the rules of the 2023 set (`data/clean/aqs_pm25.meta.json`), one "
         "for one; counts of each cleaning step are in `aqs_pm25_<year>.meta.json`. 2023 is shown for reference."),
        "",
        ("Only metadata are reported here. No prediction, calibration or coverage has been computed on 2024 or "
         "2022: these years are held out for the confirmatory test and must not be used to try methods before the "
         "method is final."),
        "",
        "| | " + " | ".join(str(y) for y in cols) + " |",
        "|---|" + "---|" * len(cols),
        "| sites | " + " | ".join(f"{s[y]['sites']:,}" for y in cols) + " |",
        "| GMT hours | " + " | ".join(f"{s[y]['hours']:,}" for y in cols) + " |",
        "| valid share | " + " | ".join(f"{s[y]['valid_share']:.4f}" for y in cols) + " |",
        "| states (incl. DC) with a site | " + " | ".join(str(s[y]["states"]) for y in cols) + " |",
        "| states with >= 5 sites | " + " | ".join(str(s[y]["states_ge5"]) for y in cols) + " |",
        "| site ids also in 2023 | " + " | ".join(f"{s[y]['shared_with_2023']:,}" for y in cols) + " |",
        "| median distance to nearest other site (km) | "
        + " | ".join(f"{s[y]['nn_median_km']:.2f}" for y in cols) + " |",
        "",
    ]
    others = [y for y in cols if y != 2023]
    for a_i, a in enumerate(others):
        for b in others[a_i + 1:]:
            both = int(np.isin(s[a]["ids"], s[b]["ids"]).sum())
            all3 = int(np.isin(s[a]["ids"], np.intersect1d(s[b]["ids"], ref_ids)).sum())
            lines.append(f"Site ids in both {a} and {b}: {both:,}; in all of {a}, {b} and 2023: {all3:,}.")
    lines += ["", "## Sites per state", "",
              "| state | " + " | ".join(str(y) for y in cols) + " |", "|---|" + "---|" * len(cols)]
    names = sorted(set().union(*(s[y]["per_state"] for y in cols)),
                   key=lambda k: (-s[cols[-1]]["per_state"].get(k, 0), k))
    for k in names:
        lines.append(f"| {k} | " + " | ".join(str(s[y]["per_state"].get(k, 0)) for y in cols) + " |")
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines))


def main() -> None:
    """Unzip, clean and write data/clean_e17/aqs_pm25_<year>.npz and .meta.json for the requested years."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--years", nargs="*", type=int, default=[2024, 2022])
    parser.add_argument("--readme", action="store_true", help="write data/clean_e17/README.md afterwards")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data_dir = args.data_dir.resolve()
    out_dir = data_dir / "clean_e17"
    out_dir.mkdir(parents=True, exist_ok=True)
    sites_zip = data_dir / "dl_aqs" / "aqs_sites.zip"
    sites_csv = data_dir / "raw_aqs" / "aqs_sites.csv"
    for year in args.years:
        zip_path = data_dir / "dl_aqs_e17" / f"hourly_88101_{year}.zip"
        csv_path = unzip_single(zip_path, data_dir / "raw_aqs_e17")
        arrays, meta = prepare_aqs_year(csv_path, sites_csv, year, source_paths=[zip_path, sites_zip])
        out = out_dir / f"aqs_pm25_{year}.npz"
        np.savez_compressed(out, **arrays)
        meta["output_sha256"] = sha256(out)
        (out_dir / f"aqs_pm25_{year}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        v, ok = arrays["values"], arrays["valid"]
        logger.info("aqs_pm25_%d: %d steps x %d sensors, valid share %.3f, sha256 %s -> %s", year, v.shape[0],
                    v.shape[1], ok.mean(), meta["output_sha256"][:12], out)
    if args.readme:
        years = sorted(int(p.stem.rsplit("_", 1)[1]) for p in out_dir.glob("aqs_pm25_*.npz"))
        write_readme(out_dir, years, data_dir)


if __name__ == "__main__":
    main()
