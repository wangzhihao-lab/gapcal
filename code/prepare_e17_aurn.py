"""Clean UK AURN hourly PM2.5 of another year (E17 confirmation data) with the rules of aurn_pm25 (2023).

The rules are those of prepare_e6.prepare_aurn_pm25 / read_aurn_site and data/clean/aurn_pm25.meta.json, one for one;
only the year is a parameter (8,784 GMT hours in a leap year):
  * the column "PM<sub>2.5</sub> particulate matter (Hourly measured)"; a site file without it has no PM2.5;
  * hour ending h of day d is GMT hour index 24 d + h - 1 (the hour beginning);
  * empty cells are missing; values below -10 ug/m3 are dropped; the status (R ratified, P provisional) is counted;
  * sites with valid readings in fewer than half of the hours of the year are dropped;
  * coordinates, environment type and region from the site-information pages (data/dl_aurn/sites/aurn_siteinfo.csv,
    fetched 2026-11-10; not downloaded again).
The column name, minimum value, valid share and sha256 helper are imported from prepare_e6, so they cannot drift
apart; the reader below is prepare_e6.read_aurn_site with the year as a parameter. code/tests/test_prepare_e17_aurn.py
runs this code on the 2023 files and checks that the output equals data/clean/aurn_pm25.npz.

Inputs: <site dir>/<site>_<year>.csv (data/dl_aurn_e17/site_data for 2024).
Outputs: data/clean_e17/aurn_pm25_<year>.npz and .meta.json; with --readme, data/clean_e17/README_aurn.md (metadata
only: site counts, valid share, sites per region, overlap with the 2023 site set, nearest-site distance; no
prediction, calibration or coverage is computed: the year is held out for the confirmatory test).

Run (from the project root; one process, BLAS 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I code/prepare_e17_aurn.py --data-dir data \
    --year 2024 --readme
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from prepare_e6 import AQS_MIN_VALUE, AURN_PM25, MIN_VALID_SHARE, haversine_m, sha256

__all__ = ["main", "nearest_km", "prepare_aurn_year", "read_aurn_site_year", "summary", "write_readme", "year_hours"]

logger = logging.getLogger(__name__)

ROOT = CODE_DIR.parent
ATTRIBUTION = "© Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the Open Government Licence (OGL)"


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


def read_aurn_site_year(path: Path, year: int) -> tuple[np.ndarray, np.ndarray, dict[str, int], str] | None:
    """PM2.5 of one UK-AIR pre-formatted site file on the GMT hours of the year (prepare_e6.read_aurn_site).

    Args:
        path: <site dir>/<site>_<year>.csv.
        year: Calendar year of the file.

    Returns:
        (values (hours,), valid (hours,), status counts of the valid cells, unit text) or None without a PM2.5
        column.

    Raises:
        ValueError: If the header row is missing or a date lies outside the year.
    """
    start, n_hours = year_hours(year)
    day0 = start.astype("datetime64[D]")
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))
    head = next((i for i, r in enumerate(rows) if len(r) > 1 and r[0] == "Date" and r[1] == "time"), None)
    if head is None:
        raise ValueError(f"{path}: no Date,time header")
    if AURN_PM25 not in rows[head]:
        return None
    c = rows[head].index(AURN_PM25)
    values = np.zeros(n_hours)
    valid = np.zeros(n_hours, dtype=bool)
    status: dict[str, int] = {}
    units: dict[str, int] = {}
    for r in rows[head + 1:]:
        if len(r) <= c + 2 or not r[0].strip() or not r[c].strip():
            continue
        day = np.datetime64(f"{r[0][6:10]}-{r[0][3:5]}-{r[0][0:2]}", "D")
        hour = int((day - day0).astype(np.int64)) * 24 + int(r[1][:2]) - 1
        if not 0 <= hour < n_hours:
            raise ValueError(f"{path}: hour {r[0]} {r[1]} outside {year}")
        v = float(r[c])
        if v < AQS_MIN_VALUE:
            continue
        values[hour], valid[hour] = v, True
        status[r[c + 1]] = status.get(r[c + 1], 0) + 1
        units[r[c + 2]] = units.get(r[c + 2], 0) + 1
    unit = max(units, key=units.get) if units else ""
    return values, valid, status, unit


def prepare_aurn_year(site_dir: Path, info_path: Path, year: int) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """UK AURN hourly PM2.5 of one year (rules in the module docstring; prepare_e6.prepare_aurn_pm25 for 2023).

    Args:
        site_dir: Directory of the <site>_<year>.csv files.
        info_path: aurn_siteinfo.csv (coordinates, environment type, region).
        year: Calendar year.

    Returns:
        (arrays for the .npz, provenance for the .meta.json), in the layout of data/clean/aurn_pm25.*.

    Raises:
        ValueError: If a kept site has no coordinates.
    """
    start, n_hours = year_hours(year)
    with info_path.open(newline="") as fh:
        info = {r["site_id"]: r for r in csv.DictReader(fh)}
    suffix = f"_{year}.csv"
    files = sorted(site_dir.glob(f"*{suffix}"))
    kept: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    no_pm25, too_short = [], []
    status_all: dict[str, int] = {}
    for path in files:
        sid = path.name[: -len(suffix)]
        got = read_aurn_site_year(path, year)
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
    t_ns = (start + np.arange(n_hours) * np.timedelta64(1, "h")).astype("datetime64[ns]").astype(np.int64)
    arrays = {
        "values": values.astype(np.float32), "valid": valid, "lat": lat, "lon": lon, "ids": ids, "t_ns": t_ns,
        "env_type": np.array([info[i]["env_type"] for i in ids]), "region": np.array([info[i]["region"] for i in ids]),
        "unit": np.array([k[3] for k in kept]),
    }
    meta = {
        "dataset": f"aurn_pm25_{year}",
        "sources": {"what": f"UK-AIR pre-formatted site files of {year} (OGL v3.0) and site-information pages",
                    "site_files_sha256": {p.name: sha256(p) for p in files}, _rel(info_path): sha256(info_path)},
        "rules": {"column": AURN_PM25, "time": "GMT hour beginning (file: hour ending)", "min_value": AQS_MIN_VALUE,
                  "min_valid_share": MIN_VALID_SHARE, "coordinates": "site-information pages",
                  "attribution": ATTRIBUTION},
        "counts": {"site_files": len(files), "without_pm25": len(no_pm25), "below_valid_share": len(too_short),
                   "sites": int(ids.size), "hours": n_hours, "valid_share": float(valid.mean()),
                   "status_of_valid_cells": status_all, "sites_sharing_a_location": int(n_at[n_at > 1].sum()),
                   "env_type": {e: int((arrays["env_type"] == e).sum()) for e in sorted(set(arrays["env_type"]))},
                   "unit": {u: int((arrays["unit"] == u).sum()) for u in sorted(set(arrays["unit"]))}},
        "dropped": {"without_pm25": no_pm25, "below_valid_share": too_short},
    }
    return arrays, meta


def nearest_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Distance (km) from every site to the nearest other site."""
    d = haversine_m(lat, lon) / 1e3
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def summary(npz_path: Path, ref_ids: np.ndarray) -> dict[str, object]:
    """Metadata of one cleaned year (no values are read; the valid mask gives the valid share).

    Args:
        npz_path: A cleaned .npz.
        ref_ids: Site ids of the 2023 set.

    Returns:
        Site count, hours, valid share, sites per region and environment type, overlap with ref_ids, median
        nearest-site distance, ids.
    """
    with np.load(npz_path, allow_pickle=False) as z:
        ids, valid, lat, lon = z["ids"], z["valid"], z["lat"], z["lon"]
        region, env = z["region"], z["env_type"]
    reg = {str(k): int((region == k).sum()) for k in sorted(set(region.tolist()))}
    return {"sites": int(ids.size), "hours": int(valid.shape[0]), "valid_share": float(valid.mean()),
            "per_region": reg, "regions": len(reg), "regions_ge3": sum(v >= 3 for v in reg.values()),
            "env_type": {str(k): int((env == k).sum()) for k in sorted(set(env.tolist()))},
            "shared_with_2023": int(np.isin(ids, ref_ids).sum()),
            "nn_median_km": float(np.median(nearest_km(lat, lon))), "ids": ids}


def write_readme(out_dir: Path, year: int, data_dir: Path) -> Path:
    """Write out_dir/README_aurn.md with the metadata of the cleaned year and of the 2023 set for reference."""
    ref = data_dir / "clean" / "aurn_pm25.npz"
    with np.load(ref, allow_pickle=False) as z:
        ref_ids = z["ids"]
    paths = {2023: ref, year: out_dir / f"aurn_pm25_{year}.npz"}
    cols = sorted(paths)
    s = {y: summary(paths[y], ref_ids) for y in cols}
    new_ids = sorted(set(s[year]["ids"].tolist()) - set(ref_ids.tolist()))
    gone = sorted(set(ref_ids.tolist()) - set(s[year]["ids"].tolist()))
    lines = [
        f"# E17 confirmation data: AURN hourly PM2.5 of {year} (metadata only)",
        "",
        ("Produced by `code/prepare_e17_aurn.py` with the rules of the 2023 set (`data/clean/aurn_pm25.meta.json`), "
         f"one for one; counts of each cleaning step are in `aurn_pm25_{year}.meta.json`. Download record: "
         "`data/dl_aurn_e17/DOWNLOAD.md`. 2023 is shown for reference."),
        "",
        ("Only metadata are reported here. No prediction, calibration or coverage has been computed on "
         f"{year}: this year is held out for the confirmatory test and must not be used to try methods before the "
         "method is final."),
        "",
        f"Source: UK-AIR (Defra). {ATTRIBUTION}.",
        "",
        "| | " + " | ".join(str(y) for y in cols) + " |",
        "|---|" + "---|" * len(cols),
        "| sites | " + " | ".join(f"{s[y]['sites']:,}" for y in cols) + " |",
        "| GMT hours | " + " | ".join(f"{s[y]['hours']:,}" for y in cols) + " |",
        "| valid share | " + " | ".join(f"{s[y]['valid_share']:.4f}" for y in cols) + " |",
        "| regions with a site | " + " | ".join(str(s[y]["regions"]) for y in cols) + " |",
        "| regions with >= 3 sites | " + " | ".join(str(s[y]["regions_ge3"]) for y in cols) + " |",
        "| site ids also in 2023 | " + " | ".join(f"{s[y]['shared_with_2023']:,}" for y in cols) + " |",
        "| median distance to nearest other site (km) | "
        + " | ".join(f"{s[y]['nn_median_km']:.2f}" for y in cols) + " |",
        "",
        f"Sites of {year} not in the 2023 set ({len(new_ids)}): {', '.join(new_ids) or 'none'}.",
        "",
        f"Sites of 2023 not in the {year} set ({len(gone)}): {', '.join(gone) or 'none'}.",
        "",
        "## Sites per region", "",
        "| region | " + " | ".join(str(y) for y in cols) + " |", "|---|" + "---|" * len(cols),
    ]
    names = sorted(set().union(*(s[y]["per_region"] for y in cols)),
                   key=lambda k: (-s[cols[-1]]["per_region"].get(k, 0), k))
    for k in names:
        lines.append(f"| {k} | " + " | ".join(str(s[y]["per_region"].get(k, 0)) for y in cols) + " |")
    lines += ["", "## Sites per environment type", "",
              "| environment type | " + " | ".join(str(y) for y in cols) + " |", "|---|" + "---|" * len(cols)]
    envs = sorted(set().union(*(s[y]["env_type"] for y in cols)))
    for k in envs:
        lines.append(f"| {k} | " + " | ".join(str(s[y]["env_type"].get(k, 0)) for y in cols) + " |")
    lines.append("")
    out = out_dir / "README_aurn.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    """Clean and write data/clean_e17/aurn_pm25_<year>.npz and .meta.json (refuses to overwrite)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--site-dir", type=Path, default=None, help="default <data-dir>/dl_aurn_e17/site_data")
    parser.add_argument("--readme", action="store_true", help="write data/clean_e17/README_aurn.md afterwards")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data_dir = args.data_dir.resolve()
    out_dir = data_dir / "clean_e17"
    out_dir.mkdir(parents=True, exist_ok=True)
    site_dir = args.site_dir or data_dir / "dl_aurn_e17" / "site_data"
    info_path = data_dir / "dl_aurn" / "sites" / "aurn_siteinfo.csv"
    out = out_dir / f"aurn_pm25_{args.year}.npz"
    meta_path = out.with_suffix(".meta.json")
    for p in (out, meta_path):
        if p.exists():
            raise FileExistsError(f"{p} exists; not overwritten")
    arrays, meta = prepare_aurn_year(site_dir, info_path, args.year)
    np.savez_compressed(out, **arrays)
    meta["output_sha256"] = sha256(out)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    v, ok = arrays["values"], arrays["valid"]
    logger.info("aurn_pm25_%d: %d steps x %d sensors, sha256 %s -> %s", args.year, v.shape[0], v.shape[1],
                meta["output_sha256"][:12], out)
    if ok.shape != v.shape:
        raise RuntimeError("valid and values shapes differ")
    if args.readme:
        write_readme(out_dir, args.year, data_dir)


if __name__ == "__main__":
    main()
