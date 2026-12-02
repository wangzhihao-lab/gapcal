"""Clean EEA hourly PM2.5 (E1a verified data, 2024 and 2025) into the layout of aqs_pm25 (E23 confirmation data).

plan/E23_design.md section 1 sets the rules (written before the download); where it is silent the AQS rules of
code/prepare_e17.py / data/clean/aqs_pm25.meta.json apply, one for one. Constants shared with AQS (the minimum value,
the half-year share, sha256, haversine) are imported from prepare_e6, so they cannot drift apart.

Inputs (data/dl_eea_e23, read only): unz_<year>/E1a/*.parquet (one sampling point per file), metadata.csv (EEA station
metadata, tab separated), stations_layer_p1..p4.json (EEA ArcGIS station layer, WGS84).

Rules, in the order in which rows or stations are removed (each removal is counted once, at the first rule that hits):
  1. kind: Pollutant 6001 (PM2.5), AggType "hour", End - Start = 1 h;
  2. Validity in (1, 2, 3) (valid; -1 and -99 are not valid);
  3. Verification 3 (not verified) is dropped;
  4. Unit "ug.m-3" (ug/m3) only;
  5. values below -10 ug/m3 are dropped, small negatives stay; no upper cap (AQS);
  6. time: Start is the hour beginning; the label clock is converted to UTC with LABEL_UTC_OFFSET_H (evidence in the
     meta.json "time" block); rows outside the UTC hours of the year are dropped;
  7. station: every sampling point is assigned to a station of the EEA station layer by the tiers of
     assign_stations (metadata.csv, the layer's own file links, then three name rules that agree with the first two
     wherever both apply); a sampling point without a station has no coordinates and is dropped;
  8. coordinates: metadata.csv first, the station layer for the missing ones (metadata.csv has no coordinates at all);
  9. continental Europe: 34 <= lat <= 72 and -11 <= lon <= 45 (plan/E23_design.md section 1.1 item 4: the western
     edge moved from -25 to -11 on 2026-11-17, before any prediction, so Iceland is out, as Alaska and Hawaii are
     out of the AQS set);
 10. a station-hour is the mean of the station's sampling points in that hour (AQS: mean over the POCs);
     valid = at least one;
 11. stations with valid readings in fewer than half of the hours of the year are dropped (AQS, AURN);
 12. stations sharing a location are counted, not merged (AQS).

Output arrays (keys, order and dtypes of data/clean_e17/aqs_pm25_2024.npz): values (T x N float32, 0 where not
valid), valid (T x N bool), lat, lon (N float64), ids (N str), t_ns (T int64, UTC hour beginnings), n_poc (N int64,
sampling points used), location_setting (N str, EEA AirQualityStationArea from metadata.csv, "" when absent).

ids: e13_admin.admin_units (frozen) accepts only AQS ids of the form SS-CCC-NNNN (two digits, three, four) and takes
the first two characters as the unit. With --id-style numeric (default) an id is "<country number>-<station number>":
the country number is COUNTRY_NUMBER[ISO code] (ascending with the ISO code, and never equal to a state code of
aqs_sites.csv), the station number is the station's rank among the layer's stations of that country (stable across
years). The map id -> country, layer station, EoI code is in the meta.json "stations" block. --id-style alpha writes
"<ISO code><EoI code>" instead (e.g. DEDEBB021), which e13_admin.admin_units rejects.

No prediction, calibration, residual or coverage is computed here: 2024 and 2025 are held out for the pre-registered
confirmation. The time check uses the readings only to align clocks (cross-correlation of neighbouring stations
across time-zone borders, New Year profiles).

Run (from the project root; one process; pyarrow only from the uv cache, offline):
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run --offline --no-project --python 3.12 --with pyarrow --with pandas --with numpy --with scipy python -I \
    code/prepare_e23_eea.py --data-dir data --years 2024 2025 --readme --pipeline-dir data_e23

"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from prepare_e6 import AQS_MIN_VALUE, MIN_VALID_SHARE, haversine_m, sha256

logger = logging.getLogger(__name__)

ROOT = CODE_DIR.parent
POLLUTANT = 6001
AGG_TYPE = "hour"
VALID_CODES = (1, 2, 3)
DROP_VERIFICATION = (3,)
UNIT = "ug.m-3"
LAT_RANGE = (34.0, 72.0)
# Western edge -11 (plan/E23_design.md 1.1 item 4; was -25 until 2026-11-17): the only stations of the old box west
# of -11 were Iceland's (9 in 2024, 7 in 2025).
LON_RANGE = (-11.0, 45.0)
# Hours to subtract from the Start label to get UTC; set from the evidence in internal notes section 2.
LABEL_UTC_OFFSET_H = 1
# The 38 country codes of the download request (data/dl_eea_e23/DOWNLOAD.md), in ascending order, each with a
# two-digit number: ascending with the code, and outside the state codes of data/raw_aqs/aqs_sites.csv (01-56, 66,
# 72, 78, 80), so that no lookup in an AQS table can return a US state for an EEA id.
COUNTRY_NUMBER: dict[str, str] = {
    "AD": "57", "AL": "58", "AT": "59", "BA": "60", "BE": "61", "BG": "62", "CH": "63", "CY": "64", "CZ": "65",
    "DE": "67", "DK": "68", "EE": "69", "ES": "70", "FI": "71", "FR": "73", "GB": "74", "GI": "75", "GR": "76",
    "HR": "77", "HU": "79", "IE": "81", "IS": "82", "IT": "83", "LT": "84", "LU": "85", "LV": "86", "ME": "87",
    "MK": "88", "MT": "89", "NL": "90", "NO": "91", "PL": "92", "PT": "93", "RO": "94", "RS": "95", "SE": "96",
    "SI": "97", "SK": "98",
}
COUNTRY_NAME: dict[str, str] = {
    "AD": "Andorra", "AL": "Albania", "AT": "Austria", "BA": "Bosnia and Herzegovina", "BE": "Belgium",
    "BG": "Bulgaria", "CH": "Switzerland", "CY": "Cyprus", "CZ": "Czechia", "DE": "Germany", "DK": "Denmark",
    "EE": "Estonia", "ES": "Spain", "FI": "Finland", "FR": "France", "GB": "United Kingdom", "GI": "Gibraltar",
    "GR": "Greece", "HR": "Croatia", "HU": "Hungary", "IE": "Ireland", "IS": "Iceland", "IT": "Italy",
    "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia", "ME": "Montenegro", "MK": "North Macedonia", "MT": "Malta",
    "NL": "Netherlands", "NO": "Norway", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "RS": "Serbia",
    "SE": "Sweden", "SI": "Slovenia", "SK": "Slovakia",
}
PARQUET_COLS = ("Samplingpoint", "Pollutant", "Start", "End", "Value", "Unit", "AggType", "Validity", "Verification")
ROW_STEPS = ("kind", "not_valid", "not_verified", "unit", "below_min", "outside_year")
HOUR_NS = 3_600_000_000_000
LINK_RE = re.compile(r'href="[^"]*/airquality-p-e1a/([A-Z]{2})/([^"/]+\.parquet)"')


def year_hours(year: int) -> tuple[np.datetime64, int]:
    """First UTC hour of the year and the number of hours in it (8,784 in a leap year)."""
    start = np.datetime64(f"{year}-01-01T00", "h")
    end = np.datetime64(f"{year + 1}-01-01T00", "h")
    return start, int((end - start).astype(np.int64))


def _rel(path: Path) -> str:
    """Path relative to the project root when inside it, else the absolute path."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


# ----------------------------------------------------------------------------- reading


def read_points(parquet_dir: Path, year: int) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Read every sampling-point file of one year and apply the row rules 1-5 (time is applied later).

    Args:
        parquet_dir: unz_<year>/E1a with one parquet file per sampling point.
        year: Calendar year of the files; label hours are counted from its 1 January 00:00 label.

    Returns:
        (points: one row per file with file, sp (Samplingpoint), cc (country), spid, rows, first/last Start label;
        kept: arrays point (int64 row of points), label_h (int64 hour of the Start label from 1 January 00:00),
        value (float64) of the rows that pass rules 1-5;
        counts: rows removed by each rule, codes seen).

    Raises:
        ValueError: If a file holds more than one Samplingpoint, a Start is not on the hour, or a row has no value.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t0_ns = int(np.datetime64(f"{year}-01-01T00", "ns").astype(np.int64))
    files = sorted(parquet_dir.glob("*.parquet"))
    if not files:
        raise ValueError(f"no parquet files in {parquet_dir}")
    rows: list[dict[str, Any]] = []
    parts: dict[str, list[np.ndarray]] = {"point": [], "label_h": [], "value": []}
    n = dict.fromkeys(("rows", "kind", "not_valid", "not_verified", "unit", "below_min"), 0)
    codes: dict[str, dict[str, int]] = {"validity_x_verification": {}, "unit": {}, "agg_type": {}, "pollutant": {}}
    for i, path in enumerate(files):
        t = pq.read_table(path, columns=list(PARQUET_COLS))
        sps = t.column("Samplingpoint").unique().to_pylist()
        if len(sps) != 1 or not isinstance(sps[0], str) or "/" not in sps[0]:
            raise ValueError(f"{path.name}: Samplingpoint values {sps[:3]}")
        cc, spid = sps[0].split("/", 1)
        start = t.column("Start").to_numpy().astype("datetime64[ns]").astype(np.int64)
        end = t.column("End").to_numpy().astype("datetime64[ns]").astype(np.int64)
        if t.column("Value").null_count:
            raise ValueError(f"{path.name}: {t.column('Value').null_count} rows without a value")
        value = pc.cast(t.column("Value"), "float64").to_numpy()
        unit = t.column("Unit").to_numpy(zero_copy_only=False).astype(str)
        agg = t.column("AggType").to_numpy(zero_copy_only=False).astype(str)
        pol = t.column("Pollutant").to_numpy(zero_copy_only=False)
        validity = t.column("Validity").to_numpy()
        verification = t.column("Verification").to_numpy()
        for name, arr in (("unit", unit), ("agg_type", agg), ("pollutant", pol.astype(str))):
            for k, v in zip(*np.unique(arr, return_counts=True)):
                codes[name][str(k)] = codes[name].get(str(k), 0) + int(v)
        for k, v in zip(*np.unique(np.char.add(np.char.add(validity.astype(str), "|"), verification.astype(str)),
                                   return_counts=True)):
            codes["validity_x_verification"][str(k)] = codes["validity_x_verification"].get(str(k), 0) + int(v)
        if np.any((start - t0_ns) % HOUR_NS):
            raise ValueError(f"{path.name}: a Start label is not on the hour")
        bad_kind = (pol != POLLUTANT) | (agg != AGG_TYPE) | (end - start != HOUR_NS)
        bad_valid = ~np.isin(validity, VALID_CODES) & ~bad_kind
        drop = bad_kind | bad_valid
        bad_ver = np.isin(verification, DROP_VERIFICATION) & ~drop
        drop |= bad_ver
        bad_unit = (unit != UNIT) & ~drop
        drop |= bad_unit
        low = (value < AQS_MIN_VALUE) & ~drop
        drop |= low
        for key, mask in (("kind", bad_kind), ("not_valid", bad_valid), ("not_verified", bad_ver), ("unit", bad_unit),
                          ("below_min", low)):
            n[key] += int(mask.sum())
        n["rows"] += int(start.size)
        keep = ~drop
        parts["point"].append(np.full(int(keep.sum()), i, dtype=np.int64))
        parts["label_h"].append((start[keep] - t0_ns) // HOUR_NS)
        parts["value"].append(value[keep])
        rows.append({"file": path.name, "sp": sps[0], "cc": cc, "spid": spid, "rows": int(start.size),
                     "first_label": str(np.datetime64(int(start.min()), "ns")) if start.size else "",
                     "last_label": str(np.datetime64(int(start.max()), "ns")) if start.size else ""})
    points = pd.DataFrame(rows)
    if points["sp"].duplicated().any():
        raise ValueError(f"a Samplingpoint is in two files: {points.loc[points['sp'].duplicated(), 'sp'].tolist()[:3]}")
    kept = {k: np.concatenate(v) for k, v in parts.items()}
    return points, kept, {"files": len(files), **n, "codes": codes}


def read_metadata(path: Path) -> pd.DataFrame:
    """metadata.csv (tab separated) as text; 'nan' and empty coordinates become NaN."""
    m = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    for col in ("Longitude", "Latitude"):
        m[col] = pd.to_numeric(m[col].where(~m[col].str.lower().isin(["", "nan"])), errors="coerce")
    return m


def read_layer(paths: list[Path]) -> tuple[pd.DataFrame, dict[tuple[str, str], str]]:
    """The EEA station layer pages: one row per station, and the parquet file links of each station.

    Args:
        paths: stations_layer_p*.json in page order.

    Returns:
        (stations with station (AirQualityStation), cc, eoi, name, lat, lon, station_class; links (country, file name)
        -> station, from the hrefs in PopupInfo).

    Raises:
        ValueError: If a station or EoI code repeats, or a file link points at two stations.
    """
    feats: list[dict[str, Any]] = []
    for p in paths:
        feats += json.loads(p.read_text())["features"]
    rows, links = [], {}
    for f in feats:
        a, g = f["attributes"], f.get("geometry") or {}
        rows.append({"station": a["AirQualityStation"], "cc": a["CountryCode"], "eoi": a["AirQualityStationEoICode"],
                     "name": a.get("AQStationName") or "", "lat": g.get("y", np.nan), "lon": g.get("x", np.nan),
                     "station_class": a.get("stationClass")})
        for cc, fn in LINK_RE.findall(a.get("PopupInfo") or ""):
            if links.get((cc, fn), a["AirQualityStation"]) != a["AirQualityStation"]:
                raise ValueError(f"layer link {cc}/{fn} points at two stations")
            links[(cc, fn)] = a["AirQualityStation"]
    lay = pd.DataFrame(rows)
    lay["lat"] = pd.to_numeric(lay["lat"], errors="coerce")
    lay["lon"] = pd.to_numeric(lay["lon"], errors="coerce")
    for col in ("station", "eoi"):
        if lay[col].duplicated().any():
            raise ValueError(f"station layer: repeated {col} {lay.loc[lay[col].duplicated(), col].tolist()[:3]}")
    return lay, links


# ----------------------------------------------------------------------------- stations

TIERS = ("metadata", "layer_link", "id_prefix", "es_national_code", "cz_station_code")


def _prefix_station(spid: str, station_ids: set[str]) -> str | None:
    """'STA' + the sampling-point id without 'SPO', cut at the longest separator prefix that is a layer station."""
    if not spid.startswith("SPO"):
        return None
    cand = "STA" + spid[3:]
    cuts = [m.start() for m in re.finditer(r"[._\-]", cand) if m.start() > 3] + [len(cand)]
    for c in sorted(cuts, reverse=True):
        if cand[:c] in station_ids:
            return cand[:c]
    return None


def assign_stations(points: pd.DataFrame, meta: pd.DataFrame, lay: pd.DataFrame,
                    links: dict[tuple[str, str], str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Station of the EEA station layer for every sampling point (rule 7).

    Tiers (each a column; the first one that answers is used, and all that answer must agree):
      metadata: (Countrycode, SamplingPoint) in metadata.csv -> its AirQualityStationEoICode -> the layer station
        with that EoI code in the same country;
      layer_link: the layer's PopupInfo links the file /airquality-p-e1a/<country>/<file>;
      id_prefix: 'STA' + the sampling-point id after 'SPO', cut at a separator, is a layer station of the country
        (e.g. SPO.DE_DEBB021_PM2_dataGroup1 -> STA.DE_DEBB021);
      es_national_code: Spain, SP_<8 digits>_... -> metadata.csv AirQualityStationNatCode (ES) -> its EoI code;
      cz_station_code: Czechia, SPO.CZ_<code>_... -> STA.CZ_<code without its last letter>.

    Args:
        points: From read_points (cc, spid, file).
        meta: From read_metadata.
        lay: Stations from read_layer.
        links: File links from read_layer.

    Returns:
        (points with one column per tier, station, tier, conflict; record of tier counts and agreements).

    Raises:
        ValueError: If two tiers give different stations for one sampling point.
    """
    eoi_station = {(c, e): s for c, e, s in zip(lay["cc"], lay["eoi"], lay["station"]) if e}
    by_cc = {c: set(g["station"]) for c, g in lay.groupby("cc")}
    sp_eoi: dict[tuple[str, str], set[str]] = {}
    nat_eoi: dict[str, set[str]] = {}
    for c, sp, e, nat in zip(meta["Countrycode"], meta["SamplingPoint"], meta["AirQualityStationEoICode"],
                             meta["AirQualityStationNatCode"]):
        if e:
            sp_eoi.setdefault((c, sp), set()).add(e)
            if c == "ES" and nat:
                nat_eoi.setdefault(nat, set()).add(e)

    def one(found: set[str] | None, cc: str) -> str | None:
        if not found or len(found) != 1:
            return None
        return eoi_station.get((cc, next(iter(found))))

    out = points.copy()
    out["metadata"] = [one(sp_eoi.get((c, s)), c) for c, s in zip(out["cc"], out["spid"])]
    out["layer_link"] = [links.get((c, f)) for c, f in zip(out["cc"], out["file"])]
    out["id_prefix"] = [_prefix_station(s, by_cc.get(c, set())) for c, s in zip(out["cc"], out["spid"])]
    es = out["spid"].str.extract(r"^SP_(\d{8})_")[0]
    out["es_national_code"] = [one(nat_eoi.get(n), c) if c == "ES" and isinstance(n, str) else None
                               for c, n in zip(out["cc"], es)]
    cz = out["spid"].str.extract(r"^SPO\.CZ_([A-Z0-9]{2,})_")[0]
    out["cz_station_code"] = [("STA.CZ_" + k[:-1]) if c == "CZ" and isinstance(k, str)
                              and ("STA.CZ_" + k[:-1]) in by_cc.get("CZ", set()) else None
                              for c, k in zip(out["cc"], cz)]
    answers = out[list(TIERS)].astype(object).where(out[list(TIERS)].notna(), None)
    out["conflict"] = [len({a for a in row if a is not None}) > 1 for row in answers.itertuples(index=False)]
    if out["conflict"].any():
        bad = out.loc[out["conflict"], ["sp", *TIERS]]
        raise ValueError(f"station tiers disagree for {len(bad)} sampling points, e.g. {bad.head(3).to_dict('records')}")
    out["station"] = [next((a for a in row if a is not None), None) for row in answers.itertuples(index=False)]
    out["tier"] = [next((t for t, a in zip(TIERS, row) if a is not None), "none")
                   for row in answers.itertuples(index=False)]
    st_cc = dict(zip(lay["station"], lay["cc"]))
    wrong_cc = [(s, c) for s, c in zip(out["station"], out["cc"]) if isinstance(s, str) and st_cc[s] != c]
    if wrong_cc:
        raise ValueError(f"station in another country than its sampling point: {wrong_cc[:3]}")
    record: dict[str, Any] = {
        "first_tier": {t: int((out["tier"] == t).sum()) for t in (*TIERS, "none")},
        "answers_per_tier": {t: int(out[t].notna().sum()) for t in TIERS},
        "agreement_with_layer_link": {t: [int((out[t].notna() & out["layer_link"].notna()).sum()),
                                          int((out[t].notna() & (out[t] == out["layer_link"])).sum())]
                                      for t in TIERS if t != "layer_link"},
        "conflicts": 0,
    }
    return out, record


def station_table(stations: list[str], lay: pd.DataFrame, meta: pd.DataFrame, id_style: str) -> pd.DataFrame:
    """Coordinates (rule 8), area type and output id of the given layer stations.

    Args:
        stations: Layer station ids (AirQualityStation).
        lay: Stations from read_layer.
        meta: From read_metadata.
        id_style: "numeric" (SS-CCC-NNNN, read by e13_admin.admin_units) or "alpha" (<ISO><EoI>).

    Returns:
        One row per station: station, cc, eoi, name, lat, lon, coord_source, area, id.

    Raises:
        ValueError: For an unknown id_style or country, or a numeric station rank above 9,999,999.
    """
    if id_style not in ("numeric", "alpha"):
        raise ValueError(f"id_style {id_style!r}")
    lay_i = lay.set_index("station")
    st = lay_i.loc[stations, ["cc", "eoi", "name", "lat", "lon"]].copy()
    m = meta[meta["AirQualityStationEoICode"] != ""]
    m_coords = m.dropna(subset=["Latitude", "Longitude"]).groupby(["Countrycode", "AirQualityStationEoICode"])[
        ["Latitude", "Longitude"]].first()
    lat_m = [m_coords["Latitude"].get((c, e), np.nan) for c, e in zip(st["cc"], st["eoi"])]
    lon_m = [m_coords["Longitude"].get((c, e), np.nan) for c, e in zip(st["cc"], st["eoi"])]
    from_meta = np.isfinite(lat_m) & np.isfinite(lon_m)
    st["coord_source"] = np.where(from_meta, "metadata.csv", np.where(st["lat"].notna() & st["lon"].notna(),
                                                                      "station layer", "none"))
    st["lat"] = np.where(from_meta, lat_m, st["lat"])
    st["lon"] = np.where(from_meta, lon_m, st["lon"])
    area = m.assign(area=m["AirQualityStationArea"].str.rsplit("/", n=1).str[-1]).query("area != ''")
    area_mode = area.groupby(["Countrycode", "AirQualityStationEoICode"])["area"].agg(lambda s: s.value_counts().index[0])
    st["area"] = [area_mode.get((c, e), "") for c, e in zip(st["cc"], st["eoi"])]
    unknown = sorted(set(st["cc"]) - set(COUNTRY_NUMBER))
    if unknown:
        raise ValueError(f"countries without a number: {unknown}")
    if id_style == "numeric":
        rank = {s: r for c, g in lay.groupby("cc") for r, s in enumerate(sorted(g["station"]), start=1)}
        ranks = np.array([rank[s] for s in st.index])
        if ranks.max() > 9_999_999:
            raise ValueError("station rank above 9,999,999")
        st["id"] = [f"{COUNTRY_NUMBER[c]}-{r // 10000:03d}-{r % 10000:04d}" for c, r in zip(st["cc"], ranks)]
    else:
        st["id"] = [f"{c}{e}" for c, e in zip(st["cc"], st["eoi"])]
    if st["id"].duplicated().any():
        raise ValueError("two stations with the same id")
    return st.reset_index().rename(columns={"index": "station"})


# ----------------------------------------------------------------------------- one year


def station_hours(point_station: np.ndarray, kept: dict[str, np.ndarray], hour: np.ndarray, n_st: int,
                  n_hours: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sums, counts (station x hour) and the number of sampling points of each station-hour."""
    st = point_station[kept["point"]]
    flat = st * n_hours + hour
    sums = np.bincount(flat, weights=kept["value"], minlength=n_st * n_hours).reshape(n_st, n_hours)
    counts = np.bincount(flat, minlength=n_st * n_hours).reshape(n_st, n_hours)
    return sums, counts, st


def build_year(points: pd.DataFrame, kept: dict[str, np.ndarray], read_counts: dict[str, Any], lay: pd.DataFrame,
               meta: pd.DataFrame, year: int, offset_h: int, id_style: str
               ) -> tuple[dict[str, np.ndarray], dict[str, Any], pd.DataFrame]:
    """Rules 6-12 on the rows that passed rules 1-5: UTC hours, stations, region, station-hours, half-year share.

    Args:
        points: From assign_stations (one row per file, with station).
        kept: From read_points.
        read_counts: Counts of read_points.
        lay: Stations from read_layer.
        meta: From read_metadata.
        year: Calendar year of the UTC axis.
        offset_h: Hours subtracted from the Start label to get UTC.
        id_style: See station_table.

    Returns:
        (arrays in the layout of aqs_pm25, counts, the kept stations' table in output order).
    """
    start, n_hours = year_hours(year)
    hour = kept["label_h"] - offset_h
    in_year = (hour >= 0) & (hour < n_hours)
    n = {k: int(read_counts[k]) for k in ("rows", *ROW_STEPS[:-1])}
    n["outside_year"] = int((~in_year).sum())
    kept = {k: v[in_year] for k, v in kept.items()}
    hour = hour[in_year]
    pts_rows = np.bincount(kept["point"], minlength=len(points))
    has_rows = pts_rows > 0
    no_station = points["station"].isna().to_numpy()
    n["no_station"] = int(pts_rows[no_station].sum())
    stations = sorted(set(points.loc[has_rows & ~no_station, "station"]))
    st = station_table(stations, lay, meta, id_style)
    no_coord = st["coord_source"] == "none"
    lat, lon = st["lat"].to_numpy(dtype=float), st["lon"].to_numpy(dtype=float)
    outside = ~no_coord & ~((lat >= LAT_RANGE[0]) & (lat <= LAT_RANGE[1]) & (lon >= LON_RANGE[0])
                            & (lon <= LON_RANGE[1]))
    st_index = {s: i for i, s in enumerate(st["station"])}
    point_station = np.array([st_index.get(s, -1) if isinstance(s, str) else -1 for s in points["station"]])
    row_st = point_station[kept["point"]]
    n["no_coordinates"] = int(np.isin(row_st, np.flatnonzero(no_coord.to_numpy())).sum())
    n["outside_region"] = int(np.isin(row_st, np.flatnonzero(outside)).sum())
    keep_st = ~(no_coord.to_numpy() | outside)
    good = (row_st >= 0) & keep_st[np.maximum(row_st, 0)]
    kept = {k: v[good] for k, v in kept.items()}
    hour = hour[good]
    n["kept_rows"] = int(good.sum())
    sums, counts, row_st = station_hours(point_station, kept, hour, len(st), n_hours)
    pocs = [set() for _ in range(len(st))]
    for p in np.unique(kept["point"]):
        pocs[point_station[p]].add(points.at[p, "sp"])
    share = (counts > 0).mean(axis=1)
    keep = keep_st & (share >= MIN_VALID_SHARE)
    order = np.argsort(st["id"].to_numpy()[keep], kind="stable")
    rows = np.flatnonzero(keep)[order]
    kst = st.iloc[rows].reset_index(drop=True)
    kst["n_poc"] = [len(pocs[r]) for r in rows]
    kst["valid_share"] = share[rows]
    valid = (counts[rows] > 0).T
    values = np.where(valid, sums[rows].T / np.maximum(counts[rows].T, 1), np.nan)
    _, inv_at, n_at = np.unique(np.round(np.stack([kst["lat"], kst["lon"]], axis=1), 6), axis=0,
                                return_inverse=True, return_counts=True)
    shared = kst.loc[n_at[inv_at.ravel()] > 1, ["id", "station", "name"]].to_dict("records")
    lost = points.loc[has_rows & no_station, ["sp"]].assign(kept_rows=pts_rows[has_rows & no_station])
    t_ns = (start + np.arange(n_hours) * np.timedelta64(1, "h")).astype("datetime64[ns]").astype(np.int64)
    arrays = {
        "values": np.nan_to_num(values, nan=0.0).astype(np.float32), "valid": valid,
        "lat": kst["lat"].to_numpy(dtype=np.float64), "lon": kst["lon"].to_numpy(dtype=np.float64),
        "ids": kst["id"].to_numpy().astype(str), "t_ns": t_ns, "n_poc": kst["n_poc"].to_numpy(dtype=np.int64),
        "location_setting": kst["area"].to_numpy().astype(str),
    }
    v = values[valid]
    hours_empty = int((valid.sum(axis=1) == 0).sum())
    n.update({
        "sampling_points": len(points), "sampling_points_with_rows": int(has_rows.sum()),
        "sampling_points_without_station": int((has_rows & no_station).sum()),
        "stations_with_rows": len(st), "stations_without_coordinates": int(no_coord.sum()),
        "stations_outside_region": int(outside.sum()),
        "outside_region_stations": st.loc[outside, ["cc", "eoi", "name", "lat", "lon"]].round(4).to_dict("records"),
        "sites_before_share_filter": int(keep_st.sum()), "sites": int(rows.size),
        "valid_share": float(valid.mean()), "max_coordinate_deviation_km": None,
        "sites_sharing_a_location": int(n_at[n_at > 1].sum()), "sites_sharing_a_location_list": shared,
        "sampling_points_without_station_list": lost.to_dict("records"),
        "site_hours_with_several_poc": int((counts[rows] > 1).sum()),
        "stations_with_several_sampling_points": int((kst["n_poc"] > 1).sum()),
        "hours_without_any_reading": hours_empty,
        "value_range_kept": [float(v.min()), float(v.max())], "station_hours_below_0": int((v < 0).sum()),
        "station_hours_above_500": int((v > 500).sum()), "station_hours_above_1000": int((v > 1000).sum()),
        "coord_source": {k: int(c) for k, c in kst["coord_source"].value_counts().items()},
        "location_setting": {k: int(c) for k, c in kst["area"].value_counts().items()},
    })
    return arrays, n, kst


# ----------------------------------------------------------------------------- time check

BORDER_PAIRS = (("ES", "PT"), ("SE", "FI"), ("PL", "LT"), ("MK", "GR"), ("LV", "LT"), ("RO", "RS"), ("GR", "AL"))
CONTROL_PAIRS = (("DE", "FR"), ("DE", "NL"), ("DE", "PL"), ("DE", "CZ"), ("DE", "AT"), ("CZ", "SK"), ("CZ", "PL"),
                 ("CZ", "AT"), ("ES", "FR"), ("BE", "NL"), ("BE", "FR"), ("FR", "IT"), ("SK", "AT"), ("SE", "NO"),
                 ("PL", "SK"), ("FI", "LT"), ("GR", "RO"))
LAGS = np.arange(-3, 4)
# Diurnal-phase pairs (test group, reference group): across clock zones, then within one zone.
PHASE_PAIRS = (("PT", "ES"), ("ES Canarias", "ES"), ("FI", "SE"), ("LT", "PL"), ("LV", "PL"), ("GR", "MK"),
               ("RO", "RS"), ("GR", "AL"), ("IS", "NO"), ("CZ", "DE"), ("CZ", "PL"), ("CZ", "SK"), ("CZ", "AT"),
               ("SK", "AT"), ("PL", "DE"), ("FR", "DE"), ("NL", "DE"), ("BE", "NL"), ("IT", "FR"), ("AT", "DE"),
               ("FI", "LT"), ("RO", "GR"))


def _lag_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of the hourly differences of a(t) and b(t - L) for L in LAGS (NaN where too few hours)."""
    da, db = np.diff(a), np.diff(b)
    out = np.full(LAGS.size, np.nan)
    for j, lag in enumerate(LAGS):
        x, y = (da[lag:], db[: db.size - lag]) if lag >= 0 else (da[: da.size + lag], db[-lag:])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 500:
            out[j] = np.corrcoef(x[ok], y[ok])[0, 1]
    return out


# Local standard time (hours east of UTC) of the clock groups used by the New Year check.
EET = ("FI", "EE", "LV", "LT", "RO", "BG", "GR", "CY")
WET = ("IS", "PT", "IE", "GB")


def clock_group(cc: str, lat: float, lon: float) -> tuple[str, int]:
    """Group of a station for the New Year check and its local standard time offset (hours east of UTC)."""
    if cc == "PT" and lon < -20:
        return "PT Azores", -1
    if cc == "PT" and lat < 34:
        return "PT Madeira", 0
    if cc == "ES" and lat < 30:
        return "ES Canarias", 0
    if cc in WET:
        return cc, 0
    return cc, 2 if cc in EET else 1


def time_evidence(points: pd.DataFrame, kept: dict[str, np.ndarray], lay: pd.DataFrame, meta: pd.DataFrame,
                  year: int, border_km: float = 150.0, control_km: float = 50.0) -> dict[str, Any]:
    """Clock checks on the label axis (offset 0), using only the timing of the readings.

    * metadata.csv: the Timezone values per country.
    * First labels: per clock group, how many files start at the 1 January 00:00 label, at 01:00, or later. A
      reporting year that starts at local midnight starts at label 1 - h (h = local standard offset) if the labels
      are UTC+1, at -h if they are UTC, at 0 if they are local time; labels before 00:00 are cut by the download.
    * New Year: per clock group, the median over stations of the 1 January labels 00-05 and the histogram of the
      label with the largest rise from the previous label (fireworks start at local midnight). Expected label of
      local midnight: 1 - h (labels UTC+1), -h (labels UTC), 0 (labels local time).
    * Neighbours: for station pairs in two countries (closer than border_km across the time-zone borders of
      BORDER_PAIRS, closer than control_km between countries in one zone, CONTROL_PAIRS), the lag L (hours) that
      maximises the correlation of hourly differences of a(t) and b(t - L); +L means the labels of the first country
      are L hours later for the same air. Expected across a border: 0 (one clock) or +-1 (local clocks); transport
      between the stations also shifts L.
    * Daily cycle (diurnal_phase): phase of each group's mean daily cycle, pair by pair (a diagnostic; its
      same-zone pairs show how far country differences alone move it).

    Returns:
        A JSON-ready record.
    """
    _, n_hours = year_hours(year)
    pts = points[points["station"].notna()]
    stations = sorted(set(pts["station"]))
    st_index = {s: i for i, s in enumerate(stations)}
    point_station = np.array([st_index.get(s, -1) if isinstance(s, str) else -1 for s in points["station"]])
    keep = (point_station[kept["point"]] >= 0) & (kept["label_h"] >= 0) & (kept["label_h"] < n_hours)
    sub = {k: v[keep] for k, v in kept.items()}
    sums, counts, _ = station_hours(point_station, sub, sub["label_h"], len(stations), n_hours)
    x = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    li = lay.set_index("station").loc[stations]
    lat, lon, cc = li["lat"].to_numpy(float), li["lon"].to_numpy(float), li["cc"].to_numpy()
    groups = [clock_group(c, a, o) for c, a, o in zip(cc, lat, lon)]
    grp = np.array([g for g, _ in groups])
    offset = dict(groups)
    rec: dict[str, Any] = {"timezone_in_metadata_csv": {
        c: sorted(set(g.str.rsplit("/", n=1).str[-1])) for c, g in meta.groupby("Countrycode")["Timezone"]}}
    # first labels
    fl = pts.assign(g=[grp[st_index[s]] for s in pts["station"]],
                    h=pts["first_label"].str[:13].map(lambda t, y=year: t[11:13] if t[:10] == f"{y}-01-01" else "later"))
    first: dict[str, Any] = {}
    for g, sub_g in fl.groupby("g"):
        first[g] = {"local_offset_h": offset[g], **{k: int(v) for k, v in sub_g["h"].value_counts().sort_index().items()}}
    rec["first_label_of_files"] = first
    # New Year
    ny: dict[str, Any] = {}
    for g in sorted(set(grp)):
        idx = np.flatnonzero(grp == g)
        block = x[idx, :6]
        n_fin = np.isfinite(block).sum(axis=0)
        if n_fin[1:].min() < 3:
            continue
        med = [float(np.round(np.median(col[np.isfinite(col)]), 1)) if np.isfinite(col).any() else None
               for col in block.T]
        rise = np.diff(block, axis=1)
        has = np.isfinite(rise).any(axis=1)
        jump = 1 + np.nanargmax(np.where(np.isfinite(rise[has]), rise[has], -np.inf), axis=1)
        h = offset[g]
        ny[g] = {"local_offset_h": h, "stations_with_label": n_fin.tolist(), "median_label_00_05": med,
                 "largest_rise_at_label": {str(int(k)): int(v) for k, v in zip(*np.unique(jump, return_counts=True))},
                 "expected_midnight_label": {"labels UTC+1": 1 - h, "labels UTC": -h, "labels local": 0}}
    rec["new_year_1_january"] = ny
    # neighbours
    d_km = haversine_m(lat, lon) / 1e3
    pairs: dict[str, Any] = {}
    for kind, plist, max_km in (("border", BORDER_PAIRS, border_km), ("control", CONTROL_PAIRS, control_km)):
        for a_cc, b_cc in plist:
            ia, ib = np.flatnonzero(cc == a_cc), np.flatnonzero(cc == b_cc)
            if not ia.size or not ib.size:
                continue
            dd = d_km[np.ix_(ia, ib)]
            sel = np.argwhere(dd < max_km)
            best, curves = [], []
            for p, q in sel:
                c = _lag_corr(x[ia[p]], x[ib[q]])
                if np.isfinite(c).all():
                    best.append(int(LAGS[np.argmax(c)]))
                    curves.append(c)
            if not best:
                pairs[f"{a_cc}-{b_cc}"] = {"kind": kind, "max_km": max_km, "pairs": 0}
                continue
            mean_c = np.mean(curves, axis=0)
            pairs[f"{a_cc}-{b_cc}"] = {
                "kind": kind, "max_km": max_km, "pairs": len(best),
                "median_km": float(np.median(dd[sel[:, 0], sel[:, 1]])),
                "best_lag_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(best, return_counts=True))},
                "median_best_lag": float(np.median(best)), "argmax_of_mean_curve": int(LAGS[np.argmax(mean_c)]),
                "mean_corr_by_lag": dict(zip(map(str, LAGS.tolist()), np.round(mean_c, 4).tolist())),
            }
    rec["neighbour_lags"] = {"lag_sign": "+L: labels of the first country are L h later", "pairs": pairs}
    rec["diurnal_phase"] = diurnal_phase(x, grp, lon, offset)
    return rec


def _phase_shift(pa_: np.ndarray, pb: np.ndarray) -> float:
    """Shift s (hours) with pa(h) ~ pb(h - s) for two 24-hour profiles (circular, parabolic peak refinement)."""
    za, zb = (pa_ - pa_.mean()) / pa_.std(), (pb - pb.mean()) / pb.std()
    ks = np.arange(-4, 5)
    c = np.array([np.mean(za * np.roll(zb, k)) for k in ks])
    j = int(np.argmax(c))
    if 0 < j < ks.size - 1:
        den = c[j - 1] - 2 * c[j] + c[j + 1]
        return float(ks[j] + (0.5 * (c[j - 1] - c[j + 1]) / den if den != 0 else 0.0))
    return float(ks[j])


def diurnal_phase(x: np.ndarray, grp: np.ndarray, lon: np.ndarray, offset: dict[str, int]) -> dict[str, Any]:
    """Phase of the mean daily cycle of each clock group on the label axis, compared pair by pair.

    Each station's series is divided by its mean; a group's profile is the mean over its stations and days of the
    label hours 00-23. For a pair (a, b) the shift s has profile_a(h) ~ profile_b(h - s) (s > 0: a later). Human
    activity follows the local clock and meteorology the sun, so with one clock for all labels s lies between
    o_b - o_a (activity) and (lon_b - lon_a) / 15 (sun); with each country's local clock it lies between 0 and
    (lon_b - lon_a) / 15 + o_a - o_b. o is the local standard offset, lon the groups' mean longitude.
    """
    fin = np.isfinite(x)
    cnt = fin.sum(axis=1, keepdims=True)
    norm = x / np.where(cnt > 0, np.where(fin, x, 0.0).sum(axis=1, keepdims=True) / np.maximum(cnt, 1), np.nan)
    hod = np.arange(x.shape[1]) % 24
    prof: dict[str, np.ndarray] = {}
    mlon: dict[str, float] = {}
    for g in sorted(set(grp)):
        idx = np.flatnonzero(grp == g)
        if idx.size < 3:
            continue
        sub = norm[idx]
        prof[g] = np.array([np.mean(v[np.isfinite(v)]) for v in (sub[:, hod == h] for h in range(24))])
        mlon[g] = float(np.mean(lon[idx]))
    out: dict[str, Any] = {}
    for a, b in PHASE_PAIRS:
        if a not in prof or b not in prof:
            continue
        sun = (mlon[b] - mlon[a]) / 15.0
        one = sorted([offset[b] - offset[a], sun])
        local = sorted([0.0, sun + offset[a] - offset[b]])
        out[f"{a} vs {b}"] = {"shift_h": round(_phase_shift(prof[a], prof[b]), 2),
                              "expected_one_clock": [round(v, 2) for v in one],
                              "expected_local_clocks": [round(v, 2) for v in local]}
    return {"pairs": out, "profiles": {g: np.round(p, 3).tolist() for g, p in prof.items()}}


# ----------------------------------------------------------------------------- outputs


def _digest_dir(paths: list[Path]) -> str:
    """sha256 over the lines '<file name> <sha256>' of the given files, in name order."""
    import hashlib

    h = hashlib.sha256()
    for p in sorted(paths, key=lambda q: q.name):
        h.update(f"{p.name} {sha256(p)}\n".encode())
    return h.hexdigest()


def prepare_year(dl_dir: Path, year: int, offset_h: int, id_style: str, with_evidence: bool = True
                 ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Clean one year (rules in the module docstring).

    Args:
        dl_dir: data/dl_eea_e23.
        year: 2024 or 2025.
        offset_h: Hours subtracted from the Start label to get UTC.
        id_style: "numeric" or "alpha" (station_table).
        with_evidence: Also run time_evidence (the clock checks) and store it in the meta.

    Returns:
        (arrays for the .npz, provenance for the .meta.json).
    """
    pq_dir = dl_dir / f"unz_{year}" / "E1a"
    meta_csv = dl_dir / "metadata.csv"
    layer_paths = sorted(dl_dir.glob("stations_layer_p*.json"))
    points, kept, read_counts = read_points(pq_dir, year)
    meta = read_metadata(meta_csv)
    lay, links = read_layer(layer_paths)
    points, tiers = assign_stations(points, meta, lay, links)
    arrays, counts, kst = build_year(points, kept, read_counts, lay, meta, year, offset_h, id_style)
    start, n_hours = year_hours(year)
    first = points["first_label"].str[:16].value_counts()
    last = points["last_label"].str[:16].value_counts()
    time_rec: dict[str, Any] = {
        "conclusion": (f"Start is the hour beginning (End - Start = 1 h in every row); the labels are one clock for "
                       f"all countries, UTC+{offset_h:02d} without daylight saving; UTC = label - {offset_h} h. "
                       "Evidence: plan/E23_worker_clean.md section 2 and the fields below."),
        "label_utc_offset_h": offset_h,
        "utc_axis": f"{start} to {start + np.timedelta64(n_hours - 1, 'h')} UTC, {n_hours} hours",
        "end_minus_start_not_1h_rows": int(read_counts["kind"]),
        "first_label_of_files_top": {k: int(v) for k, v in first.head(5).items()},
        "last_label_of_files_top": {k: int(v) for k, v in last.head(5).items()},
        "latest_label_in_files": str(points["last_label"].max())[:16],
    }
    if with_evidence:
        time_rec["evidence"] = time_evidence(points, kept, lay, meta, year)
    inputs = [dl_dir / f"eea_e1a_pm25_hour_{year}.zip", meta_csv, *layer_paths]
    files = sorted(pq_dir.glob("*.parquet"))
    per_cc = kst["cc"].value_counts()
    meta_out: dict[str, Any] = {
        "dataset": f"eea_pm25_{year}",
        "sources": {
            "what": ("European Environment Agency (EEA), Air Quality Download Service, E1a verified data, PM2.5, "
                     f"hourly, {year}; station metadata metadata.csv and the EEA station layer; CC BY 4.0, "
                     "EEA acknowledged as the source"),
            **{_rel(p): sha256(p) for p in inputs},
            f"{_rel(pq_dir)} ({len(files)} parquet files; sha256 over '<name> <sha256>' lines)": _digest_dir(files),
        },
        "code_sha256": {_rel(CODE_DIR / "prepare_e23_eea.py"): sha256(CODE_DIR / "prepare_e23_eea.py"),
                        _rel(CODE_DIR / "prepare_e6.py"): sha256(CODE_DIR / "prepare_e6.py")},
        "rules": {
            "design": "plan/E23_design.md section 1; otherwise the AQS rules (data/clean/aqs_pm25.meta.json)",
            "kind": f"Pollutant {POLLUTANT}, AggType {AGG_TYPE!r}, End - Start = 1 h",
            "validity": list(VALID_CODES), "drop_verification": list(DROP_VERIFICATION), "unit": UNIT,
            "min_value": AQS_MIN_VALUE, "max_value": None,
            "time": f"UTC hours of {year} (Start label - {offset_h} h)",
            "station": f"EEA station layer station of each sampling point, tiers {list(TIERS)}",
            "coordinates": "metadata.csv, else the EEA station layer (WGS84); none -> dropped",
            "region": f"{LAT_RANGE[0]} <= lat <= {LAT_RANGE[1]}, {LON_RANGE[0]} <= lon <= {LON_RANGE[1]}",
            "site_hour": "mean over the station's sampling points", "min_valid_share": MIN_VALID_SHARE,
            "sites_sharing_a_location": "counted, not merged (AQS)", "units": "ug/m3",
            "ids": ("numeric: <country number>-<station rank>, SS-CCC-NNNN, read by e13_admin.admin_units"
                    if id_style == "numeric" else "alpha: <ISO code><EoI code>"),
            "country_number": COUNTRY_NUMBER if id_style == "numeric" else None,
            "location_setting": "metadata.csv AirQualityStationArea of the station's EoI code ('' if absent)",
            "n_poc": "sampling points of the station with kept rows",
        },
        "counts": {**counts, "codes": read_counts["codes"], "station_tiers": tiers,
                   "stations_per_country": {k: int(v) for k, v in per_cc.sort_index().items()}},
        "time": time_rec,
        "stations": [{"id": r.id, "cc": r.cc, "station": r.station, "eoi": r.eoi, "name": r.name,
                      "n_poc": int(r.n_poc), "area": r.area} for r in kst.itertuples(index=False)],
    }
    return arrays, meta_out


def nearest_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Distance (km) from every site to the nearest other site."""
    d = haversine_m(lat, lon) / 1e3
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def summary(npz_path: Path, meta_path: Path) -> dict[str, Any]:
    """Metadata of one cleaned year (no values are used beyond the valid mask).

    Returns:
        Station count, hours, valid share, stations per country, nearest-station distance, the layer station ids.
    """
    with np.load(npz_path, allow_pickle=False) as z:
        ids, valid, lat, lon = z["ids"], z["valid"], z["lat"], z["lon"]
    m = json.loads(meta_path.read_text())
    st = pd.DataFrame(m["stations"])
    if not np.array_equal(st["id"].to_numpy().astype(str), ids):
        raise ValueError(f"{meta_path}: station list differs from the npz ids")
    per = st["cc"].value_counts().sort_index().sort_values(ascending=False, kind="stable")
    return {"sites": int(ids.size), "hours": int(valid.shape[0]), "valid_share": float(valid.mean()),
            "per_cc": {str(k): int(v) for k, v in per.items()}, "countries": int(per.size),
            "countries_ge5": int((per >= 5).sum()), "nn_median_km": float(np.median(nearest_km(lat, lon))),
            "stations": set(st["station"]), "empty_hours": int((valid.sum(axis=1) == 0).sum())}


def write_readme(out_dir: Path, years: list[int]) -> None:
    """Write out_dir/README.md with the metadata of each cleaned year (station counts, never readings)."""
    s = {y: summary(out_dir / f"eea_pm25_{y}.npz", out_dir / f"eea_pm25_{y}.meta.json") for y in years}
    metas = {y: json.loads((out_dir / f"eea_pm25_{y}.meta.json").read_text()) for y in years}
    off = metas[years[0]]["time"]["label_utc_offset_h"]
    lines = [
        "# E23 confirmation data: EEA hourly PM2.5, 2024 and 2025 (metadata only)",
        "",
        ("These two years are held out for the pre-registered external confirmation (plan/E23_design.md). No "
         "prediction, calibration, residual or coverage has been computed on them; only the station list, the "
         "validity mask and the time axis are summarised here. They must not be used to try methods before the "
         "method and the predictions are frozen."),
        "",
        ("Produced by `code/prepare_e23_eea.py` from the EEA Air Quality Download Service (E1a verified data, PM2.5, "
         "hourly; CC BY 4.0, source: European Environment Agency) with the rules of plan/E23_design.md section 1 and, "
         "where it is silent, those of the AQS set (`data/clean/aqs_pm25.meta.json`); counts of every step are in "
         "`eea_pm25_<year>.meta.json`. Arrays, keys and dtypes are those of `data/clean_e17/aqs_pm25_2024.npz`."),
        "",
        (f"Region: {LAT_RANGE[0]:g} <= lat <= {LAT_RANGE[1]:g} and {LON_RANGE[0]:g} <= lon <= {LON_RANGE[1]:g} "
         "(continental Europe). The western edge was moved from -25 to -11 on 2026-11-17, before any prediction "
         "(plan/E23_design.md section 1.1 item 4), which removes Iceland, the only stations of the old box west of "
         "-11; overseas departments and Atlantic islands were outside both boxes."),
        "",
        (f"Time: UTC hour beginnings; the files' Start labels are one clock, UTC+{off:02d}, for every country (the "
         "evidence is in the meta.json `time` block). The download service cut the last day of each year: there is "
         "no row with a label on 31 December, so the last UTC hours of each year have no reading at all."),
        "",
        ("Station ids are `<country number>-<station rank>` (SS-CCC-NNNN) so that the frozen "
         "`e13_admin.admin_units` reads the country as the first two characters; the numbers are in the meta.json "
         "`rules.country_number` and the station map in its `stations` block."),
        "",
        "| | " + " | ".join(str(y) for y in years) + " |",
        "|---|" + "---|" * len(years),
        "| stations | " + " | ".join(f"{s[y]['sites']:,}" for y in years) + " |",
        "| UTC hours | " + " | ".join(f"{s[y]['hours']:,}" for y in years) + " |",
        "| hours without any reading (31 December, cut by the download) | "
        + " | ".join(str(s[y]["empty_hours"]) for y in years) + " |",
        "| valid share | " + " | ".join(f"{s[y]['valid_share']:.4f}" for y in years) + " |",
        "| countries with a station | " + " | ".join(str(s[y]["countries"]) for y in years) + " |",
        "| countries with >= 5 stations | " + " | ".join(str(s[y]["countries_ge5"]) for y in years) + " |",
        "| median distance to nearest other station (km) | "
        + " | ".join(f"{s[y]['nn_median_km']:.2f}" for y in years) + " |",
        "",
    ]
    for a_i, a in enumerate(years):
        for b in years[a_i + 1:]:
            lines.append(f"Stations in both {a} and {b}: {len(s[a]['stations'] & s[b]['stations']):,}.")
    lines += ["", "## Stations per country", "",
              "| country | code | number | " + " | ".join(str(y) for y in years) + " |",
              "|---|---|---|" + "---|" * len(years)]
    codes = sorted(set().union(*(s[y]["per_cc"] for y in years)), key=lambda k: (-s[years[0]]["per_cc"].get(k, 0), k))
    for k in codes:
        lines.append(f"| {COUNTRY_NAME.get(k, k)} | {k} | {COUNTRY_NUMBER.get(k, '')} | "
                     + " | ".join(str(s[y]["per_cc"].get(k, 0)) for y in years) + " |")
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines))


def write_pipeline(out_dir: Path, pipe_dir: Path, years: list[int]) -> None:
    """Byte copies data_e23/eea<year>/clean/aqs_pm25.npz (+ .meta.json) and data_e23/README.md."""
    rows = []
    for y in years:
        dst = pipe_dir / f"eea{y}" / "clean"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_dir / f"eea_pm25_{y}.npz", dst / "aqs_pm25.npz")
        shutil.copyfile(out_dir / f"eea_pm25_{y}.meta.json", dst / "aqs_pm25.meta.json")
        if sha256(dst / "aqs_pm25.npz") != sha256(out_dir / f"eea_pm25_{y}.npz"):
            raise OSError(f"copy of {y} differs")
        rows.append(f"| `eea{y}/` | {y} | **real EEA readings** (held out) | byte copy of "
                    f"`data/clean_e23/eea_pm25_{y}.npz` (+ its meta.json) | {sha256(dst / 'aqs_pm25.npz')} |")
    text = [
        "# data_e23: data directories of the E23 external confirmation (EEA hourly PM2.5, 2024 and 2025)",
        "",
        ("**These are EEA data, not US EPA AQS data.** Source: European Environment Agency (EEA), Air Quality "
         "Download Service, E1a verified data, PM2.5, hourly (CC BY 4.0, EEA acknowledged as the source). Cleaned by "
         "`code/prepare_e23_eea.py`; metadata in `data/clean_e23/README.md`; design in plan/E23_design.md."),
        "",
        "| directory | year | readings | source | sha256 of clean/aqs_pm25.npz |",
        "|---|---|---|---|---|",
        *rows,
        "",
        ("**Why the dataset name stays `aqs_pm25`.** The drivers and the split scripts take every setting by dataset "
         "name (`e12_splits.DEFAULT_DEPLOYS`, `e13_admin.ADMIN_RULES`, the ranges in `cloud/make_jobs.py`, the E6 "
         "registration in `uk_e6`) and read `<data-dir>/clean/<name>.npz`. Keeping the name and giving each year its "
         "own data directory (`--data-dir data_e23/eea2024`) makes every AQS setting apply unchanged, and no frozen "
         "code is edited (as E17 did for the AQS years, data_e17/README.md). The administrative unit is the country: "
         "the ids are `SS-CCC-NNNN` with SS the country number of `rules.country_number` in the meta.json (not a US "
         "state code; numbers 57-98 avoid every state code of aqs_sites.csv), so `e13_admin.admin_units` splits by "
         "country unchanged. Any AQS-specific lookup by state code (for example the state names of "
         "`e17_conf_predict.state_names`) does not apply to these directories."),
        "",
        ("**Held out.** Until the E23 method and predictions are frozen (plan/E23_design.md section 3), no prediction, "
         "calibration, residual or coverage may be computed on these readings. Only the coordinates, ids, validity "
         "mask and time axis may be used (splits, masks, geometry)."),
        "",
    ]
    (pipe_dir / "README.md").write_text("\n".join(text))


def main() -> None:
    """Clean the requested years into data/clean_e23 (and, with --pipeline-dir, the pipeline copies)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--years", nargs="*", type=int, default=[2024, 2025])
    parser.add_argument("--offset-h", type=int, default=LABEL_UTC_OFFSET_H)
    parser.add_argument("--id-style", choices=("numeric", "alpha"), default="numeric")
    parser.add_argument("--readme", action="store_true", help="write data/clean_e23/README.md afterwards")
    parser.add_argument("--pipeline-dir", type=Path, default=None, help="also write <dir>/eea<year>/clean/aqs_pm25.*")
    parser.add_argument("--evidence-only", type=Path, default=None,
                        help="only write the clock checks of each year to this JSON file (no data output)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data_dir = args.data_dir.resolve()
    dl_dir = data_dir / "dl_eea_e23"
    if args.evidence_only is not None:
        rec = {}
        for year in args.years:
            points, kept, _ = read_points(dl_dir / f"unz_{year}" / "E1a", year)
            meta = read_metadata(dl_dir / "metadata.csv")
            lay, links = read_layer(sorted(dl_dir.glob("stations_layer_p*.json")))
            points, tiers = assign_stations(points, meta, lay, links)
            rec[str(year)] = {"tiers": tiers, **time_evidence(points, kept, lay, meta, year)}
        args.evidence_only.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        logger.info("clock checks -> %s", args.evidence_only)
        return
    out_dir = data_dir / "clean_e23"
    out_dir.mkdir(parents=True, exist_ok=True)
    for year in args.years:
        arrays, meta_out = prepare_year(dl_dir, year, args.offset_h, args.id_style)
        out = out_dir / f"eea_pm25_{year}.npz"
        np.savez_compressed(out, **arrays)
        meta_out["output_sha256"] = sha256(out)
        (out_dir / f"eea_pm25_{year}.meta.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False))
        v, ok = arrays["values"], arrays["valid"]
        logger.info("eea_pm25_%d: %d hours x %d stations, valid share %.3f, sha256 %s -> %s", year, v.shape[0],
                    v.shape[1], ok.mean(), meta_out["output_sha256"][:12], out)
    if args.readme:
        write_readme(out_dir, sorted(args.years))
    if args.pipeline_dir is not None:
        write_pipeline(out_dir, (ROOT / args.pipeline_dir) if not args.pipeline_dir.is_absolute()
                       else args.pipeline_dir, sorted(args.years))


if __name__ == "__main__":
    main()
