"""Tests of code/prepare_e23_eea.py (EEA hourly PM2.5 2024/2025, E23 confirmation data).

* test_year_hours: 8,784 UTC hours in 2024, 8,760 in 2025.
* test_country_numbers: two digits, ascending with the ISO code, matching e13_admin's SS-CCC-NNNN pattern, and never
  a state code of data/raw_aqs/aqs_sites.csv.
* test_prefix_station and test_lag_corr_sign: the id-prefix rule and the sign of the neighbour lag.
* test_rules_on_synthetic_year: hand-made parquet files, metadata.csv and station layer for 2024 with one case per
  rule: Validity -1/-99 out and 2/3 in; Verification 3 out; unit mg.m-3 out; -10.5 out, -9 in; Pollutant 5, AggType
  day and a 2-hour interval out; label 2024-01-01 00:00 out (UTC 2023-12-31 23:00) and label 2025-01-01 00:00 in as
  UTC hour 8,783; the five station tiers; a sampling point without a station out; two sampling points of one station
  averaged (n_poc 2); Canarias (lat 28) and Iceland (lon -22) out, a station on the western edge (lon -11) in;
  4,392 of 8,784 hours kept, 4,391 dropped; ids
  sorted and of the SS-CCC-NNNN form; keys and dtypes of data/clean_e17/aqs_pm25_2024.npz.
* test_region_box: the box of plan/E23_design.md 1.1 item 4 (34-72 N, 11 W-45 E).
* test_conflicting_tiers: metadata.csv and the layer link naming different stations raise.
* test_written_files: data/clean_e23 outputs (when present) have the AQS layout, their sha256 is in the meta.json,
  and the data_e23 pipeline copies are byte-identical.

Run from the project root (pyarrow only from the uv cache, offline):
    uv run --offline --no-project --python 3.12 --with pyarrow --with pandas --with numpy --with scipy \
    --with pytest python -I -m pytest code/tests/test_prepare_e23_eea.py -q
"""

from __future__ import annotations

import csv
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import prepare_e23_eea as pe

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

ADMIN_RE = re.compile(r"^\d{2}-\d{3}-\d{4}$")  # e13_admin._AQS_ID_RE
META_HEADER = ("Countrycode\tTimezone\tNamespace\tAirQualityNetwork\tAirQualityStation\tAirQualityStationEoICode\t"
               "AirQualityStationNatCode\tSamplingPoint\tSamplingProcess\tSample\tAirPollutantCode\tAirPollutant\t"
               "Projection\tLongitude\tLatitude\tAltitude\tMeasurementType\tMeasurementMethod\tAirQualityStationType\t"
               "AirQualityStationArea\tEquivalenceDemonstrated\tMeasurementEquipment\tInletHeight\tBuildingDistance\t"
               "KerbDistance")
T0 = np.datetime64("2024-01-01T00", "h")


def _write_point(path: Path, sp: str, labels: list[int], values: list[float], **cols: list) -> None:
    """One sampling-point parquet file in the EEA schema; labels are hours from the 2024-01-01 00:00 label."""
    n = len(labels)
    start = (T0 + np.asarray(labels, dtype=np.int64) * np.timedelta64(1, "h")).astype("datetime64[ns]")
    span = np.asarray(cols.get("span", [1] * n), dtype=np.int64)
    end = start + span * np.timedelta64(1, "h")
    table = pa.table({
        "Samplingpoint": pa.array([sp] * n, pa.string()),
        "Pollutant": pa.array(cols.get("pollutant", [6001] * n), pa.int32()),
        "Start": pa.array(start, pa.timestamp("ns")), "End": pa.array(end, pa.timestamp("ns")),
        "Value": pa.array([Decimal(repr(float(v))) for v in values], pa.decimal128(38, 18)),
        "Unit": pa.array(cols.get("unit", ["ug.m-3"] * n), pa.string()),
        "AggType": pa.array(cols.get("agg", ["hour"] * n), pa.string()),
        "Validity": pa.array(cols.get("validity", [1] * n), pa.int32()),
        "Verification": pa.array(cols.get("verification", [1] * n), pa.int32()),
        "ResultTime": pa.array(start, pa.timestamp("ns")),
        "DataCapture": pa.array([None] * n, pa.decimal128(38, 18)),
        "FkObservationLog": pa.array(["x"] * n, pa.string()),
    })
    pq.write_table(table, path)


def _layer_feature(station: str, cc: str, eoi: str, lat: float, lon: float, link: str | None = None) -> dict:
    pop = f'<a href="https://h/airquality-p-e1a/{cc}/{link}" >PM2.5</a>' if link else "<p>none</p>"
    return {"attributes": {"AirQualityStation": station, "CountryCode": cc, "AirQualityStationEoICode": eoi,
                           "AQStationName": station, "stationClass": 1, "PopupInfo": pop},
            "geometry": {"x": lon, "y": lat}}


def _meta_row(cc: str, station: str, eoi: str, nat: str, sp: str, area: str) -> str:
    vals = {"Countrycode": cc, "Timezone": "http://dd.eionet.europa.eu/vocabulary/aq/timezone/UTC+01",
            "AirQualityStation": station, "AirQualityStationEoICode": eoi, "AirQualityStationNatCode": nat,
            "SamplingPoint": sp, "AirPollutantCode": "http://dd.eionet.europa.eu/vocabulary/aq/pollutant/6001",
            "Longitude": "nan", "Latitude": "nan",
            "AirQualityStationArea": f"http://dd.eionet.europa.eu/vocabulary/aq/areaclassification/{area}"}
    return "\t".join(vals.get(h, "") for h in META_HEADER.split("\t"))


def _synthetic(dl: Path, conflict: bool = False) -> None:
    """A tiny download directory for 2024 (see the module docstring for the cases)."""
    pq_dir = dl / "unz_2024" / "E1a"
    pq_dir.mkdir(parents=True)
    full = list(range(1, 8785))  # labels 01:00 .. 2025-01-01 00:00 = UTC hours 0 .. 8783
    _write_point(pq_dir / "dea1.parquet", "DE/SPO.DE_A_PM2_dataGroup1", [0, *full], [10.0] * 8785)
    _write_point(pq_dir / "dea2.parquet", "DE/SPO.DE_A_PM2_dataGroup2", full[:100], [20.0] * 100)
    bad = {1: ("validity", -1), 2: ("validity", -99), 3: ("validity", 2), 4: ("validity", 3),
           5: ("verification", 3), 6: ("unit", "mg.m-3"), 9: ("pollutant", 5), 10: ("agg", "day"), 11: ("span", 2)}
    cols = {"validity": [1] * 8784, "verification": [1] * 8784, "unit": ["ug.m-3"] * 8784, "pollutant": [6001] * 8784,
            "agg": ["hour"] * 8784, "span": [1] * 8784}
    vals = [5.0] * 8784
    for label, (col, v) in bad.items():
        cols[col][label - 1] = v
    vals[6] = -10.5  # label 7
    vals[7] = -9.0  # label 8
    _write_point(pq_dir / "fr.parquet", "FR/SPO-FR01_6001", full, vals, **cols)
    _write_point(pq_dir / "es.parquet", "ES/SP_28079004_9_A", full, [7.0] * 8784)
    _write_point(pq_dir / "cz.parquet", "CZ/SPO.CZ_ABCDA_PM2_5_1", full[:4392], [3.0] * 4392)
    _write_point(pq_dir / "pl.parquet", "PL/SPO-PL01_06001_100", full[:4391], [3.0] * 4391)
    _write_point(pq_dir / "can.parquet", "ES/SPO-ES9_06001_100", full, [1.0] * 8784)
    _write_point(pq_dir / "is.parquet", "IS/SPO-IS01_06001_100", full, [2.0] * 8784)
    _write_point(pq_dir / "ie.parquet", "IE/SPO-IE01_06001_100", full, [6.0] * 8784)
    _write_point(pq_dir / "se.parquet", "SE/SPO-XX99_1", full, [4.0] * 8784)
    feats = [
        _layer_feature("STA.DE_A", "DE", "DEA0001", 50.0, 10.0, link="dea1.parquet"),
        _layer_feature("STA.DE_B", "DE", "DEB0001", 51.0, 11.0),
        _layer_feature("STA-FR02", "FR", "FR02", 46.0, 3.0, link="fr.parquet" if conflict else None),
        _layer_feature("STA-FR01", "FR", "FR01", 45.0, 2.0),
        _layer_feature("STA_ES0001A", "ES", "ES0001A", 40.0, -3.0),
        _layer_feature("STA-ES9", "ES", "ES9", 28.0, -15.0),
        _layer_feature("STA.CZ_ABCD", "CZ", "CZ0ABCD", 50.0, 15.0),
        _layer_feature("STA-PL01", "PL", "PL01", 52.0, 20.0),
        _layer_feature("STA-IS01", "IS", "IS01", 64.0, -22.0),
        _layer_feature("STA-IE01", "IE", "IE01", 53.0, -11.0),
    ]
    (dl / "stations_layer_p1.json").write_text(json.dumps({"features": feats}))
    rows = [META_HEADER,
            _meta_row("FR", "STA-FR01", "FR01", "x1", "SPO-FR01_6001", "urban"),
            _meta_row("ES", "STA-ES0001A", "ES0001A", "28079004", "SPO-ES0001A_6001", "suburban")]
    (dl / "metadata.csv").write_text("\n".join(rows) + "\n")
    (dl / "eea_e1a_pm25_hour_2024.zip").write_bytes(b"zip placeholder")


def test_year_hours() -> None:
    assert pe.year_hours(2024)[1] == 8784 and pe.year_hours(2025)[1] == 8760


def test_country_numbers() -> None:
    codes = sorted(pe.COUNTRY_NUMBER)
    nums = [pe.COUNTRY_NUMBER[c] for c in codes]
    assert nums == sorted(nums) and len(set(nums)) == len(nums) and all(re.fullmatch(r"\d{2}", n) for n in nums)
    assert all(ADMIN_RE.match(f"{n}-000-0001") for n in nums)
    sites = ROOT / "data" / "raw_aqs" / "aqs_sites.csv"
    if sites.exists():
        with sites.open(newline="", encoding="utf-8", errors="replace") as fh:
            state_codes = {r["State Code"].strip() for r in csv.DictReader(fh)}
        assert not set(nums) & state_codes


def test_prefix_station() -> None:
    ids = {"STA.DE_DEBB021", "STA.01.0001", "STA-FI01004", "STA_NO0095A"}
    assert pe._prefix_station("SPO.DE_DEBB021_PM2_dataGroup1", ids) == "STA.DE_DEBB021"
    assert pe._prefix_station("SPO.01.0001.65188.6001.1", ids) == "STA.01.0001"
    assert pe._prefix_station("SPO-FI01004_06001_100", ids) == "STA-FI01004"
    assert pe._prefix_station("SPO_NO0095A_6001_933", ids) == "STA_NO0095A"
    assert pe._prefix_station("SP_04013004_9_49", ids) is None


def test_lag_corr_sign() -> None:
    rng = np.random.default_rng(0)
    b = np.cumsum(rng.normal(size=3000))
    a = np.concatenate([[np.nan], b[:-1]])  # a's label t carries b's air of t - 1: a's labels are 1 h later
    assert pe.LAGS[np.argmax(pe._lag_corr(a, b))] == 1
    assert pe.clock_group("ES", 28.1, -15.4) == ("ES Canarias", 0)
    assert pe.clock_group("FI", 60.0, 25.0) == ("FI", 2)


def test_rules_on_synthetic_year(tmp_path: Path) -> None:
    _synthetic(tmp_path)
    arrays, meta = pe.prepare_year(tmp_path, 2024, offset_h=1, id_style="numeric", with_evidence=False)
    n = meta["counts"]
    assert (n["not_valid"], n["not_verified"], n["unit"], n["below_min"], n["kind"]) == (2, 1, 1, 1, 3)
    assert n["outside_year"] == 1 and n["no_station"] == 8784 and n["sampling_points_without_station"] == 1
    assert n["stations_outside_region"] == 2
    assert sorted(r["eoi"] for r in n["outside_region_stations"]) == ["ES9", "IS01"]
    tiers = n["station_tiers"]["first_tier"]
    assert tiers == {"metadata": 1, "layer_link": 1, "id_prefix": 5, "es_national_code": 1, "cz_station_code": 1,
                     "none": 1}
    st = pd.DataFrame(meta["stations"])
    # PL (4,391 h) dropped, CZ (4,392 h) kept; IS (lon -22) outside the box, IE on its western edge (lon -11) inside
    assert st["cc"].tolist() == ["CZ", "DE", "ES", "FR", "IE"]
    ids = arrays["ids"]
    assert all(ADMIN_RE.match(i) for i in ids) and list(ids) == sorted(ids)
    assert ids[1].startswith("67-") and ids[2] == "70-000-0002"  # ES: 'STA-ES9' < 'STA_ES0001A'
    v, ok = arrays["values"], arrays["valid"]
    assert v.shape == (8784, 5) and v.dtype == np.float32 and ok.dtype == bool
    de = 1
    assert ok[:, de].all() and v[0, de] == pytest.approx(15.0) and v[100, de] == pytest.approx(10.0)
    assert v[8783, de] == pytest.approx(10.0)  # label 2025-01-01 00:00 is UTC 2024-12-31 23:00
    assert arrays["n_poc"].tolist() == [1, 2, 1, 1, 1]
    fr = 3
    assert ok[:12, fr].tolist() == [False, False, True, True, False, False, False, True, False, False, False, True]
    assert v[7, fr] == pytest.approx(-9.0) and v[0, fr] == 0.0
    assert ok[:, 0].sum() == 4392 and arrays["location_setting"][fr] == "urban"
    assert arrays["location_setting"][2] == "suburban"
    assert arrays["t_ns"][0] == np.datetime64("2024-01-01T00", "ns").astype(np.int64)
    assert np.all(np.diff(arrays["t_ns"]) == 3_600_000_000_000)
    ref = ROOT / "data" / "clean_e17" / "aqs_pm25_2024.npz"
    if ref.exists():
        with np.load(ref, allow_pickle=False) as z:
            assert list(arrays) == z.files
            for k in z.files:
                assert arrays[k].dtype.kind == z[k].dtype.kind and arrays[k].ndim == z[k].ndim
                if arrays[k].dtype.kind != "U":
                    assert arrays[k].dtype == z[k].dtype
    _, meta_a = pe.prepare_year(tmp_path, 2024, offset_h=1, id_style="alpha", with_evidence=False)
    assert [s["id"] for s in meta_a["stations"]] == ["CZCZ0ABCD", "DEDEA0001", "ESES0001A", "FRFR01", "IEIE01"]


def test_region_box() -> None:
    assert pe.LAT_RANGE == (34.0, 72.0) and pe.LON_RANGE == (-11.0, 45.0)


def test_conflicting_tiers(tmp_path: Path) -> None:
    _synthetic(tmp_path, conflict=True)
    with pytest.raises(ValueError, match="disagree"):
        pe.prepare_year(tmp_path, 2024, offset_h=1, id_style="numeric", with_evidence=False)


@pytest.mark.parametrize("year,hours", [(2024, 8784), (2025, 8760)])
def test_written_files(year: int, hours: int) -> None:
    out = ROOT / "data" / "clean_e23" / f"eea_pm25_{year}.npz"
    if not out.exists():
        pytest.skip("cleaned file not written yet")
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert pe.sha256(out) == meta["output_sha256"]
    with np.load(out, allow_pickle=False) as z:
        assert z.files == ["values", "valid", "lat", "lon", "ids", "t_ns", "n_poc", "location_setting"]
        assert z["values"].shape == (hours, meta["counts"]["sites"]) and z["values"].dtype == np.float32
        assert all(ADMIN_RE.match(str(i)) for i in z["ids"])
    copy = ROOT / "data_e23" / f"eea{year}" / "clean" / "aqs_pm25.npz"
    assert copy.read_bytes() == out.read_bytes()
    assert copy.with_suffix(".meta.json").read_bytes() == out.with_suffix(".meta.json").read_bytes()
