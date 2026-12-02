"""Tests of code/prepare_e17.py (AQS hourly PM2.5 of other years, E17 confirmation data).

* test_year_hours: 8,760 GMT hours in 2023, 8,784 in the leap year 2024.
* test_rules_on_hand_made_file: a hand-made hourly file for 2024 with one row per rule (method 236/238 out, 736 in;
  Alaska, Puerto Rico and Mexico out; -10.5 out, -9 in; 2023-12-31 23:00 and 2025-01-01 00:00 GMT out, 2024-12-31
  23:00 in as hour 8,783; two POC averaged; a site with 4,392 of 8,784 hours kept, one with 4,391 dropped).
* test_2023_identical: the 2023 raw file through prepare_e17 gives arrays equal, value for value and dtype for dtype,
  to data/clean/aqs_pm25.npz, and the same counts and rules as data/clean/aqs_pm25.meta.json (the evidence that the
  rules are those of prepare_e6, one for one). Skipped when the 2.6 GB raw file is absent; takes a few minutes.
* test_new_years_load: data/clean_e17/aqs_pm25_<year>.npz are read by the gate-1 / e7_common loader (reading only).

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_prepare_e17.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import prepare_e17 as pe

HEADER = ("State Code,County Code,Site Num,Parameter Code,POC,Latitude,Longitude,Datum,Parameter Name,Date Local,"
          "Time Local,Date GMT,Time GMT,Sample Measurement,Units of Measure,MDL,Uncertainty,Qualifier,Method Type,"
          "Method Code,Method Name,State Name,County Name,Date of Last Change")


def _row(state: str, site: str, poc: str, date: str, time: str, value: float, method: str = "736") -> str:
    return (f"{state},001,{site},88101,{poc},40.0,-100.0,WGS84,PM2.5,{date},{time},{date},{time},{value},"
            f"ug/m3,0.1,,,FEM,{method},x,S,C,2025-01-01")


def test_year_hours() -> None:
    assert pe.year_hours(2023) == (np.datetime64("2023-01-01T00", "h"), 8760)
    assert pe.year_hours(2024) == (np.datetime64("2024-01-01T00", "h"), 8784)
    assert pe.year_hours(2022)[1] == 8760


def test_rules_on_hand_made_file(tmp_path: Path) -> None:
    rows = [HEADER]
    # site 06-001-0001: hours 0..4391 valid (4,392 = half of 8,784: kept); hour 0 has two POC (3 and 5 -> mean 4)
    hours = np.datetime64("2024-01-01T00", "h") + np.arange(4392) * np.timedelta64(1, "h")
    for h in hours:
        d, t = str(h)[:10], str(h)[11:13] + ":00"
        rows.append(_row("06", "0001", "1", d, t, 3.0))
    rows.append(_row("06", "0001", "2", "2024-01-01", "00:00", 5.0))
    # rule rows on site 06-001-0001 at the last hour of the year and outside it
    rows.append(_row("06", "0001", "1", "2024-12-31", "23:00", -9.0))  # kept: hour 8783, small negative
    rows.append(_row("06", "0001", "2", "2024-12-31", "23:00", -10.5))  # below -10: dropped
    rows.append(_row("06", "0001", "3", "2024-12-31", "23:00", 50.0, "236"))  # method 236: dropped
    rows.append(_row("06", "0001", "3", "2024-12-31", "22:00", 50.0, "238"))  # method 238: dropped
    rows.append(_row("06", "0001", "1", "2023-12-31", "23:00", 7.0))  # previous year: dropped
    rows.append(_row("06", "0001", "1", "2025-01-01", "00:00", 7.0))  # next year: dropped
    # site 11-001-0002 (DC): 4,391 hours -> dropped by the share filter
    for h in hours[:4391]:
        rows.append(_row("11", "0002", "1", str(h)[:10], str(h)[11:13] + ":00", 1.0))
    # outside the contiguous US: Alaska, Puerto Rico, Mexico
    for st in ("02", "72", "80"):
        rows.append(_row(st, "0003", "1", "2024-06-01", "12:00", 1.0))
    csv_path = tmp_path / "hourly.csv"
    csv_path.write_text("\n".join(rows) + "\n")
    sites_path = tmp_path / "sites.csv"
    sites_path.write_text(
        '"State Code","County Code","Site Number","Latitude","Longitude","Location Setting","State Name"\n'
        '"06","001","0001",37.5,-122.0,"SUBURBAN","California"\n"11","001","0002",38.9,-77.0,"","District Of Columbia"\n')
    arrays, meta = pe.prepare_aqs_year(csv_path, sites_path, 2024, chunk_rows=1000)
    n = meta["counts"]
    assert n["rows"] == len(rows) - 1
    assert n["method_236_238"] == 2 and n["outside_conus"] == 3 and n["below_min"] == 1 and n["outside_year"] == 2
    assert n["sites_before_share_filter"] == 2 and n["sites"] == 1
    assert n["site_hours_with_several_poc"] == 1
    assert n["method_code_rows"] == {"236": 1, "238": 1, "736": len(rows) - 3}
    assert arrays["values"].shape == (8784, 1) and arrays["values"].dtype == np.float32
    assert list(arrays["ids"]) == ["06-001-0001"]
    v, ok = arrays["values"][:, 0], arrays["valid"][:, 0]
    assert v[0] == 4.0 and v[1] == 3.0 and v[8783] == -9.0
    assert ok[:4392].all() and ok[8783] and not ok[4392:8783].any() and v[4400] == 0.0
    assert arrays["lat"][0] == 37.5 and arrays["lon"][0] == -122.0
    assert list(arrays["n_poc"]) == [2] and list(arrays["location_setting"]) == ["SUBURBAN"]
    assert arrays["t_ns"][-1] == np.datetime64("2024-12-31T23", "ns").astype(np.int64)
    assert meta["rules"]["time"] == "GMT hours of 2024"


RAW_2023 = ROOT / "data" / "raw_aqs" / "hourly_88101_2023.csv"


@pytest.mark.skipif(not RAW_2023.exists(), reason="2023 raw file absent")
def test_2023_identical(tmp_path: Path) -> None:
    arrays, meta = pe.prepare_aqs_year(RAW_2023, ROOT / "data" / "raw_aqs" / "aqs_sites.csv", 2023)
    with np.load(ROOT / "data" / "clean" / "aqs_pm25.npz", allow_pickle=False) as z:
        old = {k: z[k] for k in z.files}
    assert set(arrays) == set(old)
    for k, a in old.items():
        assert arrays[k].dtype == a.dtype, k
        assert arrays[k].shape == a.shape, k
        assert np.array_equal(arrays[k], a), k
    old_meta = json.loads((ROOT / "data" / "clean" / "aqs_pm25.meta.json").read_text())
    assert meta["rules"] == old_meta["rules"]
    for k, v in old_meta["counts"].items():
        assert meta["counts"][k] == v, k
    out = tmp_path / "aqs_pm25.npz"
    np.savez_compressed(out, **arrays)
    assert pe.sha256(out) == old_meta["output_sha256"]


NEW = [ROOT / "data" / "clean_e17" / f"aqs_pm25_{y}.npz" for y in (2024, 2022)]


@pytest.mark.skipif(not all(p.exists() for p in NEW), reason="cleaned E17 files absent")
def test_new_years_load(tmp_path: Path) -> None:
    (tmp_path / "clean").symlink_to(ROOT / "data" / "clean_e17", target_is_directory=True)
    for p, hours in zip(NEW, (8784, 8760)):
        ds = ec.load(tmp_path, p.stem)
        assert ds.values.shape[0] == hours and ds.values.shape == ds.valid.shape
        assert ds.dist.shape == (ds.values.shape[1],) * 2 and np.isfinite(ds.r_sph) and ds.r_sph > 0
        meta = json.loads(p.with_suffix(".meta.json").read_text())
        assert pe.sha256(p) == meta["output_sha256"]
        assert meta["counts"]["sites"] == ds.values.shape[1]
