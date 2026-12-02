"""Tests of code/prepare_e17_aurn.py (UK AURN hourly PM2.5 of another year, E17 confirmation data).

* test_year_hours: 8,760 GMT hours in 2023, 8,784 in the leap year 2024.
* test_rules_on_hand_made_files: hand-made 2024 site files, one per rule: a file without the PM2.5 column is "without
  PM2.5"; hour ending 01:00 of 01-01 is hour 0 and 24:00 of 31-12 is hour 8,783 (29-02 exists); -10.5 dropped, -9
  kept; an empty cell is missing; statuses R and P counted; the unit is the most frequent text; a site with 4,392 of
  8,784 hours kept, one with 4,391 dropped; a date of 2025 raises.
* test_2023_identical: the 2023 site files through prepare_e17_aurn give arrays equal, value for value and dtype for
  dtype, to data/clean/aurn_pm25.npz, the same rules, counts and dropped lists as data/clean/aurn_pm25.meta.json, and
  an npz with the same sha256 (the evidence that the rules are those of prepare_e6, one for one).
* test_new_year_file: data/clean_e17/aurn_pm25_2024.npz has the 2023 members in the same order and dtypes, 8,784
  hours, sha256 as recorded in its meta.json, the counts consistent with the arrays; only the npy header of `values`
  is read.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_prepare_e17_aurn.py -q
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import prepare_e6 as p6
import prepare_e17_aurn as pa

NOTES = ["Data supplied by UK-AIR on 1/1/2025", "All Data GMT hour ending ", "Status: R =Ratified P=Provisional",
         ",,Test Site,,,"]
HEAD = f"Date,time,{p6.AURN_PM25},status,unit,Nitric oxide,status,unit"


def _site_file(path: Path, cells: list[tuple[str, str, str, str, str]], head: str = HEAD) -> None:
    """Write a UK-AIR style file; cells are (date dd-mm-yyyy, time, value, status, unit)."""
    rows = [*NOTES, head, ""]
    rows += [f"{d},{t},{v},{s},{u},1.0,R,ugm-3" for d, t, v, s, u in cells]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _hours(n: int) -> list[tuple[str, str]]:
    """(date, hour-ending time) of the first n GMT hours of 2024."""
    out = []
    for h in range(n):
        t = np.datetime64("2024-01-01T00", "h") + np.timedelta64(h, "h")
        s = str(t)
        out.append((f"{s[8:10]}-{s[5:7]}-{s[0:4]}", f"{int(s[11:13]) + 1:02d}:00"))
    return out


def test_year_hours() -> None:
    assert pa.year_hours(2023) == (np.datetime64("2023-01-01T00", "h"), 8760)
    assert pa.year_hours(2024) == (np.datetime64("2024-01-01T00", "h"), 8784)


def test_rules_on_hand_made_files(tmp_path: Path) -> None:
    sd = tmp_path / "site_data"
    sd.mkdir()
    # site AAA: hours 0..4391 valid (4,392 = half of 8,784: kept)
    cells = [(d, t, "3.0", "R", "ugm-3 (Ref.eq)") for d, t in _hours(4392)]
    cells[1] = (cells[1][0], cells[1][1], "-9.0", "P", "ugm-3 (BAM)")  # small negative kept, status P
    cells += [("29-02-2024", "13:00", "", "R", "ugm-3 (Ref.eq)"),  # empty cell: missing (hour 1428 < 4392 anyway)
              ("31-12-2024", "24:00", "7.0", "R", "ugm-3 (Ref.eq)"),  # hour 8783
              ("31-12-2024", "23:00", "-10.5", "R", "ugm-3 (Ref.eq)")]  # below -10: dropped
    _site_file(sd / "AAA_2024.csv", cells)
    # site BBB: 4,391 hours -> dropped by the share filter
    _site_file(sd / "BBB_2024.csv", [(d, t, "1.0", "R", "ugm-3") for d, t in _hours(4391)])
    # site CCC: no PM2.5 column
    _site_file(sd / "CCC_2024.csv", [("01-01-2024", "01:00", "1.0", "R", "ugm-3")],
               head="Date,time,Ozone,status,unit,Nitric oxide,status,unit")
    info = tmp_path / "info.csv"
    info.write_text("site_id,latitude,longitude,env_type,region\nAAA,51.5,-0.1,Urban Background,Greater London\n"
                    "BBB,52.0,-1.0,Urban Traffic,West Midlands\nCCC,53.0,-2.0,Rural Background,North West\n")
    arrays, meta = pa.prepare_aurn_year(sd, info, 2024)
    n = meta["counts"]
    assert n["site_files"] == 3 and n["without_pm25"] == 1 and n["below_valid_share"] == 1 and n["sites"] == 1
    assert meta["dropped"] == {"without_pm25": ["CCC"], "below_valid_share": ["BBB"]}
    assert n["status_of_valid_cells"] == {"R": 4392, "P": 1} and n["hours"] == 8784
    assert arrays["values"].shape == (8784, 1) and arrays["values"].dtype == np.float32
    v, ok = arrays["values"][:, 0], arrays["valid"][:, 0]
    assert v[0] == 3.0 and v[1] == -9.0 and v[8783] == 7.0 and ok[8783] and not ok[8782]
    assert ok[:4392].all() and not ok[4392:8783].any()
    assert list(arrays["ids"]) == ["AAA"] and list(arrays["unit"]) == ["ugm-3 (Ref.eq)"]
    assert list(arrays["region"]) == ["Greater London"] and arrays["lat"][0] == 51.5
    assert arrays["t_ns"][-1] == np.datetime64("2024-12-31T23", "ns").astype(np.int64)
    _site_file(sd / "DDD_2024.csv", [("01-01-2025", "01:00", "1.0", "R", "ugm-3")])
    with pytest.raises(ValueError, match="outside 2024"):
        pa.read_aurn_site_year(sd / "DDD_2024.csv", 2024)


SITE_2023 = ROOT / "data" / "dl_aurn" / "site_data"
INFO = ROOT / "data" / "dl_aurn" / "sites" / "aurn_siteinfo.csv"


@pytest.mark.skipif(not SITE_2023.exists(), reason="2023 site files absent")
def test_2023_identical(tmp_path: Path) -> None:
    arrays, meta = pa.prepare_aurn_year(SITE_2023, INFO, 2023)
    with np.load(ROOT / "data" / "clean" / "aurn_pm25.npz", allow_pickle=False) as z:
        old = {k: z[k] for k in z.files}
        order = list(z.files)
    assert list(arrays) == order
    for k, a in old.items():
        assert arrays[k].dtype == a.dtype, k
        assert arrays[k].shape == a.shape, k
        assert np.array_equal(arrays[k], a), k
    old_meta = json.loads((ROOT / "data" / "clean" / "aurn_pm25.meta.json").read_text())
    assert meta["rules"] == old_meta["rules"]
    assert meta["dropped"] == old_meta["dropped"]
    for k, v in old_meta["counts"].items():
        assert meta["counts"][k] == v, k
    assert meta["sources"]["site_files_sha256"] == old_meta["sources"]["site_files_sha256"]
    out = tmp_path / "aurn_pm25.npz"
    np.savez_compressed(out, **arrays)
    assert pa.sha256(out) == old_meta["output_sha256"]


NEW = ROOT / "data" / "clean_e17" / "aurn_pm25_2024.npz"


def _npz_header(path: Path, key: str) -> tuple[tuple[int, ...], np.dtype]:
    """Shape and dtype of a member from its npy header only."""
    with zipfile.ZipFile(path) as zf, zf.open(f"{key}.npy") as fh:
        version = np.lib.format.read_magic(fh)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _fortran, dtype = reader(fh)
    return shape, dtype


@pytest.mark.skipif(not NEW.exists(), reason="cleaned 2024 file absent")
def test_new_year_file() -> None:
    ref = ROOT / "data" / "clean" / "aurn_pm25.npz"
    meta = json.loads(NEW.with_suffix(".meta.json").read_text())
    assert pa.sha256(NEW) == meta["output_sha256"]
    with np.load(ref, allow_pickle=False) as a, np.load(NEW, allow_pickle=False) as b:
        assert a.files == b.files
        for k in b.files:
            if k == "values":
                continue
            assert a[k].dtype.kind == b[k].dtype.kind, k
        valid, ids = b["valid"], b["ids"]
        assert b["t_ns"][0] == np.datetime64("2024-01-01T00", "ns").astype(np.int64)
        assert b["t_ns"].size == 8784 and np.all(np.diff(b["t_ns"]) == 3_600_000_000_000)
    shape, dtype = _npz_header(NEW, "values")
    assert shape == valid.shape == (8784, ids.size) and dtype == np.float32
    assert meta["counts"]["sites"] == ids.size and meta["counts"]["hours"] == 8784
    assert meta["counts"]["valid_share"] == float(valid.mean())
    assert (valid.mean(axis=0) >= p6.MIN_VALID_SHARE).all()
    c = meta["counts"]
    assert c["site_files"] == c["without_pm25"] + c["below_valid_share"] + c["sites"]
    assert sum(c["status_of_valid_cells"].values()) == int(valid.sum())
