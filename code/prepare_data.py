"""Convert the downloaded METR-LA, PEMS-BAY and AQI-36 files into clean .npz arrays.

The HDF5 files are pandas "fixed" frames. They are read with h5py only (raw arrays,
no pandas/PyTables), so no pickled attribute (e.g. the stored ``freq``) is ever
unpickled. Coordinates come from the CSV files shipped in the same archive
(METR-LA, PEMS-BAY) or from the ``stations`` frame inside ``small36.h5`` (AQI-36).
Sensors are matched to coordinates by sensor id, never by position.

Sources (Hugging Face dataset TorchSpatiotemporal/ProcessedDatasets, revision
v1.0.0, no login; sha256 checked against the LFS object ids):
    traffic/metr_la.zip, traffic/pems_bay.zip, air/air_quality.zip

Run:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python -I code/prepare_data.py --data-dir data

"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import h5py
import numpy as np

logger = logging.getLogger(__name__)


def _read_fixed_frame(path: Path, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a single-block pandas fixed-format frame with h5py.

    Args:
        path: HDF5 file.
        key: Group name of the frame inside the file.

    Returns:
        Tuple ``(values, columns, index)`` with values shaped (rows, columns).

    Raises:
        ValueError: If the frame has more than one block or the items differ from axis0.
    """
    with h5py.File(path, "r") as f:
        grp = f[key]
        if int(grp.attrs["nblocks"]) != 1:
            raise ValueError(f"{path}:{key} has more than one block")
        columns = grp["axis0"][:]
        items = grp["block0_items"][:]
        if not np.array_equal(columns, items):
            raise ValueError(f"{path}:{key} block items differ from axis0")
        index = grp["axis1"][:]
        values = grp["block0_values"][:]
    if values.shape != (index.shape[0], columns.shape[0]):
        raise ValueError(f"{path}:{key} unexpected shape {values.shape}")
    return values, columns, index


def _ids_to_str(ids: np.ndarray) -> np.ndarray:
    """Convert byte or integer ids to a str array."""
    out = [x.decode("ascii") if isinstance(x, bytes) else str(int(x)) for x in ids.tolist()]
    return np.asarray(out)


def _match_coords(ids: np.ndarray, table: dict[str, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Look up (lat, lon) for every id; raise if any id has no coordinate."""
    missing = [i for i in ids if i not in table]
    if missing:
        raise ValueError(f"{len(missing)} sensors without coordinates, e.g. {missing[:5]}")
    lat = np.array([table[i][0] for i in ids], dtype=np.float64)
    lon = np.array([table[i][1] for i in ids], dtype=np.float64)
    return lat, lon


def prepare_metr_la(raw: Path) -> dict[str, np.ndarray]:
    """METR-LA: speed (mph); zero means missing (DCRNN convention)."""
    values, cols, index = _read_fixed_frame(raw / "metr_la.h5", "data")
    ids = _ids_to_str(cols)
    table: dict[str, tuple[float, float]] = {}
    with open(raw / "sensor_locations_la.csv", newline="") as f:
        for row in csv.DictReader(f):
            table[str(int(row["sensor_id"]))] = (float(row["latitude"]), float(row["longitude"]))
    lat, lon = _match_coords(ids, table)
    valid = np.isfinite(values) & (values != 0.0)
    return {"values": values.astype(np.float32), "valid": valid, "lat": lat, "lon": lon, "ids": ids, "t_ns": index}


def prepare_pems_bay(raw: Path) -> dict[str, np.ndarray]:
    """PEMS-BAY: speed (mph); NaN and zero are missing."""
    values, cols, index = _read_fixed_frame(raw / "pems_bay.h5", "data")
    ids = _ids_to_str(cols)
    table: dict[str, tuple[float, float]] = {}
    with open(raw / "sensor_locations_bay.csv", newline="") as f:
        for row in csv.reader(f):
            if len(row) != 3:
                continue
            table[str(int(row[0]))] = (float(row[1]), float(row[2]))
    lat, lon = _match_coords(ids, table)
    valid = np.isfinite(values) & (values != 0.0)
    return {"values": values.astype(np.float32), "valid": valid, "lat": lat, "lon": lon, "ids": ids, "t_ns": index}


def prepare_aqi36(raw: Path) -> dict[str, np.ndarray]:
    """AQI-36 (Beijing PM2.5, 36 stations, hourly); NaN is missing."""
    values, cols, index = _read_fixed_frame(raw / "small36.h5", "pm25")
    ids = _ids_to_str(cols)
    st_vals, st_cols, st_index = _read_fixed_frame(raw / "small36.h5", "stations")
    st_cols_s = [c.decode("ascii") for c in st_cols.tolist()]
    ilat, ilon = st_cols_s.index("latitude"), st_cols_s.index("longitude")
    st_ids = _ids_to_str(st_index)
    table = {sid: (float(st_vals[k, ilat]), float(st_vals[k, ilon])) for k, sid in enumerate(st_ids)}
    lat, lon = _match_coords(ids, table)
    valid = np.isfinite(values)
    return {"values": values.astype(np.float32), "valid": valid, "lat": lat, "lon": lon, "ids": ids, "t_ns": index}


def main() -> None:
    """Write data/clean/{metr_la,pems_bay,aqi36}.npz and log a summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = args.data_dir / "clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = {
        "metr_la": (prepare_metr_la, args.data_dir / "raw_metr_la"),
        "pems_bay": (prepare_pems_bay, args.data_dir / "raw_pems_bay"),
        "aqi36": (prepare_aqi36, args.data_dir / "raw_air"),
    }
    for name, (fn, raw) in jobs.items():
        d = fn(raw)
        np.savez_compressed(out_dir / f"{name}.npz", **d)
        t0 = np.datetime64(int(d["t_ns"][0]), "ns")
        t1 = np.datetime64(int(d["t_ns"][-1]), "ns")
        logger.info(
            "%s: steps=%d sensors=%d missing=%.4f lat=[%.4f,%.4f] lon=[%.4f,%.4f] time=%s..%s",
            name, d["values"].shape[0], d["values"].shape[1], 1.0 - d["valid"].mean(),
            d["lat"].min(), d["lat"].max(), d["lon"].min(), d["lon"].max(), t0, t1,
        )


if __name__ == "__main__":
    main()
