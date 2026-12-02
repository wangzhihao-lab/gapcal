"""Prepare the extra inputs of U-K gate check 1: AirQuality-437 and road-network distances.

* AirQuality-437 (Urban Air, 437 stations in 43 Chinese cities, hourly PM2.5,
  2014-05-01 to 2015-04-30) comes from ``full437.h5`` inside the same
  ``air/air_quality.zip`` the premise check downloaded (Hugging Face dataset
  TorchSpatiotemporal/ProcessedDatasets, revision v1.0.0, no login). The HDF5
  frames are read with h5py only (raw arrays, never pandas/PyTables), so no
  pickled attribute is unpickled. Writes ``data/clean/aqi437.npz``.
* Road-network distances of METR-LA and PEMS-BAY come from ``distances_la.csv``
  and ``distances_bay.csv`` inside ``traffic/metr_la.zip`` and
  ``traffic/pems_bay.zip`` of the same repository. They are the DCRNN files
  ``distances_la_2012.csv`` (byte-identical) and ``distances_bay_2017.csv``
  (same 8,358 rows, plus a header line); checked on 2026-11-09 against
  raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/.
  The lists are directed and sparse (pairs within roughly 12-19 km). The full
  directed matrix is the shortest-path closure over all listed sensors
  (Dijkstra; unlisted pairs are reached through intermediate sensors, otherwise
  infinite). Writes ``data/clean/{metr_la,pems_bay}_road.npz`` with the
  directed matrix in km, ordered like ``data/clean/<name>.npz``.

Run:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python -I code/prepare_gate1.py --data-dir data

"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uk_core import haversine_matrix  # noqa: E402

logger = logging.getLogger(__name__)

ROAD_SOURCES = {
    "metr_la": "raw_metr_la/distances_la.csv",
    "pems_bay": "raw_pems_bay/distances_bay.csv",
}


def _ids_to_str(ids: np.ndarray) -> np.ndarray:
    """Convert byte or integer ids to a str array."""
    out = [x.decode("ascii") if isinstance(x, bytes) else str(int(x)) for x in ids.tolist()]
    return np.asarray(out)


def read_frame_columns(path: Path, key: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Read a pandas fixed-format frame (any number of blocks) column by column with h5py.

    Args:
        path: HDF5 file.
        key: Group name of the frame.

    Returns:
        Tuple ``(columns, index)``: a dict from column name to a 1-D array, and the row index.

    Raises:
        ValueError: If the blocks do not cover the columns exactly or the shapes disagree.
    """
    with h5py.File(path, "r") as f:
        grp = f[key]
        names = [str(c) for c in _ids_to_str(grp["axis0"][:]).tolist()]
        index = grp["axis1"][:]
        cols: dict[str, np.ndarray] = {}
        for b in range(int(grp.attrs["nblocks"])):
            items = [str(c) for c in _ids_to_str(grp[f"block{b}_items"][:]).tolist()]
            vals = grp[f"block{b}_values"][:]
            if vals.shape != (index.shape[0], len(items)):
                raise ValueError(f"{path}:{key} block {b} has shape {vals.shape}")
            for j, name in enumerate(items):
                cols[name] = vals[:, j]
    if sorted(cols) != sorted(names):
        raise ValueError(f"{path}:{key} blocks cover {sorted(cols)}, axis0 is {sorted(names)}")
    return cols, index


def read_single_block(path: Path, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a single-block fixed frame as (values, columns, index); same checks as the premise check."""
    with h5py.File(path, "r") as f:
        grp = f[key]
        if int(grp.attrs["nblocks"]) != 1:
            raise ValueError(f"{path}:{key} has more than one block")
        columns = grp["axis0"][:]
        if not np.array_equal(columns, grp["block0_items"][:]):
            raise ValueError(f"{path}:{key} block items differ from axis0")
        index = grp["axis1"][:]
        values = grp["block0_values"][:]
    if values.shape != (index.shape[0], columns.shape[0]):
        raise ValueError(f"{path}:{key} unexpected shape {values.shape}")
    return values, columns, index


def prepare_aqi437(raw: Path) -> dict[str, np.ndarray]:
    """AirQuality-437: hourly PM2.5 at 437 stations; NaN is missing; coordinates by station id."""
    values, cols, index = read_single_block(raw / "full437.h5", "pm25")
    ids = _ids_to_str(cols)
    st, st_index = read_frame_columns(raw / "full437.h5", "stations")
    st_ids = _ids_to_str(st_index).tolist()
    pos = {sid: k for k, sid in enumerate(st_ids)}
    missing = [i for i in ids if i not in pos]
    if missing:
        raise ValueError(f"{len(missing)} stations without coordinates, e.g. {missing[:5]}")
    order = np.array([pos[i] for i in ids])
    district = st["district_id"][order].astype(np.int64)
    return {
        "values": values.astype(np.float32),
        "valid": np.isfinite(values),
        "lat": st["latitude"][order].astype(np.float64),
        "lon": st["longitude"][order].astype(np.float64),
        "ids": ids,
        "district_id": district,
        "city_id": district // 100,
        "t_ns": index,
    }


def road_closure(csv_path: Path, ids: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Directed road distances (km) between the given sensors: shortest-path closure of the list.

    Args:
        csv_path: ``from,to,cost`` file with costs in metres (DCRNN format).
        ids: Sensor ids of the dataset, in dataset order.

    Returns:
        Tuple ``(road_km, stats)``: (n, n) matrix, row = from, column = to, inf where unreachable,
        and summary statistics for the log.
    """
    edges: dict[tuple[str, str], float] = {}
    with open(csv_path, newline="") as f:
        for row in csv.reader(f):
            if len(row) != 3:
                continue
            try:
                cost = float(row[2])
            except ValueError:
                continue
            a, b = str(int(row[0])), str(int(row[1]))
            if a == b:
                continue
            key = (a, b)
            edges[key] = min(cost, edges.get(key, np.inf))
    nodes = sorted({a for a, _ in edges} | {b for _, b in edges} | set(ids.tolist()))
    node_pos = {v: k for k, v in enumerate(nodes)}
    rows = np.array([node_pos[a] for a, _ in edges])
    cols = np.array([node_pos[b] for _, b in edges])
    w = np.maximum(np.array(list(edges.values())) / 1000.0, 1e-6)
    graph = csr_matrix((w, (rows, cols)), shape=(len(nodes), len(nodes)))
    src = np.array([node_pos[i] for i in ids.tolist()])
    full = dijkstra(graph, directed=True, indices=src)
    road = full[:, src]
    np.fill_diagonal(road, 0.0)
    listed = sum(1 for a, b in edges if a in set(ids.tolist()) and b in set(ids.tolist()))
    n = ids.size
    off = ~np.eye(n, dtype=bool)
    sym = np.minimum(road, road.T)
    stats = {
        "nodes_in_file": float(len(nodes)),
        "listed_pairs_among_dataset": float(listed),
        "finite_directed_share": float(np.isfinite(road[off]).mean()),
        "finite_symmetric_share": float(np.isfinite(sym[off]).mean()),
    }
    return road, stats


def main() -> None:
    """Write data/clean/aqi437.npz and data/clean/{metr_la,pems_bay}_road.npz and log summaries."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = args.data_dir / "clean"
    out_dir.mkdir(parents=True, exist_ok=True)

    d = prepare_aqi437(args.data_dir / "raw_air")
    np.savez_compressed(out_dir / "aqi437.npz", **d)
    per = 1.0 - d["valid"].mean(axis=0)
    logger.info(
        "aqi437: steps=%d sensors=%d missing=%.4f per-station missing [%.3f, %.3f] cities=%d "
        "lat=[%.3f,%.3f] lon=[%.3f,%.3f] time=%s..%s",
        d["values"].shape[0], d["values"].shape[1], 1.0 - d["valid"].mean(), per.min(), per.max(),
        np.unique(d["city_id"]).size, d["lat"].min(), d["lat"].max(), d["lon"].min(), d["lon"].max(),
        np.datetime64(int(d["t_ns"][0]), "ns"), np.datetime64(int(d["t_ns"][-1]), "ns"),
    )

    for name, rel in ROAD_SOURCES.items():
        with np.load(out_dir / f"{name}.npz", allow_pickle=False) as z:
            ids = z["ids"]
            lat, lon = z["lat"], z["lon"]
        road, stats = road_closure(args.data_dir / rel, ids)
        sph = haversine_matrix(lat, lon)
        off = ~np.eye(ids.size, dtype=bool)
        sym = np.minimum(road, road.T)
        fin = np.isfinite(sym) & off
        ratio = sym[fin] / np.maximum(sph[fin], 1e-6)
        nn_sym = np.where(off, sym, np.inf).min(axis=1)
        np.savez_compressed(out_dir / f"{name}_road.npz", ids=ids, road_km=road)
        logger.info(
            "%s road: %s; symmetric/spherical ratio median %.2f, share < 0.95: %.4f; "
            "sensors with no finite road neighbour: %d; nearest road neighbour km median %.3f max %.3f",
            name, ", ".join(f"{k}={v:.4g}" for k, v in stats.items()), float(np.median(ratio)),
            float(np.mean(ratio < 0.95)), int(np.sum(~np.isfinite(nn_sym))),
            float(np.median(nn_sym[np.isfinite(nn_sym)])), float(np.max(nn_sym[np.isfinite(nn_sym)])),
        )


if __name__ == "__main__":
    main()
