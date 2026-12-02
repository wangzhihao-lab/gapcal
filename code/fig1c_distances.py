"""Data of Fig. 1(c) (v4.21, 2026-11-30): on the EEA 2024 network with each of the 23 countries held out in turn, the
distance from each station of the held-out country to the nearest monitored station, against the distance from each
monitored station to its nearest other monitored station (the leave-one-out unit of split conformal prediction).

Definitions are those of ``code/paper_datasets.py`` (imported, not changed): per deployment, targets T (the country's
stations) and observed O (every other station); ``tgt_nn`` = distance from each target to the nearest station of O;
the leave-one-out distances = nearest-other distances within O; ``share_sparse_pooled`` = share of all targets of the
23 deployments whose distance exceeds (strictly) the 0.9 quantile (np.quantile, linear) of their own deployment's
leave-one-out distances. Section IV of the paper gives the same statistic for the 40 cities of AQI-437 (0.8106).
Distances: ``uk_core.haversine_matrix`` (great circle, R = 6371.0088 km), the pipeline's own.

Inputs (read only): ``data_e23/eea2024/clean/aqs_pm25.npz`` (lat, lon) and
``splits/e23_eea2024_admin/splits_aqs_pm25_cluster_1000-1023.npz`` with ``admin_units.csv`` (the 23 country
hold-outs of Section VII-E; deployments 1000-1022).

Outputs: ``paper/figures/data/fig1c_distances.json`` (statistics, per-deployment rows, input hashes) and
``paper/figures/data/fig1c_distances.csv`` (one row per distance: group, deploy, km; the leave-one-out rows of every
deployment, so each deployment carries equal weight in a pooled curve only through its own sensors).

Run:
    .venv/bin/python -I code/fig1c_distances.py

"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from paper_datasets import admin_units, deployment_stats, load_deployments, nn_distances, summarize_cell  # noqa: E402
from uk_core import haversine_matrix  # noqa: E402

logger = logging.getLogger(__name__)

ROOT = _CODE_DIR.parent
NPZ = ROOT / "data_e23" / "eea2024" / "clean" / "aqs_pm25.npz"
SPLITS = ROOT / "splits" / "e23_eea2024_admin" / "splits_aqs_pm25_cluster_1000-1023.npz"
UNITS = ROOT / "splits" / "e23_eea2024_admin" / "admin_units.csv"
OUT_JSON = ROOT / "paper" / "figures" / "data" / "fig1c_distances.json"
OUT_CSV = OUT_JSON.with_suffix(".csv")
N_COUNTRIES = 23


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file.

    Args:
        path: File to hash.

    Returns:
        Hex digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    """Compute and write the Fig. 1(c) data.

    Returns:
        Exit status.

    Raises:
        RuntimeError: If the deployments disagree with admin_units.csv or their number is not 23.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with np.load(NPZ, allow_pickle=False) as z:
        lat, lon = z["lat"].astype(float), z["lon"].astype(float)
    dist = haversine_matrix(lat, lon)
    n = dist.shape[0]
    deps = load_deployments(SPLITS, n)
    want = admin_units(UNITS)["aqs_pm25"]
    if {d.deploy: int(d.targets.size) for d in deps} != want or len(deps) != N_COUNTRIES:
        raise RuntimeError("deployments differ from admin_units.csv or are not 23")
    stats = [deployment_stats(dist, d) for d in deps]
    cell = summarize_cell(stats)
    rows, per_dep = [], []
    for d, s in zip(deps, stats, strict=True):
        loo = nn_distances(dist[np.ix_(d.observed, d.observed)])
        rows += [("gap", d.deploy, float(x)) for x in s.tgt_nn]
        rows += [("loo", d.deploy, float(x)) for x in loo]
        per_dep.append({"deploy": d.deploy, "n_targets": int(d.targets.size), "loo_q90_km": s.loo_q90,
                        "tgt_nn_med_km": s.tgt_nn_med, "loo_nn_med_km": s.loo_nn_med,
                        "share_sparse": s.share_sparse})
    tgt_all = np.concatenate([s.tgt_nn for s in stats])
    full_nn = nn_distances(dist)
    out = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "script": "code/fig1c_distances.py",
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (NPZ, SPLITS, UNITS)},
        "n_sensors": n,
        "n_deploy": len(deps),
        "n_targets_pooled": int(tgt_all.size),
        "share_sparse_pooled": cell["share_sparse_pooled"],
        "share_sparse_median_over_deploy": cell["share_sparse"],
        "tgt_nn_median_pooled_km": float(np.median(tgt_all)),
        "tgt_nn_median_of_deploy_medians_km": cell["tgt_nn_med"],
        "loo_nn_median_of_deploy_medians_km": cell["loo_nn_med"],
        "loo_q90_median_over_deploy_km": float(np.median([s.loo_q90 for s in stats])),
        "loo_q90_range_km": [float(min(s.loo_q90 for s in stats)), float(max(s.loo_q90 for s in stats))],
        "full_network_nn_median_km": float(np.median(full_nn)),
        "full_network_nn_q90_km": float(np.quantile(full_nn, 0.9)),
        "share_targets_beyond_full_q90": float(np.mean(tgt_all > np.quantile(full_nn, 0.9))),
        "per_deploy": per_dep,
    }
    OUT_JSON.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "deploy", "km"])
        w.writerows(rows)
    for k in ("n_targets_pooled", "share_sparse_pooled", "share_sparse_median_over_deploy", "tgt_nn_median_pooled_km",
              "loo_nn_median_of_deploy_medians_km", "loo_q90_median_over_deploy_km", "loo_q90_range_km",
              "full_network_nn_median_km", "full_network_nn_q90_km", "share_targets_beyond_full_q90"):
        logger.info("%s = %s", k, out[k])
    logger.info("wrote %s and %s (%d rows)", OUT_JSON, OUT_CSV, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
