"""E22: IGNNK as the base of GapCal on the AQS 2024 and AURN 2024 confirmation data (plan/E20_design.md 3, 3.1).

Thin entry around `code/e17_deep.py run` that changes no existing file (the pattern of code/e14_sens.py: module
attributes replaced in this process only, after import, restored in finally; then the original entry is called).
`code/e17_deep.py run` cannot take the confirmation data as they are, for three reasons, all in the IGNNK set-up:

* e13_deep.DATASETS = (aqi36, aqi437, metr_la, pems_bay) is the --datasets choice list of e17_deep (argparse
  rejects aqs_pm25 and aurn_pm25);
* e5_ignnk.official_config has no setting for them (ValueError);
* e5_ignnk.dataset_adjacency has no graph rule for them (ValueError).

The wrapper (apply_patch) adds, for the names in DATASETS = (aqs_pm25, aurn_pm25) only:

* the names to e13_deep.DATASETS (the choice list is built from it when e17_deep parses its arguments);
* official_config(name) = e5_ignnk.IGNNKConfig(), the setting of the two AQI data sets (h 24, z 100, K 1, lr 1e-4,
  batch 4, 750 epochs, E = largest valid training reading of O minus V); no tuning (design 3.1 item 2);
* dataset_adjacency(data_dir, name) = ushcn_adjacency: the kernel the IGNNK authors set for the USHCN network
  (external/IGNNK/utils.py:170-175: sim = haversine distance in metres, utils.py:28-41 with r = 6371 km times
  1000; sim = np.exp(-sim/10000/10)), i.e. W = exp(-d / 100 km) with d the great-circle distance in km
  (uk_core.haversine_matrix of <data-dir>/clean/<name>.npz), no threshold, W_ii = 1 (design 3.1 item 1).
  uk_core uses the mean earth radius 6371.0088 km where IGNNK uses 6371 km (relative difference 1.4e-6 in d).
  The rule text, the length, its unit, the source and the sha256 of this file go to config.json
  (e17deep.ignnk.<name>.graph), with the off-diagonal shares of positive weights and of weights above 0.1
  (description only). IGNNKConfig.adj_threshold (0.1) is not read by any code and does not apply to this rule.

Every other dataset goes to the original functions unchanged. Nothing else of the path is touched: the training,
the three groups of forward passes, e13_deep.calibrate, the e17 rows and the outputs are those of e17_deep.py run.

Tests (from the project root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e22_deep_conf.py -q
Run (from the project root; one process = one core; arguments are those of `e17_deep.py run`; AURN 2024:
--splits-dir splits/e17_conf_aurn2024_fam --data-dir data_e17/aurn2024 --datasets aurn_pm25, deployments 1000-1011):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e22_deep_conf.py run --splits-dir splits/e17_conf_y2024_fam --data-dir data_e17/y2024 \
    --fold-by mask --out-dir runs/_e22_try_$STAMP --log-file runs/_e22_try_$STAMP/run.log \
    --datasets aqs_pm25 --schemes cluster --deploy-start 1000 --deploy-end 1001
Graph check of an output directory (every config*.json records, for --dataset, this rule, L = 100 km, no threshold
and the sha256 of this file as it is now; exit 0 when so, 1 with one reason per line on standard error otherwise;
used after cloud/check_chunk_e17deep.py in cloud_status/jobs_e22_deep.txt):
    .venv/bin/python -I code/e22_deep_conf.py check-graph --out-dir <dir> --dataset aqs_pm25
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e5_ignnk as ei
import e13_deep as e13
import e17_deep as e17d
from uk_core import haversine_matrix

__all__ = ["DATASETS", "GRAPH_RULE", "GRAPH_SOURCE", "LENGTH_KM", "apply_patch", "graph_problems", "main",
           "ushcn_adjacency"]

logger = logging.getLogger(__name__)

DATASETS = ("aqs_pm25", "aurn_pm25")
LENGTH_KM = 100.0
GRAPH_RULE = ("W_ij = exp(-d_ij / L), d_ij the great-circle distance in km (uk_core.haversine_matrix), L = 100 km, "
              "no threshold, W_ii = 1: the kernel the IGNNK authors set for the USHCN network")
GRAPH_SOURCE = ("external/IGNNK/utils.py:175 sim = np.exp(-sim/10000/10), sim from utils.py:174 haversine "
                "(utils.py:28-41, metres: r = 6371 km times 1000), so exp(-d_m / 1e5) = exp(-d_km / 100)")
DESCRIBE_WEIGHT = 0.1  # off-diagonal share of weights above this is recorded (description only)


def _sha256(path: Path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ushcn_adjacency(data_dir: Path | str, name: str, length_km: float = LENGTH_KM
                    ) -> tuple[np.ndarray, dict[str, object]]:
    """Dataset-level W of a confirmation network (GRAPH_RULE).

    Args:
        data_dir: Data directory with clean/<name>.npz (lat, lon in degrees).
        name: Dataset name.
        length_km: Kernel length L in km.

    Returns:
        (W, description with the rule, the length, its unit, the source, the off-diagonal shares of weights above 0
        and above DESCRIBE_WEIGHT, and the sha256 of this driver).

    Raises:
        ValueError: If length_km is not positive.
    """
    if not length_km > 0.0:
        raise ValueError("length_km must be positive")
    with np.load(Path(data_dir) / "clean" / f"{name}.npz", allow_pickle=False) as z:
        dist = haversine_matrix(z["lat"], z["lon"])
    adj = np.exp(-dist / length_km)
    off = ~np.eye(adj.shape[0], dtype=bool)
    return adj, {"rule": GRAPH_RULE, "length": float(length_km), "length_unit": "km", "source": GRAPH_SOURCE,
                 "threshold": None, "self_loops": True, "n_nodes": int(adj.shape[0]),
                 "edge_share_off_diagonal": float((adj[off] > 0).mean()),
                 "describe_weight": DESCRIBE_WEIGHT,
                 "share_off_diagonal_above_describe_weight": float((adj[off] > DESCRIBE_WEIGHT).mean()),
                 "driver": "code/e22_deep_conf.py", "driver_sha256": _sha256(Path(__file__).resolve())}


@contextlib.contextmanager
def apply_patch() -> Iterator[None]:
    """Make DATASETS known to the IGNNK set-up of e13_deep / e5_ignnk for the duration of the block.

    Yields:
        None; the original attributes are restored on exit, also after an exception.
    """
    orig_datasets = e13.DATASETS
    orig_config: Callable[[str], ei.IGNNKConfig] = ei.official_config
    orig_adjacency = ei.dataset_adjacency

    def official_config(name: str) -> ei.IGNNKConfig:
        return ei.IGNNKConfig() if name in DATASETS else orig_config(name)

    def dataset_adjacency(data_dir: Path | str, name: str, dist: np.ndarray | None = None,
                          threshold: float = 0.1) -> tuple[np.ndarray, dict[str, object]]:
        if name in DATASETS:
            if dist is not None:
                raise ValueError(f"{name}: the graph is built from the data file only")
            return ushcn_adjacency(data_dir, name)  # no threshold: the argument does not apply to this rule
        return orig_adjacency(data_dir, name, dist, threshold)

    e13.DATASETS = (*orig_datasets, *(d for d in DATASETS if d not in orig_datasets))
    ei.official_config = official_config
    ei.dataset_adjacency = dataset_adjacency
    try:
        yield
    finally:
        e13.DATASETS = orig_datasets
        ei.official_config = orig_config
        ei.dataset_adjacency = orig_adjacency


def graph_problems(out_dir: Path, dataset: str) -> list[str]:
    """Problems of the graph record in every config*.json of an output directory (empty list: all as GRAPH_RULE).

    Args:
        out_dir: Output directory of `e22_deep_conf.py run`.
        dataset: Dataset of the run (one of DATASETS).

    Returns:
        One reason per problem.
    """
    if dataset not in DATASETS:
        return [f"dataset {dataset!r} not in {DATASETS}"]
    paths = sorted(Path(out_dir).glob("config*.json"))
    if not (Path(out_dir) / "config.json").exists():
        return [f"{out_dir}/config.json missing"]
    want = {"rule": GRAPH_RULE, "length": LENGTH_KM, "length_unit": "km", "threshold": None, "self_loops": True,
            "driver_sha256": _sha256(Path(__file__).resolve())}
    bad: list[str] = []
    for path in paths:
        try:
            graph = json.loads(path.read_text())["e17deep"]["ignnk"][dataset]["graph"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            bad.append(f"{path.name}: no e17deep.ignnk.{dataset}.graph ({exc!r})")
            continue
        bad += [f"{path.name}: graph {k} = {graph.get(k)!r}, expected {v!r}" for k, v in want.items()
                if graph.get(k) != v]
    return bad


def _check_graph(argv: list[str]) -> int:
    """The check-graph subcommand."""
    logging.basicConfig(level=logging.INFO, format="e22_deep_conf check-graph: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(prog="e22_deep_conf.py check-graph")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    args = p.parse_args(argv)
    problems = graph_problems(args.out_dir, args.dataset)
    for msg in problems:
        logger.error("%s", msg)
    if not problems:
        logger.info("%s: graph rule as recorded (L = %g km, driver sha256 current)", args.out_dir, LENGTH_KM)
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    """Run `e17_deep.py` (any subcommand) with the IGNNK set-up of the confirmation data added, or check-graph.

    Args:
        argv: Arguments of e17_deep.py, or ``check-graph --out-dir D --dataset N`` (default sys.argv[1:]).

    Returns:
        Exit status of e17_deep.main or of the graph check.
    """
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["check-graph"]:
        return _check_graph(args[1:])
    with apply_patch():
        return e17d.main(args)


if __name__ == "__main__":
    sys.exit(main())
