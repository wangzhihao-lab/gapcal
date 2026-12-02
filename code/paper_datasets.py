"""Dataset table and geometry statistics of the GapCal paper (reads data and frozen splits only; runs no experiment).

Inputs (read only, ``allow_pickle=False``):

* ``<data-dir>/<name>.npz`` for the seven datasets (keys ``values, valid, lat, lon, t_ns``);
* ``<splits-dir>/splits_<name>_<scheme>_*.npz`` (schemes random, cluster, isolated) and
  ``<admin-dir>/splits_<name>_cluster_*.npz`` with ``admin_units.csv`` (administrative hold-outs of aqi437,
  aqs_pm25, aurn_pm25). Deployment j targets ``T_concat[T_off[j]:T_off[j+1]]``; every other sensor is observed.

Deployments used: the ablation subset of each cell (``ABLATION_DEPLOYS``, inclusive deployment ids) and every
administrative deployment.

Distances are great-circle distances in km, ``uk_core.haversine_matrix`` (R = 6371.0088 km), for every dataset
including METR-LA and PEMS-BAY: the method code places neighbours with the same spherical matrix
(``e7_common`` uses ``ds.dist``); the road matrices are used only in the gate-1 diagnostics.

Definitions (np.median, np.quantile with linear interpolation):

* nearest-neighbour (NN) distance of a sensor in a set: distance to the nearest other sensor of the set
  (co-located sensors give 0);
* extent: great-circle distance between the corners (min lat, min lon) and (max lat, max lon) of the bounding box;
* per deployment, with T the targets and O the observed sensors:
  ``frac_targets = |T| / n``; ``tgt_nn_med`` = median over T of the distance to the nearest sensor of O;
  ``loo_nn_med`` = median over O of the NN distance within O (leave-one-out unit);
  ``ratio = tgt_nn_med / loo_nn_med``; ``share_sparse`` = share of T whose distance to O exceeds (strictly)
  the 0.9 quantile of the leave-one-out NN distances of O;
* holdouts.csv: each statistic per deployment first, then the median over the deployments of the cell;
  ``share_sparse_pooled`` pools every target of the cell (each compared with its own deployment's quantile).

Outputs in --out-dir: datasets.csv, holdouts.csv, tab_datasets.tex, numbers.json, numbers.md, build.log.

Run (from the project root):
    .venv/bin/python -I code/paper_datasets.py build \
        --data-dir data/clean --splits-dir splits/cloud_c9i_20261111 --admin-dir splits/admin_20261111 \
        --out-dir runs/_paper_datasets_dev_<timestamp>

"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shlex
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from uk_core import haversine_matrix

__all__ = [
    "DATASETS",
    "DeployStats",
    "Deployment",
    "dataset_summary",
    "deployment_stats",
    "load_deployments",
    "nn_distances",
    "summarize_cell",
]

logger = logging.getLogger(__name__)

DATASETS = ("aqi36", "aqi437", "aqs_pm25", "aurn_pm25", "nrel_al", "metr_la", "pems_bay")
SCHEMES = ("random", "cluster", "isolated")
ADMIN_DATASETS = ("aqi437", "aqs_pm25", "aurn_pm25")
ABLATION_DEPLOYS: dict[str, tuple[int, int]] = {
    "aqi36": (30, 79), "aqi437": (30, 79), "aurn_pm25": (30, 79), "nrel_al": (30, 79),
    "aqs_pm25": (10, 29), "metr_la": (20, 69), "pems_bay": (20, 69),
}
SPARSE_QUANTILE = 0.9
# plan/E13_design.md section 10.3 (geometry preview): share of targets sparser than 90% of the leave-one-out units
E13_REFERENCE_SHARE = {"aqi437": 0.81, "aqs_pm25": 0.64, "aurn_pm25": 0.51}
# paper/figures/out/fig1_motivation.log: "all 437 stations: leave-one-out nearest-station median 5.96 km"
FIG1_REFERENCE_NN_KM = 5.96

# Descriptions copied from the project files (project notes, internal notes, plan/E6_data_candidates.md,
# MANIFEST.md, code/prepare_data.py, code/prepare_gate1.py, data/clean/*.meta.json). Empty = not stated there.
META: dict[str, dict[str, str]] = {
    "aqi36": {"display": "AQI-36", "variable": "PM$_{2.5}$", "unit": "",
              "source": "TorchSpatiotemporal", "licence": "",
              "note": "HF TorchSpatiotemporal/ProcessedDatasets v1.0.0, air/air_quality.zip (small36.h5)"},
    "aqi437": {"display": "AQI-437", "variable": "PM$_{2.5}$", "unit": "",
               "source": "Urban Air / TorchSpatiotemporal", "licence": "released for research purposes",
               "note": "Microsoft Urban Air; HF TorchSpatiotemporal/ProcessedDatasets v1.0.0 (full437.h5)"},
    "aqs_pm25": {"display": "AQS", "variable": "PM$_{2.5}$", "unit": "ug/m3 (LC)",
                 "source": "US EPA AQS", "licence": "no licence text on the page",
                 "note": "pre-generated hourly_88101_2023 and aqs_sites"},
    "aurn_pm25": {"display": "AURN", "variable": "PM$_{2.5}$", "unit": "ugm-3 (Ref.eq or BAM)",
                  "source": "UK-AIR (Defra)", "licence": "OGL v3.0",
                  "note": "UK-AIR pre-formatted site files of 2023"},
    "nrel_al": {"display": "NREL-AL", "variable": "PV capacity factor", "unit": "MW / plant capacity",
                "source": "NREL / Zenodo 4656144", "licence": "CC BY 4.0",
                "note": "simulated PV plants (Solar Dataset, 10 Minutes Observations)"},
    "metr_la": {"display": "METR-LA", "variable": "Speed", "unit": "mph",
                "source": "TorchSpatiotemporal", "licence": "",
                "note": "HF TorchSpatiotemporal/ProcessedDatasets v1.0.0, traffic/metr_la.zip"},
    "pems_bay": {"display": "PEMS-BAY", "variable": "Speed", "unit": "mph",
                 "source": "TorchSpatiotemporal", "licence": "",
                 "note": "HF TorchSpatiotemporal/ProcessedDatasets v1.0.0, traffic/pems_bay.zip"},
}
TEX_UNIT = {"aqi36": r" ($\mu$g/m$^3$)", "aqi437": r" ($\mu$g/m$^3$)", "aqs_pm25": r" ($\mu$g/m$^3$)",
            "aurn_pm25": r" ($\mu$g/m$^3$)", "nrel_al": "", "metr_la": " (mph)", "pems_bay": " (mph)"}


@dataclass(frozen=True)
class Deployment:
    """One frozen deployment: targets T and observed sensors O (all others)."""

    deploy: int
    targets: np.ndarray
    observed: np.ndarray


@dataclass(frozen=True)
class DeployStats:
    """Geometry of one deployment (distances in km); see the module docstring."""

    deploy: int
    n_targets: int
    frac_targets: float
    tgt_nn_med: float
    loo_nn_med: float
    ratio: float
    share_sparse: float
    tgt_nn: np.ndarray
    loo_q90: float


def nn_distances(dist: np.ndarray) -> np.ndarray:
    """Distance from each sensor to the nearest other sensor of the same set.

    Args:
        dist: Symmetric (m, m) distance matrix with m >= 2.

    Returns:
        (m,) nearest-other distances.

    Raises:
        ValueError: If the set has fewer than two sensors.
    """
    if dist.shape[0] < 2:
        raise ValueError("a nearest-neighbour distance needs at least two sensors")
    d = dist.astype(np.float64, copy=True)
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def deployment_stats(dist: np.ndarray, dep: Deployment) -> DeployStats:
    """Per-deployment statistics of the module docstring.

    Args:
        dist: (n, n) distance matrix of all sensors.
        dep: The deployment.

    Returns:
        DeployStats of the deployment.
    """
    n = dist.shape[0]
    tgt_nn = dist[np.ix_(dep.targets, dep.observed)].min(axis=1)
    loo = nn_distances(dist[np.ix_(dep.observed, dep.observed)])
    q90 = float(np.quantile(loo, SPARSE_QUANTILE))
    tgt_med, loo_med = float(np.median(tgt_nn)), float(np.median(loo))
    return DeployStats(
        deploy=dep.deploy, n_targets=int(dep.targets.size), frac_targets=dep.targets.size / n,
        tgt_nn_med=tgt_med, loo_nn_med=loo_med, ratio=tgt_med / loo_med if loo_med > 0 else float("inf"),
        share_sparse=float(np.mean(tgt_nn > q90)), tgt_nn=tgt_nn, loo_q90=q90,
    )


def summarize_cell(stats: list[DeployStats]) -> dict[str, float]:
    """Median over deployments of the per-deployment statistics, plus the pooled share of sparse targets.

    Args:
        stats: Per-deployment statistics of one (dataset, hold-out) cell.

    Returns:
        Dict of cell-level statistics.

    Raises:
        ValueError: If stats is empty.
    """
    if not stats:
        raise ValueError("no deployments in the cell")
    med = {f: float(np.median([getattr(s, f) for s in stats]))
           for f in ("n_targets", "frac_targets", "tgt_nn_med", "loo_nn_med", "ratio", "share_sparse")}
    flags = np.concatenate([s.tgt_nn > s.loo_q90 for s in stats])
    med["share_sparse_pooled"] = float(flags.mean())
    med["n_targets_pooled"] = float(flags.size)
    med["n_deploy"] = float(len(stats))
    return med


def load_deployments(path: Path, n_sensors: int, keep: tuple[int, int] | None = None) -> list[Deployment]:
    """Read the deployments of one frozen splits file.

    Args:
        path: splits_*.npz file.
        n_sensors: Number of sensors of the dataset (checked against the file).
        keep: Inclusive range of deployment ids to keep; None keeps all.

    Returns:
        Deployments in file order.

    Raises:
        RuntimeError: If the file disagrees with the dataset, a target set is empty or invalid, or ids are missing.
    """
    out: list[Deployment] = []
    with np.load(path, allow_pickle=False) as z:
        if int(z["n_sensors"]) != n_sensors:
            raise RuntimeError(f"{path.name}: {int(z['n_sensors'])} sensors, data has {n_sensors}")
        t_concat, t_off = z["T_concat"].astype(np.int64), z["T_off"].astype(np.int64)
        for j, d in enumerate(z["deploy"].astype(np.int64).tolist()):
            if keep is not None and not keep[0] <= d <= keep[1]:
                continue
            tg = np.sort(t_concat[t_off[j]:t_off[j + 1]])
            if tg.size == 0 or np.unique(tg).size != tg.size or tg[0] < 0 or tg[-1] >= n_sensors:
                raise RuntimeError(f"{path.name}: deployment {d} has an invalid target set")
            obs = np.setdiff1d(np.arange(n_sensors), tg)
            if obs.size < 2:
                raise RuntimeError(f"{path.name}: deployment {d} leaves fewer than two observed sensors")
            out.append(Deployment(deploy=int(d), targets=tg, observed=obs))
    if keep is not None and sorted(x.deploy for x in out) != list(range(keep[0], keep[1] + 1)):
        raise RuntimeError(f"{path.name}: deployments {keep[0]}-{keep[1]} not all present")
    return out


def one_file(directory: Path, name: str, scheme: str) -> Path:
    """The single splits file of (dataset, scheme) in a directory.

    Raises:
        RuntimeError: If there is not exactly one.
    """
    hits = sorted(directory.glob(f"splits_{name}_{scheme}_*.npz"))
    if len(hits) != 1:
        raise RuntimeError(f"{directory}: expected one splits file for {name} {scheme}, found {len(hits)}")
    return hits[0]


def dataset_summary(name: str, z: Any, dist: np.ndarray) -> dict[str, Any]:
    """One row of datasets.csv.

    Args:
        name: Dataset name.
        z: The opened npz (values, valid, lat, lon, t_ns).
        dist: (n, n) great-circle distances in km.

    Returns:
        Dict of the row.
    """
    lat, lon, t_ns, valid = z["lat"].astype(float), z["lon"].astype(float), z["t_ns"].astype(np.int64), z["valid"]
    nn = nn_distances(dist)
    corners = haversine_matrix(np.array([lat.min(), lat.max()]), np.array([lon.min(), lon.max()]))
    step_min = float(np.median(np.diff(t_ns))) / 6e10
    t0 = datetime.fromtimestamp(int(t_ns[0]) // 10**9, tz=UTC)
    t1 = datetime.fromtimestamp(int(t_ns[-1]) // 10**9, tz=UTC)
    m = META[name]
    return {
        "dataset": name, "display": m["display"], "n_sensors": int(lat.size), "variable": m["variable"],
        "unit": m["unit"], "step_min": step_min, "start_utc": t0.strftime("%Y-%m-%d %H:%M"),
        "end_utc": t1.strftime("%Y-%m-%d %H:%M"), "n_steps": int(t_ns.size),
        "valid_share": float(valid.mean()), "nn_median_km": float(np.median(nn)),
        "nn_p90_km": float(np.quantile(nn, SPARSE_QUANTILE)), "n_nn_zero": int((nn == 0).sum()),
        "extent_diag_km": float(corners[0, 1]), "distance": "great-circle (R = 6371.0088 km)",
        "source": m["source"], "licence": m["licence"], "note": m["note"],
        "_t0": t0, "_t1": t1,
    }


def _fmt_step(step_min: float) -> str:
    return f"{step_min / 60:g} h" if step_min >= 60 else f"{step_min:g} min"


def _fmt_km(v: float) -> str:
    """Kilometres in the table: two decimals below 1 km, one decimal otherwise."""
    return f"{v:.2f}" if v < 1.0 else f"{v:.1f}"


def _tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def admin_units(path: Path) -> dict[str, dict[int, int]]:
    """admin_units.csv as {dataset: {deploy: n_targets}}."""
    out: dict[str, dict[int, int]] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["dataset"], {})[int(r["deploy"])] = int(r["n_targets"])
    return out


def tex_table(rows: list[dict[str, Any]], cluster_tgt: dict[str, float], header: str) -> str:
    """The tabular of the dataset table (booktabs), one row per dataset in DATASETS order."""
    lines = [f"% {header}",
             r"\begin{tabular}{@{}llrllrrl@{}}", r"\toprule",
             (r"Dataset & Variable & Sensors & Step & Period & NN dist. (km) & "
              r"Gap dist. (km) & Source \\"), r"\midrule"]
    for r in rows:
        name = r["dataset"]
        disp = r["display"] + (r"$^{\ast}$" if name == "nrel_al" else "")
        period = f"{r['_t0']:%Y-%m}--{r['_t1']:%Y-%m}"
        lines.append(f"{disp} & {r['variable']}{TEX_UNIT[name]} & {r['n_sensors']} & {_fmt_step(r['step_min'])} & "
                     f"{period} & {_fmt_km(r['nn_median_km'])} & {_fmt_km(cluster_tgt[name])} & "
                     f"{_tex_escape(r['source'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dict rows (keys starting with '_' dropped) to CSV."""
    keys = [k for k in rows[0] if not k.startswith("_")]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items() if k in keys})


def make_numbers(ds_rows: dict[str, dict[str, Any]], cells: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """The numbers the text cites, each with its definition."""
    num: dict[str, Any] = {}
    num["aqi437_nn_median_km"] = {
        "value": ds_rows["aqi437"]["nn_median_km"],
        "definition": "AQI-437, all 437 stations: median of the great-circle distance to the nearest other station",
        "reference": f"paper/figures/out/fig1_motivation.log: {FIG1_REFERENCE_NN_KM} km"}
    adm = cells[("aqi437", "admin")]
    num["aqi437_city_gap_median_km"] = {
        "value": adm["tgt_nn_med"],
        "definition": "AQI-437, the 40 leave-one-city-out deployments: per deployment the median over the city's "
                      "stations of the distance to the nearest remaining station, then the median over the 40",
        "n_deploy": int(adm["n_deploy"])}
    for name in ADMIN_DATASETS:
        c = cells[(name, "admin")]
        ref = E13_REFERENCE_SHARE[name]
        num[f"{name}_admin_share_sparse_pooled"] = {
            "value": c["share_sparse_pooled"],
            "definition": f"{META[name]['display']} administrative hold-out, all {int(c['n_targets_pooled'])} "
                          f"targets of the {int(c['n_deploy'])} deployments pooled: share whose distance to the "
                          "nearest observed sensor exceeds (strictly) the 0.9 quantile (np.quantile, linear) of the "
                          "leave-one-out NN distances of the observed sensors of the same deployment",
            "per_deploy_median": c["share_sparse"],
            "reference_E13_10_3": ref,
            "diff_pp": 100.0 * (c["share_sparse_pooled"] - ref)}
    for name in DATASETS:
        for scheme in SCHEMES + (("admin",) if name in ADMIN_DATASETS else ()):
            c = cells[(name, scheme)]
            num[f"ratio_{name}_{scheme}"] = {
                "value": c["ratio"],
                "definition": f"{META[name]['display']}, {scheme} hold-out, {int(c['n_deploy'])} deployments "
                              f"{c['deploy_first']}-{c['deploy_last']}: per deployment (median over targets of the "
                              "distance to the nearest observed sensor) / (median over observed sensors of the "
                              "leave-one-out NN distance), then the median over deployments",
                "median_over_deploys_tgt_nn_km": c["tgt_nn_med"],
                "median_over_deploys_loo_nn_km": c["loo_nn_med"]}
    return num


def numbers_md(num: dict[str, Any], header: str) -> str:
    """Markdown rendering of numbers.json."""
    out = ["# Numbers cited in the text (generated; do not edit)", "", header, ""]
    for k, v in num.items():
        out.append(f"- `{k}` = **{v['value']:.4g}**: {v['definition']}.")
        extra = {kk: vv for kk, vv in v.items() if kk not in ("value", "definition")}
        if extra:
            out.append("  " + "; ".join(f"{kk} = {vv:.4g}" if isinstance(vv, float) else f"{kk} = {vv}"
                                         for kk, vv in extra.items()))
    return "\n".join(out) + "\n"


def build(args: argparse.Namespace) -> None:
    """Compute every output of the module docstring."""
    out_dir = Path(args.out_dir)
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    header = f"Generated {stamp} by: {' '.join(shlex.quote(a) for a in sys.argv)}"
    units = admin_units(Path(args.admin_dir) / "admin_units.csv")
    ds_rows: dict[str, dict[str, Any]] = {}
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    for name in DATASETS:
        with np.load(Path(args.data_dir) / f"{name}.npz", allow_pickle=False) as z:
            dist = haversine_matrix(z["lat"].astype(float), z["lon"].astype(float))
            ds_rows[name] = dataset_summary(name, z, dist)
        n = dist.shape[0]
        logger.info("%s: %d sensors, NN median %.3f km", name, n, ds_rows[name]["nn_median_km"])
        jobs: list[tuple[str, Path, tuple[int, int] | None]] = [
            (s, one_file(Path(args.splits_dir), name, s), ABLATION_DEPLOYS[name]) for s in SCHEMES]
        if name in ADMIN_DATASETS:
            jobs.append(("admin", one_file(Path(args.admin_dir), name, "cluster"), None))
        for scheme, path, keep in jobs:
            deps = load_deployments(path, n, keep)
            if scheme == "admin":
                want = units[name]
                got = {d.deploy: int(d.targets.size) for d in deps}
                if got != want:
                    raise RuntimeError(f"{name} admin: deployments or target counts differ from admin_units.csv")
            stats = [deployment_stats(dist, d) for d in deps]
            c = summarize_cell(stats)
            c.update(dataset=name, scheme=scheme, deploy_first=min(d.deploy for d in deps),
                     deploy_last=max(d.deploy for d in deps), file=path.name)
            cells[(name, scheme)] = c
            logger.info("%s %s: %d deployments from %s, ratio %.3f, share_sparse %.3f (pooled %.3f)", name, scheme,
                        len(deps), path.name, c["ratio"], c["share_sparse"], c["share_sparse_pooled"])
    rows = [ds_rows[n] for n in DATASETS]
    write_csv(out_dir / "datasets.csv", rows)
    order = ["dataset", "scheme", "file", "deploy_first", "deploy_last", "n_deploy", "n_targets", "frac_targets",
             "tgt_nn_med", "loo_nn_med", "ratio", "share_sparse", "share_sparse_pooled", "n_targets_pooled"]
    write_csv(out_dir / "holdouts.csv", [{k: c[k] for k in order} for c in cells.values()])
    (out_dir / "tab_datasets.tex").write_text(
        tex_table(rows, {n: cells[(n, "cluster")]["tgt_nn_med"] for n in DATASETS}, header))
    num = make_numbers(ds_rows, cells)
    (out_dir / "numbers.json").write_text(json.dumps({"generated": header, "numbers": num}, indent=1) + "\n")
    (out_dir / "numbers.md").write_text(numbers_md(num, header))
    logger.info("wrote %s", out_dir)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the dataset table and the geometry statistics")
    b.add_argument("--data-dir", required=True)
    b.add_argument("--splits-dir", required=True)
    b.add_argument("--admin-dir", required=True)
    b.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "build.log", mode="w")])
    build(args)


if __name__ == "__main__":
    main()
