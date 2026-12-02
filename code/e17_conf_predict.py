"""E17 confirmation, P8: SCP-b coverage of the leave-one-state-out deployments predicted from geometry, before any run.

plan/E17_design.md sections 3.1 and 4 (P8). A thin wrapper of code/e13_admin_predict.py (not changed): the same
functions, the same rules and the same fitted values. The slopes b_med, the prediction lines (per network and over
the five environmental networks), the constant rules and the residual quantiles are all fitted on the 2023 E12
deployments only (runs/e12_ours, geometry cache runs/_e12_deficit_20261111_224951), exactly as for the 2023
pre-registration evidence/E13_admin_predictions.*; a new year contributes only geometry: its data directory (sensor
count and coordinates enter the computation) and its administrative splits (T and the stored Gamma "full").

The only departure from `e13_admin_predict.py predict` is that its module constant ADMIN_DATASETS is set to
("aqs_pm25",) while this script runs (the new years exist for AQS only; every function of the module reads the
constant at call time). Per deployment everything is computed per dataset (the Standardizer is fitted on the
deployment's own Gamma), and the pooled "5 env" rules are fitted on the E12 training table, which does not depend
on ADMIN_DATASETS; so the AQS rows equal those of the 2023 run. Subcommand `accept` checks this on the 2023 inputs.

Subcommands:
  * predict --year Y: data_e17/yY, splits/e17_conf_yY_admin -> evidence/E17_conf_predictions_yY.{md,csv,sha256}
    (refuses to overwrite). CSV columns and number format are those of evidence/E13_admin_predictions.csv.
  * accept: the same code path on the 2023 inputs (data, splits/admin_20261111), written to
    runs/_e17_conf_predict_accept_<timestamp>/, then the AQS rows compared with evidence/E13_admin_predictions.csv
    as text (cell for cell) and as numbers; result in accept.txt; exit 1 if any cell differs.

Run (from the project root; one process, every thread pool limited to 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .venv/bin/python -I code/e17_conf_predict.py \
    predict --year 2024
    (and --year 2022; acceptance: .venv/bin/python -I code/e17_conf_predict.py accept)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import shlex
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e12_deficit_opponents as edo
import e12_density as ed
import e13_admin_predict as eap

__all__ = ["DATASET", "Outputs", "compare_rows", "main", "mean_table", "only_dataset", "run_predict", "state_names"]

logger = logging.getLogger(__name__)

DATASET = "aqs_pm25"
E13_CSV = Path("evidence/E13_admin_predictions.csv")
E13_CSV_SHA256 = "0e92dab64f43208e75d7da16e5bcb0c9ebe602dced064a03473f4f715b6750d3"
MAIN_VARIANT = "loo_global_sc"


@dataclass(frozen=True)
class Outputs:
    """Paths of one prediction run."""

    md: Path
    csv: Path
    sha: Path


@contextmanager
def only_dataset(name: str) -> Iterator[None]:
    """Set e13_admin_predict.ADMIN_DATASETS to (name,) for the duration, then restore it."""
    old = eap.ADMIN_DATASETS
    eap.ADMIN_DATASETS = (name,)
    try:
        yield
    finally:
        eap.ADMIN_DATASETS = old


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_names(sites_csv: Path) -> dict[str, str]:
    """State code (two digits) to state name from the AQS site list (first name seen per code)."""
    out: dict[str, str] = {}
    if not sites_csv.exists():
        return out
    with sites_csv.open(newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            c = r.get("State Code", "").strip()
            if len(c) == 2 and c.isdigit() and c not in out:
                out[c] = r.get("State Name", "").strip()
    return out


def mean_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Mean predicted coverage and mean 80% bounds per base, variant and version (network / 5 env).

    Args:
        pred: Prediction table in the CSV layout (pred_/lo_/hi_<variant>, pred_pool_/... for the line variants).

    Returns:
        base, variant, version, n_dep, mean_pred, mean_lo, mean_hi, n_lt85.
    """
    rows = []
    for base in eap.BASES:
        b = pred[pred["base"] == base]
        for v in eap.VARIANTS:
            versions = [("network", "")] + ([("5 env", "pool_")] if v in eap.LINE_VARIANTS else [])
            for ver, pre in versions:
                p = b[f"pred_{pre}{v}"]
                rows.append({"base": base, "variant": v, "version": ver, "n_dep": len(b), "mean_pred": p.mean(),
                             "mean_lo": b[f"lo_{pre}{v}"].mean(), "mean_hi": b[f"hi_{pre}{v}"].mean(),
                             "n_lt85": int((p < 0.85).sum())})
    return pd.DataFrame(rows)


def _compute(data_dir: Path, splits_dir: Path, cache: Path, e12_dir: Path, e12_cheap: Path
             ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], float]:
    """The computation of e13_admin_predict.run_predict for DATASET only.

    Returns:
        (prediction table in the CSV layout, median slopes, rules, check lines, geometry seconds).
    """
    t0 = time.perf_counter()
    with only_dataset(DATASET), threadpool_limits(limits=1):
        adm_geo, adm_dep = eap.admin_geometry(data_dir, splits_dir)
        sec_geo = time.perf_counter() - t0
        train, med, _slopes = eap.e12_training(cache, e12_dir)
        rules = eap.fit_rules(train)
        adm = eap.deploy_summary(eap.target_delta(adm_geo, adm_dep, med))
        units = pd.read_csv(splits_dir / "admin_units.csv", dtype={"unit_id": str})
        units = units[units["dataset"] == DATASET]
        adm = adm.merge(units[["dataset", "deploy", "unit_type", "unit_id", "n_targets"]], on=["dataset", "deploy"],
                        how="left")
        pred = eap.predict(adm, rules)
        scp_b = edo.read_opponents([e12_cheap], "cheap", [eap.CHEAP_METHOD]) if e12_cheap.exists() \
            else pd.DataFrame()
        if not scp_b.empty:
            scp_b = scp_b[scp_b["predictor"].isin(list(eap.BASES)) & (scp_b["score"] == "abs")]
        checks = eap.build_checks(adm_geo, adm_dep, units, train, scp_b)
    cols = ["dataset", "deploy", "unit_type", "unit_id", "n_targets", "base", "delta_mean", "delta_median",
            "delta_p90", "share_gt"]
    cols += [f"{p}_{v}" for v in eap.VARIANTS for p in ("pred", "lo", "hi")]
    cols += [f"{p}_pool_{v}" for v in eap.LINE_VARIANTS for p in ("pred", "lo", "hi")]
    pred = pred[cols].rename(columns={"share_gt": f"share_delta_gt_{eap.DELTA_THRESH}"})
    return pred, med, rules, checks, sec_geo


def _unit_table(pred: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """Per deployment: state, n_targets and the main-version prediction with its 80% interval, KRG and LR."""
    k = pred[pred["base"] == "krg"].set_index("deploy")
    lr = pred[pred["base"] == "lr"].set_index("deploy")
    v = MAIN_VARIANT
    return pd.DataFrame({
        "deploy": k.index, "state": k["unit_id"], "name": [names.get(str(c), "") for c in k["unit_id"]],
        "n_targets": k["n_targets"], "delta_mean_krg": k["delta_mean"],
        "krg_pred": k[f"pred_{v}"], "krg_lo": k[f"lo_{v}"], "krg_hi": k[f"hi_{v}"],
        "lr_pred": lr.loc[k.index, f"pred_{v}"], "lr_lo": lr.loc[k.index, f"lo_{v}"],
        "lr_hi": lr.loc[k.index, f"hi_{v}"],
        "krg_pred_5env": k[f"pred_pool_{v}"], "lr_pred_5env": lr.loc[k.index, f"pred_pool_{v}"],
    }).reset_index(drop=True)


@only_dataset(DATASET)  # the report helpers of e13_admin_predict also loop over ADMIN_DATASETS
def run_predict(label: str, data_dir: Path, splits_dir: Path, cache: Path, e12_dir: Path, e12_cheap: Path,
                out: Outputs, sites_csv: Path, command: str, overwrite: bool = False,
                note: str | None = None) -> pd.DataFrame:
    """Compute and write the predictions of one year (CSV, markdown, sha256 file).

    Args:
        label: Year label used in the report title.
        data_dir: Data directory (contains clean/aqs_pm25.npz).
        splits_dir: Administrative splits of that data directory.
        cache: E12 geometry cache.
        e12_dir: E12 ours runs (slopes, coverage).
        e12_cheap: E12 cheap runs (check only).
        out: Output paths.
        sites_csv: AQS site list (state names in the report only).
        command: Command line recorded in the report.
        overwrite: Allow overwriting existing outputs.
        note: Replaces the pre-registration statement of the report (used by the acceptance run).

    Returns:
        The prediction table (CSV layout).

    Raises:
        FileExistsError: If an output exists and overwrite is False.
    """
    for p in (out.md, out.csv, out.sha):
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists; refusing to overwrite a pre-registration")
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.perf_counter()
    pred, med, rules, checks, sec_geo = _compute(data_dir, splits_dir, cache, e12_dir, e12_cheap)
    out.csv.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out.csv, index=False, float_format="%.6f")
    pred_r = pred.rename(columns={f"share_delta_gt_{eap.DELTA_THRESH}": "share_gt"})
    sec = time.perf_counter() - t0
    npz = data_dir / "clean" / f"{DATASET}.npz"
    split_files = sorted(splits_dir.glob(f"splits_{DATASET}_cluster_*.npz"))
    names = state_names(sites_csv)
    mt = mean_table(pred)
    main = mt[(mt["variant"] == MAIN_VARIANT) & (mt["version"] == "network")]
    keep_fit = {DATASET, f"{DATASET} {eap.CONST_SCHEME}", "5 env"}
    s = [f"# E17 confirmation, P8: coverage predicted from geometry before any run (AQS {label})", "",
         f"- Generated: {started} (wall {sec:.0f} s; administrative geometry {sec_geo:.0f} s).",
         f"- Command: `{command}`",
         (note or ("- **This file was generated before any method run of the "
                   "confirmation stage**: no prediction, calibration or coverage "
                   "computation has been run on the data of this year. This script "
                   "reads only the coordinates (loaded by e10_local.load_dataset; "
                   "only the number of sites and the distances computed from "
                   "latitude and longitude, r_sph, enter the computation), the "
                   "leave-one-state-out split (T and the stored Gamma 'full') and "
                   "the E12 deployment results of 2023.")),
         (f"- Data {npz} (sha256 {_sha256(npz)}); splits {splits_dir}: "
          + ", ".join(f"{p.name} ({_sha256(p)[:16]})" for p in split_files)
          + f", admin_units.csv ({_sha256(splits_dir / 'admin_units.csv')[:16]})."),
         (f"- Rules: code/e13_admin_predict.py (sha256 {_sha256(_CODE_DIR / 'e13_admin_predict.py')[:16]}) unchanged, "
          f"ADMIN_DATASETS set to ('{DATASET}',). Slopes, lines, constants and residual quantiles fitted on the 2023 "
          f"E12 deployments only ({e12_dir}, cache {cache}); the same rules and fitted values as the 2023 "
          f"pre-registration {E13_CSV} (sha256 {E13_CSV_SHA256[:16]}). The fitted values are listed in section 3."),
         f"- Outputs: {out.csv} (one row per deployment x base, columns of {E13_CSV}), {out.sha}.", "",
         "## 1. Main version and the P8 reading", "",
         (f"The main prediction is `{MAIN_VARIANT}` (= SCP-b), the **network** version (rule fitted on the AQS E12 "
          "deployments; the version compared with the actual coverage for 2023). The '5 env' version (rule fitted on "
          "the five environmental networks pooled) is reported alongside. Constant rules for gam_nt_global and t_gbm "
          "(mean coverage of the AQS E12 cluster deployments) and the loo_t_sc line are carried as in 2023. P8 "
          "(plan/E17_design.md section 4): Spearman correlation between the predicted and the actual SCP-b coverage "
          "over the states >= 0.6 and |mean predicted - mean actual| <= 3 points, per year and base."), "",
         "Mean of the main prediction over the deployments (coverage in %):", "",
         ed._md(main[["base", "n_dep", "mean_pred", "mean_lo", "mean_hi", "n_lt85"]],
                {"mean_pred": "pct", "mean_lo": "pct", "mean_hi": "pct"}), "",
         "All variants and versions (means over deployments, %; n_lt85: deployments predicted below 85%):", "",
         ed._md(mt, {"mean_pred": "pct", "mean_lo": "pct", "mean_hi": "pct"}), "",
         "## 2. Checks", "", *checks, "",
         "## 3. Fitted values (2023 E12 only; coverage as a fraction)", "",
         "Median slopes b_med:", "", ed._md(med[med["dataset"] == DATASET], {"b1": "+.5f", "b2": "+.5f", "b3": "+.5f"}),
         "", "Rules used for AQS (line_own_b is a reference fit, not used to predict):", "",
         eap._fmt_rules(rules[rules["fit_on"].isin(keep_fit)]), "",
         "## 4. Index of the deployments", "", *eap.delta_lines(pred_r, rules),
         (f"delta_mean = deployment mean of b_med . (z_v - z-bar_LOO); n_below/above_e12: deployments outside the "
          f"x range of the 2023 E12 training deployments of the network rule (the line is extrapolated there); "
          f"mean_share_gt: mean share (%) of targets with delta > {eap.DELTA_THRESH}."), "",
         "## 5. Per state (main version; coverage in %)", "",
         ed._md(_unit_table(pred, names), {"delta_mean_krg": "+.3f",
                                           **{c: "pct" for c in ("krg_pred", "krg_lo", "krg_hi", "lr_pred", "lr_lo",
                                                                 "lr_hi", "krg_pred_5env", "lr_pred_5env")}}), "",
         "## 6. Summary in the 2023 layout", "", *eap.summary_lines(pred_r, DATASET)]
    out.md.write_text("\n".join(s), encoding="utf-8")
    out.sha.write_text("".join(f"{_sha256(p)}  {p}\n" for p in (out.md, out.csv)), encoding="utf-8")
    logger.info("wrote %s, %s, %s in %.1f s", out.md, out.csv, out.sha, sec)
    return pred


def compare_rows(new_csv: Path, ref_csv: Path, dataset: str = DATASET) -> dict[str, object]:
    """Compare the rows of one dataset of two prediction CSVs, as text and as numbers.

    Args:
        new_csv: CSV written by this script.
        ref_csv: Reference CSV (evidence/E13_admin_predictions.csv).
        dataset: Dataset whose rows are compared.

    Returns:
        dict with columns_equal, n_new, n_ref, order_equal, text_equal (every cell after sorting by deploy, base),
        n_cells_differ, max_abs_diff (numeric columns).
    """
    a = pd.read_csv(new_csv, dtype=str, keep_default_na=False)
    b = pd.read_csv(ref_csv, dtype=str, keep_default_na=False)
    a, b = a[a["dataset"] == dataset], b[b["dataset"] == dataset]
    res: dict[str, object] = {"columns_equal": list(a.columns) == list(b.columns), "n_new": len(a), "n_ref": len(b)}
    key = ["deploy", "base"]
    res["order_equal"] = a[key].to_numpy().tolist() == b[key].to_numpy().tolist()
    if not res["columns_equal"] or len(a) != len(b):
        res.update({"text_equal": False, "n_cells_differ": -1, "max_abs_diff": float("nan")})
        return res
    a = a.assign(_d=a["deploy"].astype(int)).sort_values(["_d", "base"]).drop(columns="_d").reset_index(drop=True)
    b = b.assign(_d=b["deploy"].astype(int)).sort_values(["_d", "base"]).drop(columns="_d").reset_index(drop=True)
    diff = a.to_numpy() != b.to_numpy()
    num = [c for c in a.columns if c not in ("dataset", "unit_type", "unit_id", "base")]
    an = a[num].replace("", "nan").astype(np.float64).to_numpy()
    bn = b[num].replace("", "nan").astype(np.float64).to_numpy()
    both_nan = np.isnan(an) & np.isnan(bn)
    d = np.where(both_nan, 0.0, np.abs(an - bn))
    res.update({"text_equal": not diff.any(), "n_cells_differ": int(diff.sum()),
                "max_abs_diff": float(np.nanmax(d)) if d.size else 0.0})
    return res


def _cmd(argv: list[str] | None) -> str:
    return " ".join(shlex.quote(a) for a in (sys.argv if argv is None else ["code/e17_conf_predict.py", *argv]))


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 on success; 1 when the acceptance finds a differing cell.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("predict", "accept"):
        p = sub.add_parser(name)
        if name == "predict":
            p.add_argument("--year", required=True, choices=["2024", "2022"])
            p.add_argument("--overwrite", action="store_true")
        p.add_argument("--cache", type=Path, default=Path("runs/_e12_deficit_20261111_224951"))
        p.add_argument("--e12-dir", type=Path, default=Path("runs/e12_ours"))
        p.add_argument("--e12-cheap", type=Path, default=Path("runs/e12_cheap"))
        p.add_argument("--sites-csv", type=Path, default=Path("data/raw_aqs/aqs_sites.csv"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    common = {"cache": args.cache, "e12_dir": args.e12_dir, "e12_cheap": args.e12_cheap, "sites_csv": args.sites_csv,
              "command": _cmd(argv)}
    if args.cmd == "predict":
        y = args.year
        stem = Path("evidence") / f"E17_conf_predictions_y{y}"
        run_predict(y, Path(f"data_e17/y{y}"), Path(f"splits/e17_conf_y{y}_admin"),
                    out=Outputs(stem.with_suffix(".md"), stem.with_suffix(".csv"), stem.with_suffix(".sha256")),
                    overwrite=args.overwrite, **common)
        return 0
    if _sha256(E13_CSV) != E13_CSV_SHA256:
        raise RuntimeError(f"{E13_CSV} sha256 differs from the recorded {E13_CSV_SHA256}")
    d = Path("runs") / f"_e17_conf_predict_accept_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=False)
    out = Outputs(d / "predictions_2023.md", d / "predictions_2023.csv", d / "predictions_2023.sha256")
    run_predict("2023 (acceptance)", Path("data"), Path("splits/admin_20261111"), out=out, **common,
                note=("- Acceptance run (not a prior prediction): the same code path recomputed with the inputs of 2023, the "
                      f"AQS rows compared cell by cell with {E13_CSV}; the result is in accept.txt in the same directory."))
    res = compare_rows(out.csv, E13_CSV)
    ok = bool(res["text_equal"]) and bool(res["columns_equal"])
    lines = [f"acceptance {'PASS' if ok else 'FAIL'}: AQS rows of {out.csv} vs {E13_CSV} (sha256 {E13_CSV_SHA256})",
             *(f"{k}: {v}" for k, v in res.items()), f"command: {_cmd(argv)}"]
    (d / "accept.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("%s", "; ".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
