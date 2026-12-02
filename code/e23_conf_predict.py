"""E23, E8: Split CP coverage of the leave-one-country-out EEA deployments predicted from geometry, before any run.

plan/E23_design.md section 3 (E8). The same rule as the E17 confirmation's P8 (code/e17_conf_predict.py, imported, not
changed; it wraps code/e13_admin_predict.py, also unchanged): slopes b_med, the prediction lines, the constant rules
and the residual quantiles are fitted on the 2023 E12 deployments only (runs/e12_ours, geometry cache
runs/_e12_deficit_20261111_224951); a new network contributes only geometry: its data directory (sensor count and
coordinates enter the computation) and its administrative splits (T and the stored Gamma "full" of
splits/e23_eea<year>_admin). The computation is e17_conf_predict._compute itself and the CSV is written as there
(float_format "%.6f"), so the columns and the number format are those of evidence/E17_conf_predictions_y2024.csv.

The EEA data keep the dataset name aqs_pm25 (plan/E23_design.md section 1), so the "network" line read for every
country is the line fitted on the AQS E12 deployments; this is what the design asks for (E8: only the rank correlation
is judged; the mean difference is reported, because that line was fitted on the US network). The markdown says so and
counts the countries whose index lies outside the x range of the 2023 training deployments (the line is extrapolated
there).

Subcommands:
  * predict --year 2024|2025: data_e23/eea<year>, splits/e23_eea<year>_admin ->
    evidence/E23_predictions_eea<year>.{csv,md,sha256} (refuses to overwrite). --data-dir, --splits-dir and --out-stem
    override the inputs and outputs (used by accept).
  * accept: (1) the same code path on AQS 2024 (data_e17/y2024, splits/e17_conf_y2024_admin) compared cell by cell
    with evidence/E17_conf_predictions_y2024.csv; (2) for every EEA year whose evidence CSV exists, the same
    computation on the fake-readings copy data_e23/dry<year> compared cell by cell with that CSV (the readings do not
    enter the prediction). Outputs in runs/_e23_conf_predict_accept_<timestamp>/ (accept.txt); exit 1 if a cell
    differs or an evidence CSV is missing.

Run (from the project root; one process, every thread pool limited to 1 thread):
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONHASHSEED=0 .venv/bin/python -I code/e23_conf_predict.py predict --year 2024
    (then --year 2025; acceptance afterwards: ... code/e23_conf_predict.py accept)

"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e12_density as ed
import e13_admin_predict as eap
import e17_conf_predict as ecp

__all__ = ["DATASET", "EEA_YEARS", "Outputs", "compute", "country_codes", "extrapolated", "main", "run_predict",
           "unit_table", "write_csv"]

logger = logging.getLogger(__name__)

DATASET = ecp.DATASET  # aqs_pm25 (kept for the EEA data on purpose)
MAIN_VARIANT = ecp.MAIN_VARIANT  # loo_global_sc
EEA_YEARS: tuple[str, ...] = ("2024", "2025")
E17_REF_CSV = Path("evidence/E17_conf_predictions_y2024.csv")
E17_REF_SHA256 = "aa9c357e836f83b4fe898ad70141a0626c19bf4934387a3d681e55a18516ea07"  # plan/E17_conf_inputs.md section 5
CACHE = Path("runs/_e12_deficit_20261111_224951")
E12_DIR = Path("runs/e12_ours")
E12_CHEAP = Path("runs/e12_cheap")
FLOAT_FORMAT = "%.6f"  # as e17_conf_predict.run_predict


@dataclass(frozen=True)
class Outputs:
    """Paths of one prediction run."""

    md: Path
    csv: Path
    sha: Path

    @classmethod
    def of(cls, stem: Path) -> Outputs:
        """stem.md, stem.csv, stem.sha256."""
        return cls(stem.with_suffix(".md"), stem.with_suffix(".csv"), stem.with_suffix(".sha256"))


def eea_paths(year: str) -> tuple[Path, Path, Path]:
    """(data directory, administrative splits, evidence stem) of an EEA year."""
    return (Path(f"data_e23/eea{year}"), Path(f"splits/e23_eea{year}_admin"),
            Path("evidence") / f"E23_predictions_eea{year}")


def compute(data_dir: Path, splits_dir: Path, cache: Path = CACHE, e12_dir: Path = E12_DIR,
            e12_cheap: Path = E12_CHEAP) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], float]:
    """e17_conf_predict._compute (the E17 P8 computation, AQS rules) on one data and splits directory.

    Returns:
        (prediction table in the CSV layout, median slopes, rules, check lines, geometry seconds).
    """
    return ecp._compute(data_dir, splits_dir, cache, e12_dir, e12_cheap)


def write_csv(pred: pd.DataFrame, path: Path) -> None:
    """Write the prediction table as e17_conf_predict.run_predict does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(path, index=False, float_format=FLOAT_FORMAT)


def country_codes(meta_json: Path) -> dict[str, str]:
    """Country number (two digits, the unit_id of admin_units.csv) -> ISO code, from the clean meta.json.

    Raises:
        KeyError: If the meta.json has no rules.country_number.
    """
    meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
    return {str(num): str(code) for code, num in meta["rules"]["country_number"].items()}


def extrapolated(pred: pd.DataFrame, rules: pd.DataFrame, codes: dict[str, str]) -> pd.DataFrame:
    """Per base: the x range of the 2023 training deployments of the network line and the countries outside it.

    Args:
        pred: Prediction table (CSV layout).
        rules: Fitted rules (e13_admin_predict.fit_rules).
        codes: Country number -> code.

    Returns:
        base, x_min, x_max, n_dep, n_below, n_above, below (codes), above (codes).
    """
    rows = []
    for base in eap.BASES:
        fit = eap._rule(rules, MAIN_VARIANT, "line", DATASET, base)
        p = pred[(pred["dataset"] == DATASET) & (pred["base"] == base)]
        x = p["delta_mean"].to_numpy(dtype=float)
        ids = p["unit_id"].astype(str).to_numpy()
        lo, hi = x < fit.x_min, x > fit.x_max
        rows.append({"base": base, "x_min": fit.x_min, "x_max": fit.x_max, "n_dep": len(p), "n_below": int(lo.sum()),
                     "n_above": int(hi.sum()), "below": ", ".join(codes.get(i, i) for i in ids[lo]) or "-",
                     "above": ", ".join(codes.get(i, i) for i in ids[hi]) or "-"})
    return pd.DataFrame(rows)


def unit_table(pred: pd.DataFrame, codes: dict[str, str]) -> pd.DataFrame:
    """Per country: e17_conf_predict's per-unit table with the country code in place of the state name."""
    t = ecp._unit_table(pred, {})
    return t.assign(name=[codes.get(str(c), "") for c in t["state"]]).rename(
        columns={"state": "country_no", "name": "country"})


def _cmd(argv: list[str] | None) -> str:
    return shlex.join(["code/e23_conf_predict.py", *(sys.argv[1:] if argv is None else argv)])


@ecp.only_dataset(DATASET)  # the report helpers of e13_admin_predict loop over ADMIN_DATASETS
def run_predict(label: str, data_dir: Path, splits_dir: Path, out: Outputs, meta_json: Path, command: str,
                overwrite: bool = False, note: str | None = None) -> pd.DataFrame:
    """Compute and write the predictions of one EEA year (CSV, markdown, sha256 file).

    Args:
        label: Year label used in the title.
        data_dir: Data directory (contains clean/aqs_pm25.npz).
        splits_dir: Administrative splits of that data directory.
        out: Output paths.
        meta_json: Clean meta.json of the year (country codes only; no reading is used).
        command: Command line recorded in the report.
        overwrite: Allow overwriting existing outputs.
        note: Replaces the pre-registration statement (acceptance runs).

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
    pred, med, rules, checks, sec_geo = compute(data_dir, splits_dir)
    write_csv(pred, out.csv)
    sec = time.perf_counter() - t0
    codes = country_codes(meta_json)
    pred_r = pred.rename(columns={f"share_delta_gt_{eap.DELTA_THRESH}": "share_gt"})
    npz = data_dir / "clean" / f"{DATASET}.npz"
    split_files = sorted(splits_dir.glob(f"splits_{DATASET}_cluster_*.npz"))
    mt = ecp.mean_table(pred)
    main = mt[(mt["variant"] == MAIN_VARIANT) & (mt["version"] == "network")]
    ex = extrapolated(pred, rules, codes)
    keep_fit = {DATASET, f"{DATASET} {eap.CONST_SCHEME}", "5 env"}
    n_out = {r["base"]: r["n_below"] + r["n_above"] for r in ex.to_dict("records")}
    s = [f"# E23, E8: Split CP coverage predicted from geometry before any run (EEA {label}, leave one country out)", "",
         f"- Generated: {started} (wall {sec:.0f} s; administrative geometry {sec_geo:.0f} s).",
         f"- Command: `{command}`",
         (note or ("- **This file was generated before any method run on the EEA data**: "
                   "no prediction, calibration, residual or coverage computation has been "
                   "run on the readings of this year. This script reads only the "
                   "coordinates (loaded by e10_local.load_dataset; only the number of "
                   "sites and the distances computed from latitude and longitude, r_sph, "
                   "enter the computation), the split by country (T and the stored Gamma "
                   "'full') and the E12 deployment results of 2023; meta.json is used only "
                   "to turn country numbers into country codes.")),
         (f"- Data {npz} (sha256 {ecp._sha256(npz)}); splits {splits_dir}: "
          + ", ".join(f"{p.name} ({ecp._sha256(p)[:16]})" for p in split_files)
          + f", admin_units.csv ({ecp._sha256(splits_dir / 'admin_units.csv')[:16]}); country codes from {meta_json}."),
         (f"- Rules: code/e17_conf_predict.py (sha256 {ecp._sha256(_CODE_DIR / 'e17_conf_predict.py')[:16]}) and "
          f"code/e13_admin_predict.py (sha256 {ecp._sha256(_CODE_DIR / 'e13_admin_predict.py')[:16]}) unchanged, "
          f"ADMIN_DATASETS set to ('{DATASET}',). Slopes, lines, constants and residual quantiles fitted on the 2023 "
          f"E12 deployments only ({E12_DIR}, cache {CACHE}); the same rules and fitted values as the E17 P8 prediction "
          f"{E17_REF_CSV} (sha256 {E17_REF_SHA256[:16]}). The fitted values are listed in section 3."),
         f"- Outputs: {out.csv} (one row per deployment x base, columns of {E17_REF_CSV}), {out.sha}.", "",
         "## 1. Main version, the network line and the E8 reading", "",
         (f"The main prediction is `{MAIN_VARIANT}` (Split CP, SCP-b), the **network** version. The EEA data keep the "
          f"dataset name `{DATASET}`, so the network line used for every country is the one fitted on the **AQS** "
          "(US EPA) E12 deployments of 2023. plan/E23_design.md section 3, E8, asks for exactly this: a line fitted on "
          "the US network, applied to the geometry of the European network. E8 judges only the ranking: Spearman "
          "correlation between the predicted and the actual Split CP coverage over the countries >= 0.6, per year and "
          "base; the difference of the means is reported, not judged. The '5 env' version (line fitted on the five "
          "environmental networks pooled) and the other variants are carried as in E17."), "",
         (f"**Countries whose index lies outside the x range of the 2023 training deployments of the network line** "
          f"(the line is extrapolated there): KRG {n_out.get('krg', 0)}, LR {n_out.get('lr', 0)} of "
          f"{int(ex['n_dep'].max()) if len(ex) else 0}."), "",
         ed._md(ex, {"x_min": "+.3f", "x_max": "+.3f"}), "",
         "Mean of the main prediction over the deployments (coverage in %):", "",
         ed._md(main[["base", "n_dep", "mean_pred", "mean_lo", "mean_hi", "n_lt85"]],
                {"mean_pred": "pct", "mean_lo": "pct", "mean_hi": "pct"}), "",
         "All variants and versions (means over deployments, %; n_lt85: deployments predicted below 85%):", "",
         ed._md(mt, {"mean_pred": "pct", "mean_lo": "pct", "mean_hi": "pct"}), "",
         "## 2. Checks", "", *checks, "",
         "## 3. Fitted values (2023 E12 only; coverage as a fraction)", "",
         "Median slopes b_med:", "", ed._md(med[med["dataset"] == DATASET], {"b1": "+.5f", "b2": "+.5f", "b3": "+.5f"}),
         "", "Rules used (line_own_b is a reference fit, not used to predict):", "",
         eap._fmt_rules(rules[rules["fit_on"].isin(keep_fit)]), "",
         "## 4. Index of the deployments", "", *eap.delta_lines(pred_r, rules),
         (f"delta_mean = deployment mean of b_med . (z_v - z-bar_LOO); n_below/above_e12: deployments outside the "
          f"x range of the 2023 E12 training deployments of the network rule (the line is extrapolated there); "
          f"mean_share_gt: mean share (%) of targets with delta > {eap.DELTA_THRESH}."), "",
         "## 5. Per country (main version; coverage in %)", "",
         ed._md(unit_table(pred, codes), {"delta_mean_krg": "+.3f",
                                          **{c: "pct" for c in ("krg_pred", "krg_lo", "krg_hi", "lr_pred", "lr_lo",
                                                                "lr_hi", "krg_pred_5env", "lr_pred_5env")}}), "",
         "## 6. Summary in the 2023 layout", "", *eap.summary_lines(pred_r, DATASET)]
    out.md.write_text("\n".join(s), encoding="utf-8")
    out.sha.write_text("".join(f"{ecp._sha256(p)}  {p}\n" for p in (out.md, out.csv)), encoding="utf-8")
    logger.info("wrote %s, %s, %s in %.1f s", out.md, out.csv, out.sha, sec)
    return pred


def accept(out_dir: Path, years: tuple[str, ...] = EEA_YEARS) -> tuple[bool, list[str]]:
    """The two acceptance checks (module docstring); writes the recomputed CSVs into out_dir.

    Returns:
        (all passed, report lines).
    """
    lines: list[str] = []
    ok = True
    sha = ecp._sha256(E17_REF_CSV) if E17_REF_CSV.is_file() else "(missing)"
    if sha != E17_REF_SHA256:
        lines.append(f"FAIL {E17_REF_CSV}: sha256 {sha} != recorded {E17_REF_SHA256}")
        ok = False
    t0 = time.perf_counter()
    pred, *_ = compute(Path("data_e17/y2024"), Path("splits/e17_conf_y2024_admin"))
    new = out_dir / "aqs2024_predictions.csv"
    write_csv(pred, new)
    res = ecp.compare_rows(new, E17_REF_CSV)
    good = bool(res["text_equal"]) and bool(res["columns_equal"])
    ok &= good
    lines.append(f"{'PASS' if good else 'FAIL'} AQS 2024 through this code path ({time.perf_counter() - t0:.0f} s): "
                 f"{new} vs {E17_REF_CSV}: " + ", ".join(f"{k} {v}" for k, v in res.items())
                 + f"; byte-identical {new.read_bytes() == E17_REF_CSV.read_bytes()}")
    for y in years:
        _data, splits, stem = eea_paths(y)
        ref = stem.with_suffix(".csv")
        if not ref.is_file():
            lines.append(f"FAIL EEA {y}: {ref} does not exist (run predict first)")
            ok = False
            continue
        t0 = time.perf_counter()
        pred, *_ = compute(Path(f"data_e23/dry{y}"), splits)
        new = out_dir / f"dry{y}_predictions.csv"
        write_csv(pred, new)
        res = ecp.compare_rows(new, ref)
        good = bool(res["text_equal"]) and bool(res["columns_equal"])
        ok &= good
        lines.append(f"{'PASS' if good else 'FAIL'} EEA {y} on the fake readings data_e23/dry{y} "
                     f"({time.perf_counter() - t0:.0f} s): {new} vs {ref} (sha256 {ecp._sha256(ref)}): "
                     + ", ".join(f"{k} {v}" for k, v in res.items())
                     + f"; byte-identical {new.read_bytes() == ref.read_bytes()}")
    return ok, lines


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 on success; 1 when the acceptance fails.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--year", required=True, choices=list(EEA_YEARS))
    p.add_argument("--data-dir", type=Path, default=None, help="default data_e23/eea<year>")
    p.add_argument("--splits-dir", type=Path, default=None, help="default splits/e23_eea<year>_admin")
    p.add_argument("--out-stem", type=Path, default=None, help="default evidence/E23_predictions_eea<year>")
    p.add_argument("--overwrite", action="store_true")
    a = sub.add_parser("accept")
    a.add_argument("--years", nargs="+", choices=list(EEA_YEARS), default=list(EEA_YEARS))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = _cmd(argv)
    if args.cmd == "predict":
        y = args.year
        data, splits, stem = eea_paths(y)
        data, splits = args.data_dir or data, args.splits_dir or splits
        stem = args.out_stem or stem
        note = None if (args.data_dir, args.splits_dir) == (None, None) else (
            f"- --data-dir / --splits-dir used ({data}, {splits}); not the formal prediction written beforehand.")
        run_predict(y, data, splits, Outputs.of(stem), Path(f"data_e23/eea{y}/clean/{DATASET}.meta.json"), command,
                    overwrite=args.overwrite, note=note)
        return 0
    d = Path("runs") / f"_e23_conf_predict_accept_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=False)
    ok, lines = accept(d, tuple(args.years))
    text = [f"acceptance {'PASS' if ok else 'FAIL'}", *lines, f"command: {command}"]
    (d / "accept.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    logger.info("%s", "\n".join(text))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
