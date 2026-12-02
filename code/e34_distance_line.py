"""E34: a distance line against the frozen density-deficit prediction of each state's coverage (post hoc, W66).

plan/E34_distance_line_design.md, written before this script was run. Stored outputs and coordinates only.

Training: the 60 E12 deployments of AQS 2023 (random, cluster, isolated), outcome cov_loo_global_sc, exactly the
training table of the frozen P8 rule (code/e13_admin_predict.e12_training). Two least-squares lines fitted there with
e13_admin_predict.fit_line, per base (krg, lr), predictions clipped to [0, 1]:
  * the density-deficit line (x = deployment mean of delta, median-slope rule), refitted only to check that the
    training table is the frozen one; the predictions compared are the frozen ones (evidence/E17_conf_predictions_*);
  * the distance line (primary): x = deployment mean of rel_di = log max(d1, 1e-3 km) minus the mean log
    leave-one-out nearest-neighbour distance of the monitored sensors (code/e12_di_baseline.deployment_di);
  * secondary, reported only: x = deployment mean of log DI = log max(d1, 1e-3) - log dbar.
Test: the held-out AQS states of 2024 and 2022 (realized coverage of loo_global_sc, group ours, read as P8 through
code/e17_conf_report.pred_vs_actual); secondary: the 44 states of 2023 (evidence/E13_admin_compare.csv). Metric:
mean absolute error in points; difference MAE(distance) - MAE(deficit) with a 95% percentile bootstrap interval over
states (10,000 resamples, numpy default_rng(20261126)).

Acceptance before any comparison is written (design section 4): the refitted deficit line equals the frozen one to
four decimals and reproduces every frozen state prediction within 1e-6 (six decimals stored); the targets' d1 agree with the stored log_d1
(1e-9); MAE of the frozen prediction equals evidence/E12_deficit_vs_distance.csv (1e-6). Exit 1 and no report if a
check fails.

Run (project root): OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python -I code/e34_distance_line.py
Writes evidence/E34_distance_line.md and .csv.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "cloud"))

import e12_di_baseline as edb  # noqa: E402
import e13_admin_predict as eap  # noqa: E402
import e17_conf_report as ecr  # noqa: E402

logger = logging.getLogger(__name__)

NAME = "aqs_pm25"
SCP = "loo_global_sc"
DKEY = ["dataset", "scheme", "deploy"]
SEED = 20261126
N_BOOT = 10_000
CACHE = ROOT / "runs" / "_e12_deficit_20261111_224951"
E12_DIR = ROOT / "runs" / "e12_ours"
E12_DATA, E12_SPLITS = ROOT / "data", ROOT / "splits" / "cloud_c9i_20261111"
YEARS = {"2024": (ROOT / "data_e17" / "y2024", ROOT / "splits" / "e17_conf_y2024_admin",
                  ROOT / "evidence" / "E17_conf_predictions_y2024.csv"),
         "2022": (ROOT / "data_e17" / "y2022", ROOT / "splits" / "e17_conf_y2022_admin",
                  ROOT / "evidence" / "E17_conf_predictions_y2022.csv"),
         "2023": (ROOT / "data", ROOT / "splits" / "admin_20261111", ROOT / "evidence" / "E13_admin_predictions.csv")}
FROZEN_LINE = {"krg": (0.9095, -0.2232), "lr": (0.9102, -0.2292)}
MAE_REF = {"2024": 5.93, "2022": 6.10}  # evidence/E12_deficit_vs_distance.md, part B (kriging), checked to 1e-6 below
OUT_MD = ROOT / "evidence" / "E34_distance_line.md"
OUT_CSV = ROOT / "evidence" / "E34_distance_line.csv"


class CheckFailed(RuntimeError):
    """An acceptance check of the design's section 4 failed."""


def training() -> pd.DataFrame:
    """The 60 AQS E12 deployments per base: delta_mean, cov_loo_global_sc, mean rel_di and log_di."""
    train, _med, _slopes = eap.e12_training(CACHE, E12_DIR)
    train = train[train["dataset"] == NAME]
    dtg, _ = edb.compute_di(E12_DATA, E12_SPLITS, [NAME])
    geo = dtg.groupby(DKEY, sort=False)[["rel_di", "log_di"]].mean().reset_index()
    out = train.merge(geo, on=DKEY, how="left")
    if out[["rel_di", "log_di"]].isna().any().any() or len(out) != 2 * 60:
        raise CheckFailed(f"training table: {len(out)} rows, missing distances {out['rel_di'].isna().sum()}")
    return out


def state_geometry(data_dir: Path, splits_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per state: mean rel_di and log_di; per target: d1 (for the check against the stored log_d1)."""
    cfg = eap.es.cfg_e11()
    ds = eap.e10.load_dataset(data_dir, NAME, cfg)
    recs = eap.es.load_splits(splits_dir, [NAME])[(NAME, eap.ADMIN_SCHEME)]
    n_all = ds.values.shape[1]
    dep, tgt = [], []
    for i in sorted(recs):
        unobs = recs[i]["T"].astype(int)
        obs = np.setdiff1d(np.arange(n_all), unobs, assume_unique=True)
        g = edb.deployment_di(ds.dist, obs, unobs)
        dep.append({"deploy": int(i), "rel_di": float(g.rel_di.mean()), "log_di": float(g.log_di.mean())})
        tgt.append(pd.DataFrame({"deploy": int(i), "sensor": unobs, "d1": g.d1}))
    return pd.DataFrame(dep), pd.concat(tgt, ignore_index=True)


def predict(line: Any, x: np.ndarray) -> np.ndarray:
    """a + s x clipped to [0, 1]."""
    return np.clip(line.intercept + line.slope * np.asarray(x, dtype=float), 0.0, 1.0)


def realized(year: str, base: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Per state: frozen prediction and realized coverage (fractions); the e17fam targets (None for 2023)."""
    if year == "2023":
        c = pd.read_csv(ROOT / "evidence" / "E13_admin_compare.csv")
        c = c[(c["dataset"] == NAME) & (c["variant"] == SCP) & (c["version"] == "network") & (c["base"] == base)]
        return c.rename(columns={"actual": "cov"})[["deploy", "pred", "cov"]].astype({"deploy": int}), None
    frozen = json.loads((ROOT / "evidence" / "E17_frozen.json").read_text(encoding="utf-8"))
    m = ecr.MStar(**{k: frozen["mstar"][k] for k in ("pool", "variant", "synth_variant", "synth_source")})
    fy = {y["year"]: y for y in frozen["years"]}
    yd = ecr.load_year(fy[year], ["ours", "e17fam"], m, ROOT / "runs" / "e17_conf", {})
    j, _r, _n, _ = ecr.pred_vs_actual(yd, base, "pred_" + SCP, {"group": "ours", "variant": SCP})
    tg = yd.groups["e17fam"].targets
    tg = tg[(tg["split"] == "admin") & (tg["base"] == base)][["deploy", "sensor", "log_d1"]].drop_duplicates()
    return j[["deploy", "pred", "cov"]].astype({"deploy": int}), tg


def boot_diff(e_a: np.ndarray, e_b: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile interval of mean|e_a| - mean|e_b| over states resampled with replacement."""
    n = e_a.size
    ix = rng.integers(0, n, (N_BOOT, n))
    d = np.abs(e_a)[ix].mean(axis=1) - np.abs(e_b)[ix].mean(axis=1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation."""
    return float(spearmanr(x, y).statistic)


def run() -> tuple[list[dict[str, Any]], list[str]]:
    """All checks, then the comparison rows and the report lines."""
    rng = np.random.default_rng(SEED)
    train = training()
    lines_fit, checks = {}, []
    for base in ("krg", "lr"):
        tb = train[train["base"] == base]
        y = tb[f"cov_{SCP}"].to_numpy(dtype=float)
        fits = {k: eap.fit_line(tb[col].to_numpy(dtype=float), y)
                for k, col in (("deficit", "delta_mean"), ("distance", "rel_di"), ("logdi", "log_di"))}
        a0, s0 = FROZEN_LINE[base]
        ok = round(fits["deficit"].intercept, 4) == a0 and round(fits["deficit"].slope, 4) == s0
        checks.append(f"{base}: refitted deficit line a = {fits['deficit'].intercept:.6f}, s = {fits['deficit'].slope:.6f} "
                      f"(frozen {a0}, {s0}) -> {'ok' if ok else 'DIFF'}")
        if not ok:
            raise CheckFailed(checks[-1])
        lines_fit[base] = fits
    rows: list[dict[str, Any]] = []
    for year, (data_dir, splits_dir, pred_csv) in YEARS.items():
        geo, tgt = state_geometry(data_dir, splits_dir)
        pf = pd.read_csv(pred_csv, dtype={"unit_id": str})
        pf = pf[pf["dataset"] == NAME]
        for base in ("krg", "lr"):
            fits = lines_fit[base]
            st, tg = realized(year, base)
            p = pf[pf["base"] == base][["deploy", "delta_mean", f"pred_{SCP}"]].astype({"deploy": int})
            st = st.merge(p, on="deploy", how="left").merge(geo, on="deploy", how="left")
            if st[["delta_mean", "rel_di"]].isna().any().any():
                raise CheckFailed(f"{year} {base}: states without geometry or frozen prediction")
            rep = predict(fits["deficit"], st["delta_mean"].to_numpy())
            dev = float(np.max(np.abs(rep - st[f"pred_{SCP}"].to_numpy(dtype=float))))
            dev2 = float(np.max(np.abs(st["pred"].to_numpy(dtype=float) - st[f"pred_{SCP}"].to_numpy(dtype=float))))
            checks.append(f"{year} {base}: refitted deficit line vs frozen predictions max |diff| {dev:.1e}; "
                          f"compared prediction vs frozen file {dev2:.1e}")
            if dev > 1e-6 or dev2 > 1e-9:
                raise CheckFailed(checks[-1])
            if tg is not None:
                mm = tg.merge(tgt, on=["deploy", "sensor"], how="outer", indicator=True)
                both = mm[mm["_merge"] == "both"]
                gap = float(np.max(np.abs(np.log(np.maximum(both["d1"], 1e-3)) - both["log_d1"])))
                checks.append(f"{year} {base}: d1 vs stored log_d1 over {len(both)} targets ({(mm['_merge'] != 'both').sum()} "
                              f"unmatched): max |diff| {gap:.1e}")
                if gap > 1e-9 or (mm["_merge"] != "both").any():
                    raise CheckFailed(checks[-1])
            cov = 100.0 * st["cov"].to_numpy(dtype=float)
            e_def = 100.0 * st["pred"].to_numpy(dtype=float) - cov
            e_dis = 100.0 * predict(fits["distance"], st["rel_di"].to_numpy()) - cov
            e_ldi = 100.0 * predict(fits["logdi"], st["log_di"].to_numpy()) - cov
            mae_def = float(np.abs(e_def).mean())
            if base == "krg" and year in MAE_REF and abs(round(mae_def, 2) - MAE_REF[year]) > 1e-6:
                raise CheckFailed(f"{year}: MAE deficit {mae_def:.4f} vs E12_deficit_vs_distance {MAE_REF[year]}")
            lo, hi = boot_diff(e_dis, e_def, rng)
            lo2, hi2 = boot_diff(e_ldi, e_def, rng)
            rows.append({"year": year, "base": base, "n": len(st), "mae_deficit": mae_def,
                         "mae_distance": float(np.abs(e_dis).mean()), "diff": float(np.abs(e_dis).mean()) - mae_def,
                         "diff_lo": lo, "diff_hi": hi, "mae_logdi": float(np.abs(e_ldi).mean()),
                         "diff_logdi": float(np.abs(e_ldi).mean()) - mae_def, "diff_logdi_lo": lo2,
                         "diff_logdi_hi": hi2, "bias_deficit": float(e_def.mean()), "bias_distance": float(e_dis.mean()),
                         "bias_logdi": float(e_ldi.mean()), "rho_deficit": rho(e_def + cov, cov),
                         "rho_distance": rho(e_dis + cov, cov), "rho_logdi": rho(e_ldi + cov, cov),
                         "cov_mean": float(cov.mean())})
    fit_lines = [f"- {b} {k}: a = {f.intercept:.4f}, s = {f.slope:+.4f}, R^2 = {f.r2:.3f}, n = {f.n}, x range "
                 f"[{f.x_min:+.3f}, {f.x_max:+.3f}]" for b, fs in lines_fit.items() for k, f in fs.items()]
    return rows, checks + [""] + fit_lines


def report(rows: list[dict[str, Any]], notes: list[str]) -> None:
    """Write the markdown and the CSV."""
    head = ["# E34: distance line against the density deficit, coverage of held-out AQS states (post hoc)", "",
            "Design: plan/E34_distance_line_design.md (written before this run). Script: code/e34_distance_line.py. "
            f"Bootstrap {N_BOOT} resamples over states, seed {SEED}. Coverage of split CP (loo_global_sc); MAE in "
            "points; Diff = MAE(distance line) - MAE(density deficit).", "", "## Acceptance checks and fitted lines",
            "", *[f"- {c}" if c and not c.startswith("- ") else c for c in notes], "",
            "## Comparison", "",
            "| Year | Base | States | MAE deficit | MAE distance (rel. log) | Diff [95% CI] | MAE log DI | Diff [95% CI] | "
            "Bias deficit / distance / log DI | rho deficit / distance / log DI |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        head.append(f"| {r['year']} | {r['base']} | {r['n']} | {r['mae_deficit']:.2f} | {r['mae_distance']:.2f} | "
                    f"{r['diff']:+.2f} [{r['diff_lo']:+.2f}, {r['diff_hi']:+.2f}] | {r['mae_logdi']:.2f} | "
                    f"{r['diff_logdi']:+.2f} [{r['diff_logdi_lo']:+.2f}, {r['diff_logdi_hi']:+.2f}] | "
                    f"{r['bias_deficit']:+.2f} / {r['bias_distance']:+.2f} / {r['bias_logdi']:+.2f} | "
                    f"{r['rho_deficit']:.3f} / {r['rho_distance']:.3f} / {r['rho_logdi']:.3f} |")
    head += ["", "Primary comparison (design section 5): kriging, 2024 and 2022, rel. log-distance line."]
    OUT_MD.write_text("\n".join(head) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, float_format="%.6f")


def main() -> int:
    """Run the checks and, if they pass, write the report; 0 on success, 1 if a check fails."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        with threadpool_limits(limits=1):
            rows, notes = run()
    except CheckFailed as exc:
        logger.error("acceptance check failed, nothing written: %s", exc)
        return 1
    for n in notes:
        logger.info("%s", n)
    report(rows, notes)
    logger.info("wrote %s and %s", OUT_MD.relative_to(ROOT), OUT_CSV.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
