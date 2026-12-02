"""W66: does the density deficit rank the coverage loss better than the plain distance to the nearest monitored sensor?

Reads stored outputs only (no experiment, no fit, no tuned parameter); writes evidence/E12_deficit_vs_distance.md and
.csv. Two levels, both with the outcome of the paper (split conformal prediction, variant loo_global_sc, kriging and
linear predictor where available):

A. Cells (RQ2 "Methods", development data): the per-cell table of code/e12_di_baseline.py (cell mean index against
   the gap 0.9 - coverage over the 15 environmental and all 21 network x synthetic hold-out cells), rebuilt with that
   script's own functions and checked against evidence/E12_di_baseline.csv (the Spearman values must agree to 1e-12).
   Reported: rho(delta, gap), rho(rel_di, gap), their difference with a 95% percentile bootstrap interval (cells
   resampled with replacement), and rho(delta, rel_di) across cells.
B. Held-out states (RQ2 "Prospective tests", first confirmation): for AQS 2024 and 2022, the frozen prediction of
   each state's coverage (evidence/E17_frozen.json, P8, read through code/e17_conf_report.pred_vs_actual) and the gap
   distance of the state, the median over its hidden sensors of exp(log_d1) (km to the nearest monitored sensor;
   targets.csv of the e17fam group, as E27). Reported: rho(prediction, realized), rho(-distance, realized), their
   difference with a bootstrap interval (states resampled), rho(prediction, -distance), and the mean absolute error
   of the prediction against two constants (the mean realized coverage of the development year 2023, and the
   state's own year mean, in sample).

Bootstrap: 10,000 resamples, numpy default_rng(20261125); resamples with an undefined correlation are dropped and
counted.

Run (project root): OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python -I code/e12_deficit_vs_distance.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e11_dev as e11  # noqa: E402
import e12_deficit_index as edi  # noqa: E402
import e12_di_baseline as edb  # noqa: E402
import e17_conf_report as ecr  # noqa: E402

logger = logging.getLogger(__name__)

SEED = 20261125
N_BOOT = 10_000
SCP = "loo_global_sc"
GAPCAL = "gam_t_global_f01"
OUT_MD = ROOT / "evidence" / "E12_deficit_vs_distance.md"
OUT_CSV = ROOT / "evidence" / "E12_deficit_vs_distance.csv"


def rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (NaN if undefined)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(spearmanr(x, y).statistic)


def boot_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float, int]:
    """95% percentile interval of rho(a, y) - rho(b, y) over resampled units, and the number of dropped resamples."""
    n = y.size
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ix = rng.integers(0, n, n)
        out[i] = rho(a[ix], y[ix]) - rho(b[ix], y[ix])
    ok = np.isfinite(out)
    return float(np.percentile(out[ok], 2.5)), float(np.percentile(out[ok], 97.5)), int((~ok).sum())


def cells_frame() -> pd.DataFrame:
    """The per-cell table of e12_di_baseline.report, rebuilt with its own functions and default inputs."""
    a = argparse.Namespace(data_dir=Path("data"), splits_dir=Path("splits/cloud_c9i_20261111"),
                           e12_dir=Path("runs/e12_ours"), cache=Path("runs/_e12_deficit_20261111_224951"))
    with threadpool_limits(limits=1):
        geo = pd.read_csv(ROOT / a.cache / "geometry_targets.csv")
        gdep = pd.read_csv(ROOT / a.cache / "geometry_deploy.csv")
        datasets = sorted(set(geo["dataset"]), key=list(edb.E12_OURS_RANGES).index)
        dtg, _ddep = edb.compute_di(ROOT / a.data_dir, ROOT / a.splits_dir, datasets)
        slopes = edi.read_deploy(ROOT / a.e12_dir, datasets)
        res = edb.ed.read_targets(ROOT / a.e12_dir, datasets, list(e11.TARGET_COLUMNS), edi.VARIANTS)
        res = res.merge(gdep[edb.DKEY], on=edb.DKEY)
        idx = edi.add_indices(geo, gdep, slopes).rename(columns={"delta_loo": "delta", "delta_loo_d1": "delta_d1"})
        idx = idx[[*edb.KEY, "base", "delta", "delta_d1"]].merge(dtg.drop(columns=["d1"]), on=edb.KEY, how="left")
        t = idx.merge(edi.outcomes(res), on=[*edb.KEY, "base"], how="left")
        return edb.cell_table(edb.deploy_table(t, res))


def part_cells(rng: np.random.Generator) -> tuple[list[dict[str, object]], list[str]]:
    """Section A: rows for the CSV and lines for the report; raises if the reproduction check fails."""
    cells = cells_frame()
    ref = pd.read_csv(ROOT / "evidence" / "E12_di_baseline.csv")
    ref = ref[ref["level"] == "cell"]
    csp = edb.cell_spearman(cells)
    chk = csp.merge(ref[["set", "index", "base", "rho"]], on=["set", "index", "base"], suffixes=("", "_ref"))
    worst = float(np.max(np.abs(chk["rho"] - chk["rho_ref"])))
    if len(chk) != len(ref) or worst > 1e-12:
        raise RuntimeError(f"cell table does not reproduce evidence/E12_di_baseline.csv (max diff {worst:g})")
    gap_col = "gap" if "gap" in cells.columns else [c for c in cells.columns if c.startswith("gap")][0]
    rows: list[dict[str, object]] = []
    lines = ["## A. Cells (development data; outcome: gap 0.9 - coverage of split CP)", "",
             f"Reproduction check against evidence/E12_di_baseline.csv: {len(chk)} correlations, max |diff| {worst:.1e}.",
             "", "| Cells | Base | rho(deficit, gap) | rho(rel. log-distance, gap) | Difference [95% CI] | "
                 "rho(deficit, rel. log-distance) |", "|---|---|---|---|---|---|"]
    for label, sel in (("15 environmental", cells["dataset"].isin(edb.ENV)), ("all 21", cells["dataset"].notna())):
        for base in ("krg", "lr"):
            g = cells[sel & (cells["base"] == base)]
            y, a_, b_ = (g[c].to_numpy(dtype=float) for c in (gap_col, "delta", "rel_di"))
            r_a, r_b = rho(a_, y), rho(b_, y)
            lo, hi, drop = boot_diff(a_, b_, y, rng)
            r_ab = rho(a_, b_)
            rows.append({"level": "cells", "set": label, "base": base, "n": len(g), "rho_deficit": r_a,
                         "rho_distance": r_b, "diff": r_a - r_b, "diff_lo": lo, "diff_hi": hi, "dropped": drop,
                         "rho_deficit_distance": r_ab})
            lines.append(f"| {label} ({len(g)}) | {base} | {r_a:.3f} | {r_b:.3f} | {r_a - r_b:+.3f} "
                         f"[{lo:+.3f}, {hi:+.3f}] | {r_ab:.3f} |")
    lines += ["", "Relative log-distance = log d1(v) minus the mean leave-one-out log d1 of the monitored sensors (no "
              "slope; e12_di_baseline rel_di). Deficit = Delta of the paper (delta_loo).", ""]
    return rows, lines


def part_states(rng: np.random.Generator) -> tuple[list[dict[str, object]], list[str]]:
    """Section B: rows for the CSV and lines for the report."""
    frozen = json.loads((ROOT / "evidence" / "E17_frozen.json").read_text(encoding="utf-8"))
    m = ecr.MStar(**{k: frozen["mstar"][k] for k in ("pool", "variant", "synth_variant", "synth_source")})
    fy = {y["year"]: y for y in frozen["years"]}
    dev = pd.read_csv(ROOT / "evidence" / "E13_admin_compare.csv")
    dev = dev[(dev["dataset"] == "aqs_pm25") & (dev["base"] == "krg") & (dev["variant"] == SCP)
              & (dev["version"] == "network")]
    dev_mean = 100.0 * float(dev["actual"].mean())
    rows: list[dict[str, object]] = []
    lines = ["## B. Held-out AQS states (frozen predictions of the first confirmation; kriging; split CP)", "",
             f"Development year 2023: {len(dev)} states, mean realized coverage {dev_mean:.2f}%.", "",
             "| Year | States | rho(prediction, realized) | rho(-distance, realized) | Difference [95% CI] | "
             "rho(prediction, -distance) | MAE prediction | MAE 2023 mean | MAE own mean |",
             "|---|---|---|---|---|---|---|---|---|"]
    for year in ("2024", "2022"):
        yd = ecr.load_year(fy[year], ["ours", "e17fam"], m, ROOT / "runs" / "e17_conf", {})
        j, r0, n, _ = ecr.pred_vs_actual(yd, "krg", "pred_" + SCP, {"group": "ours", "variant": SCP})
        tg = yd.groups["e17fam"].targets
        tg = tg[(tg["split"] == "admin") & (tg["base"] == "krg") & (tg["variant"] == GAPCAL)]
        gap = tg.assign(d1=np.exp(tg["log_d1"].to_numpy(dtype=float))).groupby("deploy")["d1"].median()
        j = j.assign(deploy=j["deploy"].astype(int)).set_index("deploy")
        j["gap_km"] = gap.reindex(j.index)
        if j["gap_km"].isna().any():
            raise RuntimeError(f"{year}: states without a gap distance")
        pred = 100.0 * j["pred"].to_numpy(dtype=float)
        cov = 100.0 * j["cov"].to_numpy(dtype=float)
        dist = j["gap_km"].to_numpy(dtype=float)
        r_p, r_d = rho(pred, cov), rho(-dist, cov)
        if abs(r_p - r0) > 1e-12:
            raise RuntimeError(f"{year}: rho {r_p} differs from the report's {r0}")
        lo, hi, drop = boot_diff(pred, -dist, cov, rng)
        rec = {"level": "states", "set": f"AQS {year}", "base": "krg", "n": int(n), "rho_deficit": r_p,
               "rho_distance": r_d, "diff": r_p - r_d, "diff_lo": lo, "diff_hi": hi, "dropped": drop,
               "rho_deficit_distance": rho(pred, -dist), "mae_pred": float(np.abs(pred - cov).mean()),
               "mae_dev_mean": float(np.abs(dev_mean - cov).mean()), "mae_own_mean": float(np.abs(cov.mean() - cov).mean()),
               "cov_mean": float(cov.mean()), "cov_sd": float(cov.std(ddof=1)), "pred_mean": float(pred.mean()),
               "pred_sd": float(pred.std(ddof=1)), "gap_km_median": float(np.median(dist))}
        rows.append(rec)
        lines.append(f"| {year} | {n} | {r_p:.3f} | {r_d:.3f} | {r_p - r_d:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                     f"{rec['rho_deficit_distance']:.3f} | {rec['mae_pred']:.2f} | {rec['mae_dev_mean']:.2f} | "
                     f"{rec['mae_own_mean']:.2f} |")
    lines += ["", "Distance = median over the state's hidden sensors of the distance to the nearest monitored sensor "
              "(km). MAE in points of coverage; 'own mean' uses the realized coverages of the same year (in sample).",
              ""]
    return rows, lines


def main(argv: list[str] | None = None) -> int:
    """Write the report and the CSV (see the module docstring)."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = np.random.default_rng(SEED)
    rows_a, lines_a = part_cells(rng)
    rows_b, lines_b = part_states(rng)
    head = ["# Density deficit against the distance to the nearest monitored sensor (W66)", "",
            f"Generated by `code/e12_deficit_vs_distance.py`; bootstrap {N_BOOT} resamples, seed {SEED}; stored "
            "outputs only.", ""]
    OUT_MD.write_text("\n".join(head + lines_a + lines_b) + "\n", encoding="utf-8")
    pd.DataFrame(rows_a + rows_b).to_csv(OUT_CSV, index=False, float_format="%.6f")
    logger.info("wrote %s and %s", OUT_MD.relative_to(ROOT), OUT_CSV.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
