"""E29 diagnostic: does LSCP-QR-D beat GapCal on the IGNNK predictor by moving the centre or by its width?

Design: plan/E29_diag.md (written before any number of this script was computed). No existing file is changed.

``run`` re-runs code/e29_ignnk_opp.py (unchanged, through its own ``main``) for one AQS 2024 whole-state deployment
into a scratch directory, with two scoring functions wrapped only to keep the per-pair arrays they receive:
e11_dev.evaluate (GapCal gam_t_global_f01 and Split CP loo_global_sc: |error| and half-widths) and
e29_ignnk_opp.evaluate_interval (LSCP-QR-D lscp_jx_dist: signed residual and bounds). The variant of each call is read
from the caller's loop variable ``var`` and checked afterwards against the run's own targets.csv (same per-target
width). The gate compares the run's targets.csv with the reported output runs/e29_ignnk_opp/y2024/<chunk>/ value by
value; a deployment that does not pass is not used.

``summarize`` compares four intervals in residual space (the interval score is translation invariant), r the signed
residual, w the GapCal half-width, [lo, hi] LSCP-QR-D, m = (lo + hi) / 2:
G = [-w, w], L = [lo, hi], Gc = [m - w, m + w], L0 = [-(hi - lo) / 2, (hi - lo) / 2],
per deployment over all counted pairs (coverage, mean width, mean interval score, MAE of r and of r - m), then the
deployment mean of coverage and the geometric mean of the per-deployment interval-score ratios to G.

Run (project root; one deployment = one process = one core, about 20 min):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e29_diag.py run --deploy 1000 --out-root runs/_e29_diag
    .venv/bin/python -I code/e29_diag.py summarize --out-root runs/_e29_diag --out evidence/E29_diag
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

logger = logging.getLogger(__name__)

ALPHA = 0.1
DEPLOYS = (1000, 1009, 1018, 1027, 1036, 1045)
REF = ROOT / "runs" / "e29_ignnk_opp" / "y2024"
KEEP_SYM = ("gam_t_global_f01", "loo_global_sc")
KEEP_INT = ("lscp_jx_dist",)


def chunk(d: int) -> str:
    """Directory name of deployment d."""
    return f"aqs_pm25_cluster_{d}_{d + 1}"


def run(deploy: int, out_root: Path) -> int:
    """Re-run E29 for one deployment with the scoring inputs kept; write arrays.npz and gate.json.

    Args:
        deploy: Deployment number (1000-1045).
        out_root: Scratch root; the run goes to <out_root>/<chunk>.

    Returns:
        0 if the gate passed, 1 otherwise.
    """
    import e11_dev
    import e29_ignnk_opp as e29

    out = out_root / chunk(deploy)
    if out.exists():
        logger.error("%s exists; not overwritten", out)
        return 1
    kept: dict[str, dict[str, np.ndarray]] = {}
    orig_eval, orig_int = e11_dev.evaluate, e29.evaluate_interval

    def eval_wrap(abs_err: np.ndarray, keep: np.ndarray, w: np.ndarray, alpha: float = ALPHA) -> Any:
        var = sys._getframe(1).f_locals.get("var")
        if var in KEEP_SYM:
            kept[var] = {"abs_err": np.array(abs_err, dtype=np.float64), "keep": np.array(keep, dtype=bool),
                         "w": np.array(np.broadcast_to(np.asarray(w, dtype=np.float64)[None, :] if np.ndim(w) == 1
                                                       else np.asarray(w, dtype=np.float64), np.shape(abs_err)))}
        return orig_eval(abs_err, keep, w, alpha)

    def int_wrap(resid: np.ndarray, keep: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = ALPHA) -> Any:
        var = sys._getframe(1).f_locals.get("var")
        if var in KEEP_INT:
            shp = np.shape(keep)
            kept[var] = {"resid": np.array(resid, dtype=np.float64), "keep": np.array(keep, dtype=bool),
                         "lo": np.array(np.broadcast_to(lo, shp), dtype=np.float64),
                         "hi": np.array(np.broadcast_to(hi, shp), dtype=np.float64)}
        return orig_int(resid, keep, lo, hi, alpha)

    e11_dev.evaluate, e29.evaluate_interval = eval_wrap, int_wrap
    try:
        rc = e29.main(["run", "--splits-dir", "splits/e17_conf_y2024_fam", "--data-dir", "data_e17/y2024",
                       "--fold-by", "mask", "--out-dir", str(out), "--log-file", str(out / "run.log"),
                       "--datasets", "aqs_pm25", "--schemes", "cluster", "--deploy-start", str(deploy),
                       "--deploy-end", str(deploy + 1)])
    finally:
        e11_dev.evaluate, e29.evaluate_interval = orig_eval, orig_int
    missing = [v for v in (*KEEP_SYM, *KEEP_INT) if v not in kept]
    gate: dict[str, Any] = {"deploy": deploy, "rc": rc, "missing": missing}
    new = pd.read_csv(out / "targets.csv")
    ref = pd.read_csv(REF / chunk(deploy) / "targets.csv")
    gate["rows_equal"] = bool(len(new) == len(ref) and list(new.columns) == list(ref.columns))
    diffs = {}
    if gate["rows_equal"]:
        for c in new.columns:
            if pd.api.types.is_numeric_dtype(new[c]):
                a, b = new[c].to_numpy(float), ref[c].to_numpy(float)
                both_nan = np.isnan(a) & np.isnan(b)
                d = np.where(both_nan, 0.0, np.abs(a - b))
                diffs[c] = float(np.nanmax(d)) if d.size else 0.0
            elif not new[c].astype(str).equals(ref[c].astype(str)):
                diffs[c] = math.inf
    gate["max_abs_diff"] = diffs
    gate["passed"] = bool(rc in (0, None) and not missing and gate["rows_equal"]
                          and all(v == 0.0 for v in diffs.values()))
    # variant check: the kept half-widths give the run's own per-target width
    for var in KEEP_SYM:
        if var in kept:
            k = kept[var]
            wid = np.where(k["keep"], 2 * k["w"], 0.0).sum(axis=0) / np.maximum(k["keep"].sum(axis=0), 1)
            rows = new[new["variant"] == var]
            gate[f"width_check_{var}"] = float(np.nanmax(np.abs(np.sort(wid[k["keep"].sum(axis=0) > 0])
                                                                - np.sort(rows["width"].dropna().to_numpy()))))
    np.savez_compressed(out / "arrays.npz", **{f"{v}__{a}": arr for v, d in kept.items() for a, arr in d.items()})
    (out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n", encoding="utf-8")
    logger.info("deploy %d: gate %s", deploy, "passed" if gate["passed"] else "FAILED")
    return 0 if gate["passed"] else 1


def _score(r: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[float, float, float]:
    """Coverage, mean width and mean interval score of [lo, hi] for residuals r (1-D, counted pairs only)."""
    cov = float(np.mean((lo <= r) & (r <= hi)))
    wid = float(np.mean(hi - lo))
    isc = float(np.mean((hi - lo) + (2 / ALPHA) * (np.maximum(lo - r, 0) + np.maximum(r - hi, 0))))
    return cov, wid, isc


def summarize(out_root: Path, out: Path) -> int:
    """Write <out>.csv (per deployment) and <out>.md (summary) from the deployments whose gate passed.

    Args:
        out_root: Scratch root of ``run``.
        out: Output path without suffix.

    Returns:
        0 if at least one deployment passed, 1 otherwise.
    """
    rows = []
    for d in DEPLOYS:
        g = out_root / chunk(d) / "gate.json"
        if not g.exists() or not json.loads(g.read_text())["passed"]:
            logger.warning("deploy %d: no passed gate, left out", d)
            continue
        z = np.load(out_root / chunk(d) / "arrays.npz")
        keep = z["lscp_jx_dist__keep"]
        if not np.array_equal(keep, z["gam_t_global_f01__keep"]):
            raise RuntimeError(f"{d}: counted pairs differ between GapCal and LSCP-QR-D")
        r = z["lscp_jx_dist__resid"][keep]
        if np.max(np.abs(np.abs(r) - z["gam_t_global_f01__abs_err"][keep])) > 1e-9:
            raise RuntimeError(f"{d}: |signed residual| differs from GapCal's |error|")
        w = z["gam_t_global_f01__w"][keep]
        lo, hi = z["lscp_jx_dist__lo"][keep], z["lscp_jx_dist__hi"][keep]
        m = (lo + hi) / 2
        rec: dict[str, Any] = {"deploy": d, "n_pairs": int(r.size), "mae_ignnk": float(np.mean(np.abs(r))),
                               "mae_centre": float(np.mean(np.abs(r - m)))}
        for name, (a, b) in {"G": (-w, w), "L": (lo, hi), "Gc": (m - w, m + w),
                             "L0": (-(hi - lo) / 2, (hi - lo) / 2)}.items():
            rec[f"cov_{name}"], rec[f"width_{name}"], rec[f"is_{name}"] = _score(r, a, b)
        rows.append(rec)
    if not rows:
        logger.error("no deployment passed its gate")
        return 1
    df = pd.DataFrame(rows)
    out.with_suffix(".csv").parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False, float_format="%.6f")
    lines = [f"# E29 diagnostic (plan/E29_diag.md): {len(df)} AQS 2024 states, IGNNK predictor", "",
             "Deployment-mean coverage (%), mean width, mean interval score; ratio = geometric mean of per-state "
             "interval-score ratios to G (min-max over states).", "",
             "| Interval | Coverage | Width | Interval score | Ratio to G |", "|---|---|---|---|---|"]
    for name, label in (("G", "G: GapCal"), ("L", "L: LSCP-QR-D"), ("Gc", "Gc: GapCal width at LSCP centre"),
                        ("L0", "L0: LSCP width at IGNNK centre")):
        ratio = df[f"is_{name}"] / df["is_G"]
        lines.append(f"| {label} | {100 * df[f'cov_{name}'].mean():.1f} | {df[f'width_{name}'].mean():.2f} | "
                     f"{df[f'is_{name}'].mean():.2f} | {math.exp(np.log(ratio).mean()):.3f} "
                     f"({ratio.min():.3f}-{ratio.max():.3f}) |")
    lines += ["", f"MAE of the IGNNK prediction {df['mae_ignnk'].mean():.2f}; MAE around the LSCP-QR-D centre "
              f"{df['mae_centre'].mean():.2f} (means over states).", "",
              f"States: {', '.join(str(int(x)) for x in df['deploy'])}; per-state rows in {out.with_suffix('.csv').name}."]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("wrote %s.md/.csv", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line: run | summarize (see the module docstring)."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--deploy", type=int, required=True, choices=DEPLOYS)
    pr.add_argument("--out-root", type=Path, required=True)
    ps = sub.add_parser("summarize")
    ps.add_argument("--out-root", type=Path, required=True)
    ps.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    if a.cmd == "run":
        return run(a.deploy, a.out_root)
    return summarize(a.out_root, a.out)


if __name__ == "__main__":
    sys.exit(main())
