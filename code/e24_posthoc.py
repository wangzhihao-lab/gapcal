"""E24 (post hoc, plan/E24_posthoc_design.md section 1): what orders the coverage lost by split conformal prediction.

For every data set and predictor, over the deployments (held-out regions), Spearman rank correlations of the
deployment coverage of split conformal prediction (loo_global_sc of the e17fam outputs) with

  (i)   the frozen prediction of the density deficit, pred_loo_global_sc of the stored prediction file;
  (ii)  index C = mean interval width of GapCal (gam_t_global_f01) / mean interval width of split conformal
        prediction, both from targets.csv, weighted by n_pairs over the rows with a finite width (both widths are
        known before deployment);
  (iii) delta_mean of the prediction file (the density deficit itself);

and the rank correlation of index C with the coverage gained by GapCal (GapCal coverage - split CP coverage).
Nothing is fitted. Deployment coverage = sum(n_pairs * cov) / sum(n_pairs) over the hidden sensors.

Writes evidence/E24_scale_index.md and .csv (one row per data set x predictor) and
evidence/E24_scale_index_deployments.csv (one row per deployment x predictor).

Run: python code/e24_posthoc.py [--out-dir evidence]
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
from pathlib import Path

from scipy import stats

logger = logging.getLogger(__name__)

GAPCAL, SPLIT = "gam_t_global_f01", "loo_global_sc"
SETS: tuple[tuple[str, str, str], ...] = (
    ("EEA 2024", "runs/e23_eea/eea2024/e17fam", "evidence/E23_predictions_eea2024.csv"),
    ("EEA 2025", "runs/e23_eea/eea2025/e17fam", "evidence/E23_predictions_eea2025.csv"),
    ("AQS 2024", "runs/e17_conf/y2024/e17fam", "evidence/E17_conf_predictions_y2024.csv"),
    ("AQS 2022", "runs/e17_conf/y2022/e17fam", "evidence/E17_conf_predictions_y2022.csv"),
    ("AURN 2024", "runs/e17_conf/aurn2024/e17fam", "evidence/E17_conf_predictions_aurn2024.csv"),
)
BASES = ("krg", "lr")


def read_deployments(root: Path) -> dict[tuple[str, int], dict[str, float]]:
    """(base, deployment) -> coverage and mean finite width of GapCal and split CP, and the number of pairs.

    Raises:
        ValueError: A deployment appears in two blocks.
    """
    out: dict[tuple[str, int], dict[str, float]] = {}
    for f in sorted(root.glob("*/targets.csv")):
        acc: dict[tuple[str, int, str], list[float]] = {}
        with f.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["variant"] not in (GAPCAL, SPLIT):
                    continue
                a = acc.setdefault((r["base"], int(r["deploy"]), r["variant"]), [0.0, 0.0, 0.0, 0.0])
                n, w = float(r["n_pairs"]), float(r["width"])
                a[0] += n
                a[1] += n * float(r["cov"])
                if math.isfinite(w):
                    a[2] += n
                    a[3] += n * w
        for (base, d, variant), a in acc.items():
            cell = out.setdefault((base, d), {})
            tag = "gapcal" if variant == GAPCAL else "split"
            if f"cov_{tag}" in cell:
                raise ValueError(f"deployment {d} twice under {root}")
            cell[f"cov_{tag}"] = a[1] / a[0]
            cell[f"width_{tag}"] = a[3] / a[2] if a[2] else math.nan
            cell["n_pairs"] = a[0]
    return out


def read_predictions(path: Path) -> dict[tuple[str, int], dict[str, float]]:
    """(base, deployment) -> pred_loo_global_sc and delta_mean of the stored prediction file."""
    out: dict[tuple[str, int], dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[(r["base"], int(r["deploy"]))] = {"pred": float(r["pred_loo_global_sc"]),
                                                  "delta": float(r["delta_mean"])}
    return out


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation of the pairs in which both values are finite (nan with fewer than 3)."""
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if math.isfinite(a) and math.isfinite(b)]
    if len(pairs) < 3:
        return math.nan
    return float(stats.spearmanr([p[0] for p in pairs], [p[1] for p in pairs]).statistic)


def analyse() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Summary rows (data set x predictor) and deployment rows."""
    summary: list[dict[str, object]] = []
    detail: list[dict[str, object]] = []
    for label, root, pred_file in SETS:
        dep = read_deployments(Path(root))
        pred = read_predictions(Path(pred_file))
        for base in BASES:
            ds = sorted(d for (b, d) in dep if b == base and (b, d) in pred)
            cov_s = [dep[(base, d)]["cov_split"] for d in ds]
            cov_g = [dep[(base, d)]["cov_gapcal"] for d in ds]
            c = [dep[(base, d)]["width_gapcal"] / dep[(base, d)]["width_split"] for d in ds]
            p = [pred[(base, d)]["pred"] for d in ds]
            dl = [pred[(base, d)]["delta"] for d in ds]
            gain = [g - s for g, s in zip(cov_g, cov_s, strict=True)]
            summary.append({
                "data": label, "base": base, "n": len(ds),
                "rho_pred_vs_split_cov": spearman(p, cov_s), "rho_C_vs_split_cov": spearman(c, cov_s),
                "rho_delta_vs_split_cov": spearman(dl, cov_s), "rho_C_vs_gain": spearman(c, gain),
                "split_cov_min": min(cov_s), "split_cov_max": max(cov_s), "pred_min": min(p), "pred_max": max(p),
                "C_min": min(c), "C_max": max(c),
            })
            for d, cs, cg, ci, pi, di in zip(ds, cov_s, cov_g, c, p, dl, strict=True):
                detail.append({"data": label, "base": base, "deploy": d, "cov_split": cs, "cov_gapcal": cg,
                               "width_ratio_C": ci, "pred_loo_global_sc": pi, "delta_mean": di})
    return summary, detail


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows with the keys of the first row as header."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def render(summary: list[dict[str, object]]) -> str:
    """Markdown report."""
    lines = ["# E24 post hoc analysis: what the coverage lost by Split CP follows (`code/e24_posthoc.py`)", "",
             "**Post hoc analysis**: added after the readings of E23 had been seen; the algorithm and the reading were written beforehand in section 1 of `plan/E24_posthoc_design.md`.",
             "No fitting, no tuning. All rank correlations are taken with the Split CP coverage of the deployments (whole countries, states or regions held out).", "",
             "- Predicted value = the frozen density-deficit prediction `pred_loo_global_sc` (for EEA this is E8, for AQS P8).",
             "- Index C = mean interval width of GapCal ÷ mean interval width of Split CP (both computed before deployment).",
             "- Last column: rank correlation of index C with 'GapCal coverage − Split CP coverage'.", "",
             ("| data | predictor | deployments | ρ(predicted value, Split CP coverage) | ρ(index "
              "C, Split CP coverage) | ρ(δ, Split CP coverage) | ρ(index C, coverage recovered by "
              "GapCal) | Split CP coverage range % | predicted value range % | index C range |"),
             "|---|---|---:|---:|---:|---:|---:|---|---|---|"]
    for r in summary:
        lines.append(
            f"| {r['data']} | {str(r['base']).upper()} | {r['n']} | {r['rho_pred_vs_split_cov']:.3f} | "
            f"{r['rho_C_vs_split_cov']:.3f} | {r['rho_delta_vs_split_cov']:.3f} | {r['rho_C_vs_gain']:.3f} | "
            f"{100 * float(r['split_cov_min']):.1f}–{100 * float(r['split_cov_max']):.1f} | "
            f"{100 * float(r['pred_min']):.1f}–{100 * float(r['pred_max']):.1f} | "
            f"{float(r['C_min']):.2f}–{float(r['C_max']):.2f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=Path("evidence"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary, detail = analyse()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "E24_scale_index.csv", summary)
    write_csv(args.out_dir / "E24_scale_index_deployments.csv", detail)
    (args.out_dir / "E24_scale_index.md").write_text(render(summary), encoding="utf-8")
    logger.info("wrote %s/E24_scale_index.md, .csv, _deployments.csv", args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
