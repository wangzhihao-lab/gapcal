"""GapCal-RW against HCP-R with interleaved times on the European network (post hoc, 2026-11-25).

HCP-R and GapCal-RW use the same region-weighted rule at the level (1 - alpha)(K + 1)/K (Section VI, part (ii));
GapCal-RW adds the learned scale. Table III gives each method's interval-score ratio to GapCal. This script gives, for
EEA 2024 and EEA 2025 under the frozen (interleaved) protocol and the kriging predictor, the paired per-country ratio
GapCal-RW / HCP-R with the statistics of the paper (e11_vs_opponents.paired_ratio on "is",
e13_admin_report.geo_interval), and checks that the two Table III ratios it is built from are reproduced
(e20_report.analyse via e31_report.load, the loader of the third prespecified test).

Run (project root): .venv/bin/python -I code/e23_rw_vs_hcp.py
Writes evidence/E23_rw_vs_hcp.md; returns 1 if a Table III number is not reproduced.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e11_vs_opponents as evo  # noqa: E402
import e13_admin_report as ear  # noqa: E402
import e20_report as e20r  # noqa: E402
import e31_report as e31r  # noqa: E402
import paper_tables_v46 as pt  # noqa: E402

logger = logging.getLogger(__name__)

OUT = ROOT / "evidence" / "E23_rw_vs_hcp.md"
R_ROOT = {"eea2024": ROOT / "runs" / "e23_eea", "eea2025": ROOT / "runs" / "e31_eea2025_R"}
PRINTED = {"eea2024": {"gw": (94.5, 1.09), "hcp": (94.1, 1.48)},   # Table III, Cov. and Ratio (interleaved)
           "eea2025": {"gw": (94.4, 1.09), "hcp": (93.9, 1.48)}}


def one_year(year: str) -> tuple[list[str], bool]:
    """Report lines of one year and whether the Table III numbers are reproduced."""
    ey, an = e31r.load(year, R_ROOT[year])
    ok = True
    lines = [f"## {year.upper()} (kriging, interleaved times)", "",
             "| Method | Cov. (%) | Ratio to GapCal [95% CI] | n |", "|---|---|---|---|"]
    for key, name in ((pt.GW, "GapCal-RW"), ("hcp", "HCP-R")):
        rec = e31r.cell(an, key, "krg", "frozen")
        cov, gm = 100.0 * rec["cov_mean"], rec["ratio_gm"]
        want = PRINTED[year]["gw" if key == pt.GW else "hcp"]
        hit = round(cov, 1) == want[0] and round(gm, 2) == want[1]
        ok &= hit
        logger.info("%s %s: cov %.4f ratio %.4f vs Table III %s -> %s", year, name, cov, gm, want, "ok" if hit else "DIFF")
        lines.append(f"| {name} | {cov:.2f} | {gm:.4f} [{rec['ratio_lo']:.4f}, {rec['ratio_hi']:.4f}] | "
                     f"{int(rec.get('ratio_n', rec.get('n', 0)) or 0)} |")
    gw = e20r.line_rows(ey.yd.frame, pt.ROW[pt.GW], "krg", valid=False)
    hcp = e20r.line_rows(ey.yd.frame, pt.ROW["hcp"], "krg", valid=False)
    iv = ear.geo_interval(evo.paired_ratio(gw, hcp))
    g_ref = e31r.cell(an, pt.GW, "krg", "frozen")["ratio_gm"]
    h_ref = e31r.cell(an, "hcp", "krg", "frozen")["ratio_gm"]
    lines += ["", f"Paired ratio GapCal-RW / HCP-R: {iv.mean:.4f} [{iv.lo:.4f}, {iv.hi:.4f}], n = {iv.n} "
              f"(check: ratio of the two geometric means {g_ref / h_ref:.4f}); "
              f"GapCal-RW {100 * (1 - iv.mean):.1f}% below HCP-R.", ""]
    return lines, ok


def main() -> int:
    """Write the report; 0 if the Table III numbers are reproduced."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = ["# GapCal-RW against HCP-R, interleaved times, European network (post hoc)", "",
           "Same region-weighted rule and level (1 - alpha)(K + 1)/K; GapCal-RW adds the learned scale. "
           "Statistics as in Table III (paired per-country interval-score ratios, geometric mean, t 95% interval of "
           "the logs). Script: code/e23_rw_vs_hcp.py.", ""]
    ok = True
    for year in ("eea2024", "eea2025"):
        lines, hit = one_year(year)
        out += lines
        ok &= hit
    out.append(f"Table III numbers reproduced: {'yes' if ok else 'NO'}")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    logger.info("wrote %s (%s)", OUT.relative_to(ROOT), "reproduced" if ok else "NOT reproduced")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
