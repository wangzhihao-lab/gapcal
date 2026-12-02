"""E35 rows for the paper's tables, from evidence/E35_hcp_scaled.csv (plan/E35_hcp_scaled_design.md section 4.6).

Writes, in paper/tables/v3:
  e35_row_confirm.tex     one row "HCP-R (scaled)" for tab_confirm (Table IV): per data set Cov., Roll., <85 and
                          Ratio (interval-score ratio to GapCal), formatted as the other rows of that table;
  e35_rows_ablation.tex   two rows for tab_ablation_conf_compact (Table V): "regions, kriging SE" (V2, sensor weights)
                          and "regions, kriging SE, region wts." (V1), Cov. and Ratio on AQS 2024, AURN 2024, EEA 2024;
  tab_e35_supp.tex        the supplementary table: both variants on every setting of design section 2.
code/paper_tables_printed.py inserts the first two into the shaded copies of the generated tables.

Formatting (as the generated tables): coverage in % with one decimal, bold when nominal and comparable under that
protocol; <85 as a whole percentage; ratios with two decimals, marked ^circ when the 95% interval contains 1.
Self-check (exit 3, nothing written): the same formatter applied to the reference rows of the csv (GapCal,
GapCal-RW, HCP-R) must reproduce their cells in tab_confirm_v411.tex and tab_ablation_conf_compact.tex string by
string.

Run: python3 -I code/e35_table.py
"""

from __future__ import annotations

import csv
import logging
import re
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "evidence" / "E35_hcp_scaled.csv"
TAB = ROOT / "paper" / "tables" / "v3"
CONFIRM_SETS = ("aqs_2024", "aqs_2022", "aurn_2024", "eea2024", "eea2025")
ABLATION_SETS = ("aqs_2024", "aurn_2024", "eea2024")
# method keys of the csv: gapcal, fam_f01_gw (GapCal-RW), hcp (HCP-R), hcp_ks (V1), reg_ks (V2)
REF_LABELS = {"gapcal": r"\GapCal{}", "fam_f01_gw": r"\GapCal{}-RW", "hcp": r"HCP-R$^{\dagger}$"}


class CheckError(RuntimeError):
    """A self-check failed."""


Stats = dict[tuple[str, str, str, str], str]  # (setting, protocol, method_key, statistic) -> value


def read_stats(path: Path = CSV) -> Stats:
    """All values of the E35 csv keyed by (setting, protocol, method_key, statistic)."""
    out: Stats = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out[(r["setting"], r["protocol"], r["method_key"], r["statistic"])] = r["value"]
    return out


def get(st: Stats, setting: str, protocol: str, method: str, stat: str) -> float:
    """One value as a float.

    Raises:
        CheckError: If the value is missing.
    """
    key = (setting + "_R", "R", method, stat) if protocol == "rule_r" else (setting, protocol, method, stat)
    if key not in st:
        raise CheckError(f"missing in {CSV.name}: {key}")
    return float(st[key])


def cov_cell(st: Stats, setting: str, protocol: str, method: str) -> str:
    """Coverage in % with one decimal, bold when nominal and comparable."""
    text = f"{100.0 * get(st, setting, protocol, method, 'cov_mean'):.1f}"
    return rf"\textbf{{{text}}}" if get(st, setting, protocol, method, "nominal_and_judged") == 1 else text


def ratio_cell(st: Stats, setting: str, protocol: str, method: str, tag: str = "G") -> str:
    """Interval-score ratio with two decimals, ^circ when its 95% interval contains 1."""
    gm = get(st, setting, protocol, method, f"ratio_{tag}_gm")
    lo, hi = get(st, setting, protocol, method, f"ratio_{tag}_lo"), get(st, setting, protocol, method, f"ratio_{tag}_hi")
    return f"{gm:.2f}" + (r"$^{\circ}$" if lo <= 1.0 <= hi else "")


def ratio_ci(st: Stats, setting: str, protocol: str, method: str, tag: str) -> str:
    """Ratio with its 95% interval, two decimals."""
    gm = get(st, setting, protocol, method, f"ratio_{tag}_gm")
    lo, hi = get(st, setting, protocol, method, f"ratio_{tag}_lo"), get(st, setting, protocol, method, f"ratio_{tag}_hi")
    return f"{gm:.2f} [{lo:.2f}, {hi:.2f}]"


def confirm_cells(st: Stats, method: str) -> list[str]:
    """The 20 cells of one row of tab_confirm: Cov., Roll., <85, Ratio for each of the five sets."""
    cells: list[str] = []
    for s in CONFIRM_SETS:
        below = f"{100.0 * get(st, s, 'frozen', method, 'below85'):.0f}"
        ratio = "1.00" if method == "gapcal" else ratio_cell(st, s, "frozen", method)
        cells += [cov_cell(st, s, "frozen", method), cov_cell(st, s, "rule_r", method), below, ratio]
    return cells


def ablation_cells(st: Stats, method: str) -> list[str]:
    """The 6 cells of one row of tab_ablation_conf_compact: Cov. and Ratio on AQS 2024, AURN 2024, EEA 2024."""
    cells: list[str] = []
    for s in ABLATION_SETS:
        ratio = "1.00" if method == "gapcal" else ratio_cell(st, s, "frozen", method)
        cells += [cov_cell(st, s, "frozen", method), ratio]
    return cells


def table_cells(path: Path, label_start: str) -> list[str]:
    """The cells after the label of the row of ``path`` whose text starts with ``label_start``.

    Raises:
        CheckError: If the row is not found exactly once.
    """
    rows = [ln for ln in path.read_text().split("\n") if ln.startswith(label_start)]
    if len(rows) != 1:
        raise CheckError(f"{path.name}: row {label_start!r} found {len(rows)} times")
    body = re.sub(r"\s*\\\\.*$", "", rows[0])
    return [c.strip() for c in body.split(" & ")[1:]]


def self_check(st: Stats) -> int:
    """Reference rows formatted here must equal the generated tables; returns the number of cells compared."""
    n = 0
    for key, label in REF_LABELS.items():
        want = table_cells(TAB / "tab_confirm_v411.tex", label + " & ")
        got = confirm_cells(st, key)
        if want != got:
            raise CheckError(f"tab_confirm {key}: table {want} != formatted {got}")
        n += len(got)
    for key, label in (("gapcal", r"regions, learned$^{d}$"), ("hcp", r"regions, none, region wts.$^{b}$")):
        want = table_cells(TAB / "tab_ablation_conf_compact.tex", label + " & ")
        got = ablation_cells(st, key)
        if want != got:
            raise CheckError(f"tab_ablation {key}: table {want} != formatted {got}")
        n += len(got)
    return n


def supp_table(st: Stats) -> str:
    """The supplementary table of both variants on every setting."""
    sets = [("frozen", s, n) for s, n in (
        ("aqs_2024", "AQS 2024 (46)"), ("aqs_2022", "AQS 2022 (42)"), ("aurn_2024", "AURN 2024 (12)"),
        ("eea2024", "EEA 2024 (23)"), ("eea2025", "EEA 2025 (23)"), ("aqi437_2023", "AQI-437 (40)"),
        ("aqs_2023", "AQS 2023 (44)"), ("aurn_2023", "AURN 2023 (12)"))]
    sets += [("rule_r", s, n) for s, n in (
        ("aqs_2024", "AQS 2024"), ("aqs_2022", "AQS 2022"), ("aurn_2024", "AURN 2024"), ("eea2024", "EEA 2024"),
        ("eea2025", "EEA 2025"))]
    lines = [
        r"\begin{tabular}{@{}l*{6}{c}@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{HCP-R (scaled), region weights} & \multicolumn{3}{c}{Regions, kriging SE, sensor weights} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Data set & Cov. & Ratio to \GapCal{}-RW & Ratio to HCP-R & Cov. & Ratio to \GapCal{} & Ratio to HCP-R \\",
        r"\midrule",
    ]
    last = None
    for protocol, s, name in sets:
        if last is not None and protocol != last:
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{7}{@{}l}{Each month calibrated on the month before (Roll.)} \\")
        last = protocol
        lines.append(" & ".join([
            name,
            cov_cell(st, s, protocol, "hcp_ks"), ratio_ci(st, s, protocol, "hcp_ks", "W"),
            ratio_ci(st, s, protocol, "hcp_ks", "H"),
            cov_cell(st, s, protocol, "reg_ks"), ratio_ci(st, s, protocol, "reg_ks", "G"),
            ratio_ci(st, s, protocol, "reg_ks", "H"),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    """Check, then write the three files; 3 when a check fails."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    st = read_stats()
    try:
        n = self_check(st)
        confirm = confirm_cells(st, "hcp_ks")
        ablation = {m: ablation_cells(st, m) for m in ("reg_ks", "hcp_ks")}
        supp = supp_table(st)
    except CheckError as exc:
        logger.error("CHECK FAILED, nothing written: %s", exc)
        return 3
    logger.info("self-check: %d reference cells formatted here equal the generated tables", n)
    head = f"% generated by code/e35_table.py from {CSV.relative_to(ROOT)} (E35, added after the confirmations)\n"
    (TAB / "e35_row_confirm.tex").write_text(
        head + r"HCP-R (scaled)$^{\dagger\S}$ & " + " & ".join(confirm) + r" \\" + "\n")
    (TAB / "e35_rows_ablation.tex").write_text(
        head + r"regions, kriging SE$^{\S}$ & " + " & ".join(ablation["reg_ks"]) + r" \\" + "\n")
    # v4.24c: the region-weighted row (HCP-R (scaled)) is in Table IV only; Table V keeps the row with GapCal's weights
    (TAB / "tab_e35_supp.tex").write_text(head + supp)
    for name in ("e35_row_confirm.tex", "e35_rows_ablation.tex", "tab_e35_supp.tex"):
        logger.info("wrote %s", (TAB / name).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
