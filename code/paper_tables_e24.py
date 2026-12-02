"""Two supplementary tables of the external confirmation on the European network (read only; no experiment is run).

Outputs (in --out-dir, default paper/tables/v3; nothing else is written):

* tab_eea_scale_index.tex, from evidence/E24_scale_index.csv (code/e24_posthoc.py, post hoc): one row per data set
  (EEA 2024, EEA 2025, AQS 2024, AQS 2022, AURN 2024) with the number of held-out regions (one deployment each) and
  two Spearman rank correlations over the deployments, each as "kriging / linear predictor", two decimals, minus
  signs in math mode: the frozen density-deficit prediction (pred_loo_global_sc) against the realized coverage of
  split conformal prediction (loo_global_sc); the width ratio C (mean interval width of GapCal over that of split
  conformal prediction) against the same coverage.
* tab_eea_months.tex: mean deployment coverage (%, one decimal) of split conformal prediction (loo_global_sc), HCP-R
  (hcp_jk), GapCal-RW (gam_t_global_f01_gw, region weights; row added 2026-11-18, before the GapCal row as in
  tab_confirm.tex) and GapCal (gam_t_global_f01), kriging and linear predictor, with the 23 countries of EEA 2024 held
  out and calibration before test; all four from the e17fam group. Five columns for test blocks 2 to 6 under rule R
  (calibration on the block before), read from <runs-root>/R_b{2..6}/eea2024/e17fam. Two more columns, "3 mo." and
  "5 mo." (rule L, calibration on block 1, test on blocks 4 and 6), from <lag-root>/L_b4/eea2024/e17fam and
  L_b6/eea2024/e17fam, only when both directories hold 23 deployment directories with targets.csv and e20_time.json
  each; otherwise the two columns are left out and the leading comment says so. Bold: nominal by the rule of the
  paper (mean at least 89% and upper end of the 95% t interval at least 90%).

The targets.csv files are read with read_group and the interval with t_interval of code/e23_indep_check.py (sensors
without a valid test pair in a block are skipped there). read_group keeps only its three variants, so GapCal-RW is
read with read_variants here, the same computation for any list of variants; on every column read_variants of the
three variants of read_group must equal read_group exactly. Nothing of the frozen report scripts is imported.

Self-checks (SelfCheckError, exit 3, nothing written): the scale csv holds both predictors for each of the five data
sets with the same number of deployments; every block directory read has e20_time.json with the expected rule and
block, and a failures.csv without data rows; every (predictor, method) cell of a column has the same number of
deployments as there are deployment directories; read_variants equals read_group on the variants of read_group.

Run (from the project root):
    .venv/bin/python -I code/paper_tables_e24.py
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e23_indep_check as ic

logger = logging.getLogger(__name__)

SCRIPT = "code/paper_tables_e24.py"
SCALE_ROWS = ("EEA 2024", "EEA 2025", "AQS 2024", "AQS 2022", "AURN 2024")
BASES = (("krg", "Kriging predictor"), ("lr", "Linear predictor"))
GW_VARIANT = "gam_t_global_f01_gw"  # GapCal-RW: region weights (e17fam group); not among the variants of read_group
METHODS = (("loo_global_sc", "Split CP"), ("hcp_jk", r"HCP-R$^{\dagger}$"), (GW_VARIANT, r"\GapCal{}-RW"),
           ("gam_t_global_f01", r"\GapCal{}"))
# test block of rule R, header, calendar month of its first test hour (dates_utc of e20_time.json)
MONTHS = ((2, "Aug.", 8), (3, "Sep.", 9), (4, "Oct.", 10), (5, "Nov.", 11), (6, "Dec.", 12))
LAGS = ((4, "3 mo."), (6, "5 mo."))
N_COUNTRIES = 23
NOMINAL_MEAN, NOMINAL_UPPER = 0.89, 0.90
SLACK = 1e-12


class SelfCheckError(RuntimeError):
    """An input does not have the expected shape; nothing is written."""


@dataclass(frozen=True)
class Column:
    """One column of the months table: rule, test block, header, directory of its deployments, month of the test."""

    rule: str
    block: int
    header: str
    root: Path
    month: int | None = None


def fmt_rho(x: float) -> str:
    """Rank correlation with two decimals; a negative value gets its minus sign in math mode.

    Args:
        x: The correlation.

    Returns:
        "0.76" or "$-0.78$"; a value that rounds to zero is "0.00".
    """
    s = f"{abs(x):.2f}"
    if x < 0 and s != "0.00":
        return f"$-{s}$"
    return s


def is_nominal(mean: float, upper: float) -> bool:
    """Nominal by the rule of the paper: mean at least 89% and upper end of the 95% t interval at least 90%."""
    return mean >= NOMINAL_MEAN - SLACK and upper >= NOMINAL_UPPER - SLACK


def fmt_cov(mean: float, upper: float) -> str:
    """Coverage in percent with one decimal, bold when nominal."""
    s = f"{100 * mean:.1f}"
    return rf"\textbf{{{s}}}" if is_nominal(mean, upper) else s


def header_line(when: str) -> str:
    """The first line of every generated file."""
    return f"% generated {when} by: {SCRIPT}"


def read_scale_csv(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """(data set, predictor) -> row of evidence/E24_scale_index.csv.

    Raises:
        SelfCheckError: A data set or predictor is missing, or the two predictors differ in the number of deployments.
    """
    with path.open(newline="", encoding="utf-8") as fh:
        rows = {(r["data"], r["base"]): r for r in csv.DictReader(fh)}
    for data in SCALE_ROWS:
        for base, _label in BASES:
            if (data, base) not in rows:
                raise SelfCheckError(f"{path}: no row for {data}, {base}")
        if rows[(data, "krg")]["n"] != rows[(data, "lr")]["n"]:
            raise SelfCheckError(f"{path}: {data} has different numbers of deployments for the two predictors")
    return rows


def scale_index_table(rows: dict[tuple[str, str], dict[str, str]], when: str, source: str) -> str:
    """The text of tab_eea_scale_index.tex."""

    def pair(data: str, key: str) -> str:
        return f"{fmt_rho(float(rows[(data, 'krg')][key]))} / {fmt_rho(float(rows[(data, 'lr')][key]))}"

    out = [
        header_line(when),
        (f"% post hoc (computed after the outcome of the external confirmation was known); source {source}"
         " (code/e24_posthoc.py); one deployment per held-out region (countries, states, regions)"),
        "% every cell: kriging / linear predictor; Spearman rank correlation over the deployments, two decimals",
        ("% Predicted: coverage of split CP predicted before the runs from the density deficit (stored prediction"
         " pred_loo_global_sc; E8 for EEA) against the realized coverage of split CP (loo_global_sc)"),
        ("% Width ratio: mean interval width of GapCal (gam_t_global_f01) / mean interval width of split CP in the"
         " same deployment (both computed without any reading in the gap), against the realized coverage of split"
         " CP. The correlation of the width ratio with the coverage gained by GapCal is not shown: a wider interval"
         " gains coverage by construction"),
        r"\begin{tabular}{@{}lrcc@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Rank correlation with the coverage of split CP} \\",
        r"\cmidrule(lr){3-4}",
        r"Data & Regions & Predicted coverage & Width ratio \\",
        r"\midrule",
    ]
    for data in SCALE_ROWS:
        n = rows[(data, "krg")]["n"]
        cells = [pair(data, "rho_pred_vs_split_cov"), pair(data, "rho_C_vs_split_cov")]
        out.append(f"{data} & {n} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


def check_block_dirs(col: Column, expected: int) -> None:
    """Every deployment directory of a column carries the expected rule and block and has no failure.

    When e20_time.json records the dates of the test hours, the first one must fall in the month of the header.

    Raises:
        SelfCheckError: Wrong number of directories, missing or mismatched e20_time.json, a test block in another
            month, or a failure row.
    """
    dirs = sorted(f.parent for f in col.root.glob("*/targets.csv"))
    if len(dirs) != expected:
        raise SelfCheckError(f"{col.root}: {len(dirs)} deployment directories with targets.csv, expected {expected}")
    for d in dirs:
        info_path = d / "e20_time.json"
        if not info_path.is_file():
            raise SelfCheckError(f"{d}: no e20_time.json")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("rule") != col.rule or info.get("block") != col.block:
            raise SelfCheckError(f"{d}: rule {info.get('rule')} block {info.get('block')}, expected {col.rule} {col.block}")
        for dep in info.get("deployments", {}).values():
            first = (dep.get("dates_utc", {}).get("test") or [None])[0]
            if col.month is not None and first and int(first[5:7]) != col.month:
                raise SelfCheckError(f"{d}: first test hour {first}, expected month {col.month} ({col.header})")
        fail = d / "failures.csv"
        if fail.is_file():
            with fail.open(newline="", encoding="utf-8") as fh:
                if any(True for _ in csv.DictReader(fh)):
                    raise SelfCheckError(f"{fail}: failed deployments")


def lag_complete(root: Path, expected: int = N_COUNTRIES) -> bool:
    """True when the directory holds `expected` deployment directories, each with targets.csv and e20_time.json."""
    if not root.is_dir():
        return False
    done = [p for p in root.iterdir() if (p / "targets.csv").is_file() and (p / "e20_time.json").is_file()]
    return len(done) == expected


GroupData = dict[tuple[str, str], dict[int, dict[str, float]]]


def read_variants(root: Path, variants: tuple[str, ...]) -> GroupData:
    """e23_indep_check.read_group for any variants: (base, variant) -> deployment -> n, cov, inf, is.

    The same computation as read_group (which keeps only its three variants): coverage of a deployment =
    sum(n_pairs * cov) / sum(n_pairs) over its sensors with at least one valid pair, inf = share of the pairs with an
    infinite width, is = pair-weighted mean interval score over the sensors with a finite width.

    Args:
        root: Group directory with one sub-directory (block) per deployment.
        variants: Variants to keep.

    Returns:
        The nested dict of read_group.

    Raises:
        ValueError: A deployment appears in two blocks.
    """
    out: GroupData = {}
    for f in sorted(root.glob("*/targets.csv")):
        acc: dict[tuple[str, str, int], list[float]] = {}
        with f.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["variant"] not in variants:
                    continue
                n = float(r["n_pairs"] or 0)
                if n <= 0 or r["cov"] == "":
                    continue  # a sensor without a valid test pair in this block
                a = acc.setdefault((r["base"], r["variant"], int(r["deploy"])), [0.0, 0.0, 0.0, 0.0, 0.0])
                w = float(r["width"]) if r["width"] != "" else math.nan
                a[0] += n
                a[1] += n * float(r["cov"])
                if math.isinf(w):
                    a[2] += n
                elif math.isfinite(w) and r["is"] != "":
                    a[3] += n
                    a[4] += n * float(r["is"])
        for (base, variant, d), a in acc.items():
            cell = out.setdefault((base, variant), {})
            if d in cell:
                raise ValueError(f"deployment {d} twice under {root}")
            cell[d] = {"n": a[0], "cov": a[1] / a[0], "inf": a[2] / a[0], "is": a[4] / a[3] if a[3] else math.nan}
    return out


def _same(a: GroupData, b: GroupData) -> bool:
    """Exact equality of two read_group results (NaN equal to NaN)."""
    if a.keys() != b.keys():
        return False
    for key, cell in a.items():
        if cell.keys() != b[key].keys():
            return False
        for d, rec in cell.items():
            other = b[key][d]
            if rec.keys() != other.keys():
                return False
            for k, x in rec.items():
                y = other[k]
                if not (x == y or (math.isnan(x) and math.isnan(y))):
                    return False
    return True


def column_data(col: Column, expected: int) -> GroupData:
    """Per-deployment records of the four methods of one column (read_group, plus read_variants for GapCal-RW).

    Raises:
        SelfCheckError: A block directory is off (check_block_dirs), or read_variants differs from read_group on the
            variants of read_group.
    """
    check_block_dirs(col, expected)
    data = ic.read_group(col.root)
    if not _same(read_variants(col.root, tuple(ic.VARIANTS)), data):
        raise SelfCheckError(f"{col.root}: read_variants differs from e23_indep_check.read_group")
    gw = read_variants(col.root, (GW_VARIANT,))
    return {**data, **gw}


def column_stats(col: Column, expected: int) -> dict[tuple[str, str], tuple[float, float, float]]:
    """(predictor, method) -> (mean coverage, lower and upper end of its 95% t interval) of one column.

    Raises:
        SelfCheckError: A cell does not hold one coverage per deployment directory, or column_data fails.
    """
    data = column_data(col, expected)
    out: dict[tuple[str, str], tuple[float, float, float]] = {}
    for base, _label in BASES:
        for variant, _name in METHODS:
            cell = data.get((base, variant), {})
            if len(cell) != expected:
                raise SelfCheckError(f"{col.root}: {base} {variant} has {len(cell)} deployments, expected {expected}")
            out[(base, variant)] = ic.t_interval([cell[d]["cov"] for d in sorted(cell)])
    return out


def column_cells(col: Column, expected: int) -> dict[tuple[str, str], tuple[float, float]]:
    """(predictor, method) -> (mean coverage, upper end of its 95% t interval) of one column.

    Raises:
        SelfCheckError: As column_stats.
    """
    return {k: (mean, hi) for k, (mean, _lo, hi) in column_stats(col, expected).items()}


def months_columns(runs_root: Path, lag_root: Path, expected: int = N_COUNTRIES) -> tuple[list[Column], bool]:
    """Columns of the months table and whether the two lag columns are present."""
    cols = [Column("R", b, h, runs_root / f"R_b{b}" / "eea2024" / "e17fam", m) for b, h, m in MONTHS]
    lag = [Column("L", b, h, lag_root / f"L_b{b}" / "eea2024" / "e17fam") for b, h in LAGS]
    with_lag = all(lag_complete(c.root, expected) for c in lag)
    return (cols + lag if with_lag else cols), with_lag


def months_table(runs_root: Path, lag_root: Path, when: str, expected: int = N_COUNTRIES) -> tuple[str, bool]:
    """The text of tab_eea_months.tex and whether the two lag columns are in it."""
    cols, with_lag = months_columns(runs_root, lag_root, expected)
    cells = {c.header: column_cells(c, expected) for c in cols}
    n_r = len(MONTHS)
    lag_note = (
        f"% 3 mo., 5 mo. = rule L: calibrated once on block 1, tested on block 4 and block 6 (about 3 and 5 months"
        f" after the calibration block); {lag_root}/L_b{{4,6}}/eea2024/e17fam"
        if with_lag else
        f"% the columns 3 mo. and 5 mo. (rule L, calibration on block 1) are left out: {lag_root}/L_b4 and L_b6"
        f" (eea2024/e17fam) do not both hold {expected} deployment directories with targets.csv and e20_time.json"
    )
    out = [
        header_line(when),
        (f"% post hoc (by month; computed after the outcome of the external confirmation was known; E9 is the five"
         f" blocks pooled); EEA 2024, each of the {expected} countries held out (one deployment each); read with"
         " read_group and t_interval of code/e23_indep_check.py"),
        ("% Split CP = loo_global_sc, HCP-R = hcp_jk ($^{\\dagger}$ our adaptation), GapCal-RW = gam_t_global_f01_gw"
         " (region weights), GapCal = gam_t_global_f01, all four of the e17fam group; every cell = mean deployment"
         " coverage (%) over the countries"),
        "% bold = nominal (mean >= 89% and upper end of the t 95% interval >= 90%)",
        ("% Aug. ... Dec. = rule R: test block 2 ... 6 of the six blocks of the second half of the year (about one"
         " month each; first test hour of each block checked against the month of the header), calibrated on the"
         f" block before; {runs_root}/R_b{{2..6}}/eea2024/e17fam"),
        lag_note,
        r"\begin{tabular}{@{}l*{" + str(len(cols)) + r"}{r}@{}}",
        r"\toprule",
    ]
    group = rf" & \multicolumn{{{n_r}}}{{c}}{{Calibration on the block before}}"
    rule = rf"\cmidrule(lr){{2-{n_r + 1}}}"
    if with_lag:
        group += rf" & \multicolumn{{{len(LAGS)}}}{{c}}{{On block 1}}"
        rule += rf" \cmidrule(lr){{{n_r + 2}-{n_r + 1 + len(LAGS)}}}"
    out += [group + r" \\", rule, "Method & " + " & ".join(c.header for c in cols) + r" \\", r"\midrule"]
    for i, (base, label) in enumerate(BASES):
        if i:
            out.append(r"\midrule")
        out.append(rf"\multicolumn{{{len(cols) + 1}}}{{@{{}}l}}{{\emph{{{label}}}}} \\")
        for variant, name in METHODS:
            vals = [fmt_cov(*cells[c.header][(base, variant)]) for c in cols]
            out.append(f"{name} & " + " & ".join(vals) + rf" \\ % {variant}")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out), with_lag


COUNTRIES: dict[str, str] = {
    "AT": "Austria", "BA": "Bosnia and Herzegovina", "BE": "Belgium", "CZ": "Czechia", "DE": "Germany",
    "ES": "Spain", "FI": "Finland", "FR": "France", "GR": "Greece", "HR": "Croatia", "IT": "Italy",
    "LT": "Lithuania", "LV": "Latvia", "MK": "North Macedonia", "NL": "Netherlands", "NO": "Norway",
    "PL": "Poland", "PT": "Portugal", "RO": "Romania", "RS": "Serbia", "SE": "Sweden", "SI": "Slovenia",
    "SK": "Slovakia",
}
# metric of the `country` rows of evidence/E23_conf_report.csv (after "cov|"), column header
COUNTRY_COLS: tuple[tuple[str, str], ...] = (
    ("E8 prediction", "Predicted"), ("Split CP (scp_b)", "Split CP"), ("SW", "SW"), ("HCP-R", r"HCP-R$^{\dagger}$"),
    ("GapCal", r"\GapCal{}"), ("GapCal-R", r"\GapCal{}-R"),
)


def read_country_rows(report_csv: Path, year: str, base: str) -> dict[str, dict[str, float]]:
    """Country code -> coverage by column, with the deployment id under "deploy" (frozen report, entry `country`).

    Raises:
        SelfCheckError: The countries are not exactly those of COUNTRIES or a column is missing.
    """
    out: dict[str, dict[str, float]] = {}
    with report_csv.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["entry"] != "country" or r["year"] != year or r["base"] != base:
                continue
            cell = out.setdefault(r["method"], {"deploy": float(r["predictor"])})
            cell[r["metric"].removeprefix("cov|")] = float(r["value"])
    if set(out) != set(COUNTRIES):
        raise SelfCheckError(f"{report_csv}: countries of {year} {base} are {sorted(out)}")
    for code, cell in out.items():
        missing = [m for m, _h in COUNTRY_COLS if m not in cell]
        if missing:
            raise SelfCheckError(f"{report_csv}: {code} lacks {missing}")
    return out


def read_station_counts(group_root: Path) -> dict[int, int]:
    """Deployment id -> number of hidden stations (n_unobserved of the deploy.csv files of one group)."""
    out: dict[int, int] = {}
    for f in sorted(group_root.glob("*/deploy.csv")):
        with f.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out[int(r["deploy"])] = int(r["n_unobserved"])
    return out


def countries_table(rows: dict[str, dict[str, float]], counts: dict[int, int], when: str, source: str) -> str:
    """The text of tab_eea_countries.tex: one row per held-out country and a row of means.

    Raises:
        SelfCheckError: A country has no station count.
    """
    out = [
        header_line(when),
        (f"% source {source}, entry `country` (frozen report of the external confirmation; EEA 2024, kriging"
         " predictor); Stations = hidden stations of the deployment (n_unobserved of deploy.csv)"),
        ("% coverage (%) of the readings of the held-out country; Predicted = coverage of split CP predicted from the"
         " density deficit before the runs (E8); Split CP = scp_b; SW uses its own kriging centre"),
        r"\begin{tabular}{@{}lr*{" + str(len(COUNTRY_COLS)) + r"}{r}@{}}",
        r"\toprule",
        "Country & Stations & " + " & ".join(h for _m, h in COUNTRY_COLS) + r" \\",
        r"\midrule",
    ]
    sums = dict.fromkeys((m for m, _h in COUNTRY_COLS), 0.0)
    for code in sorted(rows, key=lambda c: COUNTRIES[c]):
        cell = rows[code]
        dep = int(cell["deploy"])
        if dep not in counts:
            raise SelfCheckError(f"no station count for deployment {dep} ({code})")
        vals = []
        for m, _h in COUNTRY_COLS:
            sums[m] += cell[m]
            vals.append(f"{100 * cell[m]:.1f}")
        out.append(f"{COUNTRIES[code]} & {counts[dep]} & " + " & ".join(vals) + rf" \\ % {code} {dep}")
    n = len(rows)
    out.append(r"\midrule")
    out.append("Mean &  & " + " & ".join(f"{100 * sums[m] / n:.1f}" for m, _h in COUNTRY_COLS) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Command line; returns 0, or 3 after a failed self-check (nothing written)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale-csv", type=Path, default=Path("evidence/E24_scale_index.csv"))
    ap.add_argument("--report-csv", type=Path, default=Path("evidence/E23_conf_report.csv"))
    ap.add_argument("--runs-root", type=Path, default=Path("runs/e23_eea"))
    ap.add_argument("--lag-root", type=Path, default=Path("runs/e24_eea_lag"))
    ap.add_argument("--out-dir", type=Path, default=Path("paper/tables/v3"))
    ap.add_argument("--expected", type=int, default=N_COUNTRIES, help="deployments per column of the months table")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    when = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        scale = scale_index_table(read_scale_csv(args.scale_csv), when, str(args.scale_csv))
        months, with_lag = months_table(args.runs_root, args.lag_root, when, args.expected)
        countries = countries_table(read_country_rows(args.report_csv, "eea2024", "krg"),
                                    read_station_counts(args.runs_root / "eea2024" / "e17fam"), when,
                                    str(args.report_csv))
    except SelfCheckError as exc:
        logger.error("self-check failed, nothing written: %s", exc)
        return 3
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (("tab_eea_scale_index.tex", scale), ("tab_eea_months.tex", months),
                       ("tab_eea_countries.tex", countries)):
        path = args.out_dir / name
        path.write_text(text, encoding="utf-8")
        logger.info("wrote %s", path)
    logger.info("lag columns (3 mo., 5 mo.): %s", "present" if with_lag else "left out (runs not complete)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
