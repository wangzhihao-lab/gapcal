"""Per-deployment coverage of four methods on three held-out-area data sets, for the figure fig_deploy (read only).

What it gives: for AQS 2024 (46 states), AURN 2024 (12 regions) and EEA 2024 (23 countries), frozen protocol
(calibration and test times interleaved), kriging predictor, and the four rows Split CP (scp_b/abs, cheap group), SW
(sw_snap_global/abs, heavy group), HCP-R (hcp_jk/abs, e17fam group) and GapCal (gam_t_global_f01/abs, e17fam group) of
table III (paper/tables/v3/tab_confirm.tex), the coverage of every held-out area: the share of its valid (location,
time) pairs covered by the interval, i.e. the per-deployment value whose mean is the Cov. column of table III.

How it reads (the reading of code/paper_tables_v46.py for table III, imported and not changed):
* AQS 2024, AURN 2024: paper_tables_v46.load_e17_set, frozen-protocol part: e20_report.year_spec of
  evidence/E17_frozen.json, e17_conf_report.load_year(groups of the frozen file, paper_tables_v3.MSTAR, runs/e17_conf);
  pairing exclusions = the administrative deployments of YearData.excluded.
* EEA 2024: paper_tables_v46.load_e23_set, frozen-protocol part: paper_tables_v46._e23_spec of evidence/E23_frozen.json,
  e23_conf_report.year_dict, e17_conf_report.load_year(groups of the frozen file, e23_conf_report.GAPCAL, runs/e23_eea);
  pairing exclusions as e23_conf_report.EeaYear.excluded.
* Per-deployment rows: e20_report.line_rows(frame, row, "krg", valid=False) with the rows of paper_tables_v46.ROW
  (the predictor of SW is its own kriging centre "gp", as in table III). Table numbers: paper_tables_v46.frozen_records
  (e20_report.summarize); cell strings: paper_tables_v3._cov / _ratio and paper_tables.pct0 (as
  paper_tables_v46.cell_strings).
The rule-R part of the table script (and E25, E26, GapCal-R) is not read: the figure uses the frozen protocol only.

Numbers per data set x method (computed here from the per-deployment values): deployments, mean coverage, t 95%
interval of the mean, share of deployments below 85% (coverage < 0.85, e17_conf_report.LOW), and the paired
per-deployment interval-score ratio to GapCal (geometric mean and t 95% interval of the logs; the cheap and heavy rows
leave out the pairing exclusions, as e17_conf_report.ratio is called by e20_report.summarize).

Self-check (any failure: exit 1, no csv or json written): for the 12 data set x method cells, Cov. (one decimal),
<85 (whole percent) and Ratio (two decimals) computed from the per-deployment values equal, character by character, the
same cells of paper/tables/v3/tab_confirm.tex (bold and $^{\\circ}$ marks removed) and the strings of the table
functions; the numbers equal those of paper_tables_v46.frozen_records within 1e-12; every cell has the data set's
number of deployments. The strings compared are written to paper/figures/out/fig_deploy.log.

Outputs:
    paper/figures/data/fig_deploy.csv   dataset, method, deploy, coverage_pct, n_pairs (one line per deployment)
    paper/figures/data/fig_deploy.json  per data set x method: the numbers above and the table strings
    paper/figures/out/fig_deploy.log    what was read, the strings compared, deployments below 50% (also on failure)

Run (from the project root):
    .venv/bin/python -I code/fig_deploy_data.py

"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e17_conf_report as cr
import e20_report as e20r
import e23_conf_report as e23
import paper_tables as pt
import paper_tables_v3 as v3
import paper_tables_v46 as v46

__all__ = ["METHODS", "SETS", "Cell", "CheckError", "compute", "main"]

logger = logging.getLogger(__name__)

BASE = "krg"  # kriging predictor (table III)
ADMIN = "admin"
TABLE = ROOT / "paper" / "tables" / "v3" / "tab_confirm.tex"
CSV_OUT = ROOT / "paper" / "figures" / "data" / "fig_deploy.csv"
JSON_OUT = ROOT / "paper" / "figures" / "data" / "fig_deploy.json"
LOG_OUT = ROOT / "paper" / "figures" / "out" / "fig_deploy.log"
TOL = 1e-12
FLOOR_PCT = 50.0  # lower end of the figure's axis; deployments below it are listed


@dataclass(frozen=True)
class Method:
    """One row of the figure.

    Attributes:
        name: Name in the figure (table III label without marks).
        key: Row key of paper_tables_v46.ROW.
        code: (method, score, group) the row must have (checked).
    """

    name: str
    key: str
    code: tuple[str, str, str]


METHODS: tuple[Method, ...] = (
    Method("Split CP", "scp_b", ("scp_b", "abs", "cheap")),
    Method("SW", "sw", ("sw_snap_global", "abs", "heavy")),
    Method("HCP-R", "hcp", ("hcp_jk", "abs", "e17fam")),
    Method("GapCal", "gapcal", ("gam_t_global_f01", "abs", "e17fam")),
)
REF_KEY = "gapcal"
# (paper_tables_v46.DS key, unit held out (plural) for the panel title)
SETS: tuple[tuple[str, str], ...] = (("aqs_2024", "states"), ("aurn_2024", "regions"), ("eea2024", "countries"))


class CheckError(RuntimeError):
    """A self-check failed; no csv or json is written."""


@dataclass
class Cell:
    """One data set x method.

    Attributes:
        dataset: Data set name (AQS 2024, ...).
        method: Method name.
        rows: Per-deployment rows (deploy, cov as a fraction, n_pairs), finite coverage, sorted by deploy.
        numbers: The numbers computed here (json).
        strings: Cov., <85, Ratio computed here.
    """

    dataset: str
    method: str
    rows: pd.DataFrame
    numbers: dict[str, Any]
    strings: dict[str, str]


# ----------------------------------------------------------------------------- reading


def load_frame(ds: v46.DataSet, frozen17: dict[str, Any], frozen23: dict[str, Any], paths: v46.Paths
               ) -> tuple[cr.YearData, set[int]]:
    """Frozen-protocol outputs of one data set, read as paper_tables_v46.load_e17_set / load_e23_set read them.

    Args:
        ds: The data set (paper_tables_v46.DS).
        frozen17: evidence/E17_frozen.json.
        frozen23: evidence/E23_frozen.json.
        paths: Inputs (absolute).

    Returns:
        (YearData of e17_conf_report.load_year, deployments left out of the opponents' pairing).
    """
    if ds.source == "e17":
        block = v46._block(ds)
        y = e20r.year_spec(frozen17, block)
        yd = cr.load_year(y, tuple(frozen17["groups"]), v3.MSTAR, paths.conf_runs, {})
        src = cr.rel(paths.conf_runs / cr.run_tag(ds.year))
    else:
        spec = v46._e23_spec(frozen23, ds)
        y = e23.year_dict(spec)
        yd = cr.load_year(y, tuple(frozen23["groups"]), e23.GAPCAL, paths.e23_runs, {})
        src = cr.rel(paths.e23_runs / ds.year)
    excluded = {int(d) for s, d in yd.excluded if s == ADMIN}
    logger.info("read %s from %s: %s; pairing exclusions %s", ds.name, src,
                "; ".join(f"{g} {len(gr.dirs)} block dirs, {len(gr.deploys.get(ADMIN, set()))} deployments"
                          for g, gr in yd.groups.items()), sorted(excluded) or "none")
    return yd, excluded


def unit_names(ds: v46.DataSet, yd: cr.YearData, frozen23: dict[str, Any]) -> dict[int, str]:
    """Deployment -> unit label (unit_id, with the country code for EEA) for the log."""
    u = yd.units
    codes: dict[str, str] = {}
    if ds.source == "e23":
        codes = {str(k): str(v) for k, v in v46._e23_spec(frozen23, ds).get("countries", {}).items()}
    return {int(d): (f"{i} ({codes[str(i)]})" if str(i) in codes else str(i))
            for d, i in zip(u["deploy"], u["unit_id"], strict=True)}


# ----------------------------------------------------------------------------- numbers


def t_interval(x: np.ndarray) -> tuple[float, float, float]:
    """Mean and t 95% interval of the values (at least two)."""
    m = float(x.mean())
    half = float(sps.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))
    return m, m - half, m + half


def ratio_numbers(rows: pd.DataFrame, ref: pd.DataFrame, drop: set[int]) -> tuple[float, float, float, int, int]:
    """Paired per-deployment interval-score ratio rows / ref on the common deployments not in drop.

    Returns:
        (geometric mean, t 95% lo, hi of the logs exponentiated, pairs used, common deployments dropped).
    """
    a = rows.drop_duplicates("deploy").set_index("deploy")["is"]
    b = ref.drop_duplicates("deploy").set_index("deploy")["is"]
    common = sorted(set(map(int, a.index)) & set(map(int, b.index)))
    vals = []
    for d in common:
        if d in drop:
            continue
        u, v = float(a[d]), float(b[d])
        r = u / v if v > 0 and math.isfinite(v) else math.nan
        if math.isfinite(r) and r > 0:
            vals.append(math.log(r))
    lg = np.asarray(vals, dtype=np.float64)
    m, lo, hi = t_interval(lg)
    return math.exp(m), math.exp(lo), math.exp(hi), int(lg.size), len(set(common) & drop)


def cell_numbers(rows: pd.DataFrame, ref: pd.DataFrame, is_ref: bool, drop: set[int]) -> dict[str, Any]:
    """The figure's numbers of one data set x method from its per-deployment rows."""
    c = rows["cov"].to_numpy(dtype=np.float64)
    c = c[np.isfinite(c)]
    m, lo, hi = t_interval(c)
    out: dict[str, Any] = {"n_deploy": int(c.size), "cov_mean_pct": 100.0 * m, "cov_lo_pct": 100.0 * lo,
                           "cov_hi_pct": 100.0 * hi, "below85_share": float(np.mean(c < cr.LOW))}
    if is_ref:
        out |= {"ratio_gm": 1.0, "ratio_lo": None, "ratio_hi": None, "ratio_n": 0, "ratio_excluded": 0}
    else:
        gm, rlo, rhi, n, n_ex = ratio_numbers(rows, ref, drop)
        out |= {"ratio_gm": gm, "ratio_lo": rlo, "ratio_hi": rhi, "ratio_n": n, "ratio_excluded": n_ex}
    return out


def strings_of(num: dict[str, Any], is_ref: bool) -> dict[str, str]:
    """Cov. (one decimal), <85 (whole percent) and Ratio (two decimals) as table III prints them, without marks."""
    return {"cov": f"{num['cov_mean_pct']:.1f}", "b85": f"{100.0 * num['below85_share']:.0f}",
            "ratio": "1.00" if is_ref else f"{num['ratio_gm']:.2f}"}


def strip_marks(s: str) -> str:
    """A table cell without bold and superscript marks."""
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s.strip())
    return re.sub(r"\$\^\{[^}]*\}\$", "", s).strip()


def log_scp_twin(ds: v46.DataSet, frame: pd.DataFrame) -> None:
    """Log (no check) how far loo_global_sc of the ours group is from scp_b of the cheap group, per deployment.

    Table III's Split CP row is scp_b/abs of the cheap group on every data set (its comment "scp_b abs [cheap]");
    the ours group (AQS, AURN only) holds the same split conformal interval as loo_global_sc (code/e12_ours.py).
    """
    if "ours_loo_global_sc" not in v46.ROW:
        return
    a = e20r.line_rows(frame, v46.ROW["scp_b"], BASE, valid=False).set_index("deploy")["cov"]
    b = e20r.line_rows(frame, v46.ROW["ours_loo_global_sc"], BASE, valid=False).set_index("deploy")["cov"]
    common = a.index.intersection(b.index)
    if len(common) == 0:
        logger.info("%s: no loo_global_sc rows of the ours group (Split CP is scp_b of the cheap group)", ds.name)
        return
    d = (a.loc[common].astype(float) - b.loc[common].astype(float)).abs()
    logger.info("%s: Split CP = scp_b/abs of the cheap group; loo_global_sc of the ours group on %d common deployments "
                "differs by at most %.3g coverage points (information only)", ds.name, len(common),
                100.0 * float(d.max()))


# ----------------------------------------------------------------------------- the table


def table_cells(text: str) -> dict[tuple[str, str], dict[str, str]]:
    """(data set name, row comment) -> {cov, b85, ratio} of tab_confirm.tex, marks removed.

    The column positions come from the two header lines (multicolumn data set names, then the column names).
    """
    head = next(ln for ln in text.splitlines() if ln.lstrip().startswith("& \\multicolumn"))
    spans = [(m.group(2).rsplit(" (", 1)[0], int(m.group(1)))
             for m in re.finditer(r"\\multicolumn\{(\d+)\}\{c\}\{([^}]*)\}", head)]
    sub = next(ln for ln in text.splitlines() if ln.startswith("Method & "))
    names = [x.strip() for x in sub.rstrip("\\ ").split(" & ")][1:]
    if sum(n for _s, n in spans) != len(names):
        raise CheckError(f"{TABLE.name}: header spans {spans} do not match the {len(names)} column names")
    pos: dict[str, dict[str, int]] = {}
    i = 0
    for name, n in spans:
        cols = names[i:i + n]
        pos[name] = {"cov": i + cols.index("Cov."), "b85": i + cols.index(r"$<$85"), "ratio": i + cols.index("Ratio")}
        i += n
    out: dict[tuple[str, str], dict[str, str]] = {}
    for _panel, comment, cells in v46.parse_tex_rows(text):
        vals = cells[1:]
        if len(vals) != len(names):
            continue
        for name, p in pos.items():
            out[(name, comment)] = {k: strip_marks(vals[j]) for k, j in p.items()}
    return out


# ----------------------------------------------------------------------------- compute and check


def compute() -> tuple[list[Cell], list[str], list[str]]:
    """Read the three data sets, compute every cell and run the self-check.

    Returns:
        (cells, lines of the strings that matched, deployments below FLOOR_PCT).

    Raises:
        CheckError: A row has other code names, a count differs, or a string or number differs.
    """
    paths = v46.Paths().resolved()
    for p in paths.__dict__.values():
        if any(part.startswith("_") for part in Path(p).relative_to(ROOT).parts):
            raise CheckError(f"{p}: a directory starting with an underscore is not read")
    for _record in (paths.frozen17, paths.frozen23):
        if not _record.is_file():
            raise CheckError(
                f"freeze record not distributed: {_record.name} is not in this repository (README.md, Frozen records)")
    frozen17 = json.loads(paths.frozen17.read_text(encoding="utf-8"))
    frozen23 = json.loads(paths.frozen23.read_text(encoding="utf-8"))
    if frozen17["mstar"]["variant"] != v3.MSTAR.variant or e23.GAPCAL.variant != v3.MSTAR.variant:
        raise CheckError(f"GapCal of the frozen files {frozen17['mstar']} is not {v3.MSTAR.variant}")
    specs = {m.key: v46.ROW[m.key] for m in METHODS}
    for m in METHODS:
        s = specs[m.key]
        if (s.method, s.score, s.group) != m.code:
            raise CheckError(f"{m.name}: paper_tables_v46.ROW[{m.key!r}] is {(s.method, s.score, s.group)}")
    table = table_cells(TABLE.read_text(encoding="utf-8"))
    cells: list[Cell] = []
    matched: list[str] = []
    low: list[str] = []
    bad: list[str] = []
    for key, _unit in SETS:
        ds = v46.DS[key]
        yd, excluded = load_frame(ds, frozen17, frozen23, paths)
        names = unit_names(ds, yd, frozen23)
        recs = v46.frozen_records(yd.frame, excluded, v3.cov_finite_lookup(yd), tuple(specs.values()))
        ref = e20r.line_rows(yd.frame, specs[REF_KEY], BASE, valid=False)
        log_scp_twin(ds, yd.frame)
        for m in METHODS:
            spec = specs[m.key]
            is_ref = m.key == REF_KEY
            drop = set(excluded) if spec.group in cr.OPP_SOURCE else set()
            raw = e20r.line_rows(yd.frame, spec, BASE, valid=False)
            fin = raw[np.isfinite(raw["cov"].to_numpy(dtype=np.float64))]
            if len(fin) != len(raw):
                logger.info("%s %s: %d deployments without a finite coverage left out: %s", ds.name, m.name,
                            len(raw) - len(fin), sorted(set(raw["deploy"]) - set(fin["deploy"])))
            num = cell_numbers(raw, ref, is_ref, drop)
            mine = strings_of(num, is_ref)
            rec = recs.get((spec.key, spec.used_base(BASE)))
            if rec is None:
                raise CheckError(f"{ds.name} {m.name}: no frozen_records output")
            funcs = {"cov": strip_marks(v3._cov(rec)), "b85": pt.pct0(rec["below85"]),
                     "ratio": strip_marks(v3._ratio(rec, is_ref))}
            comment = f"{spec.method} {spec.score} [{spec.group}]"
            tex = table.get((ds.name, comment))
            if tex is None:
                raise CheckError(f"{TABLE.name}: no cell for {ds.name}, row '{comment}'")
            if num["n_deploy"] != ds.n_expected or int(rec["n_deploy"]) != ds.n_expected:
                bad.append(f"{ds.name} {m.name}: {num['n_deploy']} deployments here, {rec['n_deploy']} in "
                           f"frozen_records, {ds.n_expected} expected")
            for k in ("cov", "b85", "ratio"):
                if not (mine[k] == tex[k] == funcs[k]):
                    bad.append(f"{ds.name} {m.name} {k}: here {mine[k]!r}, table {tex[k]!r}, table functions "
                               f"{funcs[k]!r}")
            pairs = [("cov_mean_pct", 100.0 * rec["cov_mean"]), ("cov_lo_pct", 100.0 * rec["cov_lo"]),
                     ("cov_hi_pct", 100.0 * rec["cov_hi"]), ("below85_share", rec["below85"]),
                     ("ratio_gm", rec["ratio_gm"])]
            if not is_ref:
                pairs += [("ratio_lo", rec["ratio_lo"]), ("ratio_hi", rec["ratio_hi"])]
            for k, theirs in pairs:
                if not abs(float(num[k]) - float(theirs)) <= TOL * max(1.0, abs(float(theirs))):
                    bad.append(f"{ds.name} {m.name} {k}: here {num[k]!r}, frozen_records {theirs!r}")
            if not is_ref and (num["ratio_n"] != int(rec["ratio_n"])
                               or num["ratio_excluded"] != int(rec["ratio_excluded"])):
                bad.append(f"{ds.name} {m.name}: ratio pairs {num['ratio_n']} / excluded {num['ratio_excluded']}, "
                           f"frozen_records {rec['ratio_n']} / {rec['ratio_excluded']}")
            matched.append(f"{ds.name} | {m.name} ({comment}) | Cov. {mine['cov']} | <85 {mine['b85']} | "
                           f"Ratio {mine['ratio']} | n {num['n_deploy']}, ratio pairs {num['ratio_n']}, excluded "
                           f"{num['ratio_excluded']}")
            rows = fin[["deploy", "cov", "n_pairs"]].astype({"deploy": np.int64}).sort_values("deploy")
            for d, c in zip(rows["deploy"], rows["cov"], strict=True):
                if 100.0 * float(c) < FLOOR_PCT:
                    low.append(f"{ds.name} {m.name}: deploy {int(d)} = {names.get(int(d), '?')}, "
                               f"{100.0 * float(c):.2f}%")
            num |= {"cov_str": mine["cov"], "b85_str": mine["b85"], "ratio_str": mine["ratio"],
                    "deploy_ids": [int(d) for d in rows["deploy"]]}
            cells.append(Cell(ds.name, m.name, rows.reset_index(drop=True), num, mine))
    if bad:
        raise CheckError(f"{len(bad)} mismatches; first: " + " | ".join(bad[:5]))
    return cells, matched, low


def write(cells: list[Cell]) -> None:
    """Write the csv and the json."""
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for c in cells:
        for d, v, n in zip(c.rows["deploy"], c.rows["cov"], c.rows["n_pairs"], strict=True):
            lines.append({"dataset": c.dataset, "method": c.method, "deploy": int(d),
                          "coverage_pct": 100.0 * float(v), "n_pairs": int(n)})
    pd.DataFrame(lines, columns=["dataset", "method", "deploy", "coverage_pct", "n_pairs"]).to_csv(
        CSV_OUT, index=False, float_format="%.10g")
    meta = {
        "source": "code/fig_deploy_data.py (reading of code/paper_tables_v46.py, frozen protocol, kriging predictor)",
        "table": cr.rel(TABLE),
        "datasets": [{"name": v46.DS[k].name, "n_deploy": v46.DS[k].n_expected, "unit": unit} for k, unit in SETS],
        "methods": [m.name for m in METHODS],
        "cells": [{"dataset": c.dataset, "method": c.method,
                   **{k: v for k, v in c.numbers.items() if k != "deploy_ids"}} for c in cells],
    }
    JSON_OUT.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    logger.info("wrote %s (%d lines) and %s", cr.rel(CSV_OUT), len(lines), cr.rel(JSON_OUT))


def main() -> int:
    """Compute, check and write; 1 when a check fails (the log is written either way)."""
    LOG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.StreamHandler(), logging.FileHandler(LOG_OUT, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        h.setLevel(logging.INFO)
        root.addHandler(h)
    logger.info("== code/fig_deploy_data.py ==")
    logger.info("frozen protocol, kriging predictor; checked against %s", cr.rel(TABLE))
    try:
        cells, matched, low = compute()
    except (CheckError, v46.SelfCheckError) as exc:
        logger.error("CHECK FAILED, no csv or json written: %s", exc)
        return 1
    logger.info("self-check passed: %d data set x method cells; Cov. / <85 / Ratio computed from the per-deployment "
                "values equal tab_confirm.tex (marks removed) and the table functions character by character, and "
                "the numbers equal paper_tables_v46.frozen_records within %g", len(matched), TOL)
    for line in matched:
        logger.info("  %s", line)
    for c in cells:
        n = c.numbers
        logger.info("  %s | %s | mean %.4f [%.4f, %.4f] | <85 share %.4f | ratio %.4f", c.dataset, c.method,
                    n["cov_mean_pct"], n["cov_lo_pct"], n["cov_hi_pct"], n["below85_share"], n["ratio_gm"])
    logger.info("deployments below %.0f%% (drawn at %.0f with a left-pointing triangle): %s", FLOOR_PCT, FLOOR_PCT,
                "; ".join(low) if low else "none")
    write(cells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
