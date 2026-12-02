"""Supplementary table: mean interval width (ug/m3) of the methods of Table III on the confirmation data (read only).

Output: paper/tables/v3/tab_width_conf.tex, a bare booktabs tabular (no table environment, no caption). Rows, labels,
marks and midrules are those of tab_confirm.tex (Table III, code/paper_tables_v46.py): the kriging interval (E25)
first, then paper_tables_v46.CONFIRM_ROWS. One column per data set: AQS 2024 (46 states), AQS 2022 (42), AURN 2024
(12 regions), EEA 2024 (23 countries), EEA 2025 (23). Kriging predictor, frozen protocol (calibration and test times
interleaved; the Cov. column of Table III), administrative hold-outs. Nothing is run.

Width (the "width" of e17_conf_report.stats, the "mean width" of the reports): mean over the held-out units of the
per-deployment mean interval width 2h, in the unit of the PM2.5 readings (ug/m3). Per deployment, the cheap and heavy
groups and the kriging interval (uk_e7.evaluate, width_finite) average 2h over the valid (target, test time) pairs
with a bounded interval; the e17fam group (GapCal, GapCal-RW, HCP-R; e11_dev.evaluate, e10_local.deploy_metrics)
averages over the valid pairs of the targets whose interval is bounded at every test time.

Sources (a cell that is missing, duplicated or does not match: exit 3, nothing written):
1. evidence/E17_conf_report.csv (AQS 2024, AQS 2022, AURN 2024) and evidence/E23_conf_report.csv (EEA): entry
   "compare", split "admin", the row's base (paper_tables_v3.AdminRow.used_base), group, method, score and predictor.
2. Cells these two files do not hold (the compare section of E23 lists only the in-table rows of tab_admin.tex):
   GapCal-RW on EEA from evidence/E18_family_<year>.csv (section 5, stat width_mean; its GapCal width must equal E23's),
   Split CP (per time) on EEA from paper/tables/v3/cells_v46.csv (checked against the mean of width_finite in
   runs/e23_eea/<year>/heavy/*/metrics.csv; the same direct mean must reproduce E23's SW width). Only these four cells
   may come from a second source (SECOND_SOURCE).
3. Kriging interval: evidence/E25_krigvar.csv (setting = data set, protocol frozen, split admin, width_mean).

Checks (exit 3 on any failure):
* every cell has the data set's number of deployments;
* every width equals width_mean of cells_v46.csv (the cell file Table III was written from) within 1e-9 relative;
* the coverage of the same source record, rounded to 0.1 %, equals the Cov. string of the same row of tab_confirm.tex;
  the labels and midrules equal those of tab_confirm.tex; a width is put in parentheses exactly where Table III's
  Ratio is "--" (more than 5% unbounded pairs: paper_tables_v3 judged = 0);
* every width that the "mean width" columns of evidence/E17_conf_report.md (4 significant digits) and
  evidence/E23_conf_report.md (3 decimals) list for the cell equals the script's value written the reports' way.
Reported only (log): interval-score ratio of the means (method / GapCal) next to Table III's paired ratio.

Last row, "Kriging MAE at the held-out sensors": mean over the held-out units of mae_krg of deploy.csv of the cheap
group (uk_e7.py: mean |reading - kriging prediction| over the valid test pairs of the held-out sensors), from
runs/e17_conf/<set>/cheap and runs/e23_eea/<year>/cheap; the deployments must equal admin_units.csv (with the same
number of targets) and the heavy group's mae_krg must be equal per deployment. No directory whose name starts with
an underscore is read.

Run (from the project root):
    .venv/bin/python -I code/paper_tables_width.py

"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e17_conf_report as cr
import paper_tables as pt
import paper_tables_v3 as v3
import paper_tables_v46 as v46

__all__ = [
    "SECOND_SOURCE",
    "TABLE_ROWS",
    "Cell",
    "Inputs",
    "SelfCheckError",
    "build_cells",
    "check_md",
    "check_table3",
    "kriging_mae",
    "main",
    "ratio_lines",
    "render",
]

logger = logging.getLogger(__name__)

BASE = "krg"
FROZEN = "frozen"
ADMIN = "admin"
REL_TOL = 1e-9  # width against cells_v46.csv (written %.10g) and the E18 / E23 GapCal width
MAE_TOL = 1e-9  # cheap against heavy mae_krg, per deployment
INF_MAX = 0.05  # Table III: more than 5% unbounded pairs -> Ratio --
UNBOUNDED_FMT = "{}"  # cells whose Ratio is -- in Table III: unmarked here, the caption names them (authors)
MAE_LABEL = "Kriging MAE at the held-out sensors"
OUT_DEFAULT = Path("paper/tables/v3/tab_width_conf.tex")
TABLE_ROWS: tuple[v3.AdminRow, ...] = (v46.K_SPEC, *v46.CONFIRM_ROWS)
# (data set, row key) -> second source of a cell that E17 / E23 do not hold
SECOND_SOURCE: dict[tuple[str, str], str] = {("eea2024", v46.GW): "e18", ("eea2025", v46.GW): "e18",
                                             ("eea2024", v46.NAIVE): "cells", ("eea2025", v46.NAIVE): "cells"}

EvKey = tuple[str, str, str, str, str, str]  # year, base, source, method, score, predictor


class SelfCheckError(RuntimeError):
    """A check failed; nothing is written."""


@dataclass(frozen=True)
class Inputs:
    """Input paths (relative to the project root)."""

    e17_csv: Path = Path("evidence/E17_conf_report.csv")
    e23_csv: Path = Path("evidence/E23_conf_report.csv")
    e17_md: Path = Path("evidence/E17_conf_report.md")
    e23_md: Path = Path("evidence/E23_conf_report.md")
    e25_csv: Path = Path("evidence/E25_krigvar.csv")
    e18_dir: Path = Path("evidence")
    cells: Path = Path("paper/tables/v3/cells_v46.csv")
    table3: Path = Path("paper/tables/v3/tab_confirm.tex")
    frozen23: Path = Path("evidence/E23_frozen.json")
    conf_runs: Path = Path("runs/e17_conf")
    e23_runs: Path = Path("runs/e23_eea")

    def at(self, p: Path) -> Path:
        """Absolute path of an input."""
        return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Cell:
    """One table cell and the numbers of its source record.

    Attributes:
        width: Mean interval width (ug/m3).
        isc: Mean interval score of the same record (ug/m3).
        cov: Deployment-mean coverage (fraction) of the same record.
        n: Deployments.
        judged: Table III compares its interval score (at most 5% unbounded pairs).
        inf_share: Deployment mean of the unbounded-pair share (cells_v46.csv; E25 for the kriging interval).
        source: Where the width comes from.
    """

    width: float
    isc: float
    cov: float
    n: int
    judged: bool
    inf_share: float
    source: str


def _rel_eq(a: float, b: float, tol: float = REL_TOL) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _one(values: Sequence[float] | None, what: str) -> float:
    if not values:
        raise SelfCheckError(f"{what}: missing")
    if len(values) != 1:
        raise SelfCheckError(f"{what}: {len(values)} entries")
    return values[0]


# ----------------------------------------------------------------------------- reading


def load_evidence(paths: Sequence[Path]) -> dict[EvKey, dict[str, list[float]]]:
    """compare / admin lines of E17_conf_report.csv and E23_conf_report.csv: key -> metric -> values (all kept)."""
    out: dict[EvKey, dict[str, list[float]]] = {}
    for p in paths:
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
        d = d[(d["entry"] == "compare") & (d["split"] == ADMIN)]
        for r in d.itertuples(index=False):
            key = (r.year, r.base, r.source, r.method, r.score, r.predictor)
            out.setdefault(key, {}).setdefault(r.metric, []).append(v46._f(r.value))
        logger.info("read %s: %d compare lines (administrative split)", cr.rel(p), len(d))
    return out


def load_cells(path: Path) -> dict[tuple[str, str, str], dict[str, float]]:
    """Frozen-protocol lines of cells_v46.csv: (set, base, row) -> numbers (a duplicate key: exit 3)."""
    d = pd.read_csv(path, dtype={"set": str, "base": str, "row": str, "protocol": str})
    d = d[d["protocol"] == FROZEN]
    out: dict[tuple[str, str, str], dict[str, float]] = {}
    for r in d.to_dict("records"):
        key = (str(r["set"]), str(r["base"]), str(r["row"]))
        if key in out:
            raise SelfCheckError(f"cells_v46.csv: duplicate line {key}")
        out[key] = {k: v46._f(r[k]) for k in ("n_deploy", "cov_mean", "width_mean", "is_mean", "inf_share", "judged")}
    return out


def load_e25(path: Path) -> dict[str, dict[str, float]]:
    """Frozen-protocol, administrative lines of E25_krigvar.csv: setting -> numbers."""
    d = pd.read_csv(path, dtype={"setting": str, "protocol": str, "split": str})
    d = d[(d["protocol"] == FROZEN) & (d["split"] == ADMIN)]
    if d["setting"].duplicated().any():
        raise SelfCheckError(f"{cr.rel(path)}: duplicate settings")
    return {str(r["setting"]): {k: v46._f(r[k]) for k in ("n_deploy", "cov_mean", "width_mean", "is_mean",
                                                          "inf_share", "judged")} for r in d.to_dict("records")}


def load_e18_row(path: Path, base: str, name: str) -> dict[str, float]:
    """Section 5 (one line per family row) of an E18_family csv: stat -> value of one row (a duplicate: exit 3)."""
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d = d[(d["section"] == "5") & (d["base"] == base) & (d["quantity"] == "row") & (d["name"] == name)]
    if d["stat"].duplicated().any() or d.empty:
        raise SelfCheckError(f"{cr.rel(path)}: section 5 {base} {name} missing or duplicated")
    return {str(s): float(v) for s, v in zip(d["stat"], d["value"], strict=True)}


def _block_files(group_dir: Path, name: str) -> list[Path]:
    """name under every block directory of a group (a directory starting with an underscore: exit 3)."""
    files = sorted(group_dir.glob(f"*/{name}"))
    bad = [f for f in files if f.parent.name.startswith("_")]
    if bad or not files:
        raise SelfCheckError(f"{cr.rel(group_dir)}: {'no ' + name if not files else 'underscore directories'}")
    return files


def _admin_rows(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Rows of the administrative hold-outs (scheme cluster, deployment >= 1000) of the data set."""
    keep = ((df["dataset"].astype(str) == dataset) & (df["scheme"].astype(str) == cr.ADMIN_SCHEME)
            & (df["deploy"].astype(int) >= cr.ADMIN_BASE))
    return df[keep].reset_index(drop=True)


def direct_width(group_dir: Path, dataset: str, method: str, score: str, predictor: str, n: int) -> float:
    """Mean over the administrative deployments of width_finite in metrics.csv (the opponents' per-deployment width)."""
    m = pd.concat([pd.read_csv(f) for f in _block_files(group_dir, "metrics.csv")], ignore_index=True)
    m = _admin_rows(m, dataset)
    m = m[(m["method"] == method) & (m["score"] == score) & (m["predictor"] == predictor)]
    if len(m) != n or m["deploy"].duplicated().any():
        raise SelfCheckError(f"{cr.rel(group_dir)} {method}: {len(m)} lines for {n} deployments")
    return float(cr.e10._mean(m["width_finite"].to_numpy(dtype=float)))


# ----------------------------------------------------------------------------- cells


def _evidence_cell(ev: Mapping[EvKey, dict[str, list[float]]], ds: v46.DataSet, spec: v3.AdminRow
                   ) -> tuple[float, float, float, int] | None:
    """(width, is, cov_mean, n_deploy) of a row in E17 / E23; None when the files have no such line."""
    b = spec.used_base(BASE)
    key = (ds.year, b, spec.group, spec.method, spec.score, spec.predictor(b))
    rec = ev.get(key)
    if rec is None:
        return None
    what = f"{ds.name} {spec.key} ({'/'.join(key)})"
    return (_one(rec.get("width"), what + " width"), _one(rec.get("is"), what + " is"),
            _one(rec.get("cov_mean"), what + " cov_mean"), int(_one(rec.get("n_deploy"), what + " n_deploy")))


def build_cells(inp: Inputs) -> dict[tuple[str, str], Cell]:
    """Every cell of the table, checked against cells_v46.csv and the deployment counts.

    Args:
        inp: Input paths.

    Returns:
        (data set key, row key) -> Cell.

    Raises:
        SelfCheckError: A cell missing, duplicated or not matching.
    """
    ev = load_evidence([inp.at(inp.e17_csv), inp.at(inp.e23_csv)])
    cells_v46 = load_cells(inp.at(inp.cells))
    e25 = load_e25(inp.at(inp.e25_csv))
    out: dict[tuple[str, str], Cell] = {}
    for ds in v46.DATASETS:
        for spec in TABLE_ROWS:
            what = f"{ds.name} {spec.key}"
            if spec.key == v46.K_KEY:
                k = e25.get(ds.key)
                if k is None:
                    raise SelfCheckError(f"{what}: no line in {cr.rel(inp.at(inp.e25_csv))}")
                cell = Cell(k["width_mean"], k["is_mean"], k["cov_mean"], int(k["n_deploy"]), k["judged"] == 1.0,
                            k["inf_share"], "E25")
            else:
                b = spec.used_base(BASE)
                cv = cells_v46.get((ds.key, b, spec.key))
                if cv is None:
                    raise SelfCheckError(f"{what}: no frozen {b} line in cells_v46.csv")
                found = _evidence_cell(ev, ds, spec)
                second = SECOND_SOURCE.get((ds.key, spec.key))
                if found is not None and second is not None:
                    raise SelfCheckError(f"{what}: in E17 / E23 and listed in SECOND_SOURCE")
                if found is not None:
                    w, isc, cov, n = found
                    src = "E17" if ds.source == "e17" else "E23"
                elif second == "e18":
                    w, isc, cov, n = _e18_cell(inp, ev, ds, spec, b)
                    src = f"E18_family_{ds.year}"
                elif second == "cells":
                    w, isc, cov, n = _cells_cell(inp, ev, ds, spec, b, cv)
                    src = "cells_v46"
                else:
                    raise SelfCheckError(f"{what}: no width in E17 / E23 and no second source")
                if not _rel_eq(w, cv["width_mean"]):
                    raise SelfCheckError(f"{what}: width {w!r} ({src}), cells_v46.csv {cv['width_mean']!r}")
                cell = Cell(w, isc, cov, n, cv["judged"] == 1.0, cv["inf_share"], src)
            if cell.n != ds.n_expected or not math.isfinite(cell.width):
                raise SelfCheckError(f"{what}: {cell.n} deployments (expected {ds.n_expected}), width {cell.width!r}")
            out[(ds.key, spec.key)] = cell
    logger.info("cells: %d, every width equal to cells_v46.csv (rel. tol. %.0e) where it has one", len(out), REL_TOL)
    return out


def _e18_cell(inp: Inputs, ev: Mapping[EvKey, dict[str, list[float]]], ds: v46.DataSet, spec: v3.AdminRow,
              b: str) -> tuple[float, float, float, int]:
    """GapCal-RW on EEA from E18_family_<year>.csv; its GapCal width must equal E23's GapCal width."""
    path = inp.at(inp.e18_dir) / f"E18_family_{ds.year}.csv"
    row = load_e18_row(path, b, spec.method)
    ref = load_e18_row(path, b, v46.ROW[v46.REF].method)
    e23_ref = _evidence_cell(ev, ds, v46.ROW[v46.REF])
    if e23_ref is None or not _rel_eq(ref["width_mean"], e23_ref[0]):
        raise SelfCheckError(f"{cr.rel(path)}: GapCal width {ref['width_mean']!r} differs from E23")
    logger.info("%s %s: E18 section 5 GapCal width %.10g = E23 %.10g", ds.name, spec.key, ref["width_mean"],
                e23_ref[0])
    return row["width_mean"], row["is_mean"], row["cov_mean"], int(row["n_deploy"])


def _cells_cell(inp: Inputs, ev: Mapping[EvKey, dict[str, list[float]]], ds: v46.DataSet, spec: v3.AdminRow,
                b: str, cv: Mapping[str, float]) -> tuple[float, float, float, int]:
    """Split CP (per time) on EEA from cells_v46.csv, checked against the mean of width_finite of the heavy outputs
    (the same direct mean must reproduce E23's SW width)."""
    heavy = inp.at(inp.e23_runs) / ds.year / spec.group
    dataset = _e23_year(inp, ds)["dataset"]
    sw = v46.ROW["sw"]
    sw_ev = _evidence_cell(ev, ds, sw)
    sw_direct = direct_width(heavy, dataset, sw.method, sw.score, sw.predictor(b), ds.n_expected)
    if sw_ev is None or not _rel_eq(sw_direct, sw_ev[0]):
        raise SelfCheckError(f"{ds.name}: direct SW width {sw_direct!r} differs from E23")
    direct = direct_width(heavy, dataset, spec.method, spec.score, spec.predictor(b), ds.n_expected)
    if not _rel_eq(direct, cv["width_mean"]):
        raise SelfCheckError(f"{ds.name} {spec.key}: direct width {direct!r}, cells_v46.csv {cv['width_mean']!r}")
    logger.info("%s %s: cells_v46 width %.10g = direct mean of width_finite %.10g (SW: direct %.10g = E23 %.10g)",
                ds.name, spec.key, cv["width_mean"], direct, sw_direct, sw_ev[0])
    return cv["width_mean"], cv["is_mean"], cv["cov_mean"], int(cv["n_deploy"])


def _e23_year(inp: Inputs, ds: v46.DataSet) -> dict[str, object]:
    """The year entry of E23_frozen.json (dataset, units)."""
    ys = [y for y in json.loads(inp.at(inp.frozen23).read_text())["years"] if str(y["year"]) == ds.year]
    if len(ys) != 1:
        raise SelfCheckError(f"{ds.name}: {len(ys)} year entries in E23_frozen.json")
    return ys[0]


# ----------------------------------------------------------------------------- checks against Table III and the reports


def _label(spec: v3.AdminRow) -> str:
    """Row label as in tab_confirm.tex (an LR-only row carries the LR mark)."""
    return spec.label + (pt.LR_MARK if spec.pred == "lr" else "")


def _layout() -> list[str]:
    """Labels and midrules of the body of tab_confirm.tex, in order (paper_tables_v46.render_confirm)."""
    out = [_label(v46.K_SPEC), r"\midrule"]
    prev = None
    for spec in v46.CONFIRM_ROWS:
        if prev is not None and spec.cls != prev:
            out.append(r"\midrule")
        prev = spec.cls
        out.append(_label(spec))
    return out


def check_table3(cells: Mapping[tuple[str, str], Cell], path: Path) -> None:
    """Labels, midrules, Cov. strings and the Ratio -- positions of tab_confirm.tex against the cells.

    Raises:
        SelfCheckError: Any difference.
    """
    lines = path.read_text().splitlines()
    i0 = next(i for i, x in enumerate(lines) if x.startswith("Method & ")) + 2  # after the header's \midrule
    i1 = lines.index(r"\bottomrule")
    body = lines[i0:i1]
    seen = [x if x == r"\midrule" else x.split(" & ", 1)[0] for x in body]
    if seen != _layout():
        raise SelfCheckError(f"{cr.rel(path)}: rows / midrules differ: {seen} vs {_layout()}")
    rows = [x for x in body if x != r"\midrule"]
    n_checked = 0
    for spec, line in zip(TABLE_ROWS, rows, strict=True):
        vals = line.split(r" \\", 1)[0].split(" & ")[1:]
        pos = 0
        for ds in v46.DATASETS:
            k = len(v46.SUB_ROLL if ds.rolling else v46.SUB_FROZEN)
            cov_s, ratio_s = vals[pos], vals[pos + k - 1]
            pos += k
            c = cells[(ds.key, spec.key)]
            m = re.fullmatch(r"(?:\\textbf\{)?([0-9.]+)\}?", cov_s)
            if m is None or m.group(1) != f"{100.0 * c.cov:.1f}":
                raise SelfCheckError(f"{ds.name} {spec.key}: Table III Cov. {cov_s!r}, source {100.0 * c.cov:.4f}")
            if (ratio_s == "--") != (not c.judged):
                raise SelfCheckError(f"{ds.name} {spec.key}: Table III Ratio {ratio_s!r}, judged {c.judged}")
            n_checked += 1
        if pos != len(vals):
            raise SelfCheckError(f"{cr.rel(path)}: {len(vals)} cells in row {spec.key}, expected {pos}")
    logger.info("tab_confirm.tex: rows, midrules, %d Cov. strings and the Ratio -- positions agree", n_checked)


def _md_tables(path: Path) -> dict[tuple[str, str, str, str, str], list[str]]:
    """Width strings of the tables with a mean-width column: (heading, group, method, score, predictor) -> strings
    (predictor "" when the table has none)."""
    out: dict[tuple[str, str, str, str, str], list[str]] = {}
    heading, head = "", None
    for line in path.read_text().splitlines():
        if line.startswith("#### "):
            heading, head = line[5:].strip(), None
            continue
        if not line.startswith("|"):
            head = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if head is None:
            head = cells if "mean width" in cells else []
            continue
        if not head or set(line) <= set("|-"):
            continue
        r = dict(zip(head, cells, strict=True))
        if "code name" in r:  # E23: `method`/score
            m = re.fullmatch(r"`([^`]+)`/(\w+)", r["code name"])
            if m is None:
                raise SelfCheckError(f"{cr.rel(path)}: cannot read {r['code name']!r}")
            key = (heading, r["group"], m.group(1), m.group(2), "")
        else:  # E17
            meth = re.search(r"`([^`]+)`", r["method"])
            if meth is None:
                raise SelfCheckError(f"{cr.rel(path)}: cannot read {r['method']!r}")
            key = (heading, r["group"], meth.group(1), r["score"], r["predictor"])
        out.setdefault(key, []).append(r["mean width"])
    return out


def check_md(cells: Mapping[tuple[str, str], Cell], inp: Inputs) -> list[str]:
    """Compare every width the reports' mean-width columns list with the script's value written the reports' way.

    Returns:
        One line per comparison (data set, row, report value, script value).

    Raises:
        SelfCheckError: A difference or a duplicated report line.
    """
    md = {"e17": _md_tables(inp.at(inp.e17_md)), "e23": _md_tables(inp.at(inp.e23_md))}
    lines: list[str] = []
    for ds in v46.DATASETS:
        for spec in TABLE_ROWS:
            c = cells[(ds.key, spec.key)]
            if c.source not in ("E17", "E23"):
                lines.append(f"{ds.name} | {spec.key} | not in the reports ({c.source})")
                continue
            b = spec.used_base(BASE)
            if ds.source == "e17":
                key = (cr._cellname(ds.year, ADMIN, b), spec.group, spec.method, spec.score, spec.predictor(b))
                mine = cr._g(c.width)
            else:
                key = (f"{ds.name} · {b.upper()}", spec.group, spec.method, spec.score, "")
                mine = cr._r(c.width, 3)
            got = md[ds.source].get(key)
            if got is None:
                raise SelfCheckError(f"{ds.name} {spec.key}: no report line {key}")
            if len(set(got)) != 1:
                raise SelfCheckError(f"{ds.name} {spec.key}: report lines disagree {got}")
            if got[0] != mine:
                raise SelfCheckError(f"{ds.name} {spec.key}: report {got[0]!r}, script {mine!r}")
            lines.append(f"{ds.name} | {spec.key} | report {got[0]} | script {c.width:.10g} -> {mine}")
    logger.info("reports' mean width: %d cells equal", sum("report " in x for x in lines))
    return lines


def ratio_lines(cells: Mapping[tuple[str, str], Cell]) -> list[str]:
    """Interval-score ratio of the means (row / GapCal, same base) next to Table III's paired geometric mean."""
    out = []
    for ds in v46.DATASETS:
        ref = cells[(ds.key, v46.REF)]
        for spec in TABLE_ROWS:
            c = cells[(ds.key, spec.key)]
            out.append(f"{ds.name} | {spec.key} | mean IS {c.isc:.4g} / GapCal {ref.isc:.4g} = {c.isc / ref.isc:.3f}"
                       + ("" if spec.pred != "lr" else " (LR numbers over GapCal KRG; Table III uses GapCal LR)"))
    return out


# ----------------------------------------------------------------------------- kriging MAE


def kriging_mae(inp: Inputs, ds: v46.DataSet) -> tuple[float, str]:
    """Deployment mean of mae_krg (cheap group's deploy.csv) on the administrative hold-outs of a data set.

    The deployments must equal admin_units.csv with the same number of targets (n_unobserved), and the heavy group's
    mae_krg must equal the cheap group's per deployment.

    Args:
        inp: Input paths.
        ds: Data set.

    Returns:
        (MAE in ug/m3, the cheap group's directory relative to the project root).

    Raises:
        SelfCheckError: Missing or extra deployments, a non-finite MAE or a cheap / heavy difference.
    """
    if ds.source == "e17":
        spec = cr.CONF_YEARS[ds.year]
        dataset, units_path = cr.profile(ds.year).dataset, inp.at(Path(spec.units))
        root = inp.at(inp.conf_runs) / cr.run_tag(ds.year)
    else:
        y = _e23_year(inp, ds)
        dataset, units_path = str(y["dataset"]), inp.at(Path(str(y["units"])))
        root = inp.at(inp.e23_runs) / ds.year
    units = cr.read_units(units_path, dataset)
    want = dict(zip(units["deploy"].astype(int), units["n_targets"].astype(int), strict=True))
    got: dict[str, pd.DataFrame] = {}
    for group in ("cheap", "heavy"):
        d = pd.concat([pd.read_csv(f) for f in _block_files(root / group, "deploy.csv")], ignore_index=True)
        d = _admin_rows(d, dataset)
        if d["deploy"].duplicated().any():
            raise SelfCheckError(f"{ds.name} {group}: duplicated deployments in deploy.csv")
        have = dict(zip(d["deploy"].astype(int), d["n_unobserved"].astype(int), strict=True))
        if have != want:
            raise SelfCheckError(f"{ds.name} {group}: deployments / targets differ from {cr.rel(units_path)}")
        got[group] = d.set_index(d["deploy"].astype(int)).sort_index()
    cheap, heavy = got["cheap"]["mae_krg"].astype(float), got["heavy"]["mae_krg"].astype(float)
    if not all(_rel_eq(a, b, MAE_TOL) for a, b in zip(cheap, heavy, strict=True)):
        raise SelfCheckError(f"{ds.name}: mae_krg of the cheap and heavy groups differ")
    if len(cheap) != ds.n_expected:
        raise SelfCheckError(f"{ds.name}: {len(cheap)} deployments with a MAE")
    mae = float(cheap.mean())
    logger.info("%s: kriging MAE %.6f over %d deployments (cheap = heavy per deployment)", ds.name, mae, len(cheap))
    return mae, cr.rel(root / "cheap")


# ----------------------------------------------------------------------------- table


def _width_cell(c: Cell) -> str:
    s = f"{c.width:.1f}"
    return s if c.judged else UNBOUNDED_FMT.format(s)


def render(cells: Mapping[tuple[str, str], Cell], mae: Mapping[str, float] | None, command: str,
           mae_dirs: Sequence[str]) -> list[str]:
    """tab_width_conf.tex: head comments, then the bare tabular.

    Args:
        cells: build_cells output.
        mae: Data set key -> kriging MAE; None leaves the MAE row out.
        command: Command line written in the first comment.
        mae_dirs: Directories the MAE was read from.

    Returns:
        Lines of the file.
    """
    inf = {ds.key: cells[(ds.key, "slscp")].inf_share for ds in v46.DATASETS}
    others = sorted({spec.key for spec in TABLE_ROWS for ds in v46.DATASETS
                     if spec.key != "slscp" and cells[(ds.key, spec.key)].inf_share > 0})
    second = "; ".join(f"{v46.DS[s].name} {k}: {cells[(s, k)].source}" for s, k in SECOND_SOURCE)
    inf_text = ", ".join(f"{v46.DS[k].name} {100.0 * v:.1f}%" for k, v in inf.items())
    out = [
        f"% generated {time.strftime('%Y-%m-%d %H:%M:%S')} by: {command}",
        ("% mean interval width (ug/m3) of the rows of tab_confirm.tex (Table III): kriging predictor, frozen protocol "
         "(calibration and test times interleaved; the Cov. column of tab_confirm.tex), administrative hold-outs; "
         "nothing run"),
        ("% Width = mean over the held-out units (deployments) of the per-deployment mean interval width 2h over the "
         "valid (target, test time) pairs, in the unit of the readings (ug/m3); per deployment the opponents and the "
         "kriging interval (uk_e7.evaluate width_finite) average over the pairs with a bounded interval, the e17fam "
         "rows (GapCal, GapCal-RW, HCP-R; e10_local.deploy_metrics) over the pairs of the targets bounded at every "
         "test time; the deployment mean is e17_conf_report.stats (= width_mean of cells_v46.csv)"),
        (f"% unbounded pairs (deployment mean of the share): sLSCP {inf_text}"
         + ("; every other row none" if not others else f"; also {', '.join(others)}")
         + f"; cells with more than {100 * INF_MAX:.0f}% unbounded pairs (Ratio -- in tab_confirm.tex) are "
         "unmarked, width over the bounded pairs only; the caption names them"),
        (r"% marks as tab_confirm.tex: $^{\S}$ Kriging interval = E25 (added after the confirmations, f +- z sigma_OK, "
         r"no calibration); $^{\ast}$ = linear predictor only (its LR numbers); $^{\dagger}$ = our adaptation"),
        ("% sources: evidence/E17_conf_report.csv (AQS, AURN) and evidence/E23_conf_report.csv (EEA), entry compare, "
         f"metric width; evidence/E25_krigvar.csv width_mean (Kriging interval); not in E23: {second} "
         "(E18 section 5 width_mean; cells_v46.csv width_mean checked against the mean of width_finite in "
         "runs/e23_eea/<year>/heavy); source of every cell in the row comment"),
    ]
    if mae is not None:
        out.append(f"% {MAE_LABEL} = mean over the held-out units of mae_krg (mean |reading - kriging prediction| "
                   "over the valid test pairs of the held-out sensors, code/uk_e7.py) in deploy.csv of the cheap group "
                   f"({', '.join(mae_dirs)}); equal per deployment to mae_krg of the heavy group")
    out += [rf"\begin{{tabular}}{{@{{}}l*{{{len(v46.DATASETS)}}}{{r}}@{{}}}}", r"\toprule",
            "Method & " + " & ".join(rf"\multicolumn{{1}}{{c}}{{{d.name} ({d.n_expected})}}" for d in v46.DATASETS)
            + r" \\", r"\midrule"]
    rows = iter(TABLE_ROWS)
    for item in _layout():
        if item == r"\midrule":
            out.append(item)
            continue
        spec = next(rows)
        cs = [cells[(d.key, spec.key)] for d in v46.DATASETS]
        srcs = sorted({c.source for c in cs})
        b = spec.used_base(BASE)
        out.append(f"{item} & " + " & ".join(_width_cell(c) for c in cs)
                   + rf" \\ % {spec.method} {spec.score} [{spec.group}] base {b}, predictor {spec.predictor(b)}; "
                   + f"from {', '.join(srcs)}")
    if mae is not None:
        out += [r"\midrule", f"{MAE_LABEL} & " + " & ".join(f"{mae[d.key]:.1f}" for d in v46.DATASETS)
                + r" \\ % mae_krg [cheap]"]
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Build, check and write tab_width_conf.tex.

    Args:
        argv: Command-line arguments (None: sys.argv).

    Returns:
        0 on success, 3 when a check fails (nothing written).
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT, help="output .tex (relative to the project root)")
    ap.add_argument("--no-mae", action="store_true", help="leave the kriging MAE row out")
    args = ap.parse_args(argv)
    inp = Inputs()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    command = "code/paper_tables_width.py" + (f" --out {cr.rel(out)}" if args.out != OUT_DEFAULT else "") + (
        " --no-mae" if args.no_mae else "")
    try:
        cells = build_cells(inp)
        check_table3(cells, inp.at(inp.table3))
        for line in check_md(cells, inp):
            logger.info("md | %s", line)
        for line in ratio_lines(cells):
            logger.info("ratio | %s", line)
        mae: dict[str, float] | None = None
        dirs: list[str] = []
        if not args.no_mae:
            mae = {}
            for ds in v46.DATASETS:
                mae[ds.key], d = kriging_mae(inp, ds)
                dirs.append(d)
        lines = render(cells, mae, command, dirs)
    except SelfCheckError as exc:
        logger.error("check failed, nothing written: %s", exc)
        return 3
    for ds in v46.DATASETS:
        for spec in TABLE_ROWS:
            c = cells[(ds.key, spec.key)]
            logger.info("cell | %s | %s | width %.10g | cov %.4f | n %d | judged %s | inf %.4f | %s", ds.name,
                        spec.key, c.width, c.cov, c.n, c.judged, c.inf_share, c.source)
    out.write_text("\n".join(lines) + "\n")
    logger.info("wrote %s (%d lines)", cr.rel(out), len(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
