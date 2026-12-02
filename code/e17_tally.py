"""E17 confirmation tally: the frozen method M* and the published opponents across all confirmation cells.

Report only; it selects nothing, runs no experiment and computes no statistic of its own. It reads the long table
evidence/E17_conf_report.csv written by code/e17_conf_report.py report (read only), keeps the rows with
entry == "compare" (one value per year x hold-out x base x source x method x score x predictor x metric), pivots
them to one line per method in a cell and counts.

Definitions (as in the quick-look tally of 2026-11-13):
  cell        = (year, split, base); M* = the line with is_mstar true, exactly one per cell.
  opponents   = every method/score of source cheap or heavy that is not one of our own controls (method starting
                with "ours_" or "fx_", or ending with "_jxsub": the same rule as code/paper_tables.py, OWN_PREFIXES
                and OWN_SUFFIXES), plus e17fam hcp_jk; named method/score.
  variants    = source ours or e17fam (except hcp_jk) and every own control in cheap or heavy; M* itself excluded;
                named method/score (source).
  nominal     = the report's nominal flag (1/0); coverage = cov_mean [cov_lo, cov_hi]; below85 = share of
                deployments with coverage below 85%; ratio = ratio_to_mstar_gm [ratio_lo, ratio_hi], the paired
                per-deployment interval-score ratio method / M* (geometric mean and t 95% interval).
  among the nominal cells of a method: sharper = ratio_hi < 1, tie = ratio_lo <= 1 <= ratio_hi, wider =
                ratio_lo > 1, no ratio = ratio missing (NaN; not counted in the three).
  strongest opponent of a cell = the nominal opponent with the smallest ratio (opponents without a ratio skipped).

Unbounded-interval rule (E7; code/e11_vs_opponents.py INF_SHARE_MAX = 5% and MethodSummary.judged): a method whose
deployment mean of the share of unbounded (target, time) pairs exceeds 5% in a cell, or that has no finite interval
score there, is not compared on interval score in that cell ("not judged"). The report has no unbounded share, so
inf_share and judged are read from --cells-conf (paper/tables/v3/cells_conf.csv, written by code/paper_tables_v3.py
from the runs; the script stops if the file is absent) and joined on (year, split, base, source, method, score,
predictor). By the rule, sharper / tie / wider / no ratio are counted only in the cells where a method is nominal and
judged, and the strongest opponent is chosen only among the nominal and judged opponents; every table also keeps the
old count (nominal only, the rule not applied) beside it, and the nominal but not judged (method, cell) pairs are
listed with their unbounded share.

Checks (exit 1, nothing written): the compare rows are not empty; every cell has exactly one M* line; no
(cell, source, method, score, predictor) appears twice for one metric; the required metrics are present; a method
is compared only on the cells it shares with M*; every compare line has exactly one cells_conf.csv line with the same
coverage (1e-12).

Outputs: --out (markdown, four tables and the lists of nominal but not judged pairs, numbers only)
and the same stem .csv (the rows of all tables in one long table, column `table`, numbers not rounded).

Run from the project root:
    .venv/bin/python -I code/e17_tally.py

"""

from __future__ import annotations

import argparse
import logging
import math
import shlex
import sys
from pathlib import Path

import pandas as pd

__all__ = ["CELL", "TallyError", "attach_rule", "best_opponent_table", "check", "main", "mstar_table",
           "opponent_table", "read_cells_conf", "render_markdown", "split_methods", "unjudged_table", "variant_table",
           "wide_table", "write_outputs"]

logger = logging.getLogger(__name__)

CELL: list[str] = ["year", "split", "base"]
KEY: list[str] = [*CELL, "source", "method", "score", "predictor"]
REQUIRED: tuple[str, ...] = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "ratio_to_mstar_gm",
                             "ratio_lo", "ratio_hi", "is_mstar")
OPP_SOURCES: tuple[str, ...] = ("cheap", "heavy")
VAR_SOURCES: tuple[str, ...] = ("ours", "e17fam")
EXTRA_OPP: tuple[str, str] = ("e17fam", "hcp_jk")
OWN_PREFIXES: tuple[str, ...] = ("ours_", "fx_")  # as code/paper_tables.py
OWN_SUFFIXES: tuple[str, ...] = ("_jxsub",)
SIG_LABEL: dict[str, str] = {"sharper": "significantly narrower", "tie": "not separable", "wider": "significantly wider"}
COUNT_COLUMNS: list[str] = ["name", "source", "n_cells", "n_nominal", "n_nominal_judged", "n_nominal_unjudged",
                            "nom_sharper", "nom_tie", "nom_wider", "nom_no_ratio", "old_nom_sharper", "old_nom_tie",
                            "old_nom_wider", "old_nom_no_ratio", "max_inf_share", "min_cov", "max_below85"]
UNJUDGED_COLUMNS: list[str] = ["name", "source", *CELL, "predictor", "inf_share", "cov_mean", "ratio_gm", "ratio_lo",
                               "ratio_hi", "old_sig"]
RULE_COLUMNS: tuple[str, ...] = ("inf_share", "judged")
COV_TOL = 1e-12
DEFAULT_CELLS_CONF = Path("paper/tables/v3/cells_conf.csv")


class TallyError(ValueError):
    """Raised when the report rows fail a check; nothing is written."""


def wide_table(long: pd.DataFrame) -> pd.DataFrame:
    """Pivot the compare rows of the report to one line per method in a cell.

    Args:
        long: the report's long table (columns entry, year, split, base, source, method, score, predictor, metric,
            value).

    Returns:
        One line per KEY, one column per metric (numeric; True/False as 1/0), year as str, ratio_gm added as an
        alias of ratio_to_mstar_gm.

    Raises:
        TallyError: no compare rows, a duplicated (KEY, metric), or a required metric missing.
    """
    c = long[long["entry"] == "compare"].copy()
    if c.empty:
        raise TallyError("no rows with entry == 'compare'")
    for col in KEY:
        c[col] = c[col].astype(str)
    dup = c.duplicated([*KEY, "metric"])
    if dup.any():
        raise TallyError(f"{int(dup.sum())} duplicated (cell, method, metric) rows in the compare entry")
    c["value"] = pd.to_numeric(c["value"].replace({"True": 1, "False": 0, True: 1, False: 0}), errors="coerce")
    w = c.set_index([*KEY, "metric"])["value"].unstack("metric").reset_index()
    w.columns.name = None
    missing = [m for m in REQUIRED if m not in w.columns]
    if missing:
        raise TallyError(f"metrics missing from the compare entry: {missing}")
    w["ratio_gm"] = w["ratio_to_mstar_gm"]
    return w


def check(w: pd.DataFrame) -> pd.DataFrame:
    """Check that every cell has exactly one M* line and return the M* lines.

    Args:
        w: output of wide_table.

    Returns:
        The M* lines, one per cell, sorted by CELL.

    Raises:
        TallyError: a cell with no M* line or with more than one.
    """
    is_m = w["is_mstar"] == 1
    n_m = w[is_m].groupby(CELL).size()
    cells = w[CELL].drop_duplicates()
    counts = cells.merge(n_m.rename("n").reset_index(), on=CELL, how="left").fillna({"n": 0})
    bad = counts[counts["n"] != 1]
    if not bad.empty:
        desc = "; ".join(f"{r.year}/{r.split}/{r.base}: {int(r.n)}" for r in bad.itertuples(index=False))
        raise TallyError(f"M* must have exactly one line per cell, found {desc}")
    return w[is_m].sort_values(CELL).reset_index(drop=True)


def read_cells_conf(path: Path) -> pd.DataFrame:
    """Read paper/tables/v3/cells_conf.csv (KEY columns as str).

    Raises:
        TallyError: The file is absent or lacks a needed column.
    """
    if not path.is_file():
        raise TallyError(f"{path} not found: run code/paper_tables_v3.py build first (the unbounded-interval rule "
                         "needs its inf_share and judged columns)")
    cc = pd.read_csv(path, dtype={k: str for k in KEY}, keep_default_na=False, na_values=[""])
    missing = [c for c in [*KEY, *RULE_COLUMNS, "cov_mean"] if c not in cc.columns]
    if missing:
        raise TallyError(f"{path} lacks the columns {missing}")
    return cc


def _flag(v: object) -> float:
    """judged as 1/0 (True/False, 1/0 or their text); NaN when unknown."""
    if isinstance(v, str):
        t = v.strip().lower()
        return 1.0 if t in ("true", "1", "1.0") else 0.0 if t in ("false", "0", "0.0") else math.nan
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan
    return math.nan if math.isnan(f) else float(f != 0)


def attach_rule(w: pd.DataFrame, cc: pd.DataFrame) -> pd.DataFrame:
    """Join inf_share and judged of cells_conf.csv to the wide table, one line to one line.

    Args:
        w: output of wide_table.
        cc: read_cells_conf output.

    Returns:
        w with inf_share (float) and judged (1/0) added.

    Raises:
        TallyError: a compare line without exactly one cells_conf line, a judged value that is not 1/0, or a coverage
            that differs from the report (the two files are not of the same run).
    """
    c = cc[[*KEY, *RULE_COLUMNS, "cov_mean"]].rename(columns={"cov_mean": "_cov_cc"})
    if c.duplicated(KEY).any():
        raise TallyError(f"{int(c.duplicated(KEY).sum())} duplicated lines in cells_conf.csv")
    out = w.drop(columns=[x for x in RULE_COLUMNS if x in w.columns]).merge(c, on=KEY, how="left", indicator=True)
    lost = out[out["_merge"] != "both"]
    if len(lost):
        r = lost.iloc[0]
        raise TallyError(f"{len(lost)} compare lines have no cells_conf.csv line, e.g. "
                         f"{'/'.join(str(r[k]) for k in KEY)}")
    out["judged"] = [_flag(v) for v in out["judged"]]
    if out["judged"].isna().any():
        raise TallyError(f"{int(out['judged'].isna().sum())} lines without a judged flag in cells_conf.csv")
    out["inf_share"] = pd.to_numeric(out["inf_share"], errors="coerce")
    a, b = out["cov_mean"].astype(float), out["_cov_cc"].astype(float)
    bad = ~(((a - b).abs() <= COV_TOL) | (a.isna() & b.isna()))
    if bad.any():
        raise TallyError(f"{int(bad.sum())} lines of cells_conf.csv have another coverage than the report")
    return out.drop(columns=["_merge", "_cov_cc"])


def split_methods(w: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the non-M* lines into published opponents and our own variants.

    Args:
        w: output of wide_table.

    Returns:
        (opponents, variants), each with a column `name`.
    """
    rest = w[w["is_mstar"] != 1]
    extra = (rest["source"] == EXTRA_OPP[0]) & (rest["method"] == EXTRA_OPP[1])
    is_ours = rest["method"].str.startswith(OWN_PREFIXES) | rest["method"].str.endswith(OWN_SUFFIXES)
    opp = rest[(rest["source"].isin(OPP_SOURCES) & ~is_ours) | extra].copy()
    opp["name"] = opp["method"] + "/" + opp["score"]
    var = rest[(rest["source"].isin(VAR_SOURCES) & ~extra) | is_ours].copy()
    var["name"] = var["method"] + "/" + var["score"] + " (" + var["source"] + ")"
    return opp, var


def _on_mstar_cells(rows: pd.DataFrame, ms: pd.DataFrame) -> pd.DataFrame:
    """Keep the rows whose cell has an M* line (inner join on CELL)."""
    return rows.merge(ms[CELL], on=CELL, how="inner")


def _sig(r_lo: float, r_hi: float) -> str:
    """Classify a ratio interval: sharper, wider, tie, or none when missing."""
    if math.isnan(r_lo) or math.isnan(r_hi):
        return "none"
    if r_hi < 1:
        return "sharper"
    if r_lo > 1:
        return "wider"
    return "tie"


def mstar_table(ms: pd.DataFrame) -> pd.DataFrame:
    """M* per cell: deployments, coverage and interval, nominal flag, share below 85%.

    Args:
        ms: output of check.

    Returns:
        One line per cell.
    """
    cols = [*CELL, "source", "method", "n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "inf_share"]
    return ms[cols].reset_index(drop=True)


def _counts(nom: pd.DataFrame) -> dict[str, int]:
    sig = [_sig(a, b) for a, b in zip(nom["ratio_lo"], nom["ratio_hi"], strict=True)]
    return {"sharper": sig.count("sharper"), "tie": sig.count("tie"), "wider": sig.count("wider"),
            "no_ratio": sig.count("none")}


def opponent_table(rows: pd.DataFrame, ms: pd.DataFrame) -> pd.DataFrame:
    """Count, per method, its cells, nominal cells and the sharper/tie/wider/no-ratio split, by the rule and not.

    By the unbounded-interval rule the split is counted in the cells where the method is nominal and judged
    (nom_*); the old count over every nominal cell is kept (old_nom_*).

    Args:
        rows: opponent or variant lines (with `name`, `judged`, `inf_share`; attach_rule).
        ms: output of check.

    Returns:
        One line per name (COUNT_COLUMNS), sorted by n_nominal_judged descending, nom_wider ascending, name. A name
        that shares no cell with M* is dropped (logged).
    """
    shared = _on_mstar_cells(rows, ms)
    for name in sorted(set(rows["name"]) - set(shared["name"])):
        logger.warning("%s shares no cell with M*: not compared", name)
    out = []
    for name, g in shared.groupby("name", sort=True):
        nom = g[g["nominal"] == 1]
        ok = nom[nom["judged"] == 1]
        new, old = _counts(ok), _counts(nom)
        out.append({"name": name, "source": ",".join(sorted(set(g["source"]))), "n_cells": len(g),
                    "n_nominal": len(nom), "n_nominal_judged": len(ok), "n_nominal_unjudged": len(nom) - len(ok),
                    **{f"nom_{k}": v for k, v in new.items()}, **{f"old_nom_{k}": v for k, v in old.items()},
                    "max_inf_share": float(g["inf_share"].max()), "min_cov": float(g["cov_mean"].min()),
                    "max_below85": float(g["below85"].max())})
    t = pd.DataFrame(out, columns=COUNT_COLUMNS)
    return t.sort_values(["n_nominal_judged", "nom_wider", "name"], ascending=[False, True, True]).reset_index(
        drop=True)


def unjudged_table(rows: pd.DataFrame, ms: pd.DataFrame) -> pd.DataFrame:
    """Every (method, cell) where the method is nominal but not judged (unbounded-interval rule).

    Args:
        rows: opponent or variant lines (with `name`, `judged`, `inf_share`).
        ms: output of check.

    Returns:
        UNJUDGED_COLUMNS; old_sig is the class the old count gave it.
    """
    s = _on_mstar_cells(rows, ms)
    s = s[(s["nominal"] == 1) & (s["judged"] != 1)].sort_values(["name", *CELL]).copy()
    s["old_sig"] = [_sig(a, b) for a, b in zip(s["ratio_lo"], s["ratio_hi"], strict=True)]
    return s[UNJUDGED_COLUMNS].reset_index(drop=True)


def _strongest(nom: pd.DataFrame, prefix: str) -> dict[str, object]:
    with_r = nom[nom["ratio_gm"].notna()].sort_values(["ratio_gm", "name"])
    row: dict[str, object] = {f"{prefix}n_nominal_opp": len(nom), f"{prefix}n_nominal_with_ratio": len(with_r),
                              f"{prefix}name": "", f"{prefix}cov_mean": math.nan, f"{prefix}ratio_gm": math.nan,
                              f"{prefix}ratio_lo": math.nan, f"{prefix}ratio_hi": math.nan, f"{prefix}sig": ""}
    if not with_r.empty:
        b = with_r.iloc[0]
        row.update({f"{prefix}name": b["name"], f"{prefix}cov_mean": float(b["cov_mean"]),
                    f"{prefix}ratio_gm": float(b["ratio_gm"]), f"{prefix}ratio_lo": float(b["ratio_lo"]),
                    f"{prefix}ratio_hi": float(b["ratio_hi"]),
                    f"{prefix}sig": _sig(float(b["ratio_lo"]), float(b["ratio_hi"]))})
    return row


def best_opponent_table(opp: pd.DataFrame, ms: pd.DataFrame) -> pd.DataFrame:
    """Per cell, the nominal and judged opponent with the smallest ratio to M* (and, old count, the nominal one).

    Args:
        opp: opponent lines (with `name`, `judged`, `inf_share`).
        ms: output of check.

    Returns:
        One line per M* cell. By the rule: name is empty and n_nominal_opp is 0 when no opponent is nominal and
        judged there; n_nominal_with_ratio counts those with a ratio; unjudged lists the nominal opponents that are not
        judged, with their unbounded share. old_* = the same choice among every nominal opponent.
    """
    shared = _on_mstar_cells(opp, ms)
    out = []
    for cell in ms[CELL].itertuples(index=False):
        g = shared[(shared["year"] == cell.year) & (shared["split"] == cell.split) & (shared["base"] == cell.base)]
        nom = g[g["nominal"] == 1]
        ok = nom[nom["judged"] == 1]
        un = nom[nom["judged"] != 1].sort_values("name")
        out.append({"year": cell.year, "split": cell.split, "base": cell.base, **_strongest(ok, ""),
                    "n_nominal_unjudged": len(un),
                    "unjudged": "; ".join(f"{n} ({_pct(float(x))}%)" for n, x in
                                          zip(un["name"], un["inf_share"], strict=True)),
                    **_strongest(nom, "old_")})
    return pd.DataFrame(out)


def variant_table(var: pd.DataFrame, ms: pd.DataFrame) -> pd.DataFrame:
    """Our own variants against M*, same columns as opponent_table.

    Args:
        var: variant lines (with `name`).
        ms: output of check.

    Returns:
        As opponent_table.
    """
    return opponent_table(var, ms)


def _pct(x: float) -> str:
    """Percent with one decimal, '—' for NaN."""
    return "—" if math.isnan(x) else f"{100 * x:.1f}"


def _r(x: float) -> str:
    """Ratio with three decimals, '—' for NaN."""
    return "—" if math.isnan(x) else f"{x:.3f}"


def _count_rows(t: pd.DataFrame) -> list[str]:
    """Markdown lines of an opponent/variant count table (by the rule, then the old count)."""
    lines = [("| method | cells | nominal cells | nominal and judged | "
              "nominal but not judged | significantly narrower | not "
              "separable | significantly wider | no ratio | old convention: "
              "narrower / not separable / wider / no ratio | highest "
              "unbounded share % | lowest coverage % | highest share below "
              "85% % |"),
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    for r in t.itertuples(index=False):
        lines.append(f"| {r.name} | {r.n_cells} | {r.n_nominal} | {r.n_nominal_judged} | {r.n_nominal_unjudged} | "
                     f"{r.nom_sharper} | {r.nom_tie} | {r.nom_wider} | {r.nom_no_ratio} | {r.old_nom_sharper} / "
                     f"{r.old_nom_tie} / {r.old_nom_wider} / {r.old_nom_no_ratio} | {_pct(r.max_inf_share)} | "
                     f"{_pct(r.min_cov)} | {_pct(r.max_below85)} |")
    return lines


def _unjudged_rows(u: pd.DataFrame) -> list[str]:
    """Markdown lines of the nominal but not judged pairs."""
    lines = ["| method | year | hold-out | base | predictor | unbounded share % | coverage % | ratio [95% interval] (not judged, record only) | old-convention class |",
             "|---|---|---|---|---|---:|---:|---|---|"]
    for r in u.itertuples(index=False):
        lines.append(f"| {r.name} | {r.year} | {r.split} | {r.base} | {r.predictor} | {_pct(r.inf_share)} | "
                     f"{_pct(r.cov_mean)} | {_r(r.ratio_gm)} [{_r(r.ratio_lo)}, {_r(r.ratio_hi)}] | "
                     f"{SIG_LABEL.get(r.old_sig, 'no ratio')} |")
    if u.empty:
        lines.append("| none | | | | | | | | |")
    return lines


def _pair_counts(t: pd.DataFrame) -> str:
    """Count sentence of an opponent/variant table: by the rule and the old count."""
    return ("By the rule (nominal and judged): 'significantly narrower' (method, cell) combinations: "
            f"{int(t['nom_sharper'].sum())}, 'not separable' {int(t['nom_tie'].sum())}, 'significantly wider' "
            f"{int(t['nom_wider'].sum())}, 'no ratio' {int(t['nom_no_ratio'].sum())}; nominal but not judged "
            f"combinations: {int(t['n_nominal_unjudged'].sum())}. Old convention (no rule, compared whenever nominal): "
            f"'significantly narrower' {int(t['old_nom_sharper'].sum())}, 'not separable' {int(t['old_nom_tie'].sum())}, "
            f"'significantly wider' {int(t['old_nom_wider'].sum())}, 'no ratio' {int(t['old_nom_no_ratio'].sum())}.")


def _best_cell(name: str, n_nom: int, cov: float, gm: float, lo: float, hi: float, sig: str) -> str:
    if not name:
        return ("none" if n_nom == 0 else "none (all without ratio)") + " | — | — | —"
    return f"{name} | {_pct(cov)} | {_r(gm)} [{_r(lo)}, {_r(hi)}] | {SIG_LABEL[sig]}"


def render_markdown(mt: pd.DataFrame, ot: pd.DataFrame, bt: pd.DataFrame, vt: pd.DataFrame, source: str,
                    command: str, uo: pd.DataFrame | None = None, uv: pd.DataFrame | None = None,
                    cells_conf: str = "") -> str:
    """Render the tables as markdown (numbers only, no reading).

    Args:
        mt: mstar_table; ot: opponent_table; bt: best_opponent_table; vt: variant_table.
        source: path of the report read.
        command: the command line that produced the file.
        uo, uv: unjudged_table of the opponents and of the variants.
        cells_conf: path of the cells_conf.csv read.

    Returns:
        The markdown text.
    """
    uo = uo if uo is not None else pd.DataFrame(columns=UNJUDGED_COLUMNS)
    uv = uv if uv is not None else pd.DataFrame(columns=UNJUDGED_COLUMNS)
    n_nom = int((mt["nominal"] == 1).sum())
    L = ["# E17 confirmation-stage tally: M* and the published competitors", "",
         (f"Data: rows of `{source}` with entry == compare (read only); unbounded shares and judged flags taken from `{cells_conf}` (computed by "
          f"`code/paper_tables_v3.py` from the run directories). Command: `{command}`. This file lists only numbers and conventions, no interpretation."), "",
         ("Convention: cell = year × hold-out × predictor; coverage = mean of "
          "the per-deployment coverage and t 95% interval (unbounded intervals "
          "count as covering); nominal = the nominal flag of the report; share "
          "below 85% = share of deployments with coverage below 85%; ratio = "
          "geometric mean and t 95% interval of the per-deployment "
          "interval-score ratio (this method ÷ M*). Significantly narrower = "
          "upper limit of the ratio < 1, significantly wider = lower limit of "
          "the ratio > 1, not separable = interval contains 1, no ratio = "
          "ratio missing (not counted in the first three). Only cells shared "
          "with M* are compared."), "",
         ("Unbounded-interval rule (E7, `code/e11_vs_opponents.py`: `INF_SHARE_MAX` = 5% and "
          "`MethodSummary.judged`): a method whose mean over deployments of the share of unbounded "
          "(target, time) pairs in a cell exceeds 5%, or that has no finite interval score, takes no "
          "part in the comparison of interval scores (not judged). The counts by the rule count "
          "significantly narrower / not separable / significantly wider / no ratio only in the 'nominal "
          "and judged' cells, and the strongest competitor is chosen only among the nominal and judged "
          "competitors; the 'old convention' counts without the rule, comparing whenever nominal, and "
          "is given alongside for comparison."), "",
         "## 1. M* by cell", "",
         "| year | hold-out | predictor | M* row | deployments | coverage % [95% interval] | nominal | share below 85% % | unbounded share % |",
         "|---|---|---|---|---:|---|---:|---:|---:|"]
    for r in mt.itertuples(index=False):
        L.append(f"| {r.year} | {r.split} | {r.base} | {r.method} ({r.source}) | {int(r.n_deploy)} | "
                 f"{_pct(r.cov_mean)} [{_pct(r.cov_lo)}, {_pct(r.cov_hi)}] | {int(r.nominal)} | {_pct(r.below85)} | "
                 f"{_pct(r.inf_share)} |")
    L.append(f"| summary | | | | | lowest {_pct(float(mt['cov_mean'].min()))} | {n_nom}/{len(mt)} | highest "
             f"{_pct(float(mt['below85'].max()))} | highest {_pct(float(mt['inf_share'].max()))} |")
    L += ["", (f"Counts: M* nominal in {n_nom}/{len(mt)} cells (the rule only governs the comparison of interval scores and does not "
               f"change this number; the two conventions agree); largest unbounded share of M* {_pct(float(mt['inf_share'].max()))}%."), ""]
    L += ["## 2. Tally of the published competitors (relative to M*)", "",
          "Sorted by the number of nominal and judged cells, descending, then by the number of significantly wider cells, ascending. The four columns significantly narrower / not separable / significantly wider / no ratio are counted by the rule (nominal and judged cells).",
          "", *_count_rows(ot), "", f"Counts: {len(ot)} competitors. " + _pair_counts(ot), "",
          "### 2a. Nominal but not judged (competitor, cell)", "", *_unjudged_rows(uo), "",
          "## 3. Strongest competitor by cell (the smallest ratio among the nominal and judged competitors)", "",
          ("| year | hold-out | predictor | nominal and judged competitors | "
           "strongest competitor | coverage % | ratio [95% interval] | "
           "significance | nominal but not judged competitors (unbounded share %) "
           "| old-convention strongest competitor | old-convention coverage % | "
           "old-convention ratio [95% interval] | old-convention significance |"),
          "|---|---|---|---:|---|---:|---|---|---|---|---:|---|---|"]
    for r in bt.itertuples(index=False):
        new = _best_cell(r.name, r.n_nominal_opp, r.cov_mean, r.ratio_gm, r.ratio_lo, r.ratio_hi, r.sig)
        old = _best_cell(r.old_name, r.old_n_nominal_opp, r.old_cov_mean, r.old_ratio_gm, r.old_ratio_lo,
                         r.old_ratio_hi, r.old_sig)
        L.append(f"| {r.year} | {r.split} | {r.base} | {r.n_nominal_opp} | {new} | {r.unjudged or '—'} | {old} |")
    L += ["", (f"Counts (by the rule): cells without a nominal and judged competitor (or where none of them has a ratio): {int((bt['name'] == '').sum())}; cells "
               f"where the strongest competitor is significantly narrower: {int((bt['sig'] == 'sharper').sum())}, not separable: {int((bt['sig'] == 'tie').sum())}, "
               f"significantly wider: {int((bt['sig'] == 'wider').sum())}; cells whose strongest competitor differs from the old convention: "
               f"{int((bt['name'] != bt['old_name']).sum())}. Old convention: cells without a nominal competitor (or where none of them has a ratio): "
               f"{int((bt['old_name'] == '').sum())}; cells where the strongest competitor is significantly narrower: {int((bt['old_sig'] == 'sharper').sum())}, not "
               f"separable: {int((bt['old_sig'] == 'tie').sum())}, significantly wider: {int((bt['old_sig'] == 'wider').sum())}."),
          "", "## 4. Our own variants (relative to M*; M* itself not listed)", "",
          "Sources ours, e17fam (except hcp_jk, which counts as a competitor) and our own contrast rows in cheap and heavy (method starts with ours_ or fx_, or ends with _jxsub). Columns and order as in Table 2.", "",
          *_count_rows(vt), "", f"Counts: {len(vt)} variants. " + _pair_counts(vt), "",
          "### 4a. Nominal but not judged (variant, cell)", "", *_unjudged_rows(uv), ""]
    return "\n".join(L)


def long_csv(mt: pd.DataFrame, ot: pd.DataFrame, bt: pd.DataFrame, vt: pd.DataFrame,
             uo: pd.DataFrame | None = None, uv: pd.DataFrame | None = None) -> pd.DataFrame:
    """All tables in one long table with a column `table` (mstar, opponents, best_opponent, variants,
    unjudged_opponents, unjudged_variants)."""
    parts = [mt.assign(table="mstar"), ot.assign(table="opponents"), bt.assign(table="best_opponent"),
             vt.assign(table="variants")]
    parts += [u.assign(table=t) for u, t in ((uo, "unjudged_opponents"), (uv, "unjudged_variants"))
              if u is not None and len(u)]
    out = pd.concat(parts, ignore_index=True, sort=False)
    return out[["table", *[c for c in out.columns if c != "table"]]]


def write_outputs(report: Path, out: Path, command: str, cells_conf: Path = DEFAULT_CELLS_CONF) -> None:
    """Read the report and cells_conf.csv, run the checks, build the tables and write the markdown and the csv.

    Args:
        report: path of evidence/E17_conf_report.csv.
        out: markdown path; the csv goes to the same stem with .csv.
        command: command line recorded in the markdown.
        cells_conf: path of paper/tables/v3/cells_conf.csv (unbounded share and judged flag per line).

    Raises:
        TallyError: a check failed or cells_conf.csv is absent (nothing written).
        OSError: the report cannot be read or the outputs cannot be written.
    """
    cc = read_cells_conf(cells_conf)
    long = pd.read_csv(report, low_memory=False, dtype={"year": str})
    w = attach_rule(wide_table(long), cc)
    ms = check(w)
    opp, var = split_methods(w)
    mt, ot = mstar_table(ms), opponent_table(opp, ms)
    bt, vt = best_opponent_table(opp, ms), variant_table(var, ms)
    uo, uv = unjudged_table(opp, ms), unjudged_table(var, ms)
    text = render_markdown(mt, ot, bt, vt, str(report), command, uo, uv, str(cells_conf))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    long_csv(mt, ot, bt, vt, uo, uv).to_csv(out.with_suffix(".csv"), index=False)
    logger.info("M* nominal %d/%d; opponents %d; nominal, judged and sharper (opponent, cell) %d (old count %d); "
                "nominal but not judged %d; variants %d", int((mt["nominal"] == 1).sum()), len(mt), len(ot),
                int(ot["nom_sharper"].sum()), int(ot["old_nom_sharper"].sum()), len(uo), len(vt))


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 1 a check failed (nothing written); 2 bad arguments.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--report", type=Path, default=Path("evidence/E17_conf_report.csv"))
    ap.add_argument("--out", type=Path, default=Path("evidence/E17_conf_tally.md"))
    ap.add_argument("--cells-conf", type=Path, default=DEFAULT_CELLS_CONF,
                    help="cells_conf.csv of code/paper_tables_v3.py (unbounded share and judged flag; required)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/e17_tally.py", *(argv if argv is not None else sys.argv[1:])])
    if args.out.suffix != ".md":
        logger.error("--out must end in .md")
        return 2
    rep = args.report.resolve()
    if rep in (args.out.resolve(), args.out.with_suffix(".csv").resolve()):
        logger.error("the outputs would overwrite the report %s", args.report)
        return 2
    try:
        write_outputs(args.report, args.out, command, args.cells_conf)
    except TallyError as exc:
        logger.error("check failed, nothing written: %s", exc)
        return 1
    logger.info("written %s and %s", args.out, args.out.with_suffix(".csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
