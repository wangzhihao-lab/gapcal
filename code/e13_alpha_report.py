"""E13-D: main table at a given level alpha, the alpha = 0.1 reproduction check and the alpha = 0.1 / 0.05 comparison.

Subcommands (plan/E13_design.md 4; the E12 report files are not changed, their functions are imported):

* report: per dataset x hold-out x base, every method of the ours / cheap / heavy outputs at one level: deployments,
  pooled coverage (mean over deployments and t 95% CI), nominal (alpha_criteria: mean >= 1 - alpha - 0.01 and CI
  upper >= 1 - alpha), share of deployments below 1 - alpha - 0.05, mean width, unbounded share, interval score.
  Per-deployment rows as code/e12_report.py (e11_vs_opponents.e11_frame / opponent_frame; the interval score is
  the one the runs wrote, i.e. with 2/alpha of their level), restricted to the report split (FULL_RANGES) unless
  --split all. e13_alpha.apply_alpha(alpha) is applied first so that e11_dev's location threshold is 1 - alpha.
* compare: two output directories of one driver, value by value as text after sorting by the key; timing columns
  (sec_*, load1*, timing.md) and --exclude columns are left out; heavy: the old run's rows are restricted to the
  methods of the new one and the columns to the common ones (another --method-set).
* provenance: the level recorded in e13_alpha.py output directories (config.json, e13_alpha.json, gate-1 columns,
  column names); exit 1 on a problem.
* levels: per dataset x hold-out x method (one base), coverage and width at the two levels on the deployments both
  have, the smallest per-deployment width ratio, and for our variants the targets whose width at the second level is
  below that at the first.

Run (from the project root):
    .venv/bin/python -I code/e13_alpha_report.py report --alpha 0.05 \
    --ours runs/e13_alpha/ours --cheap runs/e13_alpha/cheap --heavy runs/e13_alpha/heavy --out evidence/E13_alpha.md
    (compare: `code/e13_alpha_report.py compare --kind ours --new <dir> --old <dir>`;
    levels: `code/e13_alpha_report.py levels --base krg --a ours=<dir> cheap=<dir> heavy=<dir>
    --b ours=<dir> cheap=<dir> heavy=<dir> --out <md>`)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e10_local as e10
import e11_vs_opponents as vo
import e13_alpha as e13
import uk_e7_report as er

__all__ = ["OURS_ROWS", "AlphaSummary", "alpha_criteria", "build_frame", "compare_dirs", "levels_rows", "main",
           "summarize"]

logger = logging.getLogger(__name__)

NAN = float("nan")
# Our rows of the table: the main method (gam_nt_global), the frozen t_gbm and pac_n, the standard pools.
OURS_ROWS = ("gam_nt_global", "t_gbm", "t_gbm_l4", "g", "gamma_global", "pac_n", "loo_t_sc", "loo_t",
             "loo_global_sc")
KEYS: dict[str, list[str]] = {"targets.csv": ["dataset", "scheme", "deploy", "sensor", "base", "variant"],
                              "deploy.csv": ["dataset", "scheme", "deploy"],
                              "metrics.csv": ["dataset", "scheme", "deploy", "predictor", "method", "score"],
                              "sites.csv": ["dataset", "scheme", "deploy", "sensor"]}
FILES = {"ours": ("targets.csv", "deploy.csv"), "cheap": ("metrics.csv", "sites.csv", "deploy.csv"),
         "heavy": ("metrics.csv", "sites.csv", "deploy.csv")}
TIMING_RE = re.compile(r"^(sec_|load1)|_sec$")
HEADER = ["method", "source", "deployments", "pooled coverage %", "95% CI", "nominal", "low-coverage deployments %", "mean width", "unbounded %", "interval score"]


# ----------------------------------------------------------------------------- criteria and summaries


def alpha_criteria(alpha: float) -> dict[str, float]:
    """The thresholds of the report at level alpha (at 0.1: 0.89, 0.90, 0.85 as code/e12_report.py).

    Args:
        alpha: Miscoverage level.

    Returns:
        nominal_mean (1 - alpha - 0.01), nominal_upper (1 - alpha), low (1 - alpha - 0.05).
    """
    lv = e13.derived_levels(alpha)
    return {"nominal_mean": lv["nominal_mean"], "nominal_upper": lv["nominal_upper"], "low": lv["low_deploy"]}


@dataclass(frozen=True)
class AlphaSummary:
    """Across-deployment numbers of one method in one cell at one level."""

    method: vo.Method
    n: int
    cov: er.Interval
    nominal: bool
    low: float
    width: float
    inf: float
    isc: float


def summarize(rows: pd.DataFrame, m: vo.Method, alpha: float) -> AlphaSummary:
    """Summary of one method's per-deployment rows (columns cov, width, inf_pairs, is) at level alpha.

    Args:
        rows: Per-deployment rows (vo.COLUMNS) of one cell and method.
        m: The method.
        alpha: Miscoverage level.

    Returns:
        AlphaSummary; nominal needs at least 2 deployments.
    """
    c = alpha_criteria(alpha)
    covs = rows["cov"].to_numpy(dtype=np.float64)
    fin = covs[np.isfinite(covs)]
    iv = er.t_interval(fin)
    nominal = bool(iv.n >= 2 and iv.mean >= c["nominal_mean"] - 1e-12 and iv.hi >= c["nominal_upper"] - 1e-12)
    return AlphaSummary(method=m, n=int(fin.size), cov=iv, nominal=nominal,
                        low=float(np.mean(fin < c["low"])) if fin.size else NAN, width=e10._mean(rows["width"]),
                        inf=e10._mean(rows["inf_pairs"]), isc=e10._mean(rows["is"]))


def _method_key(m: vo.Method) -> tuple[object, ...]:
    """Ours (OURS_ROWS order), cheap (abs before norm), heavy, references, others."""
    rank = {"ours": 0, "cheap": 1, "heavy": 2, "ref": 3, "fx": 4, "other": 5}
    if m.kind == "ours":
        pos = OURS_ROWS.index(m.method) if m.method in OURS_ROWS else 99
    elif m.kind == "cheap":
        pos = vo.CHEAP_OPPONENTS.index(m.method)
    elif m.kind == "heavy":
        pos = vo.HEAVY_OPPONENTS.index(m.method)
    else:
        pos = 0
    return rank[m.kind], pos, m.method, m.score != "abs", m.score, m.predictor


def _methods(frame: pd.DataFrame) -> list[vo.Method]:
    u = frame[["source", "method", "score", "predictor"]].drop_duplicates()
    return sorted({vo.Method(*map(str, r)) for r in u.itertuples(index=False)}, key=_method_key)


def build_frame(ours: Sequence[Path], cheap: Sequence[Path], heavy: Sequence[Path], split: str = "report",
                variants: Sequence[str] = OURS_ROWS) -> pd.DataFrame:
    """Per-deployment rows of our variants and of the cheap and heavy opponents (vo.COLUMNS).

    Args:
        ours: e12_ours / e13_alpha ours output directories (or parents).
        cheap: Cheap-group output directories.
        heavy: Heavy-group output directories.
        split: "report" (FULL_RANGES) or "all".
        variants: Our variants to keep.

    Returns:
        The rows (empty frame with vo.COLUMNS if there is nothing).
    """
    parts: list[pd.DataFrame] = []
    if ours:
        t, _dep, _f, _dirs = e10.load_runs([Path(p) for p in ours])
        parts.append(vo.e11_frame(t, variants))
    for kind, paths in (("cheap", cheap), ("heavy", heavy)):
        if paths:
            g = er.read_group(kind, [Path(p) for p in paths])
            if len(g.metrics):
                parts.append(vo.opponent_frame(g.metrics, "e7" if kind == "cheap" else "heavy"))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=vo.COLUMNS)
    frame = pd.concat(parts, ignore_index=True)
    return frame[vo.in_split(frame["dataset"], frame["deploy"], split)].reset_index(drop=True)


def _kind_label(m: vo.Method) -> str:
    return {"ours": "ours (e12_ours)", "cheap": "cheap group", "heavy": "heavy group", "ref": "heavy-group reference (not a competitor)",
            "fx": "heavy-group pool × calibrator (not a competitor)"}.get(m.kind, m.kind)


def report_lines(frame: pd.DataFrame, alpha: float, command: str) -> list[str]:
    """Markdown of the main table at level alpha."""
    c = alpha_criteria(alpha)
    lines = [f"# E13-D main table (α = {alpha:g}, nominal coverage {100 * (1 - alpha):g}%)", "",
             f"Command: `{command}`", "",
             (f"Nominal = mean deployment pooled coverage ≥ {100 * c['nominal_mean']:.0f}% and 95% CI upper end ≥ "
              f"{100 * c['nominal_upper']:.0f}%; low-coverage deployments = share of deployments with coverage < {100 * c['low']:.0f}%; width and "
              f"interval score are deployment means (the interval score uses the run-time 2/α = {2 / alpha:g}); unbounded % = deployment mean of "
              "unbounded targets (our variants) or unbounded pairs (competitors). Same convention as the main table of `code/e12_report.py`."), ""]
    if frame.empty:
        return [*lines, "No result.", ""]
    for cell in vo._cells(frame):
        sub = vo._cell_frame(frame, *cell)
        rows = []
        for m in _methods(sub):
            s = summarize(vo.rows_of(sub, m), m, alpha)
            rows.append([m.label(), _kind_label(m), s.n, e10._pct(s.cov.mean), e10._ci(s.cov),
                         "yes" if s.nominal else ("too few deployments" if s.cov.n < 2 else "no"), e10._pct(s.low),
                         e10._g(s.width), e10._pct(s.inf), e10._g(s.isc)])
        lines += [f"## {e10._cell(cell[0], cell[1])} · {e10.BASE_NAMES.get(cell[2], cell[2])}", ""]
        lines += er.md_table(HEADER, rows, "llrrllrrrr")
    return lines


# ----------------------------------------------------------------------------- compare


def _read_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def compare_csv(new: pd.DataFrame, old: pd.DataFrame, key: list[str], exclude: Sequence[str] = (),
                common_only: bool = False) -> dict[str, object]:
    """Compare two CSV tables read as text, row by row after sorting by key.

    Args:
        new: The new table.
        old: The reference table (already restricted to the rows that should be in new).
        key: Key columns.
        exclude: Columns left out (besides the timing columns).
        common_only: Compare only the columns both have (else differing column sets count as a difference).

    Returns:
        rows_new, rows_old, cols (compared), only_new, only_old, cells, diff (cells that differ), max_rel (largest
        relative difference of the differing numeric cells), examples (up to 5).
    """
    drop = {c for c in set(new.columns) | set(old.columns) if TIMING_RE.search(c) or c in exclude}
    cols_new = [c for c in new.columns if c not in drop]
    cols_old = [c for c in old.columns if c not in drop]
    only_new = sorted(set(cols_new) - set(cols_old))
    only_old = sorted(set(cols_old) - set(cols_new))
    cols = [c for c in cols_new if c in set(cols_old)]
    a = new.sort_values(key).reset_index(drop=True)[cols]
    b = old.sort_values(key).reset_index(drop=True)[cols]
    out: dict[str, object] = {"rows_new": len(new), "rows_old": len(old), "cols": len(cols), "only_new": only_new,
                              "only_old": only_old, "cells": 0, "diff": 0, "max_rel": 0.0, "examples": []}
    if len(a) != len(b) or not a[key].equals(b[key]):
        out["diff"] = -1
        out["examples"] = ["row keys differ"]
        return out
    ne = a.to_numpy() != b.to_numpy()
    out["cells"] = int(ne.size)
    out["diff"] = int(ne.sum()) + (0 if common_only else len(only_new) + len(only_old))
    rels = []
    ex = []
    for r, c in zip(*np.nonzero(ne), strict=True):
        x, y = a.iat[r, c], b.iat[r, c]
        try:
            fx, fy = float(x), float(y)
            rels.append(abs(fx - fy) / max(abs(fy), 1e-300))
        except ValueError:
            pass
        if len(ex) < 5:
            ex.append(f"{dict(zip(key, a.loc[r, key], strict=True))} {cols[c]}: {x!r} vs {y!r}")
    out["max_rel"] = float(max(rels)) if rels else 0.0
    out["examples"] = ex
    return out


def compare_dirs(kind: str, new: Path, old: Path, exclude: Sequence[str] = ()) -> dict[str, dict[str, object]]:
    """Compare the output files of one driver (FILES[kind]); see compare_csv.

    Args:
        kind: ours, cheap or heavy.
        new: The new output directory.
        old: The reference output directory.
        exclude: Extra columns to leave out.

    Returns:
        {file name: compare_csv result}.
    """
    res: dict[str, dict[str, object]] = {}
    heavy = kind == "heavy"
    methods: set[str] = set()
    if heavy:
        methods = set(_read_text(new / "metrics.csv")["method"])
    for name in FILES[kind]:
        a, b = _read_text(new / name), _read_text(old / name)
        if heavy and name == "metrics.csv":
            b = b[b["method"].isin(methods)]
        ex = list(exclude)
        if heavy and name == "deploy.csv":
            ex.append("groups")
        res[name] = compare_csv(a, b, KEYS[name], ex, common_only=heavy)
    return res


# ----------------------------------------------------------------------------- levels


def _target_violations(a_dirs: Sequence[Path], b_dirs: Sequence[Path], base: str) -> dict[tuple[str, str, str], int]:
    """Our variants: targets whose mean width at level b is below that at level a (same deployment, target)."""
    ta, _d, _f, _x = e10.load_runs([Path(p) for p in a_dirs])
    tb, _d, _f, _x = e10.load_runs([Path(p) for p in b_dirs])
    key = ["dataset", "scheme", "deploy", "sensor", "base", "variant"]
    j = ta[ta["base"] == base][[*key, "width"]].merge(tb[tb["base"] == base][[*key, "width"]], on=key,
                                                      suffixes=("_a", "_b"))
    wa, wb = j["width_a"].to_numpy(dtype=float), j["width_b"].to_numpy(dtype=float)
    bad = np.isfinite(wa) & (wb < wa * (1 - 1e-12))
    j = j.assign(bad=bad)
    return {(str(d), str(s), str(v)): int(g["bad"].sum()) for (d, s, v), g in
            j.groupby(["dataset", "scheme", "variant"], sort=False)}


def levels_rows(fa: pd.DataFrame, fb: pd.DataFrame, base: str,
                viol: dict[tuple[str, str, str], int]) -> list[list[object]]:
    """Rows of the level comparison (one base): coverage and width at both levels on the common deployments.

    Args:
        fa: Per-deployment rows at the first level.
        fb: Per-deployment rows at the second level.
        base: Base (krg or lr).
        viol: Our variants' target-level width violations (see _target_violations).

    Returns:
        Rows: dataset · scheme, method, deployments, coverage % at a and b (mean over deployments, then the
        per-deployment values), width at a and b, smallest per-deployment width ratio b / a, targets with a smaller
        width at b (ours) or deployments with a smaller width (opponents).
    """
    key = ["dataset", "scheme", "source", "method", "score", "predictor", "deploy"]
    j = fa[fa["base"] == base].merge(fb[fb["base"] == base], on=[*key, "base"], suffixes=("_a", "_b"))
    rows: list[list[object]] = []
    for name, scheme in dict.fromkeys(zip(j["dataset"], j["scheme"], strict=True)):
        cell = j[(j["dataset"] == name) & (j["scheme"] == scheme)]
        for m in _methods(cell):
            r = vo.rows_of(cell, m)
            ratio = r["width_b"].to_numpy(dtype=float) / r["width_a"].to_numpy(dtype=float)
            per = " / ".join(f"{100 * x:.1f}" for x in r["cov_b"].to_numpy(dtype=float))
            if m.kind == "ours":
                worse = f"{viol.get((name, scheme, m.method), 0)} target(s)"
            else:
                worse = f"{int(np.sum(ratio < 1 - 1e-12))} deployment(s)"
            rows.append([e10._cell(name, scheme), m.label(), len(r), e10._pct(e10._mean(r["cov_a"])),
                         e10._pct(e10._mean(r["cov_b"])), per, e10._g(e10._mean(r["width_a"])),
                         e10._g(e10._mean(r["width_b"])),
                         e10._g(float(np.nanmin(ratio))) if np.isfinite(ratio).any() else "—", worse,
                         f"{e10._pct(e10._mean(r['inf_pairs_a']))} → {e10._pct(e10._mean(r['inf_pairs_b']))}"])
    return rows


def provenance(dirs: Sequence[Path], alpha: float) -> list[str]:
    """Problems with the level recorded in output directories (empty list: every record names alpha).

    Checks config.json (config.alpha, config.gate1.alpha = alpha, config.delta = 0.1; ours also e12.alpha and the
    GBM quantile 1 - alpha), e13_alpha.json (alpha, effective values), deploy.csv of the cheap group (gate1_* empty
    when alpha != 0.1) and that no column name of the CSV files carries a level other than the loc90 names.

    Args:
        dirs: Output directories of e13_alpha.py.
        alpha: The level they should be at.

    Returns:
        One line per problem.
    """
    bad: list[str] = []
    cov = e13.derived_levels(alpha)["coverage"]
    for d in dirs:
        cfg = json.loads((d / "config.json").read_text())
        c = cfg.get("config", {})
        if c.get("alpha") != alpha or c.get("gate1", {}).get("alpha") != alpha or c.get("delta") != 0.1:
            bad.append(f"{d}: config alpha {c.get('alpha')}, gate1 {c.get('gate1', {}).get('alpha')}, "
                       f"delta {c.get('delta')}")
        if "e12" in cfg and (cfg["e12"].get("alpha") != alpha or cfg["e12"].get("gbm", {}).get("quantile") != cov):
            bad.append(f"{d}: e12 alpha {cfg['e12'].get('alpha')}, gbm {cfg['e12'].get('gbm')}")
        info = json.loads((d / e13.INFO_NAME).read_text())
        ev = info.get("effective_values", {})
        if info.get("alpha") != alpha or ev.get("E7Config().alpha") != alpha or ev.get("e11_dev.ALPHA") != alpha:
            bad.append(f"{d}: e13_alpha.json alpha {info.get('alpha')}")
        dep = pd.read_csv(d / "deploy.csv")
        g1 = [c for c in dep.columns if c.startswith("gate1_")]
        if g1 and alpha != e13.REF_ALPHA and dep[g1].notna().any().any():
            bad.append(f"{d}: gate-1 columns filled at alpha = {alpha}")
        for f in ("targets.csv", "metrics.csv", "sites.csv", "deploy.csv"):
            if (d / f).exists():
                cols = pd.read_csv(d / f, nrows=0).columns
                odd = [c for c in cols if re.search(r"(0\.1|0\.9|_90|alpha)", c) and "loc90" not in c]
                if odd:
                    bad.append(f"{d}/{f}: level-like column names {odd}")
    return bad


def _dirs_arg(items: Sequence[str]) -> dict[str, list[Path]]:
    """kind=dir items -> {kind: [dirs]}."""
    out: dict[str, list[Path]] = {"ours": [], "cheap": [], "heavy": []}
    for it in items:
        k, _, v = it.partition("=")
        if k not in out or not v:
            raise SystemExit(f"bad item {it!r} (expected ours=DIR, cheap=DIR or heavy=DIR)")
        out[k].append(Path(v))
    return out


# ----------------------------------------------------------------------------- CLI


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("report", help="main table at one level")
    r.add_argument("--alpha", type=float, required=True)
    r.add_argument("--ours", type=Path, nargs="*", default=[])
    r.add_argument("--cheap", type=Path, nargs="*", default=[])
    r.add_argument("--heavy", type=Path, nargs="*", default=[])
    r.add_argument("--split", choices=("report", "all"), default="report")
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare", help="two output directories of one driver, value by value")
    c.add_argument("--kind", choices=tuple(FILES), required=True)
    c.add_argument("--new", type=Path, required=True)
    c.add_argument("--old", type=Path, required=True)
    c.add_argument("--exclude", nargs="*", default=[])
    pv = sub.add_parser("provenance", help="the level recorded in output directories")
    pv.add_argument("--alpha", type=float, required=True)
    pv.add_argument("dirs", type=Path, nargs="+")
    lv = sub.add_parser("levels", help="coverage and width at two levels")
    lv.add_argument("--a", nargs="+", required=True, metavar="KIND=DIR", help="first level (alpha = 0.1)")
    lv.add_argument("--b", nargs="+", required=True, metavar="KIND=DIR", help="second level")
    lv.add_argument("--base", default="krg")
    lv.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run a subcommand; compare returns 1 when a file differs.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    command = " ".join(shlex.quote(a) for a in [sys.executable, "-I", *sys.argv])
    if args.command == "report":
        e13.apply_alpha(args.alpha)
        frame = build_frame(args.ours, args.cheap, args.heavy, args.split)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(report_lines(frame, args.alpha, command)) + "\n")
        logger.info("%s written (%d per-deployment rows)", args.out, len(frame))
        return 0
    if args.command == "compare":
        res = compare_dirs(args.kind, args.new, args.old, args.exclude)
        ok = True
        for name, r in res.items():
            sys.stdout.write(f"{name}: rows {r['rows_new']}/{r['rows_old']}, columns compared {r['cols']}, "
                             f"cells {r['cells']}, differing {r['diff']}, max rel {r['max_rel']:.3g}; "
                             f"only new {r['only_new']}, only old {r['only_old']}\n")
            for e in r["examples"]:  # type: ignore[union-attr]
                sys.stdout.write(f"    {e}\n")
            ok &= r["diff"] == 0
        sys.stdout.write("ALL SAME\n" if ok else "DIFFERENT\n")
        return 0 if ok else 1
    if args.command == "provenance":
        bad = provenance(args.dirs, args.alpha)
        sys.stdout.write("".join(f"{x}\n" for x in bad) + ("PROVENANCE OK\n" if not bad else "PROVENANCE PROBLEMS\n"))
        return 0 if not bad else 1
    a, b = _dirs_arg(args.a), _dirs_arg(args.b)
    fa = build_frame(a["ours"], a["cheap"], a["heavy"], "all")
    fb = build_frame(b["ours"], b["cheap"], b["heavy"], "all")
    viol = _target_violations(a["ours"], b["ours"], args.base) if a["ours"] and b["ours"] else {}
    rows = levels_rows(fa, fb, args.base, viol)
    head = ["dataset · hold-out", "method", "deployments", "coverage % (a)", "coverage % (b)", "coverage % (b) by deployment", "width (a)", "width (b)",
            "width ratio b/a smallest", "width narrowed", "unbounded % a → b"]
    lines = er.md_table(head, rows, "llrrrlrrrll")
    text = "\n".join(lines) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
