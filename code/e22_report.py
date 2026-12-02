"""E22 report: IGNNK as the predictor on the AQS 2024 and AURN 2024 confirmation data (plan/E20_design.md 3, 3.1).

Read only, nothing is run. Added after the confirmation (it reads the confirmation data); the paper marks it "added
after the confirmation". The reading rule is design 3.1 item 6, written before the run.

Inputs:
* --runs-root (default runs/e22_deep): <year>/<block>/ of code/e22_deep_conf.py run (cloud/make_jobs_e22.py; year
  y2024 = AQS 2024 whole-state hold-out, aurn2024 = AURN 2024 whole-region hold-out; block
  <dataset>_cluster_<d>_<d+1>, one deployment per block; targets.csv, deploy.csv, failures.csv, config.json).
* The expected deployments are counted from the split directories (cloud/make_jobs_e22.cell_range:
  splits/e17_conf_y2024_fam, splits/e17_conf_aurn2024_fam) and must equal paper_tables_v3.BLOCKS' n_expected.
* --cells-admin (default paper/tables/v3/cells_admin.csv): the kriging (KRG) and linear (LR) numbers of the same sets,
  read as they are (not recomputed), for the side-by-side table.

Completeness (all must hold, else exit 1 and nothing written; --allow-incomplete writes over what is present, marked
INCOMPLETE, and is refused with exit 2 when an output would go under evidence/ or paper/): every expected deployment in
its own block, no extra block or deployment, no deployment twice; failures.csv present and with no row in every
block; the graph record of every config*.json as fixed in design 3.1 item 1 (code/e22_deep_conf.graph_problems:
W = exp(-d / 100 km), no threshold, driver sha256 current); deploy.csv base ``ignnk``, scheme ``cluster``, fold_by
``mask``, epochs_max equal to the IGNNK set-up of the driver (750); targets.csv base ``ignnk`` and, for every
deployment, all variants of cloud/check_chunk_e17deep.expected() with as many rows and distinct sensors as
n_unobserved.

Rows (variant names of code/e17_deep.py): Split CP = loo_global_sc, Split CP with learned scale = loo_t_sc, GapCal =
gam_t_global_f01. Per set x row, through the functions of the paper's administrative tables (nothing re-implemented):
per deployment code/e11_vs_opponents.e11_frame (e11_dev.per_deploy_metrics; unbounded share = share of the valid pairs
on targets with an infinite width; interval score and width over the bounded targets), then
code/e20_report.summarize: deployment-mean coverage with t 95% interval, nominal (e11_dev._nominal: mean >= 89%,
upper end >= 90%), share below 85%, unbounded share and judged (<= e11_vs_opponents.INF_SHARE_MAX and a finite
interval score), mean interval score over bounded pairs, the paired interval-score ratio row / GapCal
(e11_vs_opponents.paired_ratio, e13_admin_report.geo_interval: geometric mean, exp of the t 95% interval of the
logs), the reading-weighted coverage sum n cov / sum n with a deployment-bootstrap 95% percentile interval
(e19_weighted_coverage.boot_weights, one draw per set shared by the rows, seed crc32("e22|<year>|ignnk|cov_pooled")
% 2**32; e20_report.pooled_interval). "Reaches nominal" = nominal and judged (paper_tables_v3._cov: a line with more
than 5% unbounded intervals is not marked nominal).

Outputs: --out-dir/E22_ignnk_conf.md and .csv (one line per set x base x row: ignnk computed here, krg and lr copied
from cells_admin.csv); --tables-dir/tab_ignnk_conf.tex (rows = methods; per set coverage [t 95% CI] and ratio to
GapCal [95% interval]; bold = nominal and judged, ratio -- when not judged, as tab_deep.tex and tab_admin.tex).

Run after all 58 jobs are done (from the project root):
    .venv/bin/python -I code/e22_report.py

"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import check_chunk_e17deep as cce
import e11_vs_opponents as vo
import e13_deep_report as r13
import e19_weighted_coverage as e19
import e20_report as e20r
import make_jobs_e22 as mj
import paper_tables_v3 as v3

__all__ = ["BASE", "LINES", "SETS", "VARIANTS", "Line", "SetResult", "SetSpec", "admin_rows", "analyse_set",
           "boot_seed", "completeness", "frame_of", "long_table", "main", "render_md", "render_tex", "verdicts"]

logger = logging.getLogger(__name__)

NAN = float("nan")
BASE, VARIANTS = cce.expected()  # "ignnk" and the fourteen output variants of code/e17_deep.py
B_DEFAULT = 10000
REF = "gapcal"
INF_SHARE_MAX = vo.INF_SHARE_MAX
CMP_BASES: tuple[str, ...] = ("krg", "lr")
OUT_STEM = "E22_ignnk_conf"
TEX_NAME = "tab_ignnk_conf.tex"
GraphCheck = Callable[[Path, str], list[str]]


@dataclass(frozen=True)
class SetSpec:
    """One confirmation set: run directory label (cloud/make_jobs_e22.CELLS) and its column block of the paper."""

    year: str
    block: v3.Block


@dataclass(frozen=True)
class Line:
    """One table row: key, LaTeX label, variant of code/e17_deep.py, row key of cells_admin.csv."""

    key: str
    label: str
    variant: str
    admin_row: str

    @property
    def plain(self) -> str:
        """Label without LaTeX."""
        return e19._plain(self.label)


_BLK = {b.key: b for b in v3.BLOCKS}
SETS: tuple[SetSpec, ...] = (SetSpec("y2024", _BLK["aqs_2024"]), SetSpec("aurn2024", _BLK["aurn_2024"]))
LINES: tuple[Line, ...] = (
    Line("scp", "Split CP", "loo_global_sc", "scp_b"),
    Line("loo_t_sc", v3.LOO_T_NAME, "loo_t_sc", "loo_t_sc"),
    Line(REF, r"\GapCal{}", "gam_t_global_f01", "gapcal"),
)
for _s in SETS:  # the run labels and the paper's blocks must name the same dataset
    if mj.CELLS[_s.year][0] != _s.block.dataset:
        raise RuntimeError(f"{_s.year}: make_jobs_e22 dataset {mj.CELLS[_s.year][0]} != {_s.block.dataset}")
for _ln in LINES:
    if _ln.variant not in VARIANTS:
        raise RuntimeError(f"{_ln.variant} is not an output variant of code/e17_deep.py")


def _default_graph_check(out_dir: Path, dataset: str) -> list[str]:
    """code/e22_deep_conf.graph_problems (imported here: it loads torch)."""
    import e22_deep_conf as edc

    return edc.graph_problems(out_dir, dataset)


def _default_epochs(dataset: str) -> int:
    """Training epochs of the driver's IGNNK set-up (e5_ignnk.official_config inside e22_deep_conf.apply_patch;
    loads torch)."""
    import e22_deep_conf as edc

    with edc.apply_patch():
        return int(edc.ei.official_config(dataset).epochs)


# ----------------------------------------------------------------------------- loading and completeness


def load_set(runs_root: Path, sp: SetSpec) -> tuple[r13.Loaded, list[Path]]:
    """Rows of every block under runs_root/<year>/ (e13_deep_report.load_runs, column split = year) and the blocks."""
    root = runs_root / sp.year
    ld = r13.load_runs([root], sp.year)
    return ld, (r13._chunk_dirs(root) if root.is_dir() else [])


def completeness(ld: r13.Loaded, dirs: Sequence[Path], sp: SetSpec, expected: Sequence[int],
                 graph_check: GraphCheck | None = None, epochs: int | None = None) -> list[str]:
    """Every way the outputs of one set fall short (empty list = complete).

    Args:
        ld: Loaded rows of the set.
        dirs: Block directories found.
        sp: The set.
        expected: Expected deployments (from the split directory).
        graph_check: (block directory, dataset) -> problems (default code/e22_deep_conf.graph_problems).
        epochs: Expected epochs_max of deploy.csv (default: the driver's IGNNK set-up).

    Returns:
        Problems, one line each.
    """
    gc = graph_check or _default_graph_check
    want_epochs = _default_epochs(sp.block.dataset) if epochs is None else epochs
    name, ds = sp.block.name, sp.block.dataset
    probs = list(ld.problems)
    if len(expected) != sp.block.n_expected:
        probs.append(f"{name}: {len(expected)} deployments counted in the split, the paper table needs {sp.block.n_expected}")
    block_of = {d: mj.E22Job(sp.year, d).block for d in expected}
    have = {int(r.deploy) for r in ld.deploy.itertuples()} if len(ld.deploy) else set()
    miss = sorted(set(expected) - have)
    if miss:
        probs.append(f"{name}: missing deployments {r13._ranges(miss)} ({len(miss)})")
    for d in sorted(have - set(expected)):
        probs.append(f"{name}: extra deployment #{d} (not in the split)")
    for d in sorted(have & set(expected)):
        cd = ld.chunk_of.get((sp.year, ds, mj.SCHEME, d))
        if cd is not None and cd.name != block_of[d]:
            probs.append(f"{name} #{d} in block {cd.name}, should be in {block_of[d]}")
    names = set(block_of.values())
    for cd in dirs:
        if cd.name not in names:
            probs.append(f"{name}: extra block directory {cd.name}")
        if not (cd / "failures.csv").exists():
            probs.append(f"{name}: block {cd.name} missing failures.csv")
        probs += [f"{name}: block {cd.name} graph rule: {p}" for p in gc(cd, ds)]
    for r in ld.failures.itertuples():
        probs.append(f"{name}: failures.csv #{r.deploy}: {str(r.error)[:200]}")
    dep = ld.deploy
    if len(dep):
        for col, want in (("dataset", ds), ("scheme", mj.SCHEME), ("base", BASE), ("fold_by", mj.FOLD_BY),
                          ("epochs_max", str(want_epochs))):
            if col not in dep:
                probs.append(f"{name}: deploy.csv has no column {col}")
                continue
            for r in dep[dep[col].astype(str) != want].itertuples():
                probs.append(f"{name} #{int(r.deploy)}: {col} of deploy.csv = {getattr(r, col)}, should be {want}")
    t = ld.targets
    if len(t):
        bad = sorted(set(t["base"].astype(str)) - {BASE})
        if bad:
            probs.append(f"{name}: targets.csv has predictors {bad} (should have only {BASE})")
        extra = sorted(set(t["variant"].astype(str)) - set(VARIANTS))
        if extra:
            probs.append(f"{name}: targets.csv has unknown variants {extra}")
        g = t.groupby(["deploy", "variant"])
        counts, uniq = g.size(), g["sensor"].nunique()
        t_dep = {int(d) for d in t["deploy"].unique()}
    else:
        counts = uniq = pd.Series(dtype=int)
        t_dep = set()
    for d in sorted(t_dep - have):
        probs.append(f"{name} #{d} in targets.csv, not in deploy.csv")
    for r in dep.itertuples() if len(dep) else []:
        d, n_t = int(r.deploy), int(r.n_unobserved)
        for v in VARIANTS:
            n, u = int(counts.get((d, v), 0)), int(uniq.get((d, v), 0))
            if n == 0:
                probs.append(f"{name} #{d}: variant {v} missing (0 row(s))")
            elif n != n_t or u != n_t:
                probs.append(f"{name} #{d}: variant {v} has {n} row(s) ({u} target(s)), n_unobserved = {n_t}")
    return probs


# ----------------------------------------------------------------------------- numbers


def frame_of(t: pd.DataFrame) -> pd.DataFrame:
    """Per-deployment rows of the table's variants in the common layout (e11_vs_opponents.e11_frame)."""
    if t.empty:
        return pd.DataFrame(columns=vo.COLUMNS)
    return vo.e11_frame(t.drop(columns=[c for c in ("split", "chunk") if c in t]), [ln.variant for ln in LINES])


def boot_seed(sp: SetSpec) -> int:
    """Seed of the deployment bootstrap of one set (crc32, never Python hash())."""
    return zlib.crc32(f"e22|{sp.year}|{BASE}|cov_pooled".encode()) % 2**32


@dataclass
class SetResult:
    """Numbers of one set.

    Attributes:
        spec: The set.
        expected: Expected deployments.
        problems: Completeness problems.
        cells: Line key -> e20_report.summarize output plus cov_pooled_lo, cov_pooled_hi, reached, deployments.
        environment: One line on the platform, Python and torch recorded in the blocks' config.json.
        seed: Bootstrap seed.
    """

    spec: SetSpec
    expected: list[int]
    problems: list[str]
    cells: dict[str, dict[str, Any]]
    environment: str = ""
    seed: int = 0


def _reached(rec: Mapping[str, Any]) -> float:
    """1.0 when nominal and judged, 0.0 when either is 0, NaN without a verdict."""
    nom, jud = float(rec.get("nominal", NAN)), float(rec.get("judged", NAN))
    if nom == 0.0 or jud == 0.0:
        return 0.0
    return 1.0 if nom == 1.0 and jud == 1.0 else NAN


def analyse_set(frame: pd.DataFrame, sp: SetSpec, b: int) -> tuple[dict[str, dict[str, Any]], int]:
    """Numbers of the three lines of one set.

    Args:
        frame: frame_of rows of the set.
        sp: The set.
        b: Bootstrap resamples of the reading-weighted coverage.

    Returns:
        (line key -> numbers, bootstrap seed).
    """
    def rows_of(ln: Line) -> pd.DataFrame:
        return frame[frame["method"] == ln.variant] if len(frame) else frame

    ref = rows_of(next(ln for ln in LINES if ln.key == REF))
    idx = sorted(int(d) for d in ref["deploy"].unique()) if len(ref) else []
    seed = boot_seed(sp)
    w = e19.boot_weights(len(idx), b, seed) if idx else None
    out: dict[str, dict[str, Any]] = {}
    for ln in LINES:
        rows = rows_of(ln)
        rec: dict[str, Any] = dict(e20r.summarize(rows, ref, ln.key == REF, set()))
        lo, hi = e20r.pooled_interval(rows, idx, w)
        rec.update(cov_pooled_lo=lo, cov_pooled_hi=hi, reached=_reached(rec),
                   deployments=r13._ranges([int(d) for d in rows["deploy"]]) if len(rows) else "")
        out[ln.key] = rec
    return out, seed


def admin_rows(cells: pd.DataFrame, sp: SetSpec) -> dict[tuple[str, str], pd.Series | None]:
    """(base, line key) -> the cells_admin.csv row of the same set (paper_tables_v3.admin_lookup), KRG and LR."""
    specs = {r.key: r for r in v3.ADMIN_ROWS}
    return {(base, ln.key): v3.admin_lookup(cells, sp.block, base, specs[ln.admin_row])
            for base in CMP_BASES for ln in LINES}


def _environment(dirs: Sequence[Path]) -> str:
    """Distinct platform, Python and torch over the blocks' config.json."""
    seen: dict[str, set[str]] = {"platform": set(), "python": set(), "torch": set()}
    n = 0
    for d in dirs:
        p = d / "config.json"
        try:
            env = json.loads(p.read_text()).get("environment", {}) if p.exists() else None
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("%s: %s", p, exc)
            continue
        if env is None:
            continue
        n += 1
        for k, vals in seen.items():
            vals.add(str(env.get(k)))
    return (f"{n} config.json file(s): platform {sorted(seen['platform'])}; Python {sorted(seen['python'])}; torch "
            f"{sorted(seen['torch'])}")


# ----------------------------------------------------------------------------- verdicts and tables

UNIT_NAME = {"state": "whole state held out", "region": "whole region held out", "city": "whole city held out"}


def set_title(sp: SetSpec) -> str:
    """AQS 2024 whole state held out."""
    return f"{sp.block.name} {UNIT_NAME.get(sp.block.unit, sp.block.unit)}"


def _reach_text(rec: Mapping[str, Any] | None) -> str:
    if rec is None or not e20r._has(rec):  # type: ignore[arg-type]
        return "no result"
    r = float(rec.get("reached", NAN))
    if math.isnan(r):
        return "undetermined (too few deployments)"
    s = "at the nominal level" if r == 1.0 else "not at the nominal level"
    if float(rec.get("nominal", NAN)) == 1.0 and float(rec.get("judged", NAN)) == 0.0:
        s += f" (share of unbounded intervals above {100 * INF_SHARE_MAX:.0f}%, not counted as reached under the convention of the paper)"
    return s


def verdicts(results: Sequence[SetResult]) -> list[str]:
    """Design 3.1 item 6, one sentence per set: GapCal reaches nominal or not, Split CP reaches it or not."""
    out = []
    for res in results:
        g, s = res.cells.get(REF), res.cells.get("scp")
        out.append(f"- {set_title(res.spec)}: on the IGNNK predictor GapCal {_reach_text(g)}, Split CP {_reach_text(s)}.")
    return out


def _tex_cov(rec: Mapping[str, Any]) -> str:
    """Coverage [t 95% CI] in %, bold when nominal and judged (paper_tables_v3._cov)."""
    if not e20r._has(rec):  # type: ignore[arg-type]
        return "--"
    s = v3._cov(rec)  # type: ignore[arg-type]
    lo, hi = float(rec["cov_lo"]), float(rec["cov_hi"])
    return s + (f" [{100 * lo:.1f}, {100 * hi:.1f}]" if math.isfinite(lo) and math.isfinite(hi) else "")


def _tex_ratio(rec: Mapping[str, Any], is_ref: bool) -> str:
    """Ratio to GapCal [95% interval]; 1.00 for GapCal; -- when absent or not judged."""
    if not e20r._has(rec):  # type: ignore[arg-type]
        return "--"
    if is_ref:
        return "1.00"
    gm = float(rec["ratio_gm"])
    if v3._unjudged(rec) or not math.isfinite(gm):  # type: ignore[arg-type]
        return "--"
    lo, hi = float(rec["ratio_lo"]), float(rec["ratio_hi"])
    return f"{gm:.2f}" + (f" [{lo:.2f}, {hi:.2f}]" if math.isfinite(lo) and math.isfinite(hi) else "")


def render_tex(results: Sequence[SetResult], head: Sequence[str] = ()) -> list[str]:
    """tab_ignnk_conf.tex: rows = methods; per set coverage [CI] and ratio to GapCal [CI]."""
    k = len(results)

    def name(res: SetResult) -> str:
        n = int(res.cells.get(REF, {}).get("n_deploy", 0) or 0)
        cnt = str(res.spec.block.n_expected) if not res.problems else f"{n}/{res.spec.block.n_expected}"
        return f"{res.spec.block.name} ({cnt})"

    out = [*head, rf"\begin{{tabular}}{{@{{}}l*{{{k}}}{{ll}}@{{}}}}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{name(r)}}}" for r in results) + r" \\",
           " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(k)),
           "Method & " + " & ".join([r"Cov. [95\% CI] & Ratio [95\% CI]"] * k) + r" \\", r"\midrule"]
    for ln in LINES:
        vals = [c for r in results for c in (_tex_cov(r.cells.get(ln.key, {})),
                                             _tex_ratio(r.cells.get(ln.key, {}), ln.key == REF))]
        out.append(f"{ln.label} & " + " & ".join(vals) + rf" \\ % {ln.variant}")
    return [*out, r"\bottomrule", r"\end{tabular}"]


CSV_COLUMNS = ["set", "set_name", "dataset", "base", "row", "label", "variant", "source", "complete", "n_expected",
               "deployments", "n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "judged", "reached", "below85",
               "inf_share", "width_mean", "is_mean", "ratio_gm", "ratio_lo", "ratio_hi", "ratio_n", "n_pairs",
               "cov_pooled", "cov_pooled_lo", "cov_pooled_hi", "boot_b", "boot_seed"]
_FROM_ADMIN = {"n_deploy": "n_deploy", "cov_mean": "cov_mean", "cov_lo": "cov_lo", "cov_hi": "cov_hi",
               "nominal": "nominal", "judged": "judged", "below85": "below85", "inf_share": "inf_share",
               "width_mean": "width_mean", "is_mean": "is_mean", "ratio_gm": "ratio_gm", "ratio_lo": "ratio_lo",
               "ratio_hi": "ratio_hi", "ratio_n": "ratio_n"}


def _admin_rec(row: pd.Series | None) -> dict[str, Any]:
    """A cells_admin.csv row in the keys of summarize (nominal and judged as 1.0 / 0.0)."""
    if row is None:
        return {"n_deploy": 0.0}
    rec = {k: row.get(v, NAN) for k, v in _FROM_ADMIN.items()}
    rec["nominal"], rec["judged"] = e20r._b(rec["nominal"]), e20r._b(rec["judged"])
    rec["width"], rec["is"] = rec["width_mean"], rec["is_mean"]
    rec["method"] = row.get("method", "")
    rec["reached"] = _reached(rec)
    return rec


def long_table(results: Sequence[SetResult], admin: Mapping[str, Mapping[tuple[str, str], pd.Series | None]],
               b: int) -> pd.DataFrame:
    """One line per set x base x row (fractions): ignnk computed here, krg and lr from cells_admin.csv."""
    out: list[dict[str, Any]] = []
    for res in results:
        sp = res.spec
        common = {"set": sp.year, "set_name": sp.block.name, "dataset": sp.block.dataset,
                  "complete": not res.problems, "n_expected": sp.block.n_expected}
        for ln in LINES:
            rec = res.cells.get(ln.key, {})
            out.append({**common, "base": BASE, "row": ln.key, "label": ln.plain, "variant": ln.variant,
                        "source": "runs (e22_deep_conf)", **{k: rec.get(k, NAN) for k in CSV_COLUMNS
                                                             if k not in common and k in rec},
                        "width_mean": rec.get("width", NAN), "is_mean": rec.get("is", NAN), "boot_b": b,
                        "boot_seed": res.seed})
        for base in CMP_BASES:
            for ln in LINES:
                rec = _admin_rec(admin[sp.year].get((base, ln.key)))
                out.append({**common, "base": base, "row": ln.key, "label": ln.plain,
                            "variant": rec.get("method", ""), "source": "paper/tables/v3/cells_admin.csv",
                            "complete": True, **{k: rec.get(k, NAN) for k in _FROM_ADMIN}, "reached": rec["reached"]})
    df = pd.DataFrame(out).reindex(columns=CSV_COLUMNS)
    return df.astype({"boot_b": "Int64", "boot_seed": "Int64"})


def _pc(x: object, nd: int = 1) -> str:
    v = float(x) if x is not None else NAN  # type: ignore[arg-type]
    return f"{100 * v:.{nd}f}" if math.isfinite(v) else "—"


def _yn(v: object) -> str:
    f = float(v) if v is not None else NAN  # type: ignore[arg-type]
    return "—" if math.isnan(f) else ("yes" if f == 1.0 else "no")


def _md_ignnk(results: Sequence[SetResult]) -> list[str]:
    head = ["data", "method (variant)", "deployments", "mean coverage % [t 95%]", "nominal", "share of unbounded intervals %",
            f"interval score compared (unbounded ≤ {100 * INF_SHARE_MAX:.0f}%)", "at the nominal level", "deployments with coverage < 85% %",
            "mean interval score over bounded pairs", "interval-score ratio ÷ GapCal [95%] (pairs)", "coverage pooled over readings % [bootstrap 95%]"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join([":--", ":--"] + ["--:"] * (len(head) - 2)) + "|"]
    for res in results:
        for ln in LINES:
            rec = res.cells.get(ln.key, {})
            if not e20r._has(rec):  # type: ignore[arg-type]
                lines.append(f"| {res.spec.block.name} | {ln.plain} (`{ln.variant}`) | 0 | no result |" + " — |" * 8)
                continue
            is_s = _g(rec.get("is", NAN))
            lines.append("| " + " | ".join([
                res.spec.block.name, f"{ln.plain} (`{ln.variant}`)", f"{int(rec['n_deploy'])}",
                e20r._civ(rec), _yn(rec["nominal"]), _pc(rec["inf_share"], 2), _yn(rec["judged"]),
                _yn(rec["reached"]), _pc(rec["below85"]), is_s, e20r._ratio_md(rec, ln.key == REF),
                e20r._civ(rec, "pooled")]) + " |")
    return lines


def _g(x: object) -> str:
    """Three significant digits, — when not finite."""
    v = float(x) if x is not None else NAN  # type: ignore[arg-type]
    return f"{v:.4g}" if math.isfinite(v) else "—"


def _cov_nom(rec: Mapping[str, Any] | pd.Series | None) -> str:
    if rec is None or not e20r._has(rec):  # type: ignore[arg-type]
        return "no result"
    r = float(rec.get("reached", NAN))  # type: ignore[union-attr]
    word = "undetermined" if math.isnan(r) else ("reached" if r == 1.0 else "not reached")
    return f"{e20r._civ(rec)} ({word})"  # type: ignore[arg-type]


def _md_compare(results: Sequence[SetResult], admin: Mapping[str, Mapping[tuple[str, str], pd.Series | None]]
                ) -> list[str]:
    lines = ["| data | method | IGNNK (this run) | KRG (cells_admin.csv) | LR (cells_admin.csv) |",
             "|:--|:--|--:|--:|--:|"]
    for res in results:
        for ln in LINES:
            cells = [_cov_nom(res.cells.get(ln.key))]
            cells += [_cov_nom(_admin_rec(admin[res.spec.year].get((b, ln.key)))) for b in CMP_BASES]
            lines.append(f"| {res.spec.block.name} | {ln.plain} | " + " | ".join(cells) + " |")
    return lines


def render_md(results: Sequence[SetResult], admin: Mapping[str, Mapping[tuple[str, str], pd.Series | None]],
              command: str, stamp: str, runs_root: Path, b: int) -> list[str]:
    """The markdown report."""
    complete = not any(r.problems for r in results)
    title = "E22: coverage of the IGNNK predictor on the confirmation data (AQS 2024 whole states, AURN 2024 whole regions, nominal 90%)"
    out = [f"# {'' if complete else 'INCOMPLETE · '}{title}", "", f"Generated {stamp}. Command: `{command}`", "",
           "Conclusion (design 3.1, item 6, reading written before the runs):", "", *verdicts(results), ""]
    out += ["## Completeness", ""]
    for res in results:
        n_have = int(res.cells.get(REF, {}).get("n_deploy", 0) or 0)
        head = (f"- {set_title(res.spec)}: {len(res.expected)} deployments expected (split "
                f"`{mj.CELLS[res.spec.year][2]}`), {n_have} with a GapCal result; {res.environment}. ")
        out.append(head + ("Complete." if not res.problems else f"**{len(res.problems)} problem(s):**"))
        out += [f"  - {p}" for p in res.problems]
    out += ["", "## Convention", "",
            "- This item uses the confirmation data and was added after the confirmation (marked 'added after the confirmation' in the manuscript); it does not count as a confirmation.",
            (f"- Input `{runs_root}`; Split CP = `loo_global_sc`, Split CP with learned scale = `loo_t_sc`, GapCal = `gam_t_global_f01` "
             "(variant names of `code/e17_deep.py`, chosen as in the existing IGNNK table of the supplementary material)."),
            ("- Per deployment: `e11_vs_opponents.e11_frame` (`e11_dev.per_deploy_metrics`); "
             "coverage pooled over the valid (time, target) pairs, unbounded intervals counted "
             "as covering; share of unbounded intervals = share of the valid pairs on targets "
             "with infinite width; width and interval score only over bounded targets."),
            ("- Per dataset and row: `e20_report.summarize` (the same functions as the administrative hold-out table of the paper). Nominal = mean deployment coverage "
             f"≥ 89% and t 95% interval upper end ≥ 90% (`e11_dev._nominal`); interval scores are compared only when the unbounded share is ≤ {100 * INF_SHARE_MAX:.0f}% "
             "(`e11_vs_opponents.INF_SHARE_MAX`); 'at the nominal level' = nominal and comparable (the bold convention of `paper_tables_v3._cov`)."),
            ("- Interval-score ratio: this row ÷ GapCal on the same deployment, "
             "geometric mean; the interval is the t 95% interval of the logs, "
             "exponentiated (`e11_vs_opponents.paired_ratio`, "
             "`e13_admin_report.geo_interval`)."),
            (f"- Coverage pooled over readings: Σ n·cov / Σ n; the interval takes the 2.5% and 97.5% quantiles of {b} bootstrap resamples of the "
             "deployments with replacement (`e19_weighted_coverage.boot_weights`, one set of draws per dataset, shared by the three rows)."),
            "- The KRG and LR columns are taken from `paper/tables/v3/cells_admin.csv` (the Split CP row is `scp_b`), not recomputed.", "",
            "## Table 1: IGNNK predictor", "", *_md_ignnk(results), "",
            "## Table 2: the three predictors side by side (mean coverage % [t 95%], in parentheses whether at the nominal level)", "", *_md_compare(results, admin), ""]
    return out


# ----------------------------------------------------------------------------- main


def _under(path: Path, *dirs: Path) -> bool:
    p = path.resolve()
    return any(p == d.resolve() or d.resolve() in p.parents for d in dirs)


def run(args: argparse.Namespace, graph_check: GraphCheck | None = None, epochs: int | None = None) -> int:
    """Load, check, compute and write (see main for the exit codes)."""
    t0 = time.perf_counter()
    results: list[SetResult] = []
    for sp in SETS:
        expected = list(range(*mj.cell_range(sp.year, args.splits_root)))
        ld, dirs = load_set(args.runs_root, sp)
        probs = completeness(ld, dirs, sp, expected, graph_check, epochs)
        cells, seed = analyse_set(frame_of(ld.targets), sp, args.boot_b)
        results.append(SetResult(sp, expected, probs, cells, _environment(dirs), seed))
    problems = [p for r in results for p in r.problems]
    for p in problems:
        logger.error("%s", p)
    if problems and not args.allow_incomplete:
        logger.error("%d problems: nothing written (--allow-incomplete writes the tables marked INCOMPLETE)", len(problems))
        return 1
    guarded = (ROOT / "evidence", ROOT / "paper")
    if problems and (_under(args.out_dir, *guarded) or _under(args.tables_dir, *guarded)):
        logger.error("incomplete input: --allow-incomplete may not write under evidence/ or paper/; nothing written")
        return 2
    cells_admin = pd.read_csv(args.cells_admin)
    admin = {r.spec.year: admin_rows(cells_admin, r.spec) for r in results}
    command = shlex.join([Path(sys.argv[0]).name if sys.argv else "e22_report.py", *args.argv])
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    md = render_md(results, admin, command, stamp, args.runs_root, args.boot_b)
    flag = "" if not problems else "% INCOMPLETE: " + "; ".join(
        f"{r.spec.block.name} {len(r.problems)} problems" for r in results if r.problems)
    head = [f"% generated {stamp} by: {command}",
            *([flag] if flag else []),
            (f"% {OUT_STEM}.csv; IGNNK, added after the confirmation; Split CP = loo_global_sc, "
             f"{v3.LOO_T_NAME} = loo_t_sc, GapCal = gam_t_global_f01; bold = nominal and at most "
             f"{100 * INF_SHARE_MAX:.0f}% unbounded; ratio = interval score of the row / GapCal, geometric mean "
             "[t 95% CI]; -- = more than 5% unbounded")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{OUT_STEM}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    long_table(results, admin, args.boot_b).to_csv(args.out_dir / f"{OUT_STEM}.csv", index=False,
                                                    float_format="%.10g")
    (args.tables_dir / TEX_NAME).write_text("\n".join(render_tex(results, head)) + "\n", encoding="utf-8")
    logger.info("wrote %s/%s.{md,csv} and %s/%s (%d problems, %.1f s)", args.out_dir, OUT_STEM, args.tables_dir,
                TEX_NAME, len(problems), time.perf_counter() - t0)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0 written; 1 incomplete, nothing written; 2 --allow-incomplete with an output under evidence/ or paper/,
        nothing written.
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs" / "e22_deep", help="holds y2024/ and aurn2024/")
    p.add_argument("--out-dir", type=Path, default=ROOT / "evidence", help=f"{OUT_STEM}.md and .csv")
    p.add_argument("--tables-dir", type=Path, default=ROOT / "paper" / "tables" / "v3", help=TEX_NAME)
    p.add_argument("--cells-admin", type=Path, default=ROOT / "paper" / "tables" / "v3" / "cells_admin.csv",
                   help="KRG and LR numbers of the same sets")
    p.add_argument("--splits-root", type=Path, default=ROOT, help="project root holding splits/ (expected deployments)")
    p.add_argument("--boot-b", type=int, default=B_DEFAULT, help="bootstrap resamples of the reading-weighted coverage")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="write over what is present, marked INCOMPLETE (refused under evidence/ and paper/)")
    raw = sys.argv[1:] if argv is None else list(argv)
    args = p.parse_args(raw)
    args.argv = raw
    logging.basicConfig(level=logging.INFO, format="e22_report: %(levelname)s %(message)s", stream=sys.stderr)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
