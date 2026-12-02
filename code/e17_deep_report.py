"""E17 on the IGNNK base (code/e17_deep.py run, local): tables per cell x variant, the cross-pool table, the cross-platform check.

Reads stored outputs only (no experiment, no torch, nothing under external/IGNNK). Inputs: the three split directories
of code/e17_deep.py (--root holds frozen/, admin/, fam/; --frozen, --admin, --fam override each), one sub-directory
per block (targets.csv, deploy.csv, failures.csv, config.json); --e13-root holds the E13-C cloud outputs
(runs/e13_deep/{frozen,admin}) for the cross-platform check.

Expected blocks and deployments: cloud/make_jobs_e17_deep.make_jobs() (CELLS: 93 blocks, 180 deployments). Variants
and base: cloud/check_chunk_e17deep.expected() (BASE and OUTPUT_VARIANTS of code/e17_deep.py read with ast, 14
variants). Completeness (listed at the top of the report): every expected deployment present in the block of its
expected name, no extra block directory or deployment, no deployment in two blocks, every block has failures.csv and
it is empty, every deployment has all 14 variants with as many rows and distinct sensors as deploy.csv's
n_unobserved, base only ``ignnk`` in targets.csv and deploy.csv, deploy.csv's fold_by is ``mask`` in fam and
``sensor`` in frozen and admin. Without --allow-incomplete an incomplete input gives a report with the problem list
only and exit code 1; with it the tables are written over what is present, the first line says INCOMPLETE, and an output
under evidence/ is refused (exit 2, nothing written).

Numbers (definitions imported, none re-implemented): per deployment e11_dev.per_deploy_metrics; per cell x variant the
mean coverage with its t 95% CI (uk_e7_report.t_interval), nominal = e11_dev._nominal (mean >= 89% and CI upper >=
90%), share of deployments below e11_dev.LOW_DEPLOY (85%), mean width and interval score, and the paired
interval-score ratio to the cell's M* (gam_t_global_f01 of the same split) by e13_deep_report.geo_ratio (geometric
mean, exp of the t 95% CI of the log ratios).
* Cells: AQI-36 cluster, isolated, random; AQI-437 cluster, random (frozen); AQI-437 leave-one-city-out geometric
  pool (admin); leave-one-city-out administrative pool (fam).
* Cross-pool table (40 leave-one-city-out deployments, paired by deployment): only when loo_global_sc has exactly
  the same per-deployment coverage, width and interval score in admin and fam (both runs train the same IGNNK model);
  rows SCP-b, admin gam_nt_global, admin gam_t_global_f01, fam gam_nt_global, fam gam_t_global_f01 (M*), fam
  gamma_global; ratio to fam gam_t_global_f01.
* Cross-platform: the six shared variants on the five frozen cells and admin, this run's mean coverage minus that of
  runs/e13_deep (percentage points) and the largest absolute per-deployment coverage difference.

Outputs: --out (markdown), the same stem .csv (table per cell x variant), _deploys.csv (split x deployment x variant:
cov, width, is, n targets).

Run (from the project root):
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    MKL_NUM_THREADS=1 .venv/bin/python -I code/e17_deep_report.py report --root runs/e17_deep_local \
    --out evidence/E17_deep_results.md

"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import check_chunk_e17deep as cce
import e10_local as e10
import e11_dev as e11
import e13_deep_report as r13
import make_jobs_e17_deep as mje
import uk_e7_report as er

__all__ = [
    "CROSS_POOL",
    "MSTAR",
    "SPLITS",
    "Expected",
    "Loaded",
    "cell_name",
    "cell_table",
    "completeness",
    "cross_platform",
    "cross_pool",
    "expected_from_jobs",
    "load_all",
    "main",
    "per_deploy",
    "pool_premise",
]

logger = logging.getLogger(__name__)

Expected = r13.Expected
Loaded = r13.Loaded
BASE, VARIANTS = cce.expected()
E13_SHARED: tuple[str, ...] = tuple(v for v in VARIANTS if v in r13.VARIANTS)
MSTAR = "gam_t_global_f01"
SCP = "loo_global_sc"
SPLITS: tuple[str, ...] = tuple(mje.SPLITS)  # frozen, admin, fam
DKEY = r13.DKEY
CELL_KEY = ["split", "dataset", "scheme"]
SPLIT_NAMES = {"admin": "leave-one-city-out · geometric pool", "fam": "leave-one-city-out · administrative pool"}
# cross-pool rows: (label, split, variant); M* is the fam gam_t_global_f01 row
CROSS_POOL: tuple[tuple[str, str, str], ...] = (
    (f"SCP-b ({SCP})", "admin", SCP),
    ("former main method (geometric pool gam_nt_global)", "admin", "gam_nt_global"),
    ("geometric pool + time scale (geometric pool gam_t_global_f01)", "admin", MSTAR),
    ("administrative pool + location × time scale (administrative pool gam_nt_global)", "fam", "gam_nt_global"),
    ("M* (administrative pool gam_t_global_f01)", "fam", MSTAR),
    ("administrative pool without scale (administrative pool gamma_global)", "fam", "gamma_global"),
)
CROSS_REF = CROSS_POOL[4][0]
XP_SPLITS: tuple[str, ...] = ("frozen", "admin")
NAN = float("nan")


def fold_expected(split: str) -> str:
    """deploy.csv's fold_by of a split: the --fold-by of make_jobs_e17_deep, None = the driver's default ``sensor``."""
    return mje.FOLD_BY[split] or "sensor"


def expected_from_jobs() -> list[Expected]:
    """The blocks of cloud/make_jobs_e17_deep.make_jobs() (all cells, no limit)."""
    return [Expected(j.split, j.dataset, j.scheme, j.start, j.end, Path(j.out_dir).name) for j in mje.make_jobs()]


def _cell_order(c: tuple[str, str, str]) -> tuple[int, str, str]:
    return (SPLITS.index(c[0]) if c[0] in SPLITS else len(SPLITS), c[1], c[2])


def cell_name(c: tuple[str, str, str]) -> str:
    """Display name: frozen as e10_local._cell, admin and fam as AQI-437 · leave-one-city-out · geometric pool /
    administrative pool."""
    if c[0] in SPLIT_NAMES:
        return f"{e10.DATASET_NAMES.get(c[1], c[1])} · {SPLIT_NAMES[c[0]]}"
    return e10._cell(c[1], c[2])


# ----------------------------------------------------------------------------- loading and completeness


def load_all(roots: dict[str, Sequence[Path]]) -> tuple[Loaded, dict[str, list[Path]]]:
    """e13_deep_report.load_runs for every split, merged.

    Args:
        roots: split -> block directories or their parents.

    Returns:
        (Loaded of all splits, split -> block directories found).
    """
    parts = [r13.load_runs(list(roots[s]), s) for s in roots]
    dirs = {s: [d for r in roots[s] if Path(r).is_dir() for d in r13._chunk_dirs(Path(r))] for s in roots}
    ld = Loaded(pd.concat([p.targets for p in parts], ignore_index=True),
                pd.concat([p.deploy for p in parts], ignore_index=True),
                pd.concat([p.failures for p in parts], ignore_index=True),
                {k: v for p in parts for k, v in p.chunk_of.items()}, [x for p in parts for x in p.problems])
    return ld, dirs


def completeness(ld: Loaded, expected: Sequence[Expected], dirs: dict[str, list[Path]] | None = None) -> list[str]:
    """Every way the outputs fall short of the expected blocks (empty list = complete).

    Args:
        ld: Loaded rows of all splits.
        expected: Expected blocks.
        dirs: split -> block directories found (block names and failures.csv are checked; None = not checked).

    Returns:
        Problems, one line each (ld.problems first).
    """
    probs = list(ld.problems)
    have = {(str(r.split), str(r.dataset), str(r.scheme), int(r.deploy)) for r in ld.deploy.itertuples()}
    block_of: dict[tuple[str, str, str, int], str] = {}
    for e in expected:
        want = [(e.split, e.dataset, e.scheme, i) for i in range(e.start, e.end)]
        block_of.update({k: e.block for k in want})
        miss = [k[3] for k in want if k not in have]
        if len(miss) == len(want):
            probs.append(f"missing block {e.split}/{e.block} ({e.dataset} {e.scheme} deployments {r13._ranges(miss)})")
        elif miss:
            probs.append(f"block {e.split}/{e.block} missing deployment {r13._ranges(miss)}")
    for k in sorted(have - set(block_of)):
        probs.append(f"extra deployment {k[0]} {k[1]} {k[2]} #{k[3]} (not in the definition of make_jobs_e17_deep, tabulated anyway)")
    for k in sorted(have & set(block_of)):
        d = ld.chunk_of.get(k)
        if d is not None and d.name != block_of[k]:
            probs.append(f"{k[0]} {k[1]} {k[2]} #{k[3]} in block {d.name}, should be in {block_of[k]}")
    if dirs is not None:
        names = {(e.split, e.block) for e in expected}
        for split, ds in dirs.items():
            for d in ds:
                if (split, d.name) not in names:
                    probs.append(f"extra block directory {split}/{d.name} (not in the definition of make_jobs_e17_deep)")
                if not (d / "failures.csv").exists():
                    probs.append(f"{split}: block {d} missing failures.csv")
    for r in ld.failures.itertuples():
        probs.append(f"failures.csv: {r.split} {r.dataset} {r.scheme} #{r.deploy}: {str(r.error)[:200]}")
    if len(ld.deploy):
        if "base" in ld.deploy:
            bad = sorted(set(ld.deploy["base"].astype(str)) - {BASE})
            if bad:
                probs.append(f"deploy.csv has bases {bad} (should be only {BASE})")
        else:
            probs.append("deploy.csv has no base column")
        for split in [s for s in SPLITS if (ld.deploy["split"] == s).any()]:
            sub = ld.deploy[ld.deploy["split"] == split]
            want = fold_expected(split)
            if "fold_by" not in sub:
                probs.append(f"{split}: deploy.csv has no fold_by column (should be {want})")
                continue
            for r in sub[sub["fold_by"].astype(str) != want].itertuples():
                probs.append(f"{split} {r.dataset} {r.scheme} #{r.deploy}: fold_by of deploy.csv = {r.fold_by}, "
                             f"should be {want}")
    t = ld.targets
    if len(t):
        bad_base = sorted(set(t["base"].astype(str)) - {BASE})
        if bad_base:
            probs.append(f"targets.csv has bases {bad_base} (should be only {BASE})")
        extra_var = sorted(set(t["variant"].astype(str)) - set(VARIANTS))
        if extra_var:
            probs.append(f"targets.csv has unknown variants {extra_var} (not tabulated)")
        g = t.groupby([*DKEY, "variant"])
        counts, uniq = g.size(), g["sensor"].nunique()
    else:
        counts = uniq = pd.Series(dtype=int)
    t_keys = {(str(a), str(b), str(c), int(d)) for a, b, c, d in t[DKEY].drop_duplicates().itertuples(index=False)}
    for k in sorted(t_keys - have):
        probs.append(f"{k[0]} {k[1]} {k[2]} #{k[3]} in targets.csv, not in deploy.csv")
    for r in ld.deploy.itertuples():
        k = (str(r.split), str(r.dataset), str(r.scheme), int(r.deploy))
        n_t = int(r.n_unobserved)
        for v in VARIANTS:
            n, u = int(counts.get((*k, v), 0)), int(uniq.get((*k, v), 0))
            if n == 0:
                probs.append(f"{k[0]} {k[1]} {k[2]} #{k[3]}: variant {v} missing (0 row(s))")
            elif n != n_t or u != n_t:
                probs.append(f"{k[0]} {k[1]} {k[2]} #{k[3]}: variant {v} has {n} row(s) ({u} target(s)), n_unobserved = {n_t}")
    return probs


# ----------------------------------------------------------------------------- numbers


def per_deploy(t: pd.DataFrame, variants: Sequence[str] = VARIANTS, splits: Sequence[str] = SPLITS) -> pd.DataFrame:
    """e11_dev.per_deploy_metrics per split (column split added) plus n, the number of target rows.

    Args:
        t: targets.csv rows with a split column.
        variants: Variants kept.
        splits: Splits kept, in this order.

    Returns:
        One row per split x dataset x scheme x variant x deployment.
    """
    parts = []
    for split in splits:
        sub = t[(t["split"] == split) & t["variant"].isin(list(variants))] if len(t) else t
        if not len(sub):
            continue
        m = e11.per_deploy_metrics(sub).assign(split=split)
        n = (sub.groupby(["dataset", "scheme", "variant", "deploy"]).size().rename("n").reset_index()
             .astype({"dataset": str, "scheme": str, "variant": str, "deploy": int}))
        parts.append(m.merge(n, on=["dataset", "scheme", "variant", "deploy"], how="left"))
    cols = [*DKEY, "base", "variant", "cov", "width", "is", "n"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def summarise(cell: pd.DataFrame, variants: Sequence[str], ref: str) -> list[dict[str, Any]]:
    """Per variant of one cell: deployments, mean coverage [t 95% CI], nominal, low share, width, IS, ratio to ref.

    Args:
        cell: per_deploy rows of one cell (column variant, one row per deployment and variant).
        variants: Variants in display order (absent ones skipped).
        ref: Variant in the denominator of the paired interval-score ratio.

    Returns:
        Dicts with variant, n, cov, cov_lo, cov_hi, nominal (None below 2), low_share, n_nonfinite_cov, width,
        is_mean, is_ratio, is_ratio_lo, is_ratio_hi, is_ratio_n, is_ratio_dropped.
    """
    rows: list[dict[str, Any]] = []
    has_ref = bool((cell["variant"] == ref).any())
    for var in [v for v in variants if (cell["variant"] == v).any()]:
        sub = cell[cell["variant"] == var]
        covs = sub["cov"].to_numpy(dtype=np.float64)
        fin = covs[np.isfinite(covs)]
        nominal, iv = e11._nominal(fin)
        if var == ref:
            ratio, dropped = er.Interval(1.0, 1.0, 1.0, len(sub)), 0
        elif has_ref:
            ratio, dropped = r13.geo_ratio(cell, var, ref)
        else:
            ratio, dropped = er.Interval(NAN, NAN, NAN, 0), 0
        rows.append({"variant": var, "n": len(sub), "cov": iv.mean, "cov_lo": iv.lo, "cov_hi": iv.hi,
                     "nominal": (nominal if iv.n >= 2 else None),
                     "low_share": float(np.mean(fin < e11.LOW_DEPLOY)) if fin.size else NAN,
                     "n_nonfinite_cov": int(covs.size - fin.size), "width": e10._mean(sub["width"]),
                     "is_mean": e10._mean(sub["is"]), "is_ratio": ratio.mean, "is_ratio_lo": ratio.lo,
                     "is_ratio_hi": ratio.hi, "is_ratio_n": ratio.n, "is_ratio_dropped": dropped})
    return rows


def _cells(pdm: pd.DataFrame) -> list[tuple[str, str, str]]:
    present = {tuple(x) for x in pdm[CELL_KEY].astype(str).to_numpy().tolist()} if len(pdm) else set()
    return sorted(present, key=_cell_order)  # type: ignore[arg-type]


def _cell_rows(pdm: pd.DataFrame, c: tuple[str, str, str]) -> pd.DataFrame:
    return pdm[(pdm["split"] == c[0]) & (pdm["dataset"] == c[1]) & (pdm["scheme"] == c[2])]


def cell_table(pdm: pd.DataFrame) -> pd.DataFrame:
    """One row per cell x variant; the ratio is to the cell's own M* (gam_t_global_f01 of the same split).

    Returns:
        Columns split, dataset, scheme, cell, then those of summarise.
    """
    rows: list[dict[str, Any]] = []
    for c in _cells(pdm):
        for r in summarise(_cell_rows(pdm, c), VARIANTS, MSTAR):
            rows.append({"split": c[0], "dataset": c[1], "scheme": c[2], "cell": cell_name(c), **r})
    return pd.DataFrame(rows)


def pool_premise(pdm: pd.DataFrame) -> list[str]:
    """loo_global_sc must be identical per deployment in admin and fam (coverage, width, interval score, targets).

    Returns:
        Differences, one line each (empty = the premise holds); no deployment on either side is a difference.
    """
    sides = {s: pdm[(pdm["split"] == s) & (pdm["variant"] == SCP)].set_index("deploy") for s in ("admin", "fam")}
    a, f = sides["admin"], sides["fam"]
    out: list[str] = []
    if a.empty or f.empty:
        return [f"`{SCP}` has no deployments on the {'admin' if a.empty else 'fam'} side"]
    for d in sorted(set(a.index) ^ set(f.index)):
        out.append(f"#{d} only on the {'admin' if d in a.index else 'fam'} side")
    for d in sorted(set(a.index) & set(f.index)):
        for col in ("cov", "width", "is", "n"):
            x, y = float(a.at[d, col]), float(f.at[d, col])
            if not (x == y or (np.isnan(x) and np.isnan(y))):
                out.append(f"#{d} {col}: admin {x!r}, fam {y!r}")
    return out


def cross_pool(pdm: pd.DataFrame) -> pd.DataFrame:
    """The leave-one-city-out rows of CROSS_POOL paired by deployment, ratio to M* of fam.

    Returns:
        Columns label, split, source_variant, then those of summarise (variant = label).
    """
    parts = []
    for label, split, var in CROSS_POOL:
        sub = pdm[(pdm["split"] == split) & (pdm["dataset"] == "aqi437") & (pdm["variant"] == var)]
        parts.append(sub.assign(variant=label, split=split, source_variant=var))
    cp = pd.concat(parts, ignore_index=True)
    src = {label: (split, var) for label, split, var in CROSS_POOL}
    return pd.DataFrame([{"label": r["variant"], "split": src[r["variant"]][0], "source_variant": src[r["variant"]][1],
                          **r} for r in summarise(cp, [c[0] for c in CROSS_POOL], CROSS_REF)])


def cross_platform(pdm: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """This run minus the E13-C cloud run, the six shared variants on the frozen cells and admin.

    Args:
        pdm: per_deploy rows of this run.
        old: per_deploy rows of runs/e13_deep.

    Returns:
        Columns split, dataset, scheme, cell, variant, n_new, n_old, n_common, cov_new, cov_old, diff_pp (mean
        coverage new - old, percentage points), max_abs_pp (largest |per-deployment coverage difference| over the
        common deployments, percentage points).
    """
    rows: list[dict[str, Any]] = []
    cells = sorted({(c[0], c[1], c[2]) for c in mje.CELLS if c[0] in XP_SPLITS}, key=_cell_order)
    for c in cells:
        a, b = _cell_rows(pdm, c), _cell_rows(old, c)
        for var in E13_SHARED:
            x = a[a["variant"] == var].set_index("deploy")["cov"]
            y = b[b["variant"] == var].set_index("deploy")["cov"]
            if x.empty and y.empty:
                continue
            common = sorted(set(x.index) & set(y.index))
            d = np.array([float(x[i]) - float(y[i]) for i in common], dtype=np.float64)
            d = d[np.isfinite(d)]
            cn, co = e10._mean(x), e10._mean(y)
            rows.append({"split": c[0], "dataset": c[1], "scheme": c[2], "cell": cell_name(c), "variant": var,
                         "n_new": len(x), "n_old": len(y), "n_common": len(common), "cov_new": cn, "cov_old": co,
                         "diff_pp": 100.0 * (cn - co), "max_abs_pp": 100.0 * float(np.max(np.abs(d))) if d.size
                         else NAN})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report


def _yn(v: bool | None) -> str:
    return "too few deployments" if v is None or (isinstance(v, float) and np.isnan(v)) else ("yes" if v else "no")


def _ratio_md(r: Any, ref_name: str, is_ref: bool) -> str:
    if is_ref:
        return "1 (itself)"
    s = e10._mean_ci(er.Interval(r.is_ratio, r.is_ratio_lo, r.is_ratio_hi, r.is_ratio_n), 1.0, 3)
    if not r.is_ratio_n:
        return f"— (no {ref_name} in this cell)" if s == "—" else s
    return s + f" ({r.is_ratio_n} pairs" + (f", {r.is_ratio_dropped} pair ratios non-positive or non-finite, not counted" if r.is_ratio_dropped
                                         else "") + ")"


def _stats_cells(r: Any) -> list[str]:
    n = f"{r.n}" + (f" ({r.n_nonfinite_cov} coverage value(s) missing, not counted)" if r.n_nonfinite_cov else "")
    ci = e10._ci(er.Interval(r.cov, r.cov_lo, r.cov_hi, r.n - r.n_nonfinite_cov))
    return [n, e10._pct(r.cov), ci, _yn(r.nominal), e10._pct(r.low_share), e10._g(r.width), e10._g(r.is_mean)]


STAT_HEAD = ["deployments", "mean coverage %", "t 95% interval", "nominal", "deployments with coverage < 85% %", "mean width", "mean interval score"]


def table_md(tab: pd.DataFrame) -> list[str]:
    """Markdown lines of the table per cell x variant."""
    head = ["hold-out", "variant", *STAT_HEAD, f"interval-score ratio ÷ M* of the cell (`{MSTAR}`; geometric mean [95% interval])"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join([":--", ":--"] + ["--:"] * (len(head) - 2)) + "|"]
    for r in tab.itertuples():
        lines.append("| " + " | ".join([r.cell, f"`{r.variant}`", *_stats_cells(r),
                                        _ratio_md(r, f"`{MSTAR}`", r.variant == MSTAR)]) + " |")
    return lines


def cross_pool_md(cp: pd.DataFrame) -> list[str]:
    """Markdown lines of the cross-pool table."""
    head = ["row", *STAT_HEAD, "interval-score ratio ÷ M* (administrative pool; geometric mean [95% interval], paired by deployment)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join([":--"] + ["--:"] * (len(head) - 1)) + "|"]
    for r in cp.itertuples():
        lines.append("| " + " | ".join([r.label, *_stats_cells(r), _ratio_md(r, "M*", r.label == CROSS_REF)]) + " |")
    return lines


def cross_platform_md(xp: pd.DataFrame) -> list[str]:
    """Markdown lines of the cross-platform table."""
    lines = [("| hold-out | variant | deployments (local / cloud / common) | "
             "local mean coverage % | cloud mean coverage % | difference "
             "(percentage points) | largest absolute difference of "
             "per-deployment coverage (percentage points) |"), "|:--|:--|--:|--:|--:|--:|--:|"]
    for r in xp.itertuples():
        lines.append(f"| {r.cell} | `{r.variant}` | {r.n_new} / {r.n_old} / {r.n_common} | {e10._pct(r.cov_new)} | "
                     f"{e10._pct(r.cov_old)} | {r.diff_pp:+.2f} | "
                     f"{'—' if not np.isfinite(r.max_abs_pp) else f'{r.max_abs_pp:.2f}'} |")
    return lines


def _counts_md(ld: Loaded, expected: Sequence[Expected]) -> list[str]:
    lines = ["| hold-out | expected blocks | expected deployments | deployments with deploy.csv |", "|:--|--:|--:|--:|"]
    for c in sorted(dict.fromkeys((e.split, e.dataset, e.scheme) for e in expected), key=_cell_order):
        mine = [e for e in expected if (e.split, e.dataset, e.scheme) == c]
        d = ld.deploy
        have = int(((d["split"] == c[0]) & (d["dataset"] == c[1]) & (d["scheme"] == c[2])).sum()) if len(d) else 0
        lines.append(f"| {cell_name(c)} | {len(mine)} | {sum(e.end - e.start for e in mine)} | {have} |")
    return lines


def _environment(dirs: dict[str, list[Path]]) -> list[str]:
    """Distinct platform, Python, torch and input sha256 values over the blocks' config.json."""
    seen: dict[str, set[str]] = {"platform": set(), "python": set(), "torch": set(), "input_sha256": set()}
    n_cfg = 0
    for ds in dirs.values():
        for d in ds:
            p = d / "config.json"
            if not p.exists():
                continue
            try:
                env = json.loads(p.read_text()).get("environment", {})
            except json.JSONDecodeError as exc:
                logger.warning("%s: %s", p, exc)
                continue
            n_cfg += 1
            for k in ("platform", "python", "torch"):
                seen[k].add(str(env.get(k)))
            for name, h in (env.get("input_sha256") or {}).items():
                for f, v in (h.items() if isinstance(h, dict) else [("", h)]):
                    seen["input_sha256"].add(f"{name}/{f}: {v}" if f else f"{name}: {v}")
    return [(f"Each block config.json ({n_cfg} files) records the environment: platform {sorted(seen['platform'])}; Python "
            f"{sorted(seen['python'])}; torch {sorted(seen['torch'])}; input data sha256 {sorted(seen['input_sha256'])}.")]


def _rel(p: Path) -> str:
    """p relative to the project root when it lies under it."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _under_evidence(out: Path) -> bool:
    try:
        out.resolve().relative_to((ROOT / "evidence").resolve())
    except ValueError:
        return False
    return True


def _write(out: Path, lines: list[str]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _cmd_report(args: argparse.Namespace) -> int:
    """The report subcommand."""
    t0 = time.perf_counter()
    roots = {s: (getattr(args, s) or [args.root / s]) for s in SPLITS}
    expected = expected_from_jobs()
    ld, dirs = load_all(roots)
    problems = completeness(ld, expected, dirs)
    out: Path = args.out
    stem = out.with_suffix("")
    if problems and args.allow_incomplete and _under_evidence(out):
        logger.error("incomplete input (%d problems): --allow-incomplete may not write under evidence/ (%s)",
                     len(problems), out)
        return 2
    title = "E17 supplementary run on the IGNNK predictor (local machine, 2023 data, nominal 90%)"
    first = f"# INCOMPLETE · {title}" if problems else f"# {title}"
    n_exp = sum(e.end - e.start for e in expected)
    header = [first, "", f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Command: `{' '.join(sys.argv)}`", "",
              ("Inputs: " + "; ".join(f"{s} {', '.join(map(str, roots[s]))}" for s in SPLITS)
               + f". Expected blocks and deployments from `cloud/make_jobs_e17_deep.make_jobs()` ({len(expected)} blocks, {n_exp} deployments); "
               f"variants and predictor from `cloud/check_chunk_e17deep.expected()` (predictor `{BASE}`, {len(VARIANTS)} variants)."), ""]
    if problems:
        header += [f"## Completeness: {len(problems)} problem(s)", "", *[f"- {p}" for p in problems], ""]
    else:
        header += [("## Completeness: complete (expected blocks and deployments all in their own blocks, no extra or repeated blocks or "
                    f"deployments; every block's failures.csv present and empty; all {len(VARIANTS)} variants present on every deployment, rows and "
                    f"targets equal to n_unobserved; predictor only `{BASE}`; fold_by of deploy.csv: sensor in frozen and admin, mask in fam)"), ""]
    if problems and not args.allow_incomplete:
        _write(out, header + ["**INCOMPLETE, no table produced** (add `--allow-incomplete` to produce the tables from what exists; such output may not be written under evidence/).", "",
                              *_counts_md(ld, expected)])
        logger.error("%d problems; report %s (no tables)", len(problems), out)
        return 1
    pdm = per_deploy(ld.targets)
    tab = cell_table(pdm) if len(pdm) else pd.DataFrame()
    body = ["## Convention", "",
            "- The results of the other variants on these deployments had been seen before; this item completes the set and is not a confirmation.",
            "- The data are from 2023; the platform is the local machine (macOS arm64); environment at the end of this section.",
            ("- Deployment-level coverage = share of all valid (time, target) pairs of a "
             "deployment that are covered (`e11_dev.per_deploy_metrics`); mean coverage "
             "is the mean of the deployment-level coverages, the interval is the t 95% "
             "interval across deployments (`uk_e7_report.t_interval`); nominal = mean ≥ "
             "89% and interval upper end ≥ 90% (`e11_dev._nominal`); 'coverage < 85%' "
             "follows `e11_dev.LOW_DEPLOY`; width and interval score are means of the "
             "deployment-level values."),
            ("- Interval-score ratio: this variant ÷ the cell's M* on the same deployment, t 95% interval on the log scale, exponentiated (`e13_deep_report.geo_ratio`). The cell's M*: the frozen "
             f"cells and the geometric-pool leave-one-city-out use the `{MSTAR}` of the same cell, the administrative-pool leave-one-city-out uses the `{MSTAR}` of the administrative pool."),
            ("- Hold-out names: geometric pool = admin (the leave-one-city-out "
            "deployments of E13-C, geometric pseudo-deployment pool); "
            "administrative pool = fam (the same 40 deployments, "
            "pseudo-deployments built from the other administrative units, GBM "
            "folds split by mask)."),
            *[f"- {x}" for x in _environment(dirs)], "",
            "## Expected and present deployments per cell", "", *_counts_md(ld, expected), "",
            "## Table 1: each cell × variant", "", *(table_md(tab) if len(tab) else ["no result"]), ""]
    premise = pool_premise(pdm) if len(pdm) else ["no deployments"]
    body += ["## Table 2: leave-one-city-out, geometric and administrative pools deployment by deployment", "",
             (f"Premise: the runs of both pools train the same IGNNK model, so `{SCP}` must have identical per-deployment "
              "coverage, width, interval score and number of targets in admin and fam (bitwise comparison).")]
    if premise:
        body += ["", f"**The premise fails, no table produced**: {len(premise)} difference(s).", "", *[f"- {p}" for p in premise], ""]
        cp = pd.DataFrame()
    else:
        n_common = int(((pdm["split"] == "admin") & (pdm["variant"] == SCP)).sum())
        cp = cross_pool(pdm)
        body += [f"Check result: {n_common} deployments bitwise identical. The SCP-b row is taken from admin (identical to fam's).", "",
                 *cross_pool_md(cp), ""]
    body += ["## Table 3: cross-platform comparison with the E13-C cloud results (magnitudes only)", "",
             (f"Six shared variants, mean coverage of this local run − mean coverage of `{_rel(args.e13_root)}`; IGNNK training cannot be reproduced "
              "bitwise across platforms, so only the magnitude counts. Per-deployment differences are computed over the deployments both sides share."), ""]
    old_dirs = [args.e13_root / s for s in XP_SPLITS]
    if not any(d.is_dir() for d in old_dirs):
        body += ["No comparable outputs.", ""]
        xp = pd.DataFrame()
    else:
        old_ld, old_found = load_all({s: [args.e13_root / s] for s in XP_SPLITS})
        old = per_deploy(old_ld.targets, E13_SHARED, XP_SPLITS)
        xp = cross_platform(pdm, old)
        if old_ld.problems:
            body += [f"Problems reading the cloud outputs ({len(old_ld.problems)}):", "",
                     *[f"- {p}" for p in old_ld.problems], ""]
        body += [*(cross_platform_md(xp) if len(xp) else ["No comparable outputs."]), "",
                 "On the cloud side, " + _environment(old_found)[0].replace("Each block", "each block"), ""]
    _write(out, header + body)
    if len(tab):
        tab.to_csv(stem.with_suffix(".csv"), index=False)
    dep_cols = ["split", "dataset", "scheme", "deploy", "base", "variant", "cov", "width", "is", "n"]
    pdm.reindex(columns=dep_cols).to_csv(Path(f"{stem}_deploys.csv"), index=False)
    logger.info("report %s (%d problems, %d deployments, %.1f s)", out, len(problems), len(ld.deploy),
                time.perf_counter() - t0)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0 when complete (or --allow-incomplete outside evidence/), 1 when something is missing, 2 when
        --allow-incomplete is asked to write an incomplete report under evidence/.
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="tables per cell x variant, cross-pool and cross-platform")
    r.add_argument("--root", type=Path, default=ROOT / "runs" / "e17_deep_local",
                   help="directory holding frozen/, admin/, fam/")
    for s in SPLITS:
        r.add_argument(f"--{s}", type=Path, nargs="+", default=None, help=f"{s} blocks or their parent (overrides --root)")
    r.add_argument("--e13-root", type=Path, default=ROOT / "runs" / "e13_deep",
                   help="E13-C cloud outputs (frozen/, admin/) for the cross-platform table")
    r.add_argument("--out", type=Path, required=True, help="markdown report (.csv files beside it)")
    r.add_argument("--allow-incomplete", action="store_true",
                   help="write the tables over what is present (refused under evidence/)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return _cmd_report(args)


if __name__ == "__main__":
    sys.exit(main())
