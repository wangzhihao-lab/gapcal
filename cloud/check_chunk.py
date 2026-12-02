"""Check that one chunk of a cloud run is complete; exit 1 with one reason per line on standard error otherwise.

The drivers log a failed deployment (or method group) and still exit 0, so cloud/make_jobs.py appends this check to
every job: the job then fails when the chunk is incomplete, and the pool reruns it with ``--resume``.

Kinds (``--kind``):
* ``e11`` (default; the check of the E11 runs, unchanged): deploy.csv holds every deployment of the chunk,
  targets.csv exists, failures.csv is empty or missing. Standard library only.
* ``ours`` (code/e12_ours.py run): deploy.csv holds exactly the (dataset, scheme, deployment) set of the chunk, no
  duplicates; failures.csv empty or missing; targets.csv has, for every deployment and base (e11_dev.BASES), exactly
  the E11 variants (e11_dev.VARIANTS, 14) plus, unless ``--no-ablation``, the new variants of the driver
  (e12_ours.OUTPUT_VARIANTS). Both lists are read from the drivers at run time, so the check follows the driver's
  constants; a missing variant or any other variant is a problem.
* ``cheap`` (code/e12_opponents.py cheap = code/uk_e7.py): deploy.csv exactly the chunk's set, no duplicates;
  metrics.csv non-empty and, for every deployment i, every (predictor, method, score) of
  uk_e7.expected_methods(i < --variants-upto) (default uk_e7.PLAN_VARIANTS, the default of uk_e7.py); e12_splits.json
  exists; failures.csv: a row whose deployment is not in deploy.csv is a problem. uk_e7.py writes failures.csv only
  when the run had a failure and does not drop it on --resume (code/uk_e7.py:734-735, 954), so a row of a
  deployment that is in deploy.csv is left from an earlier attempt that a resumed run completed; it is reported on
  standard error as a note and does not fail the check.
* ``heavy`` (code/e12_opponents.py heavy = code/uk_e7_heavy.py): deploy.csv exactly the chunk's set, no duplicates;
  metrics.csv non-empty with, for every deployment, every method of the groups of ``--method-set`` (default the four
  groups opened on all datasets), from uk_e7_heavy.GROUP_METHODS and CONDCONF_VARIANTS with the predictor and score
  of HEAVY_GROUP_KEYS; e12_splits.json exists; failures.csv with any row is a problem (uk_e7_heavy.py records a
  failed group of a deployment that is still written to deploy.csv, and a resumed run keeps those rows).
* ``sens`` (code/e14_sens.py run = code/e12_ours.py run with fewer Gamma masks / calibration times): the checks of
  ``ours`` with the ablation, plus e14_sens.json exists, names the setting of ``--gamma-frac`` / ``--cal-frac``
  (default 1) and ``--cal-take`` (default ``latest``; a file without cal_take, written before the option existed,
  counts as ``latest``) and has an entry for every deployment of the chunk in deploy.csv, with n_cal_used =
  ceil(G n_cal_drawn) (e14_sens.n_keep) equal to deploy.csv n_cal, and n_gamma_used <= n_gamma_stored (equal iff
  F = 1).
* ``deep`` (code/e13_deep.py run, the IGNNK base): deploy.csv exactly the chunk's set, no duplicates; targets.csv
  has, for every deployment, base e13_deep.BASE ("ignnk") with exactly the variants e13_deep.VARIANTS (six), and no
  other base or variant; failures.csv with any row is a problem (e13_deep.py drops the rows of deployments it later
  completes, code/e13_deep.py:928); config.json exists, and every config.json / config.resume_*.json records the
  sha256 of the external IGNNK file equal to the pinned value (e13c.external) and one torch thread; a threadpoolctl
  pool not at 1 thread is a note on standard error and does not fail the check. BASE and VARIANTS are read from code/e13_deep.py with ast (no import: the check needs neither torch
  nor the IGNNK file).
* ``e15`` (code/e15_loo_scale.py run, the leave-one-out location scales): deploy.csv exactly the chunk's set, no
  duplicates; targets.csv has, for every deployment, both bases (e11_dev.BASES) with exactly the variants
  e15_loo_scale.OUTPUT_VARIANTS (five), and no other base or variant (read from the drivers at run time);
  failures.csv with any row is a problem (the driver drops the rows of deployments it later completes, as e12_ours).
* ``e17`` (code/e17_dev.py run, the E17 development floors): deploy.csv exactly the chunk's set, no duplicates;
  targets.csv has, for every deployment, both bases with exactly the variants e17_dev.OUTPUT_VARIANTS (twenty),
  and no other base or variant; failures.csv with any row is a problem; deploy.csv: for every deployment and base the
  floors h_floor_fXX are finite, positive and non-decreasing in phi, and h_floor_f01 equals h_floor_raw (the floor of
  e12_ours.fit_scale). O family (target-side floors, e17_dev.O_PHIS), a hard check: for every deployment, base,
  calibration and target, gam_t_<cal>_oXX has mean width >= and coverage >= those of gam_t_<cal>_f01 (as written; the
  driver already checks the half-widths pointwise, and a pointwise larger half-width cannot give a smaller mean or a
  lower coverage). S family monotonicity (``--monotone``): for every deployment, base, calibration (global, match)
  and target, the mean width of gam_t_<cal>_fXX should not decrease as phi grows. This is NOT implied by the
  construction (raising the floor of the unit scales lowers the conformal quantile q, so a target whose own scale is
  above the floor gets a narrower interval), so by default (``--monotone note``) the count of decreases is a note on
  standard error; ``--monotone strict`` makes any decrease a problem, ``--monotone off`` skips it.

The method and variant lists are imported from the drivers in code/ (numpy, pandas, scikit-learn needed) for the
kinds ours, cheap, heavy, sens, e15 and e17 only.

Run (from the project root):
    .venv/bin/python -I cloud/check_chunk.py \
    --out-dir runs/e11_dev/aqi36_cluster_0_15 --dataset aqi36 --scheme cluster --deploy-start 0 --deploy-end 15
    (E12: --kind heavy --out-dir runs/e12_heavy/aqi36_cluster_30_31 --dataset aqi36 --scheme cluster
    --deploy-start 30 --deploy-end 31 --method-set snap condconf jx jx_dist sw_pool fx;
    E14: --kind sens --gamma-frac 0.25 --cal-frac 1 --out-dir runs/e14_sens/f025g100/aqi36_cluster_30_36 ...
    (uniform calibration times: --kind sens --gamma-frac 1 --cal-frac 0.25 --cal-take uniform ...);
    E13-C: --kind deep --out-dir runs/e13_deep/frozen/aqi36_cluster_30_31 --dataset aqi36 --scheme cluster
    --deploy-start 30 --deploy-end 31;
    E15: --kind e15 --out-dir runs/e15_loo/aqi36_cluster_30_31 --dataset aqi36 --scheme cluster
    --deploy-start 30 --deploy-end 31;
    E17: --kind e17 --out-dir runs/e17_dev/synth/aqi36_cluster_30_31 --dataset aqi36 --scheme cluster
    --deploy-start 30 --deploy-end 31)
"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib
import itertools
import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

logger = logging.getLogger(__name__)

__all__ = ["HEAVY_GROUP_KEYS", "KINDS", "check_chunk", "check_deep", "check_e12", "e17_floor_problems", "e17_monotone",
           "e17_o_problems", "expected_cheap", "expected_deep", "expected_e15", "expected_e17", "expected_e17_o",
           "expected_heavy", "expected_ours", "main"]

KINDS = ("e11", "ours", "cheap", "heavy", "sens", "deep", "e15", "e17")
MONOTONE_MODES = ("note", "strict", "off")
CODE_DIR = Path(__file__).resolve().parents[1] / "code"
HEAVY_DEFAULT_SET = ("snap", "condconf", "jx", "jx_dist")  # code/e12_opponents.py OPEN_ALL
# (predictor, score) of the rows of every heavy group; uk_e7_heavy has no constant for them, so they are read from
# the MethodResult calls in code/uk_e7_heavy.py: snap :863 ("gp", "abs"), sw_pool :885 ("gp", "abs"), condconf :913
# (CONDCONF_VARIANTS, :144), jx :950 and :967-969 ("lr", "abs"), jx_dist :950/:976 ("lr", "abs"), fx :1069
# ("lr", "abs"). None = the (predictor, score) pairs of CONDCONF_VARIANTS.
HEAVY_GROUP_KEYS: dict[str, tuple[str, str] | None] = {
    "snap": ("gp", "abs"), "sw_pool": ("gp", "abs"), "condconf": None, "jx": ("lr", "abs"),
    "jx_dist": ("lr", "abs"), "fx": ("lr", "abs"),
}
MAX_LIST = 10  # items listed per reason
Key = tuple[str, str, int]


def _rows(path: Path) -> list[dict[str, str]]:
    """Rows of a CSV file (empty list when the file is missing)."""
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _short(items: Sequence[object]) -> str:
    """The first MAX_LIST items, and how many more."""
    head = ", ".join(str(x) for x in items[:MAX_LIST])
    return head + (f" ... (+{len(items) - MAX_LIST})" if len(items) > MAX_LIST else "")


def _one_line(text: str) -> str:
    """Text on one line, at most 200 characters."""
    return " ".join(text.split())[:200]


def _driver(name: str) -> ModuleType:
    """Import a module of code/ (the experiment drivers)."""
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    return importlib.import_module(name)


def check_chunk(out_dir: Path, dataset: str, scheme: str, start: int, end: int) -> list[str]:
    """Problems of one E11 chunk directory (kind e11).

    Args:
        out_dir: Output directory of code/e11_dev.py run.
        dataset: Dataset of the chunk.
        scheme: Hold-out scheme of the chunk.
        start: First deployment.
        end: One past the last deployment.

    Returns:
        Human-readable problems; empty when the chunk is complete.
    """
    problems: list[str] = []
    if not (out_dir / "deploy.csv").exists():
        return [f"{out_dir}/deploy.csv missing"]
    if not (out_dir / "targets.csv").exists():
        problems.append(f"{out_dir}/targets.csv missing")
    done = {int(r["deploy"]) for r in _rows(out_dir / "deploy.csv")
            if r.get("dataset") == dataset and r.get("scheme") == scheme}
    missing = sorted(set(range(start, end)) - done)
    if missing:
        problems.append(f"deployments missing from deploy.csv: {missing}")
    failures = _rows(out_dir / "failures.csv")
    if failures:
        problems.append(f"failures.csv has {len(failures)} rows: "
                        + "; ".join(f"{r.get('deploy')} {r.get('error', '')[:200]}" for r in failures[:3]))
    return problems


# ----------------------------------------------------------------------------- expected methods and variants


def expected_ours(no_ablation: bool) -> tuple[tuple[str, ...], frozenset[str], frozenset[str]]:
    """Bases, required variants and allowed variants of code/e12_ours.py run.

    The variants are read from the drivers at run time: e11_dev.VARIANTS, plus e12_ours.OUTPUT_VARIANTS unless
    no_ablation. Required and allowed are the same set (exactly these variants).

    Args:
        no_ablation: Whether the run had --no-ablation (only the E11 variants).

    Returns:
        (bases, required variants, allowed variants).
    """
    e11, e12 = _driver("e11_dev"), _driver("e12_ours")
    required = frozenset(e11.VARIANTS) if no_ablation else frozenset(e11.VARIANTS) | frozenset(e12.OUTPUT_VARIANTS)
    return tuple(e11.BASES), required, required


def expected_e15() -> tuple[tuple[str, ...], frozenset[str]]:
    """Bases and variants of code/e15_loo_scale.py run (e11_dev.BASES, e15_loo_scale.OUTPUT_VARIANTS)."""
    return tuple(_driver("e11_dev").BASES), frozenset(_driver("e15_loo_scale").OUTPUT_VARIANTS)


def expected_e17() -> tuple[tuple[str, ...], frozenset[str], tuple[float, ...]]:
    """Bases, variants and floor quantiles of code/e17_dev.py run (e11_dev.BASES, e17_dev.OUTPUT_VARIANTS, PHIS)."""
    e17 = _driver("e17_dev")
    return tuple(_driver("e11_dev").BASES), frozenset(e17.OUTPUT_VARIANTS), tuple(e17.PHIS)


def expected_e17_o() -> tuple[float, ...]:
    """Target-side floor quantiles of code/e17_dev.py run (e17_dev.O_PHIS)."""
    return tuple(_driver("e17_dev").O_PHIS)


def e17_o_problems(out_dir: Path, done: set[Key], bases: Sequence[str], o_phis: Sequence[float]) -> list[str]:
    """O rows narrower or less covering than the f01 row of the same (deployment, base, calibration, target).

    A missing pair (variant absent) is reported by _target_problems; NaN on both sides (no valid test pair) passes.
    """
    vals: dict[tuple[int, str, str, str, str], tuple[float, float]] = {}
    names = {f"gam_t_{cal}_{fam}{_tag(p)}": (cal, f"{fam}{_tag(p)}")
             for cal in ("global", "match") for fam, ps in (("f", (0.01,)), ("o", o_phis)) for p in ps}
    for r in _rows(out_dir / "targets.csv"):
        try:
            key = (r["dataset"], r["scheme"], int(r["deploy"]))
        except (KeyError, ValueError, TypeError):
            continue
        if key in done and r.get("variant") in names and r.get("base") in bases:
            cal, tag = names[r["variant"]]
            try:
                vals[(key[2], r["base"], cal, r.get("sensor", ""), tag)] = (float(r["width"]), float(r["cov"]))
            except (KeyError, ValueError):
                vals[(key[2], r["base"], cal, r.get("sensor", ""), tag)] = (float("nan"), float("nan"))
    bad: list[str] = []
    n_cmp = 0
    for (dep, base, cal, sensor, tag), (w_o, c_o) in sorted(vals.items()):
        if tag.startswith("f"):
            continue
        ref = vals.get((dep, base, cal, sensor, "f01"))
        if ref is None:
            continue
        n_cmp += 1
        for what, a, b in (("width", w_o, ref[0]), ("cov", c_o, ref[1])):
            if math.isnan(a) and math.isnan(b):
                continue
            if math.isnan(a) or math.isnan(b) or a < b:
                bad.append(f"{dep} {base} {cal} {sensor} {tag} {what} {a:.6g} < f01 {b:.6g}")
    return [f"O rows below f01 ({len(bad)} of {n_cmp} pairs x 2): {_short(bad)}"] if bad else []


def _tag(phi: float) -> str:
    return _driver("e17_dev").phi_tag(phi)


def e17_floor_problems(out_dir: Path, done: set[Key], bases: Sequence[str], phis: Sequence[float]) -> list[str]:
    """deploy.csv floors: finite, positive, non-decreasing in phi; h_floor_f01 == h_floor_raw (as written)."""
    bad: list[str] = []
    for r in _rows(out_dir / "deploy.csv"):
        try:
            key = (r["dataset"], r["scheme"], int(r["deploy"]))
        except (KeyError, ValueError, TypeError):
            continue
        if key not in done:
            continue
        for base in bases:
            cols = [f"h_floor_f{_tag(p)}_{base}" for p in phis]
            try:
                vals = [float(r[c]) for c in cols]
            except (KeyError, ValueError, TypeError):
                bad.append(f"{key[2]} {base}: floors missing or not numbers")
                continue
            if not all(v > 0 and v < float("inf") for v in vals) or any(b < a for a, b in itertools.pairwise(vals)):
                bad.append(f"{key[2]} {base}: floors {vals} not finite, positive and non-decreasing")
            if r.get(cols[0]) != r.get(f"h_floor_raw_{base}"):
                bad.append(f"{key[2]} {base}: {cols[0]} {r.get(cols[0])} != h_floor_raw {r.get(f'h_floor_raw_{base}')}")
    return [f"deploy.csv floors: {_short(bad)}"] if bad else []


def e17_monotone(out_dir: Path, done: set[Key], bases: Sequence[str], phis: Sequence[float]
                 ) -> tuple[int, int, list[str]]:
    """Mean widths of gam_t_<cal>_fXX per (deployment, base, calibration, target) that decrease as phi grows.

    Returns:
        (decreasing steps, steps compared, up to MAX_LIST examples "deploy base cal sensor fXX->fYY a->b").
    """
    width: dict[tuple[int, str, str, str, str], float] = {}
    names = {f"gam_t_{cal}_f{_tag(p)}": (cal, _tag(p)) for p in phis for cal in ("global", "match")}
    for r in _rows(out_dir / "targets.csv"):
        try:
            key = (r["dataset"], r["scheme"], int(r["deploy"]))
        except (KeyError, ValueError, TypeError):
            continue
        if key in done and r.get("variant") in names and r.get("base") in bases:
            cal, xx = names[r["variant"]]
            try:
                width[(key[2], r["base"], cal, r.get("sensor", ""), xx)] = float(r["width"])
            except (KeyError, ValueError):
                continue
    tags = [_tag(p) for p in phis]
    n_dec = n_cmp = 0
    examples: list[str] = []
    for dep, base, cal, sensor in sorted({k[:4] for k in width}):
        for a, b in itertools.pairwise(tags):
            wa, wb = width.get((dep, base, cal, sensor, a)), width.get((dep, base, cal, sensor, b))
            if wa is None or wb is None or math.isnan(wa) or math.isnan(wb):
                continue
            n_cmp += 1
            if wb < wa:
                n_dec += 1
                if len(examples) < MAX_LIST:
                    examples.append(f"{dep} {base} {cal} {sensor} f{a}->f{b} {wa:.4g}->{wb:.4g}")
    return n_dec, n_cmp, examples


def expected_cheap(with_variants: bool) -> frozenset[tuple[str, str, str]]:
    """(predictor, method, score) of one deployment of code/uk_e7.py (uk_e7.expected_methods)."""
    return frozenset(_driver("uk_e7").expected_methods(with_variants))


def expected_heavy(method_set: Sequence[str]) -> frozenset[tuple[str, str, str]]:
    """(predictor, method, score) of one deployment of code/uk_e7_heavy.py with the given method groups.

    Args:
        method_set: Method groups (uk_e7_heavy.GROUPS).

    Returns:
        The keys.

    Raises:
        ValueError: For an unknown group.
    """
    heavy = _driver("uk_e7_heavy")
    out: set[tuple[str, str, str]] = set()
    for g in method_set:
        if g not in heavy.GROUP_METHODS or g not in HEAVY_GROUP_KEYS:
            raise ValueError(f"unknown heavy method group {g}")
        ps = HEAVY_GROUP_KEYS[g]
        pairs = list(heavy.CONDCONF_VARIANTS) if ps is None else [ps]
        out |= {(p, m, s) for m in heavy.GROUP_METHODS[g] for p, s in pairs}
    return frozenset(out)


# ----------------------------------------------------------------------------- E12 checks


def _deploy_problems(out_dir: Path, want: set[Key]) -> tuple[list[str], set[Key]]:
    """deploy.csv must hold exactly the keys in want, each once.

    Returns:
        (problems, keys found in deploy.csv).
    """
    path = out_dir / "deploy.csv"
    if not path.exists():
        return [f"{path} missing"], set()
    keys: list[Key] = []
    bad_rows = 0
    for r in _rows(path):
        try:
            keys.append((r["dataset"], r["scheme"], int(r["deploy"])))
        except (KeyError, ValueError, TypeError):
            bad_rows += 1
    problems: list[str] = []
    if bad_rows:
        problems.append(f"deploy.csv has {bad_rows} rows without dataset, scheme and an integer deploy")
    dup = sorted(k for k, n in Counter(keys).items() if n > 1)
    if dup:
        problems.append(f"deploy.csv has duplicate deployments: {_short(dup)}")
    found = set(keys)
    missing = sorted(want - found)
    if missing:
        problems.append(f"deployments missing from deploy.csv: {_short([k[2] for k in missing])}")
    extra = sorted(found - want)
    if extra:
        problems.append(f"deploy.csv has deployments outside the chunk: {_short(extra)}")
    return problems, found


def _method_problems(out_dir: Path, want: set[Key], expected_of: dict[int, frozenset[tuple[str, str, str]]]
                     ) -> list[str]:
    """metrics.csv must be non-empty and hold every expected (predictor, method, score) of every deployment.

    want: the chunk's deployments that are in deploy.csv (the others are already reported as missing).
    """
    path = out_dir / "metrics.csv"
    rows = _rows(path)
    if not rows:
        return [f"{path} missing or empty"]
    have: dict[int, set[tuple[str, str, str]]] = {}
    for r in rows:
        try:
            key = (r["dataset"], r["scheme"], int(r["deploy"]))
        except (KeyError, ValueError, TypeError):
            continue
        if key in want:
            have.setdefault(key[2], set()).add((r.get("predictor", ""), r.get("method", ""), r.get("score", "")))
    problems = []
    for dep in sorted(k[2] for k in want):
        miss = sorted(expected_of[dep] - have.get(dep, set()))
        if miss:
            problems.append(f"metrics.csv deployment {dep} lacks {len(miss)} methods: "
                            + _short(["/".join(m) for m in miss]))
    return problems


def _variant_problems(out_dir: Path, want: set[Key], no_ablation: bool) -> list[str]:
    """targets.csv must hold the required variants of every deployment (of want: those in deploy.csv) and base, and
    no unknown variant."""
    bases, required, allowed = expected_ours(no_ablation)
    return _target_problems(out_dir, want, bases, required, allowed,
                            "--no-ablation" if no_ablation else "ablation", check_bases=False)


def _target_problems(out_dir: Path, want: set[Key], bases: Sequence[str], required: frozenset[str],
                     allowed: frozenset[str], label: str, *, check_bases: bool) -> list[str]:
    """targets.csv must hold the required variants of every deployment of want and every base, no variant outside
    allowed and, with check_bases, no base outside bases (rows of the chunk's deployments only)."""
    path = out_dir / "targets.csv"
    rows = _rows(path)
    if not rows:
        return [f"{path} missing or empty"]
    have: dict[tuple[int, str], set[str]] = {}
    seen: set[str] = set()
    seen_bases: set[str] = set()
    for r in rows:
        try:
            key = (r["dataset"], r["scheme"], int(r["deploy"]))
        except (KeyError, ValueError, TypeError):
            continue
        if key in want:
            have.setdefault((key[2], r.get("base", "")), set()).add(r.get("variant", ""))
            seen.add(r.get("variant", ""))
            seen_bases.add(r.get("base", ""))
    problems = []
    for _ds, _sch, dep in sorted(want):
        for base in bases:
            miss = sorted(required - have.get((dep, base), set()))
            if miss:
                problems.append(f"targets.csv deployment {dep} base {base} lacks {len(miss)} of "
                                f"{len(required)} variants: {_short(miss)}")
    unknown = sorted(seen - allowed)
    if unknown:
        problems.append(f"targets.csv has unexpected variants ({label}): {_short(unknown)}")
    other_bases = sorted(seen_bases - set(bases))
    if check_bases and other_bases:
        problems.append(f"targets.csv has unexpected bases ({label}): {_short(other_bases)}")
    return problems


# ----------------------------------------------------------------------------- E13-C (IGNNK base)


def expected_deep(source: Path | None = None) -> tuple[str, tuple[str, ...]]:
    """BASE and VARIANTS of code/e13_deep.py, read from its source with ast (no import, so no torch).

    Args:
        source: The driver's source file (default code/e13_deep.py).

    Returns:
        (base name, variants).

    Raises:
        ValueError: If either constant is missing or is not a literal of the expected type.
    """
    path = CODE_DIR / "e13_deep.py" if source is None else source
    found: dict[str, object] = {}
    for node in ast.parse(path.read_text(), filename=str(path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("BASE", "VARIANTS"):
                try:
                    found[name] = ast.literal_eval(node.value)
                except ValueError as exc:
                    raise ValueError(f"{path}: {name} is not a literal") from exc
    base, variants = found.get("BASE"), found.get("VARIANTS")
    if not isinstance(base, str) or not isinstance(variants, tuple) or not all(isinstance(v, str) for v in variants):
        raise ValueError(f"{path}: BASE (str) and VARIANTS (tuple of str) not found")
    return base, variants


def _deep_config_problems(out_dir: Path) -> tuple[list[str], list[str]]:
    """config.json must exist; every config*.json must record the pinned IGNNK file and one torch thread.

    Returns:
        (problems, notes). A thread pool of threadpoolctl not reported at 1 is a note only: the pools are listed as
        threadpoolctl sees them on the platform, and a pool it cannot limit must not fail a finished chunk.
    """
    if not (out_dir / "config.json").exists():
        return [f"{out_dir}/config.json missing"], []
    problems: list[str] = []
    notes: list[str] = []
    for path in sorted(out_dir.glob("config*.json")):
        try:
            cfg = json.loads(path.read_text())
            ext = cfg["e13c"]["external"]
            env = cfg["environment"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"{path.name} unreadable or without e13c.external / environment: {_one_line(repr(exc))}")
            continue
        if not ext.get("sha256") or ext.get("sha256") != ext.get("sha256_pinned"):
            problems.append(f"{path.name}: IGNNK file sha256 {ext.get('sha256')} != pinned {ext.get('sha256_pinned')}")
        if env.get("torch_threads") != 1:
            problems.append(f"{path.name}: torch threads {env.get('torch_threads')}, expected 1")
        pools = [p.strip() for p in str(env.get("thread_pools", "")).split(",") if p.strip()]
        many = [p for p in pools if not p.endswith(":1")]
        if many:
            notes.append(f"{path.name}: thread pools not limited to 1: {_short(many)}")
    return problems, notes


def check_deep(out_dir: Path, dataset: str, scheme: str, start: int, end: int,
               source: Path | None = None) -> tuple[list[str], list[str]]:
    """Problems of one E13-C chunk directory (kind deep).

    Args:
        out_dir: Output directory of code/e13_deep.py run.
        dataset: Dataset of the chunk.
        scheme: Hold-out scheme of the chunk.
        start: First deployment.
        end: One past the last deployment.
        source: The driver's source file (default code/e13_deep.py; tests).

    Returns:
        (problems, notes): problems fail the check; notes (a thread pool not at 1) are reported but do not.
    """
    want = {(dataset, scheme, i) for i in range(start, end)}
    problems, found = _deploy_problems(out_dir, want)
    base, variants = expected_deep(source)
    required = frozenset(variants)
    problems += _target_problems(out_dir, want & found, (base,), required, required, f"base {base}",
                                 check_bases=True)
    failures = _rows(out_dir / "failures.csv")
    if failures:
        problems.append(f"failures.csv has {len(failures)} rows: " + "; ".join(
            _one_line(f"{r.get('deploy')} {r.get('error', '')}") for r in failures[:3]))
    cfg_problems, notes = _deep_config_problems(out_dir)
    return problems + cfg_problems, notes


def _sens_problems(out_dir: Path, done: set[Key], gamma_frac: float, cal_frac: float,
                   cal_take: str = "latest") -> list[str]:
    """e14_sens.json must name the setting and hold consistent counts for every deployment in done."""
    path = out_dir / "e14_sens.json"
    if not path.exists():
        return [f"{path} missing"]
    try:
        info = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return [f"{path} unreadable: {exc}"]
    problems: list[str] = []
    if info.get("gamma_frac") != gamma_frac or info.get("cal_frac") != cal_frac:
        problems.append(f"e14_sens.json has F = {info.get('gamma_frac')}, G = {info.get('cal_frac')}; "
                        f"expected {gamma_frac}, {cal_frac}")
    if info.get("cal_take", "latest") != cal_take:
        problems.append(f"e14_sens.json has cal_take {info.get('cal_take', 'latest')!r}; expected {cal_take!r}")
    n_keep = _driver("e14_sens").n_keep
    n_cal = {(r["dataset"], r["scheme"], int(r["deploy"])): r.get("n_cal") for r in _rows(out_dir / "deploy.csv")
             if r.get("deploy", "").lstrip("-").isdigit()}
    deps = info.get("deployments", {})
    bad: list[str] = []
    for ds, sch, i in sorted(done):
        e = deps.get(f"{ds}|{sch}|{i}")
        if e is None:
            bad.append(f"{i}: no entry")
            continue
        if e["n_cal_used"] != n_keep(cal_frac, e["n_cal_drawn"]) or str(e["n_cal_used"]) != str(n_cal.get((ds, sch, i))):
            bad.append(f"{i}: calibration times {e['n_cal_used']} of {e['n_cal_drawn']}, deploy.csv "
                       f"{n_cal.get((ds, sch, i))}")
        if not (e["n_gamma_used"] <= e["n_gamma_stored"] and (e["n_gamma_used"] == e["n_gamma_stored"])
                == (gamma_frac == 1.0)):
            bad.append(f"{i}: masks {e['n_gamma_used']} of {e['n_gamma_stored']}")
    if bad:
        problems.append(f"e14_sens.json: {_short(bad)}")
    return problems


def check_e12(kind: str, out_dir: Path, dataset: str, scheme: str, start: int, end: int, *,
              no_ablation: bool = False, method_set: Sequence[str] | None = None,
              variants_upto: int | None = None, gamma_frac: float = 1.0,
              cal_frac: float = 1.0, cal_take: str = "latest", monotone: str = "note"
              ) -> tuple[list[str], list[str]]:
    """Problems of one E12 chunk directory (kinds ours, cheap, heavy, sens, e15, e17; deep goes to check_deep).

    Args:
        kind: "ours", "cheap", "heavy", "sens", "e15" or "e17".
        out_dir: Output directory of the driver.
        dataset: Dataset of the chunk.
        scheme: Hold-out scheme of the chunk.
        start: First deployment.
        end: One past the last deployment.
        no_ablation: ours: the run had --no-ablation.
        method_set: heavy: the method groups of the run (default HEAVY_DEFAULT_SET).
        variants_upto: cheap: the run's --variants-upto (default uk_e7.PLAN_VARIANTS).
        gamma_frac: sens: the run's --gamma-frac.
        cal_frac: sens: the run's --cal-frac.
        cal_take: sens: the run's --cal-take.
        monotone: e17: "note" (decreasing widths reported as a note), "strict" (a problem) or "off".

    Returns:
        (problems, notes): problems fail the check; notes are reported but do not.

    Raises:
        ValueError: For an unknown kind or heavy method group.
    """
    if kind not in KINDS[1:]:
        raise ValueError(f"unknown kind {kind}")
    if kind == "deep":
        return check_deep(out_dir, dataset, scheme, start, end)
    want = {(dataset, scheme, i) for i in range(start, end)}
    problems, found = _deploy_problems(out_dir, want)
    done = want & found
    notes: list[str] = []
    if kind == "ours":
        problems += _variant_problems(out_dir, done, no_ablation)
    elif kind == "sens":
        problems += _variant_problems(out_dir, done, False)
        problems += _sens_problems(out_dir, done, gamma_frac, cal_frac, cal_take)
    elif kind == "e15":
        bases, variants = expected_e15()
        problems += _target_problems(out_dir, done, bases, variants, variants, "e15", check_bases=True)
    elif kind == "e17":
        if monotone not in MONOTONE_MODES:
            raise ValueError(f"unknown monotone mode {monotone}")
        bases, variants, phis = expected_e17()
        problems += _target_problems(out_dir, done, bases, variants, variants, "e17", check_bases=True)
        problems += e17_floor_problems(out_dir, done, bases, phis)
        problems += e17_o_problems(out_dir, done, bases, expected_e17_o())
        if monotone != "off":
            n_dec, n_cmp, ex = e17_monotone(out_dir, done, bases, phis)
            msg = (f"widths decreasing as phi grows: {n_dec} of {n_cmp} steps (deployment, base, calibration, "
                   f"target, consecutive phi)" + (f": {_short(ex)}" if ex else ""))
            if n_dec and monotone == "strict":
                problems.append(msg)
            else:
                notes.append(msg)
    else:
        if kind == "cheap":
            upto = _driver("uk_e7").PLAN_VARIANTS if variants_upto is None else variants_upto
            expected_of = {i: expected_cheap(i < upto) for i in range(start, end)}
        else:
            keys = expected_heavy(HEAVY_DEFAULT_SET if method_set is None else method_set)
            expected_of = dict.fromkeys(range(start, end), keys)
        problems += _method_problems(out_dir, done, expected_of)
        if not (out_dir / "e12_splits.json").exists():
            problems.append(f"{out_dir}/e12_splits.json missing")
    failures = _rows(out_dir / "failures.csv")
    open_rows, stale = failures, []
    if kind == "cheap":
        open_rows, stale = [], []
        for r in failures:
            try:
                k = (r["dataset"], r["scheme"], int(r["deploy"]))
            except (KeyError, ValueError, TypeError):
                open_rows.append(r)
                continue
            (stale if k in found else open_rows).append(r)
    if open_rows:
        problems.append(f"failures.csv has {len(open_rows)} rows: " + "; ".join(
            _one_line(f"{r.get('deploy')} {r.get('group', '')} {r.get('error', '')}") for r in open_rows[:3]))
    if stale:
        notes.append(f"failures.csv has {len(stale)} rows of deployments now in deploy.csv (earlier attempt, "
                     f"completed by --resume): {_short([r.get('deploy') for r in stale])}")
    return problems, notes


def main(argv: list[str] | None = None) -> int:
    """Check one chunk; log the problems (one per line) on standard error.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0 when the chunk is complete, 1 otherwise.
    """
    logging.basicConfig(level=logging.INFO, format="check_chunk: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--kind", choices=KINDS, default="e11")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--scheme", required=True)
    p.add_argument("--deploy-start", type=int, required=True)
    p.add_argument("--deploy-end", type=int, required=True)
    p.add_argument("--no-ablation", action="store_true", help="ours: the run had --no-ablation (14 variants)")
    p.add_argument("--method-set", nargs="+", default=None, help="heavy: method groups of the run")
    p.add_argument("--variants-upto", type=int, default=None, help="cheap: --variants-upto of the run")
    p.add_argument("--gamma-frac", type=float, default=1.0, help="sens: --gamma-frac of the run")
    p.add_argument("--cal-frac", type=float, default=1.0, help="sens: --cal-frac of the run")
    p.add_argument("--cal-take", choices=("latest", "uniform"), default="latest",
                   help="sens: --cal-take of the run (code/e14_sens.CAL_TAKES)")
    p.add_argument("--monotone", choices=MONOTONE_MODES, default="note",
                   help="e17: decreasing widths in phi are a note (default), a problem (strict) or not checked")
    args = p.parse_args(argv)
    notes: list[str] = []
    if args.kind == "e11":
        problems = check_chunk(args.out_dir, args.dataset, args.scheme, args.deploy_start, args.deploy_end)
    else:
        try:
            problems, notes = check_e12(args.kind, args.out_dir, args.dataset, args.scheme, args.deploy_start,
                                        args.deploy_end, no_ablation=args.no_ablation, method_set=args.method_set,
                                        variants_upto=args.variants_upto, gamma_frac=args.gamma_frac,
                                        cal_frac=args.cal_frac, cal_take=args.cal_take, monotone=args.monotone)
        except ValueError as exc:
            problems = [str(exc)]
    for msg in notes:
        logger.warning("note: %s", msg)
    for msg in problems:
        logger.error("%s", msg)
    if not problems:
        logger.info("%s complete (%d deployments)", args.out_dir, args.deploy_end - args.deploy_start)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
