"""Check one chunk of code/e17_deep.py run (E17 on the IGNNK base); exit 1 with one reason per line otherwise.

Stand-alone file next to cloud/check_chunk.py (imported for its helpers, not changed; its ``--kind deep`` wants
exactly the six variants of code/e13_deep.py, the e17 driver writes fourteen). Problems (each fails the check):
* deploy.csv holds exactly the (dataset, scheme, deployment) set of the chunk, no duplicates (check_chunk);
* targets.csv has, for every deployment, base BASE ("ignnk") with exactly OUTPUT_VARIANTS of code/e17_deep.py
  (E17_VARIANTS and E13_VARIANTS, read with ast: no torch needed), and no other base or variant;
* failures.csv with any row;
* config.json exists; every config*.json records the sha256 of the external IGNNK file equal to the pinned value
  (e17deep.external), one torch thread, and fold_by equal to ``--fold-by`` (default sensor); deploy.csv fold_by of
  every deployment equals it too;
* deploy.csv floors: for every deployment, h_floor_fXX_ignnk (phi in 0.01 and code/e17_dev.O_PHIS) finite, positive
  and non-decreasing in phi, and h_floor_f01_ignnk == h_floor_raw_ignnk (as written);
* O family, hard check (check_chunk.e17_o_problems): for every deployment, calibration and target, gam_t_<cal>_oXX
  has mean width >= and coverage >= those of gam_t_<cal>_f01.
A threadpoolctl pool not at 1 thread is a note on standard error and does not fail the check (as kind deep).

Run (from the project root):
    .venv/bin/python -I cloud/check_chunk_e17deep.py \
    --out-dir runs/e17_deep/frozen/aqi36_cluster_30_31 --dataset aqi36 --scheme cluster --deploy-start 30 \
    --deploy-end 31
    (fam pool: ... --fold-by mask)
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import logging
import math
import sys
from pathlib import Path

_CLOUD_DIR = Path(__file__).resolve().parent
if str(_CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(_CLOUD_DIR))

import check_chunk as cc

__all__ = ["check", "expected", "floor_problems", "main"]

logger = logging.getLogger(__name__)

FOLD_BY = ("sensor", "mask")
Key = tuple[str, str, int]


def expected(source: Path | None = None) -> tuple[str, tuple[str, ...]]:
    """BASE and OUTPUT_VARIANTS (E17_VARIANTS + E13_VARIANTS) of code/e17_deep.py, read with ast.

    Raises:
        ValueError: If a constant is missing or not a literal of the expected type.
    """
    path = cc.CODE_DIR / "e17_deep.py" if source is None else source
    found: dict[str, object] = {}
    for node in ast.parse(path.read_text(), filename=str(path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("BASE", "E17_VARIANTS", "E13_VARIANTS"):
                try:
                    found[name] = ast.literal_eval(node.value)
                except ValueError as exc:
                    raise ValueError(f"{path}: {name} is not a literal") from exc
    base = found.get("BASE")
    parts = [found.get("E17_VARIANTS"), found.get("E13_VARIANTS")]
    if not isinstance(base, str) or not all(isinstance(p, tuple) and all(isinstance(v, str) for v in p)
                                            for p in parts):
        raise ValueError(f"{path}: BASE, E17_VARIANTS and E13_VARIANTS not found as literals")
    return base, (*parts[0], *parts[1])  # type: ignore[misc]


def floor_problems(out_dir: Path, done: set[Key], base: str, phis: tuple[float, ...], fold_by: str) -> list[str]:
    """deploy.csv: fold_by as asked; floors finite, positive, non-decreasing; h_floor_f01 == h_floor_raw (text)."""
    bad: list[str] = []
    for r in cc._rows(out_dir / "deploy.csv"):
        try:
            key = (r["dataset"], r["scheme"], int(r["deploy"]))
        except (KeyError, ValueError, TypeError):
            continue
        if key not in done:
            continue
        if r.get("fold_by") != fold_by:
            bad.append(f"{key[2]}: fold_by {r.get('fold_by')!r}, expected {fold_by!r}")
        cols = [f"h_floor_f{cc._tag(p)}_{base}" for p in phis]
        try:
            vals = [float(r[c]) for c in cols]
        except (KeyError, ValueError, TypeError):
            bad.append(f"{key[2]}: floors missing or not numbers")
            continue
        if not all(0 < v < math.inf for v in vals) or any(b < a for a, b in itertools.pairwise(vals)):
            bad.append(f"{key[2]}: floors {vals} not finite, positive and non-decreasing")
        if r.get(cols[0]) != r.get(f"h_floor_raw_{base}"):
            bad.append(f"{key[2]}: {cols[0]} {r.get(cols[0])} != h_floor_raw {r.get(f'h_floor_raw_{base}')}")
    return [f"deploy.csv: {cc._short(bad)}"] if bad else []


def _config_problems(out_dir: Path, fold_by: str) -> tuple[list[str], list[str]]:
    """config.json must exist; every config*.json: pinned IGNNK file, one torch thread, fold_by as asked."""
    if not (out_dir / "config.json").exists():
        return [f"{out_dir}/config.json missing"], []
    problems: list[str] = []
    notes: list[str] = []
    for path in sorted(out_dir.glob("config*.json")):
        try:
            cfg = json.loads(path.read_text())
            info, env = cfg["e17deep"], cfg["environment"]
            ext = info["external"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"{path.name} unreadable or without e17deep.external / environment: "
                            f"{cc._one_line(repr(exc))}")
            continue
        if not ext.get("sha256") or ext.get("sha256") != ext.get("sha256_pinned"):
            problems.append(f"{path.name}: IGNNK file sha256 {ext.get('sha256')} != pinned {ext.get('sha256_pinned')}")
        if env.get("torch_threads") != 1:
            problems.append(f"{path.name}: torch threads {env.get('torch_threads')}, expected 1")
        if info.get("fold_by") != fold_by:
            problems.append(f"{path.name}: fold_by {info.get('fold_by')!r}, expected {fold_by!r}")
        pools = [p.strip() for p in str(env.get("thread_pools", "")).split(",") if p.strip()]
        many = [p for p in pools if not p.endswith(":1")]
        if many:
            notes.append(f"{path.name}: thread pools not limited to 1: {cc._short(many)}")
    return problems, notes


def check(out_dir: Path, dataset: str, scheme: str, start: int, end: int, fold_by: str = "sensor",
          source: Path | None = None) -> tuple[list[str], list[str]]:
    """Problems and notes of one chunk directory.

    Args:
        out_dir: Output directory of code/e17_deep.py run.
        dataset: Dataset of the chunk.
        scheme: Hold-out scheme of the chunk.
        start: First deployment.
        end: One past the last deployment.
        fold_by: --fold-by of the run.
        source: The driver's source file (default code/e17_deep.py; tests).

    Returns:
        (problems, notes).
    """
    want = {(dataset, scheme, i) for i in range(start, end)}
    problems, found = cc._deploy_problems(out_dir, want)
    done = want & found
    base, variants = expected(source)
    required = frozenset(variants)
    problems += cc._target_problems(out_dir, done, (base,), required, required, f"base {base}", check_bases=True)
    o_phis = cc.expected_e17_o()
    problems += floor_problems(out_dir, done, base, (0.01, *o_phis), fold_by)
    problems += cc.e17_o_problems(out_dir, done, (base,), o_phis)
    failures = cc._rows(out_dir / "failures.csv")
    if failures:
        problems.append(f"failures.csv has {len(failures)} rows: " + "; ".join(
            cc._one_line(f"{r.get('deploy')} {r.get('error', '')}") for r in failures[:3]))
    cfg_problems, notes = _config_problems(out_dir, fold_by)
    return problems + cfg_problems, notes


def main(argv: list[str] | None = None) -> int:
    """Check one chunk; log the problems (one per line) on standard error.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0 when the chunk is complete, 1 otherwise.
    """
    logging.basicConfig(level=logging.INFO, format="check_chunk_e17deep: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--scheme", required=True)
    p.add_argument("--deploy-start", type=int, required=True)
    p.add_argument("--deploy-end", type=int, required=True)
    p.add_argument("--fold-by", choices=FOLD_BY, default="sensor")
    args = p.parse_args(argv)
    try:
        problems, notes = check(args.out_dir, args.dataset, args.scheme, args.deploy_start, args.deploy_end,
                                args.fold_by)
    except ValueError as exc:
        problems, notes = [str(exc)], []
    for msg in notes:
        logger.warning("note: %s", msg)
    for msg in problems:
        logger.error("%s", msg)
    if not problems:
        logger.info("%s complete (%d deployments)", args.out_dir, args.deploy_end - args.deploy_start)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
