"""E14: sensitivity of our method to fewer pseudo-deployments (Gamma masks) and fewer calibration times.

Thin entry around `code/e12_ours.py run` that changes no existing file (the pattern of code/e13_alpha.py):

    e14_sens.py run --gamma-frac F --cal-frac G [--gamma-take per_type|prefix] [--cal-take latest|uniform]
        <arguments of `e12_ours.py run`>
    e14_sens.py compare --new DIR --old DIR [--out FILE]      (targets.csv / deploy.csv value by value)
    e14_sens.py summary DIR [DIR ...] [--variant V] [--out FILE]   (counts used, coverage and width per base)

F, G are in FRACS (0.25, 0.5, 1.0); default 1.0. With F = G = 1 nothing is changed (no attribute of any module is
replaced): the run is `e12_ours.py run` with the same arguments, and only e14_sens.json is added to --out-dir.
Otherwise apply_sens replaces, in this process only and after import:

* Gamma (F < 1): e12_splits.install is wrapped so that, right after it has put the file reader in
  e7_common.gamma_masks, the reader is wrapped by one that returns only part of the stored Gamma of the deployment.
  Every user of Gamma in the path (e7_assumptions.prepare_deployment:643 -> pseudo-units, matching, dominance, kept
  scores, half-widths; e11_dev.run_deployment:695 -> the difficulty model, shrinkage, unit features, both GBM scale
  models, every Gamma variant) calls e7_common.gamma_masks through the module, so all of them see the same subset.
  The leave-one-out pool (e12_ours.loo_masks, built from O) is not Gamma and is unchanged.
  Which masks: --gamma-take per_type (default) keeps, in every mask type, the first ceil(F n_type) masks of the type
  (within-type index 0, 1, ...; the masks are stored ordered by type, then within-type index,
  e7_common.gamma_masks:1249), so the type mix of the pool is kept (50 per type -> 13 / 25 per type, 65 / 125 in all).
  --gamma-take prefix keeps the first ceil(F n_Gamma) masks of the stored list (63 / 125 of 250); because the list is
  ordered by type, this drops whole types (F = 0.25: 50 random + 13 cluster masks, no disc, isolated or small).
* Calibration times (G < 1): e7_common.times is wrapped so that ts_cal is reduced to k = ceil(G n_cal) of its times
  (ts_cal is sorted ascending, e7_common.py:329). --cal-take latest (default) keeps the last k (the latest in time:
  fewer times and a shorter, later span); --cal-take uniform keeps k times spread evenly over the whole sorted list
  (positions floor((2i + 1) n_cal / (2k)), i = 0..k-1, uniform_positions: fewer times over the same span).
  ts_train, ts_val and ts_test are unchanged. prepare_deployment:635 and
  e11_dev._test_times:647 both call e7_common.times, so the kept scores, the leave-one-out scores and the check of
  e11_dev agree; H_fit / H_cal are drawn by the existing rule on the reduced set (e7_assumptions.half_columns with
  n_cal = ceil(G n_cal), e11_dev.py:721-722).

e14_sens.json (written at the first output write, at every later one and at the end; a --resume run merges into it
and refuses another setting, including another --cal-take) holds F, G, the selection rules (cal_take), per deployment the stored and used mask counts (by
type) and the drawn and used calibration times, the sha256 of this file and of the code of e12_ours, every command
line. All 23 variants of e12_ours are computed and written (no --variants filter: the variants needed here,
gam_nt_global, t_gbm, loo_global_sc, loo_t_sc and g, use the e11 GBM and the leave-one-out GBM; leaving out the rest
would only save the raw-score GBM and needs a second copy of e12_ours.ablation). Both bases (KRG, LR) are computed.

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e14_sens.py run --gamma-frac 0.25 --cal-frac 1 --splits-dir splits/cloud_c9i_20261111 \
    --data-dir data --out-dir runs/_e14_sens_try_$STAMP/f025g100 --log-file runs/_e14_sens_try_$STAMP/f025g100.log \
    --datasets aqi36 --schemes cluster --deploy-start 30 --deploy-end 31
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import json
import logging
import math
import os
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e12_splits as es

__all__ = ["CAL_TAKES", "FRACS", "GAMMA_TAKES", "INFO_NAME", "SensPatch", "apply_sens", "compare_dirs", "gamma_keep",
           "main", "n_keep", "parse_cal_take", "parse_sens", "select_cal", "select_gamma", "setting_tag", "summarize",
           "uniform_positions"]

logger = logging.getLogger(__name__)

FRACS = (0.25, 0.5, 1.0)
GAMMA_TAKES = ("per_type", "prefix")
CAL_TAKES = ("latest", "uniform")
CAL_RULES = {
    "latest": "latest ceil(G n_cal) calibration times; H_fit / H_cal by e7_assumptions.half_columns",
    "uniform": ("ceil(G n_cal) calibration times spread evenly over the sorted list, positions "
                "floor((2i + 1) n_cal / (2k)), i = 0..k-1; H_fit / H_cal by e7_assumptions.half_columns"),
}
INFO_NAME = "e14_sens.json"
TARGET_KEY = ["dataset", "scheme", "deploy", "sensor", "base", "variant"]
DEPLOY_KEY = ["dataset", "scheme", "deploy"]
TIMING_PREFIX = ("sec_", "load1")
_PATCHED_FLAG = "_e14_sens_patched"


# ----------------------------------------------------------------------------- selection rules


def n_keep(frac: float, n: int) -> int:
    """ceil(frac n), computed on the decimal value of frac (0.1 * 1000 gives 100, not 101).

    Args:
        frac: Share kept, in (0, 1].
        n: Number of items.

    Returns:
        The number kept, between min(1, n) and n.

    Raises:
        ValueError: If frac is not in (0, 1] or n < 0.
    """
    if not 0.0 < frac <= 1.0 or n < 0:
        raise ValueError(f"need 0 < frac <= 1 and n >= 0, got {frac}, {n}")
    k = math.ceil(Fraction(repr(float(frac))) * n)
    return min(n, max(k, 1 if n > 0 else 0))


def gamma_keep(types: np.ndarray, within: np.ndarray, frac: float, take: str) -> np.ndarray:
    """Positions of the masks kept from a stored Gamma (in the stored order).

    Args:
        types: (N,) type code of every mask (stored order: by type, then within-type index).
        within: (N,) index of the mask within its type.
        frac: Share kept.
        take: "per_type" (first ceil(frac n_type) of every type, by within-type index) or "prefix" (first
            ceil(frac N) of the list).

    Returns:
        Sorted positions.

    Raises:
        ValueError: For an unknown take.
    """
    types, within = np.asarray(types), np.asarray(within)
    if take == "prefix":
        return np.arange(n_keep(frac, types.size))
    if take != "per_type":
        raise ValueError(f"take must be one of {GAMMA_TAKES}, got {take!r}")
    keep = np.zeros(types.size, dtype=bool)
    for t in np.unique(types):
        sel = np.flatnonzero(types == t)
        rank = np.argsort(within[sel], kind="stable")
        keep[sel[rank[:n_keep(frac, sel.size)]]] = True
    return np.flatnonzero(keep)


def select_gamma(g: ec.GammaMasks, frac: float, take: str) -> ec.GammaMasks:
    """The kept part of a Gamma pool (gamma_keep), as a new GammaMasks in the stored order."""
    pos = gamma_keep(g.types, g.within, frac, take)
    return ec.GammaMasks(masks=tuple(g.masks[k] for k in pos), types=g.types[pos], within=g.within[pos],
                         fracs=g.fracs[pos], n_clusters=g.n_clusters[pos])


def uniform_positions(n: int, k: int) -> np.ndarray:
    """k positions spread evenly over 0..n-1, deterministic (no random numbers).

    Position i (i = 0..k-1) is floor((i + 1/2) n / k) = ((2i + 1) n) // (2k), computed in integers: the midpoint of
    the i-th of k equal blocks of [0, n). Properties for 1 <= k <= n: strictly increasing (consecutive positions
    differ by n / k >= 1 before the floor, so the floors differ by at least 1); within [0, n - 1]; k = n gives
    0..n-1 (every position). The first position is floor(n / (2k)) and the last is n - ceil(n / (2k)), so
    floor(n / (2k)) positions are left out before the first and ceil(n / (2k)) - 1 after the last: the two ends lose
    the same number (or one fewer at the end), and neither end of the list is left out systematically. Example: n =
    1000, k = 250 gives 2, 6, ..., 998.

    Args:
        n: Number of items.
        k: Number kept, 0 <= k <= n.

    Returns:
        (k,) int64 positions.

    Raises:
        ValueError: If not 0 <= k <= n.
    """
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k = {k}, n = {n}")
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    i = np.arange(k, dtype=np.int64)
    return ((2 * i + 1) * n) // (2 * k)


def select_cal(ts_cal: np.ndarray, frac: float, take: str = "latest") -> np.ndarray:
    """ceil(frac n_cal) of the calibration times (ts_cal sorted ascending, e7_common.times).

    Args:
        ts_cal: Calibration times, sorted ascending.
        frac: Share kept G.
        take: "latest" (the last ceil(frac n_cal) times) or "uniform" (uniform_positions over the whole list).

    Returns:
        The kept times, ascending (a copy).

    Raises:
        ValueError: If ts_cal is not sorted ascending or take is unknown.
    """
    ts = np.asarray(ts_cal)
    if ts.size > 1 and np.any(np.diff(ts) < 0):
        raise ValueError("ts_cal is not sorted")
    k = n_keep(frac, ts.size)
    if take == "latest":
        return ts[ts.size - k:].copy()
    if take == "uniform":
        return ts[uniform_positions(ts.size, k)].copy()
    raise ValueError(f"take must be one of {CAL_TAKES}, got {take!r}")


def setting_tag(gamma_frac: float, cal_frac: float, cal_take: str = "latest") -> str:
    """``f025g100`` for F = 0.25, G = 1 (three digits of 100 x each); ``u`` appended for --cal-take uniform."""
    tag = f"f{round(100 * gamma_frac):03d}g{round(100 * cal_frac):03d}"
    return tag + "u" if cal_take == "uniform" else tag


def _frac(value: str, name: str) -> float:
    try:
        v = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} {value!r} is not a number") from exc
    ok = [f for f in FRACS if math.isclose(f, v, abs_tol=1e-12)]
    if not ok:
        raise ValueError(f"{name} {v} is not one of {FRACS}")
    return ok[0]


def _strip_options(argv: list[str], names: tuple[str, ...]) -> tuple[dict[str, str], list[str]]:
    """Values of the options in names (`--x v` or `--x=v`) and the other arguments, in order.

    Raises:
        ValueError: If an option is repeated or lacks a value.
    """
    vals: dict[str, str] = {}
    rest: list[str] = []
    k = 0
    while k < len(argv):
        a = argv[k]
        hit = next((n for n in names if a == n or a.startswith(n + "=")), None)
        if hit is None:
            rest.append(a)
            k += 1
            continue
        if hit in vals:
            raise ValueError(f"{hit} given twice")
        if a == hit:
            if k + 1 >= len(argv):
                raise ValueError(f"{hit} needs a value")
            vals[hit], k = argv[k + 1], k + 2
        else:
            vals[hit], k = a.split("=", 1)[1], k + 1
    return vals, rest


def parse_cal_take(argv: list[str]) -> tuple[str, list[str]]:
    """Remove --cal-take (with `--cal-take v` or `--cal-take=v`) from argv; default "latest".

    Returns:
        (cal_take, remaining arguments).

    Raises:
        ValueError: If the option is repeated, lacks a value, or has a value outside CAL_TAKES.
    """
    vals, rest = _strip_options(argv, ("--cal-take",))
    take = vals.get("--cal-take", "latest")
    if take not in CAL_TAKES:
        raise ValueError(f"--cal-take {take!r} is not one of {CAL_TAKES}")
    return take, rest


def parse_sens(argv: list[str]) -> tuple[float, float, str, list[str]]:
    """Remove --gamma-frac, --cal-frac and --gamma-take (with `--x v` or `--x=v`) from argv.

    Returns:
        (gamma_frac, cal_frac, gamma_take, remaining arguments).

    Raises:
        ValueError: If an option is repeated, lacks a value, or has a value outside FRACS / GAMMA_TAKES.
    """
    vals, rest = _strip_options(argv, ("--gamma-frac", "--cal-frac", "--gamma-take"))
    f = _frac(vals.get("--gamma-frac", "1.0"), "--gamma-frac")
    g = _frac(vals.get("--cal-frac", "1.0"), "--cal-frac")
    take = vals.get("--gamma-take", "per_type")
    if take not in GAMMA_TAKES:
        raise ValueError(f"--gamma-take {take!r} is not one of {GAMMA_TAKES}")
    return f, g, take, rest


# ----------------------------------------------------------------------------- the patch


@dataclass
class SensPatch:
    """The replacements made by apply_sens, what they saw, and how to undo them.

    Attributes:
        gamma_frac, cal_frac, gamma_take: The setting.
        cal_take: Which calibration times are kept (CAL_TAKES).
        changes: Replaced attributes (module.attribute).
        seen: {"<dataset>|<scheme>|<i>": counts recorded by the wrappers}.
    """

    gamma_frac: float
    cal_frac: float
    gamma_take: str
    cal_take: str = "latest"
    changes: list[str] = field(default_factory=list)
    seen: dict[str, dict[str, Any]] = field(default_factory=dict)
    _undo: list[Callable[[], None]] = field(default_factory=list)

    def restore(self) -> None:
        """Undo every replacement, last first."""
        while self._undo:
            self._undo.pop()()
        if hasattr(ec, _PATCHED_FLAG):
            delattr(ec, _PATCHED_FLAG)


def _key(ds_name: str, scheme: str, i: int) -> str:
    return f"{ds_name}|{scheme}|{int(i)}"


def apply_sens(gamma_frac: float, cal_frac: float, gamma_take: str = "per_type",
               cal_take: str = "latest") -> SensPatch:
    """Install the reductions of the module docstring (none at F = G = 1; at G = 1 times is never wrapped).

    Args:
        gamma_frac: F in FRACS.
        cal_frac: G in FRACS.
        gamma_take: One of GAMMA_TAKES.
        cal_take: One of CAL_TAKES.

    Returns:
        SensPatch.

    Raises:
        ValueError: For a value outside FRACS / GAMMA_TAKES / CAL_TAKES.
        RuntimeError: If e7_common.times, e7_common.gamma_masks or e12_splits.install is already replaced.
    """
    f, g = _frac(str(gamma_frac), "gamma_frac"), _frac(str(cal_frac), "cal_frac")
    if gamma_take not in GAMMA_TAKES:
        raise ValueError(f"gamma_take must be one of {GAMMA_TAKES}")
    if cal_take not in CAL_TAKES:
        raise ValueError(f"cal_take must be one of {CAL_TAKES}")
    if hasattr(ec, _PATCHED_FLAG):
        raise RuntimeError("e14_sens: already applied in this process")
    for obj, mod in ((ec.times, "e7_common"), (es.install, "e12_splits")):
        if getattr(obj, "__module__", None) != mod or hasattr(obj, "__wrapped__"):
            raise RuntimeError(f"e14_sens guard: {mod}.{obj.__name__} is already replaced")
    if ec.gamma_masks is not es._ORIG["gamma_masks"]:
        raise RuntimeError("e14_sens guard: e7_common.gamma_masks is already replaced (install active?)")
    patch = SensPatch(gamma_frac=f, cal_frac=g, gamma_take=gamma_take, cal_take=cal_take)
    if f == 1.0 and g == 1.0:
        return patch
    setattr(ec, _PATCHED_FLAG, True)
    if g < 1.0:
        orig_times = ec.times

        @functools.wraps(orig_times)
        def times(ds: Any, obs: np.ndarray, scheme: str, i: int, cfg: Any = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            tr, cal, val, te = orig_times(ds, obs, scheme, i, cfg)
            cal2 = select_cal(cal, g, cal_take)
            rec = patch.seen.setdefault(_key(ds.name, scheme, i), {})
            rec.update(
                n_cal_drawn=int(cal.size), n_cal_used=int(cal2.size),
                cal_used_first=int(cal2[0]) if cal2.size else None, cal_drawn_first=int(cal[0]) if cal.size else None,
                cal_last=int(cal[-1]) if cal.size else None)
            if cal_take != "latest":
                rec.update(cal_used_last=int(cal2[-1]) if cal2.size else None)
            return tr, cal2, val, te

        ec.times = times
        patch._undo.append(lambda: setattr(ec, "times", orig_times))
        patch.changes.append(f"e7_common.times (ts_cal -> {cal_take} ceil(G n_cal))")
    if f < 1.0:
        orig_install = es.install

        @functools.wraps(orig_install)
        def install(splits_dir: Path | str) -> Callable[[], None]:
            restore_reader = orig_install(splits_dir)
            reader = ec.gamma_masks

            def gamma_masks(ds: Any, obs: np.ndarray, cfg: Any, seed_parts: tuple[object, ...],
                            exclude_type: str | None = None) -> ec.GammaMasks:
                full = reader(ds, obs, cfg, seed_parts, exclude_type)
                sub = select_gamma(full, f, gamma_take)
                if exclude_type is None:
                    name, scheme, i = seed_parts
                    patch.seen.setdefault(_key(str(name), str(scheme), int(i)), {}).update(  # type: ignore[call-overload]
                        n_gamma_stored=len(full), n_gamma_used=len(sub),
                        gamma_used_by_type={ec.MASK_TYPES[t]: int(np.sum(sub.types == t))
                                            for t in np.unique(full.types)})
                return sub

            ec.gamma_masks = gamma_masks

            def restore() -> None:
                ec.gamma_masks = reader
                restore_reader()

            return restore

        es.install = install
        patch._undo.append(lambda: setattr(es, "install", orig_install))
        patch.changes.append(f"e12_splits.install -> e7_common.gamma_masks ({gamma_take}, ceil(F n))")
    return patch


# ----------------------------------------------------------------------------- provenance


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_files() -> list[str]:
    """This file and the code of e12_ours (sorted)."""
    return sorted(n for n in {"e14_sens.py", *e12o.CODE_FILES} if (_CODE_DIR / n).exists())


class _InfoWriter:
    """Keeps e14_sens.json up to date: per-deployment counts from the deploy rows, the splits and the wrappers."""

    def __init__(self, out_dir: Path, splits_dir: Path, patch: SensPatch, run_info: dict[str, Any]) -> None:
        self.out_dir, self.splits_dir, self.patch = out_dir, splits_dir, patch
        self.path = out_dir / INFO_NAME
        old = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.deployments: dict[str, dict[str, Any]] = dict(old.get("deployments", {}))
        self.runs: list[dict[str, Any]] = [*old.get("runs", []), run_info]
        self._types: dict[str, np.ndarray] = {}

    def _stored_types(self, name: str, scheme: str, i: int) -> np.ndarray:
        key = _key(name, scheme, i)
        if key not in self._types:
            for (n, s), recs in es.load_splits(self.splits_dir, [name]).items():
                for j, rec in recs.items():
                    self._types[_key(n, s, j)] = np.column_stack([rec["full"].types, rec["full"].within])
        return self._types[key]

    def update(self, deploys: list[dict[str, object]]) -> None:
        """Add the counts of the deployments in deploys and rewrite the file."""
        p = self.patch
        for r in deploys:
            name, scheme, i = str(r["dataset"]), str(r["scheme"]), int(r["deploy"])  # type: ignore[call-overload]
            key = _key(name, scheme, i)
            seen = p.seen.get(key, {})
            if key in self.deployments and not seen:
                continue  # done by an earlier (resumed) run: keep its entry
            tw = self._stored_types(name, scheme, i)
            pos = gamma_keep(tw[:, 0], tw[:, 1], p.gamma_frac, p.gamma_take)
            n_cal = int(r["n_cal"])  # type: ignore[call-overload]
            entry = {
                "n_gamma_stored": int(tw.shape[0]), "n_gamma_used": int(pos.size),
                "gamma_used_by_type": {ec.MASK_TYPES[t]: int(np.sum(tw[pos, 0] == t)) for t in np.unique(tw[:, 0])},
                "n_cal_drawn": int(seen.get("n_cal_drawn", n_cal)), "n_cal_used": n_cal,
                "n_fit": int(r["n_fit"]), "n_cal_half": int(r["n_cal_half"]),  # type: ignore[call-overload]
                "n_units": int(r["n_units"]), "seen_by_wrappers": seen,  # type: ignore[call-overload]
            }
            if seen.get("n_gamma_used", entry["n_gamma_used"]) != entry["n_gamma_used"]:
                raise RuntimeError(f"{key}: wrapper used {seen['n_gamma_used']} masks, rule gives "
                                   f"{entry['n_gamma_used']}")
            if "n_cal_drawn" in seen and n_keep(p.cal_frac, entry["n_cal_drawn"]) != n_cal:
                raise RuntimeError(f"{key}: deploy.csv n_cal {n_cal} != ceil(G x {entry['n_cal_drawn']})")
            self.deployments[key] = entry
        self.write()

    def write(self) -> None:
        if not self.out_dir.is_dir():
            return
        p = self.patch
        info = {
            "gamma_frac": p.gamma_frac, "cal_frac": p.cal_frac, "gamma_take": p.gamma_take, "cal_take": p.cal_take,
            "setting": setting_tag(p.gamma_frac, p.cal_frac, p.cal_take), "changed": bool(p.changes),
            "changes": p.changes,
            "gamma_rule": ("per type: first ceil(F n_type) masks of every type by within-type index"
                           if p.gamma_take == "per_type" else "first ceil(F n_Gamma) masks of the stored list"),
            "cal_rule": CAL_RULES[p.cal_take],
            "splits_dir": str(self.splits_dir),
            "code_sha256": {n: _sha256(_CODE_DIR / n) for n in code_files()},
            "runs": self.runs, "deployments": dict(sorted(self.deployments.items())),
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(info, indent=1, default=str))
        os.replace(tmp, self.path)

    def hook(self) -> Callable[[], None]:
        """Wrap e10_local.write_outputs (called by e12_ours._run) so that the file follows every write."""
        orig: Callable[..., None] = e10.write_outputs

        @functools.wraps(orig)
        def wrapped(out_dir: Path, targets: list[pd.DataFrame], deploys: list[dict[str, object]],
                    failures: list[dict[str, object]]) -> None:
            orig(out_dir, targets, deploys, failures)
            self.update(deploys)

        e10.write_outputs = wrapped
        return lambda: setattr(e10, "write_outputs", orig)


def check_resume(out_dir: Path, f: float, g: float, take: str, resume: bool, cal_take: str = "latest") -> None:
    """Refuse an --out-dir whose e14_sens.json holds another setting (or any existing one without --resume).

    A file without cal_take was written before --cal-take existed and counts as "latest".

    Raises:
        RuntimeError: On a different setting.
    """
    old = out_dir / INFO_NAME
    if not old.exists():
        return
    prev = json.loads(old.read_text())
    same = (math.isclose(float(prev.get("gamma_frac", -1)), f) and math.isclose(float(prev.get("cal_frac", -1)), g)
            and prev.get("gamma_take") == take and prev.get("cal_take", "latest") == cal_take)
    if not same:
        raise RuntimeError(f"{old} has F = {prev.get('gamma_frac')}, G = {prev.get('cal_frac')}, "
                           f"take {prev.get('gamma_take')}, cal take {prev.get('cal_take', 'latest')}; "
                           f"this run has {f}, {g}, {take}, {cal_take}")
    if not resume:
        raise RuntimeError(f"{old} exists; use --resume")


def _get_option(argv: list[str], name: str) -> str | None:
    out = None
    for k, a in enumerate(argv):
        if a == name and k + 1 < len(argv):
            out = argv[k + 1]
        elif a.startswith(name + "="):
            out = a.split("=", 1)[1]
    return out


def _cmd_run(argv: list[str]) -> None:
    try:
        cal_take, argv_sens = parse_cal_take(argv)
        f, g, take, rest = parse_sens(argv_sens)
    except ValueError as exc:
        raise SystemExit(f"e14_sens.py run: {exc}") from exc
    out_dir, splits_dir = _get_option(rest, "--out-dir"), _get_option(rest, "--splits-dir")
    if out_dir is None or splits_dir is None:
        raise SystemExit("e14_sens.py run: --out-dir and --splits-dir are required")
    check_resume(Path(out_dir), f, g, take, "--resume" in rest, cal_take)
    patch = apply_sens(f, g, take, cal_take)
    full = [sys.executable, "-I", str(Path(__file__).resolve()), "run", *argv]
    env = " ".join(f"{k}={os.environ.get(k)}" for k in e11.ENV_THREADS if os.environ.get(k) is not None)
    run_info = {"argv": full, "command": f"{env} {' '.join(full)}".strip(), "pid": os.getpid(),
                "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "platform": platform.platform()}
    writer = _InfoWriter(Path(out_dir), Path(splits_dir), patch, run_info)
    unhook = writer.hook()
    try:
        e12o.main(["run", *rest])
        writer.write()
    finally:
        unhook()
        patch.restore()


# ----------------------------------------------------------------------------- compare and summary


def _read_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def compare_dirs(new: Path, old: Path) -> dict[str, dict[str, Any]]:
    """Compare targets.csv and deploy.csv of two e12_ours-type output directories as written (text).

    The old directory is restricted to the deployments of the new one; timing columns (sec_*, load1) are left out
    of deploy.csv.

    Returns:
        {file: rows_new, rows_old, rows_diff (rows with any differing cell; -1 if the keys differ), cells_diff,
        cols_only_new, cols_only_old, cols_diff (column: differing cells), max_rel (largest relative difference of
        differing numeric cells)}.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, key in (("targets.csv", TARGET_KEY), ("deploy.csv", DEPLOY_KEY)):
        a, b = _read_text(new / name), _read_text(old / name)
        deps = set(map(tuple, a[DEPLOY_KEY].to_numpy().tolist()))
        b = b[[tuple(r) in deps for r in b[DEPLOY_KEY].to_numpy().tolist()]]
        drop = {c for c in set(a.columns) | set(b.columns) if c.startswith(TIMING_PREFIX)}
        ca, cb = [c for c in a.columns if c not in drop], [c for c in b.columns if c not in drop]
        cols = [c for c in ca if c in set(cb)]
        res: dict[str, Any] = {"rows_new": len(a), "rows_old": len(b), "cols_only_new": sorted(set(ca) - set(cb)),
                               "cols_only_old": sorted(set(cb) - set(ca)), "rows_diff": 0, "cells_diff": 0,
                               "cols_diff": {}, "max_rel": 0.0}
        a = a.sort_values(key).reset_index(drop=True)[cols]
        b = b.sort_values(key).reset_index(drop=True)[cols]
        if len(a) != len(b) or not a[key].equals(b[key]):
            res["rows_diff"] = -1
            out[name] = res
            continue
        ne = a.to_numpy() != b.to_numpy()
        res["rows_diff"] = int(ne.any(axis=1).sum())
        res["cells_diff"] = int(ne.sum())
        res["cols_diff"] = {c: int(n) for c, n in zip(cols, ne.sum(axis=0), strict=True) if n}
        rel = 0.0
        for r, c in zip(*np.nonzero(ne), strict=True):
            try:
                x, y = float(a.iat[r, c]), float(b.iat[r, c])
            except ValueError:
                continue
            if np.isfinite(x) and np.isfinite(y):
                rel = max(rel, abs(x - y) / max(abs(y), 1e-300))
        res["max_rel"] = rel
        out[name] = res
    return out


def summarize(run_dir: Path, variant: str = "gam_nt_global") -> list[dict[str, Any]]:
    """Counts used and the coverage / width of one variant per base, from a run directory of e14_sens.py run.

    Returns:
        One row per base: dir, setting, deployments, masks used (mean, min, max over deployments), calibration
        times used, n_fit, n_cal_half, mean target coverage, pooled coverage (weights n_pairs), mean width (finite
        targets), share of targets with infinite width.
    """
    info = json.loads((run_dir / INFO_NAME).read_text())
    deps = list(info["deployments"].values())
    t = pd.read_csv(run_dir / "targets.csv")
    t = t[t["variant"] == variant]
    rows = []
    for base, sub in t.groupby("base", sort=True):
        w = sub["width"].to_numpy(dtype=float)
        fin = np.isfinite(w)
        npair = sub["n_pairs"].to_numpy(dtype=float)
        cov = sub["cov"].to_numpy(dtype=float)
        rows.append({
            "dir": str(run_dir), "setting": info["setting"], "base": base, "deployments": len(deps),
            "masks_used": [int(min(d["n_gamma_used"] for d in deps)), int(max(d["n_gamma_used"] for d in deps))],
            "masks_stored": int(max(d["n_gamma_stored"] for d in deps)),
            "cal_used": [int(min(d["n_cal_used"] for d in deps)), int(max(d["n_cal_used"] for d in deps))],
            "cal_drawn": int(max(d["n_cal_drawn"] for d in deps)),
            "n_fit": int(max(d["n_fit"] for d in deps)), "n_cal_half": int(max(d["n_cal_half"] for d in deps)),
            "targets": len(sub), "cov_mean": float(np.nanmean(cov)),
            "cov_pooled": float(np.nansum(cov * npair) / np.sum(npair)) if np.sum(npair) else float("nan"),
            "width_mean_finite": float(np.mean(w[fin])) if fin.any() else float("nan"),
            "share_inf": float(np.mean(~fin)) if w.size else float("nan"),
        })
    return rows


def _cmd_compare(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="e14_sens.py compare")
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = compare_dirs(a.new, a.old)
    lines = [f"new {a.new}", f"old {a.old}"]
    for name, r in res.items():
        lines.append(f"{name}: rows new {r['rows_new']}, rows old {r['rows_old']}, differing rows {r['rows_diff']}, "
                     f"differing cells {r['cells_diff']}, max relative difference {r['max_rel']:.3g}")
        if r["cols_only_new"] or r["cols_only_old"]:
            lines.append(f"  columns only new {r['cols_only_new']}, only old {r['cols_only_old']}")
        if r["cols_diff"]:
            lines.append(f"  differing columns {r['cols_diff']}")
    same = all(r["rows_diff"] == 0 and not r["cols_only_new"] and not r["cols_only_old"] and r["rows_new"] > 0
               for r in res.values())
    lines.append("IDENTICAL" if same else "DIFFERENT")
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if a.out is not None:
        with a.out.open("a") as fh:
            fh.write(text)
    return 0 if same else 1


def _cmd_summary(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="e14_sens.py summary")
    p.add_argument("dirs", type=Path, nargs="+")
    p.add_argument("--variant", default="gam_nt_global")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    lines = []
    for d in a.dirs:
        for r in summarize(d, a.variant):
            lines.append(f"{r['setting']} {a.variant} base {r['base']}: deployments {r['deployments']}, masks used "
                         f"{r['masks_used']} of {r['masks_stored']}, calibration times used {r['cal_used']} of "
                         f"{r['cal_drawn']} (H_fit {r['n_fit']}, H_cal {r['n_cal_half']}), targets {r['targets']}, "
                         f"mean coverage {r['cov_mean']:.4f}, pooled coverage {r['cov_pooled']:.4f}, mean width "
                         f"{r['width_mean_finite']:.4g}, infinite {r['share_inf']:.3f}  ({r['dir']})")
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if a.out is not None:
        with a.out.open("a") as fh:
            fh.write(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    """`run | compare | summary ...` (see the module docstring).

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status (compare: 0 identical, 1 different).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("run", "compare", "summary"):
        sys.stdout.write((__doc__ or "") + "\n")
        return 0 if args and args[0] in ("-h", "--help") else 2
    if args[0] == "compare":
        return _cmd_compare(args[1:])
    if args[0] == "summary":
        return _cmd_summary(args[1:])
    t0 = time.perf_counter()
    _cmd_run(args[1:])
    logger.info("e14_sens run done in %.1f s", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
