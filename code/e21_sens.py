"""E21: hyperparameter sensitivity of GapCal (gam_t_global_f01 on the family pool), plan/E20_design.md section 2.

Thin entry around `code/e17_dev.py run` that changes no existing file (the pattern of code/e14_sens.py):

    e21_sens.py run [--cal-frac G] [--fam-frac F] [--gbm-iter-mult M] [--gbm-depth-shift D] [--nbr-mult N]
        [--fam-min-keep K] <arguments of `e17_dev.py run`>
    e21_sens.py compare --new DIR --old DIR [--out FILE]   (targets.csv / deploy.csv value by value, all variants)
    e21_sens.py settings                                    (the one-at-a-time settings: tag, options, values used)

G, F in (0.25, 0.5, 1); M in (0.5, 1, 2); D in (-1, 0, 1); N in (0.5, 1, 2); defaults 1, 1, 1, 0, 1 (the frozen values);
K (default 3) is the least number of family masks kept and may only be given with F < 1. One quantity at a time: a
command line with two non-default quantities is refused. With every default nothing is replaced (no attribute of any
module): the run is `e17_dev.py run` with the same arguments, and e21_sens.json is written next to its outputs after
the run (from deploy.csv / failures.csv). Otherwise apply_patch replaces, in this process only and after import (each
replacement only for its own quantity):

* --cal-frac G < 1 (calibration times): e7_common.times is wrapped so that ts_cal keeps k = ceil(G n_cal) of its times,
  spread evenly over the sorted list (e14_sens.select_cal(take="uniform"): positions floor((2i + 1) n_cal / (2k))).
  Frozen: n_cal = Gate1Config.n_cal_t = 1000 (uk_gate1.py:100; scaled by min(1, |eval pool| / 3500) at
  uk_gate1.py:232-235), drawn by uk_gate1.sample_times through e7_common.times (e7_common.py:313); the two halves are
  H_fit = a random round(HALF_FRAC n_cal) of the columns (HALF_FRAC = 0.5, e7_assumptions.py:143; half_columns,
  e7_assumptions.py:399, seed "e7-assump-half") and H_cal = the rest (e11_dev.py:720-722). On the GapCal path H_fit
  trains the scale GBM (e12_ours.fit_scale, e12_ours.py:257-263) and H_cal gives the scores of the conformal quantile
  and the unit scales h_u (e17_dev.py:343, 357; e11_dev._floored). Both callers of times (e7_assumptions.py:635,
  e11_dev._test_times:647) see the reduced set; H_fit / H_cal are drawn by the existing rule on it.
* --fam-frac F < 1 (family size): e12_splits.install is wrapped so that the reader it puts in e7_common.gamma_masks
  is wrapped by one that returns a random subset of the stored family pool Gamma_adm (exclude_type None; the "xm" pool
  is passed through). Kept: k = min(n, max(K, ceil(F n))) masks, the first k of
  default_rng(stable_seed("e21-fam", dataset, scheme, deployment)).permutation(n), in stored order. The seed does not
  depend on F, so the subsets are nested (F = 0.25 inside F = 0.5) and the same for every quantity and base. Both
  readers of Gamma on the path (e7_assumptions.py:643, e11_dev.py:695) get the same subset. With --fold-by mask,
  e17_dev.mask_folds needs at least e11_dev.N_FOLDS = 5 masks: fewer kept masks make the deployment fail (failures.csv).
* --gbm-iter-mult M, --gbm-depth-shift D (scale GBM): e12_ours.fit_scale is wrapped; during each call
  e11_dev.GBM_PARAMS (e11_dev.py:118-119, read by fit_fold_models at e11_dev.py:444) is replaced by a copy with
  max_iter = M 200 and max_leaf_nodes = 16 2^D - 1 (7, 15, 31: one tree level less or more of a full binary tree;
  the frozen trees have max_leaf_nodes = 15 and no max_depth), and fit_fold_models is wrapped to record the fold
  models; both are put back after the call. Only GapCal's scale (fit_scale, e17_dev.py:338) changes: the GBM of
  e11_dev.run_deployment (gam_nt_global and the e11 rows) keeps the frozen trees. The same fold models predict the
  pseudo-unit side h_u and the target side h_t (e11_dev._floored), so both sides use the same trees. The frozen GBM
  stops early (HistGradientBoostingRegressor early_stopping "auto": on above 10,000 rows), so max_iter is a cap.
* --nbr-mult N (context neighbours): e11_dev.unit_neighbours and e11_dev.context_neighbours are replaced by wrappers
  whose default k is ceil(N K_FEAT) (3, 5, 10; K_FEAT = 5, e11_dev.py:114, bound as the default k at
  e11_dev.py:154, 177). run_deployment calls both without k (pseudo-units e11_dev.py:711, targets :712), so the
  feature sides of the scale model (features of the pseudo-units on the calibration times, x_t of the targets) use
  the same k; the gam_nt_global / e11 GBM rows see the same features.
* Any non-default setting also wraps e17_dev.run_one (to know the current deployment) and e10_local.write_outputs (to
  update e21_sens.json at every output write).

e21_sens.json (a --resume run merges into it and refuses another setting; an --out-dir with deploy.csv but no
e21_sens.json is refused, except with --resume for the frozen setting, whose outputs are those of e17_dev.py run and
whose file is written only at the end): the setting and its tag, per quantity the frozen and the used value with the code sites,
the replaced attributes, per deployment the calibration times drawn / used (n_fit, n_cal_half), the family masks
stored / used (and which), the neighbours and the GBM sizes of the fold models seen by the wrappers, the mean boosting
iterations per base, the failures, the sha256 of this file, of e14_sens.py and of the code of e17_dev, every command
line. The wrappers' records are checked against the rules (RuntimeError on a mismatch).

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e21_sens.py run --nbr-mult 2 --splits-dir splits/admin_fam_20261112 --data-dir data \
    --fold-by mask --out-dir runs/_e21_try_$STAMP/nbr200 --log-file runs/_e21_try_$STAMP/nbr200.log \
    --datasets aurn_pm25 --schemes cluster --deploy-start 1000 --deploy-end 1001
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_assumptions as ea
import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e12_splits as es
import e14_sens as e14
import e17_dev as e17d
from uk_gate1 import Gate1Config, stable_seed

__all__ = ["DEPTH_SHIFTS", "FAM_MIN_KEEP", "FRACS", "INFO_NAME", "ITER_MULTS", "NBR_MULTS", "SITES", "E21Patch",
           "Setting", "apply_patch", "check_resume", "fam_keep", "fam_positions", "frozen_values", "gbm_params",
           "k_feat", "main", "one_at_a_time", "parse_setting", "quantities", "select_fam"]

logger = logging.getLogger(__name__)

FRACS = (0.25, 0.5, 1.0)
ITER_MULTS = (0.5, 1.0, 2.0)
DEPTH_SHIFTS = (-1, 0, 1)
NBR_MULTS = (0.5, 1.0, 2.0)
FAM_MIN_KEEP = 3  # plan/E20_design.md section 2 item 2: at least 3 masks kept
INFO_NAME = "e21_sens.json"
FAM_SEED_TAG = "e21-fam"
VARIANT = "gam_t_global_f01"
_PATCHED_FLAG = "_e21_sens_patched"
_GBM_PARAMS_OBJ = e11.GBM_PARAMS  # the frozen dict as imported (the guard refuses a replaced or changed one)
_GBM_PARAMS_AT_IMPORT = dict(e11.GBM_PARAMS)
OPTIONS =("--cal-frac", "--fam-frac", "--gbm-iter-mult", "--gbm-depth-shift", "--nbr-mult", "--fam-min-keep")
# code sites of the frozen values (file:line -> a token that must be on that line; checked by the tests)
SITES: dict[str, tuple[tuple[str, str], ...]] = {
    "cal_times": (("uk_gate1.py:100", "n_cal_t: int = 1000"), ("uk_gate1.py:234", "int(cfg.n_cal_t * scale)"),
                  ("e7_common.py:313", "def times("), ("e7_assumptions.py:143", "HALF_FRAC = 0.5"),
                  ("e7_assumptions.py:399", "def half_columns("), ("e11_dev.py:721", "ea.half_columns(n_cal, parts)"),
                  ("e11_dev.py:722", "np.setdiff1d(np.arange(n_cal), h_fit")),
    "family": (("e12_splits.py:325", "def install("), ("e12_splits.py:382", 'rec["full" if exclude_type is None'),
               ("e7_assumptions.py:643", "ec.gamma_masks(ds, obs, cfg, parts)"),
               ("e11_dev.py:695", "ec.gamma_masks(ds, prep.obs, cfg, parts)"),
               ("e17_dev.py:316", "mask_folds(mask_u, len(masks), e11.N_FOLDS")),
    "gbm": (("e11_dev.py:118", '"max_iter": 200'), ("e11_dev.py:119", '"max_leaf_nodes": 15'),
            ("e11_dev.py:444", "HistGradientBoostingRegressor(**GBM_PARAMS"),
            ("e12_ours.py:263", "e11.fit_fold_models("), ("e17_dev.py:338", "e12o.fit_scale(")),
    "neighbours": (("e11_dev.py:114", "K_FEAT = 5"), ("e11_dev.py:154", "k: int = K_FEAT"),
                   ("e11_dev.py:177", "k: int = K_FEAT"), ("e11_dev.py:711", "unit_neighbours(ds.dist, prep.obs"),
                   ("e11_dev.py:712", "context_neighbours(ds.dist, prep.unobs, prep.obs)")),
}


# ----------------------------------------------------------------------------- the setting


@dataclass(frozen=True)
class Setting:
    """One E21 setting (the frozen values are the defaults).

    Attributes:
        cal_frac: Share G of the calibration times kept (FRACS).
        fam_frac: Share F of the family masks kept (FRACS).
        gbm_iter_mult: Factor M of the scale GBM's max_iter (ITER_MULTS).
        gbm_depth_shift: Tree levels D added to the scale GBM's trees (DEPTH_SHIFTS).
        nbr_mult: Factor N of the number of context neighbours of the features (NBR_MULTS).
        fam_min_keep: Least number of family masks kept when F < 1.
    """

    cal_frac: float = 1.0
    fam_frac: float = 1.0
    gbm_iter_mult: float = 1.0
    gbm_depth_shift: int = 0
    nbr_mult: float = 1.0
    fam_min_keep: int = FAM_MIN_KEEP

    def changed(self) -> list[str]:
        """Names of the quantities that differ from the frozen value."""
        out = []
        if self.cal_frac != 1.0:
            out.append("cal_times")
        if self.fam_frac != 1.0:
            out.append("family")
        if self.gbm_iter_mult != 1.0:
            out.append("gbm_iter")
        if self.gbm_depth_shift != 0:
            out.append("gbm_depth")
        if self.nbr_mult != 1.0:
            out.append("neighbours")
        return out

    def tag(self) -> str:
        """``frozen``, ``cal050``, ``fam025``, ``iter200``, ``depthm1``, ``nbr050`` ...; ``_min5`` for K != 3."""
        parts = []
        if self.cal_frac != 1.0:
            parts.append(f"cal{round(100 * self.cal_frac):03d}")
        if self.fam_frac != 1.0:
            parts.append(f"fam{round(100 * self.fam_frac):03d}")
        if self.gbm_iter_mult != 1.0:
            parts.append(f"iter{round(100 * self.gbm_iter_mult):03d}")
        if self.gbm_depth_shift != 0:
            parts.append(f"depth{'p' if self.gbm_depth_shift > 0 else 'm'}{abs(self.gbm_depth_shift)}")
        if self.nbr_mult != 1.0:
            parts.append(f"nbr{round(100 * self.nbr_mult):03d}")
        tag = "_".join(parts) or "frozen"
        return tag + (f"_min{self.fam_min_keep}" if self.fam_min_keep != FAM_MIN_KEEP else "")


def one_at_a_time() -> list[Setting]:
    """The frozen setting and the ten one-at-a-time settings of plan/E20_design.md section 2."""
    out = [Setting()]
    out += [Setting(cal_frac=g) for g in (0.5, 0.25)]
    out += [Setting(fam_frac=f) for f in (0.5, 0.25)]
    out += [Setting(gbm_iter_mult=m) for m in (0.5, 2.0)]
    out += [Setting(gbm_depth_shift=d) for d in (-1, 1)]
    out += [Setting(nbr_mult=n) for n in (0.5, 2.0)]
    return out


def _choice(value: str, allowed: tuple[float, ...], name: str) -> float:
    try:
        v = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} {value!r} is not a number") from exc
    ok = [a for a in allowed if math.isclose(a, v, abs_tol=1e-12)]
    if not ok:
        raise ValueError(f"{name} {value} is not one of {allowed}")
    return float(ok[0])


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


def parse_setting(argv: list[str]) -> tuple[Setting, list[str]]:
    """Remove the E21 options from argv (`--x v` or `--x=v`).

    Returns:
        (setting, remaining arguments for e17_dev.py run).

    Raises:
        ValueError: For a repeated option, a missing or disallowed value, two non-default quantities, or
            --fam-min-keep without --fam-frac < 1.
    """
    vals, rest = _strip_options(argv, OPTIONS)
    depth = _choice(vals.get("--gbm-depth-shift", "0"), tuple(float(d) for d in DEPTH_SHIFTS), "--gbm-depth-shift")
    try:
        min_keep = int(vals.get("--fam-min-keep", str(FAM_MIN_KEEP)))
    except ValueError as exc:
        raise ValueError(f"--fam-min-keep {vals['--fam-min-keep']!r} is not an integer") from exc
    s = Setting(cal_frac=_choice(vals.get("--cal-frac", "1"), FRACS, "--cal-frac"),
                fam_frac=_choice(vals.get("--fam-frac", "1"), FRACS, "--fam-frac"),
                gbm_iter_mult=_choice(vals.get("--gbm-iter-mult", "1"), ITER_MULTS, "--gbm-iter-mult"),
                gbm_depth_shift=int(depth), nbr_mult=_choice(vals.get("--nbr-mult", "1"), NBR_MULTS, "--nbr-mult"),
                fam_min_keep=min_keep)
    validate(s)
    return s, rest


def validate(s: Setting) -> None:
    """Raise ValueError unless s is a frozen or one-at-a-time setting with allowed values."""
    if (s.cal_frac not in FRACS or s.fam_frac not in FRACS or s.gbm_iter_mult not in ITER_MULTS
            or s.gbm_depth_shift not in DEPTH_SHIFTS or s.nbr_mult not in NBR_MULTS):
        raise ValueError(f"value outside the allowed sets: {s}")
    if len(s.changed()) > 1:
        raise ValueError(f"one quantity at a time (plan/E20_design.md section 2); this setting changes {s.changed()}")
    if s.fam_min_keep < 1:
        raise ValueError(f"--fam-min-keep must be >= 1, got {s.fam_min_keep}")
    if s.fam_min_keep != FAM_MIN_KEEP and s.fam_frac == 1.0:
        raise ValueError("--fam-min-keep only applies with --fam-frac < 1")


# ----------------------------------------------------------------------------- the rules


def _default_k(fn: Callable[..., Any]) -> int:
    return int(inspect.signature(fn).parameters["k"].default)


def frozen_values() -> dict[str, Any]:
    """The frozen values read from the code (module attributes and bound defaults)."""
    g = Gate1Config()
    return {"n_cal_t": int(g.n_cal_t), "n_val_t": int(g.n_val_t), "n_test_t": int(g.n_test_t),
            "half_frac": float(ea.HALF_FRAC), "gbm_params": dict(_GBM_PARAMS_AT_IMPORT),
            "gbm_max_samples": int(e11.GBM_MAX_SAMPLES), "n_folds": int(e11.N_FOLDS), "floor_q": float(e11.FLOOR_Q),
            "k_feat": int(e11.K_FEAT), "k_feat_units": _default_k(e11.unit_neighbours),
            "k_feat_targets": _default_k(e11.context_neighbours)}


def _times(mult: float, n: int) -> int:
    v = Fraction(repr(float(mult))) * n
    if v.denominator != 1:
        raise ValueError(f"{mult} x {n} is not an integer")
    return int(v)


def gbm_params(s: Setting) -> dict[str, object]:
    """GBM parameters of the scale model under s: max_iter = M max_iter_0, max_leaf_nodes = (L_0 + 1) 2^D - 1.

    Raises:
        ValueError: If the frozen max_leaf_nodes + 1 is not a power of two or the trees set max_depth.
    """
    p = dict(_GBM_PARAMS_AT_IMPORT)
    leaves0 = int(p["max_leaf_nodes"])  # type: ignore[call-overload]
    if (leaves0 + 1) & leaves0 or p.get("max_depth") is not None:
        raise ValueError(f"frozen trees {p} are not full binary trees by leaf count")
    p["max_iter"] = _times(s.gbm_iter_mult, int(p["max_iter"]))  # type: ignore[call-overload]
    p["max_leaf_nodes"] = (leaves0 + 1) * 2**s.gbm_depth_shift - 1 if s.gbm_depth_shift >= 0 else \
        (leaves0 + 1) // 2 ** (-s.gbm_depth_shift) - 1
    return p


def k_feat(s: Setting) -> int:
    """Context neighbours of the features under s: ceil(N K_FEAT) (K_FEAT = 5: 3, 5, 10)."""
    return math.ceil(Fraction(repr(float(s.nbr_mult))) * _default_k(e11.context_neighbours))


def fam_keep(n: int, frac: float, min_keep: int = FAM_MIN_KEEP) -> int:
    """Masks kept of a family of n: n at F = 1, else min(n, max(min_keep, ceil(F n)))."""
    if frac == 1.0:
        return n
    return min(n, max(min_keep, e14.n_keep(frac, n)))


def fam_positions(n: int, frac: float, min_keep: int, parts: tuple[object, ...]) -> np.ndarray:
    """Sorted positions of the kept masks: the first fam_keep of a permutation seeded by the deployment only.

    Args:
        n: Masks of the stored family pool.
        frac: Share F.
        min_keep: Least number kept.
        parts: (dataset, scheme, deployment).

    Returns:
        Sorted int64 positions (nested across F: the permutation does not depend on F).
    """
    k = fam_keep(n, frac, min_keep)
    perm = np.random.default_rng(stable_seed(FAM_SEED_TAG, *parts)).permutation(n)
    return np.sort(perm[:k]).astype(np.int64)


def select_fam(g: ec.GammaMasks, frac: float, min_keep: int, parts: tuple[object, ...]) -> ec.GammaMasks:
    """The kept part of a family pool (fam_positions), as a new GammaMasks in the stored order."""
    pos = fam_positions(len(g), frac, min_keep, parts)
    return ec.GammaMasks(masks=tuple(g.masks[k].copy() for k in pos), types=g.types[pos].copy(),
                         within=g.within[pos].copy(), fracs=g.fracs[pos].copy(), n_clusters=g.n_clusters[pos].copy())


def quantities(s: Setting) -> dict[str, dict[str, Any]]:
    """Per quantity: option, frozen value, used value, rule and code sites (for e21_sens.json and the report)."""
    fz = frozen_values()
    gp = gbm_params(s)
    sites = {k: [site for site, _tok in v] for k, v in SITES.items()}
    return {
        "cal_times": {"option": "--cal-frac", "value": s.cal_frac, "frozen": fz["n_cal_t"],
                      "used": f"ceil({s.cal_frac} n_cal) evenly spread (e14_sens uniform)" if s.cal_frac < 1
                      else "n_cal as drawn", "half_frac": fz["half_frac"], "sites": sites["cal_times"]},
        "family": {"option": "--fam-frac", "value": s.fam_frac, "frozen": "all other kept administrative units",
                   "used": (f"min(n, max({s.fam_min_keep}, ceil({s.fam_frac} n))) by stable_seed('{FAM_SEED_TAG}', "
                            "dataset, scheme, deploy)") if s.fam_frac < 1 else "all stored masks",
                   "min_keep": s.fam_min_keep, "sites": sites["family"]},
        "gbm_iter": {"option": "--gbm-iter-mult", "value": s.gbm_iter_mult,
                     "frozen": fz["gbm_params"]["max_iter"], "used": gp["max_iter"],
                     "note": "cap: HistGradientBoostingRegressor early_stopping 'auto'", "sites": sites["gbm"]},
        "gbm_depth": {"option": "--gbm-depth-shift", "value": s.gbm_depth_shift,
                      "frozen": fz["gbm_params"]["max_leaf_nodes"], "used": gp["max_leaf_nodes"],
                      "note": "max_leaf_nodes = 16 * 2^D - 1; max_depth None", "sites": sites["gbm"]},
        "neighbours": {"option": "--nbr-mult", "value": s.nbr_mult, "frozen": fz["k_feat"], "used": k_feat(s),
                       "note": "ceil(N K_FEAT), both sides", "sites": sites["neighbours"]},
    }


# ----------------------------------------------------------------------------- the patch


@dataclass
class E21Patch:
    """The replacements made by apply_patch, what the wrappers saw, and how to undo them.

    Attributes:
        setting: The setting.
        changes: Replaced attributes (module.attribute and what they do).
        seen: {"<dataset>|<scheme>|<i>": records of the wrappers}.
        current: Key of the deployment e17_dev.run_one is computing (None outside).
    """

    setting: Setting
    changes: list[str] = field(default_factory=list)
    seen: dict[str, dict[str, Any]] = field(default_factory=dict)
    current: str | None = None
    _undo: list[Callable[[], None]] = field(default_factory=list)

    def rec(self, key: str | None = None) -> dict[str, Any]:
        """The record of a deployment (default: the current one; "?" outside run_one)."""
        return self.seen.setdefault(key or self.current or "?", {})

    def restore(self) -> None:
        """Undo every replacement, last first."""
        while self._undo:
            self._undo.pop()()
        if hasattr(ec, _PATCHED_FLAG):
            delattr(ec, _PATCHED_FLAG)


def _key(ds_name: str, scheme: str, i: int) -> str:
    return f"{ds_name}|{scheme}|{int(i)}"


def _replace(patch: E21Patch, mod: Any, name: str, new: Any, what: str) -> None:
    old = getattr(mod, name)
    setattr(mod, name, new)
    patch._undo.append(lambda: setattr(mod, name, old))
    patch.changes.append(f"{mod.__name__}.{name} ({what})")


def _guard() -> None:
    """Raise RuntimeError if an attribute this module replaces is already replaced."""
    if hasattr(ec, _PATCHED_FLAG):
        raise RuntimeError("e21_sens: already applied in this process")
    for obj, mod in ((ec.times, "e7_common"), (es.install, "e12_splits"), (e12o.fit_scale, "e12_ours"),
                     (e11.fit_fold_models, "e11_dev"), (e11.unit_neighbours, "e11_dev"),
                     (e11.context_neighbours, "e11_dev"), (e17d.run_one, "e17_dev"), (e10.write_outputs, "e10_local")):
        if getattr(obj, "__module__", None) != mod or hasattr(obj, "__wrapped__"):
            raise RuntimeError(f"e21_sens guard: {mod}.{obj.__name__} is already replaced")
    if ec.gamma_masks is not es._ORIG["gamma_masks"]:
        raise RuntimeError("e21_sens guard: e7_common.gamma_masks is already replaced (install active?)")
    if e11.GBM_PARAMS is not _GBM_PARAMS_OBJ or e11.GBM_PARAMS != _GBM_PARAMS_AT_IMPORT:
        raise RuntimeError("e21_sens guard: e11_dev.GBM_PARAMS is replaced or changed since import")
    if _default_k(e11.context_neighbours) != e11.K_FEAT or _default_k(e11.unit_neighbours) != e11.K_FEAT:
        raise RuntimeError("e21_sens guard: the neighbour defaults differ from K_FEAT")


def _patch_times(patch: E21Patch, g: float) -> None:
    orig = ec.times

    @functools.wraps(orig)
    def times(ds: Any, obs: np.ndarray, scheme: str, i: int, cfg: Any = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tr, cal, val, te = orig(ds, obs, scheme, i, cfg)
        cal2 = e14.select_cal(cal, g, "uniform")
        patch.rec(_key(ds.name, scheme, i)).update(
            n_cal_drawn=int(cal.size), n_cal_used=int(cal2.size),
            cal_drawn_span=[int(cal[0]), int(cal[-1])] if cal.size else None,
            cal_used_span=[int(cal2[0]), int(cal2[-1])] if cal2.size else None)
        return tr, cal2, val, te

    _replace(patch, ec, "times", times, "ts_cal -> ceil(G n_cal) evenly spread")


def _patch_family(patch: E21Patch, f: float, min_keep: int) -> None:
    orig_install = es.install

    @functools.wraps(orig_install)
    def install(splits_dir: Path | str) -> Callable[[], None]:
        restore_reader = orig_install(splits_dir)
        reader = ec.gamma_masks

        def gamma_masks(ds: Any, obs: np.ndarray, cfg: Any, seed_parts: tuple[object, ...],
                        exclude_type: str | None = None) -> ec.GammaMasks:
            full = reader(ds, obs, cfg, seed_parts, exclude_type)
            if exclude_type is not None:
                return full
            name, scheme, i = str(seed_parts[0]), str(seed_parts[1]), int(seed_parts[2])  # type: ignore[call-overload]
            sub = select_fam(full, f, min_keep, (name, scheme, i))
            patch.rec(_key(name, scheme, i)).update(
                n_fam_stored=len(full), n_fam_used=len(sub),
                fam_kept_positions=fam_positions(len(full), f, min_keep, (name, scheme, i)).tolist())
            return sub

        ec.gamma_masks = gamma_masks

        def restore() -> None:
            ec.gamma_masks = reader
            restore_reader()

        return restore

    _replace(patch, es, "install", install, f"-> e7_common.gamma_masks: random family subset, F = {f}, K = {min_keep}")


def _patch_gbm(patch: E21Patch, params: dict[str, object]) -> None:
    orig = e12o.fit_scale

    @functools.wraps(orig)
    def fit_scale(*args: Any, **kwargs: Any) -> e12o.ScaleFit:
        saved_params, saved_fit = e11.GBM_PARAMS, e11.fit_fold_models
        models: list[Any] = []

        def fit_fold_models(x: np.ndarray, y: np.ndarray, fold: np.ndarray, n_folds: int, seed: int) -> list[Any]:
            out = saved_fit(x, y, fold, n_folds, seed)
            models.extend(out)
            return out

        e11.GBM_PARAMS, e11.fit_fold_models = dict(params), fit_fold_models
        try:
            res = orig(*args, **kwargs)
        finally:
            e11.GBM_PARAMS, e11.fit_fold_models = saved_params, saved_fit
        patch.rec().setdefault("gbm_fold_models", []).append({
            "max_iter": sorted({int(m.max_iter) for m in models}),
            "max_leaf_nodes": sorted({int(m.max_leaf_nodes) for m in models}),
            "max_depth": sorted({str(m.max_depth) for m in models}),
            "n_iter": [int(m.n_iter_) for m in models], "n_models": len(models)})
        return res

    _replace(patch, e12o, "fit_scale", fit_scale,
             f"e11_dev.GBM_PARAMS max_iter {params['max_iter']}, max_leaf_nodes {params['max_leaf_nodes']} during the call")


def _patch_neighbours(patch: E21Patch, k_new: int) -> None:
    orig_cn, orig_un = e11.context_neighbours, e11.unit_neighbours
    state = {"in_units": False}

    @functools.wraps(orig_cn)
    def context_neighbours(dist: np.ndarray, points: np.ndarray, context: np.ndarray, k: int = k_new) -> np.ndarray:
        out = orig_cn(dist, points, context, k)
        if not state["in_units"]:
            patch.rec().setdefault("k_feat_targets", []).append(int(out.shape[1]))
        return out

    @functools.wraps(orig_un)
    def unit_neighbours(dist: np.ndarray, obs: np.ndarray, masks: Any, k: int = k_new) -> np.ndarray:
        state["in_units"] = True
        try:
            out = orig_un(dist, obs, masks, k)
        finally:
            state["in_units"] = False
        patch.rec().setdefault("k_feat_units", []).append(int(out.shape[1]))
        return out

    _replace(patch, e11, "context_neighbours", context_neighbours, f"default k {k_new}")
    _replace(patch, e11, "unit_neighbours", unit_neighbours, f"default k {k_new}")


def _patch_run_one(patch: E21Patch) -> None:
    orig = e17d.run_one

    @functools.wraps(orig)
    def run_one(ds: Any, scheme: str, i: int, cfg: Any, fold_by: str = "sensor") -> Any:
        patch.current = _key(ds.name, scheme, i)
        patch.seen[patch.current] = {}
        try:
            return orig(ds, scheme, i, cfg, fold_by)
        finally:
            patch.current = None

    _replace(patch, e17d, "run_one", run_one, "records the current deployment")


def apply_patch(s: Setting) -> E21Patch:
    """Install the replacements of the module docstring (none for the frozen setting).

    Raises:
        ValueError: For a setting that validate refuses.
        RuntimeError: If an attribute to replace is already replaced (or the patch is already applied).
    """
    validate(s)
    _guard()
    patch = E21Patch(setting=s)
    if not s.changed():
        return patch
    setattr(ec, _PATCHED_FLAG, True)
    _patch_run_one(patch)
    if s.cal_frac < 1.0:
        _patch_times(patch, s.cal_frac)
    if s.fam_frac < 1.0:
        _patch_family(patch, s.fam_frac, s.fam_min_keep)
    if s.gbm_iter_mult != 1.0 or s.gbm_depth_shift != 0:
        _patch_gbm(patch, gbm_params(s))
    if s.nbr_mult != 1.0:
        _patch_neighbours(patch, k_feat(s))
    return patch


# ----------------------------------------------------------------------------- e21_sens.json


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_files() -> list[str]:
    """This file, e14_sens.py (selection helpers, compare) and the code of e17_dev (sorted)."""
    return sorted(n for n in {"e21_sens.py", "e14_sens.py", *e17d.CODE_FILES} if (_CODE_DIR / n).exists())


def _num(v: object) -> float:
    return float(v)  # type: ignore[arg-type]


class _InfoWriter:
    """Keeps e21_sens.json: the setting, per-deployment counts from the deploy rows, the splits and the wrappers."""

    def __init__(self, out_dir: Path, splits_dir: Path, patch: E21Patch, run_info: dict[str, Any]) -> None:
        self.out_dir, self.splits_dir, self.patch = out_dir, splits_dir, patch
        self.path = out_dir / INFO_NAME
        old = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.deployments: dict[str, dict[str, Any]] = dict(old.get("deployments", {}))
        self.failures: dict[str, str] = dict(old.get("failures", {}))
        self.runs: list[dict[str, Any]] = [*old.get("runs", []), run_info]
        self._stored: dict[str, int] = {}

    def stored_masks(self, name: str, scheme: str, i: int) -> int:
        """Masks of the stored family pool ("full") of a deployment."""
        key = _key(name, scheme, i)
        if key not in self._stored:
            for (n, sc), recs in es.load_splits(self.splits_dir, [name]).items():
                for j, rec in recs.items():
                    self._stored[_key(n, sc, j)] = len(rec["full"])
        return self._stored[key]

    def entry(self, r: dict[str, object], seen: dict[str, Any]) -> dict[str, Any]:
        """The e21_sens.json entry of one deploy row, checked against the rules.

        Raises:
            RuntimeError: If a count or a size seen by the wrappers differs from the rule of the setting.
        """
        s = self.patch.setting
        name, scheme, i = str(r["dataset"]), str(r["scheme"]), int(_num(r["deploy"]))
        key = _key(name, scheme, i)
        n_cal = int(_num(r["n_cal"]))
        gp = gbm_params(s)
        e = {
            "n_cal_drawn": int(seen.get("n_cal_drawn", n_cal)), "n_cal_used": n_cal,
            "n_fit": int(_num(r["n_fit"])), "n_cal_half": int(_num(r["n_cal_half"])),
            "n_fam_stored": self.stored_masks(name, scheme, i), "n_fam_used": int(_num(r["n_masks"])),
            "n_pseudo_units": int(_num(r["n_pseudo_units"])),
            "k_feat_units": seen.get("k_feat_units", [k_feat(s)]), "k_feat_targets": seen.get("k_feat_targets",
                                                                                             [k_feat(s)]),
            "gbm_max_iter": gp["max_iter"], "gbm_max_leaf_nodes": gp["max_leaf_nodes"],
            "gbm_raw_iter_mean": {b: _num(r[f"gbm_raw_iter_{b}"]) for b in e11.BASES},
            "observed_by_wrappers": sorted(seen),
        }
        for k in ("cal_drawn_span", "cal_used_span", "fam_kept_positions", "gbm_fold_models"):
            if k in seen:
                e[k] = seen[k]
        bad: list[str] = []
        if e["n_fam_used"] != fam_keep(e["n_fam_stored"], s.fam_frac, s.fam_min_keep):
            bad.append(f"family masks {e['n_fam_used']} of {e['n_fam_stored']}")
        if seen.get("n_fam_used", e["n_fam_used"]) != e["n_fam_used"]:
            bad.append(f"wrapper kept {seen['n_fam_used']} masks, deploy.csv n_masks {e['n_fam_used']}")
        if "n_cal_drawn" in seen and e14.n_keep(s.cal_frac, e["n_cal_drawn"]) != n_cal:
            bad.append(f"n_cal {n_cal} != ceil(G x {e['n_cal_drawn']})")
        if s.cal_frac < 1.0 and "n_cal_drawn" not in seen and self.patch.changes:
            bad.append("calibration times not seen by the wrapper")
        if e["n_fit"] != round(ea.HALF_FRAC * n_cal) or e["n_fit"] + e["n_cal_half"] != n_cal:
            bad.append(f"H_fit {e['n_fit']} / H_cal {e['n_cal_half']} of {n_cal}")
        if s.gbm_iter_mult != 1.0 or s.gbm_depth_shift != 0:
            fm = seen.get("gbm_fold_models", [])
            if len(fm) != len(e11.BASES) or any(
                    m["max_iter"] != [gp["max_iter"]] or m["max_leaf_nodes"] != [gp["max_leaf_nodes"]]
                    or m["n_models"] != e11.N_FOLDS or max(m["n_iter"]) > int(gp["max_iter"])  # type: ignore[call-overload]
                    for m in fm):
                bad.append(f"fold models {fm} do not have max_iter {gp['max_iter']}, leaves {gp['max_leaf_nodes']}")
        if s.nbr_mult != 1.0 and (set(e["k_feat_units"]) != {k_feat(s)} or set(e["k_feat_targets"]) != {k_feat(s)}):
            bad.append(f"neighbours units {e['k_feat_units']} targets {e['k_feat_targets']} != {k_feat(s)}")
        if bad:
            raise RuntimeError(f"e21_sens {key}: " + "; ".join(bad))
        return e

    def update(self, deploys: list[dict[str, object]], failures: list[dict[str, object]]) -> None:
        """Add the entries of the deploy rows (keep those of a resumed run) and the failures; rewrite the file."""
        for r in deploys:
            key = _key(str(r["dataset"]), str(r["scheme"]), int(_num(r["deploy"])))
            seen = self.patch.seen.get(key, {})
            if key in self.deployments and not seen:
                continue  # done by an earlier (resumed) run: keep its entry
            self.deployments[key] = self.entry(r, seen)
            self.failures.pop(key, None)
        for f in failures:
            key = _key(str(f["dataset"]), str(f["scheme"]), int(_num(f["deploy"])))
            if key not in self.deployments:
                self.failures[key] = str(f.get("error", ""))
        self.write()

    def update_from_disk(self) -> None:
        """update() from deploy.csv and failures.csv of out_dir (at the end of the run)."""
        rows: list[dict[str, object]] = []
        fails: list[dict[str, object]] = []
        if (self.out_dir / "deploy.csv").exists():
            rows = pd.read_csv(self.out_dir / "deploy.csv").to_dict("records")
        if (self.out_dir / "failures.csv").exists():
            fails = pd.read_csv(self.out_dir / "failures.csv").to_dict("records")
        self.update(rows, fails)

    def write(self) -> None:
        """Rewrite e21_sens.json (atomic); nothing before out_dir exists."""
        if not self.out_dir.is_dir():
            return
        s, p = self.patch.setting, self.patch
        info = {
            "schema": "e21_sens/1", "design": "plan/E20_design.md section 2", "variant": VARIANT,
            "setting": asdict(s), "tag": s.tag(), "changed_quantities": s.changed(), "changed": bool(p.changes),
            "changes": p.changes, "frozen": frozen_values(), "quantities": quantities(s),
            "gbm_params_used": gbm_params(s), "k_feat_used": k_feat(s), "splits_dir": str(self.splits_dir),
            "code_sha256": {n: _sha256(_CODE_DIR / n) for n in code_files()},
            "runs": self.runs, "deployments": dict(sorted(self.deployments.items())),
            "failures": dict(sorted(self.failures.items())),
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(info, indent=1, default=str))
        os.replace(tmp, self.path)

    def hook(self) -> Callable[[], None]:
        """Wrap e10_local.write_outputs (called by e17_dev._run) so that the file follows every write."""
        orig: Callable[..., None] = e10.write_outputs

        @functools.wraps(orig)
        def wrapped(out_dir: Path, targets: list[pd.DataFrame], deploys: list[dict[str, object]],
                    failures: list[dict[str, object]]) -> None:
            orig(out_dir, targets, deploys, failures)
            self.update(deploys, failures)

        e10.write_outputs = wrapped
        return lambda: setattr(e10, "write_outputs", orig)


def check_resume(out_dir: Path, s: Setting, resume: bool) -> None:
    """Refuse an --out-dir whose e21_sens.json holds another setting, any existing one without --resume, or a
    deploy.csv without e21_sens.json (allowed only with --resume for the frozen setting: e21_sens.json of a frozen
    run is written at the end, and its outputs are those of e17_dev.py run).

    Raises:
        RuntimeError: On a different setting or a directory not written by this driver.
    """
    old = out_dir / INFO_NAME
    if not old.exists():
        if (out_dir / "deploy.csv").exists() and (s.changed() or not resume):
            raise RuntimeError(f"{out_dir} holds deploy.csv but no {INFO_NAME}: not an e21_sens directory of "
                               f"setting {s.tag()} (only a frozen-setting --resume may continue it)")
        return
    prev = json.loads(old.read_text()).get("setting", {})
    if prev != asdict(s):
        raise RuntimeError(f"{old} has setting {prev}; this run has {asdict(s)}")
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


def _cmd_run(argv: list[str]) -> int:
    try:
        s, rest = parse_setting(argv)
    except ValueError as exc:
        raise SystemExit(f"e21_sens.py run: {exc}") from exc
    out_dir, splits_dir = _get_option(rest, "--out-dir"), _get_option(rest, "--splits-dir")
    if out_dir is None or splits_dir is None:
        raise SystemExit("e21_sens.py run: --out-dir and --splits-dir are required")
    check_resume(Path(out_dir), s, "--resume" in rest)
    patch = apply_patch(s)
    full = [sys.executable, "-I", str(Path(__file__).resolve()), "run", *argv]
    env = " ".join(f"{k}={os.environ.get(k)}" for k in e11.ENV_THREADS if os.environ.get(k) is not None)
    run_info = {"argv": full, "command": f"{env} {' '.join(full)}".strip(), "e17_dev_argv": ["run", *rest],
                "pid": os.getpid(), "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "platform": platform.platform()}
    writer = _InfoWriter(Path(out_dir), Path(splits_dir), patch, run_info)
    unhook = writer.hook() if patch.changes else (lambda: None)
    try:
        rc = e17d.main(["run", *rest])
        writer.update_from_disk()
    finally:
        unhook()
        patch.restore()
    return rc


# ----------------------------------------------------------------------------- compare and settings


def _cmd_compare(argv: list[str]) -> int:
    p =argparse.ArgumentParser(prog="e21_sens.py compare",
                                description="all variants of targets.csv and the non-timing columns of deploy.csv")
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = e14.compare_dirs(a.new, a.old)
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


def _flags(s: Setting) -> str:
    d = Setting()
    out = []
    for opt, attr in zip(OPTIONS, ("cal_frac", "fam_frac", "gbm_iter_mult", "gbm_depth_shift", "nbr_mult",
                                   "fam_min_keep"), strict=True):
        v = getattr(s, attr)
        if v != getattr(d, attr):
            out.append(f"{opt} {v:g}" if isinstance(v, float) else f"{opt} {v}")
    return " ".join(out)


def _cmd_settings() -> int:
    for s in one_at_a_time():
        q = quantities(s)
        sys.stdout.write(f"{s.tag():10s} {_flags(s) or '(none)':26s} max_iter {q['gbm_iter']['used']}, "
                         f"max_leaf_nodes {q['gbm_depth']['used']}, k_feat {q['neighbours']['used']}, "
                         f"cal {s.cal_frac:g}, fam {s.fam_frac:g}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    """`run | compare | settings ...` (see the module docstring).

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status (compare: 0 identical, 1 different).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("run", "compare", "settings"):
        sys.stdout.write((__doc__ or "") + "\n")
        return 0 if args and args[0] in ("-h", "--help") else 2
    if args[0] == "compare":
        return _cmd_compare(args[1:])
    if args[0] == "settings":
        return _cmd_settings()
    t0 = time.perf_counter()
    rc = _cmd_run(args[1:])
    logger.info("e21_sens run done in %.1f s", time.perf_counter() - t0)
    return rc


if __name__ == "__main__":
    sys.exit(main())
