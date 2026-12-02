"""E13-D: the three E12 drivers at another miscoverage level alpha, without changing any existing file.

Usage mirrors the drivers (plan/E13_design.md 4):
    e13_alpha.py ours  --alpha A <arguments of `code/e12_ours.py run`>
    e13_alpha.py cheap --alpha A <arguments of `code/e12_opponents.py cheap`>
    e13_alpha.py heavy --alpha A <arguments of `code/e12_opponents.py heavy`>

Every driver is written for alpha = 0.1. With --alpha 0.1 nothing is changed (the guards below only read): the
driver runs exactly as when called directly and only e13_alpha.json is added to --out-dir. Another level must be one
of e7_assumptions.ALPHAS other than 0.1 (0.05, 0.15): prepare_deployment computes the needed half-widths
(q_units, q_targets) only at those levels. apply_alpha then changes, in this process only and after import, the
following (all of them are read at call time, so no source line is rewritten; table CHANGE_SPEC):

* e7_common.E7Config -> a frozen dataclass subclass whose defaults are alpha and gate1 = Gate1Config(alpha=alpha)
  (E7Config requires cfg.alpha == cfg.gate1.alpha). Every driver builds its cfg from E7Config(); cfg.alpha feeds
  every opponent (SCP, GeoCP, OmniST, ClusterCP, CP-MDA, CondConf, LSCP-JX with beta on {0, alpha/10, ..., alpha},
  the SW family, the fx calibrators, Ours-M/PAC of the cheap and heavy groups) and the drivers' interval scores.
* e10_local.ALPHA, e11_dev.ALPHA, e12_ours.ALPHA (the rebinding `ALPHA = e10.ALPHA` is per module, so each is set);
  e11_dev.run_deployment refuses cfg.alpha != e11_dev.ALPHA, which then agree.
* Defaults bound at definition time: alpha of e10_local.coverage_and_score, e11_dev.evaluate,
  e12_ours.global_q / pooled_split_q / matched_split_q / scaled_halfwidths (e12_ours.ablation calls the first two
  and scaled_halfwidths without alpha).
* The scale models: e11_dev.GBM_PARAMS["quantile"] (a new dict) and e11_dev.SCALE_LEVEL (t_level bins) = 1 - alpha.
* Location share: uk_e7.evaluate and uk_e7_heavy.evaluate count locations with time coverage >= 0.9 (a literal);
  they are wrapped so that n_loc90 / share_loc90 (names kept) count time coverage >= 1 - alpha, recomputed from the
  per-target coverage the function returns. e10_local / e11_dev LOC_LEVEL = 1 - alpha (report functions).
* Report criteria (not used by the runs; set for code/e13_alpha_report.py): NOMINAL_MEAN = 1 - alpha - 0.01,
  NOMINAL_UPPER = 1 - alpha, LOW_DEPLOY = 1 - alpha - 0.05 in e10_local and e11_dev (now 0.89, 0.90, 0.85).
* uk_e7._load_gate1 returns None: the gate-1 identity columns compare the SCP-b IDW coverage at alpha = 0.1, so they
  are left empty (as on a machine without the gate-1 tables).

Kept (tied to delta = 0.1, or not a level): DELTA, cfg.delta, m_min = 9, HeavyConfig.m_dom = 9, LOC_TARGET = 0.88
(location share 1 - delta - 0.02 of the needed-width comparison), CP-MDA's minimum of 9 sensors, ClusterCP's
n_min, loc_cov_p10 (a distribution summary), e7_assumptions.ALPHA_MAIN (only prep.q_half, which no driver reads),
the GBM floor quantile 0.01, vario_lag_quantile and tau_quantile (geometry). See KEPT.

Guards: before anything changes, every value, default and source literal must be the one written for alpha = 0.1
(or the wrapper's assumption about the source line) and the modules must not be patched already; otherwise
RuntimeError and nothing runs. e13_alpha.json (written at the first output write and at the end) holds alpha, the
changes, the values in effect, the sha256 of this file and of the drivers' code, the full command line; a --resume
run refuses an --out-dir whose e13_alpha.json names another level.

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e13_alpha.py ours --alpha 0.05 --splits-dir splits/cloud_c9i_20261111 --data-dir data \
    --out-dir runs/_e13_alpha_dryrun_$STAMP/ours --log-file runs/_e13_alpha_dryrun_$STAMP/ours.log \
    --datasets aqi36 --schemes cluster --deploy-start 30 --deploy-end 31
    (cheap / heavy: `code/e13_alpha.py cheap --alpha 0.05 --splits-dir ... --data-dir data --out-dir ... --log-file ...
    --datasets aqi36 --schemes cluster --deploy-start 30 --deploy-end 31`, heavy adding `--method-set snap jx`)
"""

from __future__ import annotations

import dataclasses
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
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_assumptions as ea
import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_opponents as e12opp
import e12_ours as e12o
import uk_e7
import uk_e7_heavy
import uk_gate1

__all__ = ["DRIVERS", "INFO_NAME", "KEPT", "REF_ALPHA", "AlphaPatch", "Change", "apply_alpha", "derived_levels",
           "effective_values", "main", "parse_alpha", "relevel_locations"]

logger = logging.getLogger(__name__)

REF_ALPHA = 0.10  # the level every driver is written for
DRIVERS = ("ours", "cheap", "heavy")
INFO_NAME = "e13_alpha.json"
LOC_EPS = 1e-12  # tolerance of the location-share comparison in uk_e7 / uk_e7_heavy .evaluate
EVAL_LITERAL = "lc >= 0.9 - 1e-12"  # the literal threshold in both evaluate functions (twice each)
_PATCHED_FLAG = "_e13_alpha_patched"
# (function, parameter) whose default is ALPHA, bound when the function was defined.
ALPHA_DEFAULTS: tuple[tuple[ModuleType, str], ...] = (
    (e10, "coverage_and_score"), (e11, "evaluate"), (e12o, "global_q"), (e12o, "pooled_split_q"),
    (e12o, "matched_split_q"), (e12o, "scaled_halfwidths"))
KEPT: tuple[tuple[str, str], ...] = (
    ("e10_local.DELTA, e11_dev.DELTA, E7Config.delta = 0.1", "PAC level delta stays 0.1 (task)"),
    ("E7Config.m_min = 9, uk_e7_heavy.HeavyConfig.m_dom = 9", "ceil(1/delta) - 1 at delta = 0.1"),
    ("e10_local.LOC_TARGET, e11_dev.LOC_TARGET = 0.88", ("location share of the needed-width comparison, "
                                                         "1 - delta - 0.02 (delta-tied)")),
    ("uk_e7.CPMDA_MIN_SENSORS = 9", "design choice of E7 (as m >= 9 of PAC), not derived from alpha"),
    ("uk_e7_heavy.HeavyConfig.clustercp_n_min = 50", "fallback size, not a level"),
    ("loc_cov_p10 in uk_e7 / uk_e7_heavy .evaluate", "10th percentile of the location coverage (a summary)"),
    ("e7_assumptions.ALPHA_MAIN = 0.1", "only prep.q_half (and the E7 assumption tables); no E12 driver reads it"),
    ("e11_dev.FLOOR_Q = 0.01", "floor quantile of the scale predictions, not a level"),
    ("E7Config.vario_lag_quantile = 0.9, tau_quantile = 0.99", "geometry of the semivariogram and of tau"),
)


# ----------------------------------------------------------------------------- levels


def derived_levels(alpha: float) -> dict[str, float]:
    """The quantities that follow alpha (rounded to 10 decimals; at 0.1 they equal the values in the code).

    Args:
        alpha: Miscoverage level.

    Returns:
        alpha, coverage = 1 - alpha (GBM quantile, t_level quantile, location threshold), nominal_mean =
        1 - alpha - 0.01, nominal_upper = 1 - alpha, low_deploy = 1 - alpha - 0.05.
    """
    cov = round(1.0 - alpha, 10)
    return {"alpha": float(alpha), "coverage": cov, "nominal_mean": round(cov - 0.01, 10), "nominal_upper": cov,
            "low_deploy": round(cov - 0.05, 10)}


def parse_alpha(argv: list[str]) -> tuple[float, list[str]]:
    """Remove `--alpha A` / `--alpha=A` from argv and check the level.

    Args:
        argv: Arguments after the driver name.

    Returns:
        (alpha, remaining arguments).

    Raises:
        ValueError: If --alpha is missing, given twice, not a number, or not one of e7_assumptions.ALPHAS.
    """
    value: str | None = None
    rest: list[str] = []
    k = 0
    while k < len(argv):
        a = argv[k]
        if a == "--alpha" or a.startswith("--alpha="):
            if value is not None:
                raise ValueError("--alpha given twice")
            if a == "--alpha":
                if k + 1 >= len(argv):
                    raise ValueError("--alpha needs a value")
                value, k = argv[k + 1], k + 2
            else:
                value, k = a.split("=", 1)[1], k + 1
            continue
        rest.append(a)
        k += 1
    if value is None:
        raise ValueError("--alpha is required")
    try:
        alpha = float(value)
    except ValueError as exc:
        raise ValueError(f"--alpha {value!r} is not a number") from exc
    ok = [a for a in ea.ALPHAS if math.isclose(a, alpha, abs_tol=1e-12)]
    if not ok:
        raise ValueError(f"--alpha {alpha} is not one of e7_assumptions.ALPHAS {ea.ALPHAS} "
                         "(prepare_deployment computes the needed half-widths only there)")
    return float(ok[0]), rest


# ----------------------------------------------------------------------------- the patch


@dataclass(frozen=True)
class Change:
    """One change of apply_alpha.

    Attributes:
        target: What changed (module.attribute, function default, wrapped function).
        kind: constant, default, class, wrapper.
        old: Value before (repr for objects).
        new: Value after.
        why: Relation to alpha.
    """

    target: str
    kind: str
    old: Any
    new: Any
    why: str


@dataclass
class AlphaPatch:
    """The changes made by apply_alpha and how to undo them (tests)."""

    alpha: float
    changes: list[Change] = field(default_factory=list)
    _undo: list[Callable[[], None]] = field(default_factory=list)

    def restore(self) -> None:
        """Undo every change, last first."""
        while self._undo:
            self._undo.pop()()
        for m in (ec, uk_e7):
            if hasattr(m, _PATCHED_FLAG):
                delattr(m, _PATCHED_FLAG)


def _default_slot(func: Callable[..., Any], param: str) -> int:
    """Index of param in func.__defaults__ (positional parameters with a default, in order).

    Raises:
        RuntimeError: If param is not a positional parameter with a default.
    """
    pos = [p.name for p in inspect.signature(func).parameters.values()
           if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    defaults = func.__defaults__ or ()
    with_default = pos[len(pos) - len(defaults):]
    if param not in with_default:
        raise RuntimeError(f"{func.__module__}.{func.__qualname__}: {param} has no positional default")
    return with_default.index(param)


def _check_value(target: str, found: Any, expected: Any) -> None:
    """Raise unless found equals expected (the alpha = 0.1 value)."""
    if isinstance(expected, float):
        same = isinstance(found, float) and found == expected
    else:
        same = found == expected
    if not same:
        raise RuntimeError(f"e13_alpha guard: {target} is {found!r}, expected {expected!r} (the alpha = 0.1 code); "
                           "nothing was changed")


def _source_count(func: Callable[..., Any], literal: str) -> int:
    """Occurrences of literal in the source of func."""
    return inspect.getsource(func).count(literal)


def _guards() -> None:
    """Check the alpha = 0.1 state of every target (read only).

    Raises:
        RuntimeError: If a value, default or source literal differs, or the modules are already patched.
    """
    if hasattr(ec, _PATCHED_FLAG) or ec.E7Config.__module__ != "e7_common":
        raise RuntimeError("e13_alpha guard: e7_common.E7Config is already replaced")
    fields = {f.name: f for f in dataclasses.fields(ec.E7Config)}
    _check_value("E7Config.alpha default", fields["alpha"].default, REF_ALPHA)
    _check_value("E7Config.delta default", fields["delta"].default, REF_ALPHA)
    _check_value("E7Config.gate1 default_factory", fields["gate1"].default_factory, uk_gate1.Gate1Config)
    g1 = {f.name: f for f in dataclasses.fields(uk_gate1.Gate1Config)}
    _check_value("Gate1Config.alpha default", g1["alpha"].default, REF_ALPHA)
    for mod in (e10, e11, e12o):
        _check_value(f"{mod.__name__}.ALPHA", mod.ALPHA, REF_ALPHA)
    for mod in (e10, e11):
        _check_value(f"{mod.__name__}.DELTA", mod.DELTA, REF_ALPHA)
        _check_value(f"{mod.__name__}.LOC_LEVEL", mod.LOC_LEVEL, 0.9)
        _check_value(f"{mod.__name__}.NOMINAL_MEAN", mod.NOMINAL_MEAN, 0.89)
        _check_value(f"{mod.__name__}.NOMINAL_UPPER", mod.NOMINAL_UPPER, 0.90)
        _check_value(f"{mod.__name__}.LOW_DEPLOY", mod.LOW_DEPLOY, 0.85)
        _check_value(f"{mod.__name__}.LOC_TARGET", mod.LOC_TARGET, 0.88)
    _check_value("e11_dev.SCALE_LEVEL", e11.SCALE_LEVEL, 0.9)
    _check_value("e11_dev.GBM_PARAMS['quantile']", e11.GBM_PARAMS.get("quantile"), 0.9)
    _check_value("e11_dev.GBM_PARAMS['loss']", e11.GBM_PARAMS.get("loss"), "quantile")
    for mod, name in ALPHA_DEFAULTS:
        fn = getattr(mod, name)
        _check_value(f"{mod.__name__}.{name} default alpha", (fn.__defaults__ or ())[_default_slot(fn, "alpha")],
                     REF_ALPHA)
    for mod in (uk_e7, uk_e7_heavy):
        fn = mod.evaluate
        if hasattr(fn, "__wrapped__") or fn.__module__ != mod.__name__ or fn.__name__ != "evaluate":
            raise RuntimeError(f"e13_alpha guard: {mod.__name__}.evaluate is already replaced")
        n = _source_count(fn, EVAL_LITERAL)
        if n != 2 or _source_count(fn, '{prefix}n_loc90"]') != 1 or _source_count(fn, '{prefix}share_loc90"]') != 1:
            raise RuntimeError(f"e13_alpha guard: {mod.__name__}.evaluate does not have the expected location "
                               f"lines ({EVAL_LITERAL!r} found {n} times, expected 2); nothing was changed")
    if uk_e7._load_gate1.__module__ != "uk_e7":
        raise RuntimeError("e13_alpha guard: uk_e7._load_gate1 is already replaced")
    if not any(math.isclose(a, REF_ALPHA) for a in ea.ALPHAS):
        raise RuntimeError("e13_alpha guard: e7_assumptions.ALPHAS lost 0.1")


def _config_class(alpha: float) -> type:
    """A frozen subclass of e7_common.E7Config with defaults alpha and gate1 = Gate1Config(alpha=alpha)."""
    base, g1 = ec.E7Config, uk_gate1.Gate1Config

    def gate1_at_alpha() -> Any:
        return g1(alpha=alpha)

    cls = dataclasses.make_dataclass(
        "E7Config", [("alpha", float, field(default=alpha)), ("gate1", g1, field(default_factory=gate1_at_alpha))],
        bases=(base,), frozen=True, module=__name__)
    cls.__doc__ = f"e7_common.E7Config with alpha = gate1.alpha = {alpha} (code/e13_alpha.py)."
    return cls


def relevel_locations(metrics: dict[str, Any], loc_cov: np.ndarray, flag: np.ndarray, level: float) -> None:
    """Recount n_loc90 / share_loc90 of the three subsets at time coverage >= level, in place.

    The subsets are those of uk_e7.evaluate / uk_e7_heavy.evaluate: all, cal_ (not flagged), flag_; a target counts
    where it has a valid pair, i.e. where loc_cov is not NaN (the functions set NaN exactly there).

    Args:
        metrics: The metrics dict of evaluate (keys kept, values replaced).
        loc_cov: (n_t,) time coverage of every target.
        flag: (n_t,) flagged targets.
        level: Threshold (1 - alpha).
    """
    loc_cov = np.asarray(loc_cov, dtype=np.float64)
    flag = np.asarray(flag, dtype=bool)
    has = ~np.isnan(loc_cov)
    for prefix, sel in (("", np.ones(loc_cov.size, dtype=bool)), ("cal_", ~flag), ("flag_", flag)):
        lc = loc_cov[sel & has]
        metrics[f"{prefix}n_loc90"] = int(np.sum(lc >= level - LOC_EPS))
        metrics[f"{prefix}share_loc90"] = float(np.mean(lc >= level - LOC_EPS)) if lc.size else float("nan")


def _wrap_cheap_evaluate(orig: Callable[..., Any], level: float) -> Callable[..., Any]:
    @functools.wraps(orig)
    def evaluate(abs_err: np.ndarray, keep: np.ndarray, hw: np.ndarray, alpha: float, flagged: np.ndarray
                 ) -> tuple[dict[str, float], np.ndarray]:
        m, loc_cov = orig(abs_err, keep, hw, alpha, flagged)
        relevel_locations(m, loc_cov, flagged, level)
        return m, loc_cov

    return evaluate


def _wrap_heavy_evaluate(orig: Callable[..., Any], level: float) -> Callable[..., Any]:
    @functools.wraps(orig)
    def evaluate(res: Any, flag: np.ndarray, alpha: float) -> tuple[dict[str, float], np.ndarray]:
        m, loc_cov = orig(res, flag, alpha)
        relevel_locations(m, loc_cov, flag, level)
        return m, loc_cov

    return evaluate


def _no_gate1(paths: list[Path]) -> None:
    """Gate-1 tables are at alpha = 0.1: not loaded (the gate1_* columns stay empty)."""
    del paths


def apply_alpha(alpha: float) -> AlphaPatch:
    """Check the alpha = 0.1 state and, for another level, make the changes of the module docstring.

    Args:
        alpha: One of e7_assumptions.ALPHAS.

    Returns:
        AlphaPatch (no changes at alpha = 0.1).

    Raises:
        RuntimeError: If a guard fails (nothing is changed then).
        ValueError: If alpha is not one of e7_assumptions.ALPHAS.
    """
    if not any(math.isclose(a, alpha, abs_tol=1e-12) for a in ea.ALPHAS):
        raise ValueError(f"alpha {alpha} is not one of e7_assumptions.ALPHAS {ea.ALPHAS}")
    _guards()
    patch = AlphaPatch(alpha=float(alpha))
    if math.isclose(alpha, REF_ALPHA, abs_tol=1e-12):
        return patch
    lv = derived_levels(alpha)
    cov = lv["coverage"]

    def set_attr(mod: Any, name: str, new: Any, why: str, kind: str = "constant") -> None:
        old = getattr(mod, name)
        setattr(mod, name, new)
        patch._undo.append(lambda: setattr(mod, name, old))
        label = mod.__name__ if isinstance(mod, ModuleType) else getattr(mod, "__qualname__", repr(mod))
        patch.changes.append(Change(f"{label}.{name}", kind, _plain(old), _plain(new), why))

    set_attr(ec, "E7Config", _config_class(alpha), f"cfg.alpha = cfg.gate1.alpha = {alpha} for every driver",
             "class")
    setattr(ec, _PATCHED_FLAG, True)
    for mod in (e10, e11, e12o):
        set_attr(mod, "ALPHA", alpha, "module level (each module binds its own ALPHA)")
    for mod in (e10, e11):
        set_attr(mod, "LOC_LEVEL", cov, "time-coverage threshold of a location = 1 - alpha")
        set_attr(mod, "NOMINAL_MEAN", lv["nominal_mean"], "nominal: mean >= 1 - alpha - 0.01 (report)")
        set_attr(mod, "NOMINAL_UPPER", lv["nominal_upper"], "nominal: CI upper >= 1 - alpha (report)")
        set_attr(mod, "LOW_DEPLOY", lv["low_deploy"], "low deployment: coverage < 1 - alpha - 0.05 (report)")
    set_attr(e11, "SCALE_LEVEL", cov, "t_level bins: the 1 - alpha quantile")
    set_attr(e11, "GBM_PARAMS", {**e11.GBM_PARAMS, "quantile": cov}, "GBM time factor: quantile 1 - alpha")
    for mod, name in ALPHA_DEFAULTS:
        fn = getattr(mod, name)
        slot = _default_slot(fn, "alpha")
        old_d = fn.__defaults__ or ()
        new_d = (*old_d[:slot], alpha, *old_d[slot + 1:])
        fn.__defaults__ = new_d
        patch._undo.append(functools.partial(setattr, fn, "__defaults__", old_d))
        patch.changes.append(Change(f"{mod.__name__}.{name}(alpha=...)", "default", old_d[slot], alpha,
                                    "default bound at definition time"))
    set_attr(uk_e7, "evaluate", _wrap_cheap_evaluate(uk_e7.evaluate, cov),
             f"n_loc90 / share_loc90 count time coverage >= {cov} (literal 0.9 in the source)", "wrapper")
    set_attr(uk_e7_heavy, "evaluate", _wrap_heavy_evaluate(uk_e7_heavy.evaluate, cov),
             f"n_loc90 / share_loc90 count time coverage >= {cov} (literal 0.9 in the source)", "wrapper")
    set_attr(uk_e7, "_load_gate1", _no_gate1, "gate-1 identity check compares coverage at alpha = 0.1: disabled",
             "wrapper")
    setattr(uk_e7, _PATCHED_FLAG, True)
    _check_effect(alpha)
    return patch


def _plain(v: Any) -> Any:
    """JSON-friendly form of a changed value."""
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, type):
        return f"{v.__module__}.{v.__qualname__}"
    if callable(v):
        return f"{getattr(v, '__module__', '?')}.{getattr(v, '__qualname__', repr(v))}"
    return repr(v)


def effective_values() -> dict[str, Any]:
    """The level-dependent values the drivers will use, read from the modules (for e13_alpha.json and the tests)."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    out: dict[str, Any] = {
        "E7Config().alpha": cfg.alpha, "E7Config().gate1.alpha": cfg.gate1.alpha, "E7Config().delta": cfg.delta,
        "E7Config().m_min": cfg.m_min, "e11_dev.GBM_PARAMS.quantile": e11.GBM_PARAMS["quantile"],
        "e11_dev.SCALE_LEVEL": e11.SCALE_LEVEL, "e7_assumptions.alpha_tag(e11_dev.ALPHA)": ea.alpha_tag(e11.ALPHA),
        "uk_e7.evaluate": _plain(uk_e7.evaluate) + (" (wrapped)" if hasattr(uk_e7.evaluate, "__wrapped__") else ""),
        "uk_e7_heavy.evaluate": _plain(uk_e7_heavy.evaluate)
        + (" (wrapped)" if hasattr(uk_e7_heavy.evaluate, "__wrapped__") else ""),
        "uk_e7._load_gate1": _plain(uk_e7._load_gate1),
    }
    for mod in (e10, e11, e12o):
        out[f"{mod.__name__}.ALPHA"] = mod.ALPHA
    for mod in (e10, e11):
        for name in ("DELTA", "LOC_LEVEL", "LOC_TARGET", "NOMINAL_MEAN", "NOMINAL_UPPER", "LOW_DEPLOY"):
            out[f"{mod.__name__}.{name}"] = getattr(mod, name)
    for mod, name in ALPHA_DEFAULTS:
        fn = getattr(mod, name)
        out[f"{mod.__name__}.{name}(alpha=)"] = (fn.__defaults__ or ())[_default_slot(fn, "alpha")]
    return out


def _check_effect(alpha: float) -> None:
    """After the changes: the drivers' cfg and module values are at alpha.

    Raises:
        RuntimeError: If a value the drivers read is not at alpha.
    """
    v = effective_values()
    want = derived_levels(alpha)
    at_alpha = [k for k in v if k.endswith((".ALPHA", "(alpha=)")) or k in ("E7Config().alpha", "E7Config().gate1.alpha")]
    bad = [k for k in at_alpha if not math.isclose(float(v[k]), alpha)]
    bad += [k for k in ("e11_dev.GBM_PARAMS.quantile", "e11_dev.SCALE_LEVEL") if v[k] != want["coverage"]]
    if bad:
        raise RuntimeError(f"e13_alpha: not at alpha = {alpha} after the changes: {bad}")


# ----------------------------------------------------------------------------- provenance and run


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_files() -> list[str]:
    """This file, the two driver files and the code they import (sorted)."""
    names = {"e13_alpha.py", "e12_opponents.py", *e12o.CODE_FILES, *e12opp.DRIVER_CODE}
    return sorted(n for n in names if (_CODE_DIR / n).exists())


def build_info(driver: str, alpha: float, argv: list[str], patch: AlphaPatch) -> dict[str, Any]:
    """Content of e13_alpha.json."""
    env = " ".join(f"{k}={os.environ.get(k)}" for k in e11.ENV_THREADS if os.environ.get(k) is not None)
    full = [sys.executable, "-I", str(Path(__file__).resolve()), *argv]
    return {"driver": driver, "alpha": alpha, "reference_alpha": REF_ALPHA,
            "changed": bool(patch.changes), "derived_levels": derived_levels(alpha),
            "changes": [dataclasses.asdict(c) for c in patch.changes],
            "kept": [{"target": t, "why": w} for t, w in KEPT], "effective_values": effective_values(),
            "code_sha256": {n: _sha256(_CODE_DIR / n) for n in code_files()},
            "argv": full, "command": f"{env} {' '.join(full)}".strip(),
            "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "platform": platform.platform(),
            "machine": platform.machine(), "pid": os.getpid()}


class _InfoWriter:
    """Writes e13_alpha.json once the output directory exists (first output write) and again at the end."""

    def __init__(self, out_dir: Path, info: dict[str, Any]) -> None:
        self.out_dir, self.info = out_dir, info
        self.path: Path | None = None

    def write(self) -> None:
        """Write (or rewrite) the file; a resumed run into a directory that has one gets its own name."""
        if not self.out_dir.is_dir():
            return
        if self.path is None:
            self.path = self.out_dir / INFO_NAME
            if self.path.exists():
                self.path = self.out_dir / f"e13_alpha.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
            logger.info("e13_alpha: alpha = %s, %d changes (%s)", self.info["alpha"], len(self.info["changes"]),
                        self.path)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.info, indent=1, default=str))
        os.replace(tmp, self.path)

    def hook(self, module: ModuleType) -> Callable[[], None]:
        """Wrap module.write_outputs so that the file is written before the first output write; returns the undo."""
        orig: Callable[..., None] = module.write_outputs

        @functools.wraps(orig)
        def wrapped(*args: Any, **kwargs: Any) -> None:
            if self.path is None:
                self.write()
            orig(*args, **kwargs)

        module.write_outputs = wrapped
        return lambda: setattr(module, "write_outputs", orig)


def _get_option(argv: list[str], name: str) -> str | None:
    """Value of `name value` / `name=value` (last occurrence)."""
    out = None
    for k, a in enumerate(argv):
        if a == name and k + 1 < len(argv):
            out = argv[k + 1]
        elif a.startswith(name + "="):
            out = a.split("=", 1)[1]
    return out


def check_resume(out_dir: Path, alpha: float, resume: bool) -> None:
    """Refuse to resume into an output directory written at another level.

    Raises:
        RuntimeError: If out_dir/e13_alpha.json names another alpha.
    """
    old = out_dir / INFO_NAME
    if not (resume and old.exists()):
        return
    prev = json.loads(old.read_text())
    if not math.isclose(float(prev.get("alpha", float("nan"))), alpha, abs_tol=1e-12):
        raise RuntimeError(f"{old} was written at alpha = {prev.get('alpha')}; this run is at alpha = {alpha}")


def main(argv: list[str] | None = None) -> None:
    """`ours|cheap|heavy --alpha A <driver arguments>` (see the module docstring).

    Args:
        argv: Arguments (default sys.argv[1:]).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in DRIVERS:
        sys.stdout.write((__doc__ or "") + "\n")
        raise SystemExit(0 if args and args[0] in ("-h", "--help") else 2)
    driver = args[0]
    try:
        alpha, rest = parse_alpha(args[1:])
    except ValueError as exc:
        raise SystemExit(f"e13_alpha.py {driver}: {exc}") from exc
    out_dir = _get_option(rest, "--out-dir")
    if out_dir is None:
        raise SystemExit(f"e13_alpha.py {driver}: --out-dir is required")
    check_resume(Path(out_dir), alpha, "--resume" in rest)
    patch = apply_alpha(alpha)
    writer = _InfoWriter(Path(out_dir), build_info(driver, alpha, args, patch))
    module = {"ours": e10, "cheap": uk_e7, "heavy": uk_e7_heavy}[driver]
    unhook = writer.hook(module)
    try:
        if driver == "ours":
            e12o.main(["run", *rest])
        else:
            e12opp.main([driver, *rest])
        writer.write()
    finally:
        unhook()


if __name__ == "__main__":
    main()
