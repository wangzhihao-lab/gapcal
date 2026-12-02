"""E17 at another miscoverage level alpha: `code/e17_dev.py run` without changing any existing file.

Usage: e17_alpha.py run --alpha A <arguments of `code/e17_dev.py run`>

e17_dev.py (frozen, evidence/E17_frozen.json) and the e10/e11/e12 code under it are written for alpha = 0.1. With
--alpha 0.1 nothing is changed (the guards below only read): e17_dev.main(["run", ...]) runs exactly as when called
directly and only e17_alpha.json is added to --out-dir. Another level must be one of e7_assumptions.ALPHAS other than
0.1 (0.05, 0.15; prepare_deployment computes the needed half-widths q_targets only there). Then, in this process only
and after import:

1. code/e13_alpha.apply_alpha(alpha) (imported, not copied): E7Config (cfg.alpha, gate1.alpha), the ALPHA of
   e10_local / e11_dev / e12_ours, the defaults of e10_local.coverage_and_score, e11_dev.evaluate, e12_ours.global_q /
   pooled_split_q / matched_split_q / scaled_halfwidths, e11_dev.GBM_PARAMS["quantile"] and SCALE_LEVEL = 1 - alpha,
   location and report thresholds (see the docstring and CHANGE_SPEC of e13_alpha.py).
2. e17_dev's own (table below, from an AST inventory of e17_dev.py; every item is read at call time unless noted):

   | e17_dev.py | relation to alpha | here |
   |---|---|---|
   | ALPHA = e11.ALPHA (module constant, bound at import) | the level | change: e17_dev.ALPHA = alpha |
   | run_one: tag = ea.alpha_tag(ALPHA) -> q0 = prep.q_targets[(base, tag)] | reads ALPHA by name | follows ALPHA |
   | run_one: e11.evaluate(abs_err, keep, w, ALPHA) (coverage, width, interval score 2/alpha) | ALPHA by name | follows |
   | mask_weighted_q(..., alpha=ALPHA): default bound at definition; run_one calls it with 3 arguments (hcp_jk, gam_t_global_f01_gw) | level 1 - alpha | change __defaults__ (checked by inspect.signature) |
   | run_one: e12o.pooled_split_q(s_loo), e12o.global_q(s_half / h_u) (1 argument), e12o.scaled_halfwidths(5 arguments) | default alpha | changed by step 1 |
   | run_one: e12o.fit_scale -> e11.fit_fold_models(HistGradientBoostingRegressor(**e11.GBM_PARAMS)) | quantile 0.9 | changed by step 1 (module dict replaced) |
   | run_one: e11.run_deployment(ds, scheme, i, cfg) with cfg = E7Config() built in _run | cfg.alpha must equal e11.ALPHA | changed by step 1 |
   | _snapshot: "alpha": ALPHA, "gbm": e11.GBM_PARAMS in config.json | read at call time | follow (config.json names the level) |
   | PHIS = (0.01, 0.25, 0.50, 0.75), O_PHIS = (0.25, 0.50, 0.75) | quantiles of the floor of the scale, not levels | keep |
   | floor_quantile / _snapshot: e11.FLOOR_Q = 0.01 | floor quantile, not a level | keep (also kept by e13_alpha) |
   | phi_tag: 1e-9; mask_weighted_q: 0.0, 1.0 (weights); run_one: 0.0 (floor > 0) | numerical, not levels | keep |
   | literals 0.9, 0.1, 0.85, 0.89, 0.95, 0.05 | none in e17_dev.py (AST inventory) | nothing to change |
   | stable_seed("e12-gbm-raw", ...), stable_seed("e17-fold-mask", ...) | seeds do not contain alpha | keep (same draws as 0.1) |
   | E12_NAMES, compare_dirs, TIMING_PREFIX, STAGES, CODE_FILES | not levels | keep |

Guards (before anything changes; RuntimeError and nothing runs otherwise): e17_dev is not patched already,
e17_dev.ALPHA and the mask_weighted_q default are exactly 0.1, and the AST inventory of e17_dev.py (uses of ALPHA, of
level-like attributes of e11, float literals, argument counts of the calls that take alpha by default) equals
SOURCE_INVENTORY, i.e. the table above still describes the file; then e13_alpha's own guards. After the changes every
value above is checked at alpha (else everything is undone and RuntimeError).

e17_alpha.json (in --out-dir; written before the first output write, at the end, and on failure if the directory
exists): alpha, status, the changes, the values in effect, the kept items, the source inventory, sha256 of this file,
of e13_alpha.py and of e17_dev's code, whether e17_dev.py still has its sha256 of evidence/E17_frozen.json, and the
full command line. --resume refuses an --out-dir whose e17_alpha.json (or e17_alpha.resume_*.json, or config.json /
config.resume_*.json "e17".alpha) names another level.

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e17_alpha.py run --alpha 0.05 --splits-dir splits/admin_fam_20261112 --data-dir data \
    --fold-by mask --out-dir runs/_e17_alpha_try_$STAMP/aurn_pm25_cluster_1000_1001 \
    --log-file runs/_e17_alpha_try_$STAMP/aurn_pm25_cluster_1000_1001.log \
    --datasets aurn_pm25 --schemes cluster --deploy-start 1000 --deploy-end 1001
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import datetime as dt
import functools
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

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_assumptions as ea
import e10_local as e10
import e13_alpha as e13
import e17_dev as e17

__all__ = ["E17_KEPT", "INFO_NAME", "SOURCE_INVENTORY", "E17AlphaPatch", "apply_alpha", "check_resume",
           "effective_values", "main", "source_inventory"]

logger = logging.getLogger(__name__)

REF_ALPHA = e13.REF_ALPHA
INFO_NAME = "e17_alpha.json"
_PATCHED_FLAG = "_e17_alpha_patched"
FROZEN_JSON = _CODE_DIR.parent / "evidence" / "E17_frozen.json"
# e11 attributes that are levels or tied to levels; their reads in e17_dev.py are inventoried
LEVEL_ATTRS = ("ALPHA", "GBM_PARAMS", "SCALE_LEVEL", "LOC_LEVEL", "NOMINAL_MEAN", "NOMINAL_UPPER", "LOW_DEPLOY",
               "LOC_TARGET", "FLOOR_Q", "DELTA")
# calls whose alpha is a default (or which take alpha positionally): (function, positional args, keywords)
ALPHA_CALLS = ("mask_weighted_q", "global_q", "pooled_split_q", "matched_split_q", "scaled_halfwidths", "evaluate",
               "_weighted_quantile_with_atom", "ours_m", "ours_m_batch", "fit_scale")

# The inventory of e17_dev.py the table of the docstring was written from (frozen sha256 0372b386...).
SOURCE_INVENTORY: dict[str, dict[str, int]] = {
    "alpha_names": {"<module>:Store": 1, "mask_weighted_q:Load": 1, "run_one:Load": 2, "_snapshot:Load": 1},
    "level_attrs": {"<module>:ALPHA": 1, "floor_quantile:FLOOR_Q": 3, "_snapshot:FLOOR_Q": 1,
                    "_snapshot:GBM_PARAMS": 1},
    "floats": {"<module>:0.01": 1, "<module>:0.25": 2, "<module>:0.5": 2, "<module>:0.75": 2,
               "mask_weighted_q:0.0": 1, "mask_weighted_q:1.0": 3, "phi_tag:1e-09": 1, "run_one:0.0": 1},
    "calls": {"mask_weighted_q:eo._weighted_quantile_with_atom:3:": 1, "run_one:e12o.fit_scale:10:": 1,
              "run_one:mask_weighted_q:3:": 2, "run_one:e12o.scaled_halfwidths:5:": 4, "run_one:e11.evaluate:4:": 1,
              "run_one:e12o.pooled_split_q:1:": 1, "run_one:e12o.global_q:1:": 1},
}

E17_KEPT: tuple[tuple[str, str], ...] = (
    ("e17_dev.PHIS = (0.01, 0.25, 0.50, 0.75), O_PHIS = (0.25, 0.50, 0.75)",
     "quantiles of the floor of the time scale (plan/E17_design.md 2, 2.1), not levels"),
    ("e11_dev.FLOOR_Q = 0.01 (floor_quantile, ScaleFit.floor)", "floor quantile, not a level"),
    ("stable_seed('e12-gbm-raw', ...), stable_seed('e17-fold-mask', ...)", "seeds do not depend on alpha"),
    ("phi_tag tolerance 1e-9; mask_weighted_q weights 0.0, 1.0", "numerical constants"),
)


# ----------------------------------------------------------------------------- source inventory


def source_inventory(source: str) -> dict[str, dict[str, int]]:
    """Level-related items of e17_dev.py's source, by enclosing top-level function.

    Args:
        source: Python source text.

    Returns:
        {"alpha_names": uses of the name ALPHA ("func:Load|Store"), "level_attrs": attribute reads of LEVEL_ATTRS
        ("func:ATTR"), "floats": float literals ("func:value"), "calls": calls of ALPHA_CALLS
        ("func:callee:n_positional:keywords")}, each a count.
    """
    tree = ast.parse(source)
    parent: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    def enclosing(node: ast.AST) -> str:
        while node in parent:
            node = parent[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return "<module>"

    out: dict[str, collections.Counter[str]] = {k: collections.Counter() for k in SOURCE_INVENTORY}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "ALPHA":
            out["alpha_names"][f"{enclosing(node)}:{type(node.ctx).__name__}"] += 1
        elif isinstance(node, ast.Attribute) and node.attr in LEVEL_ATTRS:
            out["level_attrs"][f"{enclosing(node)}:{node.attr}"] += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            out["floats"][f"{enclosing(node)}:{node.value!r}"] += 1
        elif isinstance(node, ast.Call):
            callee = ast.unparse(node.func)
            if callee.split(".")[-1] in ALPHA_CALLS:
                kws = ",".join(sorted(str(k.arg) for k in node.keywords))
                out["calls"][f"{enclosing(node)}:{callee}:{len(node.args)}:{kws}"] += 1
    return {k: dict(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- the patch


@dataclass
class E17AlphaPatch:
    """The changes of apply_alpha: those of e13_alpha and e17_dev's own, and how to undo them (tests)."""

    alpha: float
    base: e13.AlphaPatch
    changes: list[e13.Change] = field(default_factory=list)
    _undo: list[Callable[[], None]] = field(default_factory=list)

    @property
    def all_changes(self) -> list[e13.Change]:
        """e13_alpha's changes, then e17_dev's."""
        return [*self.base.changes, *self.changes]

    def restore(self) -> None:
        """Undo e17_dev's changes, then e13_alpha's."""
        while self._undo:
            self._undo.pop()()
        if hasattr(e17, _PATCHED_FLAG):
            delattr(e17, _PATCHED_FLAG)
        self.base.restore()


def _mwq_default() -> Any:
    fn = e17.mask_weighted_q
    return (fn.__defaults__ or ())[e13._default_slot(fn, "alpha")]


def _guards(source: str | None = None) -> None:
    """Check the alpha = 0.1 state of e17_dev (read only).

    Args:
        source: Source of e17_dev.py (default: the file of the imported module).

    Raises:
        RuntimeError: If e17_dev is patched already, a value is not the alpha = 0.1 one, or the source inventory differs.
    """
    if hasattr(e17, _PATCHED_FLAG):
        raise RuntimeError("e17_alpha guard: e17_dev is already patched")
    e13._check_value("e17_dev.ALPHA", e17.ALPHA, REF_ALPHA)
    e13._check_value("e17_dev.mask_weighted_q default alpha", _mwq_default(), REF_ALPHA)
    e13._check_value("signature of e17_dev.mask_weighted_q (alpha)",
                     inspect.signature(e17.mask_weighted_q).parameters["alpha"].default, REF_ALPHA)
    src = Path(inspect.getsourcefile(e17) or "").read_text() if source is None else source
    inv = source_inventory(src)
    if inv != SOURCE_INVENTORY:
        diff = {k: {"found": inv[k], "expected": SOURCE_INVENTORY[k]} for k in SOURCE_INVENTORY
                if inv[k] != SOURCE_INVENTORY[k]}
        raise RuntimeError(f"e17_alpha guard: e17_dev.py's level-related source differs from the inventory the "
                           f"change table was written from: {diff}; nothing was changed")


def effective_values() -> dict[str, Any]:
    """The level-dependent values e17_dev will use (e13_alpha's plus e17_dev's own)."""
    out = e13.effective_values()
    out.update({"e17_dev.ALPHA": e17.ALPHA,
                "e17_dev.mask_weighted_q(alpha=)": inspect.signature(e17.mask_weighted_q).parameters["alpha"].default,
                "e7_assumptions.alpha_tag(e17_dev.ALPHA)": ea.alpha_tag(e17.ALPHA),
                "e17_dev.PHIS": list(e17.PHIS), "e17_dev.O_PHIS": list(e17.O_PHIS)})
    return out


def _check_effect(alpha: float) -> None:
    """After the changes: e17_dev's values are at alpha.

    Raises:
        RuntimeError: If one is not.
    """
    v = effective_values()
    bad = [k for k in ("e17_dev.ALPHA", "e17_dev.mask_weighted_q(alpha=)") if not math.isclose(float(v[k]), alpha)]
    if v["e7_assumptions.alpha_tag(e17_dev.ALPHA)"] != ea.alpha_tag(alpha):
        bad.append("alpha_tag")
    if bad:
        raise RuntimeError(f"e17_alpha: not at alpha = {alpha} after the changes: {bad}")


def apply_alpha(alpha: float, source: str | None = None) -> E17AlphaPatch:
    """Check the alpha = 0.1 state and, for another level, make the changes of the module docstring.

    Args:
        alpha: One of e7_assumptions.ALPHAS.
        source: Source of e17_dev.py for the inventory guard (tests; default the module's file).

    Returns:
        E17AlphaPatch (no changes at alpha = 0.1).

    Raises:
        RuntimeError: If a guard fails (nothing is changed then) or a value is not at alpha afterwards (undone).
        ValueError: If alpha is not one of e7_assumptions.ALPHAS.
    """
    if not any(math.isclose(a, alpha, abs_tol=1e-12) for a in ea.ALPHAS):
        raise ValueError(f"alpha {alpha} is not one of e7_assumptions.ALPHAS {ea.ALPHAS}")
    _guards(source)
    base = e13.apply_alpha(alpha)  # its own guards first; no change at 0.1
    patch = E17AlphaPatch(alpha=float(alpha), base=base)
    if math.isclose(alpha, REF_ALPHA, abs_tol=1e-12):
        return patch
    try:
        old_alpha = e17.ALPHA
        e17.ALPHA = alpha
        patch._undo.append(lambda: setattr(e17, "ALPHA", old_alpha))
        patch.changes.append(e13.Change("e17_dev.ALPHA", "constant", old_alpha, alpha,
                                        "module level (e17_dev binds its own ALPHA = e11.ALPHA at import)"))
        fn = e17.mask_weighted_q
        slot = e13._default_slot(fn, "alpha")
        old_d = fn.__defaults__ or ()
        fn.__defaults__ = (*old_d[:slot], alpha, *old_d[slot + 1:])
        patch._undo.append(functools.partial(setattr, fn, "__defaults__", old_d))
        patch.changes.append(e13.Change("e17_dev.mask_weighted_q(alpha=...)", "default", old_d[slot], alpha,
                                        "default bound at definition time (hcp_jk, gam_t_global_f01_gw)"))
        setattr(e17, _PATCHED_FLAG, True)
        _check_effect(alpha)
    except BaseException:
        patch.restore()
        raise
    return patch


# ----------------------------------------------------------------------------- provenance and run


def code_files() -> list[str]:
    """This file, e13_alpha.py and e17_dev's code files (sorted, existing)."""
    names = {"e17_alpha.py", "e13_alpha.py", *e17.CODE_FILES}
    return sorted(n for n in names if (_CODE_DIR / n).exists())


def frozen_check() -> dict[str, Any]:
    """Whether the code files recorded in evidence/E17_frozen.json still have their sha256 (read only)."""
    if not FROZEN_JSON.is_file():
        return {"file": str(FROZEN_JSON), "found": False}
    rec = json.loads(FROZEN_JSON.read_text()).get("files", {}).get("code", [])
    root = _CODE_DIR.parent
    same = {r["path"]: (root / r["path"]).is_file() and e13._sha256(root / r["path"]) == r["sha256"] for r in rec}
    return {"file": "evidence/E17_frozen.json", "found": True, "same_sha256": same, "all_same": all(same.values())}


def build_info(alpha: float, argv: list[str], patch: E17AlphaPatch) -> dict[str, Any]:
    """Content of e17_alpha.json (status "running")."""
    env = " ".join(f"{k}={os.environ.get(k)}" for k in e17.e11.ENV_THREADS if os.environ.get(k) is not None)
    full = [sys.executable, "-I", str(Path(__file__).resolve()), *argv]
    return {"driver": "e17_dev run", "alpha": alpha, "reference_alpha": REF_ALPHA, "status": "running",
            "changed": bool(patch.all_changes), "derived_levels": e13.derived_levels(alpha),
            "changes": [dataclasses.asdict(c) for c in patch.all_changes],
            "kept": [{"target": t, "why": w} for t, w in (*e13.KEPT, *E17_KEPT)],
            "effective_values": effective_values(), "e17_dev_source_inventory": SOURCE_INVENTORY,
            "code_sha256": {n: e13._sha256(_CODE_DIR / n) for n in code_files()}, "frozen": frozen_check(),
            "argv": full, "command": f"{env} {' '.join(full)}".strip(),
            "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "platform": platform.platform(),
            "machine": platform.machine(), "pid": os.getpid()}


class InfoWriter:
    """Writes e17_alpha.json once --out-dir exists (before the first output write), at the end and on failure."""

    def __init__(self, out_dir: Path, info: dict[str, Any]) -> None:
        self.out_dir, self.info = out_dir, info
        self.path: Path | None = None

    def write(self, status: str | None = None) -> None:
        """Write (or rewrite) the file; a resumed run into a directory that has one gets its own name.

        Args:
            status: New status (running, done, failed); None keeps it.
        """
        if status is not None:
            self.info["status"] = status
        if not self.out_dir.is_dir():
            return
        if self.path is None:
            self.path = self.out_dir / INFO_NAME
            if self.path.exists():
                self.path = self.out_dir / f"e17_alpha.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
            logger.info("e17_alpha: alpha = %s, %d changes (%s)", self.info["alpha"], len(self.info["changes"]),
                        self.path)
        self.info["written"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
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


def _recorded_alphas(out_dir: Path) -> list[tuple[Path, float]]:
    """Levels recorded in out_dir: e17_alpha*.json "alpha" and config*.json "e17"."alpha"."""
    found: list[tuple[Path, float]] = []
    for p in sorted(out_dir.glob("e17_alpha*.json")):
        found.append((p, float(json.loads(p.read_text()).get("alpha", float("nan")))))
    for p in sorted(out_dir.glob("config*.json")):
        a = json.loads(p.read_text()).get("e17", {}).get("alpha")
        if a is not None:
            found.append((p, float(a)))
    return found


def check_resume(out_dir: Path, alpha: float, resume: bool) -> None:
    """Refuse to resume into an output directory written at another level.

    Raises:
        RuntimeError: If a level recorded in out_dir differs from alpha.
    """
    if not resume or not out_dir.is_dir():
        return
    for p, a in _recorded_alphas(out_dir):
        if not math.isclose(a, alpha, abs_tol=1e-12):
            raise RuntimeError(f"{p} was written at alpha = {a}; this run is at alpha = {alpha}")


def main(argv: list[str] | None = None) -> int:
    """`run --alpha A <e17_dev.py run arguments>` (see the module docstring).

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        e17_dev.main's exit status.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] != "run":
        sys.stdout.write((__doc__ or "") + "\n")
        raise SystemExit(0 if args and args[0] in ("-h", "--help") else 2)
    try:
        alpha, rest = e13.parse_alpha(args[1:])
    except ValueError as exc:
        raise SystemExit(f"e17_alpha.py run: {exc}") from exc
    ns = e17._parse_args(["run", *rest])  # exactly as e17_dev parses them (exits on bad arguments)
    check_resume(ns.out_dir, alpha, bool(ns.resume))
    patch = apply_alpha(alpha)
    writer = InfoWriter(ns.out_dir, build_info(alpha, args, patch))
    unhook = writer.hook(e10)
    status = "failed"
    try:
        rc = e17.main(["run", *rest])
        status = "done"
        return rc
    finally:
        writer.write(status)
        unhook()
        patch.restore()


if __name__ == "__main__":
    sys.exit(main())
