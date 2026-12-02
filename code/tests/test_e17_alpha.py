"""Tests of code/e17_alpha.py (code/e17_dev.py run at another level alpha). Fast, in process, no experiment:

1. Arguments: run only, --alpha required and one of e7_assumptions.ALPHAS.
2. The inventory of e17_dev.py equals SOURCE_INVENTORY (the change table still describes the file); an added 0.9
   literal, an alpha passed explicitly or a new use of ALPHA changes the inventory and the guard refuses.
3. apply_alpha(0.1) changes nothing; apply_alpha(0.05) puts e17_dev.ALPHA, the mask_weighted_q default (through
   inspect.signature) and e13_alpha's values at 0.05, keeps PHIS / O_PHIS / FLOOR_Q, refuses a second application,
   and restore() brings everything back. mask_weighted_q without alpha then equals the explicit 0.05 call.
4. Guards: e17_dev.ALPHA or the default not at 0.1 -> RuntimeError, nothing changed (e13_alpha's values included).
5. --resume into a directory written at another level (e17_alpha.json or config.json) is refused.
6. main: e17_dev.main runs with the values at 0.05, e17_alpha.json is written before the first output write and at
   the end (status done, alpha, changes, frozen check), everything is restored afterwards; at 0.1 no change.

The output identity at --alpha 0.1 and the 0.05 runs are checked by the smoke runs (code/e17_same_rows.py,
cloud/check_chunk.py), not here.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_alpha.py -q
"""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e17_alpha as a17
import e17_dev as e17

SRC = (ROOT / "code" / "e17_dev.py").read_text()


@pytest.fixture
def patch05() -> Iterator[a17.E17AlphaPatch]:
    """apply_alpha(0.05), restored afterwards."""
    p = a17.apply_alpha(0.05)
    try:
        yield p
    finally:
        p.restore()


def _mwq_default() -> float:
    return inspect.signature(e17.mask_weighted_q).parameters["alpha"].default


def _state() -> dict[str, Any]:
    return {**a17.effective_values(), "E7Config": ec.E7Config, "GBM": e11.GBM_PARAMS}


# ----------------------------------------------------------------------------- 1 arguments


def test_main_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as ex:
        a17.main(["run", "--alpha", "0.07", "--out-dir", "x"])
    assert "not one of" in str(ex.value)
    with pytest.raises(SystemExit) as ex:
        a17.main(["run", "--out-dir", "x"])
    assert "--alpha is required" in str(ex.value)
    with pytest.raises(SystemExit):
        a17.main(["compare", "--alpha", "0.05"])
    with pytest.raises(SystemExit):  # e17_dev's own parser: --out-dir etc. missing
        a17.main(["run", "--alpha", "0.05"])
    capsys.readouterr()
    assert e17.ALPHA == 0.1 and _mwq_default() == 0.1


# ----------------------------------------------------------------------------- 2 inventory


def test_inventory_matches_file() -> None:
    assert a17.source_inventory(SRC) == a17.SOURCE_INVENTORY
    flat = [k for d in a17.SOURCE_INVENTORY["floats"] for k in [d.split(":")[1]]]
    assert not {"0.9", "0.1", "0.85", "0.89", "0.95", "0.05"} & set(flat)


@pytest.mark.parametrize("old, new", [
    ("q_hcp = mask_weighted_q(s_half, mask_u, len(masks))", "q_hcp = mask_weighted_q(s_half, mask_u, len(masks), 0.1)"),
    ("e12o.global_q(s_half / h_u)", "e12o.global_q(s_half / h_u, alpha=0.1)"),
    ("nt = prep.unobs.size", "nt = prep.unobs.size\n    lvl = 0.9"),
    ("STAGES = (", "LEVEL = ALPHA\nSTAGES = ("),
    ('"floor_q_existing": e11.FLOOR_Q,', '"floor_q_existing": e11.SCALE_LEVEL,'),
])
def test_inventory_guard_refuses(old: str, new: str) -> None:
    assert SRC.count(old) == 1
    src = SRC.replace(old, new)
    assert a17.source_inventory(src) != a17.SOURCE_INVENTORY
    before = _state()
    with pytest.raises(RuntimeError, match="inventory"):
        a17.apply_alpha(0.05, source=src)
    assert _state() == before


# ----------------------------------------------------------------------------- 3 the patch


def test_alpha_01_changes_nothing() -> None:
    before = _state()
    p = a17.apply_alpha(0.1)
    assert p.all_changes == []
    assert _state() == before
    p.restore()
    assert _state() == before


def test_alpha_05_values(patch05: a17.E17AlphaPatch) -> None:
    assert e17.ALPHA == 0.05 and _mwq_default() == 0.05
    assert e11.ALPHA == e12o.ALPHA == e10.ALPHA == 0.05 and ec.E7Config().alpha == 0.05
    assert inspect.signature(e12o.scaled_halfwidths).parameters["alpha"].default == 0.05
    assert e11.GBM_PARAMS["quantile"] == 0.95
    assert e17.PHIS == (0.01, 0.25, 0.50, 0.75) and e17.O_PHIS == (0.25, 0.50, 0.75) and e11.FLOOR_Q == 0.01
    targets = [c.target for c in patch05.changes]
    assert targets == ["e17_dev.ALPHA", "e17_dev.mask_weighted_q(alpha=...)"]
    assert len(patch05.all_changes) == len(patch05.base.changes) + 2
    v = a17.effective_values()
    assert v["e7_assumptions.alpha_tag(e17_dev.ALPHA)"] == "0.05"
    with pytest.raises(RuntimeError, match="already"):
        a17.apply_alpha(0.05)


def test_restore() -> None:
    before = _state()
    p = a17.apply_alpha(0.15)
    assert e17.ALPHA == 0.15 and _mwq_default() == 0.15 and e11.GBM_PARAMS["quantile"] == 0.85
    p.restore()
    assert _state() == before
    a17.apply_alpha(0.05).restore()  # can be applied again


def test_default_acts(patch05: a17.E17AlphaPatch) -> None:
    rng = np.random.default_rng(3)
    s = rng.exponential(size=(120, 40))
    s[rng.random(s.shape) < 0.1] = np.nan
    mask = np.arange(120) % 40  # 40 masks: the atom 1/41 < 0.05
    q = e17.mask_weighted_q(s, mask, 40)
    assert np.isfinite(q)
    assert q == e17.mask_weighted_q(s, mask, 40, 0.05) != e17.mask_weighted_q(s, mask, 40, 0.1)
    assert q > e17.mask_weighted_q(s, mask, 40, 0.1)


# ----------------------------------------------------------------------------- 4 guards


@pytest.mark.parametrize("what", ["ALPHA", "default"])
def test_guard_values(what: str) -> None:
    before = _state()
    if what == "ALPHA":
        e17.ALPHA = 0.05
    else:
        e17.mask_weighted_q.__defaults__ = (0.05,)
    try:
        with pytest.raises(RuntimeError, match="expected 0.1"):
            a17.apply_alpha(0.05)
        assert ec.E7Config().alpha == 0.1 and e11.ALPHA == 0.1 and e11.GBM_PARAMS["quantile"] == 0.9
    finally:
        e17.ALPHA = 0.1
        e17.mask_weighted_q.__defaults__ = (0.1,)
    assert _state() == before


# ----------------------------------------------------------------------------- 5 resume


def test_check_resume(tmp_path: Path) -> None:
    d = tmp_path / "out"
    d.mkdir()
    a17.check_resume(d, 0.05, resume=True)  # nothing recorded
    (d / "config.json").write_text(json.dumps({"e17": {"alpha": 0.1}}))
    a17.check_resume(d, 0.1, resume=True)
    a17.check_resume(d, 0.05, resume=False)
    with pytest.raises(RuntimeError, match="alpha = 0.1"):
        a17.check_resume(d, 0.05, resume=True)
    (d / "config.json").unlink()
    (d / "e17_alpha.json").write_text(json.dumps({"alpha": 0.05}))
    a17.check_resume(d, 0.05, resume=True)
    with pytest.raises(RuntimeError, match="alpha = 0.05"):
        a17.check_resume(d, 0.1, resume=True)
    a17.check_resume(tmp_path / "missing", 0.05, resume=True)


# ----------------------------------------------------------------------------- 6 main


def _fake_e17_main(seen: dict[str, Any], out: Path) -> Any:
    def fake(argv: list[str]) -> int:
        ns = e17._parse_args(argv)
        assert ns.out_dir == out
        ns.out_dir.mkdir(parents=True)
        seen["values"] = (e17.ALPHA, _mwq_default(), ec.E7Config().alpha, e11.GBM_PARAMS["quantile"])
        seen["info_before_write"] = (out / a17.INFO_NAME).exists()
        e10.write_outputs(out, [], [], [])
        seen["info_after_write"] = json.loads((out / a17.INFO_NAME).read_text())
        return 0
    return fake


@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_main_runs(alpha: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "blk"
    seen: dict[str, Any] = {}
    calls: list[Path] = []
    monkeypatch.setattr(e17, "main", _fake_e17_main(seen, out))
    monkeypatch.setattr(e10, "write_outputs", lambda d, *_: calls.append(d))
    before = _state()
    rc = a17.main(["run", "--alpha", str(alpha), "--data-dir", "data", "--splits-dir", "s", "--out-dir", str(out),
                   "--log-file", str(tmp_path / "x.log"), "--datasets", "aurn_pm25", "--fold-by", "mask"])
    assert rc == 0 and calls == [out]
    cov = round(1 - alpha, 10)
    assert seen["values"] == (alpha, alpha, alpha, cov)
    assert not seen["info_before_write"] and seen["info_after_write"]["status"] == "running"
    info = json.loads((out / a17.INFO_NAME).read_text())
    assert info["alpha"] == alpha and info["status"] == "done"
    assert info["changed"] is (alpha != 0.1)
    assert ("e17_dev.ALPHA" in [c["target"] for c in info["changes"]]) is (alpha != 0.1)
    assert info["effective_values"]["e17_dev.ALPHA"] == alpha
    assert info["frozen"]["found"], "freeze record not distributed (README.md, Frozen records)"
    assert info["frozen"]["all_same"]
    assert {"e17_alpha.py", "e13_alpha.py", "e17_dev.py", "e12_ours.py"} <= set(info["code_sha256"])
    assert info["argv"][-1] == "mask" and "--alpha" in info["argv"]
    assert _state() == before  # restored (tests only; a real run ends the process)


def test_main_failure_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "blk"

    def boom(argv: list[str]) -> int:
        out.mkdir()
        raise ValueError("x")

    monkeypatch.setattr(e17, "main", boom)
    before = _state()
    with pytest.raises(ValueError):
        a17.main(["run", "--alpha", "0.05", "--data-dir", "d", "--splits-dir", "s", "--out-dir", str(out),
                  "--log-file", str(tmp_path / "x.log"), "--datasets", "aurn_pm25"])
    assert json.loads((out / a17.INFO_NAME).read_text())["status"] == "failed"
    assert _state() == before
