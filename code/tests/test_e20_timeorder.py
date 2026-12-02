"""Tests of code/e20_timeorder.py (calibration times before test times, plan/E20_design.md 1.2). Fast, synthetic data
only (no experiment, no data file).

1. Formulas: f_cut (exact fraction, half to even), r_counts (calibration min(n_cal, block), validation the rest up to
   n_val), cal_test_blocks, block_edges, frozen_counts, e20_seed.
2. Rule F, rule R (every block 2..6) and rule L (every block 3..6) through the patched e7_common.times on a synthetic
   dataset: counts, membership in E and in the blocks, an empty validation set, disjoint sets, order (max calibration
   / validation < min test), reproducible, ts_train the frozen array, the frozen generator untouched, different
   blocks give different draws, L calibrates on block 1 for every test block.
3. Scaling with few eligible times (frozen counts scaled; F uses them, R and L take the minimum with the block); an
   empty calibration or test block raises ValueError and is recorded.
4. apply_timeorder("frozen") replaces nothing; restore(); a second application is refused; check_order raises
   TimeOrderError; the q0_half_columns cap.
5. parse_run; InfoWriter and check_resume; compare_dirs / compare_verdict and check_dirs on small directories.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e20_timeorder.py -q
"""

from __future__ import annotations

import dataclasses
import json
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import e7_assumptions as ea
import e7_common as ec
import e20_timeorder as et
import uk_gate1

NAME = "e20synth"
N_T, N_S = 600, 12
GCFG = uk_gate1.Gate1Config(n_train_t=40, n_cal_t=60, n_val_t=30, n_test_t=120)
CFG = dataclasses.replace(ec.E7Config(), gate1=GCFG)
OBS = np.arange(2, N_S)


@pytest.fixture(autouse=True)
def _train_frac(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(uk_gate1.TRAIN_FRAC, NAME, 0.5)


@pytest.fixture()
def restore_all() -> Any:
    """Undo every patch a test leaves behind."""
    patches: list[et.TimePatch] = []
    yield patches
    for p in patches:
        p.restore()
    assert et._is_original(ec.times, "e7_common") and et._is_original(ea.q0_half_columns, "e7_assumptions")


def make_ds(valid: np.ndarray | None = None) -> SimpleNamespace:
    """Synthetic dataset: every reading valid unless a validity mask is given."""
    v = np.ones((N_T, N_S), dtype=bool) if valid is None else valid
    return SimpleNamespace(name=NAME, values=np.zeros((N_T, N_S), dtype=np.float32), valid=v)


def few_eligible_valid(seed: int = 3, keep: float = 0.4) -> np.ndarray:
    """Validity with about `keep` of the evaluation-window times eligible (O all invalid at the others)."""
    v = np.ones((N_T, N_S), dtype=bool)
    rng = np.random.default_rng(seed)
    off = 300 + np.flatnonzero(rng.random(N_T - 300) > keep)
    v[np.ix_(off, OBS)] = False
    return v


def patched(rule: str, block: int | None, sink: list[et.TimePatch]) -> et.TimePatch:
    p = et.apply_timeorder(rule, block)
    sink.append(p)
    return p


# ----------------------------------------------------------------------------- 1. formulas


def test_f_cut_r_counts_edges() -> None:
    assert et.f_cut(4380, 1000, 500, 2000) == round(Fraction(4380 * 1500, 3500)) == 1877
    assert et.f_cut(7, 1, 0, 1) == 4  # 3.5 -> 4 (half to even)
    assert et.f_cut(5, 1, 0, 1) == 2  # 2.5 -> 2 (half to even)
    assert et.r_counts(730, 731, 1000, 500, 2000) == (730, 0, 400)  # the whole block calibrates, no validation
    assert et.r_counts(732, 732, 1000, 500, 2000) == (732, 0, 400)
    assert et.r_counts(2000, 300, 1000, 500, 2000) == (1000, 500, 300)
    assert et.r_counts(800, 300, 571, 285, 1142) == (571, 229, 228)  # scaled counts: validation = the rest, <= n_val
    assert et.r_counts(2, 10, 3, 1, 7) == (2, 0, 1)  # 7 // 5 = 1
    assert et.r_counts(0, 10, 3, 1, 7) == (0, 0, 1)
    with pytest.raises(ValueError):
        et.r_counts(-1, 10, 3, 1, 7)
    assert et.cal_test_blocks("R", 2) == (1, 2) and et.cal_test_blocks("R", 6) == (5, 6)
    assert et.cal_test_blocks("L", 4) == (1, 4) and et.cal_test_blocks("L", 6) == (1, 6)
    for rule, b in (("R", 1), ("R", 7), ("L", 2), ("L", 7), ("F", 3)):
        with pytest.raises(ValueError):
            et.cal_test_blocks(rule, b)
    e = et.block_edges(4392, 8784)
    assert e.tolist() == [4392 + 732 * k for k in range(7)]
    e2 = et.block_edges(10, 23)
    assert e2[0] == 10 and e2[-1] == 23 and np.all(np.diff(e2) >= 2)
    with pytest.raises(ValueError):
        et.block_edges(10, 14)
    assert et.frozen_counts(4380, uk_gate1.Gate1Config()) == (1000, 500, 2000)
    assert et.frozen_counts(1750, uk_gate1.Gate1Config()) == (500, 250, 1000)


def test_seed() -> None:
    assert et.e20_seed("R", 2, "aurn_pm25", "cluster", 1000) == uk_gate1.stable_seed(
        "e20-time", "R", 2, "aurn_pm25", "cluster", 1000)
    seeds = {et.e20_seed(r, b, NAME, "cluster", 1) for r, b in [("F", 0), *[("R", b) for b in et.R_BLOCKS],
                                                                  *[("L", b) for b in et.L_BLOCKS]]}
    assert len(seeds) == 10
    assert et.e20_seed("L", 4, NAME, "cluster", 1) == uk_gate1.stable_seed("e20-time", "L", 4, NAME, "cluster", 1)
    assert et.e20_seed("F", 0, NAME, "cluster", 1) != uk_gate1.stable_seed("gate1-run", NAME, "cluster", 1)


# ----------------------------------------------------------------------------- 2. rules F and R


def test_rule_f(restore_all: list[et.TimePatch]) -> None:
    ds = make_ds()
    frozen = ec.times(ds, OBS, "cluster", 7, CFG)
    p = patched("F", None, restore_all)
    tr, cal, val, te = ec.times(ds, OBS, "cluster", 7, CFG)
    assert tr is not None and np.array_equal(tr, frozen[0])
    assert (cal.size, val.size, te.size) == (frozen[1].size, frozen[2].size, frozen[3].size) == (60, 30, 120)
    pool = et.eval_pool(ds, OBS, GCFG)
    cut = et.f_cut(pool.eligible.size, 60, 30, 120)
    front_last = pool.eligible[cut - 1]
    assert cal.max() <= front_last < te.min() and val.max() <= front_last
    assert max(cal.max(), val.max()) < te.min()
    assert np.unique(np.concatenate([cal, val, te])).size == 210
    for a in (cal, val, te):
        assert np.all(np.diff(a) > 0) and np.isin(a, pool.eligible).all() and a.dtype == np.int64
    again = ec.times(ds, OBS, "cluster", 7, CFG)
    assert all(np.array_equal(x, y) for x, y in zip((tr, cal, val, te), again, strict=True))
    rec = p.seen[f"{NAME}|cluster|7"]
    assert rec["calls"] == 2 and rec["order"]["ok"] and rec["block"] == 0 and rec["rule_detail"]["p"] == cut
    assert rec["times"]["train"] == rec["frozen_times"]["train"]
    assert rec["times"]["test"]["n"] == 120 and rec["frozen_counts"] == {"cal": 60, "val": 30, "test": 120}
    p.restore()
    after = ec.times(ds, OBS, "cluster", 7, CFG)  # the frozen stream is unchanged by the patch
    assert all(np.array_equal(x, y) for x, y in zip(frozen, after, strict=True))


@pytest.mark.parametrize("block", et.R_BLOCKS)
def test_rule_r(block: int, restore_all: list[et.TimePatch]) -> None:
    ds = make_ds()
    frozen = ec.times(ds, OBS, "cluster", 3, CFG)
    p = patched("R", block, restore_all)
    tr, cal, val, te = ec.times(ds, OBS, "cluster", 3, CFG)
    edges = et.block_edges(300, N_T)
    assert np.array_equal(tr, frozen[0])
    # every eligible time of block b-1 calibrates (50 <= n_cal = 60), no validation time is left; 120 // 5 test
    assert (cal.size, val.size, te.size) == (50, 0, 24)
    assert np.array_equal(cal, np.arange(edges[block - 2], edges[block - 1]))
    assert val.dtype == np.int64 and val.shape == (0,)
    assert np.all((te >= edges[block - 1]) & (te < edges[block]))
    assert cal.max() < te.min()
    again = ec.times(ds, OBS, "cluster", 3, CFG)
    assert all(np.array_equal(x, y) for x, y in zip((tr, cal, val, te), again, strict=True))
    rec = p.seen[f"{NAME}|cluster|3"]
    assert rec["rule_detail"]["cal_block"] == [int(edges[block - 2]), int(edges[block - 1])]
    assert rec["rule_detail"]["cal_block_index"] == block - 1 and rec["rule_detail"]["test_block_index"] == block
    assert rec["times"]["val"] == {"n": 0, "first": None, "last": None, "sha256": et._sha(np.array([], np.int64))}
    assert rec["order"]["ok"] and rec["order"]["max_cal_val"] == int(cal.max())
    assert rec["seed"] == et.e20_seed("R", block, NAME, "cluster", 3)


@pytest.mark.parametrize("block", et.L_BLOCKS)
def test_rule_l(block: int, restore_all: list[et.TimePatch]) -> None:
    ds = make_ds()
    frozen = ec.times(ds, OBS, "cluster", 3, CFG)
    p = patched("L", block, restore_all)
    tr, cal, val, te = ec.times(ds, OBS, "cluster", 3, CFG)
    edges = et.block_edges(300, N_T)
    assert np.array_equal(tr, frozen[0])
    assert (cal.size, val.size, te.size) == (50, 0, 24)
    assert np.array_equal(cal, np.arange(edges[0], edges[1]))  # block 1, whatever the test block
    assert np.all((te >= edges[block - 1]) & (te < edges[block])) and cal.max() < te.min()
    rec = p.seen[f"{NAME}|cluster|3"]
    assert rec["rule"] == "L" and rec["block"] == block and rec["seed_parts"][1] == "L"
    assert rec["rule_detail"]["cal_block_index"] == 1 and rec["rule_detail"]["test_block_index"] == block
    assert rec["seed"] == et.e20_seed("L", block, NAME, "cluster", 3) != et.e20_seed("R", block, NAME, "cluster", 3)


def test_r_l_with_validation(restore_all: list[et.TimePatch]) -> None:
    """n_cal below the block size: calibration n_cal times, validation the rest up to n_val, all from one block."""
    cfg = dataclasses.replace(ec.E7Config(), gate1=dataclasses.replace(GCFG, n_cal_t=30, n_val_t=12))
    ds = make_ds()
    edges = et.block_edges(300, N_T)
    for rule, block, c in (("R", 3, 2), ("L", 5, 1)):
        p = patched(rule, block, restore_all)
        _tr, cal, val, te = ec.times(ds, OBS, "cluster", 8, cfg)
        assert (cal.size, val.size, te.size) == (30, 12, 24)
        cv = np.concatenate([cal, val])
        assert np.unique(cv).size == 42 and np.all((cv >= edges[c - 1]) & (cv < edges[c]))
        assert max(cal.max(), val.max()) < te.min()
        p.restore()


def test_r_blocks_differ(restore_all: list[et.TimePatch]) -> None:
    ds = make_ds()
    tests = []
    for b in et.R_BLOCKS:
        p = patched("R", b, restore_all)
        tests.append(ec.times(ds, OBS, "cluster", 0, CFG)[3])
        p.restore()
    assert all(tests[k][-1] < tests[k + 1][0] for k in range(len(tests) - 1))
    l_tests = []
    for b in et.L_BLOCKS:
        p = patched("L", b, restore_all)
        l_tests.append(ec.times(ds, OBS, "cluster", 0, CFG))
        p.restore()
    assert all(np.array_equal(x[1], l_tests[0][1]) for x in l_tests)  # one calibration set (block 1 in full)
    assert all(l_tests[k][3][-1] < l_tests[k + 1][3][0] for k in range(len(l_tests) - 1))
    assert not np.array_equal(l_tests[1][3], tests[2])  # L 4 and R 4 test on block 4 with different seeds


# ----------------------------------------------------------------------------- 3. few eligible times


def test_scaling_few_eligible(restore_all: list[et.TimePatch]) -> None:
    ds = make_ds(few_eligible_valid())
    pool = et.eval_pool(ds, OBS, GCFG)
    assert pool.eligible.size < 210
    n_cal, n_val, n_test = et.frozen_counts(pool.eligible.size, GCFG)
    frozen = ec.times(ds, OBS, "cluster", 5, CFG)
    assert (frozen[1].size, frozen[2].size, frozen[3].size) == (n_cal, n_val, n_test) and n_cal < 60
    patched("F", None, restore_all)
    _tr, cal, val, te = ec.times(ds, OBS, "cluster", 5, CFG)
    assert (cal.size, val.size, te.size) == (n_cal, n_val, n_test)
    assert max(cal.max(), val.max()) < te.min()
    restore_all[-1].restore()
    edges = et.block_edges(300, N_T)
    for rule, blocks in (("R", et.R_BLOCKS), ("L", et.L_BLOCKS)):
        for b in blocks:
            c, _ = et.cal_test_blocks(rule, b)
            p = patched(rule, b, restore_all)
            _tr, cal, val, te = ec.times(ds, OBS, "cluster", 5, CFG)
            e_c = pool.eligible[(pool.eligible >= edges[c - 1]) & (pool.eligible < edges[c])]
            e_b = pool.eligible[(pool.eligible >= edges[b - 1]) & (pool.eligible < edges[b])]
            assert (cal.size, val.size, te.size) == et.r_counts(e_c.size, e_b.size, n_cal, n_val, n_test)
            assert cal.size == min(n_cal, e_c.size) and val.size == min(n_val, e_c.size - cal.size)
            assert te.size == min(n_test // 5, e_b.size)
            assert np.isin(cal, e_c).all() and np.isin(val, e_c).all() and np.isin(te, e_b).all()
            assert np.concatenate([cal, val]).max() < te.min()
            p.restore()


def test_empty_block_raises(restore_all: list[et.TimePatch]) -> None:
    v = np.ones((N_T, N_S), dtype=bool)
    edges = et.block_edges(300, N_T)
    v[np.ix_(np.arange(edges[2], edges[3]), OBS)] = False  # block 3 has no eligible time
    ds = make_ds(v)
    p = patched("R", 4, restore_all)
    with pytest.raises(ValueError, match="calibration"):
        ec.times(ds, OBS, "cluster", 1, CFG)
    assert f"{NAME}|cluster|1" in p.errors
    p.restore()
    p = patched("L", 3, restore_all)  # test block 3 empty
    with pytest.raises(ValueError, match="test times"):
        ec.times(ds, OBS, "cluster", 1, CFG)
    assert f"{NAME}|cluster|1" in p.errors
    p.restore()
    patched("L", 4, restore_all)  # block 1 and block 4 eligible: runs
    assert ec.times(ds, OBS, "cluster", 1, CFG)[3].size == 24


# ----------------------------------------------------------------------------- 4. patch mechanics


def test_frozen_replaces_nothing(restore_all: list[et.TimePatch]) -> None:
    t0, q0 = ec.times, ea.q0_half_columns
    p = patched("frozen", None, restore_all)
    assert ec.times is t0 and ea.q0_half_columns is q0 and p.changes == [] and p.block is None
    p.restore()
    p2 = patched("F", None, restore_all)
    assert ec.times is not t0 and len(p2.changes) == 2
    with pytest.raises(RuntimeError):
        et.apply_timeorder("R", 2)
    p2.restore()
    assert ec.times is t0 and ea.q0_half_columns is q0


def test_rule_block_errors() -> None:
    for rule, block in (("F", 2), ("R", None), ("R", 1), ("R", 7), ("L", None), ("L", 2), ("L", 7), ("frozen", 2),
                        ("X", None)):
        with pytest.raises(ValueError):
            et.apply_timeorder(rule, block)


def test_check_order() -> None:
    ok = et.check_order(np.array([1, 3]), np.array([2]), np.array([4, 9]))
    assert ok == {"max_cal_val": 3, "min_test": 4, "disjoint": True, "ok": True}
    with pytest.raises(et.TimeOrderError):
        et.check_order(np.array([1, 5]), np.array([2]), np.array([4, 9]))
    assert not et.check_order(np.array([1]), np.array([]), np.array([]), raise_error=False)["ok"]
    empty = np.array([], dtype=np.int64)
    assert et.check_order(np.array([1, 3]), empty, np.array([4]))["ok"]  # no validation time (rules R and L)
    with pytest.raises(et.TimeOrderError):
        et.check_order(np.array([1, 5]), empty, np.array([4, 9]))
    assert issubclass(et.TimeOrderError, AssertionError) and not issubclass(et.TimeOrderError, ValueError | RuntimeError)


def test_q0_cap(restore_all: list[et.TimePatch]) -> None:
    parts = (NAME, "cluster", 2)
    full = ea.q0_half_columns(2000, parts)
    p = patched("R", 2, restore_all)
    assert np.array_equal(ea.q0_half_columns(2000, parts), full)
    assert np.array_equal(ea.q0_half_columns(400, parts), np.arange(400))
    assert p.seen[f"{NAME}|cluster|2"]["q0_half"] == {"n_test": 400, "size_frozen": 1000, "size_used": 400}


# ----------------------------------------------------------------------------- 5. CLI, json, compare, check


def test_parse_run() -> None:
    ra = et.parse_run(["--rule", "R", "--block", "3", "--", "code/e17_dev.py", "run", "--out-dir", "x"])
    assert (ra.rule, ra.block, ra.entry, ra.sub, ra.entry_args) == ("R", 3, "e17_dev.py", "run", ["--out-dir", "x"])
    ra = et.parse_run(["--", "e12_opponents.py", "heavy", "--a"])
    assert (ra.rule, ra.block, ra.entry, ra.sub) == ("frozen", None, "e12_opponents.py", "heavy")
    assert et.parse_run(["--rule", "F", "--", str(ROOT / "code" / "e12_ours.py"), "run"]).block == 0
    ra = et.parse_run(["--rule", "L", "--block", "6", "--", "code/e13_admin.py", "heavy", "--x"])
    assert (ra.rule, ra.block, ra.entry, ra.sub, ra.entry_args) == ("L", 6, "e13_admin.py", "heavy", ["--x"])
    for bad in (["--rule", "F"], ["--", "e7_common.py", "run"], ["--", "e12_ours.py", "heavy"],
                ["--rule", "L", "--", "e12_ours.py", "run"], ["--rule", "L", "--block", "2", "--", "e12_ours.py", "run"],
                ["--rule", "F", "--block", "2", "--", "e12_ours.py", "run"], ["--rule", "R", "--", "e12_ours.py", "run"],
                ["--", "/tmp/elsewhere/e12_ours.py", "run"], ["--rule", "Q", "--", "e12_ours.py", "run"],
                ["--", "e12_ours.py"]):
        with pytest.raises(ValueError):
            et.parse_run(bad)


def test_info_writer_and_resume(tmp_path: Path, restore_all: list[et.TimePatch]) -> None:
    ds = make_ds()
    p = patched("R", 2, restore_all)
    ec.times(ds, OBS, "cluster", 4, CFG)
    out = tmp_path / "run"
    w = et.InfoWriter(out, p, "e17_dev.py", "run", None, {"argv": ["x"]})
    w.write()
    assert not (out / et.INFO_NAME).exists()  # nothing before the entry has made the directory
    out.mkdir()
    w.write()
    info = json.loads((out / et.INFO_NAME).read_text())
    assert info["rule"] == "R" and info["block"] == 2 and info["order_all_ok"] is True and info["n_deployments"] == 1
    assert "e20_timeorder.py" in info["code_sha256"] and info["entry_sha256"] == info["code_sha256"]["e17_dev.py"]
    rec = info["deployments"][f"{NAME}|cluster|4"]
    assert rec["times"]["test"]["n"] == 24 and rec["calls"] == 1
    et.check_resume(out, "R", 2, resume=True)
    with pytest.raises(RuntimeError):
        et.check_resume(out, "R", 2, resume=False)
    with pytest.raises(RuntimeError):
        et.check_resume(out, "R", 3, resume=True)
    with pytest.raises(RuntimeError):
        et.check_resume(out, "F", 0, resume=True)
    with pytest.raises(RuntimeError):
        et.check_resume(out, "L", 2, resume=True)
    w2 = et.InfoWriter(out, et.TimePatch(rule="R", block=2), "e17_dev.py", "run", None, {"argv": ["y"]})
    w2.write()  # a resumed run keeps the earlier deployments and appends its run
    info2 = json.loads((out / et.INFO_NAME).read_text())
    assert f"{NAME}|cluster|4" in info2["deployments"] and [r["argv"] for r in info2["runs"]] == [["x"], ["y"]]


def _write(d: Path, name: str, df: pd.DataFrame) -> None:
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / name, index=False)


def _targets(cov: float = 0.9, sec: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = pd.DataFrame({"dataset": NAME, "scheme": "cluster", "deploy": 1000, "sensor": [1, 2, 1, 2],
                      "base": ["krg", "krg", "lr", "lr"], "variant": "g", "cov": [cov, 0.8, 0.7, 0.6],
                      "n_pairs": [10, 12, 10, 12]})
    d = pd.DataFrame({"dataset": [NAME], "scheme": ["cluster"], "deploy": [1000], "n_cal": [33], "n_test": [24],
                      "sec_total": [sec], "load1": [sec]})
    return t, d


def test_compare(tmp_path: Path) -> None:
    a, b, c, e = (tmp_path / x for x in "abce")
    for d, cov, sec in ((a, 0.9, 1.0), (b, 0.9, 5.0), (c, 0.95, 1.0)):
        t, dep = _targets(cov, sec)
        _write(d, "targets.csv", t.sample(frac=1.0, random_state=1))
        _write(d, "deploy.csv", dep)
        (d / "failures.csv").write_text("dataset,scheme,deploy,error\n")  # header only
    res = et.compare_dirs(a, b)
    assert et.compare_verdict(res) == "IDENTICAL"  # timing columns and row order ignored
    assert res["failures.csv"]["cols_only_new"] == [] and res["failures.csv"]["rows_diff"] == 0
    res = et.compare_dirs(c, a)
    assert et.compare_verdict(res) == "SAME FORMAT" and res["targets.csv"]["cells_diff"] == 1
    t, dep = _targets()
    _write(e, "targets.csv", t.drop(columns=["n_pairs"]))
    _write(e, "deploy.csv", dep)
    assert et.compare_verdict(et.compare_dirs(e, a)) == "FORMAT DIFFERS"
    assert et.main(["compare", "--new", str(a), "--old", str(b)]) == 0
    assert et.main(["compare", "--new", str(c), "--old", str(a)]) == 1


def _info(test_sha: str, n_test: int = 24) -> dict[str, Any]:
    t = {k: {"n": n, "first": 1, "last": 2, "sha256": s} for k, n, s in
         (("train", 40, "tr"), ("cal", 33, "c"), ("val", 17, "v"), ("test", n_test, test_sha))}
    return {"rule": "R", "block": 2, "deployments": {f"{NAME}|cluster|1000": {"times": t, "order": {"ok": True}}}}


def test_check(tmp_path: Path) -> None:
    ours, cheap, bad = tmp_path / "ours", tmp_path / "cheap", tmp_path / "bad"
    t, dep = _targets()
    _write(ours, "targets.csv", t)
    _write(ours, "deploy.csv", dep)
    _write(cheap, "deploy.csv", pd.DataFrame({"dataset": [NAME], "scheme": ["cluster"], "deploy": [1000],
                                              "n_cal_t": [33], "n_test_t": [24], "n_test_pairs": [22]}))
    _write(bad, "deploy.csv", pd.DataFrame({"dataset": [NAME], "scheme": ["cluster"], "deploy": [1000],
                                            "n_cal_t": [33], "n_test_t": [24], "n_test_pairs": [21]}))
    for d, sha in ((ours, "T"), (cheap, "T"), (bad, "U")):
        (d / et.INFO_NAME).write_text(json.dumps(_info(sha)))
    res = et.check_dirs([ours, cheap])
    assert res["ok"] and res["deployments"][f"{NAME}|cluster|1000"][str(ours)]["pairs"] == 22
    res = et.check_dirs([ours, cheap, bad])
    assert not res["ok"] and any("test_sha256" in x for x in res["problems"]) and any("pairs" in x for x in
                                                                                       res["problems"])
    (cheap / et.INFO_NAME).write_text(json.dumps(_info("T", n_test=25)))
    assert any("n_test" in x for x in et.check_dirs([ours, cheap])["problems"])
    assert et.main(["check", str(ours)]) == 0


def _chunk(d: Path, deploys: list[int], sha: dict[int, str]) -> None:
    """One chunk directory (deploy.csv with n_test_pairs and e20_time.json) holding the given deployments."""
    _write(d, "deploy.csv", pd.DataFrame({"dataset": NAME, "scheme": "cluster", "deploy": deploys, "n_cal_t": 33,
                                          "n_test_t": 24, "n_test_pairs": 22}))
    deps = {}
    for i in deploys:
        info = _info(sha[i])
        deps[f"{NAME}|cluster|{i}"] = info["deployments"][f"{NAME}|cluster|1000"]
    (d / et.INFO_NAME).write_text(json.dumps({"rule": "R", "block": 2, "deployments": deps}))


def test_check_chunk_groups(tmp_path: Path) -> None:
    """A check argument without e20_time.json stands for its chunk subdirectories (different chunking per entry)."""
    sha = {1000: "A", 1001: "B", 1002: "C"}
    heavy, cheap = tmp_path / "heavy", tmp_path / "cheap"
    _chunk(heavy / "x_1000_1002", [1000, 1001], sha)
    _chunk(heavy / "x_1002_1003", [1002], sha)
    _chunk(cheap / "x_1000_1003", [1000, 1001, 1002], sha)
    res = et.check_dirs([heavy, cheap])
    assert res["ok"], res["problems"]
    assert sorted(res["deployments"]) == [f"{NAME}|cluster|{i}" for i in (1000, 1001, 1002)]
    _chunk(cheap / "x_1000_1003", [1000, 1001], sha)  # 1002 missing in cheap
    assert any("recorded in 1 of 2" in x for x in et.check_dirs([heavy, cheap])["problems"])
    _chunk(cheap / "x_1000_1003", [1000, 1001, 1002], {**sha, 1001: "Z"})  # other test times for 1001
    assert any("1001: test_sha256 differs" in x for x in et.check_dirs([heavy, cheap])["problems"])
    _chunk(cheap / "x_1000_1003", [1000, 1001, 1002], sha)
    _chunk(heavy / "x_1001_1002", [1001], sha)  # 1001 in two chunks of heavy
    assert any("two chunks" in x for x in et.check_dirs([heavy, cheap])["problems"])
    assert not et.check_dirs([tmp_path / "empty"])["ok"]
