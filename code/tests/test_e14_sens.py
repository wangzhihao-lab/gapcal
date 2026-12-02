"""Tests of code/e14_sens.py (fewer Gamma masks / calibration times), cloud/make_jobs.py --phase e14_sens and
cloud/check_chunk.py --kind sens. Fast, synthetic data only (no experiment, no data files).

1. Selection rules: n_keep (ceil on the decimal value), gamma_keep per type and as a prefix, select_gamma,
   select_cal (latest times), setting_tag; uniform_positions and select_cal(take="uniform") (formula, bounds, G = 1,
   differs from latest, both halves H_fit / H_cal span the whole calibration period).
2. Arguments: parse_sens defaults, both option forms, errors; parse_cal_take.
3. apply_sens(1, 1) replaces nothing; apply_sens(F, G) wraps e7_common.times and e12_splits.install (the reader
   installed by install is wrapped), the wrappers reduce as the rules say and record the counts; restore() brings
   every module attribute back; a second application is refused.
   With cal_take "uniform" the wrapper keeps evenly spread times; at G = 1 nothing is wrapped for either take.
4. check_resume (including cal_take), the cal_take / setting / cal_rule fields of e14_sens.json, compare_dirs,
   summarize on small CSV directories.
5. make_jobs --phase e14_sens (datasets, range, six settings, classes, probes, commands) and check_chunk --kind sens
   (including --cal-take).

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e14_sens.py -q
"""

from __future__ import annotations

import json
import math
import shlex
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import check_chunk as cc
import e7_assumptions as ea
import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e12_splits as es
import e14_sens as e14
import make_jobs as mj

SPLITS = "splits/cloud_c9i_20261111"


def _gamma(per_type: int = 50, n_types: int = 5) -> ec.GammaMasks:
    """A stored-order Gamma: types 0..n_types-1, within 0..per_type-1, mask k = [k]."""
    types = np.repeat(np.arange(n_types), per_type)
    within = np.tile(np.arange(per_type), n_types)
    n = types.size
    return ec.GammaMasks(masks=tuple(np.array([k]) for k in range(n)), types=types, within=within,
                         fracs=np.linspace(0.1, 0.3, n), n_clusters=np.where(types == 1, 8, -1))


# ----------------------------------------------------------------------------- 1 selection rules


def test_n_keep() -> None:
    assert [e14.n_keep(f, 1000) for f in (0.25, 0.5, 1.0)] == [250, 500, 1000]
    assert [e14.n_keep(f, 50) for f in (0.25, 0.5, 1.0)] == [13, 25, 50]
    assert [e14.n_keep(f, 250) for f in (0.25, 0.5)] == [63, 125]
    assert e14.n_keep(0.1, 1000) == 100  # not 101 from 0.1 * 1000 = 100.00000000000001
    assert e14.n_keep(0.25, 1) == 1 and e14.n_keep(0.25, 0) == 0
    for bad in ((0.0, 10), (1.5, 10), (0.5, -1)):
        with pytest.raises(ValueError):
            e14.n_keep(*bad)


def test_gamma_keep_per_type_and_prefix() -> None:
    g = _gamma()
    pos = e14.gamma_keep(g.types, g.within, 0.25, "per_type")
    assert pos.size == 65 and np.all(np.diff(pos) > 0)
    assert np.bincount(g.types[pos]).tolist() == [13] * 5
    assert all(set(g.within[pos][g.types[pos] == t].tolist()) == set(range(13)) for t in range(5))
    assert e14.gamma_keep(g.types, g.within, 0.5, "per_type").size == 125
    assert np.array_equal(e14.gamma_keep(g.types, g.within, 1.0, "per_type"), np.arange(250))
    pre = e14.gamma_keep(g.types, g.within, 0.25, "prefix")
    assert np.array_equal(pre, np.arange(63)) and np.bincount(g.types[pre]).tolist() == [50, 13]
    # within not in order inside a type: the smallest within indices are kept
    t2, w2 = np.array([0, 0, 0, 0, 1, 1]), np.array([3, 0, 2, 1, 1, 0])
    assert e14.gamma_keep(t2, w2, 0.5, "per_type").tolist() == [1, 3, 5]
    with pytest.raises(ValueError):
        e14.gamma_keep(g.types, g.within, 0.5, "other")


def test_select_gamma() -> None:
    g = _gamma()
    s = e14.select_gamma(g, 0.5, "per_type")
    pos = e14.gamma_keep(g.types, g.within, 0.5, "per_type")
    assert len(s) == 125 and [int(m[0]) for m in s.masks] == pos.tolist()
    for f in ("types", "within", "fracs", "n_clusters"):
        assert np.array_equal(getattr(s, f), getattr(g, f)[pos])
    sensor, mask = ec.unit_index(s)
    assert sensor.tolist() == pos.tolist() and mask.tolist() == list(range(125))


def test_select_cal() -> None:
    ts = np.sort(np.random.default_rng(0).choice(10_000, size=1000, replace=False))
    for f, n in ((0.25, 250), (0.5, 500), (1.0, 1000)):
        out = e14.select_cal(ts, f)
        assert out.size == n and np.array_equal(out, ts[-n:])
    assert e14.select_cal(ts, 0.25).min() > ts[749]
    with pytest.raises(ValueError):
        e14.select_cal(ts[::-1], 0.5)


def test_setting_tag() -> None:
    assert e14.setting_tag(0.25, 1.0) == "f025g100" == mj.e14_setting_tag(0.25, 1.0)
    assert e14.setting_tag(1.0, 0.5) == "f100g050" == mj.e14_setting_tag(1.0, 0.5)
    assert e14.setting_tag(1.0, 0.25, "latest") == "f100g025" == mj.e14_setting_tag(1.0, 0.25, "latest")
    assert e14.setting_tag(1.0, 0.25, "uniform") == "f100g025u" == mj.e14_setting_tag(1.0, 0.25, "uniform")
    assert e14.setting_tag(1.0, 0.5, "uniform") == "f100g050u" == mj.e14_setting_tag(1.0, 0.5, "uniform")
    assert mj.E14_CAL_TAKES == e14.CAL_TAKES


def test_uniform_positions_formula_and_bounds() -> None:
    for n in (1, 2, 3, 7, 10, 36, 250, 999, 1000, 1001, 4321):
        for k in sorted(x for x in {1, 2, 3, max(1, n // 4), max(1, n // 2), max(1, n - 1), n} if x <= n):
            pos = e14.uniform_positions(n, k)
            want = [math.floor((Fraction(i) + Fraction(1, 2)) * n / k) for i in range(k)]
            assert pos.tolist() == want, (n, k)
            assert pos.size == k and pos.dtype.kind == "i"
            assert np.all(np.diff(pos) > 0) and pos[0] >= 0 and pos[-1] <= n - 1  # increasing, no repeats
            # both ends: floor(n / 2k) left out before the first, ceil(n / 2k) - 1 after the last
            assert pos[0] == n // (2 * k) and n - 1 - pos[-1] == -(-n // (2 * k)) - 1, (n, k)
            assert abs(int(pos[0]) - (n - 1 - int(pos[-1]))) <= 1
        assert np.array_equal(e14.uniform_positions(n, n), np.arange(n))  # k = n: everything
    assert e14.uniform_positions(1000, 250).tolist() == list(range(2, 1000, 4))
    assert e14.uniform_positions(1000, 500).tolist() == list(range(1, 1000, 2))
    assert e14.uniform_positions(5, 0).size == 0
    for bad in ((5, 6), (5, -1)):
        with pytest.raises(ValueError):
            e14.uniform_positions(*bad)


def test_select_cal_uniform() -> None:
    ts = np.sort(np.random.default_rng(1).choice(10_000, size=1000, replace=False))
    for f, n in ((0.25, 250), (0.5, 500)):
        u = e14.select_cal(ts, f, "uniform")
        lat = e14.select_cal(ts, f, "latest")
        assert u.size == n == lat.size and np.all(np.diff(u) > 0) and set(u.tolist()) <= set(ts.tolist())
        assert np.array_equal(u, ts[e14.uniform_positions(1000, n)])
        assert not np.array_equal(u, lat) and len(set(u.tolist()) & set(lat.tolist())) < n  # a different set
        # same span as the drawn times (up to one block of n_cal / k), unlike latest, which starts at 3/4 or 1/2
        step = 1000 // n
        assert u[0] <= ts[step] and u[-1] >= ts[-1 - step]
        assert lat[0] > ts[1000 - n - 1]
        # H_fit / H_cal by the existing rule on the reduced set: both halves cover the whole period
        span = ts[-1] - ts[0]
        for parts in (("aqi36", "cluster", 30), ("aqi437", "cluster", 41)):
            h_fit = ea.half_columns(u.size, parts)
            h_cal = np.setdiff1d(np.arange(u.size), h_fit, assume_unique=True)
            assert h_fit.size + h_cal.size == u.size and h_fit.size > 0 and h_cal.size > 0
            for half in (u[h_fit], u[h_cal]):
                assert half[0] - ts[0] < 0.05 * span and ts[-1] - half[-1] < 0.05 * span, (f, parts)
            lh = lat[ea.half_columns(lat.size, parts)]
            assert lh[0] - ts[0] > 0.4 * span  # the latest take does not reach the start of the period
    for take in e14.CAL_TAKES:  # G = 1: every time, for both takes
        assert np.array_equal(e14.select_cal(ts, 1.0, take), ts)
    with pytest.raises(ValueError):
        e14.select_cal(ts, 0.5, "random")
    with pytest.raises(ValueError):
        e14.select_cal(ts[::-1], 0.5, "uniform")


# ----------------------------------------------------------------------------- 2 arguments


def test_parse_sens() -> None:
    assert e14.parse_sens(["--x", "1"]) == (1.0, 1.0, "per_type", ["--x", "1"])
    assert e14.parse_sens(["--gamma-frac", "0.25", "--y", "--cal-frac=0.5"]) == (0.25, 0.5, "per_type", ["--y"])
    assert e14.parse_sens(["--gamma-take", "prefix", "--gamma-frac=.5"])[:3] == (0.5, 1.0, "prefix")
    for bad in (["--gamma-frac", "0.3"], ["--cal-frac", "x"], ["--cal-frac"], ["--gamma-frac", "0.5", "--gamma-frac",
                "0.5"], ["--gamma-take", "all"], ["--cal-frac", "0"]):
        with pytest.raises(ValueError):
            e14.parse_sens(bad)


def test_parse_cal_take() -> None:
    assert e14.parse_cal_take(["--x", "1"]) == ("latest", ["--x", "1"])
    assert e14.parse_cal_take(["--cal-take", "uniform", "--cal-frac", "0.25"]) == ("uniform", ["--cal-frac", "0.25"])
    assert e14.parse_cal_take(["--a", "--cal-take=latest"]) == ("latest", ["--a"])
    for bad in (["--cal-take", "random"], ["--cal-take"], ["--cal-take", "uniform", "--cal-take=uniform"]):
        with pytest.raises(ValueError):
            e14.parse_cal_take(bad)
    # parse_sens does not know --cal-take: it would be left among the arguments of e12_ours (run strips it first)
    assert e14.parse_sens(["--cal-take", "uniform"])[3] == ["--cal-take", "uniform"]


def test_main_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert e14.main([]) == 2 and e14.main(["--help"]) == 0
    with pytest.raises(SystemExit, match="not one of"):
        e14.main(["run", "--gamma-frac", "0.3", "--out-dir", "x", "--splits-dir", "y"])
    with pytest.raises(SystemExit, match="required"):
        e14.main(["run", "--gamma-frac", "0.5"])
    with pytest.raises(SystemExit, match="not one of"):
        e14.main(["run", "--cal-frac", "0.25", "--cal-take", "random", "--out-dir", "x", "--splits-dir", "y"])
    with pytest.raises(SystemExit, match="required"):
        e14.main(["run", "--cal-frac", "0.25", "--cal-take", "uniform"])
    capsys.readouterr()


# ----------------------------------------------------------------------------- 3 the patch


def _state() -> dict[str, Any]:
    return {"times": ec.times, "gamma_masks": ec.gamma_masks, "deployment": ec.deployment, "install": es.install,
            "write_outputs": e10.write_outputs, "flag": hasattr(ec, e14._PATCHED_FLAG)}


def test_apply_11_changes_nothing() -> None:
    before = _state()
    p = e14.apply_sens(1.0, 1.0)
    assert p.changes == [] and p.seen == {}
    assert all(_state()[k] is v for k, v in before.items() if k != "flag") and not _state()["flag"]
    p.restore()
    assert all(_state()[k] is v for k, v in before.items() if k != "flag")


class _DS:
    name = "toy"


def _fake_modules(monkeypatch: pytest.MonkeyPatch, gamma: ec.GammaMasks, ts_cal: np.ndarray) -> None:
    """ec.times and es.install replaced by fakes that look like the originals (module names kept)."""

    def times(ds: Any, obs: np.ndarray, scheme: str, i: int, cfg: Any = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return np.arange(5), ts_cal.copy(), np.arange(3), np.arange(7)

    def reader(ds: Any, obs: np.ndarray, cfg: Any, seed_parts: tuple[object, ...],
               exclude_type: str | None = None) -> ec.GammaMasks:
        return gamma

    def install(splits_dir: Path | str) -> Any:
        ec.gamma_masks = reader

        def restore() -> None:
            ec.gamma_masks = es._ORIG["gamma_masks"]

        return restore

    times.__module__ = "e7_common"
    install.__module__ = "e12_splits"
    monkeypatch.setattr(ec, "times", times)
    monkeypatch.setattr(es, "install", install)


def test_apply_reduces_and_restores(monkeypatch: pytest.MonkeyPatch) -> None:
    g = _gamma()
    ts = np.arange(100, 1100)
    _fake_modules(monkeypatch, g, ts)
    before = _state()
    p = e14.apply_sens(0.25, 0.5)
    assert len(p.changes) == 2 and ec.times is not before["times"] and es.install is not before["install"]
    assert ec.gamma_masks is before["gamma_masks"]  # only es.install puts the reduced reader in place
    with pytest.raises(RuntimeError):
        e14.apply_sens(0.5, 1.0)
    tr, cal, val, te = ec.times(_DS(), np.arange(3), "cluster", 7)
    assert cal.tolist() == list(range(600, 1100)) and te.size == 7 and tr.size == 5 and val.size == 3
    restore_reader = es.install("anything")
    sub = ec.gamma_masks(_DS(), np.arange(3), None, ("toy", "cluster", 7))
    assert len(sub) == 65 and np.bincount(sub.types).tolist() == [13] * 5
    seen = p.seen["toy|cluster|7"]
    assert seen["n_cal_drawn"] == 1000 and seen["n_cal_used"] == 500 and seen["n_gamma_used"] == 65
    assert seen["gamma_used_by_type"] == {t: 13 for t in ec.MASK_TYPES}
    restore_reader()
    assert ec.gamma_masks is es._ORIG["gamma_masks"]
    p.restore()
    assert {k: v for k, v in _state().items()} == before


def test_apply_cal_only(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_modules(monkeypatch, _gamma(), np.arange(1000))
    before = _state()
    p = e14.apply_sens(1.0, 0.25)
    assert es.install is before["install"] and ec.times is not before["times"]
    assert ec.times(_DS(), np.arange(3), "random", 1)[1].tolist() == list(range(750, 1000))
    p.restore()
    assert _state() == before


def test_apply_cal_uniform(monkeypatch: pytest.MonkeyPatch) -> None:
    ts = np.arange(1000, 2000)
    _fake_modules(monkeypatch, _gamma(), ts)
    before = _state()
    p = e14.apply_sens(1.0, 0.25, "per_type", "uniform")
    assert p.cal_take == "uniform" and p.changes == ["e7_common.times (ts_cal -> uniform ceil(G n_cal))"]
    assert es.install is before["install"] and ec.times is not before["times"]
    cal = ec.times(_DS(), np.arange(3), "cluster", 30)[1]
    assert cal.tolist() == ts[2::4].tolist()
    seen = p.seen["toy|cluster|30"]
    assert seen == {"n_cal_drawn": 1000, "n_cal_used": 250, "cal_used_first": 1002, "cal_drawn_first": 1000,
                    "cal_last": 1999, "cal_used_last": 1998}
    p.restore()
    assert _state() == before
    # latest: the wrapper records exactly the keys it recorded before --cal-take existed
    p = e14.apply_sens(1.0, 0.25)
    assert p.cal_take == "latest" and p.changes == ["e7_common.times (ts_cal -> latest ceil(G n_cal))"]
    ec.times(_DS(), np.arange(3), "cluster", 30)
    assert set(p.seen["toy|cluster|30"]) == {"n_cal_drawn", "n_cal_used", "cal_used_first", "cal_drawn_first",
                                             "cal_last"}
    p.restore()
    with pytest.raises(ValueError):
        e14.apply_sens(1.0, 0.25, "per_type", "random")


def test_apply_g1_uniform_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    before = _state()
    p = e14.apply_sens(1.0, 1.0, "per_type", "uniform")
    assert p.changes == [] and _state() == before
    p.restore()
    _fake_modules(monkeypatch, _gamma(), np.arange(1000))
    before = _state()
    p = e14.apply_sens(0.5, 1.0, "per_type", "uniform")  # only Gamma is reduced; times not wrapped
    assert ec.times is before["times"] and es.install is not before["install"] and len(p.changes) == 1
    p.restore()
    assert _state() == before


def test_guard_refuses_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ec, "gamma_masks", lambda *a, **k: None)
    with pytest.raises(RuntimeError):
        e14.apply_sens(0.5, 1.0)


# ----------------------------------------------------------------------------- 4 resume, compare, summary


def test_check_resume(tmp_path: Path) -> None:
    e14.check_resume(tmp_path, 0.25, 1.0, "per_type", False)  # no file
    (tmp_path / e14.INFO_NAME).write_text(json.dumps({"gamma_frac": 0.25, "cal_frac": 1.0,
                                                      "gamma_take": "per_type"}))
    e14.check_resume(tmp_path, 0.25, 1.0, "per_type", True)
    with pytest.raises(RuntimeError, match="--resume"):
        e14.check_resume(tmp_path, 0.25, 1.0, "per_type", False)
    with pytest.raises(RuntimeError, match="this run has"):
        e14.check_resume(tmp_path, 0.5, 1.0, "per_type", True)
    # a file without cal_take (written before --cal-take) counts as latest
    e14.check_resume(tmp_path, 0.25, 1.0, "per_type", True, "latest")
    with pytest.raises(RuntimeError, match="cal take latest"):
        e14.check_resume(tmp_path, 0.25, 1.0, "per_type", True, "uniform")
    (tmp_path / e14.INFO_NAME).write_text(json.dumps({"gamma_frac": 1.0, "cal_frac": 0.25, "gamma_take": "per_type",
                                                      "cal_take": "uniform"}))
    e14.check_resume(tmp_path, 1.0, 0.25, "per_type", True, "uniform")
    with pytest.raises(RuntimeError, match="this run has"):
        e14.check_resume(tmp_path, 1.0, 0.25, "per_type", True)  # default latest
    with pytest.raises(RuntimeError, match="--resume"):
        e14.check_resume(tmp_path, 1.0, 0.25, "per_type", False, "uniform")


def test_info_fields(tmp_path: Path) -> None:
    for take, tag, change in (("latest", "f100g025", "latest"), ("uniform", "f100g025u", "uniform")):
        d = tmp_path / take
        d.mkdir()
        patch = e14.SensPatch(gamma_frac=1.0, cal_frac=0.25, gamma_take="per_type", cal_take=take,
                              changes=[f"e7_common.times (ts_cal -> {change} ceil(G n_cal))"])
        e14._InfoWriter(d, Path(SPLITS), patch, {"argv": []}).write()
        info = json.loads((d / e14.INFO_NAME).read_text())
        assert info["cal_take"] == take and info["setting"] == tag and info["cal_rule"] == e14.CAL_RULES[take]
    # the default patch keeps the rule text of the latest take written before --cal-take existed
    assert e14.SensPatch(1.0, 0.25, "per_type").cal_take == "latest"
    assert e14.CAL_RULES["latest"] == ("latest ceil(G n_cal) calibration times; H_fit / H_cal by "
                                       "e7_assumptions.half_columns")
    assert "floor((2i + 1) n_cal / (2k))" in e14.CAL_RULES["uniform"]


def _targets(deploys: list[int], variants: list[str], width: float = 2.5) -> pd.DataFrame:
    rows = [{"dataset": "aqi36", "scheme": "cluster", "deploy": d, "sensor": s, "base": b, "variant": v,
             "cov": 0.9, "width": width, "is": 3.0, "n_pairs": 100 + s, "q0": 1.0, "kappa": 1.0, "mu": np.nan,
             "log_d1": 0.1, "n_dom": 10, "flag": False, "m": np.nan}
            for d in deploys for s in (2, 5) for b in e11.BASES for v in variants]
    return pd.DataFrame(rows)


def _deploy(deploys: list[int], n_cal: int = 250) -> pd.DataFrame:
    return pd.DataFrame([{"dataset": "aqi36", "scheme": "cluster", "deploy": d, "n_units": 300, "n_cal": n_cal,
                          "n_fit": n_cal // 2, "n_cal_half": n_cal - n_cal // 2, "sec_total": 1.0 + d,
                          "load1": 3.0} for d in deploys])


def _write_dir(path: Path, targets: pd.DataFrame, deploy: pd.DataFrame) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    targets.to_csv(path / "targets.csv", index=False, float_format="%.10g")
    deploy.to_csv(path / "deploy.csv", index=False, float_format="%.10g")
    pd.DataFrame(columns=[*e10.KEY, "error"]).to_csv(path / "failures.csv", index=False)
    return path


def test_compare_dirs(tmp_path: Path) -> None:
    variants = ["g", "gam_nt_global"]
    a = _write_dir(tmp_path / "a", _targets([30], variants), _deploy([30]))
    old_t = pd.concat([_targets([30], variants), _targets([31], variants)])
    old_d = _deploy([30, 31])
    old_d["sec_total"] = 99.0  # timing differs: ignored
    b = _write_dir(tmp_path / "b", old_t, old_d)
    res = e14.compare_dirs(a, b)
    assert res["targets.csv"]["rows_new"] == res["targets.csv"]["rows_old"] == 8
    assert all(r["rows_diff"] == 0 and r["cells_diff"] == 0 for r in res.values())
    t2 = _targets([30], variants)
    t2.loc[3, "width"] = 2.5000001
    _write_dir(tmp_path / "c", t2, _deploy([30]))
    res = e14.compare_dirs(tmp_path / "c", b)
    assert res["targets.csv"]["rows_diff"] == 1 and res["targets.csv"]["cols_diff"] == {"width": 1}
    assert 0 < res["targets.csv"]["max_rel"] < 1e-6
    assert e14.main(["compare", "--new", str(a), "--old", str(b)]) == 0
    assert e14.main(["compare", "--new", str(tmp_path / "c"), "--old", str(b)]) == 1


def test_summarize(tmp_path: Path) -> None:
    t = _targets([30, 31], ["gam_nt_global", "g"])
    t.loc[(t["variant"] == "gam_nt_global") & (t["sensor"] == 5), "width"] = np.inf
    d = _write_dir(tmp_path / "r", t, _deploy([30, 31]))
    entry = {"n_gamma_stored": 250, "n_gamma_used": 65, "n_cal_drawn": 1000, "n_cal_used": 250, "n_fit": 125,
             "n_cal_half": 125}
    (d / e14.INFO_NAME).write_text(json.dumps({"setting": "f025g025", "deployments": {
        "aqi36|cluster|30": entry, "aqi36|cluster|31": entry}}))
    rows = e14.summarize(d)
    assert [r["base"] for r in rows] == sorted(e11.BASES)
    r = rows[0]
    assert r["masks_used"] == [65, 65] and r["cal_used"] == [250, 250] and r["targets"] == 4
    assert r["width_mean_finite"] == 2.5 and r["share_inf"] == 0.5 and abs(r["cov_pooled"] - 0.9) < 1e-12


# ----------------------------------------------------------------------------- 5 cloud: make_jobs and check_chunk


def test_make_jobs_e14_sens(tmp_path: Path) -> None:
    out = tmp_path / "jobs.txt"
    assert mj.main(["--phase", "e14_sens", "--out", str(out)]) == 0
    jobs = mj.make_e14_sens_jobs()
    lines = out.read_text().splitlines()
    assert len(lines) == len(jobs) == 150 and len({ln.split("\t")[0] for ln in lines}) == 150
    tags = ["f025g100", "f050g100", "f100g025", "f100g050", "f100g025u", "f100g050u"]
    assert [mj.e14_setting_tag(*s) for s in mj.E14_SENS_SETTINGS] == tags
    for tag in tags:
        for ds in ("aqi437", "aqi36"):
            cover = sorted(d for j in jobs if (j.tag, j.dataset) == (tag, ds) for d in range(j.start, j.end))
            assert cover == list(range(30, 50)), (tag, ds)
    assert all(j.scheme == "cluster" and j.driver == "ours" for j in jobs)
    assert {j.cls for j in jobs} == {f"sens_{t}_{ds}" for t in tags for ds in ("aqi437", "aqi36")}
    n_probe = sum(j.probe for j in jobs)
    assert n_probe == 24 and all(j.probe for j in jobs[:24]) and not any(j.probe for j in jobs[24:])
    assert {(j.gamma_frac, j.cal_frac, j.cal_take) for j in jobs if j.tag.endswith("u")} == {
        (1.0, 0.25, "uniform"), (1.0, 0.5, "uniform")}
    for ln in lines:
        jid, cls, cmd = ln.split("\t")
        run_part, check_part = cmd.split(" && ", 1)
        run = shlex.split(run_part.replace("${POOL_RESUME:-}", ""))
        assert run[2:4] == ["code/e14_sens.py", "run"] and jid.startswith("sens_f")
        f, g = float(run[run.index("--gamma-frac") + 1]), float(run[run.index("--cal-frac") + 1])
        take, rest = e14.parse_cal_take(run[4:])
        assert ("--cal-take" in run) == (take == "uniform")  # latest is the driver's default: not written
        tag = mj.e14_setting_tag(f, g, take)
        assert cls == f"sens_{tag}_{run[run.index('--datasets') + 1]}" and jid.startswith(f"sens_{tag}_")
        assert run[run.index("--splits-dir") + 1] == SPLITS
        assert run[run.index("--out-dir") + 1].startswith(f"runs/e14_sens/{tag}/")
        assert run[run.index("--log-file") + 1].startswith(f"logs/e14_sens_{tag}_")
        assert e14.parse_sens(rest)[:3] == (f, g, "per_type") and "--cal-take" not in e14.parse_sens(rest)[3]
        chk = shlex.split(check_part)
        assert chk[2:5] == ["cloud/check_chunk.py", "--kind", "sens"]
        assert float(chk[chk.index("--gamma-frac") + 1]) == f and float(chk[chk.index("--cal-frac") + 1]) == g
        assert (chk[chk.index("--cal-take") + 1] if "--cal-take" in chk else "latest") == take
    summ = mj.e14_sens_summary(jobs)
    assert "total: classes 12, chunks 150, deployments 240, CPU hours 22.33; probe chunks 24" in summ
    assert mj.main(["--phase", "e14_sens", "--out", str(out), "--datasets", "aqi36"]) == 2
    small = mj.make_e14_sens_jobs(["aqi36"], limit_per_cell=3)
    assert len(small) == 6 * 3 and sum(j.end - j.start for j in small) == 18  # per setting: 2 probes + 1 chunk
    with pytest.raises(ValueError):
        mj.make_e14_sens_jobs(["metr_la"])
    # (F, G) pairs mean latest; bad take or a repeated tag is refused
    pairs = mj.make_e14_sens_jobs(["aqi36"], 1, settings=[(1.0, 0.25)])
    assert [j.cal_take for j in pairs] == ["latest"] and pairs[0].tag == "f100g025"
    for bad in ([(1.0, 0.25, "random")], [(1.0, 0.25), (1.0, 0.25, "latest")], [(1.5, 0.25, "uniform")]):
        with pytest.raises(ValueError):
            mj.make_e14_sens_jobs(["aqi36"], 1, settings=bad)


def test_make_jobs_e14_sens_old_lines_unchanged() -> None:
    """The four latest settings give the lines they gave before the uniform settings were added."""
    old = mj.make_e14_sens_jobs(settings=[(0.25, 1.0), (0.5, 1.0), (1.0, 0.25), (1.0, 0.5)])
    new = {j.name: j.line() for j in mj.make_e14_sens_jobs()}
    assert len(old) == 100 and all(new[j.name] == j.line() for j in old)
    assert all("--cal-take" not in j.line() for j in old)


def _sens_dir(tmp_path: Path, f: float, g: float, n_cal: int, n_drawn: int = 1000, n_used: int = 65,
              cal_take: str | None = None) -> Path:
    variants = [*e11.VARIANTS, *e12o.OUTPUT_VARIANTS]
    d = _write_dir(tmp_path / "chunk", _targets([30, 31], variants), _deploy([30, 31], n_cal))
    entry = {"n_gamma_stored": 250, "n_gamma_used": n_used, "n_cal_drawn": n_drawn, "n_cal_used": n_cal}
    info: dict[str, Any] = {"gamma_frac": f, "cal_frac": g, "deployments": {
        "aqi36|cluster|30": entry, "aqi36|cluster|31": entry}}
    if cal_take is not None:
        info["cal_take"] = cal_take
    (d / e14.INFO_NAME).write_text(json.dumps(info))
    return d


def test_check_chunk_sens(tmp_path: Path) -> None:
    d = _sens_dir(tmp_path, 0.25, 0.25, 250)
    args = ["--kind", "sens", "--out-dir", str(d), "--dataset", "aqi36", "--scheme", "cluster", "--deploy-start",
            "30", "--deploy-end", "32"]
    assert cc.main([*args, "--gamma-frac", "0.25", "--cal-frac", "0.25"]) == 0
    assert cc.main([*args, "--gamma-frac", "0.5", "--cal-frac", "0.25"]) == 1  # setting differs
    probs, _ = cc.check_e12("sens", d, "aqi36", "cluster", 30, 33, gamma_frac=0.25, cal_frac=0.25)
    assert any("missing from deploy.csv" in p for p in probs)
    d2 = _sens_dir(tmp_path / "b", 0.25, 0.25, 250, n_drawn=800)  # ceil(0.25 x 800) = 200 != 250
    probs, _ = cc.check_e12("sens", d2, "aqi36", "cluster", 30, 32, gamma_frac=0.25, cal_frac=0.25)
    assert any("calibration times" in p for p in probs)
    d3 = _sens_dir(tmp_path / "c", 1.0, 1.0, 1000, n_used=65)  # F = 1 but fewer masks
    probs, _ = cc.check_e12("sens", d3, "aqi36", "cluster", 30, 32, gamma_frac=1.0, cal_frac=1.0)
    assert any("masks 65 of 250" in p for p in probs)
    (d / e14.INFO_NAME).unlink()
    probs, _ = cc.check_e12("sens", d, "aqi36", "cluster", 30, 32, gamma_frac=0.25, cal_frac=0.25)
    assert any("e14_sens.json missing" in p for p in probs)


def test_check_chunk_sens_cal_take(tmp_path: Path) -> None:
    args = ["--kind", "sens", "--out-dir", "", "--dataset", "aqi36", "--scheme", "cluster", "--deploy-start", "30",
            "--deploy-end", "32", "--gamma-frac", "1", "--cal-frac", "0.25"]
    u = _sens_dir(tmp_path / "u", 1.0, 0.25, 250, n_used=250, cal_take="uniform")
    lat = _sens_dir(tmp_path / "l", 1.0, 0.25, 250, n_used=250, cal_take="latest")
    old = _sens_dir(tmp_path / "o", 1.0, 0.25, 250, n_used=250)  # no cal_take: written before the option
    args[3] = str(u)
    assert cc.main([*args, "--cal-take", "uniform"]) == 0
    assert cc.main(args) == 1  # default latest, file uniform
    args[3] = str(lat)
    assert cc.main(args) == 0 and cc.main([*args, "--cal-take", "latest"]) == 0
    assert cc.main([*args, "--cal-take", "uniform"]) == 1
    args[3] = str(old)
    assert cc.main(args) == 0 and cc.main([*args, "--cal-take", "uniform"]) == 1
    probs, _ = cc.check_e12("sens", lat, "aqi36", "cluster", 30, 32, gamma_frac=1.0, cal_frac=0.25,
                            cal_take="uniform")
    assert probs == ["e14_sens.json has cal_take 'latest'; expected 'uniform'"]
    with pytest.raises(SystemExit):
        cc.main([*args, "--cal-take", "random"])
