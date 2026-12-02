"""Tests of code/e13_alpha.py (the drivers at another level alpha), code/e13_alpha_report.py and
cloud/make_jobs.py --phase e13_alpha.

Fast (in process, no experiment):
1. Arguments: --alpha parsing and the allowed levels.
2. derived_levels at 0.1 equals the constants of the code (0.9, 0.89, 0.90, 0.85).
3. apply_alpha(0.1) changes nothing; apply_alpha(0.05) puts every level-dependent value at 0.05 (module constants,
   function defaults read through inspect.signature, E7Config and its gate1, GBM quantile, t_level level, location
   threshold, report criteria), keeps delta and the delta-tied values, refuses a second application, and restore()
   brings everything back. The changed defaults act: global_q, pooled_split_q, e11_dev.evaluate (2/alpha) and
   e10_local.coverage_and_score without an explicit alpha.
4. The location wrapper: at level 0.9 it reproduces uk_e7.evaluate and uk_e7_heavy.evaluate; at 0.95 it counts
   time coverage >= 0.95.
5. Guards: a source line or a value that is not the alpha = 0.1 one raises and leaves everything unchanged.
6. --resume into a directory written at another level is refused.
7. Report: criteria at 0.1 / 0.05, the nominal rule, compare_csv.
8. make_jobs --phase e13_alpha: datasets, ranges, drivers, classes, probe chunks, commands parse.

Slow (E13_SLOW=1; subprocesses, BLAS 1 thread, a few minutes): e13_alpha.py at --alpha 0.1 on AQI-36 cluster #30
(frozen cloud splits) reproduces the E12 dry-run outputs of runs/_e12_dryrun_20261111_064757 (ours, cheap, heavy snap
jx) value by value apart from timing and the gate-1 columns; at 0.05 the drivers' config.json and e13_alpha.json
name 0.05.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e13_alpha.py -q
    (slow too: E13_SLOW=1 .venv/bin/python -I -m pytest code/tests/test_e13_alpha.py -q)
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e13_alpha as e13
import e13_alpha_report as rep
import make_jobs as mj
import uk_e7
import uk_e7_heavy

SLOW = os.environ.get("E13_SLOW") == "1"
DRY = ROOT / "runs/_e12_dryrun_20261111_064757/pulled/runs"
SPLITS = "splits/cloud_c9i_20261111"


@pytest.fixture
def patch05() -> Iterator[e13.AlphaPatch]:
    """apply_alpha(0.05), restored afterwards."""
    p = e13.apply_alpha(0.05)
    try:
        yield p
    finally:
        p.restore()


# ----------------------------------------------------------------------------- 1-2 arguments and levels


def test_parse_alpha() -> None:
    assert e13.parse_alpha(["--alpha", "0.05", "--x", "1"]) == (0.05, ["--x", "1"])
    assert e13.parse_alpha(["--y", "--alpha=0.1"]) == (0.1, ["--y"])
    for bad in ([], ["--alpha"], ["--alpha", "0.05", "--alpha", "0.05"], ["--alpha", "x"], ["--alpha", "0.2"],
                ["--alpha", "0.07"]):
        with pytest.raises(ValueError):
            e13.parse_alpha(bad)


def test_main_errors(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as ex:
        e13.main(["ours", "--alpha", "0.07", "--out-dir", "x"])
    assert "not one of" in str(ex.value)
    with pytest.raises(SystemExit) as ex:
        e13.main(["cheap", "--alpha", "0.05"])
    assert "--out-dir is required" in str(ex.value)
    with pytest.raises(SystemExit):
        e13.main(["nope"])
    capsys.readouterr()


def test_derived_levels_match_code() -> None:
    lv = e13.derived_levels(0.1)
    assert lv["coverage"] == e11.SCALE_LEVEL == e11.GBM_PARAMS["quantile"] == e10.LOC_LEVEL == 0.9
    assert (lv["nominal_mean"], lv["nominal_upper"], lv["low_deploy"]) == (e10.NOMINAL_MEAN, e10.NOMINAL_UPPER,
                                                                            e10.LOW_DEPLOY)
    assert e13.derived_levels(0.05) == {"alpha": 0.05, "coverage": 0.95, "nominal_mean": 0.94, "nominal_upper": 0.95,
                                        "low_deploy": 0.9}


# ----------------------------------------------------------------------------- 3 the patch


def _defaults() -> dict[str, float]:
    return {f"{m.__name__}.{n}": inspect.signature(getattr(m, n)).parameters["alpha"].default
            for m, n in e13.ALPHA_DEFAULTS}


def test_alpha_01_changes_nothing() -> None:
    before = e13.effective_values()
    objs = (ec.E7Config, uk_e7.evaluate, uk_e7_heavy.evaluate, uk_e7._load_gate1, e11.GBM_PARAMS)
    p = e13.apply_alpha(0.1)
    assert p.changes == []
    assert e13.effective_values() == before
    assert (ec.E7Config, uk_e7.evaluate, uk_e7_heavy.evaluate, uk_e7._load_gate1, e11.GBM_PARAMS) == objs
    assert set(_defaults().values()) == {0.1}


def test_alpha_05_values(patch05: e13.AlphaPatch) -> None:
    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    assert (cfg.alpha, cfg.gate1.alpha, cfg.delta, cfg.m_min) == (0.05, 0.05, 0.1, 9)
    assert dataclasses.asdict(cfg)["alpha"] == 0.05 and isinstance(cfg, e13.ec.E7Config.__mro__[1])
    assert e10.ALPHA == e11.ALPHA == e12o.ALPHA == 0.05
    assert e10.DELTA == e11.DELTA == 0.1
    assert set(_defaults().values()) == {0.05}
    assert e11.GBM_PARAMS["quantile"] == 0.95 and e11.SCALE_LEVEL == 0.95
    assert e10.LOC_LEVEL == e11.LOC_LEVEL == 0.95 and e10.LOC_TARGET == e11.LOC_TARGET == 0.88
    assert (e11.NOMINAL_MEAN, e11.NOMINAL_UPPER, e11.LOW_DEPLOY) == (0.94, 0.95, 0.9)
    assert uk_e7._load_gate1([Path("x")]) is None
    assert hasattr(uk_e7.evaluate, "__wrapped__") and hasattr(uk_e7_heavy.evaluate, "__wrapped__")
    assert {c.target.split("(")[0] for c in patch05.changes if c.kind == "default"} == set(_defaults())
    with pytest.raises(RuntimeError, match="already"):
        e13.apply_alpha(0.05)


def test_restore(patch05: e13.AlphaPatch) -> None:
    patch05.restore()
    assert set(_defaults().values()) == {0.1}
    assert ec.E7Config().alpha == 0.1 and e11.GBM_PARAMS["quantile"] == 0.9 and e11.ALPHA == 0.1
    assert not hasattr(uk_e7.evaluate, "__wrapped__")
    e13.apply_alpha(0.05).restore()  # can be applied again


def test_defaults_act(patch05: e13.AlphaPatch) -> None:
    rng = np.random.default_rng(0)
    s = rng.exponential(size=(40, 60))
    s[rng.random(s.shape) < 0.1] = np.nan
    assert e12o.global_q(s) == e12o.global_q(s, 0.05) != e12o.global_q(s, 0.1)
    assert e12o.pooled_split_q(s) == e12o.pooled_split_q(s, 0.05) != e12o.pooled_split_q(s, 0.1)
    err = np.array([[0.5, 3.0], [2.0, 0.1]])
    keep = np.ones_like(err, dtype=bool)
    w = np.array([1.0, 1.0])
    _c, _width, isc, _n, _k = e11.evaluate(err, keep, w)
    assert np.allclose(isc, 2.0 + (2.0 / 0.05) * np.array([0.5, 1.0]))
    _cov, isc10, _n = e10.coverage_and_score(err, keep, w)
    assert np.allclose(isc10, 2.0 + (2.0 / 0.05) * np.array([0.5, 1.0]))


# ----------------------------------------------------------------------------- 4 location wrapper


def _cheap_inputs(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    err = rng.exponential(size=(50, 12))
    keep = rng.random(err.shape) < 0.9
    keep[:, 3] = False  # a target without a pair
    hw = np.full(err.shape, 2.3)
    flag = np.zeros(12, dtype=bool)
    flag[[1, 5, 7]] = True
    return err, keep, hw, flag


def test_wrapper_reproduces_at_09() -> None:
    err, keep, hw, flag = _cheap_inputs(1)
    m0, lc0 = uk_e7.evaluate(err, keep, hw, 0.1, flag)
    m1, lc1 = e13._wrap_cheap_evaluate(uk_e7.evaluate, 0.9)(err, keep, hw, 0.1, flag)
    assert m1 == m0 and list(m1) == list(m0) and np.array_equal(lc0, lc1, equal_nan=True)
    res = uk_e7_heavy.MethodResult.symmetric("x", "gp", "abs", err, hw, keep, 0.0)
    h0, hl0 = uk_e7_heavy.evaluate(res, flag, 0.1)
    h1, _ = e13._wrap_heavy_evaluate(uk_e7_heavy.evaluate, 0.9)(res, flag, 0.1)
    assert h1 == h0 and list(h1) == list(h0)
    assert np.array_equal(hl0, lc0, equal_nan=True)


def test_wrapper_counts_095() -> None:
    err, keep, hw, flag = _cheap_inputs(2)
    m, lc = e13._wrap_cheap_evaluate(uk_e7.evaluate, 0.95)(err, keep, hw, 0.05, flag)
    has = ~np.isnan(lc)
    assert m["n_loc90"] == int(np.sum(lc[has] >= 0.95 - 1e-12))
    assert m["cal_share_loc90"] == pytest.approx(np.mean(lc[has & ~flag] >= 0.95 - 1e-12))
    assert m["flag_n_loc90"] == int(np.sum(lc[has & flag] >= 0.95 - 1e-12))
    m0, _ = uk_e7.evaluate(err, keep, hw, 0.05, flag)
    assert m0["n_loc90"] >= m["n_loc90"]
    assert {k: v for k, v in m.items() if "loc90" not in k} == {k: v for k, v in m0.items() if "loc90" not in k}


# ----------------------------------------------------------------------------- 5 guards


def test_guard_source_line(monkeypatch: pytest.MonkeyPatch) -> None:
    before = e13.effective_values()
    monkeypatch.setattr(e13, "EVAL_LITERAL", "lc >= 0.95 - 1e-12")
    with pytest.raises(RuntimeError, match="expected location lines"):
        e13.apply_alpha(0.05)
    assert e13.effective_values() == before


def test_guard_value(monkeypatch: pytest.MonkeyPatch) -> None:
    before = e13.effective_values()
    monkeypatch.setattr(e11, "SCALE_LEVEL", 0.8)
    with pytest.raises(RuntimeError, match="SCALE_LEVEL"):
        e13.apply_alpha(0.05)
    monkeypatch.undo()
    assert e13.effective_values() == before
    monkeypatch.setattr(e12o.global_q, "__defaults__", (0.2,))
    with pytest.raises(RuntimeError, match="global_q"):
        e13.apply_alpha(0.05)
    monkeypatch.undo()
    assert e13.effective_values() == before


# ----------------------------------------------------------------------------- 6 resume


def test_check_resume(tmp_path: Path) -> None:
    (tmp_path / e13.INFO_NAME).write_text(json.dumps({"alpha": 0.1}))
    e13.check_resume(tmp_path, 0.1, True)
    e13.check_resume(tmp_path, 0.05, False)
    with pytest.raises(RuntimeError, match="alpha = 0.1"):
        e13.check_resume(tmp_path, 0.05, True)


def test_info_content() -> None:
    p = e13.apply_alpha(0.05)
    try:
        info = e13.build_info("ours", 0.05, ["ours", "--alpha", "0.05"], p)
    finally:
        p.restore()
    assert info["alpha"] == 0.05 and info["changed"] and len(info["changes"]) == len(p.changes)
    assert {"e13_alpha.py", "e11_dev.py", "e12_ours.py", "uk_e7.py", "uk_e7_heavy.py"} <= set(info["code_sha256"])
    json.dumps(info, default=str)


# ----------------------------------------------------------------------------- 7 report


def test_report_criteria() -> None:
    assert rep.alpha_criteria(0.1) == {"nominal_mean": 0.89, "nominal_upper": 0.9, "low": 0.85}
    assert rep.alpha_criteria(0.05) == {"nominal_mean": 0.94, "nominal_upper": 0.95, "low": 0.9}
    m = rep.vo.Method("e11", "gam_nt_global", "abs", "krg")

    def rows(covs: list[float]) -> pd.DataFrame:
        return pd.DataFrame({"cov": covs, "width": 1.0, "inf_pairs": 0.0, "is": 2.0})

    assert rep.summarize(rows([0.95, 0.94, 0.955]), m, 0.05).nominal
    assert not rep.summarize(rows([0.93, 0.935, 0.932]), m, 0.05).nominal
    assert rep.summarize(rows([0.93, 0.935, 0.932]), m, 0.1).nominal
    assert rep.summarize(rows([0.85, 0.95, 0.95, 0.96]), m, 0.05).low == 0.25


def test_compare_csv() -> None:
    a = pd.DataFrame({"k": ["1", "2"], "v": ["0.5", "0.25"], "sec_x": ["1", "2"]})
    b = a.copy()
    b["sec_x"] = ["9", "9"]
    assert rep.compare_csv(a, b.iloc[::-1], ["k"])["diff"] == 0
    b.loc[1, "v"] = "0.250001"
    r = rep.compare_csv(a, b, ["k"])
    assert r["diff"] == 1 and r["max_rel"] > 0


# ----------------------------------------------------------------------------- 8 make_jobs --phase e13_alpha


def test_make_jobs_e13_alpha(tmp_path: Path) -> None:
    out = tmp_path / "jobs.txt"
    assert mj.main(["--phase", "e13_alpha", "--out", str(out)]) == 0
    jobs = mj.make_e13_alpha_jobs()
    lines = out.read_text().splitlines()
    assert len(lines) == len(jobs) and len({ln.split("\t")[0] for ln in lines}) == len(lines)
    want = {"aqi36": (30, 50), "aqi437": (30, 50), "aurn_pm25": (30, 50), "nrel_al": (30, 50), "aqs_pm25": (10, 20)}
    for drv in ("ours", "cheap", "heavy"):
        for ds, (a, b) in want.items():
            for sch in mj.SCHEMES:
                cover = sorted(d for j in jobs if (j.driver, j.dataset, j.scheme) == (drv, ds, sch)
                               for d in range(j.start, j.end))
                assert cover == list(range(a, b)), (drv, ds, sch)
    assert {j.cls for j in jobs} == {f"{d}a05_{ds}" for d in ("ours", "cheap", "heavy") for ds in want}
    n_probe = sum(j.probe for j in jobs)
    assert n_probe == 30 and all(j.probe for j in jobs[:n_probe]) and not any(j.probe for j in jobs[n_probe:])
    assert all(j.scheme == "cluster" and j.end - j.start == 1 for j in jobs if j.probe)
    for ln in lines:
        jid, cls, cmd = ln.split("\t")
        run = shlex.split(cmd.split(" && ", 1)[0].replace("${POOL_RESUME:-}", ""))
        drv = cls.split("a05_")[0]
        assert run[2:6] == ["code/e13_alpha.py", drv, "--alpha", "0.05"] and jid.startswith(f"a05_{drv}_")
        assert run[run.index("--splits-dir") + 1] == SPLITS
        assert run[run.index("--out-dir") + 1].startswith(f"runs/e13_alpha/{drv}/")
        assert ("--method-set snap jx" in cmd) == (drv == "heavy")
        assert f"cloud/check_chunk.py --kind {drv}" in cmd
    assert "probe chunks 30" in mj.e13_alpha_summary(jobs)
    assert mj.main(["--phase", "e13_alpha", "--out", str(out), "--datasets", "aqi36"]) == 2
    small = mj.make_e13_alpha_jobs(["aqi36"], limit_per_cell=2)
    assert len(small) == 3 * 4  # per driver: 2 cluster probes, one chunk each of random and isolated
    assert all(sum(j.end - j.start for j in small if (j.driver, j.scheme) == (d, s)) == 2
               for d in ("ours", "cheap", "heavy") for s in mj.SCHEMES)


# ----------------------------------------------------------------------------- slow: real runs


def _run(args: list[str]) -> None:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    subprocess.run([sys.executable, "-I", "code/e13_alpha.py", *args], cwd=ROOT, env=env, check=True,
                   capture_output=True)


def _common(drv: str, alpha: str, out: Path, extra: tuple[str, ...] = ()) -> list[str]:
    return [drv, "--alpha", alpha, "--splits-dir", SPLITS, "--data-dir", "data", "--out-dir", str(out),
            "--log-file", str(out.parent / f"{out.name}.log"), "--datasets", "aqi36", "--schemes", "cluster",
            "--deploy-start", "30", "--deploy-end", "31", *extra]


@pytest.mark.skipif(not SLOW, reason="E13_SLOW=1")
@pytest.mark.parametrize("drv", ["ours", "cheap", "heavy"])
def test_slow_reproduces_alpha_01(drv: str, tmp_path: Path) -> None:
    old = DRY / f"e12_{drv}" / "aqi36_cluster_30_31"
    if not old.is_dir():
        pytest.skip(f"{old} missing")
    out = tmp_path / drv
    _run(_common(drv, "0.1", out, ("--method-set", "snap", "jx") if drv == "heavy" else ()))
    res = rep.compare_dirs(drv, out, old, exclude=["gate1_n_unobserved", "gate1_mae_idw", "gate1_cov_b_idw",
                                                   "gate1_match"])
    assert all(r["diff"] == 0 and r["cells"] > 0 for r in res.values()), res
    info = json.loads((out / e13.INFO_NAME).read_text())
    assert info["alpha"] == 0.1 and not info["changed"]


@pytest.mark.skipif(not SLOW, reason="E13_SLOW=1")
def test_slow_cheap_alpha_05(tmp_path: Path) -> None:
    out = tmp_path / "cheap"
    _run(_common("cheap", "0.05", out))
    cfg = json.loads((out / "config.json").read_text())["config"]
    assert cfg["alpha"] == 0.05 and cfg["gate1"]["alpha"] == 0.05 and cfg["delta"] == 0.1
    info = json.loads((out / e13.INFO_NAME).read_text())
    assert info["alpha"] == 0.05 and info["effective_values"]["E7Config().alpha"] == 0.05
    dep = pd.read_csv(out / "deploy.csv")
    assert dep["gate1_match"].isna().all()
