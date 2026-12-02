"""Tests of code/e21_sens.py (E21 hyperparameter sensitivity of GapCal). Fast, synthetic data only (no data files).

1. Frozen values: read from the code, equal to the values the report cites, and every cited file:line holds its token.
2. Rules: gbm_params (max_iter, max_leaf_nodes), k_feat, fam_keep counts, fam_positions (reproducible, nested,
   seeded by the deployment only), select_fam, setting tags and the one-at-a-time list.
3. Arguments: parse_setting defaults, both option forms, refusals (values, two quantities, repeats, --fam-min-keep).
4. apply_patch: the frozen setting replaces nothing; every setting replaces only its own attributes and restore()
   brings all back; the wrappers do what the rules say (times uniform, family subset, GBM sizes on a real
   e12_ours.fit_scale fit, neighbours on real e11_dev functions) and record it; the guard refuses a second patch.
5. check_resume, the e21_sens.json entry checks and fields, compare.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e21_sens.py -q
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e12_splits as es
import e17_dev as e17d
import e21_sens as e21

S = e21.Setting


def _fam(n: int = 11) -> ec.GammaMasks:
    """A stored family pool: n masks of type "cluster", within 0..n-1, mask k = [10 k, 10 k + 1]."""
    return ec.GammaMasks(masks=tuple(np.array([10 * k, 10 * k + 1]) for k in range(n)),
                         types=np.full(n, 1), within=np.arange(n), fracs=np.linspace(0.01, 0.2, n),
                         n_clusters=np.full(n, -1))


# ----------------------------------------------------------------------------- 1 frozen values


def test_frozen_values() -> None:
    fz = e21.frozen_values()
    assert fz["n_cal_t"] == 1000 and fz["n_val_t"] == 500 and fz["n_test_t"] == 2000 and fz["half_frac"] == 0.5
    assert fz["gbm_params"] == {"loss": "quantile", "quantile": 0.9, "max_iter": 200, "learning_rate": 0.1,
                                "max_leaf_nodes": 15, "min_samples_leaf": 200}
    assert fz["gbm_max_samples"] == 200_000 and fz["n_folds"] == 5 and fz["floor_q"] == 0.01
    assert fz["k_feat"] == fz["k_feat_units"] == fz["k_feat_targets"] == 5


def test_sites_hold_their_tokens() -> None:
    for quantity, sites in e21.SITES.items():
        for site, token in sites:
            fname, line = site.split(":")
            text = (ROOT / "code" / fname).read_text().splitlines()[int(line) - 1]
            assert token in text, f"{quantity}: {site} does not hold {token!r}: {text!r}"


# ----------------------------------------------------------------------------- 2 rules


def test_gbm_params() -> None:
    before = dict(e11.GBM_PARAMS)
    assert e21.gbm_params(S()) == before
    for m, it in ((0.5, 100), (1.0, 200), (2.0, 400)):
        p = e21.gbm_params(S(gbm_iter_mult=m))
        assert p["max_iter"] == it and p["max_leaf_nodes"] == 15
        assert {k: v for k, v in p.items() if k != "max_iter"} == {k: v for k, v in before.items() if k != "max_iter"}
    for d, leaves in ((-1, 7), (0, 15), (1, 31)):
        p = e21.gbm_params(S(gbm_depth_shift=d))
        assert p["max_leaf_nodes"] == leaves and p["max_iter"] == 200 and "max_depth" not in p
    assert e11.GBM_PARAMS == before


def test_k_feat() -> None:
    assert [e21.k_feat(S(nbr_mult=n)) for n in (0.5, 1.0, 2.0)] == [3, 5, 10]


def test_fam_keep_counts() -> None:
    cases = {(11, 0.5): 6, (11, 0.25): 3, (43, 0.5): 22, (43, 0.25): 11, (39, 0.5): 20, (39, 0.25): 10,
             (11, 1.0): 11, (4, 0.25): 3, (2, 0.25): 2, (0, 0.5): 0}
    for (n, f), k in cases.items():
        assert e21.fam_keep(n, f) == k, (n, f)
    assert e21.fam_keep(11, 0.25, 5) == 5 and e21.fam_keep(11, 0.5, 5) == 6


def test_fam_positions_reproducible_and_nested() -> None:
    parts = ("aurn_pm25", "cluster", 1000)
    a = e21.fam_positions(11, 0.5, 3, parts)
    assert a.tolist() == e21.fam_positions(11, 0.5, 3, parts).tolist()
    assert a.size == 6 and np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() <= 10
    q = e21.fam_positions(11, 0.25, 3, parts)
    assert q.size == 3 and set(q.tolist()) <= set(a.tolist())
    assert e21.fam_positions(11, 1.0, 3, parts).tolist() == list(range(11))
    others = [e21.fam_positions(43, 0.5, 3, ("aqs_pm25", "cluster", j)).tolist() for j in range(1000, 1006)]
    assert len({tuple(o) for o in others}) == len(others)  # the seed depends on the deployment


def test_select_fam() -> None:
    g = _fam(11)
    parts = ("aurn_pm25", "cluster", 1003)
    sub = e21.select_fam(g, 0.5, 3, parts)
    pos = e21.fam_positions(11, 0.5, 3, parts)
    assert len(sub) == 6 and sub.within.tolist() == pos.tolist()
    assert [m.tolist() for m in sub.masks] == [g.masks[k].tolist() for k in pos]
    assert sub.fracs.tolist() == g.fracs[pos].tolist() and sub.types.tolist() == [1] * 6
    sensor, mask = ec.unit_index(sub)
    assert sensor.size == 12 and mask.tolist() == np.repeat(np.arange(6), 2).tolist()


def test_tags_and_one_at_a_time() -> None:
    ss = e21.one_at_a_time()
    tags = [s.tag() for s in ss]
    assert tags == ["frozen", "cal050", "cal025", "fam050", "fam025", "iter050", "iter200", "depthm1", "depthp1",
                    "nbr050", "nbr200"]
    assert all(len(s.changed()) == (0 if s.tag() == "frozen" else 1) for s in ss)
    assert S(fam_frac=0.25, fam_min_keep=5).tag() == "fam025_min5"


# ----------------------------------------------------------------------------- 3 arguments


def test_parse_setting() -> None:
    s, rest = e21.parse_setting(["--data-dir", "d", "--resume"])
    assert s == S() and rest == ["--data-dir", "d", "--resume"]
    s, rest = e21.parse_setting(["--out-dir", "o", "--gbm-depth-shift", "-1", "--fold-by", "mask"])
    assert s == S(gbm_depth_shift=-1) and rest == ["--out-dir", "o", "--fold-by", "mask"]
    assert e21.parse_setting(["--gbm-depth-shift=1"])[0] == S(gbm_depth_shift=1)
    assert e21.parse_setting(["--cal-frac=0.25"])[0] == S(cal_frac=0.25)
    assert e21.parse_setting(["--fam-frac", "0.5", "--fam-min-keep", "5"])[0] == S(fam_frac=0.5, fam_min_keep=5)
    assert e21.parse_setting(["--gbm-iter-mult", "2"])[0] == S(gbm_iter_mult=2.0)
    assert e21.parse_setting(["--nbr-mult", "0.5"])[0] == S(nbr_mult=0.5)
    bad = (["--cal-frac", "0.3"], ["--nbr-mult", "3"], ["--gbm-depth-shift", "2"], ["--gbm-iter-mult", "x"],
           ["--cal-frac", "0.5", "--nbr-mult", "2"], ["--cal-frac", "0.5", "--cal-frac", "0.25"], ["--fam-frac"],
           ["--fam-min-keep", "5"], ["--fam-frac", "0.5", "--fam-min-keep", "x"],
           ["--fam-frac", "0.5", "--fam-min-keep", "0"])
    for argv in bad:
        with pytest.raises(ValueError):
            e21.parse_setting(argv)


def test_main_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert e21.main([]) == 2 and e21.main(["--help"]) == 0
    with pytest.raises(SystemExit, match="one quantity"):
        e21.main(["run", "--cal-frac", "0.5", "--fam-frac", "0.5", "--out-dir", "x", "--splits-dir", "y"])
    with pytest.raises(SystemExit, match="required"):
        e21.main(["run", "--nbr-mult", "2"])
    assert e21.main(["settings"]) == 0
    assert "nbr200" in capsys.readouterr().out


# ----------------------------------------------------------------------------- 4 the patch


def _state() -> dict[str, Any]:
    return {"times": ec.times, "gamma_masks": ec.gamma_masks, "deployment": ec.deployment, "install": es.install,
            "fit_scale": e12o.fit_scale, "fit_fold_models": e11.fit_fold_models, "GBM_PARAMS": e11.GBM_PARAMS,
            "unit_neighbours": e11.unit_neighbours, "context_neighbours": e11.context_neighbours,
            "run_one": e17d.run_one, "write_outputs": e10.write_outputs, "K_FEAT": e11.K_FEAT,
            "flag": hasattr(ec, e21._PATCHED_FLAG)}


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a.keys() == b.keys() and all(a[k] is b[k] or (k == "flag" and a[k] == b[k]) for k in a)


EXPECTED = {"frozen": set(), "cal": {"times"}, "fam": {"install"}, "iter": {"fit_scale"}, "depth": {"fit_scale"},
            "nbr": {"unit_neighbours", "context_neighbours"}}


def test_frozen_replaces_nothing() -> None:
    before = _state()
    p = e21.apply_patch(S())
    assert p.changes == [] and p.seen == {} and _same(_state(), before) and not _state()["flag"]
    p.restore()
    assert _same(_state(), before)


@pytest.mark.parametrize("setting", e21.one_at_a_time()[1:], ids=lambda s: s.tag())
def test_each_setting_replaces_only_its_attributes(setting: e21.Setting) -> None:
    before = _state()
    p = e21.apply_patch(setting)
    after = _state()
    changed = {k for k in before if k != "flag" and after[k] is not before[k]}
    group = next(g for g in EXPECTED if setting.tag().startswith(g))
    assert changed == EXPECTED[group] | {"run_one"} and after["flag"]
    assert len(p.changes) == len(changed)
    with pytest.raises(RuntimeError):
        e21.apply_patch(setting)
    p.restore()
    assert _same(_state(), before)


class _DS:
    name = "toy"


def test_cal_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    ts = np.arange(1000, 2000)

    def times(ds: Any, obs: np.ndarray, scheme: str, i: int, cfg: Any = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return np.arange(5), ts.copy(), np.arange(3), np.arange(7)

    times.__module__ = "e7_common"
    monkeypatch.setattr(ec, "times", times)
    p = e21.apply_patch(S(cal_frac=0.25))
    tr, cal, val, te = ec.times(_DS(), np.arange(3), "cluster", 30)
    assert cal.tolist() == ts[2::4].tolist() and tr.size == 5 and val.size == 3 and te.size == 7
    assert p.seen["toy|cluster|30"] == {"n_cal_drawn": 1000, "n_cal_used": 250, "cal_drawn_span": [1000, 1999],
                                        "cal_used_span": [1002, 1998]}
    p.restore()
    assert ec.times is times


def test_family_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    g = _fam(11)

    def reader(ds: Any, obs: np.ndarray, cfg: Any, seed_parts: tuple[object, ...],
               exclude_type: str | None = None) -> ec.GammaMasks:
        return g if exclude_type is None else _fam(4)

    def install(splits_dir: Path | str) -> Any:
        ec.gamma_masks = reader

        def restore() -> None:
            ec.gamma_masks = es._ORIG["gamma_masks"]

        return restore

    install.__module__ = "e12_splits"
    monkeypatch.setattr(es, "install", install)
    p = e21.apply_patch(S(fam_frac=0.5))
    assert ec.gamma_masks is es._ORIG["gamma_masks"]  # only install puts the reduced reader in place
    restore_reader = es.install("anything")
    parts = ("toy", "cluster", 1004)
    sub = ec.gamma_masks(_DS(), np.arange(3), None, parts)
    again = ec.gamma_masks(_DS(), np.arange(3), None, parts)
    pos = e21.fam_positions(11, 0.5, 3, parts)
    assert len(sub) == 6 and sub.within.tolist() == again.within.tolist() == pos.tolist()
    assert len(ec.gamma_masks(_DS(), np.arange(3), None, parts, exclude_type="cluster")) == 4  # xm untouched
    assert p.seen["toy|cluster|1004"] == {"n_fam_stored": 11, "n_fam_used": 6, "fam_kept_positions": pos.tolist()}
    restore_reader()
    p.restore()
    assert es.install is install and ec.gamma_masks is es._ORIG["gamma_masks"]


def _scale_inputs(seed: int = 3) -> tuple[Any, ...]:
    rng = np.random.default_rng(seed)
    n_u, n_cal = 40, 60
    target = np.exp(rng.normal(size=(n_u, n_cal)))
    feats = tuple(rng.normal(size=(n_u, n_cal)).astype(np.float32) for _ in range(3))
    log_d1 = rng.normal(size=n_u)
    h_fit, h_cal = np.arange(0, 30), np.arange(30, 60)
    x_t = rng.normal(size=(3, 20, 4))
    return target, feats, log_d1, 0.1, np.arange(n_u) % 5, h_fit, h_cal, x_t


@pytest.mark.parametrize(("setting", "it", "leaves"), [(S(gbm_iter_mult=0.5), 100, 15), (S(gbm_depth_shift=-1), 200, 7)])
def test_gbm_wrapper_on_real_fit(setting: e21.Setting, it: int, leaves: int) -> None:
    args = _scale_inputs()
    params0 = e11.GBM_PARAMS
    p = e21.apply_patch(setting)
    p.current = "toy|cluster|1"
    fit = e12o.fit_scale(*args, 11, np.random.default_rng(11))
    p.current = None
    rec = p.seen["toy|cluster|1"]["gbm_fold_models"]
    assert len(rec) == 1 and rec[0]["max_iter"] == [it] and rec[0]["max_leaf_nodes"] == [leaves]
    assert rec[0]["n_models"] == 5 and rec[0]["max_depth"] == ["None"]
    assert fit.n_iter == it  # 1,200 rows: no early stopping, every model runs max_iter iterations
    assert e11.GBM_PARAMS is params0 and e11.fit_fold_models.__module__ == "e11_dev"
    # the GBM of e11_dev.run_deployment (called outside fit_scale) keeps the frozen trees
    m = e11.fit_fold_models(np.random.default_rng(0).normal(size=(500, 4)), np.ones(500), np.arange(500) % 5, 5, 0)
    assert {x.max_iter for x in m} == {200} and {x.max_leaf_nodes for x in m} == {15}
    p.restore()
    ref = e12o.fit_scale(*args, 11, np.random.default_rng(11))
    assert ref.n_iter == 200


def test_gbm_wrapper_iter2_matches_direct_fit() -> None:
    args = _scale_inputs(5)
    p = e21.apply_patch(S(gbm_iter_mult=2.0))
    fit = e12o.fit_scale(*args, 7, np.random.default_rng(7))
    p.restore()
    saved = e11.GBM_PARAMS
    try:
        e11.GBM_PARAMS = dict(saved, max_iter=400)
        direct = e12o.fit_scale(*args, 7, np.random.default_rng(7))
    finally:
        e11.GBM_PARAMS = saved
    assert np.array_equal(fit.h_u, direct.h_u) and np.array_equal(fit.h_t, direct.h_t) and fit.n_iter == 400


def test_neighbour_wrappers_on_real_functions() -> None:
    rng = np.random.default_rng(0)
    pts = rng.uniform(size=(30, 2))
    dist = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
    obs, unobs = np.arange(0, 26), np.arange(26, 30)
    masks = [np.array([0, 1]), np.array([5]), np.array([10, 11, 12])]
    ref_u = e11.unit_neighbours(dist, obs, masks, 10)
    ref_t = e11.context_neighbours(dist, unobs, obs, 10)
    assert e11.unit_neighbours(dist, obs, masks).shape[1] == 5  # frozen default
    p = e21.apply_patch(S(nbr_mult=2.0))
    p.current = "toy|cluster|2"
    nb_u = e11.unit_neighbours(dist, obs, masks)  # called as run_deployment does (e11_dev.py:711-712)
    nb_t = e11.context_neighbours(dist, unobs, obs)
    p.current = None
    assert np.array_equal(nb_u, ref_u) and np.array_equal(nb_t, ref_t)
    assert p.seen["toy|cluster|2"] == {"k_feat_units": [10], "k_feat_targets": [10]}
    p.restore()
    p = e21.apply_patch(S(nbr_mult=0.5))
    assert e11.unit_neighbours(dist, obs, masks).shape[1] == 3 and e11.context_neighbours(dist, unobs, obs).shape[1] == 3
    p.restore()
    assert e11.context_neighbours(dist, unobs, obs).shape[1] == 5


def test_guard_refuses_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ec, "gamma_masks", lambda *a, **k: None)
    with pytest.raises(RuntimeError):
        e21.apply_patch(S(nbr_mult=2.0))
    monkeypatch.undo()
    monkeypatch.setattr(e11, "GBM_PARAMS", dict(e11.GBM_PARAMS, max_iter=10))
    with pytest.raises(RuntimeError):
        e21.apply_patch(S())


# ----------------------------------------------------------------------------- 5 resume, json, compare


def test_check_resume(tmp_path: Path) -> None:
    d = tmp_path / "out"
    e21.check_resume(d, S(nbr_mult=2.0), False)  # nothing there
    d.mkdir()
    (d / "deploy.csv").write_text("dataset\n")
    with pytest.raises(RuntimeError):
        e21.check_resume(d, S(nbr_mult=2.0), True)
    with pytest.raises(RuntimeError):
        e21.check_resume(d, S(), False)
    e21.check_resume(d, S(), True)  # a frozen run may continue a frozen (e17_dev) directory
    (d / e21.INFO_NAME).write_text(json.dumps({"setting": asdict(S(nbr_mult=2.0))}))
    e21.check_resume(d, S(nbr_mult=2.0), True)
    with pytest.raises(RuntimeError):
        e21.check_resume(d, S(nbr_mult=2.0), False)
    with pytest.raises(RuntimeError):
        e21.check_resume(d, S(nbr_mult=0.5), True)
    with pytest.raises(RuntimeError):
        e21.check_resume(d, S(), True)


def _row(**kw: object) -> dict[str, object]:
    r: dict[str, object] = {"dataset": "toy", "scheme": "cluster", "deploy": 1000, "n_cal": 1000, "n_fit": 500,
                            "n_cal_half": 500, "n_masks": 11, "n_pseudo_units": 80, "gbm_raw_iter_krg": 150.0,
                            "gbm_raw_iter_lr": 160.0}
    r.update(kw)
    return r


def _writer(tmp_path: Path, s: e21.Setting, changes: bool = True) -> Any:
    p = e21.E21Patch(setting=s, changes=["x"] if changes else [])
    w = e21._InfoWriter(tmp_path, tmp_path / "splits", p, {"argv": ["t"]})
    w._stored["toy|cluster|1000"] = 11
    return w


def test_entry_checks(tmp_path: Path) -> None:
    w = _writer(tmp_path, S(), changes=False)
    e = w.entry(_row(), {})
    assert e["n_fam_used"] == e["n_fam_stored"] == 11 and e["n_cal_used"] == 1000 and e["k_feat_units"] == [5]
    with pytest.raises(RuntimeError):
        w.entry(_row(n_masks=10), {})
    w = _writer(tmp_path, S(fam_frac=0.5))
    seen = {"n_fam_stored": 11, "n_fam_used": 6, "fam_kept_positions": [0, 1, 2, 3, 4, 5]}
    assert w.entry(_row(n_masks=6), seen)["fam_kept_positions"] == [0, 1, 2, 3, 4, 5]
    with pytest.raises(RuntimeError):
        w.entry(_row(n_masks=5), dict(seen, n_fam_used=5))
    w = _writer(tmp_path, S(cal_frac=0.5))
    assert w.entry(_row(n_cal=500, n_fit=250, n_cal_half=250), {"n_cal_drawn": 1000})["n_cal_drawn"] == 1000
    for bad in (_row(n_cal=400, n_fit=200, n_cal_half=200), _row(n_cal=500, n_fit=200, n_cal_half=300)):
        with pytest.raises(RuntimeError):
            w.entry(bad, {"n_cal_drawn": 1000})
    w = _writer(tmp_path, S(nbr_mult=2.0))
    w.entry(_row(), {"k_feat_units": [10], "k_feat_targets": [10]})
    with pytest.raises(RuntimeError):
        w.entry(_row(), {"k_feat_units": [10], "k_feat_targets": [5]})
    w = _writer(tmp_path, S(gbm_depth_shift=1))
    fm = {"max_iter": [200], "max_leaf_nodes": [31], "max_depth": ["None"], "n_iter": [150] * 5, "n_models": 5}
    w.entry(_row(), {"gbm_fold_models": [fm, fm]})
    for bad_fm in ([fm], [fm, dict(fm, max_leaf_nodes=[15])], [fm, dict(fm, n_models=4)]):
        with pytest.raises(RuntimeError):
            w.entry(_row(), {"gbm_fold_models": bad_fm})


def test_info_file(tmp_path: Path) -> None:
    w = _writer(tmp_path, S(gbm_iter_mult=2.0))
    fm = {"max_iter": [400], "max_leaf_nodes": [15], "max_depth": ["None"], "n_iter": [300] * 5, "n_models": 5}
    w.patch.seen["toy|cluster|1000"] = {"gbm_fold_models": [fm, fm]}
    w.update([_row()], [{"dataset": "toy", "scheme": "cluster", "deploy": 1001, "error": "ValueError('x')"}])
    info = json.loads((tmp_path / e21.INFO_NAME).read_text())
    assert info["setting"] == asdict(S(gbm_iter_mult=2.0)) and info["tag"] == "iter200"
    assert info["quantities"]["gbm_iter"]["frozen"] == 200 and info["quantities"]["gbm_iter"]["used"] == 400
    assert info["gbm_params_used"]["max_iter"] == 400 and info["k_feat_used"] == 5
    assert set(info["code_sha256"]) >= {"e21_sens.py", "e17_dev.py", "e14_sens.py", "e12_ours.py", "e11_dev.py"}
    dep = info["deployments"]["toy|cluster|1000"]
    assert dep["gbm_fold_models"] == [fm, fm] and dep["observed_by_wrappers"] == ["gbm_fold_models"]
    assert info["failures"] == {"toy|cluster|1001": "ValueError('x')"} and info["runs"] == [{"argv": ["t"]}]
    # a resumed run keeps the entries it did not compute and adds its own run
    w2 = e21._InfoWriter(tmp_path, tmp_path / "splits", e21.E21Patch(setting=S(gbm_iter_mult=2.0)), {"argv": ["u"]})
    w2.update([_row()], [])
    info2 = json.loads((tmp_path / e21.INFO_NAME).read_text())
    assert info2["deployments"] == info["deployments"] and [r["argv"] for r in info2["runs"]] == [["t"], ["u"]]


def _csv_dir(path: Path, cov: float, sec: float) -> Path:
    path.mkdir()
    pd.DataFrame({"dataset": ["toy"] * 2, "scheme": ["cluster"] * 2, "deploy": [1, 1], "sensor": [3, 4],
                  "base": ["krg"] * 2, "variant": ["gam_t_global_f01"] * 2, "cov": [0.9, cov]}
                 ).to_csv(path / "targets.csv", index=False)
    pd.DataFrame({"dataset": ["toy"], "scheme": ["cluster"], "deploy": [1], "n_cal": [1000], "sec_total": [sec]}
                 ).to_csv(path / "deploy.csv", index=False)
    return path


def test_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = _csv_dir(tmp_path / "a", 0.8, 1.0)
    b = _csv_dir(tmp_path / "b", 0.8, 9.0)  # timing columns are not compared
    c = _csv_dir(tmp_path / "c", 0.7, 1.0)
    assert e21.main(["compare", "--new", str(a), "--old", str(b)]) == 0
    assert e21.main(["compare", "--new", str(a), "--old", str(c), "--out", str(tmp_path / "cmp.txt")]) == 1
    out = capsys.readouterr().out
    assert "IDENTICAL" in out and "DIFFERENT" in out and "DIFFERENT" in (tmp_path / "cmp.txt").read_text()
