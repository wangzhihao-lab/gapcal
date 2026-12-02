"""Tests of code/e17_dev.py (E17 development floors) and its cloud tools. Fast, synthetic data only; no experiment.

1. Naming: phi_tag, the eight S floor variants (gam_t_<cal>_fXX), the six O variants (gam_t_<cal>_oXX) and the four
   reference rows (loo_global_sc, gam_nt_global, gamma_global, g).
2. floor_quantile: phi = 0.01 returns the existing floor unchanged; for phi = 0.25, 0.50, 0.75 the quantile of the
   array already floored at the 1% quantile equals the quantile of the raw predictions bit for bit (with NaN, ties at
   the floor and duplicated values), and max(max(x, f_0.01), f_phi) = max(x, f_phi) for the targets; too few values
   raise; phi below 0.01 raises.
3. Half-widths: with phi = 0.01 the variants are scaled_halfwidths on fit_scale's arrays (the e12_ours expressions);
   the O half-widths (q of f01, target scale raised) are pointwise >= f01 and check_not_narrower accepts them, and
   rejects a narrower array or a different NaN pattern.
3b. Folds by mask (--fold-by mask): all units of a mask share a fold, every fold holds floor or ceil(n_masks / 5)
   masks, the draw is reproducible from the seed, fewer masks than folds raise.
4. make_jobs --phase e17_dev: ranges of plan/E17_design.md sections 2 and 2.1, 243 chunks / 272 deployments / 7
   classes / 14 probe chunks, every deployment once (admin, fam, synth), commands (fam: its splits directory and
   --fold-by mask; the other lines unchanged) and check part, parsed by run_pool_mem, admin and fam ranges equal to
   their admin_units.csv.
3c. Mask-weighted (HCP) rows: mask_weighted_q equals the sequence form of e7_ours.ours_m (one array per mask) with
   NaN, empty masks, all-NaN masks, unequal mask sizes and ties; K = 0 and too few masks give inf; one unit per mask
   gives e12_ours.global_q; bad inputs raise; the gam_t_global_f01_gw expression has the multiplication order of
   e12_ours.scaled_halfwidths.
5. check_chunk --kind e17 on hand-made CSVs: complete chunk passes; a missing variant, a floor mismatch, an O row
   narrower or less covering than f01 fail; a decreasing S width is a note by default and a problem with
   --monotone strict.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_dev.py -q
"""

from __future__ import annotations

import csv
import math
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import check_chunk as cc
import e7_ours as eo
import e11_dev as e11
import e12_ours as e12o
import e17_dev as e17
import make_jobs as mj
import run_pool_mem as rpm

# ----------------------------------------------------------------------------- 1 naming


def test_phi_tag_and_variants() -> None:
    assert [e17.phi_tag(p) for p in e17.PHIS] == ["01", "25", "50", "75"]
    assert e17.PHIS[0] == e11.FLOOR_Q
    assert e17.PHI_VARIANTS == ("gam_t_global_f01", "gam_t_match_f01", "gam_t_global_f25", "gam_t_match_f25",
                                "gam_t_global_f50", "gam_t_match_f50", "gam_t_global_f75", "gam_t_match_f75")
    assert e17.O_VARIANTS == ("gam_t_global_o25", "gam_t_match_o25", "gam_t_global_o50", "gam_t_match_o50",
                              "gam_t_global_o75", "gam_t_match_o75")
    assert e17.REF_VARIANTS == ("loo_global_sc", "gam_nt_global", "gamma_global", "g")
    assert set(e17.E11_REF_VARIANTS) <= set(e11.VARIANTS)
    # the 18 rows of the development runs keep their order; the two mask-weighted rows come last
    assert e17.OUTPUT_VARIANTS[:18] == (*e17.PHI_VARIANTS, *e17.O_VARIANTS, *e17.REF_VARIANTS)
    assert e17.GW_VARIANTS == ("hcp_jk", "gam_t_global_f01_gw")
    assert e17.OUTPUT_VARIANTS == (*e17.PHI_VARIANTS, *e17.O_VARIANTS, *e17.REF_VARIANTS, *e17.GW_VARIANTS)
    assert len(set(e17.OUTPUT_VARIANTS)) == 20
    assert set(e17.O_PHIS) < set(e17.PHIS)
    assert e17.E12_NAMES == {"gam_t_global_f01": "gam_t_global", "gam_t_match_f01": "gam_t_match"}
    for bad in (0.0, 1.0, 0.125):
        with pytest.raises(ValueError):
            e17.phi_tag(bad)


# ----------------------------------------------------------------------------- 2 floors


def _raw(seed: int, shape: tuple[int, int] = (60, 40)) -> np.ndarray:
    """Positive predictions with NaN, duplicates and a heavy lower tail."""
    rng = np.random.default_rng(seed)
    x = np.exp(rng.normal(size=shape)) * rng.uniform(0.5, 2.0, size=(shape[0], 1))
    x[rng.random(shape) < 0.03] = np.nan
    x[:, :3] = x[0, 0]  # ties
    x[5] = np.round(x[5], 1)  # duplicates
    return x


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_floor_quantile_equals_raw(seed: int) -> None:
    raw_u = _raw(seed)
    raw_t = _raw(seed + 100, (30, 7))
    fin = raw_u[np.isfinite(raw_u)]
    f01 = float(np.quantile(fin, e11.FLOOR_Q))  # what e11_dev._floored computes
    fl_u, fl_t = np.maximum(raw_u, f01), np.maximum(raw_t, f01)
    assert e17.floor_quantile(fl_u, f01, 0.01) == f01
    for phi in e17.PHIS[1:]:
        got = e17.floor_quantile(fl_u, f01, phi)
        want = float(np.quantile(fin, phi))
        assert got == want  # bit for bit
        assert got >= f01
        np.testing.assert_array_equal(e17.raise_floor(fl_u, got), np.maximum(raw_u, want))
        np.testing.assert_array_equal(e17.raise_floor(fl_t, got), np.maximum(raw_t, want))


def test_floor_quantile_many_ties_at_floor() -> None:
    raw = np.r_[np.full(30, 0.5), np.linspace(1.0, 2.0, 70)]
    f01 = float(np.quantile(raw, 0.01))
    fl = np.maximum(raw, f01)
    assert e17.floor_quantile(fl, f01, 0.5) == float(np.quantile(raw, 0.5))
    with pytest.raises(ValueError):  # 30 % of the values sit at the floor: the 25 % quantile is not guaranteed
        e17.floor_quantile(fl, f01, 0.25)


def test_floor_quantile_rejects() -> None:
    with pytest.raises(ValueError):
        e17.floor_quantile(np.array([1.0, 2.0, 3.0]), 1.0, 0.25)  # sorted position 0 is at the floor
    with pytest.raises(ValueError):
        e17.floor_quantile(np.linspace(1, 2, 100), 1.0, 0.005)
    assert np.isnan(e17.raise_floor(np.array([np.nan, 0.1]), 0.5)[0])


def test_floored_quantile_at_one_percent_is_not_recomputed() -> None:
    """Why phi = 0.01 returns the stored floor: the 1% quantile of the floored array can exceed it."""
    raw = np.linspace(0.0, 1.0, 1001) ** 3
    f01 = float(np.quantile(raw, 0.01))
    fl = np.maximum(raw, f01)
    assert e17.floor_quantile(fl, f01, 0.01) == f01
    assert float(np.quantile(fl, 0.01)) >= f01


# ----------------------------------------------------------------------------- 3 half-widths


def test_f01_halfwidths_are_e12_expressions() -> None:
    rng = np.random.default_rng(7)
    n_u, n_cal, n_test, n_t = 25, 40, 30, 4
    s = np.abs(rng.normal(size=(n_u, n_cal)))
    s[rng.random(s.shape) < 0.05] = np.nan
    h_u = np.exp(rng.normal(size=(n_u, n_cal)))
    h_t = np.exp(rng.normal(size=(n_test, n_t)))
    m_idx = np.stack([rng.choice(n_u, 10, replace=False) for _ in range(n_t)])
    m_idx[0, -2:] = -1
    f01 = float(np.quantile(h_u, 0.01))
    hu, ht = np.maximum(h_u, f01), np.maximum(h_t, f01)
    ones = np.ones(n_t)
    g = e12o.scaled_halfwidths(s, hu, None, ones, ht)
    m = e12o.scaled_halfwidths(s, hu, m_idx, ones, ht)
    hu2 = e17.raise_floor(hu, e17.floor_quantile(hu, f01, 0.01))
    ht2 = e17.raise_floor(ht, e17.floor_quantile(hu, f01, 0.01))
    np.testing.assert_array_equal(e12o.scaled_halfwidths(s, hu2, None, ones, ht2), g)
    np.testing.assert_array_equal(e12o.scaled_halfwidths(s, hu2, m_idx, ones, ht2), m)


def test_o_halfwidths_not_narrower() -> None:
    rng = np.random.default_rng(11)
    n_u, n_cal, n_test, n_t = 30, 50, 40, 5
    s = np.abs(rng.normal(size=(n_u, n_cal)))
    raw_u = np.exp(rng.normal(size=(n_u, n_cal)))
    raw_t = np.exp(rng.normal(size=(n_test, n_t)))
    m_idx = np.stack([rng.choice(n_u, 12, replace=False) for _ in range(n_t)])
    f01 = float(np.quantile(raw_u, 0.01))
    hu, ht = np.maximum(raw_u, f01), np.maximum(raw_t, f01)
    ones = np.ones(n_t)
    for idx in (None, m_idx):
        w01 = e12o.scaled_halfwidths(s, hu, idx, ones, ht)
        for phi in e17.O_PHIS:
            f = e17.floor_quantile(hu, f01, phi)
            w_o = e12o.scaled_halfwidths(s, hu, idx, ones, e17.raise_floor(ht, f))
            e17.check_not_narrower(w_o, w01, "test")
            assert (w_o > w01).any()  # some targets are below f_phi
            w_s = e12o.scaled_halfwidths(s, e17.raise_floor(hu, f), idx, ones, e17.raise_floor(ht, f))
            assert not np.array_equal(w_s, w_o)  # the S family changes q, the O family does not
    with pytest.raises(RuntimeError):
        e17.check_not_narrower(w01 * 0.999, w01, "narrower")
    nan_o = w01.copy()
    nan_o[0, 0] = np.nan
    with pytest.raises(RuntimeError):
        e17.check_not_narrower(nan_o, w01, "nan")
    with pytest.raises(RuntimeError):
        e17.check_not_narrower(w01[:, :2], w01, "shape")


# ----------------------------------------------------------------------------- 3b folds by mask


def test_mask_folds() -> None:
    sizes = np.array([3, 5, 1, 7, 2, 4, 6, 3, 2, 5, 9])  # 11 masks, as the AURN fam pool
    unit_mask = np.repeat(np.arange(sizes.size), sizes)
    fold = e17.mask_folds(unit_mask, sizes.size, e11.N_FOLDS, 1234)
    assert fold.shape == unit_mask.shape and set(fold.tolist()) == set(range(e11.N_FOLDS))
    for k in range(sizes.size):
        assert np.unique(fold[unit_mask == k]).size == 1
    per_fold = np.bincount([int(fold[unit_mask == k][0]) for k in range(sizes.size)], minlength=e11.N_FOLDS)
    assert per_fold.min() >= sizes.size // e11.N_FOLDS and per_fold.max() <= -(-sizes.size // e11.N_FOLDS)
    np.testing.assert_array_equal(fold, e17.mask_folds(unit_mask, sizes.size, e11.N_FOLDS, 1234))
    perm = np.random.default_rng(1234).permutation(sizes.size)
    assert int(fold[unit_mask == perm[0]][0]) == 0 and int(fold[unit_mask == perm[6]][0]) == 1
    with pytest.raises(ValueError):
        e17.mask_folds(np.repeat(np.arange(4), 3), 4, e11.N_FOLDS, 1)
    with pytest.raises(ValueError):
        e17.mask_folds(np.array([0, 7]), 6, e11.N_FOLDS, 1)
    # every fold model has training rows: no fold holds all units
    x = np.random.default_rng(0).normal(size=(unit_mask.size, 4))
    models = e11.fit_fold_models(x, np.abs(x[:, 0]) + 0.1, fold, e11.N_FOLDS, 0)
    assert len(models) == e11.N_FOLDS


def test_run_one_rejects_unknown_fold_by() -> None:
    with pytest.raises(ValueError):
        e17.run_one(None, "cluster", 0, None, fold_by="unit")  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- 3c mask-weighted rows


def _seq_form(scores: np.ndarray, unit_mask: np.ndarray, n_masks: int, alpha: float = e17.ALPHA) -> float:
    return eo.ours_m([scores[unit_mask == k].ravel() for k in range(n_masks)], alpha)


@pytest.mark.parametrize("seed", range(12))
def test_mask_weighted_q_equals_sequence_form(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_masks = int(rng.integers(10, 45))
    sizes = rng.integers(0, 9, size=n_masks)  # some masks hold no unit
    unit_mask = rng.permutation(np.repeat(np.arange(n_masks), sizes))  # rows of a mask need not be contiguous
    n_t = int(rng.integers(5, 40))
    s = np.abs(rng.standard_t(3, size=(unit_mask.size, n_t))) * rng.uniform(0.2, 5.0, size=(unit_mask.size, 1))
    s[rng.random(s.shape) < 0.2] = np.nan
    s[:, :2] = np.round(s[:, :2], 1)  # ties
    full_nan = np.flatnonzero(np.isin(unit_mask, [m for m in range(n_masks) if sizes[m]][:2]))
    s[full_nan] = np.nan  # two masks without any valid score
    for alpha in (0.1, 0.2, 0.05):
        got = e17.mask_weighted_q(s, unit_mask, n_masks, alpha)
        assert got == _seq_form(s, unit_mask, n_masks, alpha)
    assert e17.mask_weighted_q(s, unit_mask, n_masks) == e17.mask_weighted_q(s, unit_mask, n_masks, e17.ALPHA)


def test_mask_weighted_q_edge_cases() -> None:
    rng = np.random.default_rng(3)
    s = np.abs(rng.normal(size=(12, 30)))
    um = np.repeat(np.arange(5), [1, 2, 3, 4, 2])
    # K = 5 masks: 5 / 6 < 0.9, the finite weight never reaches 1 - alpha
    assert e17.mask_weighted_q(s, um, 5) == math.inf == _seq_form(s, um, 5)
    # K = 9: 9 / 10 reaches 0.9 exactly (within the tolerance), the largest score of the masks is returned
    um9 = np.arange(12) % 9
    assert e17.mask_weighted_q(s, um9, 9) == _seq_form(s, um9, 9)
    assert math.isfinite(e17.mask_weighted_q(s, um9, 9))
    # K = 0: every score NaN, or no row at all
    assert e17.mask_weighted_q(np.full((4, 3), np.nan), np.array([0, 0, 1, 1]), 2) == math.inf
    assert e17.mask_weighted_q(np.empty((0, 5)), np.empty(0, dtype=int), 3) == math.inf
    assert _seq_form(np.full((4, 3), np.nan), np.array([0, 0, 1, 1]), 2) == math.inf
    # one unit per mask: the weights are those of e12_ours.global_q
    s2 = np.abs(rng.normal(size=(40, 25)))
    s2[rng.random(s2.shape) < 0.1] = np.nan
    assert e17.mask_weighted_q(s2, np.arange(40), 40) == e12o.global_q(s2)
    # unequal masks: a mask of 30 easy units weighs as much as a mask of one hard unit, not 30 times more
    um2 = np.r_[np.zeros(30, dtype=int), np.arange(1, 11)]
    s3 = np.r_[np.full((30, 25), 0.1), 1.0 + np.abs(rng.normal(size=(10, 25)))]
    assert e17.mask_weighted_q(s3, um2, 11) == _seq_form(s3, um2, 11)
    assert e17.mask_weighted_q(s3, um2, 11) > e12o.global_q(s3)
    with pytest.raises(ValueError):
        e17.mask_weighted_q(s[0], um, 5)
    with pytest.raises(ValueError):
        e17.mask_weighted_q(s, um[:-1], 5)
    with pytest.raises(ValueError):
        e17.mask_weighted_q(s, um, 4)
    with pytest.raises(ValueError):
        e17.mask_weighted_q(s, um - 1, 5)


def test_gw_halfwidth_multiplication_order() -> None:
    """(q ones)[None, :] h_t is scaled_halfwidths' w[None, :] * scale_t with w = q * pre_t, bit for bit."""
    rng = np.random.default_rng(5)
    n_u, n_cal, n_test, n_t = 30, 20, 15, 6
    s = np.abs(rng.normal(size=(n_u, n_cal)))
    h_u = np.exp(rng.normal(size=(n_u, n_cal)))
    h_t = np.exp(rng.normal(size=(n_test, n_t)))
    ones = np.ones(n_t)
    q = e12o.global_q(s / h_u)
    np.testing.assert_array_equal((q * ones)[None, :] * h_t, e12o.scaled_halfwidths(s, h_u, None, ones, h_t))
    um = np.arange(n_u) % 12
    q_gw = e17.mask_weighted_q(s / h_u, um, 12)
    w = (q_gw * ones)[None, :] * h_t
    assert w.shape == (n_test, n_t) and np.isfinite(w).all()


# ----------------------------------------------------------------------------- 4 job list


def test_e17_job_list() -> None:
    jobs = mj.make_e17_dev_jobs()
    assert len(jobs) == 243
    assert sum(j.end - j.start for j in jobs) == 272
    assert {j.cls for j in jobs} == {"e17_aqi36", "e17_aqi437", "e17_aqs_pm25", "e17_aurn_pm25", "e17fam_aqi437",
                                     "e17fam_aqs_pm25", "e17fam_aurn_pm25"}
    assert sum(j.probe for j in jobs) == 14 and all(j.probe for j in jobs[:14])
    assert abs(sum(j.est_sec for j in jobs) / 3600 - 35.41) < 0.01
    assert abs(sum(j.est_sec for j in jobs if j.split == "fam") / 3600 - 13.88) < 0.01
    assert len({j.name for j in jobs}) == len(jobs)
    cover: dict[tuple[str, str, str], list[int]] = {}
    for j in jobs:
        cover.setdefault((j.split, j.dataset, j.scheme), []).extend(range(j.start, j.end))
        if j.split in ("admin", "fam"):
            assert j.end - j.start == 1 and j.scheme == "cluster"
        if j.dataset in ("aqi437", "aqs_pm25"):
            assert j.end - j.start == 1
        assert (j.cls.startswith("e17fam_")) == (j.split == "fam")
    want = {("admin", "aqi437", "cluster"): range(1000, 1040), ("admin", "aqs_pm25", "cluster"): range(1000, 1044),
            ("admin", "aurn_pm25", "cluster"): range(1000, 1012)}
    want.update({("fam", ds, sch): r for (_s, ds, sch), r in list(want.items())})
    for ds in ("aqi36", "aqi437", "aurn_pm25"):
        for sch in ("cluster", "isolated"):
            want[("synth", ds, sch)] = range(30, 40)
    for sch in ("cluster", "isolated"):
        want[("synth", "aqs_pm25", sch)] = range(10, 20)
    assert {k: sorted(v) for k, v in cover.items()} == {k: list(v) for k, v in want.items()}


def test_e17_job_commands_and_pool_parse(tmp_path: Path) -> None:
    jobs = mj.make_e17_dev_jobs()
    for j in jobs:
        run, sep, check = j.command().partition(" ${POOL_RESUME:-} && ")
        assert sep
        r, c = shlex.split(run), shlex.split(check)
        assert r[:4] == [".venv/bin/python", "-I", "code/e17_dev.py", "run"]
        assert r[r.index("--splits-dir") + 1] == {"admin": "splits/admin_20261111", "fam": "splits/admin_fam_20261112",
                                                  "synth": "splits/cloud_c9i_20261111"}[j.split]
        if j.split == "fam":
            assert r[r.index("--fold-by") + 1] == "mask"
        else:
            assert "--fold-by" not in r
        assert r[r.index("--out-dir") + 1] == f"runs/e17_dev/{j.split}/{j.block}" == c[c.index("--out-dir") + 1]
        assert r[r.index("--log-file") + 1] == f"logs/e17_dev_{j.split}_{j.block}.log"
        assert c[2:5] == ["cloud/check_chunk.py", "--kind", "e17"]
        assert j.name == f"e17_{j.split}_{j.block}"
    lst = tmp_path / "jobs.txt"
    lst.write_text("".join(j.line() + "\n" for j in jobs))
    parsed = rpm.parse_list(rpm.filtered_lines(lst.read_text()))
    assert [p.id for p in parsed] == [j.name for j in jobs]


def test_e17_job_filters_and_admin_file() -> None:
    small = mj.make_e17_dev_jobs(["aurn_pm25", "aqi36"], ["cluster"], 1)
    assert sorted(j.name for j in small) == ["e17_admin_aurn_pm25_cluster_1000_1001",
                                             "e17_fam_aurn_pm25_cluster_1000_1001",
                                             "e17_synth_aqi36_cluster_30_31", "e17_synth_aurn_pm25_cluster_30_31"]
    with pytest.raises(ValueError):
        mj.make_e17_dev_jobs(["nrel_al"])
    with pytest.raises(ValueError):
        mj.make_e17_dev_jobs(None, ["random"])
    csv_path = ROOT / "splits" / "admin_20261111" / "admin_units.csv"
    if not csv_path.exists():
        pytest.skip("admin splits not present")
    assert mj.check_e17_admin(csv_path) == []
    assert mj.check_e17_admin(csv_path, {"aqi437": (1000, 1039)}) != []
    fam_csv = ROOT / mj.E17_FAM_SPLITS_DIR / "admin_units.csv"
    if fam_csv.exists():
        assert mj.check_e17_admin(fam_csv) == []


# ----------------------------------------------------------------------------- 5 check_chunk


def _write_chunk(d: Path, deploys: list[int], *, drop: str | None = None, widths_down: bool = False,
                 bad_floor: bool = False, o_narrow: bool = False, o_lowcov: bool = False) -> None:
    d.mkdir(parents=True, exist_ok=True)
    cols = list(e11.TARGET_COLUMNS)
    with (d / "targets.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for dep in deploys:
            for base in e11.BASES:
                for k, var in enumerate(e17.OUTPUT_VARIANTS):
                    if var == drop:
                        continue
                    for sensor in (3, 7):
                        rank = e17.PHIS.index(next(p for p in e17.PHIS if var.endswith(e17.phi_tag(p)))) \
                            if var in e17.PHI_VARIANTS else 0
                        width = 10.0 + (-rank if widths_down else rank)
                        cov = 0.9
                        if var in e17.O_VARIANTS:
                            width += -0.5 if o_narrow and var == "gam_t_match_o50" else 1.0
                            cov += -0.01 if o_lowcov and var == "gam_t_global_o75" else 0.02
                        w.writerow({**dict.fromkeys(cols, ""), "dataset": "aqi36", "scheme": "cluster",
                                    "deploy": dep, "sensor": sensor, "base": base, "variant": var,
                                    "cov": cov, "width": width + 0.0 * k})
    floors = {f"h_floor_f{e17.phi_tag(p)}_{b}": 1.0 + p for p in e17.PHIS for b in e11.BASES}
    raw = {f"h_floor_raw_{b}": floors[f"h_floor_f01_{b}"] + (0.5 if bad_floor else 0.0) for b in e11.BASES}
    with (d / "deploy.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "scheme", "deploy", *floors, *raw])
        w.writeheader()
        for dep in deploys:
            w.writerow({"dataset": "aqi36", "scheme": "cluster", "deploy": dep, **floors, **raw})


def test_check_chunk_e17(tmp_path: Path) -> None:
    ok = tmp_path / "ok"
    _write_chunk(ok, [30, 31])
    problems, notes = cc.check_e12("e17", ok, "aqi36", "cluster", 30, 32)
    assert problems == [] and notes and notes[0].startswith("widths decreasing as phi grows: 0 of 48")
    miss = tmp_path / "miss"
    _write_chunk(miss, [30], drop="gam_t_match_f50")
    problems, _ = cc.check_e12("e17", miss, "aqi36", "cluster", 30, 31)
    assert any("gam_t_match_f50" in p for p in problems)
    bad = tmp_path / "bad"
    _write_chunk(bad, [30], bad_floor=True)
    problems, _ = cc.check_e12("e17", bad, "aqi36", "cluster", 30, 31)
    assert any("h_floor_raw" in p for p in problems)
    for flag, word in (("o_narrow", "o50 width"), ("o_lowcov", "o75 cov")):
        d = tmp_path / flag
        _write_chunk(d, [30], **{flag: True})
        problems, _ = cc.check_e12("e17", d, "aqi36", "cluster", 30, 31, monotone="off")
        assert len(problems) == 1 and "O rows below f01" in problems[0] and word in problems[0]
    down = tmp_path / "down"
    _write_chunk(down, [30], widths_down=True)
    problems, notes = cc.check_e12("e17", down, "aqi36", "cluster", 30, 31)
    assert problems == [] and "24 of 24" in notes[0]
    problems, _ = cc.check_e12("e17", down, "aqi36", "cluster", 30, 31, monotone="strict")
    assert len(problems) == 1 and "24 of 24" in problems[0]
    problems, notes = cc.check_e12("e17", down, "aqi36", "cluster", 30, 31, monotone="off")
    assert problems == [] and notes == []
    (ok / "failures.csv").write_text("dataset,scheme,deploy,error\naqi36,cluster,31,x\n")
    problems, _ = cc.check_e12("e17", ok, "aqi36", "cluster", 30, 32)
    assert any("failures.csv" in p for p in problems)
