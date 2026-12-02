"""Tests of code/e5_run.py (E5 deep-backbone driver) and code/uk_e5_simple.py (the E5 blocks, the simple bases).

* Blocks, by hand on a synthetic network and on AQI-36: usable (the rule of e5_ignnk._eval_blocks and
  e5_kits._eval_blocks, decided on O only), inside the evaluation window and tiled from its start, disjoint, the counts
  (42 / 84, scaled down as uk_gate1.sample_times when fewer than 126 blocks are usable), the seed rule, reproducible,
  the same for the deep driver as for uk_e5_simple (no base enters); e5_block_times returns E7's train times.
* uk_e5_simple.main: e7_common.times replaced by the block times only in this process, --variants-upto 0 and no gate-1
  check forced, its sha256 added once to the code hashes.
* The identity check of plan/E5_design.md 6.5 on AQI-36 (two deployments, slow: about 10 s each): the deep backbone is
  replaced by a stub whose predict_groups returns E7's KRG (e7_common.predict_static with the same context, targets and
  steps); pool b, the residuals of the used pseudo-units and the T predictions of the driver equal
  e7_common.scp_pools (b), unit_residuals and predict_static on the same blocks bit for bit; the half-widths and the
  per-target coverage of scp_b, ours_m (k_u = 50, 100, 200), ours_pac and ours_pac_sep equal those of KRG in
  uk_e7.run_deployment with the block times (what uk_e5_simple runs), and so do the geometry and flag columns of
  sites.csv. Pools a and c (one mask per block in E5, one per step in E7) are checked against their own rule.
* The rows of every pool and of the test pairs do not depend on the backbone; T's readings replaced by random numbers
  change no pool, unit residual, T prediction or half-width; non-finite predictions and a wrong window are refused.
* Training calls (the adapters' train functions replaced by recorders): V, the seeds, the window, the epochs override,
  W, IGNNK n_mask = |T|, KITS n_total = |O| + |T| with T as validation-graph nodes (the calls of the adapters' smoke()).
* main: a KITS VirtualNodeError goes to failures.csv as kits_virtual_nodes and --resume does not retry it, an ordinary
  error is retried; IGNNK end to end (AQI-36 random hold-out deployment 0, 1 epoch): outputs readable by
  uk_e7_report.read_group, train.csv, config.json, and --resume redoes nothing.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e5_run.py -o log_cli=true --log-cli-level=INFO
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import sys
import types
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e5_ignnk as ei
import e5_kits as ek
import e5_run as e5
import e7_common as ec
import uk_e5_simple as simple
import uk_e7 as drv
import uk_e7_report as rep
from uk_core import neighbour_table
from uk_gate1 import TRAIN_FRAC, Dataset, stable_seed

torch.set_num_threads(1)
logger = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
CFG = dataclasses.replace(ec.E7Config(), k_u=drv.K_U_MAIN)
H = simple.BLOCK_H
STUB = "krg_stub"
CASES = (("random", 0), ("isolated", 0))
IDENTITY_METHODS = ("scp_b", "ours_m50", "ours_m", "ours_m200", "ours_pac", "ours_pac_sep")
HAS_DATA = (DATA_DIR / "clean" / "aqi36.npz").exists()
HAS_IGNNK = (ei.IGNNK_DIR / "basic_structure.py").is_file()
# slow tests (real data) follow the directory's practice: skipped only if the inputs are missing
needs_data = pytest.mark.skipif(not HAS_DATA, reason="cleaned data missing")
needs_ignnk = pytest.mark.skipif(not (HAS_DATA and HAS_IGNNK), reason="cleaned data or external/IGNNK missing")


# ----------------------------------------------------------------------------- stand-in backbones


@dataclass
class KrgStub:
    """Stand-in for a trained deep backbone: every group gets E7's KRG from its context (e7_common.predict_static).

    It also checks that every context lies in O and holds no target.
    """

    obs: np.ndarray
    graph: np.ndarray
    beta: np.ndarray
    cov: ec.CovParams
    eps: float
    name: str = STUB
    h: int = H
    n_groups: int = 0

    def predict_groups(
        self, ds: Dataset, graph: np.ndarray, contexts: Sequence[np.ndarray], targets: Sequence[np.ndarray],
        blocks: np.ndarray | Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        """Per group, (n_blocks, h, n_targets) KRG predictions at the steps of its blocks."""
        assert np.array_equal(graph, self.graph)
        shared = isinstance(blocks, np.ndarray)
        out = []
        for g, (ctx, tgt) in enumerate(zip(contexts, targets, strict=True)):
            ctx, tgt = np.asarray(ctx, dtype=int), np.asarray(tgt, dtype=int)
            assert np.isin(ctx, self.obs).all() and not np.isin(tgt, ctx).any()
            blk = np.asarray(blocks if shared else blocks[g], dtype=np.int64)
            steps = simple.block_steps(blk, self.h).ravel()
            sp = ec.predict_static(ds, tgt, ctx, steps, CFG, self.beta, self.cov, eps=self.eps)
            out.append(sp.preds["krg"].reshape(blk.size, self.h, tgt.size))
        self.n_groups += len(out)
        return out


@dataclass
class KrgStubBackbone:
    """'Trains' a KrgStub: E7's LR, local semivariogram and sigma floor on E7's train times (uk_e7.run_deployment)."""

    name: str = STUB
    stub: KrgStub | None = None

    def fit(self, ds: Dataset, dep: e5.Deployment) -> tuple[KrgStub, dict[str, object]]:
        """The stub and a minimal train.csv record."""
        beta = ec.train_lr(ds, dep.obs, dep.ts_train, CFG, dep.parts)
        cov = ec.fit_variogram(ds, dep.obs, dep.ts_train, CFG, "local")
        eps = ec.sigma_floor(ds, dep.obs, dep.ts_train, CFG)
        self.stub = KrgStub(obs=dep.obs, graph=dep.graph, beta=beta, cov=cov, eps=eps)
        return self.stub, {"backbone": STUB, "epochs_run": 0}

    def describe(self) -> dict[str, object]:
        """config.json entry."""
        return {"backbone": STUB, "stub": "E7 KRG"}


@dataclass
class ConstStub:
    """A backbone predicting one constant everywhere (rows, counts and refusals only)."""

    value: float = 0.0
    name: str = "const"
    h: int = H

    def predict_groups(
        self, ds: Dataset, graph: np.ndarray, contexts: Sequence[np.ndarray], targets: Sequence[np.ndarray],
        blocks: np.ndarray | Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        """Per group, (n_blocks, h, n_targets) constants."""
        shared = isinstance(blocks, np.ndarray)
        return [np.full((np.asarray(blocks if shared else blocks[g]).size, self.h, len(t)), self.value)
                for g, t in enumerate(targets)]


@dataclass(frozen=True)
class StubCase:
    """One AQI-36 deployment run by the driver with the KRG stub and by uk_e7.run_deployment on the same blocks."""

    scheme: str
    index: int
    deep: e5.E5Result
    simple: drv.DeploymentResult
    stub: KrgStub


@pytest.fixture(scope="module")
def aqi36() -> Dataset:
    """The AQI-36 dataset."""
    return ec.load(DATA_DIR, "aqi36", CFG)


@pytest.fixture(scope="module", params=CASES, ids=[f"{s}{i}" for s, i in CASES])
def stub_case(request: pytest.FixtureRequest, aqi36: Dataset) -> StubCase:
    """The driver with the KRG stub, and E7's cheap driver with e7_common.times = e5_block_times (uk_e5_simple)."""
    scheme, i = request.param
    bb = KrgStubBackbone()
    deep = e5.run_deployment(aqi36, scheme, i, CFG, bb)
    original = ec.times
    ec.times = simple.e5_block_times
    try:
        e7 = drv.run_deployment(aqi36, scheme, i, CFG, None, False)
    finally:
        ec.times = original
    assert bb.stub is not None
    return StubCase(scheme=scheme, index=i, deep=deep, simple=e7, stub=bb.stub)


@pytest.fixture
def restore_logging() -> Iterator[None]:
    """Undo the logging.basicConfig(force=True) of e5_run.main (its file handler) after the test."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for h in root.handlers[:]:
        if h not in handlers:
            root.removeHandler(h)
            h.close()
    for h in handlers:
        if h not in root.handlers:
            root.addHandler(h)
    root.setLevel(level)


# ----------------------------------------------------------------------------- blocks


def _toy(valid: np.ndarray) -> Dataset:
    """Synthetic network named "toy" with the given validity (readings and distances random)."""
    n_t, n = valid.shape
    rng = np.random.default_rng(stable_seed("e5-test-toy", n_t, n))
    xy = rng.uniform(0.0, 50.0, (n, 2))
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    return Dataset(name="toy", values=rng.normal(50.0, 10.0, (n_t, n)), valid=valid, dist=dist, xy=xy, r_sph=5.0,
                   road=None, road_dir=None, r_road=None, road_cap_km=None)


def test_blocks_rule_by_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    """487 steps, split 243, ten blocks (four tail steps unused); usable blocks by hand; scaled counts; seed rule."""
    monkeypatch.setitem(TRAIN_FRAC, "toy", 0.5)
    n_t, n = 487, 8
    obs = np.arange(6)
    split = 243
    starts = split + H * np.arange(10)
    valid = np.ones((n_t, n), dtype=bool)
    valid[:split] = False  # the train window does not count
    valid[starts[9] + H :] = False  # nor the partial tail
    valid[starts[1] : starts[1] + H, 3:6] = False  # 3 of 6 O report: every step usable (>= 0.5)
    valid[starts[2] : starts[2] + H, 2:6] = False  # 2 of 6: no step usable
    valid[starts[3] : starts[3] + 12, 2:6] = False  # 12 of 24 steps unusable: the block is usable (>= 0.5)
    valid[starts[4] : starts[4] + 13, 2:6] = False  # 13 of 24 unusable: not usable
    valid[starts[5] : starts[5] + H, 6:] = False  # T silent: only O decides
    ds = _toy(valid)
    assert simple.eval_split(ds) == split
    want = starts[[0, 1, 3, 5, 6, 7, 8, 9]]
    np.testing.assert_array_equal(simple.eligible_blocks(ds, obs), want)
    for adapter in (ei, ek):  # the smoke runs' rule: all usable blocks when asked for more than there are
        np.testing.assert_array_equal(adapter._eval_blocks(valid, obs, split, H, 10**6, 0), want)
    # 8 usable < 126: int(42 * 8 / 126) = 2 calibration and int(84 * 8 / 126) = 5 test blocks
    cal, test = simple.e5_blocks(ds, obs, "random", 3)
    assert (cal.size, test.size) == (2, 5)
    pick = np.random.default_rng(stable_seed("e5-blocks", "toy", "random", 3)).choice(want, size=7, replace=False)
    np.testing.assert_array_equal(cal, np.sort(pick[:2]))
    np.testing.assert_array_equal(test, np.sort(pick[2:]))
    assert np.intersect1d(cal, test).size == 0 and np.all(np.diff(cal) > 0) and np.all(np.diff(test) > 0)
    again = simple.e5_blocks(ds, obs, "random", 3)
    assert np.array_equal(again[0], cal) and np.array_equal(again[1], test)
    draws = {tuple(np.concatenate(simple.e5_blocks(ds, obs, s, j)).tolist()) for s in ("random", "cluster")
             for j in range(4)}
    assert len(draws) > 1
    np.testing.assert_array_equal(simple.block_steps(cal), cal[:, None] + np.arange(H)[None, :])
    none = valid.copy()
    none[split:, 2:6] = False
    with pytest.raises(ValueError, match="too few"):
        simple.e5_blocks(_toy(none), obs, "random", 0)


@needs_data
def test_blocks_on_aqi36(aqi36: Dataset) -> None:
    """Counts, window, tiling, usability, disjointness, E7's train times; the deep driver uses the same blocks."""
    n_t = aqi36.values.shape[0]
    split = int(np.floor(TRAIN_FRAC["aqi36"] * n_t))
    for scheme in drv.SCHEMES:
        for i in (0, 1):
            _unobs, obs, _f, _k = ec.deployment(aqi36, scheme, i, CFG)
            usable = simple.eligible_blocks(aqi36, obs)
            np.testing.assert_array_equal(usable, ei._eval_blocks(aqi36.valid, obs, split, H, 10**6, 0))
            cal, test = simple.e5_blocks(aqi36, obs, scheme, i)
            s = min(1.0, usable.size / (simple.N_CAL_BLOCKS + simple.N_TEST_BLOCKS))
            assert (cal.size, test.size) == (int(42 * s), int(84 * s))
            assert np.isin(cal, usable).all() and np.isin(test, usable).all()
            assert np.intersect1d(cal, test).size == 0 and np.all(np.diff(cal) > 0) and np.all(np.diff(test) > 0)
            both = np.concatenate([cal, test])
            assert both.min() >= split and both.max() + H <= n_t and np.all((both - split) % H == 0)
            tr, ts_cal, ts_val, ts_test = simple.e5_block_times(aqi36, obs, scheme, i, CFG)
            np.testing.assert_array_equal(tr, ec.times(aqi36, obs, scheme, i, CFG)[0])
            np.testing.assert_array_equal(ts_cal, (cal[:, None] + np.arange(H)).ravel())
            np.testing.assert_array_equal(ts_test, (test[:, None] + np.arange(H)).ravel())
            assert ts_val.size == 0 and np.intersect1d(ts_cal, ts_test).size == 0
            again = simple.e5_blocks(aqi36, obs, scheme, i)
            assert np.array_equal(again[0], cal) and np.array_equal(again[1], test)
            dep = e5.deployment(aqi36, scheme, i, CFG)  # no backbone enters the deployment
            for a, b in ((dep.cal_blocks, cal), (dep.test_blocks, test), (dep.ts_cal, ts_cal), (dep.ts_test, ts_test),
                         (dep.ts_train, tr), (dep.obs, obs), (dep.graph, np.arange(aqi36.values.shape[1]))):
                np.testing.assert_array_equal(a, b)
            assert dep.split == split
            logger.info("AQI-36 %s #%d: %d usable blocks, %d calibration and %d test blocks", scheme, i, usable.size,
                        cal.size, test.size)


def test_simple_main_forces_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """uk_e5_simple.main swaps e7_common.times for the block times and forces variants off and no gate-1 check."""
    seen: dict[str, object] = {}

    def fake_main(argv: list[str] | None = None) -> None:
        seen["argv"] = list(argv or [])
        seen["times"] = ec.times

    original = ec.times
    monkeypatch.setattr(drv, "main", fake_main)
    monkeypatch.setattr(ec, "times", original)  # restored after the test
    monkeypatch.setattr(drv, "CODE_FILES", drv.CODE_FILES)
    simple.main(["--data-dir", "data", "--out-dir", "o", "--log-file", "l", "--variants-upto", "5"])
    assert seen["times"] is simple.e5_block_times and simple._E7_TIMES is original
    args = drv._parse_args(seen["argv"])  # type: ignore[arg-type]
    assert args.variants_upto == 0 and args.gate1_csv == []
    simple.register()
    assert drv.CODE_FILES.count("uk_e5_simple.py") == 1


# ----------------------------------------------------------------------------- identity with E7 under a KRG stub


@needs_data
def test_stub_identity_pools_units_targets(aqi36: Dataset, stub_case: StubCase) -> None:
    """Pool b, the used pseudo-units' residuals and T equal E7's (scp_pools b, unit_residuals, predict_static)."""
    run, stub = stub_case.deep, stub_case.stub
    dep, gp, res = run.dep, run.gamma, run.residuals
    _tr, ts_cal, _v, ts_test = simple.e5_block_times(aqi36, dep.obs, dep.scheme, dep.index, CFG)
    np.testing.assert_array_equal(dep.ts_cal, ts_cal)
    np.testing.assert_array_equal(dep.ts_test, ts_test)
    e7_b = ec.scp_pools(aqi36, dep.obs, dep.unobs, dep.ts_cal, CFG, stub.beta, stub.cov, dep.parts, eps=stub.eps,
                        names=("b",))["b"]
    b = res.pools["b"]
    assert len(b) == len(e7_b) > 0 and b.mask_size == e7_b.mask_size == 1
    for name in ("loc", "t", "y", "d1", "phi_sph"):
        np.testing.assert_array_equal(getattr(b, name), getattr(e7_b, name), err_msg=name)
    np.testing.assert_array_equal(b.preds[STUB], e7_b.preds["krg"])
    np.testing.assert_array_equal(b.scores(STUB, "abs"), e7_b.scores("krg", "abs"))
    ur = ec.unit_residuals(aqi36, dep.obs, gp.masks, gp.need, dep.ts_cal, CFG, stub.beta, stub.cov, eps=stub.eps)
    got, want = res.units.residuals[STUB], ur.residuals["krg"]
    assert got.dtype == want.dtype == np.float32 and got.shape == want.shape == (gp.need.size, dep.ts_cal.size)
    np.testing.assert_array_equal(got, want)
    sp = ec.predict_static(aqi36, dep.unobs, dep.obs, dep.ts_test, CFG, stub.beta, stub.cov, eps=stub.eps)
    np.testing.assert_array_equal(res.pred_t, sp.preds["krg"])
    np.testing.assert_array_equal(res.keep, sp.ok & aqi36.valid[dep.ts_test][:, dep.unobs])
    # Gamma, the matching and the diagnostics are E7's: the geometry and flag columns of sites.csv agree
    e7_sites = stub_case.simple.sites
    np.testing.assert_array_equal(run.sites["sensor"].to_numpy(), e7_sites["sensor"].to_numpy())
    for col in sorted(rep.SITE_COLUMNS - set(rep.SITE_KEY)) + ["n_pairs", "D1", "Dk", "Dk_plus", "d1_km"]:
        np.testing.assert_array_equal(run.sites[col].to_numpy(), e7_sites[col].to_numpy(), err_msg=col)
    e7_dep = stub_case.simple.deploy
    for col in ("n_cal_t", "n_test_t", "n_test_pairs", "n_pool_b", "n_gamma", "n_units", "n_units_used", "tau",
                "tau_plus", "share_flag", "m_median", "m_sep_median", "a0_m_median", "block_m_star", "sigma2",
                "phi_km", "tau2", "eps", "mae_krg"):
        a, e = run.deploy[col], e7_dep[col]
        assert a == e or (isinstance(a, float) and math.isnan(a) and math.isnan(float(e))), col  # type: ignore[arg-type]
    logger.info("%s #%d: pool b %d rows, %d used pseudo-units x %d steps, %d T pairs: identical to E7", dep.scheme,
                dep.index, len(b), gp.need.size, dep.ts_cal.size, int(res.keep.sum()))


@needs_data
def test_stub_halfwidths_and_coverage_equal_simple_krg(stub_case: StubCase) -> None:
    """scp_b, ours_m (50, 100, 200), ours_pac, ours_pac_sep: half-widths, per-target coverage and metrics of KRG."""
    deep, e7 = stub_case.deep, stub_case.simple
    md = pd.DataFrame(deep.metrics)
    assert md["method"].tolist() == list(e5.METHODS) and set(md["predictor"]) == {STUB} and set(md["score"]) == {"abs"}
    md = md.set_index("method")
    ms = pd.DataFrame(e7.metrics)
    ms = ms[(ms["predictor"] == "krg") & (ms["score"] == "abs")].set_index("method")
    for m in IDENTITY_METHODS:
        np.testing.assert_array_equal(deep.q[(STUB, m, "abs")], e7.q[("krg", m, "abs")], err_msg=m)
        np.testing.assert_array_equal(deep.sites[f"cov__{STUB}__{m}__abs"].to_numpy(),
                                      e7.sites[f"cov__krg__{m}__abs"].to_numpy(), err_msg=m)
        for col in ("n_test_pairs", "cov", "cal_cov", "flag_cov", "share_loc90", "loc_cov_p10", "width", "is_mean",
                    "share_pairs_inf", "q_median", "share_targets_inf"):
            a, e = float(md.loc[m, col]), float(ms.loc[m, col])
            assert a == e or (math.isnan(a) and math.isnan(e)), (m, col)
    logger.info("%s #%d KRG stub = uk_e5_simple KRG: %s", stub_case.scheme, stub_case.index,
                ", ".join(f"{m} cov {float(md.loc[m, 'cov']):.3f}" for m in IDENTITY_METHODS))


@needs_data
def test_block_pools_a_and_c(aqi36: Dataset, stub_case: StubCase) -> None:
    """One mask per calibration block (seeds e5-scp-a / e5-scp-c, sizes of E7), rows, d1 and predictions by hand."""
    run, stub = stub_case.deep, stub_case.stub
    dep, res = run.dep, run.residuals
    n_o, n = dep.obs.size, aqi36.values.shape[1]
    for name, size in (("a", max(1, round(0.2 * n_o))), ("c", max(1, round(dep.unobs.size / n * n_o)))):
        pool = res.pools[name]
        assert pool.mask_size == size and np.all(np.isnan(pool.sigma))
        rng = np.random.default_rng(stable_seed(f"e5-scp-{name}", *dep.parts))
        n_rows = 0
        for b, start in enumerate(dep.cal_blocks):
            mask = np.sort(rng.choice(dep.obs, size=size, replace=False))
            ctx = np.setdiff1d(dep.obs, mask)
            steps = start + np.arange(H)
            tab = neighbour_table(aqi36.dist, mask, ctx, CFG.k_search)
            keep = aqi36.valid[steps[:, None, None], tab.idx[None, :, :]].any(axis=2) & aqi36.valid[steps][:, mask]
            sel = (pool.t >= start) & (pool.t < start + H)
            assert int(sel.sum()) == int(keep.sum())
            np.testing.assert_array_equal(pool.loc[sel], np.broadcast_to(mask[None, :], keep.shape)[keep])
            np.testing.assert_array_equal(pool.t[sel], np.broadcast_to(steps[:, None], keep.shape)[keep])
            d1 = aqi36.dist[np.ix_(mask, ctx)].min(axis=1)  # nearest unmasked O sensor, whatever the readings
            np.testing.assert_array_equal(pool.d1[sel], np.broadcast_to(d1[None, :], keep.shape)[keep])
            if b < 3:
                sp = ec.predict_static(aqi36, mask, ctx, steps, CFG, stub.beta, stub.cov, eps=stub.eps)
                np.testing.assert_array_equal(pool.preds[STUB][sel], sp.preds["krg"][keep])
                np.testing.assert_array_equal(pool.y[sel], aqi36.values[steps][:, mask][keep])
            n_rows += int(keep.sum())
        assert n_rows == len(pool)


@needs_data
def test_rows_do_not_depend_on_the_backbone(aqi36: Dataset, stub_case: StubCase) -> None:
    """A constant backbone gets the same pool rows, unit NaN pattern and test pairs as the KRG stub."""
    run = stub_case.deep
    const = e5.deep_residuals(aqi36, run.dep, run.gamma, ConstStub(), CFG)
    for name in ("a", "b", "c"):
        for col in ("loc", "t", "y", "d1"):
            np.testing.assert_array_equal(getattr(const.pools[name], col), getattr(run.residuals.pools[name], col))
    np.testing.assert_array_equal(np.isnan(const.units.residuals["const"]), np.isnan(run.residuals.units.residuals[STUB]))
    np.testing.assert_array_equal(const.keep, run.residuals.keep)
    np.testing.assert_array_equal(const.pools["b"].residuals("const"), np.abs(const.pools["b"].y))


@needs_data
def test_no_peeking_at_targets(aqi36: Dataset, stub_case: StubCase) -> None:
    """T's readings and missingness replaced by random numbers: pools, units, T predictions, half-widths unchanged."""
    if (stub_case.scheme, stub_case.index) != CASES[0]:
        pytest.skip("one deployment is enough")
    run = stub_case.deep
    unobs = run.dep.unobs
    rng = np.random.default_rng(stable_seed("e5-test-nopeek"))
    values, valid = aqi36.values.copy(), aqi36.valid.copy()
    values[:, unobs] = rng.uniform(0.0, 500.0, (values.shape[0], unobs.size))
    valid[:, unobs] = rng.random((values.shape[0], unobs.size)) < 0.85
    other = e5.run_deployment(dataclasses.replace(aqi36, values=values, valid=valid), run.dep.scheme, run.dep.index,
                              CFG, KrgStubBackbone())
    for key, q in run.q.items():
        np.testing.assert_array_equal(other.q[key], q, err_msg=str(key))
    for name in ("a", "b", "c"):
        for col in ("loc", "t", "y", "d1"):
            np.testing.assert_array_equal(getattr(other.residuals.pools[name], col),
                                          getattr(run.residuals.pools[name], col))
    np.testing.assert_array_equal(other.residuals.units.residuals[STUB], run.residuals.units.residuals[STUB])
    np.testing.assert_array_equal(other.residuals.pred_t, run.residuals.pred_t)
    assert not np.array_equal(other.residuals.keep, run.residuals.keep)
    assert other.deploy[f"mae_{STUB}"] != run.deploy[f"mae_{STUB}"]


@needs_data
def test_refuses_non_finite_predictions_and_wrong_window(aqi36: Dataset, stub_case: StubCase) -> None:
    """A diverged backbone (NaN predictions) and a window other than 24 steps stop the deployment."""
    run = stub_case.deep
    with pytest.raises(RuntimeError, match="non-finite"):
        e5.deep_residuals(aqi36, run.dep, run.gamma, ConstStub(value=float("nan")), CFG)
    with pytest.raises(ValueError, match="window"):
        e5.deep_residuals(aqi36, run.dep, run.gamma, ConstStub(h=12), CFG)


# ----------------------------------------------------------------------------- training calls


@needs_data
def test_adapter_backbones_train_as_smoke(aqi36: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """V, seeds, window, epochs, W and the backbone-specific arguments of the adapters' smoke() train calls."""
    calls: dict[str, dict[str, object]] = {}

    def recorder(name: str, info_cls: type) -> object:
        def train(values: np.ndarray, valid: np.ndarray, obs: np.ndarray, window: tuple[int, int],
                  val_nodes: np.ndarray, adj: np.ndarray, cfg: object, seed: int, **kw: object) -> object:
            calls[name] = {"values": values, "valid": valid, "obs": obs, "window": window, "val": val_nodes,
                           "adj": adj, "cfg": cfg, "seed": seed, **kw}
            info = info_cls(epochs_run=2, best_epoch=1, best_val_mae=1.5, seconds=0.5, stop_reason="epochs",
                            val_starts=[4000, 4024], train_segment=(0, 3900),
                            curve=[{"epoch": 0, "val_mae": 2.0, "seconds": 0.2},
                                   {"epoch": 1, "val_mae": 1.5, "seconds": 0.3}])
            return types.SimpleNamespace(info=info, val_nodes=val_nodes)
        return train

    monkeypatch.setattr(ei, "train_ignnk", recorder("ignnk", ei.TrainInfo))
    monkeypatch.setattr(ek, "train_kits", recorder("kits", ek.TrainInfo))
    dep = e5.deployment(aqi36, "random", 0, CFG)
    for name, module in (("ignnk", ei), ("kits", ek)):
        assert e5.make_backbone(name, DATA_DIR, "aqi36", None).cfg == module.official_config("aqi36")
        bb = e5.make_backbone(name, DATA_DIR, "aqi36", 2)
        assert bb.cfg == dataclasses.replace(module.official_config("aqi36"), epochs=2)
        predictor, row = bb.fit(aqi36, dep)
        c = calls[name]
        assert c["values"] is aqi36.values and c["valid"] is aqi36.valid
        np.testing.assert_array_equal(c["obs"], dep.obs)
        assert c["window"] == (0, dep.split) and dep.split == int(np.floor(0.5 * aqi36.values.shape[0]))
        want_val = module.split_validation(dep.obs, 0.1, module.stable_seed(f"e5-{name}-val", "aqi36", "random", 0))
        np.testing.assert_array_equal(c["val"], want_val)
        assert c["seed"] == module.stable_seed(f"e5-{name}-train", "aqi36", "random", 0)
        assert c["cfg"] == bb.cfg
        np.testing.assert_array_equal(c["adj"], module.dataset_adjacency(DATA_DIR, "aqi36", aqi36.dist)[0])
        if name == "ignnk":
            assert c["n_mask"] == dep.unobs.size and "n_total" not in c and "val_extra_nodes" not in c
        else:
            assert c["n_total"] == dep.obs.size + dep.unobs.size and "n_mask" not in c
            np.testing.assert_array_equal(c["val_extra_nodes"], dep.unobs)
        assert predictor.name == name and predictor.h == H
        assert (row["backbone"], row["epochs_max"], row["epochs_run"], row["best_epoch"]) == (name, 2, 2, 1)
        assert (row["best_val_mae"], row["val_mae_last"], row["train_seconds"]) == (1.5, 1.5, 0.5)
        assert row["n_val_nodes"] == want_val.size and row["val_nodes"] == ";".join(map(str, want_val.tolist()))
        assert row["sec_per_epoch"] == pytest.approx(0.25) and row["n_val_blocks"] == 2
        assert "curve" not in row and "val_starts" not in row


# ----------------------------------------------------------------------------- main: failures, resume, IGNNK


@dataclass
class RaisingBackbone:
    """Raises VirtualNodeError at deployment 0 and ValueError elsewhere; counts the calls."""

    name: str = "kits"
    n_fit: int = 0

    def fit(self, ds: Dataset, dep: e5.Deployment) -> tuple[KrgStub, dict[str, object]]:
        """Always raises."""
        self.n_fit += 1
        if dep.index == 0:
            raise ek.VirtualNodeError("official assert sub_entry_num > 0 (test)")
        raise ValueError("an ordinary failure (test)")

    def describe(self) -> dict[str, object]:
        """config.json entry."""
        return {"backbone": "kits", "stub": "raises"}


@needs_data
def test_virtual_node_failures_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           restore_logging: None) -> None:
    """kits_virtual_nodes is recorded and skipped by --resume; an ordinary error is recorded and retried."""
    bb = RaisingBackbone()
    monkeypatch.setattr(e5, "make_backbone", lambda name, data_dir, dataset, epochs: bb)
    out = tmp_path / "run"
    argv = ["--backbone", "kits", "--data-dir", str(DATA_DIR), "--out-dir", str(out), "--log-file",
            str(tmp_path / "run.log"), "--datasets", "aqi36", "--schemes", "cluster", "--deploy-start", "0",
            "--deploy-end", "2"]
    e5.main(argv)
    assert bb.n_fit == 2
    f = pd.read_csv(out / "failures.csv")
    assert f["deploy"].tolist() == [0, 1] and f["reason"].tolist() == [e5.REASON_VIRTUAL, "error"]
    assert set(f["backbone"]) == {"kits"} and not (out / "deploy.csv").exists() and (out / "config.json").exists()
    e5.main([*argv, "--resume"])
    assert bb.n_fit == 3  # deployment 1 retried, deployment 0 not
    f = pd.read_csv(out / "failures.csv")
    assert f["deploy"].tolist() == [0, 1] and f["reason"].tolist() == [e5.REASON_VIRTUAL, "error"]
    assert len(list(out.glob("config.resume_*.json"))) == 1


@needs_ignnk
def test_ignnk_one_epoch_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_logging: None) -> None:
    """IGNNK, 1 epoch, AQI-36 random #0: outputs readable by read_group, train.csv, config.json; --resume redoes nothing."""
    out = tmp_path / "e5_ignnk"
    argv = ["--backbone", "ignnk", "--data-dir", str(DATA_DIR), "--out-dir", str(out), "--log-file",
            str(tmp_path / "e5.log"), "--datasets", "aqi36", "--schemes", "random", "--deploy-start", "0",
            "--deploy-end", "1", "--epochs", "1"]
    e5.main(argv)
    assert not list(out.glob("*.tmp")) and not (out / "failures.csv").exists()
    g = rep.read_group("cheap", [out])
    m = g.metrics
    assert sorted(m["method"]) == sorted(e5.METHODS) and set(m["predictor"]) == {"ignnk"} and set(m["score"]) == {"abs"}
    assert m["cov"].between(0.0, 1.0).all() and (m["n_test_pairs"] > 0).all() and m["sec_method"].notna().all()
    ds = ec.load(DATA_DIR, "aqi36", CFG)
    unobs, obs, _f, _k = ec.deployment(ds, "random", 0, CFG)
    assert g.sites["sensor"].tolist() == unobs.tolist() and len(g.deploy) == 1 and g.failures.empty
    sites = pd.read_csv(out / "sites.csv")
    assert {f"cov__ignnk__{x}__abs" for x in e5.METHODS} <= set(sites.columns)
    dep = g.deploy.iloc[0]
    cal, test = simple.e5_blocks(ds, obs, "random", 0)
    assert dep["blocks_cal"] == ";".join(map(str, cal.tolist()))
    assert dep["blocks_test"] == ";".join(map(str, test.tolist()))
    assert (int(dep["n_cal_t"]), int(dep["n_test_t"])) == (cal.size * H, test.size * H)
    train = pd.read_csv(out / "train.csv")
    assert len(train) == 1 and train.loc[0, "backbone"] == "ignnk"
    assert (train.loc[0, "epochs_max"], train.loc[0, "epochs_run"], train.loc[0, "best_epoch"]) == (1, 1, 0)
    assert train.loc[0, "n_mask"] == unobs.size and train.loc[0, "n_pairs_t"] == dep["n_test_pairs"]
    for col in ("best_val_mae", "train_seconds", "mae_t", "mae_t_krg"):
        assert np.isfinite(float(train.loc[0, col])), col
    assert float(train.loc[0, "mae_t"]) == pytest.approx(float(dep["mae_ignnk"]), rel=1e-12)
    assert float(train.loc[0, "mae_t_krg"]) == pytest.approx(float(dep["mae_krg"]), rel=1e-12)
    snap = json.loads((out / "config.json").read_text())
    assert snap["e5"]["backbone"] == "ignnk" and snap["backbones"]["aqi36"]["config"]["epochs"] == 1
    assert {"e5_run.py", "uk_e5_simple.py", "e5_ignnk.py"} <= set(snap["environment"]["code_sha256"])
    logger.info("IGNNK 1 epoch: T MAE %.2f (KRG %.2f); coverage %s", float(train.loc[0, "mae_t"]),
                float(train.loc[0, "mae_t_krg"]),
                ", ".join(f"{r.method} {r.cov:.3f}" for r in m.itertuples()))

    before = {name: pd.read_csv(out / f"{name}.csv") for name in ("metrics", "sites", "deploy", "train")}

    def redo(*_args: object, **_kw: object) -> None:
        raise AssertionError("--resume redid a finished deployment")

    monkeypatch.setattr(e5, "run_deployment", redo)
    e5.main([*argv, "--resume"])
    for name, df in before.items():
        pd.testing.assert_frame_equal(pd.read_csv(out / f"{name}.csv"), df, check_exact=False, rtol=1e-12)
    assert len(list(out.glob("config.resume_*.json"))) == 1
