"""Tests of code/e18_family.py and code/e18_family_report.py. Fast, synthetic data only; no experiment.

1. mask_weighted_q_noatom equals the direct computation "atom weight 0, every valid mask 1/K" (smallest valid score
   q with (1/K) sum_k C_k(q) >= 1 - alpha) with NaN, empty masks, unequal sizes and ties, and is <= the atom version.
2. pac_threshold: m = e7_ours.pac_rank(K, delta) = ceil((1 - delta)(K + 1) - 1e-9) for K = 0..80; q-hat is the m-th
   smallest valid r, inf when m > K.
3. sorted_cdf, max_jump (ties), mask_needed (smallest q with C(q) >= 1 - alpha).
4. mask_deploys: the mapping by sensor set, and every failure (unmatched, own target set, duplicate, not covering);
   loo_unit_index: -1 for context sensors, a sensor in two masks raises.
5. compare_refs: identical rows pass; a changed coverage, a missing row fail; tiny float noise passes.
6. Report on synthetic families whose calibration functions are the ideal ones (C_{k|j} = G_k): eps = 0, the
   identity and every bound hold, A equals the identity value for the atom threshold, and a corrupted mask table
   makes a bound fail.
7. Section 8 (weighted identity): a hand-computed three-unit case with step functions (A, l_bar, eps_bar, omega and the
   bound terms; residual 0); on synthetic families with non-ideal calibration functions the residual is 0, A under
   the pairs weights equals the coverage of all readings pooled, and equal weights reproduce section 6.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e18_family.py -q
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import e7_common as ec
import e7_ours as eo
import e17_dev as e17
import e18_family as e18
import e18_family_report as rp

ALPHA = 0.1


def _direct_noatom(scores: np.ndarray, unit_mask: np.ndarray, n_masks: int, alpha: float) -> float:
    groups = [scores[unit_mask == k].ravel() for k in range(n_masks)]
    groups = [g[~np.isnan(g)] for g in groups]
    groups = [g for g in groups if g.size]
    if not groups:
        return math.inf
    cands = np.unique(np.concatenate(groups))
    for q in cands:
        if np.mean([np.mean(g <= q) for g in groups]) >= 1 - alpha - 1e-10:
            return float(q)
    return math.inf


@pytest.mark.parametrize("seed", range(6))
def test_noatom_equals_direct(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_masks = 7
    sizes = rng.integers(1, 5, n_masks)
    unit_mask = np.repeat(np.arange(n_masks), sizes)
    s = np.round(rng.gamma(2.0, 1.0, (unit_mask.size, 13)), 1)  # ties
    s[rng.random(s.shape) < 0.2] = np.nan
    s[unit_mask == 3] = np.nan  # an empty mask
    q0 = e18.mask_weighted_q_noatom(s, unit_mask, n_masks, ALPHA)
    assert q0 == _direct_noatom(s, unit_mask, n_masks, ALPHA)
    assert q0 <= e17.mask_weighted_q(s, unit_mask, n_masks, ALPHA)


def test_noatom_edge_cases() -> None:
    assert e18.mask_weighted_q_noatom(np.full((2, 3), np.nan), np.array([0, 1]), 2) == math.inf
    with pytest.raises(ValueError):
        e18.mask_weighted_q_noatom(np.zeros(3), np.zeros(3, int), 1)
    with pytest.raises(ValueError):
        e18.mask_weighted_q_noatom(np.zeros((2, 2)), np.array([0, 2]), 2)


def test_pac_threshold() -> None:
    for k in range(81):
        assert eo.pac_rank(k, 0.1) == math.ceil((1 - 0.1) * (k + 1) - 1e-9)
    rng = np.random.default_rng(0)
    for k in (5, 8, 9, 11, 39, 43):
        r = rng.random(k)
        r_nan = np.concatenate([r, [np.nan, np.nan]])
        q, kk, m = e18.pac_threshold(r_nan, 0.1)
        assert kk == k and m == math.ceil(0.9 * (k + 1) - 1e-9)
        assert q == (np.sort(r)[m - 1] if m <= k else math.inf)
    assert e18.pac_threshold(np.arange(8.0))[0] == math.inf  # m = 9 > 8


def test_cdf_jump_needed() -> None:
    v = np.sort(np.array([1.0, 2.0, 2.0, 2.0, 3.0]))
    assert e18.sorted_cdf(v, 2.0) == 0.8 and e18.sorted_cdf(v, 0.5) == 0.0 and e18.sorted_cdf(v, math.inf) == 1.0
    assert math.isnan(e18.sorted_cdf(np.zeros(0), 1.0))
    assert e18.max_jump(v) == 0.6 and math.isnan(e18.max_jump(np.zeros(0)))
    rng = np.random.default_rng(1)
    vs = [np.sort(rng.random(n)) for n in (1, 7, 10, 23)] + [np.zeros(0)]
    r = e18.mask_needed(vs, ALPHA)
    for x, q in zip(vs, r, strict=True):
        if not x.size:
            assert math.isnan(q)
            continue
        assert e18.sorted_cdf(x, q) >= 0.9
        below = x[x < q]
        assert not below.size or e18.sorted_cdf(x, below.max()) < 0.9


def _gm(masks: list[list[int]]) -> ec.GammaMasks:
    n = len(masks)
    return ec.GammaMasks(masks=tuple(np.array(m, dtype=int) for m in masks), types=np.ones(n, int),
                         within=np.arange(n), fracs=np.full(n, 0.1), n_clusters=np.full(n, -1))


def test_mask_deploys_and_loo_index() -> None:
    t_of = {1000: np.array([0, 1]), 1001: np.array([5, 2]), 1002: np.array([3])}
    assert e18.mask_deploys(_gm([[2, 5], [3]]), t_of, 1000).tolist() == [1001, 1002]
    with pytest.raises(RuntimeError):
        e18.mask_deploys(_gm([[2, 5], [4]]), t_of, 1000)
    with pytest.raises(RuntimeError):
        e18.mask_deploys(_gm([[0, 1], [3]]), t_of, 1000)
    with pytest.raises(RuntimeError):
        e18.mask_deploys(_gm([[3], [3]]), t_of, 1000)
    with pytest.raises(RuntimeError):
        e18.mask_deploys(_gm([[3]]), t_of, 1000)
    obs = np.array([2, 3, 4, 5])
    assert e18.loo_unit_index(obs, _gm([[2, 5], [3]])).tolist() == [0, 1, -1, 0]
    with pytest.raises(RuntimeError):
        e18.loo_unit_index(obs, _gm([[2, 5], [5]]))


def test_compare_refs() -> None:
    base = pd.DataFrame({"dataset": "d", "scheme": "cluster", "deploy": 1000, "sensor": [1, 2], "base": "krg",
                         "variant": "hcp_jk", "cov": [0.9, 0.8], "width": [1.0, np.inf], "n_pairs": [10, 10]})
    assert e18.compare_refs(base, base.copy()) == []
    noisy = base.copy()
    noisy["cov"] = noisy["cov"] * (1 + 1e-14)
    assert e18.compare_refs(noisy, base) == []
    bad = base.copy()
    bad.loc[0, "cov"] = 0.91
    assert any("cov" in p for p in e18.compare_refs(bad, base))
    assert any("one side" in p for p in e18.compare_refs(base.iloc[:1], base))


# ----------------------------------------------------------------------------- report on ideal families


def _ideal_data(n_units: int, seed: int) -> rp.Data:
    """Families whose calibration functions are the targets' own: C_{k|j} = G_k, thresholds from the mixtures."""
    rng = np.random.default_rng(seed)
    units = list(range(1000, 1000 + n_units))
    arr = {}
    for u in units:
        n_test, nt = 40, int(rng.integers(1, 4))
        scale = rng.uniform(0.5, 3.0)
        arr[u] = {"abs_err": np.abs(rng.normal(0, scale, (n_test, nt))), "keep": rng.random((n_test, nt)) > 0.1,
                  "h_t": rng.uniform(0.5, 2.0, (n_test, nt))}
    g = {kind: {u: rp.unit_scores(arr[u], kind) for u in units} for kind in ("norm", "raw")}
    data = rp.Data(dataset="toy", units=units)
    for j in units:
        others = [k for k in units if k != j]
        fam_b = {}
        for base in rp.BASES:
            scal: dict[str, float] = {}
            for kind, names in (("norm", ("gw", "gw_noatom", "mstar")),
                                ("raw", ("hcp", "hcp_noatom", "scpb", "loo_eq"))):
                vals = np.concatenate([g[kind][k] for k in others])
                w_atom = np.concatenate([np.full(g[kind][k].size, 1 / (n_units * g[kind][k].size)) for k in others])
                w_no = np.concatenate([np.full(g[kind][k].size, 1 / ((n_units - 1) * g[kind][k].size))
                                       for k in others])
                q_atom = eo._weighted_quantile_with_atom(vals, w_atom, 1 - ALPHA)
                q_no = eo._weighted_quantile_with_atom(vals, w_no, 1 - ALPHA)
                for name in names:
                    scal[f"q_{name}"] = q_atom if name in ("gw", "hcp") else q_no
            scal.update({"m_pac_t": 1, "K_norm": n_units - 1, "m_pac": 1, "K_raw": n_units - 1})
            tab = {"mask": list(range(len(others))), "unit_deploy": others}
            for kind in ("norm", "raw"):
                tab[f"N_{kind}"] = [g[kind][k].size for k in others]
                tab[f"jump_{kind}"] = [e18.max_jump(g[kind][k]) for k in others]
                tab[f"r_{kind}"] = [float(eo.needed_halfwidth(g[kind][k], ALPHA)) for k in others]
            for name in ("gw", "gw_noatom", "mstar"):
                tab[f"C_{name}"] = [e18.sorted_cdf(g["norm"][k], scal[f"q_{name}"]) for k in others]
            for name in ("hcp", "hcp_noatom"):
                tab[f"C_{name}"] = [e18.sorted_cdf(g["raw"][k], scal[f"q_{name}"]) for k in others]
                tab[f"Ctest_{name}"] = tab[f"C_{name}"]
            tab["L_scpb"] = [e18.sorted_cdf(g["raw"][k], scal["q_scpb"]) for k in others]
            tab["L_loo_eq"] = [e18.sorted_cdf(g["raw"][k], scal["q_loo_eq"]) for k in others]
            tab["N_loo"] = [g["raw"][k].size for k in others]
            tab["jump_loo"] = tab["jump_raw"]
            fam_b[base] = {"scalars": scal, "masks": tab}
        data.fam[j] = json.loads(json.dumps({"deploy": j, "bases": fam_b}))
        data.npz[j] = {base: arr[j] for base in rp.BASES}
    return data


@pytest.mark.parametrize("seed", range(4))
def test_report_ideal_families(seed: int) -> None:
    data = _ideal_data(12, seed)
    rep = rp.build(data)
    assert rep.problems == []
    df = pd.DataFrame(rep.rows)
    eps = df[(df["section"] == "1") & (df["quantity"] == "eps") & (df["stat"].isin(["min", "max"]))]
    assert np.allclose(eps["value"], 0.0, atol=1e-12)
    ident = df[(df["section"] == "4")].set_index(["base", "name"])["value"]
    assert (ident >= 0.9 - 1e-12).all()
    avg = df[(df["section"] == "2") & (df["quantity"] == "avg_cov")].set_index(["base", "name"])["value"]
    for base in rp.BASES:  # the atom thresholds are the ideal T^id_j themselves
        assert avg[(base, "gw")] == pytest.approx(ident[(base, "norm")], abs=1e-12)
        assert avg[(base, "hcp")] == pytest.approx(ident[(base, "raw")], abs=1e-12)
    text = rp.render(data, rep, "cmd")
    assert "all within the two bounds" in text and "all ≥ 1 − alpha" in text


def test_report_flags_violation() -> None:
    data = _ideal_data(12, 7)
    for j in data.fam:  # claim the masks are much harder than they are: eps near -(1 - alpha), lower bound > 1
        for base in rp.BASES:
            tab = data.fam[j]["bases"][base]["masks"]
            tab["C_gw"] = [0.0] * len(tab["C_gw"])
    rep = rp.build(data)
    assert any("gw" in p for p in rep.problems)


# ----------------------------------------------------------------------------- section 8: weighted identity


def _hand_case() -> tuple[list[int], dict[int, pd.DataFrame], dict[str, dict[int, float]],
                          dict[str, dict[int, np.ndarray]]]:
    """Three units, step functions: raw scores u1 = 1,2,3,4; u2 = 1,3; u3 = 2,2,5; T = 2, 3, 4; chosen C_{k|j}."""
    units = [1, 2, 3]
    g = {"raw": {1: np.array([1.0, 2, 3, 4]), 2: np.array([1.0, 3]), 3: np.array([2.0, 2, 5])}}
    g["norm"] = g["raw"]
    c = {1: {2: 0.6, 3: 0.5}, 2: {1: 0.8, 3: 0.7}, 3: {1: 0.9, 2: 1.0}}
    tabs = {j: pd.DataFrame({"unit_deploy": list(c[j]), "C_hcp": list(c[j].values())}).set_index("unit_deploy")
            for j in units}
    thr = {"hcp": {1: 2.0, 2: 3.0, 3: 4.0}}
    return units, tabs, thr, g


def test_weighted_identity_hand_case() -> None:
    units, tabs, thr, g = _hand_case()
    rep = rp.Report()
    rp._weighted_identity("krg", units, 3, tabs, thr, g, {1: 2, 2: 1, 3: 1}, rep, names=("hcp",))
    assert rep.problems == []
    df = pd.DataFrame(rep.rows)
    ident = df[(df["quantity"] == "identity_W") & (df["name"] == "hcp@pairs")].set_index("stat")["value"]
    # pairs: pi = (4, 2, 3)/9; A = (2 + 2 + 2)/9 = coverage of the 9 readings pooled
    assert ident["actual"] == pytest.approx(6 / 9, abs=1e-15)
    assert ident["l_bar"] == pytest.approx(6.8 / 9, abs=1e-15)
    assert ident["eps_bar"] == pytest.approx(-0.2 / 9, abs=1e-15)
    assert ident["omega"] == pytest.approx(-1 / 9, abs=1e-15)
    assert abs(ident["residual"]) < 1e-15
    bnd = df[(df["quantity"] == "bound_W") & (df["name"] == "hcp@pairs")].set_index("stat")["value"]
    assert bnd["j_min"] == 1 and bnd["pi_min"] == pytest.approx(4 / 9)
    assert bnd["g_min"] == 0.5 and bnd["H_min"] == pytest.approx(0.54) and bnd["eps_min"] == pytest.approx(-0.06)
    assert bnd["lower"] == pytest.approx(5 / 9) and bnd["upper_nojump"] == pytest.approx(8 / 9)
    assert bnd["j_max"] == 3
    sens = df[(df["quantity"] == "identity_W") & (df["name"] == "hcp@sensors")].set_index("stat")["value"]
    # sensors: pi = (0.5, 0.25, 0.25); A = 0.5 * 1/2 + 0.25 * 1 + 0.25 * 2/3
    assert sens["actual"] == pytest.approx(0.25 + 0.25 + 1 / 6, abs=1e-15)
    assert abs(sens["residual"]) < 1e-15


@pytest.mark.parametrize("seed", range(3))
def test_weighted_identity_on_report(seed: int) -> None:
    data = _ideal_data(9, seed)
    rng = np.random.default_rng(100 + seed)
    for j in data.fam:  # calibration functions away from the ideal ones: eps != 0, the identity must still hold
        data.fam[j]["n_targets"] = int(rng.integers(1, 6))
        for base in rp.BASES:
            tab = data.fam[j]["bases"][base]["masks"]
            for col in [c for c in tab if c.startswith(("C_", "L_"))]:
                tab[col] = list(rng.uniform(0.6, 1.0, len(tab[col])))
    rep = rp.build(data)
    assert not [p for p in rep.problems if "W-account" in p]
    df = pd.DataFrame(rep.rows)
    w8 = df[(df["section"] == "8") & (df["quantity"] == "identity_W")]
    assert set(w8["name"]) == {f"{n}@{w}" for n in rp.ID_THRESHOLDS for w in rp.WEIGHT_SCHEMES}
    assert (w8[w8["stat"] == "residual"]["value"].abs() < 1e-12).all()
    for base in rp.BASES:
        for name in rp.ID_THRESHOLDS:
            kind = rp.THRESHOLDS[name][0]
            q = {j: float(data.fam[j]["bases"][base]["scalars"][f"q_{name}"]) for j in data.units}
            sc = {j: rp.unit_scores(data.npz[j][base], kind) for j in data.units}
            pooled = sum(int(np.sum(sc[j] <= q[j])) for j in data.units) / sum(sc[j].size for j in data.units)
            a = w8[(w8["base"] == base) & (w8["name"] == f"{name}@pairs") & (w8["stat"] == "actual")]["value"]
            assert float(a.iloc[0]) == pytest.approx(pooled, abs=1e-12)
    # equal weights reproduce section 6
    present = sorted(data.fam)
    for base in rp.BASES:
        g = {kind: {k: rp.unit_scores(data.npz[k][base], kind) for k in present} for kind in ("norm", "raw")}
        tabs = rp._tables(data, base)
        thr = {n: {j: float(data.fam[j]["bases"][base]["scalars"][f"q_{n}"]) for j in present} for n in rp.THRESHOLDS}
        eq = rp.Report()
        rp._weighted_identity(base, present, len(data.units), tabs, thr, g, {}, eq, schemes=("equal",))
        e8 = pd.DataFrame(eq.rows)
        e8 = e8[e8["quantity"] == "identity_W"]
        s6 = df[(df["section"] == "6") & (df["base"] == base)]
        for name in rp.ID_THRESHOLDS:
            v8 = e8[e8["name"] == f"{name}@equal"].set_index("stat")["value"]
            v6 = s6[s6["name"] == name].set_index("stat")["value"]
            for st8, st6 in (("actual", "actual"), ("l_bar", "mixture_at_threshold"), ("eps_bar", "eps_bar"),
                             ("omega", "delta_own")):
                assert v8[st8] == pytest.approx(v6[st6], abs=1e-12)


def test_weighted_identity_without_n_targets() -> None:
    data = _ideal_data(5, 3)  # no n_targets in family.json: section 8 has the pairs weights only, with a note
    rep = rp.build(data)
    df = pd.DataFrame(rep.rows)
    names = set(df[df["section"] == "8"]["name"])
    assert names == {f"{n}@pairs" for n in rp.ID_THRESHOLDS}
    assert any("n_targets missing" in n for n in rep.notes)
    assert not [p for p in rep.problems if "W-account" in p]
