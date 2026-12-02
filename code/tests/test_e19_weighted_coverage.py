"""Tests of code/e19_weighted_coverage.py on small stand-in data (and the read-only tab_admin.tex for the rows).

1. pooled_point, aggregate_targets and aggregate_metrics: n-weighted coverage and unbounded share; the interval score
   averaged over bounded pairs only (weights n_b = n (1 - inf), a deployment with n_b = 0 contributes 0; metrics.csv
   read through is_finite); an infinite or NaN score on bounded pairs makes is_pooled not comparable; a NaN coverage
   is not skipped.
1b. The 5% rule: unb_pooled 4.9% gives a ratio and its interval (numerator and denominator on bounded pairs, equal
   to a direct resampling loop), 5.1% gives -- (md: not comparable); the threshold is e11_vs_opponents.INF_SHARE_MAX.
2. boot_weights / seed_of: counts per resample sum to the deployment count, the same seed gives the same draws,
   seed_of is crc32 of "<label>|<base>".
3. analyse: one set of draws for every method (paired: a copy of the reference has difference 0 and ratio 1 in every
   resample, a constant shift has a degenerate interval), the interval equals a direct resampling loop, a rerun is
   identical, a missing or extra deployment makes the method incomplete without numbers.
4. dedup: an identical repeat is dropped and counted, a differing one stops.
5. Rows: 16 rows, the kriging interval after DM-Mask and GapCal-RW before GapCal; ADMIN_ROWS equals the trailing
   comments of paper/tables/v3/tab_admin.tex row by row.
6. Cells: minus / plus when the difference interval excludes 0, circle when the ratio interval contains 1, -- when not
   comparable or incomplete, 1.00 for GapCal; render_weighted has 16 rows and the LR mark on LSCP-QR in the KRG table.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e19_weighted_coverage.py -q

"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import e19_weighted_coverage as e

ROOT = CODE.parent


def _per(n: list[float], cov: list[float], is_: list[float], inf: list[float] | None = None,
         deploys: list[int] | None = None) -> pd.DataFrame:
    d = deploys or list(range(1000, 1000 + len(n)))
    return pd.DataFrame({"n": n, "cov": cov, "is": is_, "inf": inf or [0.0] * len(n)},
                        index=pd.Index(d, name="deploy"))


# ----------------------------------------------------------------------------- 1


def test_pooled_point() -> None:
    d = _per([100, 300], [0.8, 0.9], [10.0, 20.0], [0.0, 0.1])
    p = e.pooled_point(d)
    assert p["cov_mean"] == pytest.approx(0.85)
    assert p["cov_pooled"] == pytest.approx((80 + 270) / 400)
    assert p["unb_pooled"] == pytest.approx(30 / 400)
    assert p["is_pooled"] == pytest.approx((100 * 10 + 270 * 20) / 370)  # bounded pairs 100 and 270
    assert np.isnan(e.pooled_point(_per([1, 1], [1, 1], [1.0, np.inf]))["is_pooled"])
    # a deployment without bounded pairs (is NaN there) weighs 0
    z = e.pooled_point(_per([100, 50], [0.9, 0.0], [4.0, np.nan], [0.0, 1.0]))
    assert z["is_pooled"] == pytest.approx(4.0) and z["unb_pooled"] == pytest.approx(50 / 150)
    assert np.isnan(e.pooled_point(_per([10], [0.0], [np.nan], [1.0]))["is_pooled"])


def test_aggregate_metrics_is_finite() -> None:
    m = pd.DataFrame({"dataset": "x", "scheme": "cluster", "deploy": [1001, 1000], "predictor": "gp",
                      "method": "slscp", "score": "abs", "n_test_pairs": [200, 100], "cov": [0.9, 0.8],
                      "share_pairs_inf": [0.25, 0.0], "is_finite": [6.0, 3.0], "is_mean": [np.inf, 3.0]})
    a = e.aggregate_metrics(m, "gp", "slscp", "abs")
    assert list(a.index) == [1000, 1001]
    assert list(a["is"]) == [3.0, 6.0]
    nb, _ = e.bounded(a)
    assert list(nb) == [100.0, 150.0]
    assert e.pooled_point(a)["is_pooled"] == pytest.approx((300 + 900) / 250)


def test_aggregate_targets() -> None:
    t = pd.DataFrame({
        "dataset": "x", "scheme": "cluster", "deploy": [1000, 1000, 1000, 1001, 1000],
        "base": ["krg", "krg", "krg", "krg", "lr"], "variant": "v", "sensor": [1, 2, 3, 1, 1],
        "cov": [1.0, 0.5, 0.2, 0.9, 0.0], "width": [1.0, np.inf, 2.0, 1.0, 1.0], "is": [2.0, np.inf, 4.0, 3.0, 9.0],
        "n_pairs": [10, 30, 0, 5, 7]})
    a = e.aggregate_targets(t, "krg", "v")
    assert list(a.index) == [1000, 1001]
    assert a.loc[1000, "n"] == 40  # the sensor with n_pairs 0 is left out
    assert a.loc[1000, "cov"] == pytest.approx((10 + 15) / 40)
    assert a.loc[1000, "inf"] == pytest.approx(30 / 40)
    assert a.loc[1000, "is"] == pytest.approx(2.0)  # the unbounded sensor 2 leaves the interval score
    assert a.loc[1001, "is"] == pytest.approx(3.0)
    t2 = t.assign(cov=[np.nan, 0.5, 0.2, 0.9, 0.0], **{"is": [np.nan, 1.0, 1.0, 3.0, 9.0]})
    a2 = e.aggregate_targets(t2, "krg", "v")
    assert np.isnan(a2.loc[1000, "cov"]) and np.isnan(a2.loc[1000, "is"])


# ----------------------------------------------------------------------------- 2


def test_boot_weights_and_seed() -> None:
    w = e.boot_weights(7, 50, 123)
    assert w.shape == (50, 7)
    assert np.all(w.sum(axis=1) == 7)
    assert np.array_equal(w, e.boot_weights(7, 50, 123))
    assert not np.array_equal(w, e.boot_weights(7, 50, 124))
    assert e.seed_of("AQS 2024", "krg") == zlib.crc32(b"AQS 2024|krg") % 2**32


# ----------------------------------------------------------------------------- 3


def _setup() -> dict[str, pd.DataFrame | None]:
    rng = np.random.default_rng(0)
    n = rng.integers(50, 500, 12).astype(float)
    ref = _per(list(n), list(rng.uniform(0.8, 0.95, 12)), list(rng.uniform(5, 9, 12)))
    other = _per(list(n * 2), list(rng.uniform(0.7, 0.99, 12)), list(rng.uniform(5, 12, 12)))
    return {"gapcal": ref, "copy": ref.copy(), "shift": ref.assign(cov=ref["cov"] + 0.05), "other": other}


def test_analyse_paired() -> None:
    per = _setup()
    sd, idx, rec = e.analyse("X", "krg", per, b=300, seed=7)
    assert sd == 7 and idx == list(range(1000, 1012))
    c = rec["copy"]
    assert c["diff_lo"] == pytest.approx(0.0, abs=1e-12) and c["diff_hi"] == pytest.approx(0.0, abs=1e-12)
    assert c["ratio_lo"] == pytest.approx(1.0) and c["ratio_hi"] == pytest.approx(1.0)
    s = rec["shift"]
    assert s["diff_pp"] == pytest.approx(5.0)
    assert s["diff_lo"] == pytest.approx(5.0) and s["diff_hi"] == pytest.approx(5.0)
    _sd2, _i2, rec2 = e.analyse("X", "krg", per, b=300, seed=7)
    assert rec2["other"] == rec["other"]
    assert e.analyse("X", "krg", per, b=300)[0] == e.seed_of("X", "krg")


def test_analyse_matches_direct_loop() -> None:
    per = _setup()
    b, seed = 200, 11
    _sd, _idx, rec = e.analyse("X", "krg", per, b=b, seed=seed)
    draws = np.random.default_rng(seed).integers(0, 12, size=(b, 12))
    o, r = per["other"], per["gapcal"]
    assert o is not None and r is not None
    pc, dd, rr = [], [], []
    for k in range(b):
        so, sr = o.iloc[draws[k]], r.iloc[draws[k]]
        po, pr = e.pooled_point(so), e.pooled_point(sr)
        pc.append(100 * po["cov_pooled"])
        dd.append(100 * (po["cov_pooled"] - pr["cov_pooled"]))
        rr.append(po["is_pooled"] / pr["is_pooled"])
    for key, xs in (("cov", pc), ("diff", dd), ("ratio", rr)):
        lo, hi = np.percentile(xs, [2.5, 97.5])
        assert rec["other"][f"{key}_lo"] == pytest.approx(lo, rel=1e-9, abs=1e-9)
        assert rec["other"][f"{key}_hi"] == pytest.approx(hi, rel=1e-9, abs=1e-9)


def test_analyse_incomplete() -> None:
    per = _setup()
    ref = per["gapcal"]
    assert ref is not None
    per["short"] = ref.drop(index=[1003, 1007])
    per["more"] = pd.concat([ref, _per([10], [0.9], [1.0], deploys=[1050])])
    per["none"] = None
    per["empty_pairs"] = ref.assign(n=np.where(ref.index == 1005, 0.0, ref["n"]))
    _sd, _i, rec = e.analyse("X", "lr", per, b=50, seed=1)
    assert rec["short"]["status"] == "incomplete" and rec["short"]["missing"] == [1003, 1007]
    assert "cov_pooled" not in rec["short"]
    assert rec["more"]["status"] == "incomplete" and rec["more"]["extra"] == [1050]
    assert rec["none"]["status"] == "no result"
    assert rec["empty_pairs"]["status"] == "incomplete" and rec["empty_pairs"]["missing"] == [1005]
    assert e.cov_cell(rec["short"]) == "--" and e.ratio_cell(rec["short"], False) == "--"
    assert e.unb_cell(rec["short"]) == "--"


# ----------------------------------------------------------------------------- 4


def test_dedup() -> None:
    df = pd.DataFrame({"k": [1, 2, 1], "v": [0.5, 0.6, 0.5], "_dir": ["a", "a", "b"]})
    out, rep = e.dedup(df, ["k"], "t")
    assert rep == 1 and list(out["k"]) == [1, 2]
    with pytest.raises(e.DuplicateMismatch):
        e.dedup(df.assign(v=[0.5, 0.6, 0.7]), ["k"], "t")
    out2, rep2 = e.dedup(df.iloc[:2], ["k"], "t")
    assert rep2 == 0 and len(out2) == 2


# ----------------------------------------------------------------------------- 5


def test_rows() -> None:
    keys = [r.key for r in e.ROWS]
    assert len(keys) == 16
    assert keys[keys.index("cpmda") + 1] == "naive_snap"
    assert keys[keys.index("gapcal") - 1] == "fam_f01_gw"
    k = next(r for r in e.ROWS if r.key == "naive_snap")
    assert (k.method, k.pred, k.score, k.label) == ("naive_snap", "gp", "abs", "Kriging interval")
    rw = next(r for r in e.ROWS if r.key == "fam_f01_gw")
    g = next(r for r in e.ROWS if r.key == "gapcal")
    assert (rw.method, rw.group, rw.cls) == ("gam_t_global_f01_gw", g.group, g.cls)
    assert [r.key for r in e.ROWS if r.key not in ("naive_snap", "fam_f01_gw")] == [r.key for r in e.v3.ADMIN_ROWS]


def test_rows_match_tab_admin() -> None:
    for name in ("tab_admin.tex", "tab_admin_lr.tex"):
        tab = e.tab_rows(ROOT / "paper" / "tables" / "v3" / name)
        assert [t[:3] for t in tab] == [(r.method, r.score, r.group) for r in e.v3.ADMIN_ROWS]
        assert all(len(t[3]) == len(e.v3.BLOCKS) for t in tab)


# ----------------------------------------------------------------------------- 6


def _rec(**kw: float) -> dict[str, object]:
    base: dict[str, object] = {"status": "ok", "cov_pooled": 0.9012, "unb_pooled": 0.0, "diff_lo": -1.0,
                               "diff_hi": 1.0, "is_ratio": 1.234, "ratio_lo": 1.1, "ratio_hi": 1.3}
    return base | kw


def test_cells() -> None:
    assert e.cov_cell(_rec()) == "90.1"
    assert e.cov_cell(_rec(diff_lo=-3.0, diff_hi=-0.1)) == "90.1$^{-}$"
    assert e.cov_cell(_rec(diff_lo=0.2, diff_hi=3.0)) == "90.1$^{+}$"
    assert e.cov_cell(_rec(diff_lo=0.0, diff_hi=3.0)) == "90.1"
    assert e.unb_cell(_rec()) == "0.0"
    assert e.unb_cell(_rec(unb_pooled=0.0734)) == "7.3"
    assert e.ratio_cell(_rec(), False) == "1.23"
    assert e.ratio_cell(_rec(ratio_lo=0.95), False) == "1.23$^{\\circ}$"
    assert e.ratio_cell(_rec(is_ratio=float("nan")), False) == "--"
    assert e.ratio_cell(_rec(), True) == "1.00"
    assert e.cov_cell(None) == "--"


def test_render() -> None:
    res: dict[tuple[str, str], e.BlockResult] = {}
    for blk in e.v3.BLOCKS:
        for base in e.BASES:
            recs = {r.key: _rec() for r in e.ROWS if not (r.pred == "lr" and base != "lr")}
            res[(blk.key, base)] = e.BlockResult(blk, base, 1, 10, [], recs)
    lines = e.render_weighted(res, "krg", ["% head"])
    body = [ln for ln in lines if " % " in ln and "&" in ln]
    assert lines[0] == "% head"
    assert len(body) == 16
    assert body[4].startswith("LSCP-QR$^{\\ast}$ & 90.1 & 0.0 & 1.23")
    assert sum(ln == r"\midrule" for ln in lines) == 4
    assert "Cov. & Unb. & Ratio" in next(ln for ln in lines if ln.startswith("Method"))
    lr = e.render_weighted(res, "lr")
    assert any(ln.startswith("LSCP-QR & ") for ln in lr)
    gap = next(ln for ln in lines if ln.startswith(r"\GapCal{} &"))
    assert gap.count("1.00") == len(e.v3.BLOCKS)


# ----------------------------------------------------------------------------- 1b


def _five(share: float) -> dict[str, pd.DataFrame | None]:
    """GapCal bounded everywhere; 'u' has the given pooled unbounded share (spread unevenly over deployments)."""
    rng = np.random.default_rng(3)
    n = rng.integers(100, 400, 10).astype(float)
    ref = _per(list(n), list(rng.uniform(0.85, 0.95, 10)), list(rng.uniform(4, 8, 10)))
    raw = rng.uniform(0.0, 1.0, 10)
    inf = raw * share * n.sum() / (raw * n).sum()  # sum n inf / sum n == share
    u = _per(list(n), list(rng.uniform(0.85, 0.95, 10)), list(rng.uniform(5, 9, 10)), list(inf))
    return {"gapcal": ref, "u": u}


def test_five_percent_rule() -> None:
    assert e.INF_SHARE_MAX == 0.05
    import e11_vs_opponents as e11o

    assert e.INF_SHARE_MAX is e11o.INF_SHARE_MAX
    b, seed = 200, 5
    per = _five(0.049)
    _sd, _i, rec = e.analyse("X", "krg", per, b=b, seed=seed)
    u = rec["u"]
    assert u["unb_pooled"] == pytest.approx(0.049)
    assert np.isfinite(u["is_ratio"]) and e.ratio_cell(u, False) != "--"
    ud, rd = per["u"], per["gapcal"]
    assert ud is not None and rd is not None
    nb = ud["n"] * (1 - ud["inf"])
    assert u["is_pooled"] == pytest.approx((nb * ud["is"]).sum() / nb.sum())
    assert u["is_ratio"] == pytest.approx(u["is_pooled"] / e.pooled_point(rd)["is_pooled"])
    draws = np.random.default_rng(seed).integers(0, 10, size=(b, 10))
    rr = [e.pooled_point(ud.iloc[k])["is_pooled"] / e.pooled_point(rd.iloc[k])["is_pooled"] for k in draws]
    lo, hi = np.percentile(rr, [2.5, 97.5])
    assert u["ratio_lo"] == pytest.approx(lo, rel=1e-9) and u["ratio_hi"] == pytest.approx(hi, rel=1e-9)
    _sd, _i, rec2 = e.analyse("X", "krg", _five(0.051), b=b, seed=seed)
    v = rec2["u"]
    assert v["unb_pooled"] == pytest.approx(0.051)
    assert np.isnan(v["is_ratio"]) and np.isnan(v["ratio_lo"]) and np.isnan(v["ratio_hi"])
    assert np.isfinite(v["is_pooled"])  # still reported, only not compared
    assert e.ratio_cell(v, False) == "--"
    spec = next(r for r in e.ROWS if r.key == "slscp")
    assert "not comparable" in e._md_row(spec, v, False)
    assert "not comparable" not in e._md_row(spec, u, False)
