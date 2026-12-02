"""Tests of code/e17_select.py (the selection rule of plan/E17_design.md 2.1) on hand-made numbers.

In memory (per-deployment frames built directly, every deployment of the real design: 40 + 44 + 12 administrative,
16 synthetic cells x 10): every candidate starts at admin coverage 0.92, synthetic 0.91, interval score 0.9 against SW
1.0 (ratio 0.9 on every network), so the first candidate qualifies; then one condition is broken at a time.

1. All good -> M* = fam-f01-global.
2. (a): fam-f01-global at 89.5% in AQS LR (fam pool only) -> M* = fam-f01-match; the geo pool is untouched.
3. (b): gam_t_global_f01 at 88.5% in the synthetic AQS cluster LR cell (geo synth) -> fam-f01-global fails (b) as
   well, i.e. the synthetic cells of a fam candidate are those of the geo variant; M* = fam-f01-match.
4. (c): AQS ratio 1.1 -> fails; AQS ratio 0.9 but AQI-437 and AURN 1.5 (equal-weight log mean > 0) -> fails.
5. geo extra condition: every fam candidate and geo-f01-* fail (a); geo-o25-global has AQS at 90.5% (passes (a),
   fails the geo condition), geo-o25-match 92% -> M* = geo-o25-match.
6. NONE: every candidate has its lowest administrative cell at 89.5%; STOP: every one at 88%; one at exactly 89.0%
   -> NONE.
7. Paired ratio and t interval against a hand computation (numpy / scipy), the equal-weight mean, and a deployment
   left out of the pairing.
8. End to end through files (8 candidate variants, 2 sensors per deployment): complete -> exit 0, md / csv / sha256
   written and the sha256 file matches; one administrative deployment missing in --fam -> exit 1 and nothing
   written; a target count different from admin_units.csv -> exit 1; --allow-incomplete -> exit 0 with the
   unusable banner; --allow-incomplete aimed at evidence/ -> exit 2, nothing written; a test rename onto an
   existing name -> exit 2.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_select.py -q
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e11_vs_opponents as vo
import e17_select as sel

ADMIN_DEPLOYS = {n: list(range(1000, 1000 + sel.NET_EXPECTED[n])) for n in sel.NETS}
EMPTY = pd.DataFrame()


def _row(net: str, scheme: str, dep: int, base: str, method: str, cov: float, isc: float,
         source: str = "e11", predictor: str | None = None) -> dict:
    return {"dataset": net, "scheme": scheme, "base": base, "source": source, "method": method, "score": "abs",
            "predictor": predictor or base, "deploy": dep, "cov": cov, "loc_all": 0.5, "width": 1.0,
            "inf_pairs": 0.0, "is": isc, "is_mean": float("nan"), "n_pairs": 100.0, "n_times": float("nan")}


def _admin_frame(variants: tuple[str, ...] = sel.CAND_VARIANTS) -> pd.DataFrame:
    rows = [_row(n, "cluster", d, b, v, 0.92, 0.9) for n in sel.NETS for d in ADMIN_DEPLOYS[n] for b in sel.BASES
            for v in variants]
    return pd.DataFrame(rows)[vo.COLUMNS]


def _synth_frame(variants: tuple[str, ...] = sel.CAND_VARIANTS) -> pd.DataFrame:
    rows = [_row(ds, s, d, b, v, 0.91, 1.0) for ds, deps in sel.SYNTH_DEPLOYS.items() for s in sel.SYNTH_SCHEMES
            for d in deps for b in sel.BASES for v in variants]
    return pd.DataFrame(rows)[vo.COLUMNS]


def _sw_frame() -> pd.DataFrame:
    rows = [_row(n, "cluster", d, b, sel.SW, 0.90, 1.0, source="heavy", predictor="gp") for n in sel.NETS
            for d in ADMIN_DEPLOYS[n] for b in sel.BASES]
    return pd.DataFrame(rows)[vo.COLUMNS]


def _set(f: pd.DataFrame, col: str, val: float | np.ndarray, method: str | None = None, dataset: str | None = None,
         base: str | None = None, scheme: str | None = None) -> None:
    m = np.ones(len(f), dtype=bool)
    for c, v in (("method", method), ("dataset", dataset), ("base", base), ("scheme", scheme)):
        if v is not None:
            m &= (f[c] == v).to_numpy()
    f.loc[m, col] = val


def _inputs(admin: pd.DataFrame, fam: pd.DataFrame, synth: pd.DataFrame, sw: pd.DataFrame | None = None,
            excluded: dict | None = None) -> sel.Inputs:
    def pool(name: str, frame: pd.DataFrame) -> sel.PoolData:
        return sel.PoolData(name, (), EMPTY, EMPTY, EMPTY, 0, frame)

    return sel.Inputs(pool("admin", admin), pool("fam", fam), pool("synth", synth),
                      _sw_frame() if sw is None else sw, EMPTY, excluded or {})


def _run(inp: sel.Inputs) -> tuple[sel.Selection, list[sel.CandResult]]:
    res = [sel.evaluate(i + 1, c, inp) for i, c in enumerate(sel.CANDIDATES)]
    return sel.select(res), res


# ----------------------------------------------------------------------------- in memory


def test_candidate_order() -> None:
    labels = [c.label for c in sel.CANDIDATES]
    assert labels[:8] == ["fam-f01-global", "fam-f01-match", "fam-o25-global", "fam-o25-match", "fam-o50-global",
                          "fam-o50-match", "fam-o75-global", "fam-o75-match"]
    assert labels[8:] == [s.replace("fam", "geo") for s in labels[:8]]
    assert sel.CANDIDATES[2].variant == "gam_t_global_o25" and sel.CANDIDATES[2].floored
    assert not sel.CANDIDATES[0].floored


def test_first_qualifies() -> None:
    s, res = _run(_inputs(_admin_frame(), _admin_frame(), _synth_frame()))
    assert s.kind == "M*" and s.chosen is not None and s.chosen.cand.label == "fam-f01-global"
    assert s.lines == ()
    r = res[0]
    assert r.ratio["aqs_pm25"]["ratio_gm"] == pytest.approx(0.9)
    assert r.ratio_eq == pytest.approx(math.log(0.9))
    assert r.conds == {"a": True, "b": True, "c": True, "g": None}


def test_fail_a_fam_only() -> None:
    fam = _admin_frame()
    _set(fam, "cov", 0.895, method="gam_t_global_f01", dataset="aqs_pm25", base="lr")
    s, res = _run(_inputs(_admin_frame(), fam, _synth_frame()))
    assert s.chosen is not None and s.chosen.cand.label == "fam-f01-match"
    assert res[0].conds["a"] is False and res[0].conds["b"] and res[0].conds["c"]
    assert "(a)" in s.lines[0] and "89.5%" in s.lines[0] and "AQS · LR" in s.lines[0]
    assert res[8].qualified  # geo-f01-global reads --admin, untouched


def test_fail_b_fam_takes_geo_synth() -> None:
    syn = _synth_frame()
    _set(syn, "cov", 0.885, method="gam_t_global_f01", dataset="aqs_pm25", base="lr", scheme="cluster")
    s, res = _run(_inputs(_admin_frame(), _admin_frame(), syn))
    assert s.chosen is not None and s.chosen.cand.label == "fam-f01-match"
    assert res[0].conds["b"] is False and res[0].conds["a"]
    assert res[8].conds["b"] is False  # geo-f01-global: the same synthetic numbers
    assert res[0].synth == res[8].synth
    assert res[0].synth[("aqs_pm25", "cluster", "lr")]["cov_mean"] == pytest.approx(0.885)
    assert "AQS cluster · LR" in s.lines[0]


def test_fail_c() -> None:
    fam = _admin_frame()
    _set(fam, "is", 1.1, method="gam_t_global_f01", dataset="aqs_pm25", base="krg")
    s, res = _run(_inputs(_admin_frame(), fam, _synth_frame()))
    assert res[0].conds["c"] is False and s.chosen is not None and s.chosen.cand.label == "fam-f01-match"
    fam = _admin_frame()
    for net in ("aqi437", "aurn_pm25"):
        _set(fam, "is", 1.5, method="gam_t_global_f01", dataset=net, base="krg")
    s, res = _run(_inputs(_admin_frame(), fam, _synth_frame()))
    assert res[0].ratio["aqs_pm25"]["ratio_logmean"] < 0
    assert res[0].ratio_eq == pytest.approx((2 * math.log(1.5) + math.log(0.9)) / 3)
    assert res[0].conds["c"] is False and s.chosen is not None and s.chosen.cand.label == "fam-f01-match"
    # LR interval scores do not enter (c)
    fam = _admin_frame()
    _set(fam, "is", 5.0, method="gam_t_global_f01", base="lr")
    s, _r = _run(_inputs(_admin_frame(), fam, _synth_frame()))
    assert s.chosen is not None and s.chosen.cand.label == "fam-f01-global"


def test_geo_extra_condition() -> None:
    fam, adm = _admin_frame(), _admin_frame()
    _set(fam, "cov", 0.85, dataset="aurn_pm25", base="krg")  # every fam candidate fails (a)
    for v in ("gam_t_global_f01", "gam_t_match_f01"):
        _set(adm, "cov", 0.895, method=v, dataset="aqi437", base="krg")
    _set(adm, "cov", 0.905, method="gam_t_global_o25", dataset="aqs_pm25")
    s, res = _run(_inputs(adm, fam, _synth_frame()))
    assert all(r.conds["a"] is False for r in res[:10])
    r11 = res[10]
    assert r11.cand.label == "geo-o25-global" and r11.conds["a"] and r11.conds["g"] is False
    assert s.chosen is not None and s.chosen.cand.label == "geo-o25-match"
    assert "geo extra" in s.lines[-1] and "90.5%" in s.lines[-1]
    # the same 90.5% in a fam candidate with a floor is not checked against 91%
    fam2 = _admin_frame()
    _set(fam2, "cov", 0.905, method="gam_t_global_o25", dataset="aqs_pm25")
    _set(fam2, "cov", 0.85, method="gam_t_global_f01", dataset="aurn_pm25")
    _set(fam2, "cov", 0.85, method="gam_t_match_f01", dataset="aurn_pm25")
    s, res = _run(_inputs(_admin_frame(), fam2, _synth_frame()))
    assert res[2].conds["g"] is None and s.chosen is not None and s.chosen.cand.label == "fam-o25-global"


def test_none_and_stop() -> None:
    fam, adm = _admin_frame(), _admin_frame()
    for f in (fam, adm):
        _set(f, "cov", 0.895, dataset="aqs_pm25", base="krg")
    s, res = _run(_inputs(adm, fam, _synth_frame()))
    assert s.kind == "NONE" and s.chosen is None and len(s.lines) == 16
    assert all(r.min_admin == pytest.approx(0.895) for r in res)
    for f in (fam, adm):
        _set(f, "cov", 0.88, dataset="aqs_pm25", base="krg")
    s, _r = _run(_inputs(adm, fam, _synth_frame()))
    assert s.kind == "STOP" and len(s.lines) == 16
    _set(adm, "cov", 0.89, method="gam_t_match_o75", dataset="aqs_pm25", base="krg")
    s, _r = _run(_inputs(adm, fam, _synth_frame()))
    assert s.kind == "NONE"  # one candidate's lowest cell is 89.0%, not below


def test_ratio_hand_computed() -> None:
    n = sel.NET_EXPECTED["aqs_pm25"]
    rng = np.random.default_rng(7)
    cand_is = 0.9 * np.exp(rng.normal(0.0, 0.2, n))
    sw_is = np.exp(rng.normal(0.0, 0.1, n))
    fam, sw = _admin_frame(), _sw_frame()
    _set(fam, "is", cand_is, method="gam_t_global_f01", dataset="aqs_pm25", base="krg")
    _set(sw, "is", sw_is, dataset="aqs_pm25", base="krg")
    _s, res = _run(_inputs(_admin_frame(), fam, _synth_frame(), sw))
    r = res[0].ratio["aqs_pm25"]
    logs = np.log(cand_is / sw_is)
    half = stats.t.ppf(0.975, n - 1) * logs.std(ddof=1) / math.sqrt(n)
    assert r["ratio_n"] == n
    assert r["ratio_logmean"] == pytest.approx(logs.mean())
    assert r["ratio_gm"] == pytest.approx(math.exp(logs.mean()))
    assert r["ratio_lo"] == pytest.approx(math.exp(logs.mean() - half))
    assert r["ratio_hi"] == pytest.approx(math.exp(logs.mean() + half))
    other = math.log(0.9)  # AQI-437 and AURN: candidate 0.9 / SW 1.0
    assert res[0].ratio_eq == pytest.approx((logs.mean() + 2 * other) / 3)
    # a deployment whose target set differs is left out of the pairing
    inp = _inputs(_admin_frame(), fam, _synth_frame(), sw, {"fam": frozenset({("aqs_pm25", 1000)})})
    r2 = sel.evaluate(1, sel.CANDIDATES[0], inp).ratio["aqs_pm25"]
    assert r2["ratio_n"] == n - 1 and r2["ratio_excluded"] == 1
    assert r2["ratio_logmean"] == pytest.approx(logs[1:].mean())


# ----------------------------------------------------------------------------- end to end through files


def _targets(net: str, scheme: str, dep: int, variants: tuple[str, ...], cov: float, isc: float,
             n_sensors: int = 2) -> list[dict]:
    return [{"dataset": net, "scheme": scheme, "deploy": dep, "sensor": s, "base": b, "variant": v, "cov": cov,
             "width": 2.0, "is": isc, "n_pairs": 100, "q0": 1.0, "kappa": 1.0, "mu": float("nan"), "log_d1": 1.0,
             "n_dom": 5, "flag": False, "m": float("nan")}
            for v in variants for b in sel.BASES for s in range(n_sensors)]


def _write_pool(d: Path, keys: list[tuple[str, str, int]], cov: float, isc: float) -> None:
    d.mkdir(parents=True)
    rows = [r for k in keys for r in _targets(*k, sel.CAND_VARIANTS, cov, isc)]
    pd.DataFrame(rows).to_csv(d / "targets.csv", index=False)
    pd.DataFrame(keys, columns=["dataset", "scheme", "deploy"]).to_csv(d / "deploy.csv", index=False)


def _files(tmp: Path) -> dict[str, Path]:
    p = {k: tmp / k for k in ("admin", "fam", "synth", "sw", "splits")}
    akeys = [(n, "cluster", d) for n in sel.NETS for d in ADMIN_DEPLOYS[n]]
    _write_pool(p["admin"] / "blk", akeys, 0.92, 0.9)
    _write_pool(p["fam"] / "blk", akeys, 0.92, 0.9)
    skeys = [(ds, s, d) for ds, deps in sel.SYNTH_DEPLOYS.items() for s in sel.SYNTH_SCHEMES for d in deps]
    _write_pool(p["synth"] / "blk", skeys, 0.91, 1.0)
    (p["sw"] / "blk").mkdir(parents=True)
    pd.DataFrame([{"dataset": n, "scheme": "cluster", "deploy": d, "predictor": "gp", "method": sel.SW,
                   "score": "abs", "n_targets": 2, "n_test_pairs": 200, "cov": 0.9, "n_loc90": 1,
                   "share_loc90": 0.5, "loc_cov_p10": 0.8, "width": 2.0, "width_finite": 2.0,
                   "share_pairs_inf": 0.0, "is_mean": 1.0, "is_finite": 1.0} for n, _s, d in akeys]
                 ).to_csv(p["sw"] / "blk" / "metrics.csv", index=False)
    p["splits"].mkdir()
    pd.DataFrame([{"dataset": n, "deploy": d, "unit_type": "u", "unit_id": str(d), "n_targets": 2,
                   "n_observed": 20} for n, _s, d in akeys]).to_csv(p["splits"] / "admin_units.csv", index=False)
    return p


def _argv(p: dict[str, Path], out: Path, *extra: str) -> list[str]:
    return ["--admin", str(p["admin"]), "--fam", str(p["fam"]), "--synth", str(p["synth"]), "--sw", str(p["sw"]),
            "--admin-units", str(p["splits"] / "admin_units.csv"), "--out", str(out), *extra]


def test_end_to_end(tmp_path: Path) -> None:
    p = _files(tmp_path)
    out = tmp_path / "out" / "sel.md"
    assert sel.main(_argv(p, out)) == 0
    md = out.read_text()
    assert "M* = `fam-f01-global`" in md and "not to be used for selection" not in md and "Complete:" in md
    csv = pd.read_csv(out.with_suffix(".csv"))
    assert csv.loc[csv["metric"] == "kind", "value"].tolist() == ["M*"]
    sha = out.with_suffix(".sha256").read_text().splitlines()
    for line, f in zip(sha, (out, out.with_suffix(".csv")), strict=True):
        assert line == f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}"
    r = csv[(csv["entry"] == "fam-f01-global") & (csv["metric"] == "ratio_gm") & (csv["dataset"] == "aqs_pm25")]
    assert float(r["value"].iloc[0]) == pytest.approx(0.9)


def test_end_to_end_incomplete(tmp_path: Path) -> None:
    p = _files(tmp_path)
    dep = pd.read_csv(p["fam"] / "blk" / "deploy.csv")
    dep[~((dep["dataset"] == "aqs_pm25") & (dep["deploy"] == 1007))].to_csv(p["fam"] / "blk" / "deploy.csv",
                                                                             index=False)
    out = tmp_path / "out" / "sel.md"
    assert sel.main(_argv(p, out)) == 1
    assert not out.exists() and not out.with_suffix(".csv").exists()
    assert sel.main(_argv(p, out, "--allow-incomplete")) == 0
    assert "INCOMPLETE, not to be used for selection" in out.read_text() and "1007" in out.read_text()
    ev = ROOT / "evidence" / "_e17_select_test_should_not_exist.md"
    assert sel.main(_argv(p, ev, "--allow-incomplete")) == 2
    assert not ev.exists()


def test_end_to_end_target_count(tmp_path: Path) -> None:
    p = _files(tmp_path)
    u = pd.read_csv(p["splits"] / "admin_units.csv")
    u.loc[(u["dataset"] == "aurn_pm25") & (u["deploy"] == 1003), "n_targets"] = 3
    u.to_csv(p["splits"] / "admin_units.csv", index=False)
    out = tmp_path / "out" / "sel.md"
    assert sel.main(_argv(p, out)) == 1 and not out.exists()


def test_test_rename(tmp_path: Path) -> None:
    p = _files(tmp_path)
    out = tmp_path / "out" / "sel.md"
    assert sel.main(_argv(p, out, "--test-rename", "gam_t_global_o25=gam_t_global_f01")) == 2
    t = pd.DataFrame({"variant": ["a", "b"]})
    assert sel.rename_variants(t, {"a": "c"})["variant"].tolist() == ["c", "b"]
    with pytest.raises(ValueError):
        sel.rename_variants(t, {"a": "b"})
