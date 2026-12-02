"""Tests of code/e20_report.py on small stand-in data (no run directory of the project is read, except that main is
called once with test-only options that it must refuse before reading anything).

1. pool_blocks: coverage and unbounded share weighted by pairs, interval score and width by bounded pairs, a deployment
   missing in one block left out, a non-finite value on bounded pairs propagated, no bounded pair gives NaN.
2. common_deploys: intersection over the non-empty frames, within the expected deployments.
3. summarize: GapCal's ratio 1 without interval; the ratio is the geometric mean of per-deployment ratios; a pairing
   exclusion is counted and left out; the nominal rule (mean >= 89%, upper end >= 90%); judged False above 5%
   unbounded; cov_pooled.
4. analyse on synthetic frames: the R set is the intersection of the five blocks, the gap names the group, a whole
   missing tag is "no result", the pooled R coverage, the paired difference R - frozen, pairing exclusions of any R
   block for opponents only, the LR-only row under LR only, per-tag numbers on the tag's own set.
5. pooled_interval equals a direct resampling loop; NaN when the deployment set differs.
6. check_cells_admin: equal once written with %.10g; a changed value and a changed judged flag are reported.
7. check_tag: chunks cut differently per group, one check_dirs call per directory tuple, problems of other deployments
   filtered, a changed test time, a missing group, a wrong rule and the precheck counts are reported.
8. check_lines: a gap the precheck marks not runnable is not a problem; a runnable one is.
9. Cells and tables: bold, minus / plus, --, circle, LR mark, two panels of 13 rows; lag table columns.
10. main refuses test-only --r-blocks with outputs under evidence/ and blocks outside 2..6 (exit 2).

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e20_report.py -q

"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import e19_weighted_coverage as e19
import e20_report as e

BLK = e.BLOCKS[2]  # AURN 2024: dataset aurn_pm25, set aurn2024
EXPECTED = [1000, 1001, 1002]


def _row(spec, base: str, d: int, cov: float, n: float = 100.0, inf: float = 0.0, is_: float = 10.0) -> dict:
    return {"dataset": BLK.dataset, "scheme": "cluster", "base": base, "source": spec.group, "method": spec.method,
            "score": spec.score, "predictor": spec.predictor(base), "deploy": d, "cov": cov, "loc_all": np.nan,
            "width": 2.0 * is_ / 3.0, "inf_pairs": inf, "is": is_, "is_mean": np.nan, "n_pairs": n, "n_times": np.nan,
            "split": "admin"}


def _frame(deploys: list[int], cov=lambda s, b, d: 0.9, n=lambda s, b, d: 100.0, is_=lambda s, b, d: 10.0,
           skip=lambda s, b, d: False) -> pd.DataFrame:
    rows = [_row(s, b, d, cov(s, b, d), n(s, b, d), 0.0, is_(s, b, d)) for s, b in e.lines_of() for d in deploys
            if not skip(s, b, d)]
    return pd.DataFrame(rows, columns=e.FRAME_COLS)


def _per(deploys: list[int], cov: list[float], n: list[float], inf: list[float] | None = None,
         is_: list[float] | None = None, width: list[float] | None = None) -> pd.DataFrame:
    k = len(deploys)
    return pd.DataFrame({"dataset": "x", "scheme": "cluster", "base": "krg", "source": "e17fam", "method": "m",
                         "score": "abs", "predictor": "krg", "deploy": deploys, "cov": cov, "loc_all": np.nan,
                         "width": width or [1.0] * k, "inf_pairs": inf or [0.0] * k, "is": is_ or [1.0] * k,
                         "is_mean": np.nan, "n_pairs": n, "n_times": np.nan, "split": "admin"})


# ----------------------------------------------------------------------------- 1, 2


def test_pool_blocks_weights() -> None:
    a = _per([1000, 1001], [0.8, 0.9], [100, 50], inf=[0.0, 0.2], is_=[10.0, 20.0], width=[4.0, 6.0])
    b = _per([1000, 1001, 1002], [0.9, 1.0, 0.5], [300, 50, 10], inf=[0.5, 0.0, 0.0], is_=[30.0, 40.0, 1.0],
             width=[8.0, 2.0, 1.0])
    p = e.pool_blocks([a, b], [1000, 1001, 1002]).set_index("deploy")
    assert list(p.index) == [1000, 1001]  # 1002 is not in every block
    assert p.loc[1000, "cov"] == pytest.approx((80 + 270) / 400)
    assert p.loc[1000, "inf_pairs"] == pytest.approx(150 / 400)
    # bounded pairs: 100 (block a) and 150 (block b)
    assert p.loc[1000, "is"] == pytest.approx((100 * 10 + 150 * 30) / 250)
    assert p.loc[1000, "width"] == pytest.approx((100 * 4 + 150 * 8) / 250)
    assert p.loc[1001, "n_pairs"] == 100
    assert p.loc[1001, "is"] == pytest.approx((40 * 20 + 50 * 40) / 90)
    assert set(p.columns) >= set(e.FRAME_COLS) - {"deploy"}
    assert e.pool_blocks([a, b], [1001]).shape[0] == 1


def test_pool_blocks_nan_and_unbounded() -> None:
    a = _per([1000], [0.8], [100], is_=[np.nan])
    b = _per([1000], [0.9], [100])
    assert math.isnan(float(e.pool_blocks([a, b], [1000])["is"].iloc[0]))
    c = _per([1000], [1.0], [100], inf=[1.0], is_=[np.nan])  # all pairs unbounded: is NaN there is fine
    d = _per([1000], [1.0], [100], inf=[1.0], is_=[np.nan])
    p = e.pool_blocks([c, d], [1000]).iloc[0]
    assert math.isnan(float(p["is"])) and p["inf_pairs"] == pytest.approx(1.0) and p["cov"] == pytest.approx(1.0)
    f = _per([1000], [np.nan], [100])
    assert math.isnan(float(e.pool_blocks([f, b], [1000])["cov"].iloc[0]))
    assert e.pool_blocks([], [1000]).empty and e.pool_blocks([a], []).empty


def test_common_deploys() -> None:
    f1, f2 = _per([1000, 1001, 1002], [1, 1, 1], [1, 1, 1]), _per([1001, 1002, 1003], [1, 1, 1], [1, 1, 1])
    assert e.common_deploys({"a": f1, "b": f2, "c": f1.iloc[:0]}, [1000, 1001, 1002]) == [1001, 1002]
    assert e.common_deploys({"a": f1.iloc[:0]}, [1000]) == []


# ----------------------------------------------------------------------------- 3


def test_summarize_ratio_and_rules() -> None:
    ref = _per([1000, 1001, 1002], [0.9, 0.9, 0.9], [100, 100, 100], is_=[10.0, 10.0, 10.0])
    x = _per([1000, 1001, 1002], [0.9, 0.9, 0.9], [100, 100, 100], is_=[11.0, 12.0, 13.0])
    s = e.summarize(ref, ref, True, set())
    assert s["ratio_gm"] == 1.0 and math.isnan(s["ratio_lo"]) and s["ratio_n"] == 0
    r = e.summarize(x, ref, False, set())
    assert r["ratio_gm"] == pytest.approx(math.exp(np.mean(np.log([1.1, 1.2, 1.3]))))
    assert r["ratio_n"] == 3 and r["ratio_excluded"] == 0
    r2 = e.summarize(x, ref, False, {1002})
    assert r2["ratio_n"] == 2 and r2["ratio_excluded"] == 1
    assert r2["n_deploy"] == 3  # the exclusion only touches the pairing
    # nominal: mean >= 89% and the t 95% upper end >= 90%
    ok = _per([1000, 1001, 1002], [0.895, 0.90, 0.905], [1, 1, 1])
    assert e.summarize(ok, ok, True, set())["nominal"] == 1.0
    low = _per([1000, 1001, 1002], [0.885, 0.886, 0.887], [1, 1, 1])
    assert e.summarize(low, low, True, set())["nominal"] == 0.0
    one = _per([1000], [0.95], [1])
    assert math.isnan(e.summarize(one, one, True, set())["nominal"])
    # judged: unbounded share above 5% (deployment mean)
    unb = _per([1000, 1001], [0.9, 0.9], [100, 100], inf=[0.02, 0.06])  # mean 4%
    assert e.summarize(unb, ref, False, set())["judged"] == 1.0
    unb2 = _per([1000, 1001], [0.9, 0.9], [100, 100], inf=[0.04, 0.08])  # mean 6%
    assert e.summarize(unb2, ref, False, set())["judged"] == 0.0
    w = _per([1000, 1001], [0.8, 0.9], [100, 300])
    assert e.summarize(w, w, True, set())["cov_pooled"] == pytest.approx((80 + 270) / 400)
    assert e.summarize(w.iloc[:0], w, False, set())["n_deploy"] == 0


# ----------------------------------------------------------------------------- 4


def _inputs(missing_heavy_r4: bool = True) -> e.Inputs:
    frozen = _frame(EXPECTED, cov=lambda s, b, d: 0.9)
    tags: dict[str, pd.DataFrame] = {}
    for k in range(2, 7):
        t = f"R_b{k}"
        tags[t] = _frame(EXPECTED, cov=lambda s, b, d, k=k: 0.80 + 0.02 * (k - 2) + 0.001 * (d - 1000),
                         n=lambda s, b, d, k=k: 100.0 * (k - 1),
                         is_=lambda s, b, d, k=k: (12.0 if s.key != e.REF else 10.0) + k,
                         skip=(lambda s, b, d: missing_heavy_r4 and s.group == "heavy" and d == 1002)
                         if t == "R_b4" else (lambda s, b, d: False))
    tags["L_b4"] = _frame(EXPECTED, cov=lambda s, b, d: 0.85)
    excl = {t: set() for t in tags} | {"R_b3": {1001}}
    return e.Inputs(frozen, set(), pd.DataFrame(), tags, excl, list(EXPECTED))


def test_analyse_sets_gaps_and_pooling() -> None:
    an = e.analyse(BLK, _inputs(), tuple(f"R_b{k}" for k in range(2, 7)), b=200)
    assert an.used["R_b2"] == EXPECTED and an.used["R_b4"] == [1000, 1001]
    assert an.used["R"] == [1000, 1001]
    assert ("R_b4", 1002, "rows of group heavy missing") in an.gaps
    assert any("L_b6: no result for the whole segment" in x for x in an.no_result)
    assert an.used["L_b6"] == []
    gap = next(s for s in e.ROWS if s.key == e.REF)
    rec = an.rec(gap, "krg", "R")
    w = np.array([100.0 * (k - 1) for k in range(2, 7)])
    c = np.array([0.80 + 0.02 * (k - 2) for k in range(2, 7)])
    pooled_1000 = float((w * c).sum() / w.sum())
    pooled_1001 = float((w * (c + 0.001)).sum() / w.sum())
    assert rec["n_deploy"] == 2
    assert rec["cov_mean"] == pytest.approx((pooled_1000 + pooled_1001) / 2)
    assert rec["diff_pp"] == pytest.approx(100 * ((pooled_1000 + pooled_1001) / 2 - 0.9))
    assert rec["ratio_gm"] == 1.0
    # opponents: deployment 1001 is excluded in R_b3, so their R ratio pairs only 1000; e17fam rows (HCP-R) pair both
    sw = an.rec(next(s for s in e.ROWS if s.key == "sw"), "krg", "R")
    assert sw["ratio_n"] == 1 and sw["ratio_excluded"] == 1
    hcp = an.rec(next(s for s in e.ROWS if s.key == "hcp"), "krg", "R")
    assert hcp["ratio_n"] == 2 and hcp["ratio_excluded"] == 0
    # interval scores: GapCal 10 + k, the others 12 + k, pooled with weights 100 (k - 1)
    exp_ratio = float((w * (12.0 + np.arange(2, 7))).sum() / (w * (10.0 + np.arange(2, 7))).sum())
    assert hcp["ratio_gm"] == pytest.approx(exp_ratio)
    # per-tag numbers on the tag's own set
    assert an.rec(gap, "krg", "R_b2")["n_deploy"] == 3
    assert an.rec(gap, "krg", "R_b4")["n_deploy"] == 2
    assert an.rec(gap, "krg", "L_b4")["cov_mean"] == pytest.approx(0.85)
    # the LR-only row exists under LR only, and the KRG table takes it from LR
    jx = next(s for s in e.ROWS if s.pred == "lr")
    assert ("jx", "krg", "R") not in an.cells and ("jx", "lr", "R") in an.cells
    assert an.rec(jx, "krg", "R") is an.cells[("jx", "lr", "R")]
    # frozen numbers and the reading-weighted interval
    fz = an.rec(gap, "krg", "frozen")
    assert fz["cov_mean"] == pytest.approx(0.9) and fz["n_deploy"] == 3
    assert fz["cov_pooled_lo"] == pytest.approx(0.9) and fz["cov_pooled_hi"] == pytest.approx(0.9)


def test_analyse_complete() -> None:
    an = e.analyse(BLK, _inputs(missing_heavy_r4=False), tuple(f"R_b{k}" for k in range(2, 7)), b=50)
    assert an.used["R"] == EXPECTED
    assert not [g for g in an.gaps if g[0].startswith("R_")]


# ----------------------------------------------------------------------------- 5, 6


def test_pooled_interval_matches_loop() -> None:
    rows = _per([1000, 1001, 1002, 1003], [0.8, 0.9, 0.95, 0.7], [100, 50, 300, 20])
    idx = [1000, 1001, 1002, 1003]
    w = e19.boot_weights(4, 500, 7)
    lo, hi = e.pooled_interval(rows, idx, w)
    draws = np.random.default_rng(7).integers(0, 4, size=(500, 4))
    n, c = rows["n_pairs"].to_numpy(float), rows["cov"].to_numpy(float)
    vals = [float((n[d] * c[d]).sum() / n[d].sum()) for d in draws]
    assert (lo, hi) == pytest.approx(tuple(np.percentile(vals, [2.5, 97.5])))
    assert all(math.isnan(v) for v in e.pooled_interval(rows.iloc[:3], idx, w))
    assert e.boot_seed("aurn_2024", "krg", "R") == e.boot_seed("aurn_2024", "krg", "R")


def test_check_cells_admin() -> None:
    an = e.analyse(BLK, _inputs(missing_heavy_r4=False), ("R_b2",), b=20)
    rows = []
    for s, base in e.lines_of():
        rec = an.cells[(s.key, base, "frozen")]
        row = {"block": BLK.key, "base": base, "row": s.key}
        for mine, col in e.CHECK_COLS:
            v = rec[mine]
            row[col] = ("True" if v == 1.0 else "False") if col == "judged" and not math.isnan(v) else (
                float(e.CELLS_FMT % v) if not math.isnan(v) else np.nan)
        rows.append(row)
    cells = pd.DataFrame(rows)
    n, _worst, bad = e.check_cells_admin([an], cells)
    assert n == len(e.lines_of()) * len(e.CHECK_COLS) and not bad
    c2 = cells.copy()
    c2.loc[0, "cov_mean"] = c2.loc[0, "cov_mean"] + 1e-6
    c2.loc[1, "judged"] = "False"
    _n, _w, bad2 = e.check_cells_admin([an], c2)
    assert len(bad2) == 2 and any("cov_mean" in x for x in bad2) and any("judged" in x for x in bad2)


# ----------------------------------------------------------------------------- 7, 8


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _times(d: int, test_tag: str = "") -> dict:
    t = {k: {"n": n, "first": 0, "last": n - 1, "sha256": _sha(f"{k}{d}{test_tag if k == 'test' else ''}")}
         for k, n in (("train", 2000), ("cal", 732), ("val", 0), ("test", 400))}
    return {"times": t, "order": {"ok": True}}


def _chunk(root: Path, group: str, name: str, deps: list[int], rule: str = "R", block: int = 2,
           alter: dict[int, str] | None = None) -> Path:
    d = root / "R_b2" / "aurn2024" / group / name
    d.mkdir(parents=True)
    info = {"rule": rule, "block": block, "frozen_code_check": {"available": True, "all_match": True},
            "deployments": {e.dkey(BLK.dataset, i): _times(i, (alter or {}).get(i, "")) for i in deps}}
    (d / "e20_time.json").write_text(json.dumps(info))
    pd.DataFrame({"dataset": BLK.dataset, "scheme": "cluster", "deploy": deps, "n_cal": 732, "n_test": 400,
                  "n_test_pairs": 2396}).to_csv(d / "deploy.csv", index=False)
    return d


def test_check_tag_chunks_and_problems(tmp_path: Path) -> None:
    _chunk(tmp_path, "e17fam", "aurn_pm25_cluster_1000_1001", [1000])
    _chunk(tmp_path, "e17fam", "aurn_pm25_cluster_1001_1002", [1001])
    _chunk(tmp_path, "heavy", "aurn_pm25_cluster_1000_1002", [1000, 1001])
    _chunk(tmp_path, "cheap", "aurn_pm25_cluster_1000_1002", [1000, 1001])
    tc = e.check_tag(tmp_path, "R_b2", BLK, None)
    assert not tc.problems, tc.problems
    assert tc.n_calls == 2 and sorted(tc.counts) == [1000, 1001]
    assert tc.counts[1000]["n_cal"] == 732 and tc.counts[1000]["pairs"] == [2396]
    pc = pd.DataFrame({"tag": ["aurn2024", "aurn2024"], "deploy": [1000, 1001], "ok_R_b2": [1, 1],
                       "ncal_R_b2": [732, 700], "ntest_R_b2": [400, 400]})
    tc2 = e.check_tag(tmp_path, "R_b2", BLK, pc)
    assert len(tc2.problems) == 1 and "deployment 1001" in tc2.problems[0] and "700" in tc2.problems[0]


def test_check_tag_detects_differences(tmp_path: Path) -> None:
    _chunk(tmp_path, "e17fam", "aurn_pm25_cluster_1000_1002", [1000, 1001])
    _chunk(tmp_path, "heavy", "aurn_pm25_cluster_1000_1002", [1000, 1001])
    _chunk(tmp_path, "cheap", "aurn_pm25_cluster_1000_1002", [1000, 1001], alter={1001: "x"})
    tc = e.check_tag(tmp_path, "R_b2", BLK, None)
    assert tc.problems and all("cluster|1000" not in p for p in tc.problems)
    assert any("1001" in p and "test_sha256" in p for p in tc.problems)


def test_check_tag_missing_group_and_rule(tmp_path: Path) -> None:
    _chunk(tmp_path, "e17fam", "aurn_pm25_cluster_1000_1001", [1000], rule="L")
    _chunk(tmp_path, "heavy", "aurn_pm25_cluster_1000_1001", [1000])
    tc = e.check_tag(tmp_path, "R_b2", BLK, None)
    assert any("only groups e17fam, heavy have time records" in p for p in tc.problems)
    assert any("recorded as L segment 2" in p for p in tc.problems)


def test_check_lines_precheck() -> None:
    an = e.Analysis(BLK, ("R_b2",), ("R_b2",), gaps=[("R_b2", 1002, "rows of group heavy missing"), ("R_b2", 1001, "rows of group heavy missing")])
    pc = pd.DataFrame({"tag": ["aurn2024"] * 3, "deploy": EXPECTED, "ok_R_b2": [1, 1, 0]})
    lines, problems = e.check_lines([], [an], pc)
    assert problems == ["AURN 2024 R_b2 deployment 1001: rows of group heavy missing"]
    assert any("deployments that cannot be run: 1002" in x for x in lines)
    _l, p2 = e.check_lines([], [an], None)
    assert p2 == ["AURN 2024 R_b2 deployment 1001–1002: rows of group heavy missing"]


# ----------------------------------------------------------------------------- 9, 10


def test_cells() -> None:
    base = {"n_deploy": 3.0, "cov_mean": 0.912, "nominal": 1.0, "judged": 1.0, "ratio_gm": 1.234, "ratio_lo": 1.1,
            "ratio_hi": 1.3, "diff_lo_pp": -2.0, "diff_hi_pp": -0.5}
    assert e.cov_cell(base) == r"\textbf{91.2}"
    assert e.cov_cell(base, diff_mark=True) == r"\textbf{91.2}" + e.MINUS
    assert e.cov_cell(base | {"diff_lo_pp": 0.1, "diff_hi_pp": 1.0}, diff_mark=True).endswith(e.PLUS)
    assert e.cov_cell(base | {"diff_lo_pp": -0.1, "diff_hi_pp": 1.0}, diff_mark=True) == r"\textbf{91.2}"
    assert e.cov_cell(base | {"judged": 0.0}) == "91.2"
    assert e.cov_cell(None) == "--" and e.cov_cell({"n_deploy": 0.0}) == "--"
    assert e.ratio_cell(base, False) == "1.23"
    assert e.ratio_cell(base | {"ratio_lo": 0.9}, False) == "1.23" + r"$^{\circ}$"
    assert e.ratio_cell(base | {"judged": 0.0}, False) == "--"
    assert e.ratio_cell(base, True) == "1.00" and e.ratio_cell({"n_deploy": 0.0}, True) == "--"


def test_tables() -> None:
    an = e.analyse(BLK, _inputs(missing_heavy_r4=False), tuple(f"R_b{k}" for k in range(2, 7)), b=20)
    lines = e.render_timeorder([an])
    rows = [x for x in lines if x.rstrip().endswith("]") and " % " in x]
    assert len(rows) == 2 * len(e.ROWS) == 26
    assert sum("Kriging predictor" in x or "Linear predictor" in x for x in lines) == 2
    assert any(x.startswith("LSCP-QR" + e.v3.pt.LR_MARK) for x in lines)  # KRG panel
    assert any(x.startswith("LSCP-QR &") for x in lines)  # LR panel
    assert all(len(x.split(" & ")) == 4 for x in rows)  # one set: label + 3 cells
    lag = e.render_lag([an])
    assert "Method & 1 mo. & 3 mo. & 5 mo." in " ".join(lag)
    assert [r.key for r in e.ROWS] == [r.key for r in e.v3.ADMIN_ROWS if r.group != "ours"]


def test_main_refuses_test_only_under_evidence() -> None:
    assert e.main(["--r-blocks", "2", "6"]) == 2
    assert e.main(["--r-blocks", "7"]) == 2
