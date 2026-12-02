"""Tests of code/e22_report.py on small synthetic inputs (no run directory of the project is read; the split
directories are replaced by a stand-in cell_range, the graph check by a stub).

1. frame_of + analyse_set: pair-weighted deployment coverage, the mean over deployments, nominal as e11_dev._nominal,
   GapCal's ratio 1, the ratio = geometric mean of per-deployment interval-score ratios, unbounded share and the 5%
   rule (nominal but not judged = not reached), reading-weighted coverage and its bootstrap interval (direct loop).
2. completeness: a complete set gives no problem; missing deployments, an extra block, a deployment in the wrong
   block, a failures.csv row, a missing failures.csv, wrong epochs and fold_by, a missing variant, a short variant,
   graph problems and a split count that differs from the paper's block are each reported.
3. verdicts and render_tex: the sentence per set, the unbounded note; bold, --, 1.00, CI, n/N in the header.
4. admin_rows / long_table: KRG and LR rows copied from a cells_admin frame, not recomputed.
5. run: complete -> exit 0 and three files; incomplete -> exit 1 and nothing; --allow-incomplete -> INCOMPLETE /
   INCOMPLETE marks; --allow-incomplete with an output under evidence/ -> exit 2 and nothing written.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e22_report.py -q

"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import e11_dev as e11
import e19_weighted_coverage as e19
import e22_report as e

AURN = e.SETS[1]
DS = AURN.block.dataset
SCP, LOOT, GC = (ln.variant for ln in e.LINES)
EPOCHS = 750


def _targets(deploys: list[int], cov: dict[str, list[float]] | None = None, n_t: int = 2,
             isc: dict[str, list[float]] | None = None, inf: dict[str, list[int]] | None = None,
             dataset: str = DS) -> pd.DataFrame:
    """targets.csv rows: every variant, n_t targets per deployment with 100 and 300 pairs (target 0, 1, ...).

    cov[variant][i]: coverage of every target of deployment i (default 0.9); isc: interval score (default 10);
    inf[variant]: deployment indices whose target 0 has an infinite width.
    """
    rows = []
    for i, d in enumerate(deploys):
        for v in e.VARIANTS:
            c = (cov or {}).get(v, [0.9] * len(deploys))[i]
            s = (isc or {}).get(v, [10.0] * len(deploys))[i]
            for k in range(n_t):
                w = math.inf if k == 0 and i in (inf or {}).get(v, []) else 2.0 * s / 3.0
                rows.append({"dataset": dataset, "scheme": "cluster", "deploy": d, "sensor": k, "base": "ignnk",
                             "variant": v, "cov": c, "width": w, "is": s if math.isfinite(w) else math.inf,
                             "n_pairs": 100 + 200 * k, "q0": 1.0, "kappa": 0.5, "mu": np.nan, "log_d1": 1.0,
                             "n_dom": 10, "flag": False, "m": np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 1. numbers


def test_analyse_set_numbers() -> None:
    deps = [1000, 1001, 1002, 1003]
    cov = {GC: [0.90, 0.91, 0.92, 0.89], SCP: [0.84, 0.86, 0.85, 0.83], LOOT: [0.95, 0.95, 0.95, 0.95]}
    isc = {GC: [10.0, 20.0, 10.0, 10.0], SCP: [12.0, 30.0, 11.0, 10.0]}
    t = _targets(deps, cov, isc=isc, inf={LOOT: [0]})
    cells, seed = e.analyse_set(e.frame_of(t), AURN, 200)
    assert seed == zlib.crc32(f"e22|{AURN.year}|ignnk|cov_pooled".encode()) % 2**32
    g, s, lt = cells["gapcal"], cells["scp"], cells["loo_t_sc"]
    assert g["n_deploy"] == 4 and g["cov_mean"] == pytest.approx(np.mean(cov[GC]))
    nom, iv = e11._nominal(np.array(cov[GC]))
    assert g["nominal"] == float(nom) and g["cov_lo"] == pytest.approx(iv.lo) and g["cov_hi"] == pytest.approx(iv.hi)
    assert g["reached"] == 1.0 and s["nominal"] == 0.0 and s["reached"] == 0.0
    assert g["ratio_gm"] == 1.0 and s["ratio_n"] == 4
    want = math.exp(np.mean(np.log(np.array(isc[SCP]) / np.array(isc[GC]))))
    assert s["ratio_gm"] == pytest.approx(want) and s["ratio_lo"] < want < s["ratio_hi"]
    assert s["below85"] == pytest.approx(0.5)
    # loo_t_sc: deployment 0 has target 0 (100 of 400 pairs) unbounded -> mean share 0.25 / 4 > 5%: not judged
    assert lt["inf_share"] == pytest.approx(0.25 / 4) and lt["judged"] == 0.0
    assert lt["nominal"] == 1.0 and lt["reached"] == 0.0
    # reading-weighted coverage: every deployment has 400 pairs -> equals the plain mean
    assert g["cov_pooled"] == pytest.approx(np.mean(cov[GC])) and g["n_pairs"] == 1600
    w = e19.boot_weights(4, 200, seed)
    c = np.array(cov[GC])
    lo, hi = np.percentile((w @ (400 * c)) / (w @ np.full(4, 400.0)), [2.5, 97.5])
    assert (g["cov_pooled_lo"], g["cov_pooled_hi"]) == pytest.approx((lo, hi))
    assert g["deployments"] == "1000-1003"


def test_pair_weighted_deployment_coverage() -> None:
    t = _targets([1000, 1001])
    t.loc[(t["variant"] == GC) & (t["deploy"] == 1000) & (t["sensor"] == 1), "cov"] = 0.5  # 300 of 400 pairs
    f = e.frame_of(t)
    row = f[(f["method"] == GC) & (f["deploy"] == 1000)].iloc[0]
    assert row["cov"] == pytest.approx((100 * 0.9 + 300 * 0.5) / 400)
    assert set(f["method"]) == {SCP, LOOT, GC}


# ----------------------------------------------------------------------------- 2. completeness


def _write_block(root: Path, d: int, t: pd.DataFrame | None = None, epochs: int = EPOCHS, fold: str = "mask",
                 failures: bool = True, fail_row: bool = False, name: str | None = None) -> Path:
    bd = root / AURN.year / (name or f"{DS}_cluster_{d}_{d + 1}")
    bd.mkdir(parents=True, exist_ok=True)
    (_targets([d], n_t=2) if t is None else t).to_csv(bd / "targets.csv", index=False)
    pd.DataFrame([{"dataset": DS, "scheme": "cluster", "deploy": d, "base": "ignnk", "n_unobserved": 2,
                   "epochs_max": epochs, "fold_by": fold}]).to_csv(bd / "deploy.csv", index=False)
    if failures:
        rows = [{"dataset": DS, "scheme": "cluster", "deploy": d, "error": "boom"}] if fail_row else []
        pd.DataFrame(rows, columns=["dataset", "scheme", "deploy", "error"]).to_csv(bd / "failures.csv", index=False)
    (bd / "config.json").write_text("{}")
    return bd


def _no_graph(out_dir: Path, dataset: str) -> list[str]:
    return []


def _check(root: Path, expected: list[int], sp: e.SetSpec = AURN, gc=_no_graph) -> list[str]:
    ld, dirs = e.load_set(root, sp)
    return e.completeness(ld, dirs, sp, expected, gc, EPOCHS)


def _small(sp: e.SetSpec, n: int) -> e.SetSpec:
    return e.SetSpec(sp.year, dataclasses.replace(sp.block, n_expected=n))


def test_completeness_complete(tmp_path: Path) -> None:
    for d in (1000, 1001, 1002):
        _write_block(tmp_path, d)
    assert _check(tmp_path, [1000, 1001, 1002], _small(AURN, 3)) == []


def test_completeness_problems(tmp_path: Path) -> None:
    _write_block(tmp_path, 1000, epochs=3)
    _write_block(tmp_path, 1001, fold="sensor", fail_row=True)
    _write_block(tmp_path, 1002, name="stray_block")
    t = _targets([1003])
    t = t[(t["variant"] != "g") & ~((t["variant"] == GC) & (t["sensor"] == 1))]
    _write_block(tmp_path, 1003, t=t, failures=False)
    probs = _check(tmp_path, [1000, 1001, 1002, 1003, 1004], _small(AURN, 5),
                   gc=lambda o, ds: ["rule differs"] if o.name.endswith("1000_1001") else [])
    txt = "\n".join(probs)
    assert "missing deployments 1004 (1)" in txt
    assert "extra block directory stray_block" in txt and "#1002 in block stray_block" in txt
    assert "failures.csv #1001: boom" in txt and "missing failures.csv" in txt
    assert "#1000: epochs_max of deploy.csv = 3, should be 750" in txt
    assert "#1001: fold_by of deploy.csv = sensor, should be mask" in txt
    assert "#1003: variant g missing (0 row(s))" in txt and f"#1003: variant {GC} has 1 row(s) (1 target(s)), n_unobserved = 2" in txt
    assert "graph rule: rule differs" in txt
    probs = _check(tmp_path, [1000, 1001, 1002, 1003], _small(AURN, 5))
    assert any("4 deployments counted in the split, the paper table needs 5" in p for p in probs)
    probs = _check(tmp_path, [1000, 1001, 1002])
    assert any("extra deployment #1003" in p for p in probs)


# ----------------------------------------------------------------------------- 3. verdicts and tex


def _result(sp: e.SetSpec, cells: dict, problems: list[str] | None = None) -> e.SetResult:
    return e.SetResult(sp, list(range(sp.block.n_expected)), problems or [], cells)


def _cells(g_cov: list[float], s_cov: list[float], s_inf: list[int] | None = None) -> dict:
    n = len(g_cov)
    t = _targets(list(range(1000, 1000 + n)), {GC: g_cov, SCP: s_cov}, isc={SCP: [12.0] * n},
                 inf={SCP: s_inf or []})
    return e.analyse_set(e.frame_of(t), AURN, 50)[0]


def test_verdicts_and_tex() -> None:
    ok = _cells([0.90, 0.92, 0.91], [0.84, 0.85, 0.86])
    unb = _cells([0.80, 0.82, 0.81], [0.91, 0.92, 0.93], s_inf=[0, 1, 2])
    res = [_result(e.SETS[0], ok), _result(AURN, unb, ["x"])]
    v = e.verdicts(res)
    assert v[0] == "- AQS 2024 whole state held out: on the IGNNK predictor GapCal at the nominal level, Split CP not at the nominal level."
    assert v[1].startswith("- AURN 2024 whole region held out: on the IGNNK predictor GapCal not at the nominal level, Split CP not at the nominal level (share of unbounded intervals above 5%")
    tex = e.render_tex(res, ["% head"])
    assert tex[0] == "% head" and tex[1] == r"\begin{tabular}{@{}l*{2}{ll}@{}}"
    assert r"\multicolumn{2}{c}{AQS 2024 (46)}" in tex[3] and r"\multicolumn{2}{c}{AURN 2024 (3/12)}" in tex[3]
    gl = next(x for x in tex if x.startswith(r"\GapCal{}"))
    sl = next(x for x in tex if x.startswith("Split CP &"))
    assert gl.split(" & ")[1].startswith(r"\textbf{91.0} [") and gl.split(" & ")[2] == "1.00"
    assert sl.split(" & ")[2] == "1.20 [1.20, 1.20]" and not sl.split(" & ")[1].startswith(r"\textbf")
    assert sl.split(" & ")[3].startswith("92.0 [") and sl.split(" & ")[4].startswith("--")
    assert gl.split(" & ")[3].startswith("81.0 [")


# ----------------------------------------------------------------------------- 4. cells_admin


def _cells_admin() -> pd.DataFrame:
    rows = []
    for sp in e.SETS:
        for base in e.CMP_BASES:
            for key, nom in (("scp_b", False), ("loo_t_sc", True), ("gapcal", True)):
                rows.append({"block": sp.block.key, "base": base, "row": key, "method": key, "n_deploy": 46,
                             "cov_mean": 0.9 if nom else 0.8, "cov_lo": 0.89, "cov_hi": 0.91, "nominal": nom,
                             "judged": True, "below85": 0.1, "width_mean": 5.0, "is_mean": 7.0, "ratio_gm": 1.1,
                             "ratio_lo": 1.0, "ratio_hi": 1.2, "ratio_n": 46, "inf_share": 0.0})
    return pd.DataFrame(rows)


def test_admin_rows_and_long_table() -> None:
    ca = _cells_admin()
    admin = {sp.year: e.admin_rows(ca, sp) for sp in e.SETS}
    assert admin[AURN.year][("lr", "scp")]["method"] == "scp_b"
    res = [_result(sp, _cells([0.90, 0.92, 0.91], [0.84, 0.85, 0.86])) for sp in e.SETS]
    lt = e.long_table(res, admin, 50)
    assert list(lt.columns) == e.CSV_COLUMNS and len(lt) == 2 * 3 * 3
    k = lt[(lt["set"] == AURN.year) & (lt["base"] == "krg") & (lt["row"] == "scp")].iloc[0]
    assert k["cov_mean"] == 0.8 and k["reached"] == 0.0 and k["source"].endswith("cells_admin.csv")
    i = lt[(lt["set"] == AURN.year) & (lt["base"] == "ignnk") & (lt["row"] == "gapcal")].iloc[0]
    assert i["reached"] == 1.0 and i["variant"] == GC and i["boot_b"] == 50
    md = e.render_md(res, admin, "cmd", "now", Path("r"), 50)
    assert md[0].startswith("# E22") and any("## Table 2" in x for x in md)


# ----------------------------------------------------------------------------- 5. run


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int = 3) -> tuple[Path, Path]:
    runs = tmp_path / "runs"
    sets = tuple(_small(sp, n) for sp in e.SETS)
    monkeypatch.setattr(e, "SETS", sets)
    monkeypatch.setattr(e.mj, "cell_range", lambda year, root=None: (1000, 1000 + n))
    for sp in sets:
        for d in range(1000, 1000 + n):
            bd = runs / sp.year / f"{sp.block.dataset}_cluster_{d}_{d + 1}"
            bd.mkdir(parents=True)
            _targets([d], {GC: [0.9 + 0.01 * (d % 2)]}, dataset=sp.block.dataset).to_csv(bd / "targets.csv",
                                                                                         index=False)
            pd.DataFrame([{"dataset": sp.block.dataset, "scheme": "cluster", "deploy": d, "base": "ignnk",
                           "n_unobserved": 2, "epochs_max": EPOCHS, "fold_by": "mask"}]).to_csv(bd / "deploy.csv",
                                                                                                index=False)
            pd.DataFrame(columns=["dataset", "scheme", "deploy", "error"]).to_csv(bd / "failures.csv", index=False)
    ca = tmp_path / "cells_admin.csv"
    _cells_admin().to_csv(ca, index=False)
    return runs, ca


def _args(runs: Path, out: Path, tables: Path, ca: Path, allow: bool = False) -> argparse.Namespace:
    return argparse.Namespace(runs_root=runs, out_dir=out, tables_dir=tables, cells_admin=ca, splits_root=Path("."),
                              boot_b=50, allow_incomplete=allow, argv=["--test"])


def test_run_complete_and_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs, ca = _setup(tmp_path, monkeypatch)
    out, tab = tmp_path / "out", tmp_path / "tab"
    assert e.run(_args(runs, out, tab, ca), _no_graph, EPOCHS) == 0
    md = (out / "E22_ignnk_conf.md").read_text()
    assert md.startswith("# E22") and "INCOMPLETE" not in md.splitlines()[0]
    assert (out / "E22_ignnk_conf.csv").exists() and "INCOMPLETE" not in (tab / e.TEX_NAME).read_text()
    # remove one block: incomplete
    blk = runs / e.SETS[1].year / f"{e.SETS[1].block.dataset}_cluster_1002_1003"
    for f in blk.iterdir():
        f.unlink()
    blk.rmdir()
    out2, tab2 = tmp_path / "out2", tmp_path / "tab2"
    assert e.run(_args(runs, out2, tab2, ca), _no_graph, EPOCHS) == 1
    assert not out2.exists() and not tab2.exists()
    assert e.run(_args(runs, out2, tab2, ca, allow=True), _no_graph, EPOCHS) == 0
    assert (out2 / "E22_ignnk_conf.md").read_text().startswith("# INCOMPLETE · E22")
    tex = (tab2 / e.TEX_NAME).read_text()
    assert "% INCOMPLETE" in tex and "AURN 2024 (2/3)" in tex
    guarded = e.ROOT / "evidence" / "_e22_report_test_never_written"
    assert e.run(_args(runs, guarded, tmp_path / "tab3", ca, allow=True), _no_graph, EPOCHS) == 2
    assert not guarded.exists() and not (tmp_path / "tab3").exists()
