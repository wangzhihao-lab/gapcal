"""Tests of code/e17_deep_report.py on hand-made output directories.

1. Constants: 14 variants and base ignnk read from code/e17_deep.py; the expected set of make_jobs_e17_deep is 93
   blocks and 180 deployments (frozen 100, admin 40, fam 40).
2. Completeness: each way of falling short is listed (missing block, missing deployment, missing variant, row count
   or distinct sensors different from n_unobserved, failures row, missing failures.csv, other base, wrong fold_by,
   extra deployment, extra block directory, deployment in a block of another name, deployment in two blocks); a
   complete input gives no problem.
3. Cells: seven cells in display order; the ratio column is to the cell's own gam_t_global_f01 (fam to fam's).
4. Cross-pool: the premise holds when loo_global_sc is identical in admin and fam and fails otherwise; rows and the
   ratio to fam's gam_t_global_f01.
5. main: incomplete -> exit 1, no table; --allow-incomplete -> first line INCOMPLETE
   and tables; --allow-incomplete under
   evidence/ -> exit 2, nothing written; complete -> exit 0, the cross-pool table, the .csv and _deploys.csv, and
   "No comparable outputs" without runs/e13_deep; with a premise failure the cross-pool table is not written.
6. Cross-platform: mean difference and largest per-deployment difference in percentage points.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_deep_report.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e17_deep_report as rep

FOLD = {"frozen": "sensor", "admin": "sensor", "fam": "mask"}


def _targets(ds: str, scheme: str, deploys: list[int], n_t: int = 2, cov: dict[str, list[float]] | None = None,
             is_: dict[str, list[float]] | None = None, variants: tuple[str, ...] = rep.VARIANTS) -> pd.DataFrame:
    """n_t targets per deployment and variant; n_pairs 100, width 10; cov and is per deployment (default 0.9, 5)."""
    rows = []
    for var in variants:
        for j, d in enumerate(deploys):
            c = (cov or {}).get(var, [0.9] * len(deploys))[j]
            s = (is_ or {}).get(var, [5.0] * len(deploys))[j]
            for sensor in range(n_t):
                rows.append({"dataset": ds, "scheme": scheme, "deploy": d, "sensor": sensor, "base": "ignnk",
                             "variant": var, "cov": c, "width": 10.0, "is": s, "n_pairs": 100, "q0": 4.0,
                             "kappa": 1.0, "mu": np.nan, "log_d1": 0.1, "n_dom": 20, "flag": False, "m": np.nan})
    return pd.DataFrame(rows)


def _block(d: Path, t: pd.DataFrame, split: str, n_unobserved: int = 2, failures: str = "",
           fold_by: str | None = None, base: str = "ignnk") -> None:
    d.mkdir(parents=True)
    t.to_csv(d / "targets.csv", index=False)
    dep = t[["dataset", "scheme", "deploy"]].drop_duplicates().assign(
        base=base, n_unobserved=n_unobserved, fold_by=fold_by or FOLD[split])
    dep.to_csv(d / "deploy.csv", index=False)
    (d / "failures.csv").write_text("dataset,scheme,deploy,error\n" + failures)


def _complete_tree(root: Path, admin_scp: list[float] | None = None) -> list[rep.Expected]:
    """A small complete set: frozen aqi36 cluster 30-31, admin and fam aqi437 cluster 1000-1002; returns expected."""
    _block(root / "frozen" / "aqi36_cluster_30_32", _targets("aqi36", "cluster", [30, 31]), "frozen")
    scp = {"loo_global_sc": [0.80, 0.84]}
    _block(root / "admin" / "aqi437_cluster_1000_1002",
           _targets("aqi437", "cluster", [1000, 1001], cov={"loo_global_sc": admin_scp or [0.80, 0.84]}), "admin")
    _block(root / "fam" / "aqi437_cluster_1000_1002", _targets("aqi437", "cluster", [1000, 1001], cov=scp), "fam")
    return [rep.Expected("frozen", "aqi36", "cluster", 30, 32, "aqi36_cluster_30_32"),
            rep.Expected("admin", "aqi437", "cluster", 1000, 1002, "aqi437_cluster_1000_1002"),
            rep.Expected("fam", "aqi437", "cluster", 1000, 1002, "aqi437_cluster_1000_1002")]


def _load(root: Path) -> tuple[rep.Loaded, dict[str, list[Path]]]:
    return rep.load_all({s: [root / s] for s in rep.SPLITS})


def test_constants_and_expected_set() -> None:
    assert rep.BASE == "ignnk" and len(rep.VARIANTS) == 14 and rep.MSTAR in rep.VARIANTS
    assert len(rep.E13_SHARED) == 6 and set(rep.E13_SHARED) <= set(rep.VARIANTS)
    exp = rep.expected_from_jobs()
    assert len(exp) == 93 and sum(e.end - e.start for e in exp) == 180
    per = {s: sum(e.end - e.start for e in exp if e.split == s) for s in rep.SPLITS}
    assert per == {"frozen": 100, "admin": 40, "fam": 40}
    assert rep.fold_expected("fam") == "mask" and rep.fold_expected("admin") == "sensor"


def test_complete_input_has_no_problem(tmp_path: Path) -> None:
    exp = _complete_tree(tmp_path)
    ld, dirs = _load(tmp_path)
    assert rep.completeness(ld, exp, dirs) == []


def test_completeness_lists_every_gap(tmp_path: Path) -> None:
    f = tmp_path / "frozen"
    # missing variant g on #30; #31 absent from its block
    _block(f / "aqi36_random_30_32", _targets("aqi36", "random", [30],
                                              variants=tuple(v for v in rep.VARIANTS if v != "g")), "frozen")
    # row count right but one sensor twice
    t = _targets("aqi36", "isolated", [30])
    t.loc[t["sensor"] == 1, "sensor"] = 0
    _block(f / "aqi36_isolated_30_31", t, "frozen")
    # rows != n_unobserved, a failures row, other base in deploy.csv
    _block(f / "aqi36_cluster_30_31", _targets("aqi36", "cluster", [30]), "frozen", n_unobserved=3,
           failures="aqi36,cluster,30,boom\n", base="krg")
    # extra deployment and an extra block directory
    _block(f / "aqi36_cluster_99_100", _targets("aqi36", "cluster", [99]), "frozen")
    # fam written with sensor folds; block named differently from make_jobs
    _block(tmp_path / "fam" / "aqi437_cluster_1000_1002", _targets("aqi437", "cluster", [1000]), "fam",
           fold_by="sensor")
    _block(tmp_path / "fam" / "aqi437_cluster_x", _targets("aqi437", "cluster", [1001]), "fam")
    # admin: no failures.csv; the same deployment in two blocks
    _block(tmp_path / "admin" / "aqi437_cluster_1000_1001", _targets("aqi437", "cluster", [1000]), "admin")
    (tmp_path / "admin" / "aqi437_cluster_1000_1001" / "failures.csv").unlink()
    _block(tmp_path / "admin" / "aqi437_cluster_1000_1001b", _targets("aqi437", "cluster", [1000]), "admin")
    exp = [rep.Expected("frozen", "aqi36", "random", 30, 32, "aqi36_random_30_32"),
           rep.Expected("frozen", "aqi36", "isolated", 30, 31, "aqi36_isolated_30_31"),
           rep.Expected("frozen", "aqi36", "cluster", 30, 31, "aqi36_cluster_30_31"),
           rep.Expected("frozen", "aqi437", "cluster", 30, 31, "aqi437_cluster_30_31"),
           rep.Expected("fam", "aqi437", "cluster", 1000, 1002, "aqi437_cluster_1000_1002"),
           rep.Expected("admin", "aqi437", "cluster", 1000, 1001, "aqi437_cluster_1000_1001")]
    ld, dirs = _load(tmp_path)
    probs = rep.completeness(ld, exp, dirs)
    text = "\n".join(probs)

    def has(s: str) -> bool:
        return any(s in p for p in probs)

    assert has("block frozen/aqi36_random_30_32 missing deployment 31")
    assert has("aqi36 random #30: variant g missing")
    assert has("aqi36 isolated #30: variant loo_global_sc has 2 row(s) (1 target(s)), n_unobserved = 2")
    assert has("aqi36 cluster #30: variant gam_t_global_f01 has 2 row(s) (2 target(s)), n_unobserved = 3")
    assert has("failures.csv: frozen aqi36 cluster #30: boom")
    assert has("deploy.csv has bases ['krg']")
    assert any(p.startswith("missing block frozen/aqi437_cluster_30_31") for p in probs)
    assert has("extra deployment frozen aqi36 cluster #99")
    assert has("extra block directory frozen/aqi36_cluster_99_100")
    assert has("fam aqi437 cluster #1000: fold_by of deploy.csv = sensor, should be mask")
    assert has("fam aqi437 cluster #1001 in block aqi437_cluster_x, should be in aqi437_cluster_1000_1002")
    assert has("missing failures.csv")
    assert has("in both")
    assert "admin aqi437 cluster #1000: fold_by of deploy.csv" not in text


def test_cells_and_ratio_to_own_mstar(tmp_path: Path) -> None:
    root = tmp_path
    _complete_tree(root)
    # rewrite fam with M* IS 2 and gam_nt_global IS 4: fam ratio 2; admin keeps 5 / 5 = 1
    for p in (root / "fam").iterdir():
        for f in p.iterdir():
            f.unlink()
        p.rmdir()
    _block(root / "fam" / "aqi437_cluster_1000_1002",
           _targets("aqi437", "cluster", [1000, 1001], cov={"loo_global_sc": [0.80, 0.86]},
                    is_={rep.MSTAR: [2.0, 2.0], "gam_nt_global": [4.0, 4.0]}), "fam")
    ld, _ = _load(root)
    tab = rep.cell_table(rep.per_deploy(ld.targets))
    assert list(dict.fromkeys(tab["cell"])) == ["AQI-36 · cluster", "AQI-437 · leave-one-city-out · geometric pool",
                                                "AQI-437 · leave-one-city-out · administrative pool"]
    row = tab[(tab["split"] == "fam") & (tab["variant"] == "gam_nt_global")].iloc[0]
    assert row["is_ratio"] == pytest.approx(2.0) and row["is_ratio_n"] == 2
    row = tab[(tab["split"] == "admin") & (tab["variant"] == "gam_nt_global")].iloc[0]
    assert row["is_ratio"] == pytest.approx(1.0)
    assert tab[tab["variant"] == rep.MSTAR]["is_ratio"].eq(1.0).all()
    scp = tab[(tab["split"] == "fam") & (tab["variant"] == "loo_global_sc")].iloc[0]
    assert scp["cov"] == pytest.approx(0.83) and scp["low_share"] == pytest.approx(0.5)
    assert scp["nominal"] is not None and not scp["nominal"]


def test_seven_cell_order() -> None:
    cells = [("fam", "aqi437", "cluster"), ("admin", "aqi437", "cluster"), ("frozen", "aqi437", "random"),
             ("frozen", "aqi437", "cluster"), ("frozen", "aqi36", "random"), ("frozen", "aqi36", "isolated"),
             ("frozen", "aqi36", "cluster")]
    pdm = pd.DataFrame([{"split": c[0], "dataset": c[1], "scheme": c[2]} for c in cells])
    names = [rep.cell_name(c) for c in rep._cells(pdm)]
    assert names == ["AQI-36 · cluster", "AQI-36 · isolated", "AQI-36 · random", "AQI-437 · cluster", "AQI-437 · random",
                     "AQI-437 · leave-one-city-out · geometric pool", "AQI-437 · leave-one-city-out · administrative pool"]


def test_pool_premise_and_cross_pool(tmp_path: Path) -> None:
    _complete_tree(tmp_path)
    ld, _ = _load(tmp_path)
    pdm = rep.per_deploy(ld.targets)
    assert rep.pool_premise(pdm) == []
    cp = rep.cross_pool(pdm)
    assert list(cp["label"]) == [c[0] for c in rep.CROSS_POOL]
    assert list(zip(cp["split"], cp["source_variant"], strict=True)) == [(c[1], c[2]) for c in rep.CROSS_POOL]
    ref = cp[cp["label"] == rep.CROSS_REF].iloc[0]
    assert ref["is_ratio"] == 1.0 and ref["n"] == 2
    scp = cp.iloc[0]
    assert scp["cov"] == pytest.approx(0.82) and scp["is_ratio"] == pytest.approx(1.0) and scp["is_ratio_n"] == 2
    bad = pdm.copy()
    m = (bad["split"] == "fam") & (bad["variant"] == "loo_global_sc") & (bad["deploy"] == 1001)
    bad.loc[m, "width"] = 10.0 + 1e-12
    probs = rep.pool_premise(bad)
    assert len(probs) == 1 and probs[0].startswith("#1001 width")
    assert rep.pool_premise(bad[~((bad["split"] == "fam") & (bad["deploy"] == 1001))]) == ["#1001 only on the admin side"]
    assert rep.pool_premise(bad[bad["split"] != "fam"])[0].endswith("no deployments on the fam side")


def test_main_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _complete_tree(tmp_path / "runs")
    out = tmp_path / "out" / "r.md"
    argv = ["report", "--root", str(tmp_path / "runs"), "--e13-root", str(tmp_path / "none"), "--out", str(out)]
    assert rep.main(argv) == 1  # against the real expected set almost everything is missing
    text = out.read_text()
    assert "no table produced" in text and "missing block" in text and "## Table 1" not in text
    assert not out.with_suffix(".csv").exists()
    assert rep.main([*argv, "--allow-incomplete"]) == 0
    text = out.read_text()
    assert text.splitlines()[0].startswith("# INCOMPLETE") and "## Table 1" in text
    assert out.with_suffix(".csv").exists() and Path(f"{out.with_suffix('')}_deploys.csv").exists()
    monkeypatch.setattr(rep, "ROOT", tmp_path)
    ev = tmp_path / "evidence" / "r.md"
    argv_ev = [*argv[:-1], str(ev), "--allow-incomplete"]
    assert rep.main(argv_ev) == 2
    assert not (tmp_path / "evidence").exists()


def test_main_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exp = _complete_tree(tmp_path / "runs")
    monkeypatch.setattr(rep, "expected_from_jobs", lambda: exp)
    out = tmp_path / "out" / "r.md"
    argv = ["report", "--root", str(tmp_path / "runs"), "--e13-root", str(tmp_path / "none"), "--out", str(out)]
    assert rep.main(argv) == 0
    text = out.read_text()
    assert not text.startswith("# INCOMPLETE") and "## Completeness: complete" in text
    assert "Check result: 2 deployments bitwise identical" in text and "| M* (administrative pool gam_t_global_f01) |" in text
    assert "No comparable outputs" in text and "completes the set and is not a confirmation" in text
    tab = pd.read_csv(out.with_suffix(".csv"))
    assert len(tab) == 3 * len(rep.VARIANTS)
    dep = pd.read_csv(Path(f"{out.with_suffix('')}_deploys.csv"))
    assert len(dep) == 6 * len(rep.VARIANTS) and set(dep["n"]) == {2}
    assert {"split", "deploy", "variant", "cov", "width", "is", "n"} <= set(dep.columns)
    # --admin override and a premise failure: no cross-pool table
    _complete_tree(tmp_path / "runs2", admin_scp=[0.80, 0.85])
    assert rep.main([*argv, "--admin", str(tmp_path / "runs2" / "admin")]) == 0
    text = out.read_text()
    assert "premise fails, no table produced" in text and "#1001 cov" in text and "| M* (administrative pool" not in text


def test_cross_platform() -> None:
    def rows(split: str, covs: list[float]) -> list[dict[str, object]]:
        return [{"split": split, "dataset": "aqi437", "scheme": "cluster", "deploy": 1000 + i, "variant": "g",
                 "cov": c} for i, c in enumerate(covs)]

    new = pd.DataFrame(rows("admin", [0.90, 0.80, 0.70]))
    old = pd.DataFrame(rows("admin", [0.91, 0.78]))
    xp = rep.cross_platform(new, old)
    assert len(xp) == 1
    r = xp.iloc[0]
    assert (r["n_new"], r["n_old"], r["n_common"]) == (3, 2, 2)
    assert r["diff_pp"] == pytest.approx(100 * (0.80 - 0.845))
    assert r["max_abs_pp"] == pytest.approx(2.0)
    assert math.isnan(rep.cross_platform(new, old.iloc[0:0]).iloc[0]["max_abs_pp"])
