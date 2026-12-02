"""Tests of code/e13_deep_report.py on hand-made numbers.

1. Nominal and the coverage table: one target per deployment with n_pairs 100, so the deployment coverage is the
   target's cov. gam_nt_global covs (0.90, 0.91, 0.89): mean 0.90, nominal. loo_global_sc covs (0.87, 0.88, 0.86):
   mean 0.87, not nominal, every deployment >= 0.85 -> low share 0; with 0.80 instead of 0.86 the low share is 1/3.
2. Paired interval-score ratio: loo_global_sc IS (2, 8) against gam_nt_global (1, 2): ratios (2, 4), geometric mean
   sqrt(8); the CI is exp(mean log +- t_{0.975,1} sd(log) / sqrt(2)) with sd(log) = (ln 4 - ln 2) / sqrt(2).
3. C1-C3: boundaries are inclusive (mean 86.0% passes "<= 86%", 88.5% passes ">= 88.5%"); a nominal second half needs
   >= 2 deployments; C3 with Delta increasing and coverage decreasing (rho = -1) holds, with coverage increasing
   (rho = +1) it does not; the seen deployment AQI-437 cluster #30 gives the "without" numbers.
4. Completeness: a missing block, a missing variant and a target-count mismatch are listed; main exits 1 without
   --allow-incomplete (report without tables) and 0 with it.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e13_deep_report.py -q
"""

from __future__ import annotations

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

import e13_deep_report as rep


def _targets(split: str, ds: str, scheme: str, covs: dict[str, list[float]], start: int = 30,
             is_: dict[str, list[float]] | None = None) -> pd.DataFrame:
    """One target (sensor 7) per deployment and variant; n_pairs 100, width 10."""
    rows = []
    for var, cs in covs.items():
        for j, c in enumerate(cs):
            rows.append({"dataset": ds, "scheme": scheme, "deploy": start + j, "sensor": 7, "base": "ignnk",
                         "variant": var, "cov": c, "width": 10.0, "is": (is_ or {}).get(var, [5.0] * len(cs))[j],
                         "n_pairs": 100, "q0": 4.0, "kappa": 1.0, "mu": np.nan, "log_d1": 0.1, "n_dom": 20,
                         "flag": False, "m": np.nan, "split": split})
    return pd.DataFrame(rows)


def _pdm(*frames: pd.DataFrame) -> pd.DataFrame:
    return rep.per_deploy(pd.concat(frames, ignore_index=True))


def _row(tab: pd.DataFrame, var: str) -> pd.Series:
    return tab[tab["variant"] == var].iloc[0]


def test_cell_table_nominal_and_low_share() -> None:
    t = _targets("frozen", "aqi36", "cluster", {"loo_global_sc": [0.87, 0.88, 0.80],
                                                 "gam_nt_global": [0.90, 0.91, 0.89]})
    tab = rep.cell_table(_pdm(t))
    ref, scp = _row(tab, "gam_nt_global"), _row(tab, "loo_global_sc")
    assert ref["n"] == 3 and ref["cov"] == pytest.approx(0.90) and bool(ref["nominal"])
    assert scp["nominal"] is not None and not scp["nominal"] and scp["low_share"] == pytest.approx(1 / 3)
    assert scp["cov"] == pytest.approx((0.87 + 0.88 + 0.80) / 3)
    assert ref["is_ratio"] == 1.0


def test_geometric_ratio() -> None:
    t = _targets("frozen", "aqi36", "cluster", {"loo_global_sc": [0.9, 0.9], "gam_nt_global": [0.9, 0.9]},
                 is_={"loo_global_sc": [2.0, 8.0], "gam_nt_global": [1.0, 2.0]})
    pdm = _pdm(t)
    iv, dropped = rep.geo_ratio(pdm, "loo_global_sc", "gam_nt_global")
    logs = np.log([2.0, 4.0])
    half = stats.t.ppf(0.975, 1) * logs.std(ddof=1) / math.sqrt(2)
    assert dropped == 0 and iv.n == 2
    assert iv.mean == pytest.approx(math.sqrt(8.0))
    assert iv.lo == pytest.approx(math.exp(logs.mean() - half))
    assert iv.hi == pytest.approx(math.exp(logs.mean() + half))


def test_geometric_ratio_drops_nonpositive() -> None:
    t = _targets("frozen", "aqi36", "cluster", {"loo_global_sc": [0.9, 0.9, 0.9], "gam_nt_global": [0.9] * 3},
                 is_={"loo_global_sc": [2.0, 0.0, 3.0], "gam_nt_global": [1.0, 1.0, 1.0]})
    iv, dropped = rep.geo_ratio(_pdm(t), "loo_global_sc", "gam_nt_global")
    assert dropped == 1 and iv.n == 2 and iv.mean == pytest.approx(math.sqrt(6.0))


def _by(cl: list[rep.Claim], claim: str, cell: str, part: str = "") -> rep.Claim:
    return next(c for c in cl if c.claim == claim and c.cell == cell and c.part.startswith(part))


def test_claims_c1_c2_boundaries() -> None:
    frames = [
        # AQI-437 cluster: SCP mean exactly 0.86 (passes), REF nominal; deployment 30 is a seen one
        _targets("frozen", "aqi437", "cluster", {"loo_global_sc": [0.80, 0.92, 0.86],
                                                  "gam_nt_global": [0.90, 0.90, 0.90]}),
        # leave-one-city-out: SCP 0.87 (fails <= 86%), REF 0.88 mean (not nominal)
        _targets("admin", "aqi437", "cluster", {"loo_global_sc": [0.87, 0.87], "gam_nt_global": [0.88, 0.88]},
                 start=1000),
        # AQI-36 isolated: a single deployment -> second half too few deployments
        _targets("frozen", "aqi36", "isolated", {"loo_global_sc": [0.85], "gam_nt_global": [0.95]}),
        # AQI-437 random: SCP exactly 0.885 passes, REF 0.884 fails
        _targets("frozen", "aqi437", "random", {"loo_global_sc": [0.885, 0.885],
                                                 "gam_nt_global": [0.884, 0.884]}),
    ]
    cl = rep.claims(_pdm(*frames), None)
    c = _by(cl, "C1", "AQI-437 · cluster", "first half")
    assert c.holds is True
    assert c.actual_unseen is not None and c.holds_unseen is False  # without #30: (0.92 + 0.86) / 2 = 0.89 > 0.86
    assert "89.0%" in c.actual_unseen
    assert _by(cl, "C1", "AQI-437 · cluster", "second half").holds is True
    assert _by(cl, "C1", "AQI-437 · leave-one-city-out", "first half").holds is False
    assert _by(cl, "C1", "AQI-437 · leave-one-city-out", "second half").holds is False
    assert _by(cl, "C1", "AQI-437 · leave-one-city-out", "first half").actual_unseen is None
    assert _by(cl, "C1", "AQI-36 · isolated", "first half").holds is True
    assert _by(cl, "C1", "AQI-36 · isolated", "second half").holds is None
    assert _by(cl, "C1", "AQI-36 · cluster", "first half").holds is None  # no rows
    assert _by(cl, "C2", "AQI-437 · random", "`loo_global_sc`").holds is True
    assert _by(cl, "C2", "AQI-437 · random", "`gam_nt_global`").holds is False
    assert next(c for c in cl if c.claim == "C3").actual.startswith("not computed")


def test_claims_c3_sign() -> None:
    covs = [0.70, 0.75, 0.80, 0.85]
    frames = [_targets("frozen", "aqi437", "cluster", {"loo_global_sc": covs, "gam_nt_global": [0.9] * 4}),
              _targets("admin", "aqi437", "cluster", {"loo_global_sc": covs, "gam_nt_global": [0.9] * 4},
                       start=1000)]
    pdm = _pdm(*frames)
    cov = pdm[pdm["variant"] == "loo_global_sc"][[*rep.DKEY, "cov"]]
    dl = cov.copy()
    dl["delta_loo"] = -dl["cov"]  # larger Delta, lower coverage
    cl = rep.claims(pdm, dl)
    pooled = _by(cl, "C3", "AQI-437 cluster + leave-one-city-out")
    assert pooled.holds is True and "-1.000" in pooled.actual
    assert pooled.actual_unseen is not None  # #30 of cluster is a seen deployment
    dl["delta_loo"] = dl["cov"]
    cl = rep.claims(pdm, dl)
    assert _by(cl, "C3", "AQI-437 leave-one-city-out").holds is False
    dl2 = dl[dl["split"] == "admin"].head(2)
    assert _by(rep.claims(pdm, dl2), "C3", "AQI-437 leave-one-city-out").holds is None


def _write_block(d: Path, t: pd.DataFrame, n_unobserved: int) -> None:
    d.mkdir(parents=True)
    t.drop(columns="split").to_csv(d / "targets.csv", index=False)
    dep = t[["dataset", "scheme", "deploy"]].drop_duplicates().assign(base="ignnk", n_unobserved=n_unobserved)
    dep.to_csv(d / "deploy.csv", index=False)
    (d / "failures.csv").write_text("dataset,scheme,deploy,error\n")


def test_completeness_and_exit(tmp_path: Path) -> None:
    six = {v: [0.9] for v in rep.VARIANTS}
    t_ok = _targets("frozen", "aqi36", "random", six, start=30)
    _write_block(tmp_path / "frozen" / "aqi36_random_30_31", t_ok, 1)
    five = {v: [0.9] for v in rep.VARIANTS if v != "g"}
    _write_block(tmp_path / "frozen" / "aqi36_random_31_32", _targets("frozen", "aqi36", "random", five, start=31), 1)
    _write_block(tmp_path / "admin" / "aqi437_cluster_1000_1001",
                 _targets("admin", "aqi437", "cluster", six, start=1000), 2)
    exp = [rep.Expected("frozen", "aqi36", "random", 30, 32, "aqi36_random_30_32"),
           rep.Expected("frozen", "aqi36", "cluster", 30, 31, "aqi36_cluster_30_31"),
           rep.Expected("admin", "aqi437", "cluster", 1000, 1001, "aqi437_cluster_1000_1001")]
    fr, ad = rep.load_runs([tmp_path / "frozen"], "frozen"), rep.load_runs([tmp_path / "admin"], "admin")
    ld = rep.Loaded(pd.concat([fr.targets, ad.targets]), pd.concat([fr.deploy, ad.deploy]),
                    pd.concat([fr.failures, ad.failures]), {**fr.chunk_of, **ad.chunk_of})
    probs = rep.completeness(ld, exp)
    assert any(p.startswith("missing block frozen/aqi36_cluster_30_31") for p in probs)
    assert any("#31: variant g missing" in p for p in probs)
    assert any("#1000: variant loo_global_sc has 1 row(s), n_unobserved = 2" in p for p in probs)
    assert not any("aqi36_random_30_32" in p for p in probs)
    # the whole command against the real expected set: everything else is missing
    out = tmp_path / "out" / "r.md"
    argv = ["report", "--frozen", str(tmp_path / "frozen"), "--admin", str(tmp_path / "admin"), "--out", str(out),
            "--skip-delta"]
    assert rep.main(argv) == 1
    text = out.read_text()
    assert "no table produced" in text and "missing block" in text and "## Table" not in text
    assert not out.with_suffix(".csv").exists()
    assert rep.main([*argv, "--allow-incomplete"]) == 0
    text = out.read_text()
    assert "**INCOMPLETE**" in text and "## Table" in text
    tab = pd.read_csv(out.with_suffix(".csv"))
    assert set(tab["variant"]) == set(rep.VARIANTS)


def test_complete_input_has_no_problem(tmp_path: Path) -> None:
    six = {v: [0.9, 0.91] for v in rep.VARIANTS}
    _write_block(tmp_path / "f" / "b", _targets("frozen", "aqi36", "random", six, start=30), 1)
    ld = rep.load_runs([tmp_path / "f"], "frozen")
    assert rep.completeness(ld, [rep.Expected("frozen", "aqi36", "random", 30, 32, "b")]) == []


def test_duplicate_deployment_is_a_problem(tmp_path: Path) -> None:
    six = {v: [0.9] for v in rep.VARIANTS}
    for name in ("a", "b"):
        _write_block(tmp_path / "f" / name, _targets("frozen", "aqi36", "random", six, start=30), 1)
    ld = rep.load_runs([tmp_path / "f"], "frozen")
    assert any("in both" in p for p in ld.problems)
    assert len(ld.deploy) == 1 and len(ld.targets) == len(rep.VARIANTS)
