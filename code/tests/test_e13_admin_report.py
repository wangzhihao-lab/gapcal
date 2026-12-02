"""Tests of code/e13_admin_report.py on hand-made numbers.

1. Geometric mean: ratios (1, 4) -> exp(mean(0, ln 4)) = 2; the t interval of the logs is symmetric around ln 2, so
   lo * hi = 4; 0, -1, inf and NaN are dropped (n = 2).
2. Nominal (e11_dev._nominal: mean >= 89% and t 95% CI upper >= 90%): gam_nt_global (0.90, 0.91, 0.89), mean 0.90
   -> yes; loo_global_sc (0.80, 0.82, 0.81) -> no; a method on one deployment -> too few deployments.
3. Paired interval-score ratio method / gam_nt_global: gam is (10, 10, 10), loo_global_sc is (12, 15, 20): ratios
   (1.2, 1.5, 2.0), geometric mean 3.6 ** (1/3); a cheap opponent with is (20, 21, 19) on deployments whose
   gam is 10: ratios (2, 2.1, 1.9), all logs near ln 2 with a small spread -> significantly larger.
4. Target sets that differ on (aurn_pm25, 1002): the opponent's pairing drops it (ratio_n 2, ratio_excluded 1);
   our variant keeps all 3.
5. drop_dryrun keeps (aqi437, 1001) and (aqs_pm25, 1000), drops (aqi437, 1000), (aurn_pm25, 1000), (aurn_pm25, 1001).
6. End to end on a one-network toy (NETWORKS patched to AURN with 1 expected deployment): complete -> exit 0 and
   the csv files are written; a cheap opponent missing -> exit 1, only the list of what is missing is written; with
   --allow-incomplete -> exit 0 and the report says it is incomplete; a missing deployment of a group -> exit 1.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e13_admin_report.py -q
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

import e11_vs_opponents as vo
import e13_admin_report as ear
import uk_e7_heavy as hv
from make_jobs import heavy_method_set


def _row(net: str, dep: int, source: str, method: str, cov: float, isc: float, base: str = "krg") -> dict:
    return {"dataset": net, "scheme": "cluster", "base": base, "source": source, "method": method, "score": "abs",
            "predictor": base, "deploy": dep, "cov": cov, "loc_all": 0.5, "width": 1.0, "inf_pairs": 0.0, "is": isc,
            "is_mean": float("nan"), "n_pairs": 100.0, "n_times": float("nan")}


def _frame() -> pd.DataFrame:
    rows = []
    for d, c, i in zip((1000, 1001, 1002), (0.90, 0.91, 0.89), (10.0, 10.0, 10.0), strict=True):
        rows.append(_row("aurn_pm25", d, "e11", "gam_nt_global", c, i))
    for d, c, i in zip((1000, 1001, 1002), (0.80, 0.82, 0.81), (12.0, 15.0, 20.0), strict=True):
        rows.append(_row("aurn_pm25", d, "e11", "loo_global_sc", c, i))
    for d, i in zip((1000, 1001, 1002), (20.0, 21.0, 19.0), strict=True):
        rows.append(_row("aurn_pm25", d, "e7", "scp_b", 0.85, i))
    rows.append(_row("aurn_pm25", 1000, "e11", "t_gbm", 0.95, 9.0))
    return pd.DataFrame(rows)[vo.COLUMNS]


def test_geo_interval() -> None:
    iv = ear.geo_interval([1.0, 4.0, 0.0, -1.0, math.inf, float("nan")])
    assert iv.n == 2
    assert iv.mean == pytest.approx(2.0)
    assert iv.lo * iv.hi == pytest.approx(4.0)
    assert ear.geo_interval([3.0]).n == 1 and math.isnan(ear.geo_interval([3.0]).lo)
    assert ear.geo_interval([]).n == 0


def test_nominal_and_ratio() -> None:
    s = ear.summarize(_frame(), "all")
    g = s.set_index("method")
    assert g.loc["gam_nt_global", "nominal"] == "yes"
    assert g.loc["gam_nt_global", "cov_mean"] == pytest.approx(0.90)
    assert g.loc["loo_global_sc", "nominal"] == "no"
    assert g.loc["t_gbm", "nominal"] == "too few deployments"
    assert g.loc["loo_global_sc", "ratio_gm"] == pytest.approx(3.6 ** (1 / 3))
    assert g.loc["loo_global_sc", "ratio_n"] == 3
    assert g.loc["scp_b", "ratio_gm"] == pytest.approx((2.0 * 2.1 * 1.9) ** (1 / 3))
    assert g.loc["scp_b", "ratio_verdict"] == "significantly larger"
    assert g.loc["gam_nt_global", "ratio_gm"] == pytest.approx(1.0)


def test_nominal_boundary() -> None:
    f = _frame()
    f.loc[f["method"] == "gam_nt_global", "cov"] = [0.889, 0.889, 0.889]
    s = ear.summarize(f, "all").set_index("method")
    assert s.loc["gam_nt_global", "nominal"] == "no"  # mean below 89%
    f.loc[f["method"] == "gam_nt_global", "cov"] = [0.88, 0.89, 0.90]
    s = ear.summarize(f, "all").set_index("method")
    assert s.loc["gam_nt_global", "nominal"] == "yes"  # mean 89%, CI upper above 90%


def test_excluded_pairing() -> None:
    s = ear.summarize(_frame(), "all", excluded=frozenset({("aurn_pm25", 1002)})).set_index("method")
    assert s.loc["scp_b", "ratio_n"] == 2 and s.loc["scp_b", "ratio_excluded"] == 1
    assert s.loc["scp_b", "ratio_gm"] == pytest.approx(math.sqrt(2.0 * 2.1))
    assert s.loc["loo_global_sc", "ratio_n"] == 3 and s.loc["loo_global_sc", "ratio_excluded"] == 0


def test_drop_dryrun() -> None:
    f = pd.DataFrame({"dataset": ["aqi437", "aqi437", "aurn_pm25", "aurn_pm25", "aqs_pm25"],
                      "deploy": [1000, 1001, 1000, 1001, 1000]})
    out = ear.drop_dryrun(f)
    assert sorted(zip(out["dataset"], out["deploy"], strict=True)) == [("aqi437", 1001), ("aqs_pm25", 1000)]


# ----------------------------------------------------------------------------- end to end on a toy network


def _metrics(methods: list[tuple[str, str]], dep: int) -> pd.DataFrame:
    rows = [{"dataset": "aurn_pm25", "scheme": "cluster", "deploy": dep, "predictor": p, "method": m, "score": "abs",
             "n_targets": 2, "n_test_pairs": 200, "cov": 0.9, "n_loc90": 1, "share_loc90": 0.5, "loc_cov_p10": 0.8,
             "width": 2.0, "width_finite": 2.0, "share_pairs_inf": 0.0, "is_mean": 3.0, "is_finite": 3.0}
            for m, p in methods]
    return pd.DataFrame(rows)


def _toy(tmp: Path, dep: int = 1000, drop_cheap: str | None = None) -> tuple[Path, Path, Path, Path]:
    ours, cheap, heavy, splits = (tmp / n for n in ("ours", "cheap", "heavy", "splits"))
    for d in (ours, cheap, heavy, splits):
        d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"dataset": "aurn_pm25", "deploy": 1000, "unit_type": "region", "unit_id": "North",
                   "n_targets": 2, "n_observed": 20}]).to_csv(splits / "admin_units.csv", index=False)
    pd.DataFrame([{"dataset": "aurn_pm25", "scheme": "cluster", "deploy": dep}]).to_csv(ours / "deploy.csv",
                                                                                        index=False)
    rows = []
    for v in ear.OURS_EXPECTED:
        for b in ear.BASES:
            for s, c in ((1, 0.9), (2, 0.8)):
                rows.append({"dataset": "aurn_pm25", "scheme": "cluster", "deploy": dep, "sensor": s, "base": b,
                             "variant": v, "cov": c, "width": 2.0, "is": 3.0, "n_pairs": 100, "q0": 1.0,
                             "kappa": 1.0, "mu": float("nan"), "log_d1": 1.0, "n_dom": 5, "flag": False,
                             "m": float("nan")})
    pd.DataFrame(rows).to_csv(ours / "targets.csv", index=False)
    cm = [(m, p) for m in vo.CHEAP_OPPONENTS if m != drop_cheap for p in ("krg", "lr")]
    _metrics(cm, dep).to_csv(cheap / "metrics.csv", index=False)
    hm = [(m, "gp" if m in hv.SNAP_METHODS else "lr") for g in heavy_method_set("aurn_pm25")
          for m in hv.GROUP_METHODS[g]]
    _metrics(hm, dep).to_csv(heavy / "metrics.csv", index=False)
    return ours, cheap, heavy, splits


@pytest.fixture
def one_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ear, "NETWORKS", {"aurn_pm25": ("region", 1, "AURN leave-one-region-out")})


def _run(tmp: Path, paths: tuple[Path, Path, Path, Path], *extra: str) -> tuple[int, Path]:
    out = tmp / "out" / "r.md"
    o, c, h, s = paths
    code = ear.main(["report", "--ours", str(o), "--cheap", str(c), "--heavy", str(h), "--splits", str(s),
                     "--out", str(out), *extra])
    return code, out


def test_complete_exit_zero(tmp_path: Path, one_network: None) -> None:
    code, out = _run(tmp_path, _toy(tmp_path))
    assert code == 0
    text = out.read_text()
    assert "Completeness:" in text and "INCOMPLETE" not in text
    assert out.with_suffix(".csv").is_file()
    assert (out.parent / "r_units_aurn_pm25.csv").is_file()
    s = pd.read_csv(out.with_suffix(".csv"))
    # the toy deployment is 1000, one of the dry-run deployments: the fresh set has no row
    assert set(s["set"]) == {"all"}
    assert "AURN leave-one-region-out · KRG" in text and "No result." in text.split("without the 3 already run in the dry run")[-1]
    u = pd.read_csv(out.parent / "r_units_aurn_pm25.csv")
    assert bool(u["dryrun_seen"].all())
    assert np.allclose(u["cov_gam_nt_global"], 0.85)  # pooled (0.9 * 100 + 0.8 * 100) / 200


def test_missing_method_nonzero_exit(tmp_path: Path, one_network: None) -> None:
    paths = _toy(tmp_path, drop_cheap="omnist")
    code, out = _run(tmp_path, paths)
    assert code == 1
    text = out.read_text()
    assert "INCOMPLETE" in text and "omnist" in text and "## Reading" not in text
    assert not out.with_suffix(".csv").exists()
    code, out = _run(tmp_path, paths, "--allow-incomplete")
    assert code == 0
    text = out.read_text()
    assert text.splitlines()[2].startswith("**INCOMPLETE") and "## Reading" in text
    assert out.with_suffix(".csv").is_file()


def test_missing_deployment_nonzero_exit(tmp_path: Path, one_network: None) -> None:
    code, out = _run(tmp_path, _toy(tmp_path, dep=1001))
    assert code == 1
    text = out.read_text()
    assert "1 deployment(s) missing (1000)" in text and "deployments not in the split file: 1001" in text
