"""Tests of code/e17_alpha_report.py on synthetic fam blocks (no experiment, no real data).

1. alpha_tag / default_out.
2. A complete synthetic pool at alpha = 0.05 (the real deployment counts 40, 44, 12 against a synthetic
   admin_units.csv): coverage mean and deployment count, nominal at 0.94 / 0.95 (a row nominal at the alpha = 0.1
   thresholds but not at 0.05 is not marked), low share below 0.90 (not 0.85), unbounded share, the ratios to M*
   per network and equal-weight; the first line is not "incomplete".
3. The same pool marked alpha = 0.1 uses 0.89 / 0.90 / 0.85.
4. Level problems exit 2: blocks at different levels, a block without e17_alpha.json, a config.json at another level.
5. Completeness: a missing deployment exits 1 and writes nothing; --allow-incomplete writes with the first line
   "INCOMPLETE" outside evidence/, and exits 2 for an output under evidence/; a run whose status is not done is listed.
6. An existing output is not overwritten without --overwrite.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_alpha_report.py -q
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
for _p in (ROOT / "code", ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_dev as e11
import e17_alpha_report as rep

NETS = {"aqi437": 40, "aqs_pm25": 44, "aurn_pm25": 12}
N_SENSORS = 2
MSTAR = rep.MSTAR
# interval-score factor of every row relative to M*, per network (KRG and LR alike)
FACTOR = {MSTAR: (1.0, 1.0, 1.0), "gam_t_global_f01_gw": (1.5, 3.0, 1.0), "hcp_jk": (2.0, 2.0, 2.0),
          "gamma_global": (1.0, 1.0, 1.0), "gam_nt_global": (0.5, 0.5, 0.5), "loo_global_sc": (1.0, 1.0, 1.0)}


def _cov(var: str, dep: int) -> float:
    if var == MSTAR:
        return 0.96
    if var == "gam_t_global_f01_gw":
        return 0.945  # nominal at 0.1 (>= 0.89, >= 0.90), not at 0.05 (upper 0.945 < 0.95)
    if var == "hcp_jk":
        return 0.88 if dep % 2 == 0 else 0.93  # half below 0.90, none below 0.85
    if var == "gamma_global":
        return 0.99
    return 0.95


def _targets(skip: tuple[str, int] | None = None) -> pd.DataFrame:
    rows = []
    for j, (net, n_dep) in enumerate(NETS.items()):
        for dep in range(1000, 1000 + n_dep):
            if skip == (net, dep):
                continue
            for base in e11.BASES:
                for var in rep.ROWS:
                    for sensor in range(N_SENSORS):
                        unbounded = var == "gamma_global" and sensor == 0
                        rows.append({"dataset": net, "scheme": "cluster", "deploy": dep, "sensor": sensor,
                                     "base": base, "variant": var, "cov": _cov(var, dep),
                                     "width": math.inf if unbounded else 2.0, "is": 10.0 * FACTOR[var][j],
                                     "n_pairs": 50, "q0": 1.0, "kappa": 1.0, "mu": np.nan, "log_d1": 0.0,
                                     "n_dom": 0, "flag": 0, "m": np.nan})
    return pd.DataFrame(rows, columns=list(e11.TARGET_COLUMNS))


def _write(root: Path, alpha: float, skip: tuple[str, int] | None = None,
           alphas: dict[str, float] | None = None, status: str = "done") -> Path:
    t = _targets(skip)
    for net, g in t.groupby("dataset"):
        d = root / f"{net}_cluster"
        d.mkdir(parents=True)
        g.to_csv(d / "targets.csv", index=False)
        g[["dataset", "scheme", "deploy"]].drop_duplicates().to_csv(d / "deploy.csv", index=False)
        pd.DataFrame(columns=["dataset", "scheme", "deploy", "error"]).to_csv(d / "failures.csv", index=False)
        a = (alphas or {}).get(str(net), alpha)
        (d / "e17_alpha.json").write_text(json.dumps({"alpha": a, "status": status}))
        (d / "config.json").write_text(json.dumps({"e17": {"alpha": a}}))
    return root


def _units(path: Path) -> Path:
    rows = [{"dataset": net, "deploy": dep, "unit_type": "x", "unit_id": str(dep), "n_targets": N_SENSORS,
             "n_observed": 10} for net, n in NETS.items() for dep in range(1000, 1000 + n)]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _run(tmp_path: Path, fam: Path, *extra: str, out: Path | None = None) -> int:
    o = out if out is not None else tmp_path / "out.md"
    return rep.main(["--fam", str(fam), "--admin-units", str(_units(tmp_path / "units.csv")), "--out", str(o),
                     *extra])


def _val(csv: pd.DataFrame, variant: str, source: str, dataset: str, base: str, metric: str) -> float:
    sel = csv[(csv["variant"] == variant) & (csv["source"] == source) & (csv["dataset"].fillna("") == dataset)
              & (csv["base"] == base) & (csv["metric"] == metric)]
    assert len(sel) == 1, (variant, source, dataset, base, metric)
    return float(sel["value"].iloc[0])


# ----------------------------------------------------------------------------- 1


def test_tags() -> None:
    assert [rep.alpha_tag(a) for a in (0.05, 0.1, 0.15)] == ["05", "10", "15"]
    assert rep.default_out(0.05) == Path("evidence/E17_dev_alpha05.md")
    with pytest.raises(ValueError):
        rep.alpha_tag(0.125)


# ----------------------------------------------------------------------------- 2-3


def test_complete_alpha05(tmp_path: Path) -> None:
    fam = _write(tmp_path / "fam", 0.05)
    assert _run(tmp_path, fam) == 0
    md = (tmp_path / "out.md").read_text()
    assert not md.startswith("**INCOMPLETE") and "α = 0.05" in md and "SW was not run at this level" in md
    csv = pd.read_csv(tmp_path / "out.csv")
    assert set(csv["alpha"]) == {0.05}
    for b in e11.BASES:
        assert _val(csv, MSTAR, "cell", "aqi437", b, "n_deploy") == 40
        assert _val(csv, MSTAR, "cell", "aqs_pm25", b, "n_deploy") == 44
        assert _val(csv, MSTAR, "cell", "aurn_pm25", b, "cov_mean") == pytest.approx(0.96)
        assert _val(csv, MSTAR, "cell", "aurn_pm25", b, "nominal") == 1
        assert _val(csv, "gam_t_global_f01_gw", "cell", "aqi437", b, "nominal") == 0
        assert _val(csv, "hcp_jk", "cell", "aqi437", b, "low_share") == pytest.approx(0.5)
        assert _val(csv, "hcp_jk", "cell", "aqi437", b, "nominal") == 0
        assert _val(csv, "gamma_global", "cell", "aqs_pm25", b, "inf_share") == pytest.approx(0.5)
        assert _val(csv, "gamma_global", "cell", "aqs_pm25", b, "width_mean") == pytest.approx(2.0)
    assert _val(csv, "gam_t_global_f01_gw", "÷ M*", "aqi437", "krg", "ratio_gm") == pytest.approx(1.5)
    assert _val(csv, "gam_t_global_f01_gw", "÷ M*", "aqs_pm25", "krg", "ratio_gm") == pytest.approx(3.0)
    assert _val(csv, "gam_t_global_f01_gw", "÷ M*", "aqs_pm25", "krg", "ratio_n") == 44
    assert _val(csv, "gam_t_global_f01_gw", "÷ M*", "", "krg", "ratio_eq_logmean") == pytest.approx(
        (math.log(1.5) + math.log(3.0)) / 3)
    assert _val(csv, "gam_nt_global", "÷ M*", "", "krg", "ratio_eq_gm") == pytest.approx(0.5)
    assert _val(csv, MSTAR, "÷ M*", "", "krg", "ratio_eq_logmean") == pytest.approx(0.0)


def test_alpha01_thresholds(tmp_path: Path) -> None:
    fam = _write(tmp_path / "fam", 0.1)
    assert _run(tmp_path, fam) == 0
    csv = pd.read_csv(tmp_path / "out.csv")
    assert _val(csv, "gam_t_global_f01_gw", "cell", "aqi437", "krg", "nominal") == 1
    assert _val(csv, "hcp_jk", "cell", "aqi437", "krg", "low_share") == 0
    assert "α = 0.1" in (tmp_path / "out.md").read_text()


# ----------------------------------------------------------------------------- 4


def test_levels_differ(tmp_path: Path) -> None:
    fam = _write(tmp_path / "fam", 0.05, alphas={"aurn_pm25": 0.1})
    assert _run(tmp_path, fam) == 2
    assert not (tmp_path / "out.md").exists()


def test_no_info(tmp_path: Path) -> None:
    fam = _write(tmp_path / "fam", 0.05)
    (fam / "aqs_pm25_cluster" / "e17_alpha.json").unlink()
    assert _run(tmp_path, fam, "--allow-incomplete") == 2


def test_config_other_level(tmp_path: Path) -> None:
    fam = _write(tmp_path / "fam", 0.05)
    (fam / "aqi437_cluster" / "config.json").write_text(json.dumps({"e17": {"alpha": 0.1}}))
    assert _run(tmp_path, fam) == 2


# ----------------------------------------------------------------------------- 5-6


def test_incomplete(tmp_path: Path) -> None:
    fam = _write(tmp_path / "fam", 0.05, skip=("aurn_pm25", 1005))
    assert _run(tmp_path, fam) == 1
    assert not (tmp_path / "out.md").exists() and not (tmp_path / "out.csv").exists()
    assert _run(tmp_path, fam, "--allow-incomplete") == 0
    md = (tmp_path / "out.md").read_text()
    assert md.splitlines()[0].startswith("**INCOMPLETE") and "1005" in md
    ev = ROOT / "evidence" / "E17_dev_alpha05_test_should_not_exist.md"
    assert _run(tmp_path, fam, "--allow-incomplete", out=ev) == 2
    assert not ev.exists()


def test_not_done(tmp_path: Path) -> None:
    fam = _write(tmp_path / "fam", 0.05, status="running")
    assert _run(tmp_path, fam) == 1
    assert _run(tmp_path, fam, "--allow-incomplete") == 0
    assert "status is not done" in (tmp_path / "out.md").read_text()


def test_no_overwrite(tmp_path: Path) -> None:
    fam = _write(tmp_path / "fam", 0.05)
    assert _run(tmp_path, fam) == 0
    assert _run(tmp_path, fam) == 2
    assert _run(tmp_path, fam, "--overwrite") == 0
