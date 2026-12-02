"""Tests of code/paper_tables_frozen.py on small synthetic inputs (no real data, nothing written outside tmp_path).

1. deploy_counts: a deployment counts once per dataset x hold-out whatever the number of bases (union over bases).
2. render_frozen: coverage bold exactly when the cell is nominal; the closing total is the sum of the Dep. column.
3. build on synthetic block directories: a complete input gives exit 0 and the total in numbers.md; a missing
   deployment, a missing block and a failures.csv row are listed in build.log and flagged in the .tex head.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_paper_tables_frozen.py -q

"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import paper_tables_frozen as pf

RANGES = {"aqi437": (30, 34)}  # inside FULL_RANGES; one make_jobs block per hold-out: aqi437_<scheme>_30_34


def _targets(scheme: str, deploys: Sequence[int], cov: float, bases: Sequence[str] = ("krg", "lr"),
             n_sensors: int = 3) -> pd.DataFrame:
    """targets.csv rows of t_gbm (every target with 100 pairs and the same time coverage)."""
    rows = []
    for b in bases:
        for d in deploys:
            for s in range(n_sensors):
                rows.append({"dataset": "aqi437", "scheme": scheme, "deploy": d, "sensor": s, "base": b,
                             "variant": pf.FROZEN, "cov": cov, "width": 2.0, "is": 3.0, "n_pairs": 100, "q0": 0.8,
                             "kappa": 1.0, "mu": 0.0, "log_d1": 0.0, "n_dom": 1, "flag": "", "m": 1})
    return pd.DataFrame(rows)


def _write_block(root: Path, scheme: str, deploys: Sequence[int], cov: float,
                 failures: Sequence[int] = ()) -> None:
    d = root / f"aqi437_{scheme}_30_34"
    d.mkdir(parents=True)
    _targets(scheme, deploys, cov).to_csv(d / "targets.csv", index=False)
    pd.DataFrame({"dataset": "aqi437", "scheme": scheme, "deploy": list(deploys)}).to_csv(d / "deploy.csv",
                                                                                         index=False)
    pd.DataFrame({"dataset": ["aqi437"] * len(failures), "scheme": [scheme] * len(failures),
                  "deploy": list(failures), "error": ["boom"] * len(failures)}).to_csv(d / "failures.csv",
                                                                                         index=False)


# ----------------------------------------------------------------------------- 1 deployment count


def test_deploy_counts_once_per_cell_not_per_base() -> None:
    t = pd.concat([_targets("cluster", [30, 31, 32, 33], 0.9), _targets("cluster", [34], 0.9, bases=("lr",)),
                   _targets("random", [30, 31], 0.9)], ignore_index=True)
    assert pf.deploy_counts(t) == {("aqi437", "cluster"): 5, ("aqi437", "random"): 2}


# ----------------------------------------------------------------------------- 2 rendering


def test_render_bold_only_when_nominal_and_total() -> None:
    t = pd.concat([_targets("cluster", [30, 31, 32, 33], 0.92), _targets("isolated", [30, 31, 32, 33], 0.80),
                   _targets("random", [30, 31, 32, 33], 0.92, bases=("krg",))], ignore_index=True)
    cells = pf.summarize_frozen(t, RANGES)
    assert set(cells["nominal"]) == {"yes", "no"}
    assert cells["n_expected"].eq(4).all()
    tab = pf.render_frozen(cells, pf.deploy_counts(t), RANGES)
    row = {s: next(x for x in tab.lines if x.endswith(f"% aqi437 {s}")) for s in pf.SCHEMES}
    assert row["cluster"].count(r"\textbf{92.0}") == 2
    assert r"\textbf" not in row["isolated"] and "80.0" in row["isolated"]
    assert row["random"].split(" & ")[2] == "4" and row["random"].split(" & ")[5] == "--"  # LR missing
    probs = "\n".join(tab.problems)
    assert "AQI-437 random · lr has no t_gbm result" in probs and "deployments differ between predictors (KRG 4, LR 0" in probs
    assert tab.comments[0].startswith("% deployments in total: 12 ")
    assert "expected 12" in tab.comments[0]


# ----------------------------------------------------------------------------- 3 build


def test_build_complete(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    for s in pf.SCHEMES:
        _write_block(root, s, [30, 31, 32, 33], 0.92)
    code = pf.build(pf.load_frozen([root]), tmp_path / "out", "test", RANGES)
    assert code == 0
    tex = (tmp_path / "out" / "tab_frozen.tex").read_text()
    assert not tex.startswith("% INCOMPLETE") and "% deployments in total: 12 " in tex
    assert "**12**" in (tmp_path / "out" / "numbers.md").read_text()
    csv = pd.read_csv(tmp_path / "out" / "frozen.csv")
    assert len(csv) == 6 and csv["n_deploy"].eq(4).all()


def test_build_reports_missing_deploy_block_and_failure(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write_block(root, "cluster", [30, 31, 33], 0.92, failures=[32])
    _write_block(root, "random", [30, 31, 32, 33], 0.92)
    code = pf.build(pf.load_frozen([root]), tmp_path / "out", "test", RANGES)
    assert code == 1
    log = (tmp_path / "out" / "build.log").read_text()
    assert "missing blocks 1/3: aqi437_isolated_30_34" in log
    assert "1/4 deployment(s) missing (32)" in log
    assert "No. 32: boom; no result" in log
    assert "fewer deployments than expected: AQI-437 cluster t_gbm: KRG 3/4" in log
    tex = (tmp_path / "out" / "tab_frozen.tex").read_text()
    assert tex.startswith("% INCOMPLETE INPUT")
    num = (tmp_path / "out" / "numbers.md").read_text()
    assert "counted 7, expected 12" in num and "input incomplete" in num
