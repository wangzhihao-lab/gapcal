"""Tests of code/e15_report.py on small synthetic inputs (temporary directories, no real data).

1. geo_ratio: geometric mean, CI on the log scale, non-positive and non-finite ratios dropped.
2. row_stats: the nominal rule (mean >= 89% and CI upper >= 90%), the share below 85%, the paired ratio against
   gam_nt_global on the common deployments.
3. reading_category and k_reading: k <= 1, k = 2 or 3, k = 4 with the ratio CI upper <= 1.02 and above it; cells
   that are not complete leave several categories open.
4. End to end with a patched job list: complete inputs exit 0 and write the CSV; a missing block exits non-zero and
   writes no table; --allow-incomplete writes the tables headed INCOMPLETE; a missing variant and a different target
   set are listed.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e15_report.py -q

"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e11_dev as e11
import e15_report as rp

NAN = float("nan")
JOBS = (("aqi437", "cluster", 30, 33), ("aqs_pm25", "cluster", 10, 13))  # a small job list: two cells, 3 deployments
SENSORS = (1, 2, 3, 4)


# ----------------------------------------------------------------------------- 1, 2 statistics


def test_geo_ratio() -> None:
    iv = rp.geo_ratio([1.0, 4.0, -1.0, 0.0, NAN, math.inf])
    assert iv.n == 2
    assert iv.mean == pytest.approx(2.0)
    assert iv.lo < 2.0 < iv.hi
    assert iv.lo * iv.hi == pytest.approx(4.0)  # symmetric on the log scale
    same = rp.geo_ratio([1.05, 1.05, 1.05])
    assert (same.mean, same.lo, same.hi) == pytest.approx((1.05, 1.05, 1.05))
    assert rp.geo_ratio([]).n == 0


def _pdm(rows: dict[str, list[tuple[float, float]]]) -> pd.DataFrame:
    """per_deploy_metrics-like rows of one cell: variant -> [(cov, is)] per deployment 30, 31, ..."""
    out = []
    for v, vals in rows.items():
        for i, (c, s) in enumerate(vals):
            out.append({"dataset": "aqi437", "scheme": "cluster", "base": "krg", "variant": v, "deploy": 30 + i,
                        "cov": c, "width": 2.0 * s, "is": s})
    return pd.DataFrame(out)


def test_row_stats_nominal_low_and_ratio() -> None:
    cell = _pdm({"gam_nt_global": [(0.90, 1.0), (0.91, 2.0), (0.89, 4.0), (0.90, 1.0)],
                 "loo_nt_sc": [(0.84, 2.0), (0.86, 4.0), (0.85, 8.0), (0.86, 2.0)],
                 "loo_n_sc": [(0.892, 1.0), (0.891, 1.0), (0.893, 1.0), (0.892, 1.0), (0.891, 1.0), (0.893, 1.0)]})
    ref = rp.row_stats(cell, "gam_nt_global")
    assert ref is not None and ref.nominal is True and ref.n == 4
    s = rp.row_stats(cell, "loo_nt_sc")
    assert s is not None and s.nominal is False
    assert s.low == pytest.approx(0.25)  # only 0.84 is below 0.85
    assert s.ratio.n == 4 and (s.ratio.mean, s.ratio.lo, s.ratio.hi) == pytest.approx((2.0, 2.0, 2.0))
    # mean 89.2% >= 89% but a tight CI with upper < 90% -> not nominal
    t = rp.row_stats(cell, "loo_n_sc")
    assert t is not None and t.cov.mean >= 0.89 and t.cov.hi < 0.90 and t.nominal is False
    assert t.n == 6 and t.ratio.n == 4  # paired on the 4 common deployments
    assert rp.row_stats(cell, "loo_d1_sc") is None
    one = rp.row_stats(_pdm({"gam_nt_global": [(0.95, 1.0)]}), "gam_nt_global")
    assert one is not None and one.nominal is None  # fewer than 2 deployments
    # the nominal rule is e11_dev._nominal
    assert e11._nominal(np.array([0.90, 0.91, 0.89, 0.90]))[0] is True


# ----------------------------------------------------------------------------- 3 reading


def test_reading_category() -> None:
    assert rp.reading_category(0, None) == "keep"
    assert rp.reading_category(1, None) == "keep"
    assert rp.reading_category(2, None) == "partial"
    assert rp.reading_category(3, None) == "partial"
    assert rp.reading_category(4, True) == "rewrite"
    assert rp.reading_category(4, False) == "uncovered"
    with pytest.raises(ValueError):
        rp.reading_category(4, None)


def _rs(nominal: bool, hi: float) -> rp.RowStats:
    from uk_e7_report import Interval
    cov = Interval(0.91 if nominal else 0.85, 0.90, 0.92 if nominal else 0.87, 50)
    return rp.RowStats(n=50, n_nonfinite=0, cov=cov, nominal=nominal, low=0.1, width=1.0, isc=1.0,
                       ratio=Interval(1.0, 0.98, hi, 50), ratio_arith=Interval(1.0, 0.98, hi, 50))


def _reading(noms: tuple[bool, ...], his: tuple[float, ...], complete: tuple[bool, ...] = (True,) * 4) -> rp.Reading:
    stats = {}
    for c, nom, hi in zip(rp.READ_CELLS, noms, his, strict=True):
        stats[(*c, "loo_nt_sc")] = _rs(nom, hi)
        stats[(*c, "gam_nt_global")] = _rs(True, NAN)
    return rp.k_reading(stats, dict(zip(rp.READ_CELLS, complete, strict=True)))


@pytest.mark.parametrize(("noms", "his", "k", "cat"), [
    ((False, False, False, False), (1.1,) * 4, 0, "keep"),
    ((True, False, False, False), (1.0,) * 4, 1, "keep"),
    ((True, True, False, False), (1.0,) * 4, 2, "partial"),
    ((True, True, True, False), (1.0,) * 4, 3, "partial"),
    ((True,) * 4, (1.01, 1.02, 1.0, 0.99), 4, "rewrite"),
    ((True,) * 4, (1.01, 1.03, 1.0, 0.99), 4, "uncovered"),
])
def test_k_reading_four_cases(noms: tuple[bool, ...], his: tuple[float, ...], k: int, cat: str) -> None:
    rd = _reading(noms, his)
    assert rd.k_known == k and rd.n_unknown == 0 and rd.categories == (cat,)


def test_k_reading_unknown_cells() -> None:
    rd = _reading((False, False, True, True), (1.0,) * 4, (True, True, False, False))
    assert rd.k_known == 0 and rd.n_unknown == 2 and rd.categories == ("keep", "partial")
    rd = _reading((True, True, True, True), (1.0, 1.0, 1.0, 1.0), (True, True, False, False))
    assert rd.k_known == 2 and rd.categories == ("partial", "rewrite", "uncovered")
    rd = _reading((True, True, True, True), (1.05, 1.0, 1.0, 1.0), (True, True, False, False))
    assert rd.categories == ("partial", "uncovered")  # a known cell already has the upper end above 1.02


# ----------------------------------------------------------------------------- 4 end to end


def _targets(ds: str, scheme: str, deploys: range, variants: tuple[str, ...], cov: dict[str, float],
             sensors: tuple[int, ...] = SENSORS) -> pd.DataFrame:
    rows = []
    for d in deploys:
        for b in e11.BASES:
            for v in variants:
                for s in sensors:
                    c = cov.get(v, 0.9) + 0.002 * ((d + s) % 3 - 1)
                    rows.append({"dataset": ds, "scheme": scheme, "deploy": d, "sensor": s, "base": b, "variant": v,
                                 "cov": c, "width": 10.0, "is": 20.0 if v != "loo_nt_sc" else 21.0, "n_pairs": 100,
                                 "q0": 4.0, "kappa": 1.0, "mu": 0.0, "log_d1": 0.0, "n_dom": 1, "flag": 0, "m": 1})
    return pd.DataFrame(rows, columns=list(e11.TARGET_COLUMNS))


def _write(path: Path, t: pd.DataFrame, section: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    t.to_csv(path / "targets.csv", index=False)
    t[["dataset", "scheme", "deploy"]].drop_duplicates().to_csv(path / "deploy.csv", index=False)
    pd.DataFrame(columns=["dataset", "scheme", "deploy", "error"]).to_csv(path / "failures.csv", index=False)
    cfg = {section: {"splits_sha256": {"splits_x.npz": "abc"}}, "args": {"splits_dir": "splits/cloud_c9i_20261111"}}
    (path / "config.json").write_text(json.dumps(cfg))


@pytest.fixture
def job_list(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = [SimpleNamespace(dataset=d, scheme=s, start=a, end=b, out_dir=f"runs/e15_loo/{d}_{s}_{a}_{b}")
            for d, s, a, b in JOBS]
    monkeypatch.setattr(rp, "make_e15_loo_jobs", lambda: jobs)


def _inputs(tmp: Path, drop_block: bool = False, drop_variant: bool = False, other_sensors: bool = False
            ) -> tuple[Path, Path]:
    cov = {"loo_nt_sc": 0.91, "loo_global_sc": 0.75}
    for d, s, a, b in JOBS:
        if not (drop_block and d == "aqs_pm25"):
            v = tuple(x for x in rp.E15_VARIANTS if not (drop_variant and x == "loo_d1_sc"))
            sens = (1, 2, 3, 5) if other_sensors and d == "aqi437" else SENSORS
            _write(tmp / "e15" / f"{d}_{s}_{a}_{b}", _targets(d, s, range(a, b), v, cov, sens), "e15")
        for i in range(a, b):  # e12_ours: one block per deployment
            _write(tmp / "ours" / f"{d}_{s}_{i}_{i + 1}",
                   _targets(d, s, range(i, i + 1), (*rp.OURS_VARIANTS, *rp.CHECK_VARIANTS), cov), "e12")
    return tmp / "e15", tmp / "ours"


@pytest.mark.usefixtures("job_list")
def test_complete_inputs(tmp_path: Path) -> None:
    e15, ours = _inputs(tmp_path)
    out = tmp_path / "out" / "E15.md"
    assert rp.write_report([e15], [ours], out, False, "test") == 0
    text = out.read_text()
    assert "Completeness: complete" in text and "INCOMPLETE" not in text
    assert "k = 4" in text  # loo_nt_sc covers 91% everywhere -> nominal in all four reading cells
    assert "not covered by the prior reading" in text  # ratio 21 / 20 = 1.05 > 1.02
    csv = pd.read_csv(out.with_suffix(".csv"))
    assert len(csv) == 2 * len(e11.BASES) * len(rp.ROW_ORDER)
    r = csv[(csv["variant"] == "loo_nt_sc")]
    assert np.allclose(r["is_ratio_gm"], 1.05) and (r["n_deploy"] == 3).all()
    assert not csv[csv["variant"] == "loo_global_sc"]["nominal"].astype(bool).any()


@pytest.mark.usefixtures("job_list")
def test_missing_block_fails(tmp_path: Path) -> None:
    e15, ours = _inputs(tmp_path, drop_block=True)
    out = tmp_path / "out" / "E15.md"
    assert rp.write_report([e15], [ours], out, False, "test") == rp.EXIT_INCOMPLETE
    text = out.read_text()
    assert "E15 missing blocks 1/2" in text and "aqs_pm25_cluster_10_13" in text and "E15 missing deployments 3/6" in text
    assert "## 2." not in text and not out.with_suffix(".csv").exists()
    assert rp.main(["report", "--e15", str(e15), "--ours", str(ours), "--out", str(out)]) == rp.EXIT_INCOMPLETE
    code = rp.write_report([e15], [ours], out, True, "test")
    assert code == rp.EXIT_INCOMPLETE_ALLOWED
    text = out.read_text()
    assert " — INCOMPLETE" in text and "## 2." in text and out.with_suffix(".csv").exists()
    assert "Cannot be decided yet" in text  # the AQS cells are unknown


@pytest.mark.usefixtures("job_list")
def test_missing_variant_and_target_set(tmp_path: Path) -> None:
    e15, ours = _inputs(tmp_path, drop_variant=True, other_sensors=True)
    out = tmp_path / "out" / "E15.md"
    assert rp.write_report([e15], [ours], out, False, "test") == rp.EXIT_INCOMPLETE
    text = out.read_text()
    assert "rows of krg·loo_d1_sc missing 6 times" in text
    assert "target sets of E15 and --ours (`gam_nt_global`) differ 3 times" in text
