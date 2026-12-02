"""Tests of code/e13_admin.py (E13-B administrative deployments) and cloud/make_jobs.py --phase e13_admin.

* the units of AQI-437 (cities), AQS (states) and AURN (regions): kept units are pairwise disjoint and their union is
  exactly the sensors of the units with at least the minimum number of sensors;
* make-splits on aurn_pm25 into a temporary directory: e12_splits.install reads it; ec.deployment(ds, "cluster",
  1000, cfg) returns the first region's sensors; every stored Gamma mask lies in O; admin_units.csv has one row per
  deployment; a non-empty output directory is refused;
* the generated directory splits/admin_20261111 (skipped when missing): aqi437 and aqs_pm25 deployments are
  pairwise disjoint and their union is the sensors of the kept cities / states;
* the job list: three columns, valid unique ids, every deployment once per driver, readable by
  run_pool_mem.parse_list, probe chunks first;
* the heavy entry opens the group caps to the administrative deployments.

Run (from the project root; make-splits on aurn_pm25 takes about half a minute):
    .venv/bin/python -I -m pytest code/tests/test_e13_admin.py -q
"""

from __future__ import annotations

import csv
import re
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
sys.path.insert(0, str(ROOT / "code"))
import e7_common as ec
import e10_local as e10
import e12_splits as es
import e13_admin as ea
import make_jobs as mj
import run_pool_mem as rpm

DATA = ROOT / "data"
REAL_DIR = ROOT / "splits" / "admin_20261111"
ID_RE = re.compile(r"[A-Za-z0-9._-]+")
DRIVERS = ("ours", "cheap", "heavy")


# ----------------------------------------------------------------------------- units


@pytest.mark.parametrize("name", ea.ADMIN_DATASETS)
def test_units_partition(name: str) -> None:
    kept, excluded = ea.admin_units(DATA, name)
    n_min = ea.ADMIN_RULES[name][1]
    with np.load(DATA / "clean" / f"{name}.npz", allow_pickle=False) as z:
        n = z["values"].shape[1]
    assert all(u.sensors.size >= n_min for u in kept)
    assert all(u.sensors.size < n_min for u in excluded)
    allu = kept + excluded
    cat = np.concatenate([u.sensors for u in allu])
    assert np.array_equal(np.sort(cat), np.arange(n))  # every sensor in exactly one unit
    assert all(np.array_equal(u.sensors, np.sort(u.sensors)) for u in kept)
    ids = [u.unit_id for u in kept]
    assert len(set(ids)) == len(ids)


def test_unit_counts_and_order() -> None:
    """Counts of plan/E13_design.md section 2 (AQI-437 40 of 43 cities, AQS 44 of 49 states) and the orders."""
    kept, excl = ea.admin_units(DATA, "aqi437")
    assert (len(kept), len(kept) + len(excl)) == (40, 43)
    assert [int(u.unit_id) for u in kept] == sorted(int(u.unit_id) for u in kept)
    kept, excl = ea.admin_units(DATA, "aqs_pm25")
    assert (len(kept), len(kept) + len(excl)) == (44, 49)
    assert [u.unit_id for u in kept] == sorted(u.unit_id for u in kept)
    kept, _ = ea.admin_units(DATA, "aurn_pm25")
    assert [u.unit_id for u in kept] == sorted(u.unit_id for u in kept)


# ----------------------------------------------------------------------------- make-splits (aurn_pm25)


@pytest.fixture(scope="module")
def aurn_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("admin") / "admin_aurn"
    ea.make_splits(DATA, out, ["aurn_pm25"])
    return out


def test_make_splits_aurn(aurn_dir: Path) -> None:
    kept, _ = ea.admin_units(DATA, "aurn_pm25")
    rows = ea.read_admin_units(aurn_dir)
    assert len(rows) == len(kept)
    assert [r["deploy"] for r in rows] == list(range(1000, 1000 + len(kept)))
    stored = es.load_splits(aurn_dir)
    assert set(stored) == {("aurn_pm25", "cluster")}
    assert sorted(stored[("aurn_pm25", "cluster")]) == [r["deploy"] for r in rows]
    assert (aurn_dir / "meta.json").exists()
    cfg = es.cfg_e11()
    ds = e10.load_dataset(DATA, "aurn_pm25", cfg)
    n = ds.values.shape[1]
    restore = es.install(aurn_dir)
    try:
        for r, unit in zip(rows, kept):
            i = r["deploy"]
            t, o, f, k = ec.deployment(ds, "cluster", i, cfg)
            assert np.array_equal(t, unit.sensors)
            assert (r["unit_id"], r["n_targets"], r["n_observed"]) == (unit.unit_id, t.size, o.size)
            assert f == t.size / n and k == -1
            for excl in (None, "cluster"):
                g = ec.gamma_masks(ds, o, cfg, ("aurn_pm25", "cluster", i), exclude_type=excl)
                assert len(g) > 0
                for m in g.masks:
                    assert np.isin(m, o).all() and not np.isin(m, t).any()
                    assert o.size - m.size >= cfg.k + 1
    finally:
        restore()


def test_make_splits_refuses_existing(aurn_dir: Path) -> None:
    with pytest.raises(FileExistsError):
        ea.make_splits(DATA, aurn_dir, ["aurn_pm25"])


# ----------------------------------------------------------------------------- the generated directory


@pytest.mark.skipif(not REAL_DIR.exists(), reason="splits/admin_20261111 not generated")
@pytest.mark.parametrize("name", ["aqi437", "aqs_pm25", "aurn_pm25"])
def test_real_dir_partition(name: str) -> None:
    kept, _ = ea.admin_units(DATA, name)
    stored = es.load_splits(REAL_DIR, [name])[(name, "cluster")]
    ts = [stored[i]["T"] for i in sorted(stored)]
    assert len(ts) == len(kept)
    cat = np.concatenate(ts)
    assert np.unique(cat).size == cat.size  # pairwise disjoint
    assert np.array_equal(np.sort(cat), np.sort(np.concatenate([u.sensors for u in kept])))
    for t, u in zip(ts, kept):
        assert np.array_equal(t, u.sensors)
    rows = [r for r in ea.read_admin_units(REAL_DIR) if r["dataset"] == name]
    assert [r["deploy"] for r in rows] == sorted(stored)


# ----------------------------------------------------------------------------- job list


def _fake_csv(tmp_path: Path) -> tuple[Path, dict[str, int]]:
    """admin_units.csv with the real unit counts (no Gamma needed)."""
    d = tmp_path / "admin"
    d.mkdir()
    counts = {}
    with (d / "admin_units.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(ea.UNITS_COLUMNS)
        for name in ea.ADMIN_DATASETS:
            kept, _ = ea.admin_units(DATA, name)
            counts[name] = len(kept)
            for j, u in enumerate(kept):
                w.writerow([name, 1000 + j, u.unit_type, u.unit_id, u.sensors.size, 0])
    return d, counts


def _args(cmd: str) -> list[str]:
    return shlex.split(cmd.split(" && ", 1)[0].replace("${POOL_RESUME:-}", ""))


def _opt(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def test_job_list(tmp_path: Path) -> None:
    d, counts = _fake_csv(tmp_path)
    out = tmp_path / "jobs.txt"
    assert mj.main(["--phase", "e13_admin", "--out", str(out), "--admin-splits-dir", str(d)]) == 0
    text = out.read_text()
    lines = text.splitlines()
    jobs = rpm.parse_list(rpm.filtered_lines(text))
    assert len(jobs) == len(lines)
    assert all(len(ln.split("\t")) == 3 for ln in lines)
    ids = [j.id for j in jobs]
    assert len(set(ids)) == len(ids) and all(ID_RE.fullmatch(i) for i in ids)
    seen: dict[tuple[str, str], list[int]] = {}
    n_probe_seen, probes_done = 0, False
    for j in jobs:
        a = _args(j.cmd)
        driver, ds = j.cls.split("_", 1)
        assert driver in DRIVERS
        script = {"ours": "code/e12_ours.py", "cheap": "code/e12_opponents.py", "heavy": "code/e13_admin.py"}[driver]
        assert a[2] == script
        assert _opt(a, "--splits-dir") == str(d) and _opt(a, "--schemes") == "cluster" and _opt(a, "--datasets") == ds
        lo, hi = int(_opt(a, "--deploy-start")), int(_opt(a, "--deploy-end"))
        block = f"{ds}_cluster_{lo}_{hi}"
        assert j.id == f"adm_{driver}_{block}"
        assert _opt(a, "--out-dir") == f"runs/e13_admin/{driver}/{block}"
        assert _opt(a, "--log-file") == f"logs/e13_admin_{driver}_{block}.log"
        chk = shlex.split(j.cmd.split(" && ", 1)[1])
        assert _opt(chk, "--kind") == driver and _opt(chk, "--out-dir") == f"runs/e13_admin/{driver}/{block}"
        assert (int(_opt(chk, "--deploy-start")), int(_opt(chk, "--deploy-end"))) == (lo, hi)
        if driver == "ours":
            assert hi - lo == 1
        if driver == "heavy":
            assert a[a.index("--method-set") + 1:] == list(mj.heavy_method_set(ds))
        seen.setdefault((driver, ds), []).extend(range(lo, hi))
        is_probe = hi - lo == 1 and lo < 1002 and not probes_done
        if is_probe:
            n_probe_seen += 1
        else:
            probes_done = True
    for driver in DRIVERS:
        for ds, n in counts.items():
            assert sorted(seen[(driver, ds)]) == list(range(1000, 1000 + n))  # each deployment exactly once
    assert n_probe_seen == 2 * len(DRIVERS) * len(counts)  # probe chunks first


def test_job_list_dry(tmp_path: Path) -> None:
    d, _ = _fake_csv(tmp_path)
    out = tmp_path / "jobs.txt"
    assert mj.main(["--phase", "e13_admin", "--out", str(out), "--admin-splits-dir", str(d), "--only-datasets",
                    "aurn_pm25", "--limit-per-cell", "2"]) == 0
    jobs = rpm.parse_list(rpm.filtered_lines(out.read_text()))
    assert len(jobs) == 6 and {j.cls for j in jobs} == {f"{x}_aurn_pm25" for x in DRIVERS}


# ----------------------------------------------------------------------------- heavy entry


def test_heavy_opens_caps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import e12_opponents as eop

    d, counts = _fake_csv(tmp_path)
    monkeypatch.setattr(eop, "E12_DEPLOYS", dict(eop.E12_DEPLOYS))
    got: dict[str, Any] = {}

    def fake_run_heavy(argv: list[str]) -> None:
        got["argv"] = argv
        got["caps"] = eop.heavy_caps()
        got["wrapped"] = eop.configure_heavy is not orig

    orig = eop.configure_heavy
    monkeypatch.setattr(eop, "run_heavy", fake_run_heavy)
    argv = ["--splits-dir", str(d), "--deploy-start", "1000", "--deploy-end", "1001"]
    ea.run_heavy(argv)
    assert got["argv"] == argv and got["wrapped"] and eop.configure_heavy is orig
    for g in ("snap", "condconf", "jx", "jx_dist"):
        for ds, n in counts.items():
            assert got["caps"][g][ds] == 1000 + n
    assert got["caps"]["fx"]["aqi437"] == 1000 + counts["aqi437"]
    with pytest.raises(SystemExit):
        ea.run_heavy(["--splits-dir", str(d)])
