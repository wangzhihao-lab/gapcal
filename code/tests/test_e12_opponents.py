"""Tests of code/e12_opponents.py (E12 cheap and heavy opponents on the frozen splits).

1. Argument helpers, the E12 group caps and the splits-list digest (in process).
2. cheap with splits dumped on this machine (AQI-36 random #0-1) gives the same metrics.csv and sites.csv as
   code/uk_e7.py with the same arguments, cell by cell as text, apart from the timing columns (sec_*, load1_start);
   deploy.csv likewise. e12_splits.json names the splits list and the code hashes.
3. heavy --method-set snap condconf (AQI-36 random #0) matches code/uk_e7_heavy.py the same way; heavy jx with the
   hidden --jx-n-test-times 500 matches uk_e7_heavy.py jx; heavy jx without it uses all 2,000 test times (slow,
   about 90 s).
4. cheap on the cloud splits, AQI-36 cluster #37 (whose T differs between this Mac and the cloud machine):
   deploy.csv n_unobserved equals |T| of the splits file and the sensors of sites.csv are exactly the stored T.
5. Slow (E12_SLOW=1): heavy on AURN cluster #30 with snap condconf jx jx_dist on the cloud splits: every method's
   rows present, no empty cells in the core metric columns (q_median is empty by design for time-varying methods).

The runs are subprocesses (the drivers change module globals and configure logging), one at a time, BLAS 1 thread.

Run from the project root: .venv/bin/python -m pytest code/tests/test_e12_opponents.py -q
    (slow test too: E12_SLOW=1 .venv/bin/python -m pytest code/tests/test_e12_opponents.py -q)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e12_opponents as eo12
import e12_splits as es

DATA_DIR = ROOT / "data"
CLOUD_SPLITS = ROOT / "splits" / "cloud_c9i_20261111"
THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")}
needs_data = pytest.mark.skipif(not (DATA_DIR / "clean" / "aqi36.npz").exists(), reason="data/clean/aqi36.npz missing")
needs_cloud = pytest.mark.skipif(not CLOUD_SPLITS.is_dir(), reason="cloud splits missing")
slow = pytest.mark.skipif(os.environ.get("E12_SLOW") != "1", reason="slow; set E12_SLOW=1")


def _run(script: str, args: list[str]) -> None:
    """Run code/<script> with args from the project root; fail with its output on a non-zero exit."""
    env = {**os.environ, **THREADS, "PYTHONHASHSEED": "0"}
    res = subprocess.run([sys.executable, "-I", str(CODE_DIR / script), *args], cwd=ROOT, env=env,
                         capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"{script} {args} exit {res.returncode}\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}"


def _common(out: Path, extra: list[str]) -> list[str]:
    return ["--data-dir", str(DATA_DIR), "--out-dir", str(out), "--log-file", str(out.with_suffix(".log")), *extra]


def _read(path: Path) -> pd.DataFrame:
    """CSV as text cells, timing columns dropped."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df[[c for c in df.columns if not (c.startswith("sec_") or c == "load1_start")]]


def _assert_same(a: Path, b: Path, files: tuple[str, ...] = ("metrics.csv", "sites.csv", "deploy.csv")) -> None:
    for f in files:
        x, y = _read(a / f), _read(b / f)
        assert list(x.columns) == list(y.columns), f
        pd.testing.assert_frame_equal(x, y, check_exact=True, obj=f)


# ----------------------------------------------------------------------------- 1. in process


def test_pop_and_get_option() -> None:
    v, rest = eo12._pop_option(["--a", "1", "--splits-dir", "x", "--b"], "--splits-dir")
    assert v == "x" and rest == ["--a", "1", "--b"]
    v, rest = eo12._pop_option(["--splits-dir=y", "--c"], "--splits-dir")
    assert v == "y" and rest == ["--c"]
    assert eo12._pop_option(["--c"], "--splits-dir") == (None, ["--c"])
    with pytest.raises(ValueError, match="twice"):
        eo12._pop_option(["--splits-dir", "a", "--splits-dir", "b"], "--splits-dir")
    with pytest.raises(ValueError, match="value"):
        eo12._pop_option(["--splits-dir", "--c"], "--splits-dir")
    assert eo12._get_option(["--out-dir", "o", "--x"], "--out-dir") == "o"
    assert eo12._get_option(["--out-dir=p"], "--out-dir") == "p"
    assert eo12._get_option(["--deploy-endx", "1"], "--deploy-end") is None


def test_heavy_caps() -> None:
    caps = eo12.heavy_caps()
    for g in ("snap", "condconf", "jx", "jx_dist"):
        assert caps[g] == {"aqi36": 300, "aqi437": 200, "metr_la": 150, "pems_bay": 150, "aurn_pm25": 150,
                           "nrel_al": 150, "aqs_pm25": 50}
    for g in ("sw_pool", "fx"):
        assert caps[g] == {"aqi36": 300, "aqi437": 200}
    assert set(caps) == set(eo12.uk_e7_heavy.GROUPS)


def test_splits_summary(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("b")
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / ".hidden").write_text("h")
    s1 = eo12.splits_summary(tmp_path)
    assert s1["n_files"] == 2 and list(s1["files_sha256"]) == ["a.txt", "b.txt"]
    assert eo12.splits_summary(tmp_path)["list_sha256"] == s1["list_sha256"]
    (tmp_path / "a.txt").write_text("A")
    assert eo12.splits_summary(tmp_path)["list_sha256"] != s1["list_sha256"]


# ----------------------------------------------------------------------------- 2-3. reconciliation


@pytest.fixture(scope="module")
def local_splits(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """AQI-36 random #0-1 dumped on this machine."""
    out = tmp_path_factory.mktemp("splits") / "aqi36_local"
    _run("e12_splits.py", ["dump", "--data-dir", str(DATA_DIR), "--out-dir", str(out), "--datasets", "aqi36",
                           "--schemes", "random", "--deploy-start", "0", "--deploy-end", "2"])
    return out


@needs_data
def test_cheap_matches_uk_e7(local_splits: Path, tmp_path: Path) -> None:
    extra = ["--datasets", "aqi36", "--schemes", "random", "--deploy-start", "0", "--deploy-end", "2"]
    _run("e12_opponents.py", ["cheap", "--splits-dir", str(local_splits), *_common(tmp_path / "e12", extra)])
    _run("uk_e7.py", _common(tmp_path / "e7", extra))
    _assert_same(tmp_path / "e12", tmp_path / "e7")
    info = (tmp_path / "e12" / eo12.INFO_NAME)
    assert info.exists()
    j = pd.read_json(info, typ="series")
    assert j["list_sha256"] == eo12.splits_summary(local_splits)["list_sha256"]
    assert {"e12_opponents.py", "e12_splits.py"} <= set(j["code_sha256"])


@needs_data
def test_heavy_matches_uk_e7_heavy(local_splits: Path, tmp_path: Path) -> None:
    extra = ["--datasets", "aqi36", "--schemes", "random", "--deploy-start", "0", "--deploy-end", "1",
             "--method-set", "snap", "condconf"]
    _run("e12_opponents.py", ["heavy", "--splits-dir", str(local_splits), *_common(tmp_path / "e12", extra)])
    _run("uk_e7_heavy.py", _common(tmp_path / "e7", extra))
    _assert_same(tmp_path / "e12", tmp_path / "e7")


@slow
@needs_data
def test_heavy_jx(local_splits: Path, tmp_path: Path) -> None:
    extra = ["--datasets", "aqi36", "--schemes", "random", "--deploy-start", "0", "--deploy-end", "1",
             "--method-set", "jx"]
    _run("e12_opponents.py", ["heavy", "--splits-dir", str(local_splits), "--jx-n-test-times", "500",
                              *_common(tmp_path / "e12_500", extra)])
    _run("uk_e7_heavy.py", _common(tmp_path / "e7", extra))
    _assert_same(tmp_path / "e12_500", tmp_path / "e7")
    _run("e12_opponents.py", ["heavy", "--splits-dir", str(local_splits), *_common(tmp_path / "e12", extra)])
    met = pd.read_csv(tmp_path / "e12" / "metrics.csv")
    assert set(met["n_test_times_used"]) == {2000}
    assert set(pd.read_csv(tmp_path / "e7" / "metrics.csv")["n_test_times_used"]) == {500}


# ----------------------------------------------------------------------------- 4-5. cloud splits


@needs_data
@needs_cloud
def test_cheap_cloud_37(tmp_path: Path) -> None:
    extra = ["--datasets", "aqi36", "--schemes", "cluster", "--deploy-start", "37", "--deploy-end", "38"]
    _run("e12_opponents.py", ["cheap", "--splits-dir", str(CLOUD_SPLITS), *_common(tmp_path / "e12", extra)])
    dep = pd.read_csv(tmp_path / "e12" / "deploy.csv")
    stored = es.load_splits(CLOUD_SPLITS, ["aqi36"])[("aqi36", "cluster")][37]
    assert len(dep) == 1 and int(dep["n_unobserved"].iloc[0]) == stored["T"].size
    assert int(dep["n_observed"].iloc[0]) == stored["n_sensors"] - stored["T"].size
    # |T| is 7 on both machines here, but 2 members differ: the target rows must be the stored T.
    sites = pd.read_csv(tmp_path / "e12" / "sites.csv")
    assert sorted(sites["sensor"].astype(int)) == sorted(stored["T"].tolist())


@slow
@needs_data
@needs_cloud
def test_heavy_e6_aurn(tmp_path: Path) -> None:
    extra = ["--datasets", "aurn_pm25", "--schemes", "cluster", "--deploy-start", "30", "--deploy-end", "31",
             "--method-set", "snap", "condconf", "jx", "jx_dist"]
    _run("e12_opponents.py", ["heavy", "--splits-dir", str(CLOUD_SPLITS), *_common(tmp_path / "e12", extra)])
    out = tmp_path / "e12"
    assert not (out / "failures.csv").exists()
    met = pd.read_csv(out / "metrics.csv")
    want = {m for g in ("snap", "condconf", "jx", "jx_dist") for m in eo12.uk_e7_heavy.GROUP_METHODS[g]}
    assert set(met["method"]) == want
    # q_median is empty by design for the time-varying methods (snapshot family, LSCP-JX), as in E7.
    core = ["n_targets", "n_test_pairs", "cov", "width", "is_mean", "n_test_times_used"]
    assert not met[core].isna().any().any()
    assert np.all(met.loc[met["group"].isin(["jx", "jx_dist"]), "n_test_times_used"] == 2000)
