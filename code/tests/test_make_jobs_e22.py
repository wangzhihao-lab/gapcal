"""Tests of cloud/make_jobs_e22.py (job list of E22).

Run (from the project root):
    .venv/bin/python -I -m pytest code/tests/test_make_jobs_e22.py -q
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))

import make_jobs_e22 as mj22


def test_real_list() -> None:
    jobs = mj22.make_jobs()
    assert len(jobs) == 46 + 12
    assert len({j.name for j in jobs}) == len(jobs)
    assert [j.probe for j in jobs[:4]] == [True] * 4 and not any(j.probe for j in jobs[4:])
    assert [j.dataset for j in jobs[:4]] == ["aqs_pm25", "aqs_pm25", "aurn_pm25", "aurn_pm25"]
    aqs = sorted(j.deploy for j in jobs if j.dataset == "aqs_pm25")
    aurn = sorted(j.deploy for j in jobs if j.dataset == "aurn_pm25")
    assert aqs == list(range(1000, 1046)) and aurn == list(range(1000, 1012))
    line = jobs[0].line()
    jid, cls, cmd = line.split("\t")
    assert jid == "e22deep_y2024_aqs_pm25_cluster_1000_1001" and cls == "e22deep_aqs_pm25"
    assert "--out-dir runs/e22_deep/y2024/aqs_pm25_cluster_1000_1001 " in cmd
    assert "--splits-dir splits/e17_conf_y2024_fam --data-dir data_e17/y2024 --fold-by mask" in cmd
    assert " ${POOL_RESUME:-} && .venv/bin/python -I cloud/check_chunk_e17deep.py " in cmd
    assert cmd.endswith("&& .venv/bin/python -I code/e22_deep_conf.py check-graph --out-dir "
                        "runs/e22_deep/y2024/aqs_pm25_cluster_1000_1001 --dataset aqs_pm25")
    au = next(j for j in jobs if j.dataset == "aurn_pm25")
    assert au.out_dir == "runs/e22_deep/aurn2024/aurn_pm25_cluster_1000_1001"
    assert "--splits-dir splits/e17_conf_aurn2024_fam --data-dir data_e17/aurn2024" in au.command()


def test_limit_and_write(tmp_path: Path) -> None:
    out = tmp_path / "jobs.txt"
    assert mj22.main(["--out", str(out), "--limit-per-cell", "1", "--out-root", "runs/_x"]) == 0
    lines = out.read_text().splitlines()
    assert len(lines) == 2 and all(len(x.split("\t")) == 3 for x in lines)
    assert mj22.main(["--out", str(out), "--limit-per-cell", "0"]) == 2


def test_split_mismatch(tmp_path: Path) -> None:
    src = ROOT / "splits" / "e17_conf_aurn2024_fam"
    dst = tmp_path / "splits" / "e17_conf_aurn2024_fam"
    dst.mkdir(parents=True)
    for name in ("meta.json", "admin_units.csv"):
        shutil.copy(src / name, dst / name)
    meta = json.loads((src / "meta.json").read_text())
    (dst / meta["datasets"]["aurn_pm25"]["npz"]).write_bytes(b"")
    assert mj22.cell_range("aurn2024", tmp_path) == (1000, 1012)
    meta["datasets"]["aurn_pm25"]["n_kept"] = 11
    (dst / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        mj22.cell_range("aurn2024", tmp_path)
