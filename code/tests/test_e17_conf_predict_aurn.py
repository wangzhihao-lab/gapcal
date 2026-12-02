"""Tests of code/e17_conf_predict_aurn.py.

1. run_predict runs with e13_admin_predict.ADMIN_DATASETS set to ("aurn_pm25",) and restores it afterwards (checked
   by replacing _compute with a probe that records the constant and then raises).
2. compare_rows on AURN rows: an AQS row that differs does not count; one changed AURN cell is found.
3. The existing acceptance run (runs/_e17_conf_predict_aurn_accept_*/accept.txt, skipped if absent) says PASS.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_conf_predict_aurn.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e13_admin_predict as eap
import e17_conf_predict as cp
import e17_conf_predict_aurn as cpa


def test_run_predict_sets_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, ...]] = []

    def probe(*_args: object, **_kw: object) -> None:
        seen.append(eap.ADMIN_DATASETS)
        raise RuntimeError("probe")

    monkeypatch.setattr(cpa, "_compute", probe)
    before = eap.ADMIN_DATASETS
    out = cp.Outputs(tmp_path / "a.md", tmp_path / "a.csv", tmp_path / "a.sha256")
    with pytest.raises(RuntimeError, match="probe"):
        cpa.run_predict("x", tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, out=out, command="c")
    assert seen == [("aurn_pm25",)] and eap.ADMIN_DATASETS == before


def _write(path: Path, rows: list[list[str]]) -> None:
    head = "dataset,deploy,unit_type,unit_id,base,pred_loo_global_sc\n"
    path.write_text(head + "".join(",".join(r) + "\n" for r in rows))


def test_compare_rows_aurn(tmp_path: Path) -> None:
    a1 = ["aurn_pm25", "1000", "region", "Eastern", "krg", "0.900000"]
    ref, new = tmp_path / "ref.csv", tmp_path / "new.csv"
    _write(ref, [["aqs_pm25", "1000", "state", "01", "krg", "0.5"], a1])
    _write(new, [["aqs_pm25", "1000", "state", "01", "krg", "0.6"], a1])
    r = cp.compare_rows(new, ref, dataset=cpa.DATASET)
    assert r["text_equal"] and r["n_new"] == 1
    _write(new, [a1[:-1] + ["0.900001"]])
    r = cp.compare_rows(new, ref, dataset=cpa.DATASET)
    assert not r["text_equal"] and r["n_cells_differ"] == 1


def test_acceptance_record() -> None:
    runs = sorted((ROOT / "runs").glob("_e17_conf_predict_aurn_accept_*/accept.txt"))
    if not runs:
        pytest.skip("no acceptance run yet")
    assert runs[-1].read_text().startswith("acceptance PASS")
