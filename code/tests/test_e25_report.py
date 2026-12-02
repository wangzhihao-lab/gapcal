"""Tests of code/e25_report.py on small synthetic inputs, plus one smoke test on the project's files.

1. Settings: 17 lines (13 frozen, 4 rule R), unique keys, the six administrative blocks bootstrapped under E19's
   block names.
2. Acceptance: pool log (one start and "attempt 1 exit 0" per job, last count), reproduction file, check file (gates
   on the command lines, deployment counts, the superseded first pass), deploy.csv scan; each catches a bad input.
3. record: nominal_and_sharper only when nominal, judged and the ratio's upper end below 1; pooled coverage = sum n
   cov / sum n inside its bootstrap interval; a missing deployment is a problem; rule R paired difference.
4. same_written; csv_frame and report_md (boolean column, "none" without a hit); main refuses underscore inputs.
5. Smoke (skipped without the run directories): AURN 2024 regions, GapCal equal to cells_admin.csv.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e25_report.py -q

"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import e25_report as m
import paper_tables_v3 as v3

ROOT = CODE.parent
NAN = float("nan")


def rows(source: str, method: str, covs: list[float], is_: list[float], n: float = 1000.0,
         deploys: list[int] | None = None) -> pd.DataFrame:
    """Per-deployment rows in the vo.COLUMNS layout (+ split admin)."""
    deps = deploys if deploys is not None else list(range(1000, 1000 + len(covs)))
    k = len(covs)
    return pd.DataFrame({"dataset": ["aqs_pm25"] * k, "scheme": ["cluster"] * k, "base": ["krg"] * k,
                         "source": [source] * k, "method": [method] * k, "score": ["abs"] * k,
                         "predictor": ["krg"] * k, "deploy": deps, "cov": covs, "loc_all": [NAN] * k,
                         "width": [10.0] * k, "inf_pairs": [0.0] * k, "is": is_, "is_mean": is_,
                         "n_pairs": [n + 10 * i for i in range(k)], "n_times": [NAN] * k, "split": ["admin"] * k})


SET = m.SETTINGS[3]  # AQS 2024 states, frozen


# ----------------------------------------------------------------------------- 1. settings


def test_settings() -> None:
    keys = [s.key for s in m.SETTINGS]
    assert len(keys) == 17 == len(set(keys))
    assert sum(s.protocol == m.FROZEN for s in m.SETTINGS) == 13
    assert [s.key for s in m.SETTINGS if s.protocol == m.ROLL] == ["aqs_2024_R", "aqs_2022_R", "aurn_2024_R",
                                                                   "eea2024_R"]
    names = {b.key: b.name for b in v3.BLOCKS}
    for s in m.SETTINGS:
        if s.protocol == m.FROZEN and s.split == "admin" and s.table_set in names:
            assert s.e19_label == names[s.table_set] and s.n_expected == next(
                b.n_expected for b in v3.BLOCKS if b.key == s.table_set)
    assert {s.split for s in m.SETTINGS} == {"admin", "cluster", "isolated", "random"}
    assert m.SETTINGS[3].year == "2024" and m.SETTINGS[5].year == "aurn2024" and m.SETTINGS[0].year == "aqi437_2023"


# ----------------------------------------------------------------------------- 2. acceptance


def test_accept_pool(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("a\tc\tcmd --out-dir runs/e25_krigvar/x/krigvar/a\nb\tc\tcmd --out-dir runs/e25_krigvar/x/krigvar/b\n")
    log = tmp_path / "pool.out"
    good = ["01:00:00 start a class c attempt 1 est 1 GB; running 1", "01:00:05 a attempt 1 exit 0 (5 s), peak 1 MB",
            "01:00:05 start b class c attempt 1 est 1 GB; running 1", "01:00:09 b attempt 1 exit 0 (4 s), peak 1 MB",
            "2026-11-18T04:17:55-0800 total 2 succeeded 2 failed 0 not finished 0"]
    log.write_text("\n".join(good) + "\n")
    lines, probs = m.accept_pool(jobs, log)
    assert not probs and "2 entries" in lines[0]
    log.write_text("\n".join([*good[:3], "01:00:09 b attempt 1 exit 1 (4 s)", "01:00:10 start b class c attempt 2 est",
                              "01:00:19 b attempt 2 exit 0 (4 s)", good[4]]) + "\n")
    assert len(m.accept_pool(jobs, log)[1]) == 1
    log.write_text("\n".join([*good[:4], "x total 2 succeeded 1 failed 1 not finished 0"]) + "\n")
    assert any("last count" in p for p in m.accept_pool(jobs, log)[1])


def test_accept_repro(tmp_path: Path) -> None:
    jobs = ("j1", "j2")
    body = [f"SAME\t{j}\t3 files byte-identical (deploy.csv, metrics.csv, sites.csv); not compared: config.json"
            for j in jobs] + ["2 of 2 jobs reproduce; 0 do not", ""] + [f"cmp identical d/{i}" for i in range(6)]
    p = tmp_path / "r.txt"
    p.write_text("\n".join(body) + "\n")
    assert not m.accept_repro(p, jobs)[1]
    p.write_text("\n".join([*body[:-1], "cmp DIFFER d/5"]) + "\n")
    assert m.accept_repro(p, jobs)[1]
    p.write_text("\n".join([body[0].replace("SAME", "DIFFER"), *body[1:]]) + "\n")
    assert m.accept_repro(p, jobs)[1]


def _check_file(path: Path, q0_dev: str = "1e-5", bad_first_pass: bool = False) -> None:
    out = []
    for label, kind, gate, n in m.required_checks():
        out.append(f"=== {label}")
        if kind == "xcheck":
            q = q0_dev if gate == 1e-5 else "1e-9"
            out += [f"$ py code/e25_krigvar.py xcheck --krigvar k --ref r --cheap c --q0-rtol {q} --mae-atol 1e-12",
                    "aqs_pm25 cluster #1000: ... -> OK",
                    f"{n} deployments; largest q0 rel diff 4.00e-10; largest |mae_krg diff| 1.00e-15 -> OK", "exit 0"]
        else:
            out += ["$ py code/e20_timeorder.py check k r", "rule R block 2: 2 directories",
                    *[f"aqs_pm25|cluster|{1000 + i}: n_cal 400, n_val 100, n_test 400" for i in range(n)], "OK",
                    "exit 0"]
    for label in m.SUPERSEDED:
        line = ("aqs_pm25 cluster #1001: targets same, pairs per target same, n_test DIFFER, q0 max rel diff 1.00e-10;"
                " cheap targets same, n_test_pairs same, |mae_krg diff| 0.00e+00 -> FAIL")
        if bad_first_pass:
            line = line.replace("targets same, pairs", "targets DIFFER, pairs", 1)
        out += [f"=== {label}", "$ py xcheck", line,
                "1 deployments; largest q0 rel diff 1.0e-10; largest |mae_krg diff| 0.0e+00 -> FAIL", "exit 1"]
    path.write_text("\n".join(out) + "\n")


def test_accept_xchecks(tmp_path: Path) -> None:
    p = tmp_path / "x.txt"
    _check_file(p)
    lines, probs = m.accept_xchecks(p)
    assert not probs and "48 items" in lines[0] and "4.00e-10" in lines[1]
    _check_file(p, q0_dev="1e-7")
    assert any("xcheck frozen dev" in x for x in m.accept_xchecks(p)[1])
    _check_file(p, bad_first_pass=True)
    assert any("first pass" in x for x in m.accept_xchecks(p)[1])
    text = p.read_text().replace("=== e20 check R_b3 y2022\n$ py code/e20_timeorder.py check k r\n", "=== other\n", 1)
    p.write_text(text)
    assert any("e20 check R_b3 y2022" in x for x in m.accept_xchecks(p)[1])


def test_accept_deploys(tmp_path: Path) -> None:
    root = tmp_path / "runs/e25_krigvar"
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("a\tc\tcmd --out-dir runs/e25_krigvar/x/krigvar/a && check\n")
    d = root / "x/krigvar/a"
    d.mkdir(parents=True)
    good = pd.DataFrame({"deploy": [1000, 1001], "pred_check": ["identical"] * 2, "n_var_negative": [0, 0],
                         "cov_source": ["runs/e17_conf/y2024/cheap/a/deploy.csv"] * 2})
    good.to_csv(d / "deploy.csv", index=False)
    lines, probs = m.accept_deploys(root, jobs, tmp_path)
    assert not probs and "2 deployments in all" in lines[0]
    good.assign(cov_source=["local", "x"]).to_csv(d / "deploy.csv", index=False)
    assert m.accept_deploys(root, jobs, tmp_path)[1]
    good.assign(pred_check=["identical", "differ"]).to_csv(d / "deploy.csv", index=False)
    assert m.accept_deploys(root, jobs, tmp_path)[1]
    good.to_csv(d / "deploy.csv", index=False)
    (d / "failures.csv").write_text("deploy\n1000\n")
    assert m.accept_deploys(root, jobs, tmp_path)[1]


# ----------------------------------------------------------------------------- 3. record


def test_record_nominal_and_sharper() -> None:
    g = rows("e17fam", "gam_t_global_f01", [0.92, 0.91, 0.93, 0.90, 0.94], [50.0, 52.0, 48.0, 51.0, 49.0])
    k = rows(m.K_GROUP, "krig_int", [0.95, 0.93, 0.96, 0.92, 0.94], [45.0, 46.0, 44.0, 47.0, 43.0])
    rs = m.Rows(k, g, set(), list(range(1000, 1005)))
    rec, gap, probs = m.record(SET, rs, 500)
    assert not probs and rec["nominal"] == 1.0 and rec["judged"] == 1.0 and rec["ratio_hi"] < 1.0
    assert rec["nominal_and_sharper"] == 1.0 and gap["ratio_gm"] == 1.0
    n = k["n_pairs"].to_numpy()
    assert math.isclose(rec["cov_pooled"], float((n * k["cov"]).sum() / n.sum()), rel_tol=1e-12)
    assert rec["cov_pooled_lo"] <= rec["cov_pooled"] <= rec["cov_pooled_hi"]
    assert rec["inf_share"] == 0.0 and rec["share_ge90"] == 1.0 and rec["below85"] == 0.0
    assert rec["boot_b"] == 500.0 and rec["boot_seed"] == float(m.e19.seed_of(SET.e19_label, "krg"))
    wide = rows(m.K_GROUP, "krig_int", [0.95, 0.93, 0.96, 0.92, 0.94], [55.0, 56.0, 54.0, 57.0, 53.0])
    assert m.record(SET, m.Rows(wide, g, set(), list(range(1000, 1005))), 200)[0]["nominal_and_sharper"] == 0.0
    low = rows(m.K_GROUP, "krig_int", [0.80, 0.82, 0.84, 0.81, 0.83], [45.0, 46.0, 44.0, 47.0, 43.0])
    r_low = m.record(SET, m.Rows(low, g, set(), list(range(1000, 1005))), 200)[0]
    assert r_low["nominal"] == 0.0 and r_low["nominal_and_sharper"] == 0.0 and r_low["below85"] == 1.0
    short = k[k["deploy"] != 1004]
    probs = m.record(SET, m.Rows(short, g, set(), list(range(1000, 1005))), 200)[2]
    assert any("kriging interval has deployments [1004]" in p for p in probs)


def test_record_rule_r_diff() -> None:
    s = next(x for x in m.SETTINGS if x.key == "aqs_2024_R")
    g = rows("e17fam", "gam_t_global_f01", [0.92, 0.91, 0.93], [50.0, 52.0, 48.0])
    k = rows(m.K_GROUP, "krig_int", [0.90, 0.88, 0.89], [45.0, 46.0, 44.0])
    kf = rows(m.K_GROUP, "krig_int", [0.91, 0.90, 0.90], [45.0, 46.0, 44.0])
    rec, gap, probs = m.record(s, m.Rows(k, g, set(), [1000, 1001, 1002], kf, g, [1000, 1001, 1002]), 200)
    assert not probs and math.isclose(rec["diff_pp"], 100.0 * np.mean([-0.01, -0.02, -0.01]), rel_tol=1e-9)
    assert rec["diff_n"] == 3.0 and gap["diff_pp"] == 0.0
    probs = m.record(s, m.Rows(k, g, set(), [1000, 1001, 1002], kf, g, [1000, 1001]), 200)[2]
    assert any("pooled 2 of 3" in p for p in probs)


# ----------------------------------------------------------------------------- 4. helpers and outputs


def test_same_written() -> None:
    assert m.same_written(0.9067884823301634, 0.9067884823)
    assert m.same_written(NAN, "nan") and m.same_written(True, 1.0) and m.same_written(1.0, "True")
    assert not m.same_written(0.5, 0.5001) and not m.same_written(NAN, 0.3)


def _fake_report(hit: bool) -> m.Report:
    rep = m.Report(m.Acceptance({"0a": ["a"], "0b": ["b"], "0c": ["c"], "0d": ["d"]}))
    g = rows("e17fam", "gam_t_global_f01", [0.92, 0.91, 0.93], [50.0, 52.0, 48.0])
    k = rows(m.K_GROUP, "krig_int", [0.95, 0.94, 0.96], [45.0 if hit else 55.0, 46.0 if hit else 56.0, 44.0])
    for s in m.SETTINGS:
        rec, gap, _p = m.record(s, m.Rows(k, g, set(), [1000, 1001, 1002], k if s.protocol == m.ROLL else None,
                                          g if s.protocol == m.ROLL else None), 100)
        rep.records[s.key], rep.gapcal[s.key], rep.n_excluded[s.key] = rec, gap, 0
    rep.checks, rep.reads = ["check line"], ["- read line"]
    return rep


def test_csv_and_md() -> None:
    rep = _fake_report(hit=False)
    f = m.csv_frame(rep)
    assert list(f.columns) == m.CSV_COLUMNS and len(f) == 17
    assert f["nominal_and_sharper"].dtype == bool and not f["nominal_and_sharper"].any()
    assert set(f["gapcal_source"]) == {"e17fam/gam_t_global_f01", "ours/gam_t_global"}
    md = m.report_md(rep, "cmd", "t")
    assert "## 2. Settings with nominal_and_sharper true\n\nnone" in md and md.count("\n| ") == 18
    rep = _fake_report(hit=True)
    md = m.report_md(rep, "cmd", "t")
    assert "- frozen protocol · development data · AQI-437 (cities)" in md and m.csv_frame(rep)["nominal_and_sharper"].all()


def test_main_refuses_underscore_inputs(tmp_path: Path) -> None:
    assert m.main(["--krigvar", "runs/_e25_krigvar_localfit", "--out-dir", str(tmp_path)]) == 2
    assert not list(tmp_path.iterdir())


# ----------------------------------------------------------------------------- 5. smoke


@pytest.mark.skipif(not (ROOT / "runs/e25_krigvar/aurn2024/krigvar").is_dir(), reason="no E25 runs")
def test_smoke_aurn_2024() -> None:
    p = m.Paths().resolved()
    f17 = json.loads(p.frozen17.read_text())
    f23 = json.loads(p.frozen23.read_text())
    s = next(x for x in m.SETTINGS if x.key == "aurn_2024")
    ld = m.load_frozen(s, p, f17, f23)
    rs = m.frozen_rows(s, ld)
    rec, gap, probs = m.record(s, rs, 200)
    assert not probs and rec["n_deploy"] == 12 and rec["inf_share"] == 0.0 and not rs.drop
    ca = pd.read_csv(ROOT / "paper/tables/v3/cells_admin.csv")
    line = ca[(ca["block"] == "aurn_2024") & (ca["base"] == "krg") & (ca["row"] == "gapcal")].iloc[0]
    assert m.same_written(gap["cov_mean"], line["cov_mean"]) and math.isclose(gap["cov_mean"], 0.906788, abs_tol=1e-6)
    assert set(rs.k["source"]) == {m.K_GROUP} and set(rs.k["method"]) == {"krig_int"}
