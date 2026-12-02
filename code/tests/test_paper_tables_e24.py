"""Tests of code/paper_tables_e24.py on small fake inputs in tmp_path.

1. Nominal rule: mean >= 89% and upper end of the t 95% interval >= 90% (both needed); bold follows it.
2. Formatting: two-decimal rank correlations with the minus sign in math mode; "0.00" for values that round to 0.
3. Scale-index table: rows in the fixed order, cells "kriging / linear"; a missing predictor is a self-check error.
4. Months table on three fake deployments per column. Coverages per deployment (the same in every column):
   GapCal 0.90, 0.92, 0.91 -> mean 91.0, sd 0.01, upper 0.91 + 4.303 * 0.01 / sqrt(3) = 0.935 -> bold;
   GapCal-RW 0.86, 0.90, 0.88 -> mean 88.0 (< 89) -> not bold; HCP-R 0.89, 0.89, 0.89 -> mean 89.0, upper
   0.89 < 0.90 -> not bold; split CP 0.70, 0.75, 0.80 -> 75.0. Row order: Split CP, HCP-R, GapCal-RW, GapCal in
   each panel. column_stats gives the t interval (lower end 0.88 - 4.303 * 0.02 / sqrt(3) for GapCal-RW).
   Lag columns: present only when L_b4 and L_b6 both hold all deployment directories.
5. Self-checks: wrong rule in e20_time.json, a failure row, a test block in another month than its header,
   a missing method (HCP-R, GapCal-RW); read_variants differing from read_group; main writes nothing then (exit 3).
6. read_variants on the three variants of read_group equals read_group (the fake files and, when present, one
   column of the project's runs).

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_paper_tables_e24.py -q -p no:cacheprovider
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "e23_eea" / "R_b2" / "eea2024" / "e17fam"
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import paper_tables_e24 as pt

COVS = {"gam_t_global_f01": (0.90, 0.92, 0.91), "hcp_jk": (0.89, 0.89, 0.89), "loo_global_sc": (0.70, 0.75, 0.80),
        "gam_t_global_f01_gw": (0.86, 0.90, 0.88)}
N_DEP = 3
TARGET_COLUMNS = ["dataset", "scheme", "deploy", "sensor", "base", "variant", "cov", "width", "is", "n_pairs"]


def write_deployment(d: Path, i: int, rule: str, block: int, variants: tuple[str, ...] = tuple(COVS),
                     failure: bool = False) -> None:
    """One fake deployment directory: targets.csv (two sensors per method), e20_time.json, failures.csv."""
    d.mkdir(parents=True)
    with (d / "targets.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(TARGET_COLUMNS)
        for base in ("krg", "lr"):
            for v in variants:
                # two sensors with the same coverage, and one without valid pairs (skipped by read_group)
                w.writerow(["eea", "cluster", 1000 + i, 0, base, v, COVS[v][i], 1.0, 2.0, 10])
                w.writerow(["eea", "cluster", 1000 + i, 1, base, v, COVS[v][i], 1.0, 2.0, 30])
                w.writerow(["eea", "cluster", 1000 + i, 2, base, v, "", "", "", 0])
    (d / "e20_time.json").write_text(json.dumps({"rule": rule, "block": block}), encoding="utf-8")
    rows = "dataset,scheme,deploy,error\n" + ("eea,cluster,1000,boom\n" if failure else "")
    (d / "failures.csv").write_text(rows, encoding="utf-8")


def make_column(root: Path, rule: str, block: int, n: int = N_DEP) -> Path:
    """n deployment directories of one rule and block under root/<rule>_b<block>/eea2024/e17fam."""
    base = root / f"{rule}_b{block}" / "eea2024" / "e17fam"
    for i in range(n):
        write_deployment(base / f"eea_cluster_{1000 + i}", i, rule, block)
    return base


def make_runs(tmp_path: Path, lag_blocks: tuple[int, ...] = ()) -> tuple[Path, Path]:
    """Rule R blocks 2..6 and the given rule L blocks."""
    runs, lag = tmp_path / "runs", tmp_path / "lag"
    for b in range(2, 7):
        make_column(runs, "R", b)
    for b in lag_blocks:
        make_column(lag, "L", b)
    return runs, lag


def table_rows(text: str) -> dict[str, list[list[str]]]:
    """Method name -> cells of its rows (kriging first), from the generated tabular."""
    out: dict[str, list[list[str]]] = {}
    for line in text.splitlines():
        if line.startswith(("%", "Method", " &")) or "&" not in line:
            continue
        body = line.split(r" \\")[0]
        name, *cells = [c.strip() for c in body.split("&")]
        out.setdefault(name, []).append(cells)
    return out


def test_nominal_rule() -> None:
    assert pt.is_nominal(0.89, 0.90)
    assert not pt.is_nominal(0.8899, 0.95)
    assert not pt.is_nominal(0.95, 0.8999)
    assert pt.fmt_cov(0.9158, 0.93) == r"\textbf{91.6}"
    assert pt.fmt_cov(0.8746, 0.93) == "87.5"
    assert pt.fmt_cov(0.91, 0.8999) == "91.0"


def test_fmt_rho() -> None:
    assert pt.fmt_rho(-0.857708) == "$-0.86$"
    assert pt.fmt_rho(0.0533597) == "0.05"
    assert pt.fmt_rho(-0.001) == "0.00"
    assert pt.fmt_rho(0.948617) == "0.95"


def scale_csv(path: Path, drop: tuple[str, str] | None = None) -> Path:
    """A fake E24_scale_index.csv; data set k has correlations -0.1 * k (prediction) and so on."""
    cols = ["data", "base", "n", "rho_pred_vs_split_cov", "rho_C_vs_split_cov", "rho_C_vs_gain"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for k, data in enumerate(pt.SCALE_ROWS):
            for j, base in enumerate(("krg", "lr")):
                if drop == (data, base):
                    continue
                w.writerow([data, base, 10 + k, 0.1 * k + 0.01 * j, -0.5 - 0.1 * k, 0.9 + 0.01 * j])
    return path


def test_scale_index_table(tmp_path: Path) -> None:
    rows = pt.read_scale_csv(scale_csv(tmp_path / "s.csv"))
    text = pt.scale_index_table(rows, "2026-01-01 00:00:00", "s.csv")
    assert text.splitlines()[0] == "% generated 2026-01-01 00:00:00 by: code/paper_tables_e24.py"
    body = [ln for ln in text.splitlines() if ln.startswith(pt.SCALE_ROWS)]
    assert [ln.split(" & ")[0] for ln in body] == list(pt.SCALE_ROWS)
    assert body[0] == r"EEA 2024 & 10 & 0.00 / 0.01 & $-0.50$ / $-0.50$ \\"
    assert body[2] == r"AQS 2024 & 12 & 0.20 / 0.21 & $-0.70$ / $-0.70$ \\"
    with pytest.raises(pt.SelfCheckError):
        pt.read_scale_csv(scale_csv(tmp_path / "t.csv", drop=("AURN 2024", "lr")))


def test_months_without_lag(tmp_path: Path) -> None:
    runs, lag = make_runs(tmp_path, lag_blocks=(4,))  # L_b6 missing: no lag columns
    text, with_lag = pt.months_table(runs, lag, "2026-01-01 00:00:00", expected=N_DEP)
    assert not with_lag
    assert text.splitlines()[0] == "% generated 2026-01-01 00:00:00 by: code/paper_tables_e24.py"
    assert "are left out" in text
    assert r"\begin{tabular}{@{}l*{5}{r}@{}}" in text
    assert r"Method & Aug. & Sep. & Oct. & Nov. & Dec. \\" in text
    assert "3 mo." not in text.split(r"\begin{tabular}")[1]
    rows = table_rows(text)
    assert rows[r"\GapCal{}"] == [[r"\textbf{91.0}"] * 5] * 2
    assert rows[r"\GapCal{}-RW"] == [["88.0"] * 5] * 2
    assert rows[r"HCP-R$^{\dagger}$"] == [["89.0"] * 5] * 2
    assert rows["Split CP"] == [["75.0"] * 5] * 2
    names = [ln.split(" & ")[0] for ln in text.splitlines() if ln.endswith(tuple(f"% {v}" for v in COVS))]
    assert names == ["Split CP", r"HCP-R$^{\dagger}$", r"\GapCal{}-RW", r"\GapCal{}"] * 2
    assert "% gam_t_global_f01_gw" in text and "GapCal-RW = gam_t_global_f01_gw" in text


def test_months_with_lag(tmp_path: Path) -> None:
    runs, lag = make_runs(tmp_path, lag_blocks=(4, 6))
    text, with_lag = pt.months_table(runs, lag, "2026-01-01 00:00:00", expected=N_DEP)
    assert with_lag
    assert "rule L: calibrated once on block 1" in text
    assert r"\begin{tabular}{@{}l*{7}{r}@{}}" in text
    assert r"Method & Aug. & Sep. & Oct. & Nov. & Dec. & 3 mo. & 5 mo. \\" in text
    assert r"\cmidrule(lr){2-6} \cmidrule(lr){7-8}" in text
    assert table_rows(text)[r"\GapCal{}"][1] == [r"\textbf{91.0}"] * 7


def test_incomplete_lag_is_left_out(tmp_path: Path) -> None:
    runs, lag = make_runs(tmp_path, lag_blocks=(4,))
    make_column(lag, "L", 6, n=N_DEP - 1)  # a job still running
    _text, with_lag = pt.months_table(runs, lag, "t", expected=N_DEP)
    assert not with_lag


def test_self_checks(tmp_path: Path) -> None:
    runs, lag = make_runs(tmp_path)
    info = runs / "R_b3" / "eea2024" / "e17fam" / "eea_cluster_1000" / "e20_time.json"
    info.write_text(json.dumps({"rule": "L", "block": 3}), encoding="utf-8")
    with pytest.raises(pt.SelfCheckError, match="rule L"):
        pt.months_table(runs, lag, "t", expected=N_DEP)

    runs2, lag2 = make_runs(tmp_path / "b")
    bad = runs2 / "R_b5" / "eea2024" / "e17fam" / "eea_cluster_1001" / "failures.csv"
    bad.write_text("dataset,scheme,deploy,error\neea,cluster,1001,boom\n", encoding="utf-8")
    with pytest.raises(pt.SelfCheckError, match="failed"):
        pt.months_table(runs2, lag2, "t", expected=N_DEP)

    runs4, lag4 = make_runs(tmp_path / "d")
    info4 = runs4 / "R_b4" / "eea2024" / "e17fam" / "eea_cluster_1000" / "e20_time.json"
    dep = {"dates_utc": {"test": ["2024-11-01T00:00Z", "2024-11-30T23:00Z"]}}
    info4.write_text(json.dumps({"rule": "R", "block": 4, "deployments": {"x": dep}}), encoding="utf-8")
    with pytest.raises(pt.SelfCheckError, match="expected month 10"):
        pt.months_table(runs4, lag4, "t", expected=N_DEP)
    dep["dates_utc"]["test"][0] = "2024-10-01T12:00Z"
    info4.write_text(json.dumps({"rule": "R", "block": 4, "deployments": {"x": dep}}), encoding="utf-8")
    pt.months_table(runs4, lag4, "t", expected=N_DEP)

    runs3, lag3 = make_runs(tmp_path / "c")
    d = runs3 / "R_b6" / "eea2024" / "e17fam" / "eea_cluster_1002"
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    write_deployment(d, 2, "R", 6, variants=("gam_t_global_f01", "loo_global_sc"))  # HCP-R missing
    with pytest.raises(pt.SelfCheckError, match="hcp_jk"):
        pt.months_table(runs3, lag3, "t", expected=N_DEP)

    out = tmp_path / "out"
    code = pt.main(["--scale-csv", str(scale_csv(tmp_path / "s.csv")), "--runs-root", str(runs3), "--lag-root",
                    str(lag3), "--out-dir", str(out), "--expected", str(N_DEP)])
    assert code == 3 and not out.exists()


def test_main_writes_both(tmp_path: Path) -> None:
    runs, lag = make_runs(tmp_path)
    # the countries table needs the deploy.csv files of the frozen-rule outputs and the report csv
    for k in range(len(pt.COUNTRIES)):
        d = runs / "eea2024" / "e17fam" / f"eea_cluster_{1000 + k}"
        d.mkdir(parents=True)
        (d / "deploy.csv").write_text(f"dataset,scheme,deploy,n_unobserved\neea,cluster,{1000 + k},{5 + k}\n",
                                      encoding="utf-8")
    out = tmp_path / "out"
    code = pt.main(["--scale-csv", str(scale_csv(tmp_path / "s.csv")), "--report-csv",
                    str(country_csv(tmp_path / "r.csv")), "--runs-root", str(runs), "--lag-root", str(lag),
                    "--out-dir", str(out), "--expected", str(N_DEP)])
    assert code == 0
    for name in ("tab_eea_scale_index.tex", "tab_eea_months.tex", "tab_eea_countries.tex"):
        first = (out / name).read_text(encoding="utf-8").splitlines()[0]
        assert first.startswith("% generated ") and first.endswith(" by: code/paper_tables_e24.py")


def country_csv(path: Path, drop_metric: str | None = None) -> Path:
    """A fake report csv with the `country` rows of one year and predictor; coverage 0.5 + 0.01 * index."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["entry", "year", "split", "base", "source", "method", "score", "predictor", "metric", "value"])
        for k, code in enumerate(sorted(pt.COUNTRIES)):
            for j, (metric, _head) in enumerate(pt.COUNTRY_COLS):
                if metric == drop_metric and code == "AT":
                    continue
                w.writerow(["country", "eea2024", "admin", "krg", "", code, "", 1000 + k, f"cov|{metric}",
                            0.5 + 0.01 * k + 0.001 * j])
        w.writerow(["country", "eea2025", "admin", "krg", "", "AT", "", 1000, "cov|GapCal", 0.1])
    return path


def test_countries_table(tmp_path: Path) -> None:
    rows = pt.read_country_rows(country_csv(tmp_path / "r.csv"), "eea2024", "krg")
    counts = {1000 + k: 5 + k for k in range(len(pt.COUNTRIES))}
    text = pt.countries_table(rows, counts, "2026-01-01 00:00:00", "r.csv")
    lines = text.splitlines()
    assert lines[0] == "% generated 2026-01-01 00:00:00 by: code/paper_tables_e24.py"
    body = [ln for ln in lines if ln.endswith(tuple(f"% {c} {1000 + k}" for k, c in enumerate(sorted(pt.COUNTRIES))))]
    assert len(body) == len(pt.COUNTRIES)
    assert body[0].startswith("Austria & 5 & 50.0 & 50.1 & 50.2 & 50.3 & 50.4 & 50.5 ")
    names = [ln.split(" & ")[0] for ln in body]
    assert names == sorted(names)
    mean_line = next(ln for ln in lines if ln.startswith("Mean & "))
    assert mean_line.split(" & ")[2] == "61.0"  # mean of 0.5 + 0.01 * k over 23 countries, first column
    with pytest.raises(pt.SelfCheckError):
        pt.countries_table(rows, {}, "2026-01-01 00:00:00", "r.csv")
    with pytest.raises(pt.SelfCheckError):
        pt.read_country_rows(country_csv(tmp_path / "t.csv", drop_metric="GapCal"), "eea2024", "krg")


def test_column_stats_interval(tmp_path: Path) -> None:
    runs, lag = make_runs(tmp_path)
    cols, _with_lag = pt.months_columns(runs, lag, expected=N_DEP)
    stats = pt.column_stats(cols[0], N_DEP)
    mean, lo, hi = stats[("krg", pt.GW_VARIANT)]
    half = 4.302652729911275 * 0.02 / 3 ** 0.5
    assert mean == pytest.approx(0.88) and lo == pytest.approx(0.88 - half) and hi == pytest.approx(0.88 + half)
    assert pt.column_cells(cols[0], N_DEP)[("lr", pt.GW_VARIANT)] == (stats[("lr", pt.GW_VARIANT)][0],
                                                                      stats[("lr", pt.GW_VARIANT)][2])


def test_missing_gw_is_an_error(tmp_path: Path) -> None:
    runs, lag = make_runs(tmp_path)
    d = runs / "R_b3" / "eea2024" / "e17fam" / "eea_cluster_1001"
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    write_deployment(d, 1, "R", 3, variants=("gam_t_global_f01", "loo_global_sc", "hcp_jk"))
    with pytest.raises(pt.SelfCheckError, match="gam_t_global_f01_gw has 2 deployments"):
        pt.months_table(runs, lag, "t", expected=N_DEP)


def test_read_variants_equals_read_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs, lag = make_runs(tmp_path)
    root = runs / "R_b2" / "eea2024" / "e17fam"
    assert pt._same(pt.read_variants(root, tuple(pt.ic.VARIANTS)), pt.ic.read_group(root))
    assert set(pt.read_variants(root, (pt.GW_VARIANT,))) == {("krg", pt.GW_VARIANT), ("lr", pt.GW_VARIANT)}
    real = pt.ic.read_group

    def shifted(r: Path) -> pt.GroupData:
        out = real(r)
        out[("krg", "hcp_jk")][1000]["cov"] += 1e-15
        return out

    monkeypatch.setattr(pt.ic, "read_group", shifted)
    with pytest.raises(pt.SelfCheckError, match="read_variants differs"):
        pt.months_table(runs, lag, "t", expected=N_DEP)


@pytest.mark.skipif(not RUNS.is_dir(), reason="no EEA rule-R runs")
def test_read_variants_real_column() -> None:
    data = pt.read_variants(RUNS, tuple(pt.ic.VARIANTS))
    assert pt._same(data, pt.ic.read_group(RUNS))
    gw = pt.read_variants(RUNS, (pt.GW_VARIANT,))
    assert {len(c) for c in gw.values()} == {pt.N_COUNTRIES}
