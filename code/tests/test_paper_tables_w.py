"""Tests of code/paper_tables_w.py on stand-in E18_family tables (and the real evidence files where they exist).

1. frame: the four rules read from sections 8 (identity_W, <rule>@pairs) and 6 (identity_E); a residual, a broken
   sum or a missing value fails.
2. build on stand-ins: the three files are written; the main table has the three networks in order with K read from
   the md, four rows each, signs in math mode; the supplement has six groups, both predictors and the asterisk.
3. The real evidence files (skipped when section 8 is absent): build into a temporary directory passes its checks.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_paper_tables_w.py -q

"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import paper_tables_v3b as v3b
import paper_tables_w as pw

EVID = ROOT / "evidence"
KS = {"aqi437_2023": 39, "aqs_pm25_2023": 43, "aurn_pm25_2023": 11, "aqs_pm25_y2024": 45, "aqs_pm25_y2022": 41,
      "aurn_pm25_aurn2024": 11}


def fake_fam(k: int, bad: str | None = None) -> pd.DataFrame:
    """Stand-in E18_family rows; bad in (None, residual, sum, missing) breaks mstar@pairs on KRG."""
    rows: list[dict[str, object]] = []
    for base in ("krg", "lr"):
        for i, r in enumerate(pw.ROWS):
            lbar, eps, om = 0.92 + 0.001 * i, 0.03 - 0.01 * i, -0.0005
            a = lbar - eps + om
            broken = base == "krg" and r.name == "mstar@pairs"
            vals = [lbar, eps, om, a + (1e-6 if bad == "sum" and broken else 0.0),
                    1e-6 if bad == "residual" and broken else 0.0]
            for stat, v in zip(r.stats, vals, strict=True):
                if bad == "missing" and broken and stat == "eps_bar":
                    continue
                rows.append({"section": r.section, "base": base, "quantity": r.quantity, "name": r.name,
                             "stat": stat, "value": v})
        rows.append({"section": 5, "base": base, "quantity": "pac_rank", "name": "fam_pac_t", "stat": f"m=3,K={k}",
                     "value": 0.9})
        rows.append({"section": 5, "base": base, "quantity": "row", "name": "fam_pac_t", "stat": "n_deploy",
                     "value": k + 1})
    return pd.DataFrame(rows)


def _write(evid: Path, bad: str | None = None) -> None:
    evid.mkdir(parents=True, exist_ok=True)
    for lb in v3b.LABELS:
        fake_fam(KS[lb.label], bad if lb.label == "aqi437_2023" else None).to_csv(
            evid / f"E18_family_{lb.label}.csv", index=False)
        (evid / f"E18_family_{lb.label}.md").write_text(f"# x\n\nK+1 = {KS[lb.label] + 1} administrative units\n", encoding="utf-8")


def test_frame_reads_both_sections() -> None:
    fams = {lb.label: fake_fam(KS[lb.label]) for lb in v3b.LABELS}
    acc, checks = pw.frame(fams)
    assert len(acc) == 6 * 2 * 4 * 5
    assert set(acc["name"]) == {"scpb@pairs", "mstar@pairs", "hcp", "gw"}
    assert set(acc[acc["name"].str.contains("@")]["section"]) == {8}
    assert set(acc[~acc["name"].str.contains("@")]["section"]) == {6}
    assert "max |residual| 0" in checks[0]


@pytest.mark.parametrize("bad", ["residual", "sum", "missing"])
def test_frame_fails(bad: str) -> None:
    fams = {lb.label: fake_fam(KS[lb.label], bad if lb.label == "aqi437_2023" else None) for lb in v3b.LABELS}
    with pytest.raises(pw.SelfCheckError):
        pw.frame(fams)


def test_build_stand_in(tmp_path: Path) -> None:
    evid, out = tmp_path / "evidence", tmp_path / "out"
    _write(evid)
    pw.build(evid, out, "cmd")
    assert sorted(p.name for p in out.iterdir()) == sorted(pw.OUTPUTS)
    main = (out / "tab_accounting_w.tex").read_text(encoding="utf-8")
    groups = [ln for ln in main.splitlines() if ln.startswith(r"\multicolumn{6}")]
    assert groups == [r"\multicolumn{6}{@{}l}{AQI-437 (cities, $K=39$)} \\",
                      r"\multicolumn{6}{@{}l}{AQS 2024 (states, $K=45$)} \\",
                      r"\multicolumn{6}{@{}l}{AURN 2024 (regions, $K=11$)} \\"]
    body = [ln for ln in main.splitlines() if " % " in ln and "&" in ln]
    assert len(body) == 12
    assert body[0] == r"Split CP & readings & 92.00 & $+3.00$ & $-0.05$ & 88.95 \\ % aqi437_2023 scpb@pairs"
    assert body[3].startswith(r"\GapCal{}-RW & regions & ") and body[3].endswith("% aqi437_2023 gw")
    assert main.count(r"\addlinespace") == 2
    sup = (out / "tab_accounting_w_all.tex").read_text(encoding="utf-8")
    assert sup.count(r"\multicolumn{10}") == 6 and "AQS 2022$^{\\ast}$ (states, $K=41$)" in sup
    assert "AQI-437 (cities, $K=39$)" in sup
    assert len([ln for ln in sup.splitlines() if " % " in ln and "&" in ln]) == 24
    csv = pd.read_csv(out / "accounting_w.csv")
    assert len(csv) == 240


def test_build_writes_nothing_on_failure(tmp_path: Path) -> None:
    evid, out = tmp_path / "evidence", tmp_path / "out"
    _write(evid, bad="residual")
    with pytest.raises(pw.SelfCheckError):
        pw.build(evid, out, "cmd")
    assert not out.exists()


def _real_has_section8() -> bool:
    p = EVID / "E18_family_aqi437_2023.csv"
    return p.is_file() and bool((pd.read_csv(p)["section"].astype(str) == "8").any())


@pytest.mark.skipif(not _real_has_section8(), reason="evidence files without section 8")
def test_build_real(tmp_path: Path) -> None:
    checks = pw.build(EVID, tmp_path, "cmd")
    assert checks[0].startswith("48 rule rows")
    main = (tmp_path / "tab_accounting_w.tex").read_text(encoding="utf-8")
    assert "AQI-437 (cities, $K=39$)" in main and "AURN 2024 (regions, $K=11$)" in main
