"""Tests of code/paper_tables_w_eea.py on stand-in E18_family tables (and the real evidence files where they exist).

1. load8 / frame_w / frame_e on eight stand-in network-years: the row counts; a K that disagrees with the expected
   deployments fails.
2. build on stand-ins, with the six-group tables and csv written by the existing code (paper_tables_w.build,
   paper_tables_supp_v3.render_accounting_all, paper_tables_v3b.accounting_frame): the three outputs are written,
   their first six groups equal the old tables, the EEA headings carry asterisk and double dagger, the csv holds both
   tables (rows shared by both marked "w8;all8"). A changed cell of an old table or a changed stored value fails and
   nothing is written.
3. identity_text writes the signs out; claims judges ranges and bounds by their written rounding.
4. months_md: the GapCal-RW cells must equal the row of tab_eea_months.tex; the authors' numbers are compared.
5. The real evidence files (skipped when absent): build passes its checks into a temporary directory; the EEA 2024
   kriging example equals the authors' reading.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_paper_tables_w_eea.py -q -p no:cacheprovider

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

import paper_tables_supp_v3 as supp
import paper_tables_v3b as v3b
import paper_tables_w as pw
import paper_tables_w_eea as m

EVID = ROOT / "evidence"
KS = {lb.label: lb.n_expected - 1 for lb in m.LABELS8}


def fake_fam(k: int, shift: float = 0.0) -> pd.DataFrame:
    """Stand-in E18_family rows with every value build and the numbers read (identities exact)."""
    rows: list[dict[str, object]] = []

    def add(sec: int, base: str, q: str, name: str, stat: str, v: float) -> None:
        rows.append({"section": sec, "base": base, "quantity": q, "name": name, "stat": stat, "value": v})

    for base in ("krg", "lr"):
        for i, name in enumerate(("scpb@pairs", "mstar@pairs")):
            lbar, eps, om = 0.90 + 0.001 * i + shift, 0.05 - 0.052 * i, 0.001
            for stat, v in zip(("l_bar", "eps_bar", "omega", "actual", "residual"),
                               (lbar, eps, om, lbar - eps + om, 0.0), strict=True):
                add(8, base, "identity_W", name, stat, v)
        for i, name in enumerate(v3b.ID_NAMES):
            lbar, eps, om = 0.92 + 0.001 * i + shift, -0.002 + 0.0001 * i, -0.0005
            a = lbar - eps + om
            for stat, v in zip(("mixture_at_threshold", "eps_bar", "delta_own", "actual", "residual"),
                               (lbar, eps, om, a, 0.0), strict=True):
                add(6, base, "identity_E", name, stat, v)
            add(2, base, "avg_cov", name, "value", a)
        for name in ("hcp", "gw"):
            for stat, v in (("margin", 0.01), ("eps_min", 0.004), ("tolerance", 0.016), ("lower_sharp", 0.915),
                            ("actual", 0.92)):
                add(7, base, "sharp", name, stat, v)
        for stat, v in (("pi_min", 0.1), ("g_min", 0.8), ("eps_min", 0.01), ("lower", 0.895), ("actual", 0.905)):
            add(8, base, "bound_W", "mstar@pairs", stat, v)
        add(5, base, "pac_rank", "fam_pac_t", f"m=3,K={k}", 0.9)
        add(5, base, "row", "fam_pac_t", "n_deploy", k + 1)
    return pd.DataFrame(rows)


def write_inputs(tmp: Path, bad_k: bool = False) -> tuple[Path, Path]:
    """Stand-in evidence for the eight labels and the six-group tables written by the existing code."""
    evid, tables = tmp / "evidence", tmp / "tables"
    evid.mkdir(parents=True)
    for j, lb in enumerate(m.LABELS8):
        k = KS[lb.label] + (1 if bad_k and lb.label == "eea2025" else 0)
        fake_fam(k, shift=0.001 * j).to_csv(evid / f"E18_family_{lb.label}.csv", index=False)
        (evid / f"E18_family_{lb.label}.md").write_text(f"# x\n\nK+1 = {k + 1} administrative units\n", encoding="utf-8")
    pw.build(evid, tables, "cmd")  # tab_accounting_w_all.tex, accounting_w.csv of the six labels
    fams = v3b.load_family(evid)
    acc, _chk = v3b.accounting_frame(fams)
    acc.to_csv(tables / "accounting.csv", index=False, float_format="%.17g")
    ks6 = {lb.label: KS[lb.label] for lb in v3b.LABELS}
    (tables / "tab_accounting_all.tex").write_text(v3b._tex(supp.render_accounting_all(acc, ks6), ["% head"]),
                                                   encoding="utf-8")
    return evid, tables


def test_frames_on_eight(tmp_path: Path) -> None:
    evid, _tables = write_inputs(tmp_path)
    fams, ks = m.load8(evid)
    assert ks == KS
    acc_w, chk_w = m.frame_w(fams, m.LABELS8)
    acc_e, chk_e = m.frame_e(fams, m.LABELS8)
    assert len(acc_w) == 8 * 2 * 4 * 5 and len(acc_e) == 8 * 2 * len(v3b.ID_NAMES)
    assert chk_w[0].startswith("weighted table: 64 rule rows") and "112 rows" in chk_e[0]


def test_k_mismatch_fails(tmp_path: Path) -> None:
    evid, _tables = write_inputs(tmp_path, bad_k=True)
    with pytest.raises(m.SelfCheckError, match="eea2025"):
        m.load8(evid)


def test_build_stand_in(tmp_path: Path) -> None:
    evid, tables = write_inputs(tmp_path)
    out = tmp_path / "out"
    checks = m.build(evid, tables, out, "cmd")
    assert sorted(p.name for p in out.iterdir()) == sorted(m.OUTPUTS)
    assert any("equal the first 41 lines" in c for c in checks)
    for new, old in m.OLD_TEX.items():
        a = m.tabular((out / new).read_text(encoding="utf-8"))
        b = m.tabular((tables / old).read_text(encoding="utf-8"))
        assert a[:len(b)] == b and len(a) == len(b) + 2 * 6
    w8 = (out / "tab_accounting_w_all8.tex").read_text(encoding="utf-8")
    assert r"\multicolumn{10}{@{}l}{EEA 2024$^{\ast\ddagger}$ (countries, $K=22$)} \\" in w8
    assert r"AQS 2024$^{\ast}$ (states" in w8 and "second confirmation" in w8
    all8 = (out / "tab_accounting_all8.tex").read_text(encoding="utf-8")
    assert r"\multicolumn{9}{@{}l}{EEA 2025$^{\ast\ddagger}$ (countries, $K=22$)} \\" in all8
    csv = pd.read_csv(out / "accounting_w8.csv")
    assert len(csv) == 8 * 2 * 6 * 5
    assert set(csv[csv["name"].isin(["hcp", "gw"])]["tables"]) == {"w8;all8"}
    assert set(csv[csv["name"].isin(["scpb", "mstar"])]["tables"]) == {"all8"}


@pytest.mark.parametrize("what", ["tex", "csv"])
def test_build_fails_on_changed_old_file(tmp_path: Path, what: str) -> None:
    evid, tables = write_inputs(tmp_path)
    if what == "tex":
        p = tables / "tab_accounting_all.tex"
        text = p.read_text(encoding="utf-8")
        line = next(x for x in text.splitlines() if x.endswith("% aqs_pm25_y2024 gw"))
        p.write_text(text.replace(line, line.replace(" & ", " &  ", 1)), encoding="utf-8")
    else:
        p = tables / "accounting_w.csv"
        d = pd.read_csv(p)
        d.loc[5, "value"] += 1e-9
        d.to_csv(p, index=False, float_format="%.17g")
    out = tmp_path / "out"
    with pytest.raises(m.SelfCheckError):
        m.build(evid, tables, out, "cmd")
    assert not out.exists()
    assert m.main(["build", "--out-dir", str(out), "--evidence", str(evid), "--tables", str(tables)]) == 3
    assert not out.exists()


def test_identity_text_and_claims(tmp_path: Path) -> None:
    assert m.identity_text(81.3735, 90.02, 9.1559, 0.5095) == "81.37 = 90.02 − 9.16 + 0.51"
    assert m.identity_text(90.5005, 90.1934, -0.3103, -0.0032) == "90.50 = 90.19 + 0.31 − 0.00"
    evid, _tables = write_inputs(tmp_path)
    fams, _ks = m.load8(evid)
    d = m.theory_values(fams, m.LABELS8)
    assert d.loc[0, "c1b_term1"] == pytest.approx(0.1 * (90 - 80))
    assert d.loc[0, "c1b_lower_cor"] == pytest.approx(90 - 1.0 - 0.9 * 1.0)
    got = {c[0]: c for c in m.claims(d)}
    assert got["6"][4] is False  # eps_min 0.4 does not round to 0.6
    assert "margin ≥ 0: 32/32" in got["6"][3]
    d.loc[:, "eps_hcp"] = [-0.46 if i == 0 else 0.07 if i == 1 else 0.0 for i in range(len(d))]
    d.loc[:, ["eps_gw", "eps_mstar"]] = 0.0
    assert m.claims(d)[1][4] is True  # -0.46 .. +0.07 is written -0.5 .. +0.1
    md = m.theory_md(fams)
    assert any(x.startswith("| 1 | Split CP") for x in md) and any("Worked example for EEA 2024, kriging" in x for x in md)


def test_months_md(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"base": b, "header": h, "rule": "R", "block": 2, "mean": mean, "lo": mean - 3, "hi": mean + 3,
             "nominal": mean >= 89, "cell": rf"\textbf{{{mean:.1f}}}" if mean >= 89 else f"{mean:.1f}"}
            for b in ("krg", "lr") for h, mean in (("Aug.", 94.32), ("5 mo.", 79.35))]
    monkeypatch.setattr(m, "months_rows", lambda runs, lag: (rows, True))
    row = r"\GapCal{}-RW & \textbf{94.3} & 79.3 \\ % gam_t_global_f01_gw"
    panels = [rf"\multicolumn{{3}}{{@{{}}l}}{{\emph{{{p}}}}} \\" for p in ("Kriging predictor", "Linear predictor")]
    tex = "\n".join(x for p in panels for x in (p, row))
    lines, chk = m.months_md(Path("r"), Path("l"), tex)
    assert chk == ["tab_eea_months.tex: the 4 GapCal-RW cells equal the recomputed ones"]
    assert any(x.startswith("| krg | Aug. | 94.32 |") and x.endswith("| 94.32, nominal | yes |") for x in lines)
    assert any(x.startswith("| krg | 5 mo. | 79.35 |") and x.endswith("| 79.35, not reached | yes |") for x in lines)
    with pytest.raises(m.SelfCheckError):
        m.months_md(Path("r"), Path("l"), tex.replace("79.3 \\\\ % gam_t_global_f01_gw", "79.4 \\\\ % x", 1))


def _real() -> bool:
    return all(v3b.family_path(EVID, lb.label).is_file() for lb in m.LABELS8)


@pytest.mark.skipif(not _real(), reason="evidence files missing")
def test_build_real(tmp_path: Path) -> None:
    checks = m.build(EVID, ROOT / "paper/tables/v3", tmp_path, "cmd")
    assert checks[0].startswith("weighted table: 64 rule rows")
    fams, _ks = m.load8(EVID)
    md = "\n".join(m.theory_md(fams))
    for given in m.GIVEN_EXAMPLE.values():
        assert f"| {given} | {given} | yes |" in md
