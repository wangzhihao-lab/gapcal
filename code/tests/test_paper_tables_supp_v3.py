"""Tests of code/paper_tables_supp_v3.py on small stand-in inputs and on the read-only evidence files.

1. Tally: labels are distinct; tally_frame passes on consistent rows and fails when the parts do not add up, when a
   setting has no ratio, or when a label repeats; render_tally prints the counts and the GapCal row.
2. IGNNK: deep_frame fails when GapCal is not its own reference; render_deep bolds nominal coverage only.
3. Time and context parts: eps_frame fails when time + context != eps; render_eps signs and three decimals.
4. Accounting, six sets: render_accounting_all has six groups x four rules and marks the confirmation sets.
5. The real evidence files (skipped when absent): compute() passes every self-check and gives the expected shapes.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_paper_tables_supp_v3.py -q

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

import paper_tables_supp_v3 as ts
import paper_tables_v3b as v3b

EVID = ROOT / "evidence"
NAMES = ["cpmda_radius/abs", "naive_snap/abs", "slscp_snap_global/abs", "sw_snap_local/abs", "sw_snap_global/abs",
         "gscp_snap_global/abs", "condconf/abs", "omnist/abs", "hcp_jk/abs", "omnist/norm", "lscp_jx_dist/abs",
         "clustercp/abs", "clustercp/norm", "geocp_alg1/abs", "scp_a/abs", "scp_a/norm", "scp_c/abs", "scp_b/abs",
         "lscp_jx/abs", "condconf/norm", "geocp_atom/abs"]


def _tally(**over: object) -> pd.DataFrame:
    rows = []
    for n in NAMES:
        r = {"table": "opponents", "name": n, "n_cells": 16, "n_nominal": 10, "n_nominal_judged": 8,
             "nom_sharper": 0, "nom_tie": 3, "nom_wider": 5, "nom_no_ratio": 0, "min_cov": 0.85, "max_inf_share": 0.0}
        r.update(over.get(n, {}))  # type: ignore[arg-type]
        rows.append(r)
    for i in range(16):
        rows.append({"table": "mstar", "cov_mean": 0.90 + 0.001 * i, "nominal": i % 4 != 0, "inf_share": 0.0})
    return pd.DataFrame(rows)


def test_labels_distinct() -> None:
    labels = [ts.tally_label(n) for n in NAMES]
    assert len(set(labels)) == len(NAMES)
    assert ts.tally_label("scp_b/abs") == "Split CP"
    assert ts.tally_label("hcp_jk/abs") == "HCP-R" + v3b.DAG


def test_tally_frame_and_render() -> None:
    rows, gap, chk = ts.tally_frame(_tally())
    assert len(rows) == 21 and gap["nominal"] == 12 and gap["min_cov"] == pytest.approx(0.90)
    tex = "\n".join(ts.render_tally(rows, gap))
    assert r"Split CP & 16 & 10 & 8 & 5 & 3 & 0 & 85.0 & 0.0 \\ % scp_b/abs" in tex
    assert r"\GapCal{} & 16 & 12 & -- & -- & -- & -- & 90.0 & 0.0" in tex
    assert chk


@pytest.mark.parametrize("over", [
    {"omnist/abs": {"nom_tie": 2}},
    {"omnist/abs": {"nom_no_ratio": 1, "nom_tie": 2}},
    {"omnist/abs": {"n_nominal": 20}},
])
def test_tally_frame_fails(over: dict[str, dict[str, int]]) -> None:
    with pytest.raises(v3b.SelfCheckError):
        ts.tally_frame(_tally(**over))


def test_tally_frame_fails_on_missing_row() -> None:
    t = _tally()
    with pytest.raises(v3b.SelfCheckError):
        ts.tally_frame(t[t["name"] != "omnist/abs"])


def _deep() -> pd.DataFrame:
    rows = []
    for cell, _, _ in ts.DEEP_CELLS:
        for var, cov, nom, ratio in ((ts.DEEP_SPLIT, 0.85, False, 1.3), (ts.DEEP_GAPCAL, 0.91, True, 1.0)):
            rows.append({"cell": cell, "variant": var, "n": 20, "cov": cov, "cov_lo": cov - 0.02,
                         "cov_hi": cov + 0.02, "nominal": nom, "low_share": 0.1, "is_ratio": ratio,
                         "is_ratio_lo": ratio if ratio == 1.0 else 1.2, "is_ratio_hi": ratio if ratio == 1.0 else 1.4,
                         "is_ratio_n": 20})
    return pd.DataFrame(rows)


def test_deep_frame_and_render() -> None:
    df, _ = ts.deep_frame(_deep())
    tex = "\n".join(ts.render_deep(df))
    assert r"\textbf{91.0} [89.0, 93.0]" in tex
    assert r"\textbf{85.0}" not in tex and "85.0 [83.0, 87.0]" in tex
    assert "1.30 [1.20, 1.40]" in tex
    assert tex.count(r"\\ %") == 7


def test_deep_frame_fails_when_reference_is_off() -> None:
    d = _deep()
    d.loc[d["variant"] == ts.DEEP_GAPCAL, "is_ratio"] = 1.01
    with pytest.raises(v3b.SelfCheckError):
        ts.deep_frame(d)


def _fams(shift: float = 0.0) -> dict[str, pd.DataFrame]:
    out = {}
    for lb in v3b.LABELS:
        rows = []
        for base in ("krg", "lr"):
            for q, v in (("eps_time", 0.0003), ("eps_context", -0.0012), ("eps", -0.0009 + shift)):
                rows.append({"section": 1, "base": base, "quantity": q, "name": "hcp", "stat": "mean",
                             "value": v})
        out[lb.label] = pd.DataFrame(rows)
    return out


def test_eps_frame_and_render() -> None:
    eps, _ = ts.eps_frame(_fams(), {lb.label: 10 for lb in v3b.LABELS})
    tex = "\n".join(ts.render_eps(eps))
    assert r"AQI-437 & $+0.033$ & $-0.132$ & $-0.099$" in tex  # stored values times (K + 1)/K = 1.1
    assert "AQS 2024$^{\\ast}$" in tex and r"\cmidrule(lr){1-7}" in tex


def test_eps_frame_fails_when_parts_do_not_add_up() -> None:
    with pytest.raises(v3b.SelfCheckError):
        ts.eps_frame(_fams(shift=1e-6), {lb.label: 10 for lb in v3b.LABELS})


def test_render_accounting_all() -> None:
    rows = []
    for lb in v3b.LABELS:
        for base in ("krg", "lr"):
            for name, _ in v3b.ID_ROWS:
                rows.append({"label": lb.label, "base": base, "name": name, "l_bar": 0.92, "eps_bar": -0.001,
                             "omega": 0.0005, "A": 0.9215})
    tex = "\n".join(ts.render_accounting_all(pd.DataFrame(rows), {lb.label: 10 for lb in v3b.LABELS}))
    assert tex.count(r"\multicolumn{9}") == 6 and tex.count(r"\\ % ") == 24
    assert "AURN 2024$^{\\ast}$ (regions, $K=10$)" in tex
    assert r"92.00 & $-0.10$ & $+0.05$ & 92.15 & 92.00" in tex


@pytest.mark.skipif(not (EVID / "E17_conf_tally.csv").is_file(), reason="evidence files absent")
def test_real_inputs() -> None:
    b = ts.compute(ROOT, "test", "now")
    assert set(b.files) == set(ts.OUTPUTS) - {"build_supp_v3.log"}
    assert b.files["tab_tally.tex"].count(r"\\ % ") == 22
    assert b.files["tab_deep.tex"].count(r"\\ % ") == 7
    assert b.files["tab_eps_parts.tex"].count(r"\\ % ") == 6
