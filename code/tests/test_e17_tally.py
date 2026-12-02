"""Tests of code/e17_tally.py on a hand-made long table. Fast, synthetic data only; no experiment.

Three cells (2024/cluster/krg = A, 2024/cluster/lr = B, 2024/isolated/krg = C), M* = ours gam_t_global in each,
three published opponents plus e17fam hcp_jk, and three variants:
  scp_a/abs     A nominal and sharper, B nominal tie, C not nominal;
  omnist/abs    A nominal and wider, B nominal without a ratio, C not nominal;
  condconf/abs  A not nominal (smallest ratio of all, must not be picked), B nominal and wider, C not nominal;
  hcp_jk/abs    A only, nominal tie;
  slscp_snap_global/abs  A only, nominal and sharper with the smallest ratio of all, but 30% unbounded pairs: not
                judged (unbounded-interval rule), so it is not counted as sharper and not the strongest opponent of A
                by the rule, while the old count does both;
  cell C has no nominal opponent.
inf_share and judged come from a stand-in cells_conf.csv (0 and True except slscp in A).
Checks the four tables (counts by the rule and the old count, order, strongest opponent per cell), the list of
nominal but not judged pairs, that a cell with two M* lines, an empty compare entry, a missing or mismatched
cells_conf.csv raise, and that main writes both files on success and nothing on failure.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_tally.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import e17_tally as tl

NAN = float("nan")
A = ("2024", "cluster", "krg")
B = ("2024", "cluster", "lr")
C = ("2024", "isolated", "krg")


def _line(cell: tuple[str, str, str], source: str, method: str, *, nominal: bool, cov: float, ratio: float,
          lo: float, hi: float, below85: float = 0.0, mstar: bool = False) -> list[dict[str, object]]:
    """Long rows of one method in one cell (values as the report writes them: str, True/False)."""
    metrics: dict[str, object] = {
        "n_deploy": 10, "cov_mean": cov, "cov_lo": cov - 0.02, "cov_hi": cov + 0.02, "nominal": str(nominal),
        "below85": below85, "width": 1.0, "is": 2.0, "ratio_to_mstar_gm": ratio, "ratio_lo": lo, "ratio_hi": hi,
        "ratio_n": 0 if math.isnan(ratio) else 10, "ratio_excluded": 0, "is_mstar": str(mstar)}
    return [{"entry": "compare", "year": cell[0], "split": cell[1], "base": cell[2], "source": source,
             "method": method, "score": "abs", "predictor": cell[2], "metric": k, "value": v}
            for k, v in metrics.items()]


def _report() -> pd.DataFrame:
    """The hand-made report (plus one non-compare row that must be ignored)."""
    rows: list[dict[str, object]] = []
    for cell, nom, cov, b85 in ((A, True, 0.91, 0.0), (B, True, 0.92, 0.1), (C, False, 0.86, 0.3)):
        rows += _line(cell, "ours", "gam_t_global", nominal=nom, cov=cov, ratio=NAN, lo=NAN, hi=NAN, below85=b85,
                      mstar=True)
    rows += _line(A, "cheap", "scp_a", nominal=True, cov=0.90, ratio=0.85, lo=0.80, hi=0.90)
    rows += _line(B, "cheap", "scp_a", nominal=True, cov=0.91, ratio=1.00, lo=0.90, hi=1.10)
    rows += _line(C, "cheap", "scp_a", nominal=False, cov=0.70, ratio=0.70, lo=0.60, hi=0.80, below85=0.6)
    rows += _line(A, "cheap", "omnist", nominal=True, cov=0.93, ratio=1.20, lo=1.10, hi=1.30)
    rows += _line(B, "cheap", "omnist", nominal=True, cov=0.94, ratio=NAN, lo=NAN, hi=NAN)
    rows += _line(C, "cheap", "omnist", nominal=False, cov=0.80, ratio=0.90, lo=0.85, hi=0.95, below85=0.4)
    rows += _line(A, "heavy", "condconf", nominal=False, cov=0.75, ratio=0.50, lo=0.40, hi=0.60, below85=0.5)
    rows += _line(B, "heavy", "condconf", nominal=True, cov=0.95, ratio=1.30, lo=1.20, hi=1.40)
    rows += _line(C, "heavy", "condconf", nominal=False, cov=0.82, ratio=1.10, lo=1.00, hi=1.20, below85=0.2)
    rows += _line(A, "e17fam", "hcp_jk", nominal=True, cov=0.90, ratio=0.95, lo=0.90, hi=1.05)
    rows += _line(A, "heavy", "slscp_snap_global", nominal=True, cov=0.96, ratio=0.70, lo=0.60, hi=0.80)
    rows += _line(A, "ours", "g", nominal=True, cov=0.92, ratio=1.00, lo=0.95, hi=1.05)
    rows += _line(B, "ours", "g", nominal=True, cov=0.92, ratio=1.02, lo=0.97, hi=1.07)
    rows += _line(A, "cheap", "ours_m", nominal=True, cov=0.90, ratio=0.90, lo=0.85, hi=0.95)
    rows += _line(A, "e17fam", "g", nominal=False, cov=0.84, ratio=0.80, lo=0.70, hi=0.90, below85=0.5)
    rows.append({"entry": "P1", "year": "", "split": "", "base": "", "source": "", "method": "", "score": "",
                 "predictor": "", "metric": "x", "value": 1})
    return pd.DataFrame(rows)


UNBOUNDED = {(A, "heavy", "slscp_snap_global"): 0.30}


def _cells_conf(rep: pd.DataFrame, unbounded: dict[tuple[tuple[str, str, str], str, str], float] | None = None
                ) -> pd.DataFrame:
    """Stand-in cells_conf.csv: every compare line, inf_share 0 and judged True except the given lines (> 5%)."""
    w = tl.wide_table(rep)
    cc = w[[*tl.KEY, "cov_mean"]].copy()
    cc["inf_share"], cc["judged"] = 0.0, True
    for (cell, src, meth), inf in (UNBOUNDED if unbounded is None else unbounded).items():
        sel = ((cc["year"] == cell[0]) & (cc["split"] == cell[1]) & (cc["base"] == cell[2]) & (cc["source"] == src)
               & (cc["method"] == meth))
        assert sel.sum() == 1
        cc.loc[sel, "inf_share"] = inf
        cc.loc[sel, "judged"] = inf <= 0.05
    return cc


@pytest.fixture()
def tables() -> dict[str, pd.DataFrame]:
    """The tables built from the hand-made report."""
    rep = _report()
    w = tl.attach_rule(tl.wide_table(rep), _cells_conf(rep))
    ms = tl.check(w)
    opp, var = tl.split_methods(w)
    return {"m": tl.mstar_table(ms), "o": tl.opponent_table(opp, ms), "b": tl.best_opponent_table(opp, ms),
            "v": tl.variant_table(var, ms), "u": tl.unjudged_table(opp, ms)}


def test_mstar_table(tables: dict[str, pd.DataFrame]) -> None:
    m = tables["m"]
    assert len(m) == 3
    assert list(m["nominal"]) == [1, 1, 0]
    assert m["cov_mean"].min() == pytest.approx(0.86)
    assert m["below85"].max() == pytest.approx(0.3)
    assert list(m["inf_share"]) == [0.0, 0.0, 0.0]


def test_opponent_counts_and_order(tables: dict[str, pd.DataFrame]) -> None:
    o = tables["o"].set_index("name")
    assert list(tables["o"]["name"]) == ["scp_a/abs", "omnist/abs", "hcp_jk/abs", "condconf/abs",
                                         "slscp_snap_global/abs"]
    exp = {"scp_a/abs": (3, 2, 2, 0, 1, 1, 0, 0), "omnist/abs": (3, 2, 2, 0, 0, 0, 1, 1),
           "hcp_jk/abs": (1, 1, 1, 0, 0, 1, 0, 0), "condconf/abs": (3, 1, 1, 0, 0, 0, 1, 0),
           "slscp_snap_global/abs": (1, 1, 0, 1, 0, 0, 0, 0)}
    cols = ["n_cells", "n_nominal", "n_nominal_judged", "n_nominal_unjudged", "nom_sharper", "nom_tie", "nom_wider",
            "nom_no_ratio"]
    for name, v in exp.items():
        assert tuple(int(x) for x in o.loc[name, cols]) == v, name
    old = ["old_nom_sharper", "old_nom_tie", "old_nom_wider", "old_nom_no_ratio"]
    assert tuple(int(x) for x in o.loc["slscp_snap_global/abs", old]) == (1, 0, 0, 0)
    assert tuple(int(x) for x in o.loc["scp_a/abs", old]) == (1, 1, 0, 0)
    assert o.loc["scp_a/abs", "min_cov"] == pytest.approx(0.70)
    assert o.loc["condconf/abs", "max_below85"] == pytest.approx(0.5)
    assert o.loc["slscp_snap_global/abs", "max_inf_share"] == pytest.approx(0.30)
    assert int(tables["o"]["nom_sharper"].sum()) == 1  # scp_a in A; slscp is not judged there
    assert int(tables["o"]["old_nom_sharper"].sum()) == 2


def test_unjudged_list(tables: dict[str, pd.DataFrame]) -> None:
    u = tables["u"]
    assert len(u) == 1
    r = u.iloc[0]
    assert (r["name"], r["year"], r["split"], r["base"]) == ("slscp_snap_global/abs", *A)
    assert r["inf_share"] == pytest.approx(0.30) and r["old_sig"] == "sharper"


def test_best_opponent(tables: dict[str, pd.DataFrame]) -> None:
    b = tables["b"]
    assert list(b["name"]) == ["scp_a/abs", "scp_a/abs", ""]  # slscp (smaller ratio in A) is not judged
    assert list(b["sig"]) == ["sharper", "tie", ""]
    assert b.loc[0, "ratio_gm"] == pytest.approx(0.85)
    assert list(b["n_nominal_opp"]) == [3, 3, 0]
    assert list(b["n_nominal_with_ratio"]) == [3, 2, 0]
    assert math.isnan(b.loc[2, "ratio_gm"])
    assert list(b["n_nominal_unjudged"]) == [1, 0, 0]
    assert b.loc[0, "unjudged"] == "slscp_snap_global/abs (30.0%)"
    assert list(b["old_name"]) == ["slscp_snap_global/abs", "scp_a/abs", ""]
    assert list(b["old_n_nominal_opp"]) == [4, 3, 0]
    assert b.loc[0, "old_ratio_gm"] == pytest.approx(0.70)


def test_variants(tables: dict[str, pd.DataFrame]) -> None:
    v = tables["v"].set_index("name")
    assert set(v.index) == {"g/abs (ours)", "ours_m/abs (cheap)", "g/abs (e17fam)"}
    assert "gam_t_global/abs (ours)" not in v.index
    assert int(v.loc["g/abs (ours)", "nom_tie"]) == 2
    assert int(v.loc["ours_m/abs (cheap)", "nom_sharper"]) == 1
    assert int(v.loc["g/abs (e17fam)", "n_nominal"]) == 0
    assert list(tables["v"]["name"])[-1] == "g/abs (e17fam)"


def test_two_mstar_lines_raise() -> None:
    rep = pd.concat([_report(), pd.DataFrame(_line(A, "e17fam", "gam_t_global_f01", nominal=True, cov=0.9,
                                                   ratio=NAN, lo=NAN, hi=NAN, mstar=True))])
    with pytest.raises(tl.TallyError, match="exactly one"):
        tl.check(tl.wide_table(rep))


def test_cell_without_mstar_raises() -> None:
    rep = pd.concat([_report(), pd.DataFrame(_line(("2022", "admin", "krg"), "cheap", "scp_a", nominal=True,
                                                   cov=0.9, ratio=1.0, lo=0.9, hi=1.1))])
    with pytest.raises(tl.TallyError, match="exactly one"):
        tl.check(tl.wide_table(rep))


def test_empty_compare_raises() -> None:
    rep = _report()
    with pytest.raises(tl.TallyError, match="compare"):
        tl.wide_table(rep[rep["entry"] != "compare"])


def test_attach_rule_refuses_missing_or_other_run() -> None:
    rep = _report()
    w = tl.wide_table(rep)
    cc = _cells_conf(rep)
    with pytest.raises(tl.TallyError, match="no cells_conf"):
        tl.attach_rule(w, cc.iloc[1:])
    cc2 = cc.copy()
    cc2.loc[0, "cov_mean"] += 1e-6
    with pytest.raises(tl.TallyError, match="coverage"):
        tl.attach_rule(w, cc2)


def test_main_writes_and_refuses(tmp_path: Path) -> None:
    good = tmp_path / "rep.csv"
    _report().to_csv(good, index=False)
    cc = tmp_path / "cells_conf.csv"
    _cells_conf(_report()).to_csv(cc, index=False)
    out = tmp_path / "t.md"
    assert tl.main(["--report", str(good), "--out", str(out), "--cells-conf", str(cc)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| summary | | | | | lowest 86.0 | 2/3 | highest 30.0 | highest 0.0 |" in text
    assert "By the rule (nominal and judged): 'significantly narrower' (method, cell) combinations: 1" in text
    assert "Old convention (no rule, compared whenever nominal): 'significantly narrower' 2" in text
    assert "| slscp_snap_global/abs | 2024 | cluster | krg | krg | 30.0 |" in text
    csv = pd.read_csv(out.with_suffix(".csv"))
    assert sorted(csv["table"].unique()) == ["best_opponent", "mstar", "opponents", "unjudged_opponents", "variants"]
    assert (csv["table"] == "opponents").sum() == 5
    bad = tmp_path / "bad.csv"
    pd.concat([_report(), pd.DataFrame(_line(A, "e17fam", "x", nominal=True, cov=0.9, ratio=NAN, lo=NAN, hi=NAN,
                                             mstar=True))]).to_csv(bad, index=False)
    out2 = tmp_path / "t2.md"
    assert tl.main(["--report", str(bad), "--out", str(out2), "--cells-conf", str(cc)]) == 1
    assert not out2.exists() and not out2.with_suffix(".csv").exists()
    out3 = tmp_path / "t3.md"
    assert tl.main(["--report", str(good), "--out", str(out3), "--cells-conf", str(tmp_path / "absent.csv")]) == 1
    assert not out3.exists() and not out3.with_suffix(".csv").exists()
