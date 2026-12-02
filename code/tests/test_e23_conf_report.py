"""Tests of code/e23_conf_report.py on synthetic inputs (no run directory of the project is read).

1. Each judged criterion on a synthetic year, once holding and once failing: E1/E2 (GapCal nominal), E3 (Split CP not
   nominal), E4 (pooled coverage >= 89%), E5 (no opponent of code/e17_tally.py nominal, judged and significantly
   narrower than GapCal: fails for such an opponent, SW or a cheap one, in one cell; holds when the narrower opponent
   is nominal but not judged (unbounded share > 5%) or not nominal; our own controls and GapCal's variants are not
   opponents), E7 (GapCal-R share >= 80% and above GapCal's), E8 (Spearman rho >= 0.6), E10 (HCP-R / GapCal lower end
   > 1); E6 and E9 are "report only" (E6 also when SW is narrower or not nominal); the verdict follows E1.
2. Completeness: a complete synthetic year has no missing line; a deployment missing in one group, a missing E8
   prediction, a GapCal-R reference row that differs from e17fam and an E5 opponent line outside the table rows
   missing a deployment are each reported.
3. Freeze and verification: verify_files refuses a recorded file whose content changed after the freeze (and only
   warns for an imported module); run_report refuses such a frozen file (exit 2, nothing written); freeze refuses an
   existing output and a test-only output under evidence/.
4. Incomplete outputs: run_report exits 1 and writes nothing without --allow-incomplete; --allow-incomplete with an
   output directory under evidence/ or paper/ is refused (exit 2).

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e23_conf_report.py -q

"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import code_digest as cdg
import e17_conf_report as cr
import e23_conf_report as rep

DEPS = list(range(1000, 1006))  # six countries
NT = 3  # targets per country
YEARS = ("eea2024", "eea2025")


def _frame_rows(source: str, method: str, score: str, predictor: str, base: str, covs: list[float],
                iss: list[float], inf: float = 0.0) -> list[dict[str, Any]]:
    return [{"dataset": "aqs_pm25", "scheme": "cluster", "base": base, "source": source, "method": method,
             "score": score, "predictor": predictor, "deploy": d, "cov": c, "loc_all": np.nan, "width": 1.0,
             "inf_pairs": inf, "is": i, "is_mean": np.nan, "n_pairs": 100.0, "n_times": np.nan, "split": "admin"}
            for d, c, i in zip(DEPS, covs, iss, strict=True)]


GOOD = [0.91, 0.92, 0.90, 0.93, 0.915, 0.905]
GAP = [0.91, 0.92, 0.88, 0.89, 0.915, 0.905]  # nominal; 4 of 6 countries at 90%
LOW = [0.84, 0.86, 0.85, 0.83, 0.87, 0.86]
IS1 = [1.0, 1.1, 0.9, 1.2, 1.05, 0.95]


def _targets(variants: list[str], cov: float = 0.9) -> pd.DataFrame:
    rows = [{"dataset": "aqs_pm25", "scheme": "cluster", "deploy": d, "sensor": 10 * d + s, "base": b, "variant": v,
             "cov": cov, "width": 1.0, "is": 1.0, "n_pairs": 50, "q0": 1.0, "kappa": 1.0, "mu": np.nan,
             "log_d1": 0.0, "n_dom": 1, "flag": False, "m": np.nan, "split": "admin"}
            for d in DEPS for s in range(NT) for b in cr.BASES for v in variants]
    return pd.DataFrame(rows)


def make_year(year: str, *, gap: list[float] = GAP, scp: list[float] = LOW, sw_cov: list[float] = GOOD,
              sw_is: float = 1.1, sw_inf: float = 0.0, hcp_is: float = 1.2, fam: list[float] | None = None,
              pred_sign: float = 1.0, pooled_gap: list[float] | None = None, geocp_is: float = 1.3,
              extra: list[dict[str, Any]] | None = None) -> rep.EeaYear:
    """A complete synthetic year (every table row on every deployment; extra: more frame rows)."""
    rows: list[dict[str, Any]] = []
    for b in cr.BASES:
        for spec in rep.ROWS:
            if spec.pred == "lr" and b != "lr":
                continue
            pred = spec.predictor(b)
            if spec.key == "gapcal":
                rows += _frame_rows("e17fam", spec.method, spec.score, pred, b, gap, IS1)
            elif spec.key == "sw":
                rows += _frame_rows("heavy", spec.method, spec.score, pred, b, sw_cov, [sw_is * x for x in IS1],
                                    sw_inf)
            elif spec.key == "hcp":
                rows += _frame_rows("e17fam", spec.method, spec.score, pred, b, GOOD, [hcp_is * x for x in IS1])
            elif spec.key == "geocp":
                rows += _frame_rows(spec.group, spec.method, spec.score, pred, b, GOOD, [geocp_is * x for x in IS1])
            else:
                rows += _frame_rows(spec.group, spec.method, spec.score, pred, b, GOOD, [1.3 * x for x in IS1])
        rows += _frame_rows("e17fam", "loo_global_sc", "abs", b, b, scp, IS1)
    frame = pd.DataFrame(rows + (extra or []))
    units = pd.DataFrame({"dataset": "aqs_pm25", "deploy": DEPS, "unit_type": "state",
                          "unit_id": [str(59 + i) for i in range(len(DEPS))], "n_targets": NT, "n_observed": 100})
    preds = pd.DataFrame([{"dataset": "aqs_pm25", "deploy": d, "base": b, "pred_loo_global_sc": pred_sign * c}
                          for b in cr.BASES for d, c in zip(DEPS, scp, strict=True)])
    tg = _targets(["gam_t_global_f01", "gam_t_global_f01_gw", "hcp_jk", "loo_global_sc"])
    groups = {g: cr.GroupRuns(g, (Path(g),), (Path(g),), frame[frame["source"] == g].reset_index(drop=True),
                              tg if g == "e17fam" else pd.DataFrame(), pd.DataFrame(), {"admin": set(DEPS)},
                              pd.DataFrame(columns=["dataset", "scheme", "deploy", "error"]), 0)
              for g in rep.GROUPS}
    yd = cr.YearData({"year": year, "synth": False}, units, groups, frame, preds, set())
    famf = pd.DataFrame(_frame_rows(rep.FAMILY, rep.GAPCAL_R, "abs", "krg", "krg", fam or GOOD, IS1)
                        + _frame_rows(rep.FAMILY, rep.GAPCAL_R, "abs", "lr", "lr", fam or GOOD, IS1))
    ftg = pd.concat([tg, _targets([rep.GAPCAL_R, "fam_pac"])], ignore_index=True)
    family = cr.GroupRuns("e17fam", (Path("family"),), (Path("family"),), famf, ftg, pd.DataFrame(),
                          {"admin": set(DEPS)}, pd.DataFrame(columns=["dataset", "scheme", "deploy", "error"]), 0)
    pooled = {}
    for b in cr.BASES:
        for key, cov in (("gapcal", pooled_gap or gap), ("sw", sw_cov)):
            pooled[(key, b)] = pd.DataFrame({"n": 100.0, "cov": cov, "is": IS1, "inf": 0.0},
                                            index=pd.Index(DEPS, name="deploy"))
    spec = {"year": year, "label": rep.year_label(year), "n_admin": len(DEPS), "rule_r": False,
            "countries": {u: f"C{u}" for u in units["unit_id"]}}
    return rep.EeaYear(spec, yd, family, pooled)


def _frozen() -> dict[str, Any]:
    crit = rep.criteria(YEARS)
    return {"predictions_text": {k: {"text": rep.E_TEMPLATES[k], "criterion": crit[k]} for k in rep.E_KEYS},
            "reading": list(rep.READING)}


def _status(data: dict[str, rep.EeaYear]) -> tuple[dict[str, str], str]:
    res, verdict = rep.judge(_frozen(), data)
    return {r.key: r.status for r in res}, verdict


def test_all_hold() -> None:
    st, verdict = _status({y: make_year(y) for y in YEARS})
    assert {k: st[k] for k in ("E1", "E2", "E3", "E4", "E5", "E7", "E8", "E10")} == dict.fromkeys(
        ("E1", "E2", "E3", "E4", "E5", "E7", "E8", "E10"), "holds")
    assert st["E6"] == st["E9"] == "report only"
    assert verdict == "external confirmation passed"


@pytest.mark.parametrize(("key", "kw"), [
    ("E1", {"gap": LOW}),  # GapCal not nominal (2024)
    ("E3", {"scp": GOOD}),  # Split CP nominal
    ("E4", {"pooled_gap": [0.88] * 6}),  # pooled coverage below 89%
    ("E5", {"sw_is": 0.9}),  # SW nominal, judged and narrower than GapCal (gp rows: both cells)
    ("E5", {"geocp_is": 0.9}),  # a cheap opponent nominal, judged and narrower
    ("E7", {"fam": [0.95, 0.95, 0.95, 0.95, 0.85, 0.85]}),  # 4/6 < 80%
    ("E7", {"fam": GOOD, "gap": [0.91, 0.92, 0.90, 0.93, 0.915, 0.905]}),  # 6/6 = GapCal's 6/6, not more
    ("E8", {"pred_sign": -1.0}),  # predictions rank the countries in reverse
    ("E10", {"hcp_is": 0.95}),  # HCP-R narrower
])
def test_fails(key: str, kw: dict[str, Any]) -> None:
    data = {"eea2024": make_year("eea2024", **kw), "eea2025": make_year("eea2025")}
    st, verdict = _status(data)
    assert st[key] == "fails"
    assert verdict == ("external confirmation failed" if key == "E1" else "external confirmation passed")


def test_e2_repeat_year_fails_alone() -> None:
    st, verdict = _status({"eea2024": make_year("eea2024"), "eea2025": make_year("eea2025", gap=LOW)})
    assert st["E1"] == "holds" and st["E2"] == "fails" and verdict == "external confirmation passed"


def test_e7_boundary() -> None:
    fam = [0.90, 0.95, 0.95, 0.95, 0.95, 0.85]  # 5/6 = 83% >= 80% (0.90 counts), GapCal 4/6
    st, _v = _status({y: make_year(y, fam=fam) for y in YEARS})
    assert st["E7"] == "holds"
    st, _v = _status({y: make_year(y, fam=[0.8999, 0.95, 0.95, 0.95, 0.95, 0.85]) for y in YEARS})
    assert st["E7"] == "fails"  # 4/6 < 80%


def _e5(data: dict[str, rep.EeaYear]) -> rep.EResult:
    res, _verdict = rep.judge(_frozen(), data)
    return next(r for r in res if r.key == "E5")


def test_e5_narrower_opponent_in_one_cell() -> None:
    lr_only = _frame_rows("heavy", "lscp_jx_dist", "abs", "lr", "lr", GOOD, [0.9 * x for x in IS1])
    data = {"eea2024": make_year("eea2024", extra=lr_only), "eea2025": make_year("eea2025")}
    r = _e5(data)
    assert r.status == "fails"
    holds = {(v["year"], v["base"]): v["value"] for v in r.values if v["metric"] == "holds"}
    assert holds == {("eea2024", "krg"): True, ("eea2024", "lr"): False, ("eea2025", "krg"): True,
                     ("eea2025", "lr"): True}
    cls = {(v["year"], v["base"], v["method"]): v["value"] for v in r.values if v["metric"] == "class"}
    assert cls[("eea2024", "lr", "lscp_jx_dist")] == "significantly narrower"
    assert cls[("eea2024", "krg", "sw_snap_global")] == "significantly wider"
    assert ("eea2024", "krg", "lscp_jx_dist") not in cls  # an LR-only line is in the LR cell only


def test_e5_unbounded_narrower_opponent_does_not_fail() -> None:
    data = {y: make_year(y, sw_is=0.9, sw_inf=0.2) for y in YEARS}  # nominal, narrower, 20% unbounded
    r = _e5(data)
    assert r.status == "holds"
    cls = {(v["year"], v["base"], v["method"]): v["value"] for v in r.values if v["metric"] == "class"}
    assert cls[("eea2024", "krg", "sw_snap_global")] == cls[("eea2025", "lr", "sw_snap_global")] == "not judged"
    st, _v = _status(data)
    assert st["E6"] == "report only"


def test_e5_not_nominal_narrower_opponent_and_own_lines_do_not_fail() -> None:
    own = (_frame_rows("cheap", "ours_m", "abs", "krg", "krg", GOOD, [0.5 * x for x in IS1])
           + _frame_rows("heavy", "scp_a_jxsub", "abs", "lr", "lr", GOOD, [0.5 * x for x in IS1])
           + _frame_rows("e17fam", "gam_t_global_f25", "abs", "krg", "krg", GOOD, [0.5 * x for x in IS1]))
    data = {y: make_year(y, sw_is=0.9, sw_cov=LOW, extra=own) for y in YEARS}
    r = _e5(data)
    assert r.status == "holds"
    names = {v["method"] for v in r.values if v["metric"] == "class"}
    assert "sw_snap_global" in names and "hcp_jk" in names
    assert not names & {"ours_m", "scp_a_jxsub", "gam_t_global_f25", "gam_t_global_f01", "loo_global_sc"}
    cls = {(v["year"], v["base"], v["method"]): v["value"] for v in r.values if v["metric"] == "class"}
    assert cls[("eea2024", "krg", "sw_snap_global")] == "not nominal"
    st, _v = _status(data)
    assert st["E6"] == "report only"


def test_e5_undecidable_without_gapcal() -> None:
    ey = make_year("eea2024")
    f = ey.yd.frame
    ey.yd.frame = f[~((f["method"] == rep.GAPCAL.variant) & (f["base"] == "lr"))].reset_index(drop=True)
    r = _e5({"eea2024": ey, "eea2025": make_year("eea2025")})
    assert r.status == "undetermined"
    one = _frame_rows("cheap", "scp_c", "abs", "krg", "krg", GOOD, IS1)[:1]  # an opponent on one deployment only
    r = _e5({"eea2024": make_year("eea2024", extra=one), "eea2025": make_year("eea2025")})
    assert r.status == "undetermined"
    cls = {(v["year"], v["base"], v["method"]): v["value"] for v in r.values if v["metric"] == "class"}
    assert cls[("eea2024", "krg", "scp_c")] == "too few deployments"


def test_missing_year_is_undecidable() -> None:
    st, verdict = _status({"eea2024": make_year("eea2024")})
    assert st["E2"] == "undetermined" and st["E1"] == "holds" and verdict == "external confirmation passed"
    st, verdict = _status({"eea2025": make_year("eea2025")})
    assert st["E1"] == "undetermined" and verdict == "external confirmation undetermined"


def test_completeness() -> None:
    assert rep.completeness(make_year("eea2024")) == []
    ey = make_year("eea2024")
    ey.yd.groups["heavy"].deploys = {"admin": set(DEPS[1:])}
    assert any("`heavy`: 1 deployment(s) missing" in s for s in rep.completeness(ey))
    ey = make_year("eea2024")
    ey.yd.preds = ey.yd.preds[ey.yd.preds["deploy"] != DEPS[0]]
    assert any("E8 prediction" in s for s in rep.completeness(ey))
    ey = make_year("eea2024")
    t = ey.family.targets.copy()
    t.loc[t["variant"] == "hcp_jk", "cov"] = 0.5
    ey.family.targets = t
    assert any("reference row of GapCal-R" in s for s in rep.completeness(ey))
    # an E5 opponent outside the table rows missing a deployment (the group's combination check, cr._combo_lines)
    extra = _frame_rows("cheap", "scp_c", "abs", "krg", "krg", GOOD, IS1)[1:]
    assert any("`cheap`" in s and "missing scp_c · abs · krg · krg" in s
               for s in rep.completeness(make_year("eea2024", extra=extra)))


def _files(tmp: Path) -> tuple[Path, Path]:
    code, imp = tmp / "code.py", tmp / "imp.py"
    code.write_text("x = 1\n")
    imp.write_text("y = 1\n")
    return code, imp


def _min_frozen(tmp: Path) -> Path:
    code, imp = _files(tmp)
    frozen = {"schema": rep.SCHEMA, "created": "2026-11-17T00:00:00+00:00", "created_epoch": 0.0, "test_only": True,
              "files": {"data": [], "manifests": [], "predictions": [], "design": [],
                        "code": [{"path": str(code), "sha256": cr.sha256_file(code)}], "e17_frozen": []},
              "imports": [{"path": str(imp), "sha256": cr.sha256_file(imp)}], "years": [], "groups": list(rep.GROUPS),
              "r_tags": list(rep.R_TAGS), **_frozen()}
    p = tmp / "frozen.json"
    p.write_text(json.dumps(frozen, ensure_ascii=False))
    return p


def _report_args(tmp: Path, frozen: Path, out: Path, allow: bool = False) -> argparse.Namespace:
    return argparse.Namespace(frozen=frozen, expect_frozen_sha256="", runs_root=tmp / "runs", family_root=tmp / "fam",
                              out_dir=out, tables_dir=out / "tables", allow_incomplete=allow)


def test_verify_refuses_changed_file(tmp_path: Path) -> None:
    p = _min_frozen(tmp_path)
    frozen = json.loads(p.read_text())
    assert not rep.verify_files(frozen).errors
    (tmp_path / "imp.py").write_text("y = 2\n")
    ch = rep.verify_files(frozen)
    assert not ch.errors and len(ch.warnings) == 1
    (tmp_path / "code.py").write_text("x = 2\n")
    assert len(rep.verify_files(frozen).errors) == 1
    out = tmp_path / "out"
    assert rep.run_report(_report_args(tmp_path, p, out), "cmd") == 2
    assert not out.exists()


def test_report_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _min_frozen(tmp_path)
    frozen = json.loads(p.read_text())
    units, preds = tmp_path / "units.csv", tmp_path / "preds.csv"
    units.write_text("u\n")
    preds.write_text("p\n")
    frozen["years"] = [{"year": "eea2024", "data_sha256": "0" * 64, "units": str(units),
                        "units_sha256": cr.sha256_file(units), "predictions": str(preds),
                        "predictions_sha256": cr.sha256_file(preds)}]
    p.write_text(json.dumps(frozen, ensure_ascii=False))
    ey = make_year("eea2024")
    ey.yd.groups["cheap"].deploys = {"admin": set(DEPS[:-1])}
    monkeypatch.setattr(rep, "load_eea_year", lambda *a, **k: ey)
    monkeypatch.setattr(rep, "all_groups", lambda e: [])
    monkeypatch.setattr(rep, "all_paths", lambda e: [])
    out = tmp_path / "out"
    assert rep.run_report(_report_args(tmp_path, p, out), "cmd") == 1
    assert not out.exists()
    for top in ("evidence", "paper"):
        a = _report_args(tmp_path, p, rep.ROOT / top / "_never_written", allow=True)
        assert rep.run_report(a, "cmd") == 2
        assert not (rep.ROOT / top / "_never_written").exists()


def test_freeze_refusals(tmp_path: Path) -> None:
    out = tmp_path / "f.json"
    out.write_text("{}")
    assert rep.main(["freeze", "--test-only", "--out", str(out)]) == 2
    assert out.read_text() == "{}"
    assert rep.main(["freeze", "--test-only", "--out", str(rep.ROOT / "evidence" / "_never_frozen.json")]) == 2
    assert not (rep.ROOT / "evidence" / "_never_frozen.json").exists()
    assert rep.main(["freeze", "--test-created", "2026-11-17T00:00:00", "--out", str(tmp_path / "g.json")]) == 2


def _numbers(text: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:\.\d+)?", text))


def test_english_renderings_match_the_original_wording() -> None:
    assert tuple(rep.E_TEXT_EN) == rep.E_KEYS
    assert len(rep.READING_EN) == len(rep.READING)
    for k in rep.E_KEYS:
        zh, en = rep.E_TEMPLATES[k], rep.E_TEXT_EN[k]
        assert en.startswith((f"{k}:", f"{k} ("))
        assert ("(report only)" in zh) == ("(reported only)" in en), k
        assert ("(main)" in zh) == ("(primary)" in en), k
        assert _numbers(zh) == _numbers(en), k  # every threshold, year and identifier with a digit appears in both
    for zh, en in zip(rep.READING, rep.READING_EN, strict=True):
        assert _numbers(zh) == _numbers(en)


def test_frozen_content_has_statement_digests_and_english_text(tmp_path: Path) -> None:
    small = tmp_path / "small.json"
    small.write_text("{}", encoding="utf-8")
    years = [{"year": y, "rule_r": y in rep.R_YEARS, "data_key": str(small), "meta": str(small)} for y in rep.YEARS]
    frozen = rep.build_frozen(years, small, datetime(2026, 11, 17, tzinfo=UTC), "cmd", True)
    files = frozen["code_ast"]["files"]
    want = [c for c in (*rep.CODE_FILES, *rep.IMPORT_FILES) if (rep.ROOT / c).is_file()]
    assert list(files) == want
    assert set(rep.CODE_FILES) <= set(files)  # every hard-checked code file exists and has a digest
    assert "code/code_digest.py" in files
    for c in ("code/e23_conf_report.py", "code/e17_dev.py"):
        assert files[c] == cdg.ast_sha256(rep.ROOT / c)
    assert frozen["code_ast"]["schema"] == cdg.SCHEMA
    assert frozen["code_ast"]["tool"]["path"] == "code/code_digest.py"
    assert {e["path"] for e in frozen["files"]["code"]} == set(rep.CODE_FILES)
    assert "code_ast" not in frozen["files"]  # verify_files walks frozen["files"]; the digests are not sha256 entries
    for k in rep.E_KEYS:
        assert frozen["predictions_text"][k]["text"] == rep.E_TEMPLATES[k]
        assert frozen["predictions_text"][k]["text_en"] == rep.E_TEXT_EN[k]
    assert frozen["reading_en"] == list(rep.READING_EN)
    assert frozen["language_note"] == rep.LANGUAGE_NOTE
    json.dumps(frozen, ensure_ascii=False)  # JSON-ready


def test_preregistration_document_matches_the_frozen_wording_and_the_metadata() -> None:
    doc = (rep.ROOT / rep.PREREG).read_text(encoding="utf-8")
    for k in rep.E_KEYS:
        assert f"- {rep.E_TEXT_EN[k]}\n" in doc, k  # each prediction, word for word, on one line
    for line in rep.READING_EN:
        assert f"- {line}\n" in doc
    assert len(rep.CODE_FILES) == 17
    assert "the seventeen code files" in doc
    # facts of section 2 and 3 against the cleaning metadata and the splits (no reading is opened)
    countries: dict[str, list[str]] = {}
    for y, n_stations in (("eea2024", "1,520"), ("eea2025", "1,569")):
        meta = json.loads((rep.ROOT / f"data_e23/{y}/clean/aqs_pm25.meta.json").read_text(encoding="utf-8"))
        assert f"{len(meta['stations']):,}" == n_stations
        assert n_stations in doc
        full = cr.sha256_file(rep.ROOT / f"data_e23/{y}/clean/aqs_pm25.npz")  # bytes only; no array is loaded
        assert meta["output_sha256"] == full
        assert f"`{full}`" in doc
        units = cr.read_units(rep.ROOT / f"splits/e23_{y}_admin/admin_units.csv")
        codes = rep._country_codes(rep.ROOT / f"data_e23/{y}/clean/aqs_pm25.meta.json")
        countries[y] = sorted(codes[str(u)] for u in units["unit_id"])
    assert countries["eea2024"] == countries["eea2025"]
    assert len(countries["eea2024"]) == 23
    assert ", ".join(countries["eea2024"]).replace("\n", " ") in doc.replace("\n", " ")


def test_frozen_content_records_the_preregistration_document(tmp_path: Path) -> None:
    small = tmp_path / "small.json"
    small.write_text("{}", encoding="utf-8")
    years = [{"year": y, "rule_r": y in rep.R_YEARS, "data_key": str(small), "meta": str(small)} for y in rep.YEARS]
    frozen = rep.build_frozen(years, small, datetime(2026, 11, 17, tzinfo=UTC), "cmd", True)
    (entry,) = frozen["files"]["preregistration"]
    assert entry["path"] == rep.PREREG
    assert entry["sha256"] == cr.sha256_file(rep.ROOT / rep.PREREG)
    # verify_files walks every kind of frozen["files"]: a changed document is refused
    doc = tmp_path / "prereg.md"
    doc.write_text("a", encoding="utf-8")
    frozen2 = rep.build_frozen(years, small, datetime(2026, 11, 17, tzinfo=UTC), "cmd", True, prereg=doc)
    doc.write_text("b", encoding="utf-8")
    ch = rep.verify_files({"files": {"preregistration": frozen2["files"]["preregistration"], "manifests": []},
                           "years": []})
    assert any("preregistration" in e for e in ch.errors)
