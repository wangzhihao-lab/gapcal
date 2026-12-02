"""Tests of code/e17_conf_report.py on hand-made outputs in a temporary directory.

The tree imitates runs/e17_conf/y<year>/<group>/<block> with every file the real drivers write and the report reads
(targets.csv / deploy.csv / failures.csv / config.json of the targets.csv drivers; metrics.csv / sites.csv /
deploy.csv / config.json of the cheap and heavy groups). Two years: "2024" (4 states, plus the synthetic cluster and
isolated gaps 10-19) and "2022" (3 states). M* = fam-f01-global (gam_t_global_f01 in e17fam, gam_t_global in ours on
the synthetic gaps). Default numbers: M* 92% everywhere (interval score 1.0), SW 91% (score 1.2), SCP-b 80-83% by
state with predictions 0.5 points above, gam_nt_global 88%, hcp_jk (e17fam, administrative split only) 95% with
interval score 1.3.

1. Defaults -> confirmation passed, P1, P2, P4, P5, P6, P8, P9 holds, P3 not done, P7 report only.
2. M* at 88% in 2022 LR -> nominal in 3 of 4 cells; also in 2024 KRG -> confirmation failed.
3. P5: SCP-b nominal in 2022 KRG -> fails; gam_nt_global above M* -> fails.
4. P6: SW score below M* -> ratio lower end < 1 -> fails; SW not nominal -> fails.
5. P8: predictions reversed -> rho = -1 -> fails; predictions 5 points above -> fails.
6. A prediction file changed after the freeze -> exit 2, nothing written; a manifest entry changed -> exit 2.
7. An output file older than the freeze -> exit 2; a config.json with another data sha256 -> exit 2.
8. A missing deployment -> exit 1, nothing written; --allow-incomplete -> exit 0 with the banner; --allow-incomplete
   aimed at evidence/ -> exit 2, nothing written; a missing required variant -> exit 1.
9. freeze refuses to overwrite; refuses a test-only file under evidence/; mstar_problems and selection_problems
   flag inconsistencies.
10. Without aurn2024 the outputs equal those written before AURN was added (2026-11-12; csv byte for byte, markdown
   after removing the temporary path, the frozen sha256 and the generation time, and with the one changed line, the
   reason P3 is "not done"), once the P9 additions are taken out (the P9 rows and section, the hcp_jk rows of the
   comparison table, P1–P9 in the heading).
11. With a third test year aurn2024 (3 regions, synthetic cluster, isolated and random 30-39, dataset aurn_pm25): P3
   holds with the defaults and fails with M* at 85% there; neither changes the overall reading (P2 failing still gives
   "nominal in 3 of 4 cells" with P3
   holds); the AURN synthetic gaps and the report-only prediction check are in the outputs; a
   missing AURN random deployment -> exit 1. The freeze records aurn2024_included and the P3 criterion; the real
   inputs (manifests, frozen data sha256, plan/E17_conf_inputs_aurn.md) pass the freeze checks (selection aside).
12. P9 (hcp_jk / M* interval-score ratio, KRG, both AQS years): holds with the defaults; fails when hcp_jk scores
   below M* in one year (the overall reading unchanged, the P9 reading line written); LR scores and hcp_jk coverage
   are reported only; hcp_jk missing -> exit 1, and with --allow-incomplete P9 undetermined; the frozen text is the one
   written by the authors word for word; mstar_problems asks for e17fam whatever the pool; a frozen file
   without P9 (written before it was added) is read without it on outputs without hcp_jk, the report says so.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_conf_report.py -q
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e11_dev as e11
import e17_conf_report as cr

YEARS = {"2024": (4, True, "a" * 64), "2022": (3, False, "b" * 64)}
AURN = "aurn2024"
YEARS3 = {**YEARS, AURN: (3, True, "d" * 64)}
YearsT = dict[str, tuple[int, bool, str]]
MSTAR = cr.MStar("fam", "gam_t_global_f01", "gam_t_global", "ours")
GROUPS = ["ours", "cheap", "heavy", "e17fam"]
SENSORS = (0, 1)
Override = dict[tuple[str, str, str, str], Callable[[int], float] | float]


def _deploys(year: str, split: str) -> list[int]:
    n, synth, _sha = YEARS3[year]
    if split == "admin":
        return list(range(1000, 1000 + n))
    return list(cr.profile(year).synth_deploys) if synth else []


def _splits(year: str, group: str) -> list[str]:
    return ["admin"] + (list(cr.profile(year).synth_schemes) if YEARS3[year][1] and group != "e17fam" else [])


def _scheme(split: str) -> str:
    return "cluster" if split == "admin" else split


DEFAULT_COV: dict[tuple[str, str], Callable[[int, int], float]] = {
    ("e17fam", "gam_t_global_f01"): lambda i, d: 0.92,
    ("e17fam", "loo_global_sc"): lambda i, d: 0.85,
    ("ours", "gam_t_global"): lambda i, d: 0.92,
    ("ours", "loo_global_sc"): lambda i, d: 0.80 + 0.01 * i,
    ("ours", "gam_nt_global"): lambda i, d: 0.88,
    ("cheap", "scp_b"): lambda i, d: 0.82,
    ("heavy", "sw_snap_global"): lambda i, d: 0.91,
    ("e17fam", "hcp_jk"): lambda i, d: 0.95,
}
DEFAULT_IS = {("e17fam", "gam_t_global_f01"): 1.0, ("ours", "gam_t_global"): 1.0, ("heavy", "sw_snap_global"): 1.2,
              ("e17fam", "hcp_jk"): 1.3}


def _value(ov: Override, year: str, group: str, method: str, base: str, i: int, default: float) -> float:
    v = ov.get((year, group, method, base), ov.get((year, group, method, "*")))
    if v is None:
        return default
    return float(v(i)) if callable(v) else float(v)


def _cfg(year: str, heavy: bool = False) -> dict:
    key = cr.profile(year).dataset + ".npz"
    env = {"clean_npz_sha256": {key: YEARS3[year][2]}} if heavy else {"input_sha256": {key: YEARS3[year][2]}}
    return {"config": {"alpha": 0.1}, "environment": env}


def make_runs(root: Path, cov: Override | None = None, isc: Override | None = None,
              years: YearsT | None = None) -> Path:
    """Write the fake run tree; returns runs/."""
    cov, isc = cov or {}, isc or {}
    runs = root / "runs"
    for year in years or YEARS:
        ds = cr.profile(year).dataset
        for group in GROUPS:
            d = runs / cr.run_tag(year) / group / "blk"
            d.mkdir(parents=True)
            methods = [m for g, m in DEFAULT_COV if g == group]
            if group in cr.OURS_FORMAT:
                t, dep = [], []
                for split in _splits(year, group):
                    for i, dp in enumerate(_deploys(year, split)):
                        dep.append({"dataset": ds, "scheme": _scheme(split), "deploy": dp})
                        for meth in methods:
                            for b in cr.BASES:
                                c = _value(cov, year, group, meth, b, i, DEFAULT_COV[(group, meth)](i, dp))
                                s = _value(isc, year, group, meth, b, i, DEFAULT_IS.get((group, meth), 1.1))
                                t += [{"dataset": ds, "scheme": _scheme(split), "deploy": dp, "sensor": sn,
                                       "base": b, "variant": meth, "cov": c, "width": 2.0, "is": s, "n_pairs": 100,
                                       "q0": 0.5, "kappa": 1.0, "mu": 0.0, "log_d1": 1.0, "n_dom": 9, "flag": 0,
                                       "m": 9} for sn in SENSORS]
                pd.DataFrame(t, columns=list(e11.TARGET_COLUMNS)).to_csv(d / "targets.csv", index=False)
                pd.DataFrame(dep).to_csv(d / "deploy.csv", index=False)
                pd.DataFrame(columns=["dataset", "scheme", "deploy", "error"]).to_csv(d / "failures.csv", index=False)
                (d / "config.json").write_text(json.dumps(_cfg(year)))
                continue
            mets, sites, dep = [], [], []
            for split in _splits(year, group):
                for i, dp in enumerate(_deploys(year, split)):
                    key = {"dataset": ds, "scheme": _scheme(split), "deploy": dp}
                    dep.append({**key, **({"groups": "snap"} if group == "heavy" else {})})
                    sites += [{**key, "sensor": sn} for sn in SENSORS]
                    preds = ["gp"] if group == "heavy" else list(cr.BASES)
                    for meth in methods:
                        for p in preds:
                            b = "krg" if p == "gp" else p
                            c = _value(cov, year, group, meth, b, i, DEFAULT_COV[(group, meth)](i, dp))
                            s = _value(isc, year, group, meth, b, i, DEFAULT_IS.get((group, meth), 1.1))
                            mets.append({**key, "predictor": p, "method": meth, "score": "abs", "cov": c,
                                         "share_loc90": 0.5, "width_finite": 2.0, "share_pairs_inf": 0.0,
                                         "is_finite": s, "is_mean": s, "n_test_pairs": 200})
            pd.DataFrame(mets).to_csv(d / "metrics.csv", index=False)
            pd.DataFrame(sites).to_csv(d / "sites.csv", index=False)
            pd.DataFrame(dep).to_csv(d / "deploy.csv", index=False)
            (d / "config.json").write_text(json.dumps(_cfg(year, heavy=group == "heavy")))
    return runs


def make_inputs(root: Path, pred_shift: float = 0.005, reverse: bool = False,
                years: YearsT | None = None) -> dict[str, Path]:
    """admin_units.csv, predictions, manifest and selection files of the fake setting."""
    inp = root / "inputs"
    inp.mkdir()
    out: dict[str, Path] = {}
    lines = []
    for year, (n, _synth, _dsha) in (years or YEARS).items():
        ds = cr.profile(year).dataset
        u = pd.DataFrame({"dataset": ds, "deploy": range(1000, 1000 + n), "unit_type": "state",
                          "unit_id": [f"{k:02d}" for k in range(n)], "n_targets": len(SENSORS), "n_observed": 50})
        up = inp / f"admin_units_{year}.csv"
        u.to_csv(up, index=False)
        rows = []
        for i in range(n):
            j = (n - 1 - i) if reverse else i
            for b in cr.BASES:
                rows.append({"dataset": ds, "deploy": 1000 + i, "unit_type": "state", "unit_id": f"{i:02d}",
                             "n_targets": 2, "base": b, "pred_loo_global_sc": 0.80 + 0.01 * j + pred_shift})
        pp = inp / f"pred_y{year}.csv"
        pd.DataFrame(rows).to_csv(pp, index=False)
        out[f"units_{year}"], out[f"pred_{year}"] = up, pp
        lines += [f"{_sha(up)}  {up}", f"{_sha(pp)}  {pp}"]
    mf = inp / "SHA256SUMS.txt"
    mf.write_text("\n".join(lines) + "\n")
    sel = inp / "selection.md"
    sel.write_text("# selection\n")
    pd.DataFrame([{"entry": "selection", "metric": "kind", "value": "M*"},
                  {"entry": "selection", "metric": "chosen", "value": "fam-f01-global"},
                  {"entry": "selection", "metric": "chosen_variant", "value": "gam_t_global_f01"}]).to_csv(
        sel.with_suffix(".csv"), index=False)
    out["manifest"], out["selection"] = mf, sel
    return out


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(root: Path, inp: dict[str, Path], created: str = "2020-01-01T00:00:00+00:00",
           out: Path | None = None, years: YearsT | None = None) -> tuple[int, Path]:
    fz = out or root / "frozen.json"
    years = years or YEARS
    argv = ["freeze", "--mstar-pool", "fam", "--mstar-variant", "gam_t_global_f01", "--mstar-synth-variant",
            "gam_t_global", "--mstar-synth-source", "ours", "--selection", str(inp["selection"]),
            "--predictions", *(f"{y}={inp[f'pred_{y}']}" for y in years), "--groups", *GROUPS,
            "--manifests", str(inp["manifest"]), "--out", str(fz), "--test-only", "--test-created", created]
    for year, (n, synth, sha) in years.items():
        argv += ["--test-year", f"{year}={inp[f'units_{year}']},{sha},{n}" + (",synth" if synth else "")]
    return cr.main(argv), fz


def report(root: Path, fz: Path, runs: Path, extra: list[str] | None = None, out: Path | None = None,
           years: YearsT | None = None) -> tuple[int, Path]:
    out = out or root / "out" / "report.md"
    rc = cr.main(["report", "--frozen", str(fz), "--runs", str(runs), "--years", *(years or YEARS), "--out", str(out),
                  *(extra or [])])
    return rc, out


def setup(tmp: Path, cov: Override | None = None, isc: Override | None = None, years: YearsT | None = None,
          **kw: object) -> tuple[Path, Path, dict[str, Path]]:
    inp = make_inputs(tmp, years=years, **kw)  # type: ignore[arg-type]
    rc, fz = freeze(tmp, inp, years=years)
    assert rc == 0
    return make_runs(tmp, cov, isc, years), fz, inp


def status(out: Path) -> dict[str, str]:
    c = pd.read_csv(out.with_suffix(".csv"), dtype=str, keep_default_na=False)
    s = c[c["metric"] == "status"].set_index("entry")["value"].to_dict()
    s["reading"] = c[(c["entry"] == "reading")]["value"].iloc[0]
    return s


# ----------------------------------------------------------------------------- readings


def test_all_hold(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path)
    rc, out = report(tmp_path, fz, runs)
    assert rc == 0
    s = status(out)
    assert s["reading"] == "confirmation passed"
    held = ("P1", "P2", "P4", "P5", "P6", "P8", "P9")
    assert {k: s[k] for k in held} == dict.fromkeys(held, "holds")
    assert s["P3"] == "not done" and s["P7"] == "report only"
    md = out.read_text()
    assert cr.TEST_BANNER in md and "frozen at 2020-01-01T00:00:00+00:00" in md
    assert cr.READING[0] in md
    sha = out.with_suffix(".sha256").read_text().split()
    assert sha[0] == _sha(out) and sha[2] == _sha(out.with_suffix(".csv"))
    assert "**`gam_t_global_f01` (M*)**" in md and "sw_snap_global" in md and "scp_b" in md


def test_three_cells_and_fail(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path, cov={("2022", "e17fam", "gam_t_global_f01", "lr"): 0.88})
    rc, out = report(tmp_path, fz, runs)
    assert rc == 0 and status(out)["reading"] == "nominal in 3 of 4 cells"
    assert status(out)["P2"] == "fails" and status(out)["P1"] == "holds"
    assert cr.READING[1] in out.read_text()
    t2 = tmp_path / "b"
    t2.mkdir()
    runs, fz, _inp = setup(t2, cov={("2022", "e17fam", "gam_t_global_f01", "lr"): 0.88,
                                    ("2024", "e17fam", "gam_t_global_f01", "krg"): 0.86})
    rc, out = report(t2, fz, runs)
    assert rc == 0 and status(out)["reading"] == "confirmation failed"
    assert cr.READING[2] in out.read_text()


def test_p5(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path, cov={("2022", "ours", "loo_global_sc", "krg"): 0.93})
    rc, out = report(tmp_path, fz, runs)
    assert rc == 0 and status(out)["P5"] == "fails" and status(out)["reading"] == "confirmation passed"
    t2 = tmp_path / "b"
    t2.mkdir()
    runs, fz, _inp = setup(t2, cov={("2024", "ours", "gam_nt_global", "lr"): 0.95})
    rc, out = report(t2, fz, runs)
    assert rc == 0 and status(out)["P5"] == "fails" and status(out)["reading"] == "confirmation passed"


def test_p6(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path, isc={("2022", "heavy", "sw_snap_global", "*"): 0.9})
    rc, out = report(tmp_path, fz, runs)
    assert rc == 0 and status(out)["P6"] == "fails"
    t2 = tmp_path / "b"
    t2.mkdir()
    runs, fz, _inp = setup(t2, cov={("2024", "heavy", "sw_snap_global", "*"): 0.87})
    rc, out = report(t2, fz, runs)
    assert rc == 0 and status(out)["P6"] == "fails" and status(out)["reading"] == "confirmation passed"


def test_p8(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path, reverse=True)
    rc, out = report(tmp_path, fz, runs)
    assert rc == 0 and status(out)["P8"] == "fails"
    c = pd.read_csv(out.with_suffix(".csv"))
    rho = c[(c["entry"] == "P8") & (c["metric"] == "rho")]["value"].astype(float)
    assert (rho == -1.0).all() and len(rho) == 4
    t2 = tmp_path / "b"
    t2.mkdir()
    runs, fz, _inp = setup(t2, pred_shift=0.05)
    rc, out = report(t2, fz, runs)
    assert rc == 0 and status(out)["P8"] == "fails"


# ----------------------------------------------------------------------------- refusals


def test_prediction_or_manifest_changed(tmp_path: Path) -> None:
    runs, fz, inp = setup(tmp_path)
    p = inp["pred_2024"]
    p.write_text(p.read_text() + "\n")
    rc, out = report(tmp_path, fz, runs)
    assert rc == 2 and not out.exists()
    t2 = tmp_path / "b"
    t2.mkdir()
    runs, fz, inp = setup(t2)
    u = inp["units_2022"]
    u.write_text(u.read_text().replace(",50", ",51"))
    rc, out = report(t2, fz, runs)
    assert rc == 2 and not out.exists()


def test_old_output_or_other_data(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path)
    f = runs / "y2022" / "heavy" / "blk" / "metrics.csv"
    os.utime(f, (1_000_000_000, 1_000_000_000))
    rc, out = report(tmp_path, fz, runs)
    assert rc == 2 and not out.exists()
    t2 = tmp_path / "b"
    t2.mkdir()
    runs, fz, _inp = setup(t2)
    (runs / "y2024" / "cheap" / "blk" / "config.json").write_text(json.dumps(
        {"environment": {"input_sha256": {"aqs_pm25.npz": "c" * 64}}}))
    rc, out = report(t2, fz, runs)
    assert rc == 2 and not out.exists()


def test_incomplete(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path)
    d = runs / "y2024" / "e17fam" / "blk"
    t = pd.read_csv(d / "targets.csv")
    t[t["deploy"] != 1002].to_csv(d / "targets.csv", index=False)
    dep = pd.read_csv(d / "deploy.csv")
    dep[dep["deploy"] != 1002].to_csv(d / "deploy.csv", index=False)
    rc, out = report(tmp_path, fz, runs)
    assert rc == 1 and not out.exists()
    rc, out = report(tmp_path, fz, runs, ["--allow-incomplete"])
    assert rc == 0 and cr.INCOMPLETE_BANNER in out.read_text()
    ev = ROOT / "evidence" / "_test_e17_conf_report_should_not_exist.md"
    rc, _o = report(tmp_path, fz, runs, ["--allow-incomplete"], out=ev)
    assert rc == 2 and not ev.exists() and not ev.with_suffix(".csv").exists()
    t2 = tmp_path / "b"
    t2.mkdir()
    runs, fz, _inp = setup(t2)
    d = runs / "y2022" / "ours" / "blk"
    t = pd.read_csv(d / "targets.csv")
    t[t["variant"] != "gam_nt_global"].to_csv(d / "targets.csv", index=False)
    rc, out = report(t2, fz, runs)
    assert rc == 1 and not out.exists()


def test_freeze_refusals(tmp_path: Path) -> None:
    inp = make_inputs(tmp_path)
    rc, fz = freeze(tmp_path, inp)
    assert rc == 0
    before = _sha(fz)
    rc, _f = freeze(tmp_path, inp)
    assert rc == 2 and _sha(fz) == before
    ev = ROOT / "evidence" / "_test_e17_frozen_should_not_exist.json"
    rc, _f = freeze(tmp_path, inp, out=ev)
    assert rc == 2 and not ev.exists()
    frozen = json.loads(fz.read_text())
    assert frozen["test_only"] is True and frozen["mstar"]["label"] == "fam-f01-global"
    assert [y["year"] for y in frozen["years"]] == ["2024", "2022"]
    assert "AQS 2024 leave-one-state-out" in frozen["predictions_text"]["P1"]["text"] and "gam_t_global_f01" in \
        frozen["predictions_text"]["P1"]["text"]
    assert {e["path"] for e in frozen["files"]["code"]} == set(cr.CODE_FILES)
    assert cr.mstar_problems(cr.MStar("fam", "gam_t_global_o25", "gam_t_global", "ours"), GROUPS)
    assert cr.mstar_problems(cr.MStar("geo", "gam_t_match_f01", "gam_t_match", "ours"), GROUPS)  # lacks e17geo
    assert not cr.mstar_problems(MSTAR, GROUPS)
    assert cr.mstar_problems(cr.MStar("fam", "gam_t_global_f01", "gam_t_match", "ours"), GROUPS)
    assert not cr.selection_problems(inp["selection"], MSTAR)
    assert cr.selection_problems(inp["selection"], cr.MStar("fam", "gam_t_match_f01", "gam_t_match", "ours"))


@pytest.mark.parametrize("spec", ["2024=a.csv,xyz,4", "2024=a.csv", "a.csv,{},4".format("a" * 64)])
def test_bad_test_year(spec: str) -> None:
    with pytest.raises(ValueError):
        cr.parse_test_year(spec)


# ----------------------------------------------------------------------------- 10 without AURN: unchanged outputs

# Outputs of the three runs below written by the script before AURN was added (2026-11-12): sha256 of the csv, and of
# the markdown with the temporary path, the frozen file's sha256 and the generation-time line taken out.
OLD_P3_REASON = "AURN 2024 is not in this confirmation run (section 19 of cloud/RUNBOOK.md has only AQS); write 'not done', not counted as a failure"
BEFORE_AURN: dict[str, tuple[dict[str, object], str, str]] = {
    "default": ({}, "929b58d036a7ba1aa52ef200a82bc25d07701bb4d5936abaca489795817e9bc2",
                "514dc2626b83a969d4924eeaf483988b762d0cadff6abeb0a65d4e8205f50ff0"),
    "three": ({"cov": {("2022", "e17fam", "gam_t_global_f01", "lr"): 0.88}},
              "b18b4928d899397cc28e7ea7c8a64c8772b4679abd4d0eb1792bdd155a0b6d89",
              "69845ccc02b6a0614388924cef1a61590269f27f5dba6d57f225dbbb4dbfba75"),
    "p8rev": ({"reverse": True}, "bea1b0660aa65702daeb8232525af1fbf311ba943684b5db41b233fe58e67fb1",
              "634fb9b55e3b86d1647bf93e78f53ff7e59c4119ccf64b25e71a0c873641847a"),
}


def _without_p9_md(md: str) -> str:
    """The markdown without what P9 added: its section, the hcp_jk rows of the comparison table, P1–P9."""
    out: list[str] = []
    skip = False
    for ln in md.splitlines():
        if ln.startswith("### P9:"):
            skip = True
        elif skip and ln.startswith("## "):
            skip = False
        if not skip and not ln.startswith("| e17fam | `hcp_jk` |"):
            out.append(ln.replace("## P1–P9 (", "## P1–P8 ("))
    return "\n".join(out) + "\n"


def _without_p9_csv(path: Path) -> bytes:
    """The long csv without the P9 rows and the hcp_jk rows of the comparison table, written as the script writes."""
    c = pd.read_csv(path, dtype=str, keep_default_na=False)
    c = c[(c["entry"] != "P9") & ~((c["entry"] == "compare") & (c["method"] == cr.HCP))]
    return c.to_csv(index=False).encode()


def _normalised_md(md: str, tmp: Path, frozen_sha: str) -> str:
    text = md.replace(str(tmp.resolve()), "<TMP>").replace(str(tmp), "<TMP>").replace(frozen_sha, "<FSHA>")
    text = _without_p9_md(text.replace(cr.P3_NOT_DONE, OLD_P3_REASON))  # the one line changed on purpose
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith("- Generated")) + "\n"


@pytest.mark.parametrize("case", sorted(BEFORE_AURN))
def test_without_aurn_unchanged(tmp_path: Path, case: str) -> None:
    kw, md_sha, csv_sha = BEFORE_AURN[case]
    runs, fz, _inp = setup(tmp_path, **kw)  # type: ignore[arg-type]
    rc, out = report(tmp_path, fz, runs)
    assert rc == 0
    assert hashlib.sha256(_without_p9_csv(out.with_suffix(".csv"))).hexdigest() == csv_sha
    md = _normalised_md(out.read_text(), tmp_path, _sha(fz))
    assert hashlib.sha256(md.encode()).hexdigest() == md_sha
    assert status(out)["P3"] == "not done"
    frozen = json.loads(fz.read_text())
    assert frozen["aurn2024_included"] is False and "report_only" not in frozen
    assert frozen["predictions_text"]["P3"]["criterion"] == {"kind": "not_done", "reason": cr.P3_NOT_DONE}


def test_report_years_default_all_frozen(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path)
    out = tmp_path / "out" / "r.md"
    assert cr.main(["report", "--frozen", str(fz), "--runs", str(runs), "--out", str(out)]) == 0
    assert status(out)["reading"] == "confirmation passed"


# ----------------------------------------------------------------------------- 11 with AURN 2024


def test_aurn_p3_holds(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path, years=YEARS3)
    rc, out = report(tmp_path, fz, runs, years=YEARS3)
    assert rc == 0
    s = status(out)
    assert s["P3"] == "holds" and s["reading"] == "confirmation passed"
    held = ("P1", "P2", "P4", "P5", "P6", "P8", "P9")
    assert {k: s[k] for k in held} == dict.fromkeys(held, "holds")
    c = pd.read_csv(out.with_suffix(".csv"), dtype=str, keep_default_na=False)
    p3 = c[(c["entry"] == "P3") & (c["metric"] == "nominal")]
    assert sorted(p3["base"]) == ["krg", "lr"] and set(p3["year"]) == {AURN} and set(p3["value"]) == {"True"}
    assert set(c[c["entry"] == "P8"]["year"]) - {""} == {"2024", "2022"}  # P8 stays AQS only
    assert set(c[c["entry"] == "P9"]["year"]) - {""} == {"2024", "2022"}  # so does P9
    ap = c[c["entry"] == "aurn_pred"]
    assert set(ap["metric"]) == {"n", "rho", "pred_mean", "actual_mean", "mean_diff"} and "holds" not in set(ap["metric"])
    assert ap[(ap["metric"] == "rho")]["value"].astype(float).eq(1.0).all()
    cmp_ = c[(c["entry"] == "compare") & (c["year"] == AURN)]
    assert set(cmp_["split"]) == {"admin", "cluster", "isolated", "random"}
    assert set(cmp_["source"]) == {"ours", "cheap", "heavy", "e17fam"}
    md = out.read_text()
    for text in ("AURN 2024 leave-one-region-out · KRG", "AURN 2024 random · LR", "### AURN 2024",
                 "## AURN 2024: predicted and actual SCP-b (report only, P8 criterion not applied)", "10 each of cluster, isolated, random"):
        assert text in md, text
    frozen = json.loads(fz.read_text())
    assert frozen["aurn2024_included"] is True
    crit = frozen["predictions_text"]["P3"]["criterion"]
    assert crit["kind"] == "nominal" and crit["verdict"] is False and crit["cells"] == [[AURN, "admin", b] for b in cr.BASES]
    y3 = {y["year"]: y for y in frozen["years"]}[AURN]
    assert y3["role"] == "aurn" and y3["dataset"] == "aurn_pm25" and y3["synth_deploys"] == list(range(30, 40))
    assert [y["role"] for y in frozen["years"]] == ["primary", "second", "aurn"]


def test_aurn_p3_fails_reading_unchanged(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path, cov={(AURN, "e17fam", "gam_t_global_f01", "*"): 0.85}, years=YEARS3)
    rc, out = report(tmp_path, fz, runs, years=YEARS3)
    assert rc == 0
    s = status(out)
    assert s["P3"] == "fails" and s["reading"] == "confirmation passed" and s["P1"] == s["P2"] == "holds"
    t2 = tmp_path / "b"
    t2.mkdir()
    runs, fz, _inp = setup(t2, cov={(AURN, "e17fam", "gam_t_global_f01", "lr"): 0.85}, years=YEARS3)
    rc, out = report(t2, fz, runs, years=YEARS3)
    assert rc == 0 and status(out)["P3"] == "fails" and status(out)["reading"] == "confirmation passed"
    t3 = tmp_path / "c"
    t3.mkdir()  # P2 fails in one cell, P3 holds: still 3 of the 4 AQS cells
    runs, fz, _inp = setup(t3, cov={("2022", "e17fam", "gam_t_global_f01", "lr"): 0.88}, years=YEARS3)
    rc, out = report(t3, fz, runs, years=YEARS3)
    assert rc == 0 and status(out)["P3"] == "holds" and status(out)["reading"] == "nominal in 3 of 4 cells"


def test_aurn_incomplete_and_not_read(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path, years=YEARS3)
    rc, out = report(tmp_path, fz, runs)  # aurn2024 frozen but not read
    assert rc == 1 and not out.exists()
    d = runs / AURN / "ours" / "blk"
    for name in ("targets.csv", "deploy.csv"):
        t = pd.read_csv(d / name)
        t[~((t["scheme"] == "random") & (t["deploy"] == 31))].to_csv(d / name, index=False)
    rc, out = report(tmp_path, fz, runs, years=YEARS3)
    assert rc == 1 and not out.exists()
    rc, out = report(tmp_path, fz, runs, ["--allow-incomplete"], years=YEARS3)
    assert rc == 0 and "random: 1 deployment(s) missing (31)" in out.read_text()


def test_aurn_wrong_data_sha(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path, years=YEARS3)
    (runs / AURN / "heavy" / "blk" / "config.json").write_text(json.dumps(
        {"environment": {"clean_npz_sha256": {"aurn_pm25.npz": "a" * 64}}}))  # the AQS 2024 value, not AURN's
    rc, out = report(tmp_path, fz, runs, years=YEARS3)
    assert rc == 2 and not out.exists()


def test_freeze_years_and_prediction_names(tmp_path: Path) -> None:
    assert cr.prediction_year("evidence/E17_conf_predictions_aurn2024.csv") == (
        AURN, Path("evidence/E17_conf_predictions_aurn2024.csv"))
    assert cr.prediction_year("evidence/E17_conf_predictions_y2022.csv")[0] == "2022"
    assert cr.profile(AURN).dataset == "aurn_pm25" and cr.profile("2024").dataset == "aqs_pm25"
    assert cr.run_tag(AURN) == AURN and cr.run_tag("2024") == "y2024"
    assert cr.CONF_YEARS[AURN].data_key == "data_e17/aurn2024/clean/aurn_pm25.npz"
    inp = make_inputs(tmp_path)
    argv = ["freeze", "--mstar-pool", "fam", "--mstar-variant", "gam_t_global_f01", "--mstar-synth-variant",
            "gam_t_global", "--mstar-synth-source", "ours", "--selection", str(inp["selection"]), "--predictions",
            f"2024={inp['pred_2024']}", f"2022={inp['pred_2022']}", "--groups", *GROUPS, "--manifests",
            str(inp["manifest"]), "--out", str(tmp_path / "f.json"), "--test-only", "--years", "2024", "--test-year",
            f"2024={inp['units_2024']},{'a' * 64},4,synth", "--test-year", f"2022={inp['units_2022']},{'b' * 64},3"]
    assert cr.main(argv) == 2 and not (tmp_path / "f.json").exists()  # --years with --test-year
    plan = tmp_path / "plan.md"
    plan.write_text("no sha here\n")
    assert cr.aurn_plan_problems(cr.CONF_YEARS[AURN], plan)
    plan.write_text(f"| x | {cr.CONF_YEARS[AURN].data_sha256} |\n")
    assert not cr.aurn_plan_problems(cr.CONF_YEARS[AURN], plan)


def test_freeze_real_inputs_with_aurn(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The real frozen inputs pass every freeze check except the (absent) selection; nothing is written.

    Reads only sha256 of the real files (manifests, data, predictions) and the plan; no method is run.
    """
    preds = [ROOT / "evidence" / f"E17_conf_predictions_{t}.csv" for t in ("y2024", "y2022", "aurn2024")]
    need = [*preds, ROOT / cr.AURN_MANIFEST, ROOT / cr.AURN_INPUTS_PLAN, *(ROOT / m for m in cr.DEFAULT_MANIFESTS),
            *(ROOT / y.data_key for y in cr.CONF_YEARS.values())]
    if not all(p.is_file() for p in need):
        pytest.skip("real confirmation inputs not present")
    out = tmp_path / "frozen.json"
    argv = ["freeze", "--mstar-pool", "fam", "--mstar-variant", "gam_t_global_f01", "--mstar-synth-variant",
            "gam_t_global", "--mstar-synth-source", "ours", "--selection", str(tmp_path / "no_selection.md"),
            "--predictions", *map(str, preds), "--groups", *GROUPS, "--out", str(out)]
    with caplog.at_level("ERROR"):
        assert cr.main(argv) == 2
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert errors and all(e.startswith("selection:") for e in errors), errors
    assert not out.exists()
    caplog.clear()
    with caplog.at_level("ERROR"):  # AQS only: the AURN prediction file is one too many
        assert cr.main([*argv, "--years", "2024", "2022"]) == 2
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert any("prediction files for years" in e for e in errors)


# ----------------------------------------------------------------------------- 12 P9: M* against hcp_jk

P9_TEXT = ("P9 (added on 2026-11-13 after the end of the development "
           "stage and before the freeze; not part of the criterion of "
           "'confirmation passed'): the interval score of {M} is below "
           "that of the published grouped conformal baseline `hcp_jk` "
           "(residuals of the other states held out as whole blocks, "
           "states weighted equally, an atom of 1/(K+1) at +∞, no scale): "
           "on leave-one-state-out of AQS in both years, the lower end of "
           "the 95% interval of the paired ratio 'hcp_jk ÷ M*' > 1 (KRG). "
           "The coverage of `hcp_jk` is reported as it is.")


def _p9_rows(out: Path) -> pd.DataFrame:
    c = pd.read_csv(out.with_suffix(".csv"), dtype=str, keep_default_na=False)
    return c[c["entry"] == "P9"]


def test_p9_holds_and_fails(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path)
    rc, out = report(tmp_path, fz, runs)
    assert rc == 0 and status(out)["P9"] == "holds"
    p9 = _p9_rows(out)
    r = p9[p9["metric"] == "ratio_hcp_over_mstar_gm"]
    assert sorted(r["year"]) == ["2022", "2024"] and set(r["base"]) == {"krg"}
    assert all(abs(float(v) - 1.3) < 1e-6 for v in r["value"])
    assert set(p9[p9["metric"] == "ratio_lo_gt_1"]["value"]) == {"True"}
    hn = p9[p9["metric"] == "hcp_nominal"]
    assert len(hn) == 4 and set(hn["value"]) == {"True"} and set(hn["method"]) == {"hcp_jk"}
    assert set(hn["source"]) == {"e17fam"}
    md = out.read_text()
    assert "### P9: **holds**" in md and "## P1–P9 (" in md and cr.P9_READING not in md
    assert md.index("### P8:") < md.index("### P9:") < md.index("## Comparison table")
    assert "AQS 2024 leave-one-state-out · KRG: `hcp_jk` ÷ M* interval-score ratio 1.300" in md and "(report only)" in md
    t2 = tmp_path / "b"
    t2.mkdir()  # hcp_jk scores below M* in 2022 (KRG): P9 fails, the overall reading does not move
    runs, fz, _inp = setup(t2, isc={("2022", "e17fam", "hcp_jk", "krg"): 0.9})
    rc, out = report(t2, fz, runs)
    s = status(out)
    assert rc == 0 and s["P9"] == "fails" and s["reading"] == "confirmation passed"
    assert {k: s[k] for k in ("P1", "P2", "P4", "P5", "P6", "P8")} == dict.fromkeys(("P1", "P2", "P4", "P5", "P6", "P8"),
                                                                                    "holds")
    assert cr.P9_READING in out.read_text()
    t3 = tmp_path / "c"
    t3.mkdir()  # LR scores and hcp_jk coverage are reported only
    runs, fz, _inp = setup(t3, cov={("2024", "e17fam", "hcp_jk", "*"): 0.80, ("2022", "e17fam", "hcp_jk", "*"): 0.80},
                           isc={("2024", "e17fam", "hcp_jk", "lr"): 0.5, ("2022", "e17fam", "hcp_jk", "lr"): 0.5})
    rc, out = report(t3, fz, runs)
    assert rc == 0 and status(out)["P9"] == "holds"
    p9 = _p9_rows(out)
    assert set(p9[p9["metric"] == "hcp_nominal"]["value"]) == {"False"}
    assert {float(v) for v in p9[p9["metric"] == "hcp_below85"]["value"]} == {1.0}


def test_p9_missing_hcp(tmp_path: Path) -> None:
    runs, fz, _inp = setup(tmp_path)
    d = runs / "y2024" / "e17fam" / "blk"
    t = pd.read_csv(d / "targets.csv")
    t[t["variant"] != cr.HCP].to_csv(d / "targets.csv", index=False)
    rc, out = report(tmp_path, fz, runs)
    assert rc == 1 and not out.exists()
    rc, out = report(tmp_path, fz, runs, ["--allow-incomplete"])
    assert rc == 0 and status(out)["P9"] == "undetermined" and status(out)["reading"] == "confirmation passed"
    md = out.read_text()
    assert "missing hcp_jk · krg, hcp_jk · lr" in md


def test_p9_frozen_text_and_groups(tmp_path: Path) -> None:
    assert cr.P_TEMPLATES["P9"] == P9_TEXT
    assert cr.READING[-1] == "P9 fails: the paper cannot write that M* is narrower than the grouped conformal baseline, and the method contribution is narrowed accordingly; for the authors to decide."
    assert cr.VERDICTS == ("confirmation passed", "nominal in 3 of 4 cells", "confirmation failed")
    inp = make_inputs(tmp_path)
    rc, fz = freeze(tmp_path, inp)
    assert rc == 0
    frozen = json.loads(fz.read_text())
    assert list(frozen["predictions_text"]) == [f"P{k}" for k in range(1, 10)]
    p9 = frozen["predictions_text"]["P9"]
    assert p9["text"] == P9_TEXT.format(M=cr.mstar_text(MSTAR))
    crit = p9["criterion"]
    assert crit["kind"] == "p9" and crit["years"] == ["2024", "2022"] and crit["bases"] == list(cr.BASES)
    assert crit["hcp"] == {"group": "e17fam", "variant": "hcp_jk"} and crit["ratio_base"] == "krg"
    assert frozen["reading"][-1] == cr.P9_READING and frozen["schema"] == "e17_frozen/1"
    geo = cr.MStar("geo", "gam_t_global_f01", "gam_t_global", "ours")
    assert any("e17fam" in p for p in cr.mstar_problems(geo, ["ours", "cheap", "heavy", "e17geo"]))
    assert not cr.mstar_problems(geo, ["ours", "cheap", "heavy", "e17geo", "e17fam"])
    assert cr.required("e17fam", "admin", MSTAR) == {("hcp_jk",), ("gam_t_global_f01",)}
    assert cr.required("e17fam", "admin", geo) == {("hcp_jk",)}
    assert cr.required("e17fam", "admin", MSTAR, p9=False) == {("gam_t_global_f01",)}


def test_frozen_without_p9(tmp_path: Path) -> None:
    """A frozen file written before P9 was added: read without P9, on outputs without hcp_jk."""
    runs, fz, _inp = setup(tmp_path)
    old = json.loads(fz.read_text())
    del old["predictions_text"]["P9"]
    old["reading"] = old["reading"][:4]
    fz_old = tmp_path / "frozen_old.json"
    fz_old.write_text(json.dumps(old, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for year in YEARS:
        d = runs / cr.run_tag(year) / "e17fam" / "blk"
        t = pd.read_csv(d / "targets.csv")
        t[t["variant"] != cr.HCP].to_csv(d / "targets.csv", index=False)
    rc, out = report(tmp_path, fz_old, runs)
    assert rc == 0
    s = status(out)
    assert s["reading"] == "confirmation passed" and "P9" not in s and s["P8"] == "holds"
    md = out.read_text()
    assert "no P9 in the frozen file" in md and "## P1–P8 (" in md and "### P9" not in md
    assert _p9_rows(out).empty
