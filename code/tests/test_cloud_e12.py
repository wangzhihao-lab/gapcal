"""Tests of the E12 cloud tools: cloud/make_jobs.py --phase e12 and cloud/check_chunk.py --kind ours|cheap|heavy.

The job list is checked against plan/E12_design.md (ranges, method groups), against the parser of
cloud/run_pool_mem.py and for its order (probe chunks first, interleaved). check_chunk is run on small hand-made CSVs;
the expected methods and variants come from the drivers (code/uk_e7.py, code/uk_e7_heavy.py, code/e11_dev.py,
code/e12_ours.py). No experiment is run.

Run (from the project root):
    .venv/bin/python -I -m pytest code/tests/test_cloud_e12.py -q
"""

from __future__ import annotations

import csv
import itertools
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
sys.path.insert(0, str(ROOT / "code"))
import check_chunk as cc
import make_jobs as mj
import run_pool_mem as rpm

ID_RE = re.compile(r"[A-Za-z0-9._-]+")
OURS_WANT = {"aqi36": (30, 80), "aqi437": (30, 80), "aurn_pm25": (30, 80), "nrel_al": (30, 80),
             "metr_la": (20, 70), "pems_bay": (20, 70), "aqs_pm25": (10, 30)}  # task of 2026-11-11
OPP_WANT = {"aqi36": (30, 300), "aqi437": (30, 200), "aurn_pm25": (30, 150), "nrel_al": (30, 150),
            "aqs_pm25": (10, 50), "metr_la": (20, 150), "pems_bay": (20, 150)}  # plan/E12_design.md section 1
AQI_SET = "--method-set snap condconf jx jx_dist sw_pool fx"
ALL_SET = "--method-set snap condconf jx jx_dist"


# ----------------------------------------------------------------------------- make_jobs --phase e12


def _write_list(tmp_path: Path, *extra: str) -> tuple[list[str], list[rpm.Job]]:
    out = tmp_path / "jobs_e12.txt"
    assert mj.main(["--phase", "e12", "--out", str(out), *extra]) == 0
    text = out.read_text()
    return text.splitlines(), rpm.parse_list(rpm.filtered_lines(text))


def _args(cmd: str) -> list[str]:
    """Arguments of the driver part of a command (before the check)."""
    return shlex.split(cmd.split(" && ", 1)[0].replace("${POOL_RESUME:-}", ""))


def _opt(args: list[str], name: str) -> list[str]:
    """Values of an option (up to the next --option)."""
    k = args.index(name) + 1
    out = []
    while k < len(args) and not args[k].startswith("--"):
        out.append(args[k])
        k += 1
    return out


def test_e12_constants() -> None:
    """Ranges, seconds and method groups agree with plan/E12_design.md and code/e12_opponents.py."""
    import e12_opponents as eopp

    assert mj.E12_OURS_RANGES == OURS_WANT and mj.E12_OPP_RANGES == OPP_WANT == mj.FULL_RANGES
    assert all(OURS_WANT[d][0] == OPP_WANT[d][0] for d in OPP_WANT)
    assert {d: b - a for d, (a, b) in OURS_WANT.items()} == {**dict.fromkeys(OPP_WANT, 50), "aqs_pm25": 20}
    assert all(set(mj.E12_SEC_PER_DEPLOY[d]) == set(OPP_WANT) for d in mj.E12_DRIVERS)
    assert mj.E12_SEC_PER_DEPLOY["ours"]["aqi437"] == 590.0 and mj.E12_SEC_PER_DEPLOY["cheap"]["aqi36"] == 3.5
    assert mj.E12_SEC_PER_DEPLOY["heavy"]["aqs_pm25"] == 350.0
    assert mj.HEAVY_GROUPS_ALL == eopp.OPEN_ALL and mj.HEAVY_GROUPS_AQI == eopp.OPEN_AQI and mj.HEAVY_AQI == eopp.AQI
    assert {d: b for d, (_a, b) in OPP_WANT.items()} == eopp.E12_DEPLOYS
    assert mj.heavy_method_set("aqi437") == ("snap", "condconf", "jx", "jx_dist", "sw_pool", "fx")
    assert mj.heavy_method_set("metr_la") == ("snap", "condconf", "jx", "jx_dist")


@pytest.mark.parametrize("start,end,sec", [(30, 300, 3.5), (30, 80, 590.0), (20, 70, 365.0), (32, 80, 80.0),
                                           (10, 50, 122.0), (5, 6, 1000.0), (0, 3, 1.0)])
def test_e12_chunk_ranges(start: int, end: int, sec: float) -> None:
    """Chunks cover the range once, are near-equal and about 8 minutes (or one deployment) long."""
    chunks = mj.e12_chunk_ranges(start, end, sec)
    assert [i for a, b in chunks for i in range(a, b)] == list(range(start, end))
    sizes = [b - a for a, b in chunks]
    assert max(sizes) - min(sizes) <= 1
    for a, b in chunks:
        est = (b - a) * sec
        assert b - a == 1 or est <= 1.5 * mj.E12_CHUNK_TARGET_SEC + sec, (a, b, est)
    if (end - start) * sec >= mj.E12_CHUNK_TARGET_SEC:
        assert all((b - a) * sec >= 0.5 * mj.E12_CHUNK_TARGET_SEC for a, b in chunks)
    with pytest.raises(ValueError):
        mj.e12_chunk_ranges(3, 3, sec)


def test_e12_list(tmp_path: Path) -> None:
    """Three columns readable by run_pool_mem; every deployment once per driver; probes first; method sets."""
    lines, jobs = _write_list(tmp_path)
    assert all(len(ln.split("\t")) == 3 for ln in lines) and len(jobs) == len(lines)
    ids = [j.id for j in jobs]
    assert len(set(ids)) == len(ids) and all(ID_RE.fullmatch(i) for i in ids)
    want_cls = {f"{d}_{ds}" for d in ("ours", "cheap", "heavy") for ds in OPP_WANT}
    assert {j.cls for j in jobs} == want_cls and len(want_cls) == 21
    seen: dict[tuple[str, str, str], list[int]] = {}
    for j in jobs:
        driver = j.cls.split("_", 1)[0]
        args = _args(j.cmd)
        script = {"ours": ["code/e12_ours.py", "run"], "cheap": ["code/e12_opponents.py", "cheap"],
                  "heavy": ["code/e12_opponents.py", "heavy"]}[driver]
        assert args[:4] == [".venv/bin/python", "-I", *script]
        ds, sch = _opt(args, "--datasets"), _opt(args, "--schemes")
        assert len(ds) == 1 and len(sch) == 1 and j.cls == f"{driver}_{ds[0]}"
        a, b = int(_opt(args, "--deploy-start")[0]), int(_opt(args, "--deploy-end")[0])
        block = f"{ds[0]}_{sch[0]}_{a}_{b}"
        assert j.id == f"{driver}_{block}"
        assert _opt(args, "--out-dir") == [f"runs/e12_{driver}/{block}"]
        assert _opt(args, "--log-file") == [f"logs/e12_{driver}_{block}.log"]
        assert _opt(args, "--splits-dir") == ["splits/cloud_c9i_20261111"] and _opt(args, "--data-dir") == ["data"]
        assert "--no-ablation" not in args
        run_part, check_part = j.cmd.split(" && ")
        assert run_part.endswith(" ${POOL_RESUME:-}") and j.cmd.count("${POOL_RESUME:-}") == 1
        check = shlex.split(check_part)
        assert check[:3] == [".venv/bin/python", "-I", "cloud/check_chunk.py"]
        assert _opt(check, "--kind") == [driver] and _opt(check, "--out-dir") == [f"runs/e12_{driver}/{block}"]
        assert (_opt(check, "--dataset"), _opt(check, "--scheme")) == (ds, sch)
        assert (_opt(check, "--deploy-start"), _opt(check, "--deploy-end")) == ([str(a)], [str(b)])
        if driver == "heavy":
            want_set = AQI_SET if ds[0] in ("aqi36", "aqi437") else ALL_SET
            assert f" {want_set} " in run_part + " " and check_part.endswith(want_set)
        else:
            assert "--method-set" not in j.cmd
        seen.setdefault((driver, ds[0], sch[0]), []).extend(range(a, b))
    for driver in ("ours", "cheap", "heavy"):
        ranges = OURS_WANT if driver == "ours" else OPP_WANT
        for ds, (a, b) in ranges.items():
            for sch in ("random", "cluster", "isolated"):
                assert sorted(seen[(driver, ds, sch)]) == list(range(a, b)), (driver, ds, sch)
    assert len(seen) == 63
    # probes: 42 one-deployment chunks of the cluster scheme, the first two deployments of every class
    probes, rest = jobs[:42], jobs[42:]
    for j in probes:
        args = _args(j.cmd)
        a, b = int(_opt(args, "--deploy-start")[0]), int(_opt(args, "--deploy-end")[0])
        driver, ds = j.cls.split("_", 1)
        first = (OURS_WANT if driver == "ours" else OPP_WANT)[ds][0]
        assert _opt(args, "--schemes") == ["cluster"] and b == a + 1 and a in (first, first + 1), j.id
    assert sorted(j.cls for j in probes) == sorted(2 * list(want_cls))
    assert all(x.cls != y.cls for x, y in itertools.pairwise(probes)), "same class adjacent among probes"
    assert [j.cls for j in probes[:21]] == [j.cls for j in probes[21:]]  # round 1: first probes, round 2: second
    est = [mj.E12_SEC_PER_DEPLOY[j.cls.split("_", 1)[0]][j.cls.split("_", 1)[1]]
           * (int(_opt(_args(j.cmd), "--deploy-end")[0]) - int(_opt(_args(j.cmd), "--deploy-start")[0]))
           for j in rest]
    assert est == sorted(est, reverse=True)
    for j in rest:  # no later chunk repeats a probe deployment of its cell
        args = _args(j.cmd)
        if _opt(args, "--schemes") == ["cluster"]:
            driver, ds = j.cls.split("_", 1)
            first = (OURS_WANT if driver == "ours" else OPP_WANT)[ds][0]
            assert int(_opt(args, "--deploy-start")[0]) >= first + 2, j.id
    assert sum(1 for j in mj.make_e12_jobs() if j.probe) == 42


def test_e12_dry_run_options(tmp_path: Path) -> None:
    """--only-datasets and --limit-per-cell give the small local list; --out-root / --log-stem move the outputs."""
    _lines, jobs = _write_list(tmp_path, "--only-datasets", "aqi36", "aurn_pm25", "--limit-per-cell", "2",
                               "--out-root", "runs/_e12_dryrun", "--log-stem", "e12_dryrun")
    assert {j.cls for j in jobs} == {f"{d}_{ds}" for d in ("ours", "cheap", "heavy") for ds in ("aqi36", "aurn_pm25")}
    seen: dict[tuple[str, str, str], list[int]] = {}
    for j in jobs:
        args = _args(j.cmd)
        driver = j.cls.split("_", 1)[0]
        ds, sch = _opt(args, "--datasets")[0], _opt(args, "--schemes")[0]
        a, b = int(_opt(args, "--deploy-start")[0]), int(_opt(args, "--deploy-end")[0])
        assert _opt(args, "--out-dir") == [f"runs/_e12_dryrun/e12_{driver}/{ds}_{sch}_{a}_{b}"]
        assert _opt(args, "--log-file") == [f"logs/e12_dryrun_{driver}_{ds}_{sch}_{a}_{b}.log"]
        seen.setdefault((driver, ds, sch), []).extend(range(a, b))
    for (driver, ds, _sch), deps in seen.items():
        a = (OURS_WANT if driver == "ours" else OPP_WANT)[ds][0]
        assert sorted(deps) == [a, a + 1]
    assert len(seen) == 18
    assert sum(j.id.split("_")[-3] == "cluster" for j in jobs[:12]) == 12  # the 12 probes are the cluster cells
    assert len(jobs) == 12 + 12  # random and isolated: one chunk of 2 deployments each
    jobs1 = mj.make_e12_jobs(["aqi36"], limit_per_cell=1)
    assert len(jobs1) == 9 and sum(j.probe for j in jobs1) == 3


def test_e12_bad_options(tmp_path: Path) -> None:
    """Options of the other phases are refused with e12, and the dry-run options without it."""
    out = str(tmp_path / "x.txt")
    assert mj.main(["--phase", "e12", "--out", out, "--datasets", "aqi36"]) == 2
    assert mj.main(["--phase", "e12", "--out", out, "--per-chunk", "3"]) == 2
    assert mj.main(["--phase", "e12", "--out", out, "--limit-per-cell", "0"]) == 2
    assert mj.main(["--phase", "full", "--out", out, "--limit-per-cell", "2"]) == 2
    assert not Path(out).exists()


# ----------------------------------------------------------------------------- check_chunk --kind


def _csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _deploy(d: Path, deps: list[int], ds: str = "aqi36", sch: str = "cluster") -> None:
    _csv(d / "deploy.csv", ["dataset", "scheme", "deploy", "sec_total"], [[ds, sch, i, 1.0] for i in deps])


def _metrics(d: Path, keys: dict[int, set[tuple[str, str, str]]], ds: str = "aqi36", sch: str = "cluster") -> None:
    rows = [[ds, sch, i, p, m, s, 0.9] for i, ks in keys.items() for p, m, s in sorted(ks)]
    _csv(d / "metrics.csv", ["dataset", "scheme", "deploy", "predictor", "method", "score", "cov"], rows)


def _targets(d: Path, deps: list[int], variants: list[str], bases: tuple[str, ...]) -> None:
    rows = [["aqi36", "cluster", i, s, b, v, 0.9] for i in deps for b in bases for v in variants for s in (3, 7)]
    _csv(d / "targets.csv", ["dataset", "scheme", "deploy", "sensor", "base", "variant", "cov"], rows)


def _failures(d: Path, rows: list[list[object]], group: bool = False) -> None:
    head = ["dataset", "scheme", "deploy", *(["group"] if group else []), "error"]
    _csv(d / "failures.csv", head, rows)


def test_expected_lists_from_drivers() -> None:
    """Expected methods and variants come from the drivers; the heavy (predictor, score) map covers every group."""
    import e11_dev as e11
    import e12_ours as e12
    import uk_e7
    import uk_e7_heavy as heavy

    assert set(cc.HEAVY_GROUP_KEYS) == set(heavy.GROUPS) == set(heavy.GROUP_METHODS)
    bases, req, allowed = cc.expected_ours(no_ablation=False)
    assert bases == tuple(e11.BASES) and req == set(e11.VARIANTS) | set(e12.OUTPUT_VARIANTS) and allowed == req
    assert len(req) == len(e11.VARIANTS) + len(e12.OUTPUT_VARIANTS)  # no overlap between old and new variants
    assert set(e12.ABLATION_VARIANTS) <= set(e12.OUTPUT_VARIANTS) and set(e12.SC_VARIANTS) <= set(e12.OUTPUT_VARIANTS)
    _b, req14, allowed14 = cc.expected_ours(no_ablation=True)
    assert len(req14) == 14 and allowed14 == req14 == set(e11.VARIANTS)
    assert cc.expected_cheap(True) == uk_e7.expected_methods(True) and len(cc.expected_cheap(False)) == 72
    keys = cc.expected_heavy(("snap", "condconf", "jx", "jx_dist", "sw_pool", "fx"))
    assert len(keys) == 5 + 3 + 3 + 1 + 1 + 10
    assert {("lr", "condconf", "abs"), ("krg", "condconf", "abs"), ("lr", "condconf", "norm"),
            ("gp", "sw_snap_local", "abs"), ("lr", "lscp_jx_dist", "abs"), ("lr", "fx_match_gamma", "abs")} <= keys
    with pytest.raises(ValueError):
        cc.expected_heavy(("nope",))


def test_check_ours(tmp_path: Path) -> None:
    """ours: exact deployments, the E11 variants plus e12_ours.OUTPUT_VARIANTS per deployment and base (exactly the
    14 E11 variants with --no-ablation), nothing else, no failures."""
    import e11_dev as e11
    import e12_ours as e12

    v_all = [*e11.VARIANTS, *e12.OUTPUT_VARIANTS]
    n_all = len(v_all)
    bases = tuple(e11.BASES)
    _deploy(tmp_path, [30, 31])
    _targets(tmp_path, [30, 31], v_all, bases)
    _failures(tmp_path, [])
    assert cc.check_e12("ours", tmp_path, "aqi36", "cluster", 30, 32) == ([], [])
    assert cc.main(["--kind", "ours", "--out-dir", str(tmp_path), "--dataset", "aqi36", "--scheme", "cluster",
                    "--deploy-start", "30", "--deploy-end", "32"]) == 0
    no_abl, _ = cc.check_e12("ours", tmp_path, "aqi36", "cluster", 30, 32, no_ablation=True)
    assert len(no_abl) == 1 and "unexpected variants" in no_abl[0]
    _targets(tmp_path, [30, 31], list(e11.VARIANTS), bases)
    assert cc.check_e12("ours", tmp_path, "aqi36", "cluster", 30, 32, no_ablation=True) == ([], [])
    # with the ablation, the 14 alone are incomplete: every new variant is missing for every deployment and base
    probs, _ = cc.check_e12("ours", tmp_path, "aqi36", "cluster", 30, 32)
    assert len(probs) == 2 * len(bases) and all(f"lacks {len(e12.OUTPUT_VARIANTS)} of {n_all}" in p for p in probs)
    # an extra variant not in the driver's lists is a problem
    _targets(tmp_path, [30, 31], [*v_all, "bogus_variant"], bases)
    probs, _ = cc.check_e12("ours", tmp_path, "aqi36", "cluster", 30, 32)
    assert probs == ["targets.csv has unexpected variants (ablation): bogus_variant"]
    # a missing new variant on one deployment and base
    last = e12.OUTPUT_VARIANTS[-1]
    rows = [[30, b, v] for b in bases for v in v_all]
    rows += [[31, b, v] for b in bases for v in v_all if (b, v) != (bases[0], last)]
    _csv(tmp_path / "targets.csv", ["dataset", "scheme", "deploy", "base", "variant"],
         [["aqi36", "cluster", *r] for r in rows])
    probs, _ = cc.check_e12("ours", tmp_path, "aqi36", "cluster", 30, 32)
    assert probs == [f"targets.csv deployment 31 base {bases[0]} lacks 1 of {n_all} variants: {last}"]
    # missing and duplicate deployments, a failure
    _targets(tmp_path, [30, 31], v_all, bases)
    _deploy(tmp_path, [30, 30])
    _failures(tmp_path, [["aqi36", "cluster", 31, "ValueError('x')"]])
    probs, _ = cc.check_e12("ours", tmp_path, "aqi36", "cluster", 30, 32)
    assert any("duplicate" in p for p in probs) and any("missing from deploy.csv: 31" in p for p in probs)
    assert any(p.startswith("failures.csv has 1 rows") for p in probs)


def test_check_cheap(tmp_path: Path) -> None:
    """cheap: exact deployments, every uk_e7 method (xmech below --variants-upto), e12_splits.json, failures."""
    _deploy(tmp_path, [99, 100])
    full = {99: set(cc.expected_cheap(True)), 100: set(cc.expected_cheap(False))}
    _metrics(tmp_path, full)
    probs, _ = cc.check_e12("cheap", tmp_path, "aqi36", "cluster", 99, 101)
    assert probs == [f"{tmp_path}/e12_splits.json missing"]
    (tmp_path / "e12_splits.json").write_text(json.dumps({"list_sha256": "x"}))
    assert cc.check_e12("cheap", tmp_path, "aqi36", "cluster", 99, 101) == ([], [])
    # deployment 99 needs the xmech variants (default --variants-upto 100), 100 does not
    _metrics(tmp_path, {99: set(cc.expected_cheap(False)), 100: full[100]})
    probs, _ = cc.check_e12("cheap", tmp_path, "aqi36", "cluster", 99, 101)
    assert len(probs) == 1 and "deployment 99 lacks 4 methods" in probs[0] and "ours_m_xmech" in probs[0]
    assert cc.check_e12("cheap", tmp_path, "aqi36", "cluster", 99, 101, variants_upto=99) == ([], [])
    # one method missing; a deployment outside the chunk; an empty metrics.csv
    _metrics(tmp_path, {99: full[99], 100: full[100] - {("krg", "geocp_alg1", "abs")}})
    _deploy(tmp_path, [99, 100, 101])
    probs, _ = cc.check_e12("cheap", tmp_path, "aqi36", "cluster", 99, 101)
    assert any("deployment 100 lacks 1 methods: krg/geocp_alg1/abs" in p for p in probs)
    assert any("outside the chunk" in p for p in probs)
    _metrics(tmp_path, {})
    _deploy(tmp_path, [99, 100])
    probs, _ = cc.check_e12("cheap", tmp_path, "aqi36", "cluster", 99, 101)
    assert probs == [f"{tmp_path}/metrics.csv missing or empty"]
    # failures: a stale row (deployment done by a resumed run) is a note, an open one a problem
    _metrics(tmp_path, full)
    _failures(tmp_path, [["aqi36", "cluster", 100, "RuntimeError('old')"]])
    probs, notes = cc.check_e12("cheap", tmp_path, "aqi36", "cluster", 99, 101)
    assert probs == [] and len(notes) == 1 and "earlier attempt" in notes[0]
    _deploy(tmp_path, [99])
    _metrics(tmp_path, {99: full[99]})
    probs, notes = cc.check_e12("cheap", tmp_path, "aqi36", "cluster", 99, 101)
    assert notes == [] and any(p.startswith("failures.csv has 1 rows") for p in probs)
    assert any("missing from deploy.csv: 100" in p for p in probs)


def test_check_heavy(tmp_path: Path) -> None:
    """heavy: exact deployments, every method of the given groups, e12_splits.json, any failure row fails."""
    groups = ["snap", "condconf", "jx", "jx_dist", "sw_pool", "fx"]
    keys = set(cc.expected_heavy(groups))
    _deploy(tmp_path, [30], ds="aqi437", sch="isolated")
    _metrics(tmp_path, {30: keys}, ds="aqi437", sch="isolated")
    (tmp_path / "e12_splits.json").write_text("{}")
    assert cc.check_e12("heavy", tmp_path, "aqi437", "isolated", 30, 31, method_set=groups) == ([], [])
    probs, _ = cc.check_e12("heavy", tmp_path, "aqi437", "isolated", 30, 31)  # default groups: a subset is present
    assert probs == []
    _metrics(tmp_path, {30: keys - {("krg", "condconf", "abs"), ("lr", "fx_global_a", "abs")}}, ds="aqi437",
             sch="isolated")
    probs, _ = cc.check_e12("heavy", tmp_path, "aqi437", "isolated", 30, 31, method_set=groups)
    assert probs == ["metrics.csv deployment 30 lacks 2 methods: krg/condconf/abs, lr/fx_global_a/abs"]
    _metrics(tmp_path, {30: keys}, ds="aqi437", sch="isolated")
    _failures(tmp_path, [["aqi437", "isolated", 30, "jx", "ValueError('singular\nmatrix')"]], group=True)
    probs, _ = cc.check_e12("heavy", tmp_path, "aqi437", "isolated", 30, 31, method_set=groups)
    assert probs == ["failures.csv has 1 rows: 30 jx ValueError('singular matrix')"]
    assert cc.main(["--kind", "heavy", "--out-dir", str(tmp_path), "--dataset", "aqi437", "--scheme", "isolated",
                    "--deploy-start", "30", "--deploy-end", "31", "--method-set", "bogus"]) == 1


def test_check_chunk_cli(tmp_path: Path) -> None:
    """The command line: exit 1 and one reason per line on standard error; the default kind is the E11 check."""
    _deploy(tmp_path, [30], ds="aurn_pm25", sch="random")
    _metrics(tmp_path, {30: {("gp", "naive_snap", "abs")}}, ds="aurn_pm25", sch="random")
    _failures(tmp_path, [["aurn_pm25", "random", 30, "snap", "boom"]], group=True)
    cmd = [sys.executable, "-I", str(ROOT / "cloud" / "check_chunk.py"), "--out-dir", str(tmp_path), "--dataset",
           "aurn_pm25", "--scheme", "random", "--deploy-start", "30", "--deploy-end", "32"]
    r = subprocess.run([*cmd, "--kind", "heavy", "--method-set", "snap"], capture_output=True, text=True,
                       timeout=300, check=False)
    assert r.returncode == 1 and r.stdout == ""
    errs = r.stderr.strip().splitlines()
    assert len(errs) == 4, errs
    assert all(e.startswith("check_chunk: ") for e in errs)
    assert any("missing from deploy.csv: 31" in e for e in errs) and any("lacks 4 methods" in e for e in errs)
    assert any("e12_splits.json missing" in e for e in errs) and any("failures.csv has 1 rows" in e for e in errs)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)  # default kind e11
    assert r.returncode == 1 and "targets.csv missing" in r.stderr


# ----------------------------------------------------------------------------- check_e12_vs_e11


TCOLS = ["dataset", "scheme", "deploy", "sensor", "base", "variant", "cov", "width", "flag"]


def _tchunk(root: Path, ds: str, sch: str, a: int, b: int, variants: list[str], width: float = 2.5,
            extra: list[list[object]] | None = None) -> Path:
    d = root / f"{ds}_{sch}_{a}_{b}"
    d.mkdir(parents=True, exist_ok=True)
    rows: list[list[object]] = [[ds, sch, i, s, "krg", v, 0.9, width, "ok"] for i in range(a, b) for s in (3, 7)
                                for v in variants]
    _csv(d / "targets.csv", TCOLS, rows + (extra or []))
    return d


def _vs(*args: str, default_variants: bool = False) -> tuple[int, str]:
    """Run cloud/check_e12_vs_e11.py; --variants e11_dev.VARIANTS is passed unless default_variants (saves the
    import of code/e11_dev.py in the subprocess)."""
    import e11_dev as e11

    extra = [] if default_variants else ["--variants", *e11.VARIANTS]
    r = subprocess.run([sys.executable, "-I", str(ROOT / "cloud" / "check_e12_vs_e11.py"), *args, *extra],
                       capture_output=True, text=True, timeout=300, check=False)
    return r.returncode, r.stdout + r.stderr


def test_check_e12_vs_e11(tmp_path: Path) -> None:
    """Identical rows exit 0; a differing cell, a row on one side, no overlap, duplicates and the jobs.tsv filter."""
    import e11_dev as e11

    v14 = list(e11.VARIANTS)
    e12, old = tmp_path / "e12_ours", tmp_path / "e11_full"
    _tchunk(e12, "aqi36", "cluster", 30, 31, [*v14, "t_gbm_sc", "loo_t"])  # E12 rows have extra variants
    _tchunk(old, "aqi36", "cluster", 30, 45, v14)
    _tchunk(old, "aqi36", "random", 30, 45, v14, width=9.0)  # no E12 deployment in this range: not compared
    rc, out = _vs("--e12", str(e12), "--e11", str(old), default_variants=True)
    assert rc == 0 and "identical (28 rows, 1 deployments)" in out, out
    assert "variants compared (14)" in out
    # one differing cell (relative 1e-6) fails by default and passes with --rel-tol 1e-5
    extra_row = ["aqi36", "cluster", 30, 9, "krg", "t_gbm", 0.9, 2.5, "ok"]
    _tchunk(old, "aqi36", "cluster", 30, 45, v14, extra=[extra_row])
    rc, out = _vs("--e12", str(e12), "--e11", str(old))
    assert rc == 1 and "only in the earlier run 1" in out and "DIFFERENT" in out, out
    _tchunk(old, "aqi36", "cluster", 30, 45, v14)
    _tchunk(e12, "aqi36", "cluster", 30, 31, v14, width=2.5 * (1 + 1e-6))
    rc, out = _vs("--e12", str(e12), "--e11", str(old))
    assert rc == 1 and "width    cells 28, differ 28" in out and "rows with a difference, per variant" in out, out
    rc, out = _vs("--e12", str(e12), "--e11", str(old), "--rel-tol", "1e-5")
    assert rc == 0 and "equal within relative 1e-05" in out, out
    # no overlap: exit 2, or 0 with --min-deployments 0
    other = _tchunk(tmp_path / "x", "aurn_pm25", "random", 30, 31, v14)
    rc, out = _vs("--e12", str(other), "--e11", str(old))
    assert rc == 2 and "TOO FEW" in out, out
    rc, out = _vs("--e12", str(other), "--e11", str(old), "--min-deployments", "0")
    assert rc == 0 and "no overlap" in out, out
    # --succeeded-in: only chunks whose job ours_<chunk> succeeded are read
    st = tmp_path / "jobs.tsv"
    st.write_text(rpm.JOBS_HEADER + "ours_aqi36_cluster_30_31\t1\tstart\tt\t1\t-\t-\tr\n")
    rc, out = _vs("--e12", str(e12), "--e11", str(old), "--succeeded-in", str(st))
    assert rc == 2 and "deployments on both sides 0 (E12 side 0" in out, out
    with st.open("a") as fh:
        fh.write("ours_aqi36_cluster_30_31\t1\tend\tt\t2\t0\t5\tr\n")
    rc, out = _vs("--e12", str(e12), "--e11", str(old), "--succeeded-in", str(st), "--rel-tol", "1e-5")
    assert rc == 0, out
    # a key twice on one side is bad input
    _tchunk(e12, "aqi36", "cluster", 30, 31, v14, extra=[["aqi36", "cluster", 30, 3, "krg", "g", 0.9, 2.5, "ok"]])
    rc, out = _vs("--e12", str(e12), "--e11", str(old))
    assert rc == 2 and "found twice" in out, out
