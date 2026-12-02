"""E18 family report: the quantities of the two new theorems on one dataset and year (post-hoc, after confirmation).

Report only; it runs no experiment. Reads the outputs of code/e18_family.py run (block directories under --root:
targets.csv, deploy.csv, failures.csv and family/<dataset>_<scheme>_<deploy>/{family.json, targets_<base>.npz}) for
every administrative deployment of one dataset, checked against <splits-dir>/admin_units.csv (exit 1 if one is
missing or failed, unless --allow-incomplete; then the first line says incomplete and nothing is written under
evidence/).

Notation (code/e18_family.py): K + 1 = the number of administrative units of the dataset (admin_units.csv), w =
1/(K + 1); for gap j and unit k != j, C_{k|j}(T), C^test_{k|j}(T), L_{k|j}(T) are read from the mask table of
deployment j (row unit_deploy = k); G_k(q) = share of the valid (target, test time) pairs of deployment k whose score
is <= q (normalised score = abs_err / h_t of deployment k; unscaled = abs_err), evaluated here from targets_<base>.npz.
T_j = the threshold of deployment j (family.json scalars q_gw, q_gw_noatom, q_mstar, q_hcp, q_hcp_noatom, q_scpb).

Per base (krg, lr):
1. eps_j(T) = w sum_{k != j} [C_{k|j}(T_j) - G_k(T_j)] for T in gw, gw_noatom (normalised), hcp, hcp_noatom
   (unscaled); for the unscaled ones also the time part w sum [C - C^test] and the context part w sum [C^test - G];
   eps^LOO_j = w sum [L_{k|j}(q_scpb) - G^raw_k(q_scpb)]. Mean, min, max, median over j.
2. Average leave-one-unit-out coverage A(T) = (1/(K + 1)) sum_j G_j(T_j) for gw, gw_noatom, mstar, hcp, hcp_noatom,
   scpb; cross-check: the largest |G_j(T_j) - pooled coverage of the matching targets.csv row| (gw:
   gam_t_global_f01_gw, mstar: gam_t_global_f01, hcp: hcp_jk, scpb: loo_global_sc).
3. Theorem A bounds, with d = the largest jump of any empirical distribution function used (the C_{k|j} on H_cal of
   every mask table and the G_k of every unit, ties counted; 1/min N reported beside it). Coarse: with atom lower
   1 - alpha - max_j eps_j, upper 1 - alpha - min_j eps_j + 1/(K + 1) + d; without atom lower
   1 - alpha - max_j eps_j - (1 - alpha)/(K + 1), upper 1 - alpha - min_j eps_j + alpha/(K + 1) + d. Fine (j_min,
   j_max the gaps with the smallest and largest T_j; with ties the weakest bound over the tied gaps): with atom lower
   1 - alpha - eps_{j_min}, upper 1 - alpha - eps_{j_max} + 1/(K + 1) + d; without atom lower
   (1 - alpha) K/(K + 1) - eps_{j_min}, upper 1 - alpha + alpha/(K + 1) + d - eps_{j_max}. Pair-weighted
   leave-one-out version: N^LOO_k = the valid leave-one-out pairs of unit k's sensors (median over the deployments
   where k is context; noted when they differ), w_k = N^LOO_k / sum of all K + 1 units, eps^{LOO,w}_j = sum_{k != j}
   w_k [L_{k|j}(q_scpb) - G^raw_k(q_scpb)], A^w = sum_j w_j G^raw_j(q_scpb_j), lower (1 - alpha)(1 - w_max) -
   max_j eps^{LOO,w}_j, upper 1 - alpha + alpha w_max + d_LOO - min_j eps^{LOO,w}_j (d_LOO from the L_{k|j} and
   G^raw). Every actual value must lie between its bounds; a violation is printed, written, and gives exit 2.
4. Identity: T^id_j = the 1 - alpha quantile of w sum_{k != j} G_k + w delta_inf (target scores pooled directly, unit
   weight w shared by its valid pairs); (1/(K + 1)) sum_j G_j(T^id_j) must be >= 1 - alpha (exit 2 otherwise).
5. Per-region rows fam_pac_t, fam_pac and the four reference rows: per-deployment pooled coverage
   (e11_dev.per_deploy_metrics), the number and share of deployments with coverage >= 1 - alpha (beside m and
   m/(K + 1)), shares >= 1 - alpha - 0.01, - 0.02 and >= 0.85, mean coverage (e17_select.cov_stats), mean width, mean
   interval score, the paired interval-score ratio to gam_t_global_f01 (e11_vs_opponents.paired_ratio,
   e13_admin_report.geo_interval). Shortfalls sigma_{k|j} = max(0, 1 - alpha - G_k(r_{k|j})) (normalised r for
   fam_pac_t, unscaled for fam_pac): max, mean, share > 0.
8. Weighted accounting identity (added by the authors on 2026-11-13), for every threshold of section 6 and two
   unit weightings pi_k (sum 1 over the K + 1 units): "pairs", pi_k = N_k / sum N with N_k the valid (target, test
   time) pairs of deployment k for the threshold's score kind (then A^pi is the coverage of all readings pooled), and
   "sensors", pi_k = n_k / sum n with n_k = n_targets of deployment k's family.json. With C_{k|j} the calibration
   function of section 6 at T_j:
   A^pi = sum_j pi_j G_j(T_j); H^pi_j = sum_{k != j} pi_k C_{k|j}(T_j) / (1 - pi_j);
   eps^pi_j = sum_{k != j} pi_k [C_{k|j}(T_j) - G_k(T_j)] / (1 - pi_j); nu_j = (1 - pi_j)/K (sum 1);
   l_bar = sum_j nu_j H^pi_j, eps_bar = sum_j nu_j eps^pi_j, omega = sum_k pi_k [G_k(T_k) - (1/K) sum_{j != k}
   G_k(T_j)]; A^pi = l_bar - eps_bar + omega exactly (|residual| > 1e-9 with complete data is a violation).
   Smallest-threshold bound (G monotone): with j_min the gap with the smallest T_j (ties: the smallest bound),
   lower = pi_{j_min} G_{j_min}(T_{j_min}) + (1 - pi_{j_min})(H^pi_{j_min} - eps^pi_{j_min}) <= A^pi; likewise with
   j_max (ties: the largest bound), upper_nojump = pi_{j_max} G_{j_max}(T_{j_max}) + (1 - pi_{j_max})(H^pi_{j_max}
   - eps^pi_{j_max}) >= A^pi (both checked with 1e-9 slack). Long rows: section 8, quantity identity_W (actual,
   l_bar, eps_bar, omega, residual) and bound_W, name <threshold>@<pairs|sensors>.

Outputs: --out (default evidence/E18_family_<label>.md) and the same name with .csv (long table: section, base,
quantity, name, stat, value).

Run (from the project root):
    .venv/bin/python -I code/e18_family_report.py \
    --root runs/e18_family/y2023 --dataset aurn_pm25 --splits-dir splits/admin_fam_20261112 --label aurn_pm25_2023
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_ours as eo
import e11_dev as e11
import e11_vs_opponents as vo
import e13_admin_report as e13r
import e17_select as e17s
import e18_family as e18

__all__ = ["Data", "Report", "build", "load", "main", "unit_scores", "unit_weights"]

logger = logging.getLogger(__name__)

ALPHA = e11.ALPHA
BASES = e11.BASES
LEVEL = 1.0 - ALPHA
TOL = 1e-9  # not below e7_ours._CDF_TOL (1e-10), the tolerance of the quantiles themselves
PROJECT = _CODE_DIR.parent
# threshold name -> (score kind, atom at +inf, matching targets.csv row or None)
THRESHOLDS: dict[str, tuple[str, bool | None, str | None]] = {
    "gw": ("norm", True, "gam_t_global_f01_gw"), "gw_noatom": ("norm", False, None),
    "mstar": ("norm", None, "gam_t_global_f01"), "hcp": ("raw", True, "hcp_jk"),
    "hcp_noatom": ("raw", False, None), "scpb": ("raw", None, "loo_global_sc"),
    "loo_eq": ("raw", False, None)}
EPS_THRESHOLDS = ("gw", "gw_noatom", "hcp", "hcp_noatom", "loo_eq")
# calibration-function column of every threshold with an ease difference ("loo_eq": the leave-one-out scores regrouped by
# unit, equal unit weights, no atom; added by the authors on 2026-11-13) and whether a test-time column exists
CAL_PREFIX = {"gw": "C_", "gw_noatom": "C_", "hcp": "C_", "hcp_noatom": "C_", "loo_eq": "L_", "mstar": "C_",
              "scpb": "L_"}
# thresholds of the accounting identity (section 6): the identity holds for any thresholds, so the frozen method
# (unit-weighted quantile q_mstar, calibration functions C_mstar of the mask table) is decomposed as well; the
# bounds of section 3 are for the equal-weight quantile rules only and do not include it
ID_THRESHOLDS = (*EPS_THRESHOLDS, "mstar", "scpb")  # scpb: split conformal on the leave-one-out pool, as run
JUMP_COL = {"gw": "jump_norm", "gw_noatom": "jump_norm", "hcp": "jump_raw", "hcp_noatom": "jump_raw", "loo_eq": "jump_loo"}
ROWS5 = ("fam_pac_t", "fam_pac", "gam_t_global_f01", "gam_t_global_f01_gw", "hcp_jk", "loo_global_sc")
NAN = float("nan")
CdfFn = Callable[[str, int, float], float]


# ----------------------------------------------------------------------------- input


@dataclass
class Data:
    """Inputs of one dataset.

    Attributes:
        dataset: Dataset name.
        units: Deployments of admin_units.csv (K + 1 of them).
        fam: {deploy: family.json}.
        npz: {deploy: {base: {abs_err, keep, h_t}}}.
        targets: targets.csv rows of the found deployments.
        missing: Expected deployments without outputs.
        failed: Deployments in a failures.csv.
        dirs: Block directories read.
    """

    dataset: str
    units: list[int]
    fam: dict[int, dict] = field(default_factory=dict)
    npz: dict[int, dict[str, dict[str, np.ndarray]]] = field(default_factory=dict)
    targets: pd.DataFrame = field(default_factory=pd.DataFrame)
    missing: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)
    dirs: list[Path] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """All units present and none failed."""
        return not self.missing and not self.failed


def load(root: Path, dataset: str, splits_dir: Path, scheme: str = "cluster") -> Data:
    """Read every block directory under root for one dataset.

    Raises:
        RuntimeError: If a deployment appears in two blocks.
    """
    units = sorted(int(r["deploy"]) for r in e18.read_units(splits_dir) if r["dataset"] == dataset)
    data = Data(dataset=dataset, units=units)
    frames = []
    for dep_csv in sorted(Path(root).rglob("deploy.csv")):
        d = dep_csv.parent
        dep = pd.read_csv(dep_csv)
        dep = dep[(dep["dataset"] == dataset) & (dep["scheme"] == scheme)]
        fail = pd.read_csv(d / "failures.csv") if (d / "failures.csv").exists() else pd.DataFrame()
        if len(fail):
            data.failed.extend(int(x) for x in fail.loc[fail["dataset"] == dataset, "deploy"])
        if not len(dep):
            continue
        data.dirs.append(d)
        t = pd.read_csv(d / "targets.csv")
        frames.append(t[(t["dataset"] == dataset) & (t["scheme"] == scheme)])
        for i in dep["deploy"].astype(int):
            if i in data.fam:
                raise RuntimeError(f"{dataset} #{i} appears in two blocks (second: {d})")
            fd = e18.family_dir(d, dataset, scheme, i)
            data.fam[i] = json.loads((fd / "family.json").read_text())
            data.npz[i] = {}
            for base in BASES:
                with np.load(fd / f"targets_{base}.npz") as z:
                    data.npz[i][base] = {k: z[k] for k in ("abs_err", "keep", "h_t")}
    data.targets = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=e11.TARGET_COLUMNS)
    data.missing = [u for u in units if u not in data.fam]
    data.failed = sorted(set(data.failed) - set(data.fam))
    return data


def unit_scores(arr: dict[str, np.ndarray], kind: str) -> np.ndarray:
    """Sorted valid target scores of one deployment: abs_err (raw) or abs_err / h_t (norm), pairs with keep."""
    a = np.asarray(arr["abs_err"], dtype=np.float64)
    s = a / np.asarray(arr["h_t"], dtype=np.float64) if kind == "norm" else a
    keep = np.asarray(arr["keep"], dtype=bool) & ~np.isnan(s)
    return np.sort(s[keep])


# ----------------------------------------------------------------------------- numbers


@dataclass
class Report:
    """Long rows and the problems (bound or identity violations)."""

    rows: list[dict[str, object]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add(self, section: str, base: str, quantity: str, name: str, stat: str, value: float) -> None:
        """Append one long row."""
        self.rows.append({"section": section, "base": base, "quantity": quantity, "name": name, "stat": stat,
                          "value": float(value)})


def _summ(rep: Report, section: str, base: str, quantity: str, name: str, per_j: dict[int, float]) -> None:
    """Mean, min, max, median over the gaps plus the per-gap values."""
    v = np.array(list(per_j.values()), dtype=np.float64)
    for stat, f in (("mean", np.mean), ("min", np.min), ("max", np.max), ("median", np.median)):
        rep.add(section, base, quantity, name, stat, float(f(v)) if v.size else NAN)
    for j, x in per_j.items():
        rep.add(section, base, quantity, name, f"j={j}", x)


def _tables(data: Data, base: str) -> dict[int, pd.DataFrame]:
    return {j: pd.DataFrame(f["bases"][base]["masks"]).set_index("unit_deploy") for j, f in data.fam.items()}


def _check(rep: Report, what: str, lo: float, val: float, hi: float) -> None:
    """Record a violation of lo <= val <= hi."""
    if not (lo - TOL <= val <= hi + TOL):
        rep.problems.append(f"{what}: actual {val!r} outside [{lo!r}, {hi!r}]")


def _ties(t: dict[int, float], pick: str) -> list[int]:
    v = min(t.values()) if pick == "min" else max(t.values())
    return [j for j, x in t.items() if x == v]


def build_base(data: Data, base: str, rep: Report) -> None:
    """Sections 1-5 for one base."""
    n_units = len(data.units)
    k_cnt = n_units - 1
    w = 1.0 / n_units
    present = sorted(data.fam)
    g = {kind: {k: unit_scores(data.npz[k][base], kind) for k in present} for kind in ("norm", "raw")}

    def gk(kind: str, k: int, q: float) -> float:
        return e18.sorted_cdf(g[kind][k], q) if k in g[kind] else NAN

    tabs = _tables(data, base)
    scal = {j: data.fam[j]["bases"][base]["scalars"] for j in present}
    thr = {name: {j: float(scal[j][f"q_{name}"]) for j in present} for name in THRESHOLDS}

    # 1. ease differences
    eps: dict[str, dict[int, float]] = {}
    for name in EPS_THRESHOLDS:
        kind = THRESHOLDS[name][0]
        eps[name], tpart, cpart = {}, {}, {}
        for j in present:
            t, q = tabs[j], thr[name][j]
            gks = np.array([gk(kind, k, q) for k in t.index])
            c = t[f"{CAL_PREFIX[name]}{name}"].to_numpy(dtype=np.float64)
            eps[name][j] = w * float(np.sum(c - gks))
            if kind == "raw" and CAL_PREFIX[name] == "C_":
                ct = t[f"Ctest_{name}"].to_numpy(dtype=np.float64)
                tpart[j], cpart[j] = w * float(np.sum(c - ct)), w * float(np.sum(ct - gks))
        _summ(rep, "1", base, "eps", name, eps[name])
        if kind == "raw" and CAL_PREFIX[name] == "C_":
            _summ(rep, "1", base, "eps_time", name, tpart)
            _summ(rep, "1", base, "eps_context", name, cpart)
    eps_loo = {j: w * float(np.sum(tabs[j]["L_scpb"].to_numpy(dtype=np.float64)
                                   - np.array([gk("raw", k, thr["scpb"][j]) for k in tabs[j].index])))
               for j in present}
    _summ(rep, "1", base, "eps", "loo_scpb", eps_loo)

    # 2. actual average coverage and the cross-check with targets.csv
    pdm = e11.per_deploy_metrics(data.targets[data.targets["base"] == base]) if len(data.targets) else pd.DataFrame()
    avg: dict[str, float] = {}
    for name, (kind, _atom, var) in THRESHOLDS.items():
        own = {j: gk(kind, j, thr[name][j]) for j in present}
        avg[name] = float(np.mean(list(own.values())))
        rep.add("2", base, "avg_cov", name, "value", avg[name])
        if var is not None and len(pdm):
            cov = pdm[pdm["variant"] == var].set_index("deploy")["cov"]
            diff = max(abs(own[j] - float(cov[j])) for j in present)
            rep.add("2", base, "avg_cov_vs_targets", name, "max_abs_diff", diff)

    # 3. bounds of Theorem A
    jumps = {kind: max([float(np.nanmax(tabs[j][f"jump_{kind}"])) for j in present]
                       + [e18.max_jump(v) for v in g[kind].values() if v.size]) for kind in ("norm", "raw")}
    inv_n = {kind: max([1.0 / float(tabs[j][f"N_{kind}"][tabs[j][f"N_{kind}"] > 0].min()) for j in present]
                       + [1.0 / v.size for v in g[kind].values() if v.size]) for kind in ("norm", "raw")}
    for kind in ("norm", "raw"):
        rep.add("3", base, "d", kind, "max_jump", jumps[kind])
        rep.add("3", base, "d", kind, "one_over_min_n", inv_n[kind])
    for name in EPS_THRESHOLDS:
        kind, atom, _v = THRESHOLDS[name]
        d_cal = max(float(np.nanmax(tabs[j][JUMP_COL[name]])) for j in present)
        d, e, a = max(jumps[kind], d_cal), eps[name], avg[name]
        if atom:
            lo, hi = LEVEL - max(e.values()), LEVEL - min(e.values()) + w + d
            lo_f = min(LEVEL - e[j] for j in _ties(thr[name], "min"))
            hi_f = max(LEVEL - e[j] + w + d for j in _ties(thr[name], "max"))
        else:
            lo, hi = LEVEL - max(e.values()) - LEVEL * w, LEVEL - min(e.values()) + ALPHA * w + d
            lo_f = min(LEVEL * k_cnt * w - e[j] for j in _ties(thr[name], "min"))
            hi_f = max(LEVEL + ALPHA * w + d - e[j] for j in _ties(thr[name], "max"))
        for stat, v in (("lower", lo), ("actual", a), ("upper", hi), ("lower_fine", lo_f), ("upper_fine", hi_f),
                        ("j_min", _ties(thr[name], "min")[0]), ("j_max", _ties(thr[name], "max")[0])):
            rep.add("3", base, "bound", name, stat, v)
        _check(rep, f"{base} {name} coarse", lo, a, hi)
        _check(rep, f"{base} {name} fine", lo_f, a, hi_f)
    _loo_weighted(data, base, present, tabs, thr["scpb"], gk, g["raw"], rep)

    # 7. sharpened bounds for the equal-weight rules with the atom (added by the authors on 2026-11-13 after the
    #    second proof checks). The lower bound keeps the coverage of the gap's own region:
    #    (K + 1)(A - (1 - alpha)) >= G_{j-}(T_{j-}) - K eps_{j-}  and  <= G_{j+}(T_{j+}) + K (eta - eps_{j+}),
    #    with eps normalised by 1/K as in the paper (eps of section 1 times (K + 1)/K). The rule is valid on average
    #    whenever eps_{j-} <= G_{j-}(T_{j-}) / K (the tolerance). With ties the weakest bound over the tied gaps.
    for name in ("gw", "hcp"):
        kind = THRESHOLDS[name][0]
        d = max(jumps[kind], max(float(np.nanmax(tabs[j][JUMP_COL[name]])) for j in present))
        e, a = eps[name], avg[name]
        lows = [(LEVEL + w * gk(kind, j, thr[name][j]) - e[j], j) for j in _ties(thr[name], "min")]
        ups = [(LEVEL + w * gk(kind, j, thr[name][j]) + d - e[j], j) for j in _ties(thr[name], "max")]
        (lo_s, j_lo), (hi_s, j_hi) = min(lows), max(ups)
        g_lo, g_hi = gk(kind, j_lo, thr[name][j_lo]), gk(kind, j_hi, thr[name][j_hi])
        e_lo, e_hi = e[j_lo] / (k_cnt * w), e[j_hi] / (k_cnt * w)
        for stat, v in (("lower_sharp", lo_s), ("actual", a), ("upper_sharp", hi_s), ("j_min", j_lo),
                        ("g_min", g_lo), ("eps_min", e_lo), ("tolerance", g_lo / k_cnt),
                        ("margin", g_lo / k_cnt - e_lo), ("j_max", j_hi), ("g_max", g_hi), ("eps_max", e_hi)):
            rep.add("7", base, "sharp", name, stat, v)
        _check(rep, f"{base} {name} sharp", lo_s, a, hi_s)

    # 6. exact accounting identity (equal weights; added by the authors on 2026-11-13 after the proof checks):
    #    A = mean_j Mtilde_j(T_j) - eps_bar + Delta, with Mtilde_j = (1/K) sum_{k != j} C_{k|j},
    #    eps_bar = mean_j (1/K) sum_{k != j} [C_{k|j}(T_j) - G_k(T_j)] and the own-threshold term
    #    Delta = mean_k [G_k(T_k) - (1/K) sum_{j != k} G_k(T_j)]
    for name in ID_THRESHOLDS:
        kind = THRESHOLDS[name][0]
        mt, eb = [], []
        for j in present:
            tj, q = tabs[j], thr[name][j]
            c = tj[f"{CAL_PREFIX[name]}{name}"].to_numpy(dtype=np.float64)
            gks = np.array([gk(kind, k, q) for k in tj.index])
            mt.append(float(np.mean(c)))
            eb.append(float(np.mean(c - gks)))
        own = {k: gk(kind, k, thr[name][k]) for k in present}
        oth = {k: float(np.mean([gk(kind, k, thr[name][j]) for j in present if j != k])) for k in present}
        delta = float(np.mean([own[k] - oth[k] for k in present]))
        m_bar, e_bar = float(np.mean(mt)), float(np.mean(eb))
        resid = avg[name] - (m_bar - e_bar + delta)
        for stat, v in (("actual", avg[name]), ("mixture_at_threshold", m_bar), ("eps_bar", e_bar),
                        ("delta_own", delta), ("residual", resid)):
            rep.add("6", base, "identity_E", name, stat, v)
        if len(present) == n_units and abs(resid) > 1e-9:
            rep.problems.append(f"{base} identity E {name}: residual {resid!r}")

    # 4. identity with the ideal functions
    for kind in ("norm", "raw"):
        cov_id = []
        for j in present:
            others = [g[kind][k] for k in data.units if k != j and k in g[kind] and g[kind][k].size]
            vals = np.concatenate(others) if others else np.zeros(0)
            wts = np.concatenate([np.full(v.size, w / v.size) for v in others]) if others else np.zeros(0)
            t_id = eo._weighted_quantile_with_atom(vals, wts, LEVEL)
            cov_id.append(gk(kind, j, t_id))
        val = float(np.mean(cov_id))
        rep.add("4", base, "identity", kind, "avg_cov", val)
        if not val >= LEVEL - TOL:
            rep.problems.append(f"{base} identity {kind}: {val!r} < 1 - alpha")

    # 5. per-region rows
    _section5(data, base, present, tabs, scal, gk, pdm, rep)

    # 8. weighted accounting identity (rows appended last so that sections 1-7 keep their order)
    n_targets = {j: int(data.fam[j]["n_targets"]) for j in present if "n_targets" in data.fam[j]}
    for j in present:
        bad = {k: int(tabs[j].loc[k, "n_sensors"]) for k in tabs[j].index
               if "n_sensors" in tabs[j].columns and k in n_targets and int(tabs[j].loc[k, "n_sensors"]) != n_targets[k]}
        if bad:
            rep.notes.append(f"{base}: mask table of #{j}: n_sensors {bad} != n_targets of those deployments")
    schemes = WEIGHT_SCHEMES
    if any(j not in n_targets for j in present):
        schemes = tuple(x for x in WEIGHT_SCHEMES if x != "sensors")
        rep.notes.append(f"{base}: n_targets missing in family.json of {[j for j in present if j not in n_targets]}; "
                         "section 8 without the sensors weights")
    _weighted_identity(base, present, n_units, tabs, thr, g, n_targets, rep, complete=len(present) == n_units,
                       schemes=schemes)


def _loo_weighted(data: Data, base: str, present: list[int], tabs: dict[int, pd.DataFrame], q: dict[int, float],
                  gk: CdfFn, g_raw: dict[int, np.ndarray], rep: Report) -> None:
    """Pair-weighted leave-one-out version of Theorem A (section 3)."""
    n_loo: dict[int, float] = {}
    differ = []
    for k in data.units:
        vals = [int(tabs[j].loc[k, "N_loo"]) for j in present if j != k and k in tabs[j].index]
        if not vals:
            continue
        n_loo[k] = float(np.median(vals))
        if len(set(vals)) > 1:
            differ.append(k)
    if differ:
        rep.notes.append(f"{base}: N^LOO_k differs across deployments for units {differ} (median used)")
    rep.add("3", base, "loo_w", "units_n_loo_differ", "count", len(differ))
    tot = sum(n_loo.values())
    wk = {k: v / tot for k, v in n_loo.items()}
    eps_w = {j: float(sum(wk[k] * (float(tabs[j].loc[k, "L_scpb"]) - gk("raw", k, q[j])) for k in tabs[j].index
                          if k in wk)) for j in present}
    _summ(rep, "3", base, "eps_loo_w", "scpb", eps_w)
    a_w = float(sum(wk[j] * gk("raw", j, q[j]) for j in present if j in wk))
    w_max = max(wk.values())
    d_loo = max([float(np.nanmax(tabs[j]["jump_loo"])) for j in present]
                + [e18.max_jump(v) for v in g_raw.values() if v.size])
    lo = LEVEL * (1.0 - w_max) - max(eps_w.values())
    hi = LEVEL + ALPHA * w_max + d_loo - min(eps_w.values())
    for stat, v in (("w_max", w_max), ("d_loo", d_loo), ("lower", lo), ("actual", a_w), ("upper", hi)):
        rep.add("3", base, "bound_loo_w", "scpb", stat, v)
    _check(rep, f"{base} loo pair-weighted", lo, a_w, hi)


WEIGHT_SCHEMES = ("pairs", "sensors")


def unit_weights(scheme: str, kind: str, present: Sequence[int], g: dict[str, dict[int, np.ndarray]],
                 n_targets: dict[int, int]) -> dict[int, float]:
    """Unit weights pi_k (sum 1) of section 8.

    Args:
        scheme: "pairs" (valid pairs of the score kind), "sensors" (n_targets) or "equal" (1 / number of units).
        kind: Score kind ("norm" or "raw") of the threshold.
        present: Deployments.
        g: {kind: {deploy: sorted valid scores}}.
        n_targets: {deploy: n_targets of family.json}.

    Returns:
        {deploy: pi_k}.

    Raises:
        ValueError: Unknown scheme, a missing n_targets, or a zero total.
    """
    if scheme == "pairs":
        raw = {k: float(g[kind][k].size) for k in present}
    elif scheme == "sensors":
        if any(k not in n_targets for k in present):
            raise ValueError(f"n_targets missing for {[k for k in present if k not in n_targets]}")
        raw = {k: float(n_targets[k]) for k in present}
    elif scheme == "equal":
        raw = {k: 1.0 for k in present}
    else:
        raise ValueError(f"unknown weight scheme {scheme!r}")
    tot = sum(raw.values())
    if not tot > 0:
        raise ValueError(f"weights {scheme}/{kind}: zero total")
    return {k: v / tot for k, v in raw.items()}


def _weighted_identity(base: str, present: list[int], n_units: int, tabs: dict[int, pd.DataFrame],
                       thr: dict[str, dict[int, float]], g: dict[str, dict[int, np.ndarray]],
                       n_targets: dict[int, int], rep: Report, complete: bool = True,
                       names: Sequence[str] = ID_THRESHOLDS, schemes: Sequence[str] = WEIGHT_SCHEMES) -> None:
    """Section 8: the accounting identity and the smallest/largest-threshold bounds under unit weights pi.

    Args:
        base: Predictor base.
        present: Deployments found.
        n_units: K + 1.
        tabs: Mask table of every deployment (index unit_deploy).
        thr: {threshold name: {deploy: T_j}}.
        g: {kind: {deploy: sorted valid scores}}.
        n_targets: {deploy: n_targets} for the "sensors" weights.
        rep: Report the rows, notes and problems go to.
        complete: Data complete (the residual and bound checks become problems only then).
        names: Threshold names.
        schemes: Weight schemes (see unit_weights).
    """
    k_cnt = n_units - 1

    def gk(kind: str, k: int, q: float) -> float:
        return e18.sorted_cdf(g[kind][k], q) if k in g[kind] else NAN

    def wsum(pairs: list[tuple[float, float]]) -> float:
        # sum of pi * value; a zero-weight term adds nothing even when its value is NaN (a unit without pairs)
        return float(sum(p * v for p, v in pairs if p != 0.0))

    for scheme in schemes:
        for name in names:
            kind = THRESHOLDS[name][0]
            col = f"{CAL_PREFIX[name]}{name}"
            t = thr[name]
            pi = unit_weights(scheme, kind, present, g, n_targets)
            own = {j: gk(kind, j, t[j]) for j in present}
            a_pi = wsum([(pi[j], own[j]) for j in present])
            h, e = {}, {}
            for j in present:
                tj = tabs[j]
                ks = [k for k in tj.index if k in pi]
                note = f"{base}: mask table of #{j} has {len(ks)} of {k_cnt} weighted units (section 8)"
                if len(ks) != k_cnt and note not in rep.notes:
                    rep.notes.append(note)
                c = {k: float(tj.loc[k, col]) for k in ks}
                h[j] = wsum([(pi[k], c[k]) for k in ks]) / (1.0 - pi[j])
                e[j] = wsum([(pi[k], c[k] - gk(kind, k, t[j])) for k in ks]) / (1.0 - pi[j])
            nu = {j: (1.0 - pi[j]) / k_cnt for j in present}
            l_bar = float(sum(nu[j] * h[j] for j in present))
            e_bar = float(sum(nu[j] * e[j] for j in present))
            omega = wsum([(pi[k], own[k] - float(np.mean([gk(kind, k, t[j]) for j in present if j != k])))
                          for k in present])
            resid = a_pi - (l_bar - e_bar + omega)
            key = f"{name}@{scheme}"
            for stat, v in (("actual", a_pi), ("l_bar", l_bar), ("eps_bar", e_bar), ("omega", omega),
                            ("residual", resid)):
                rep.add("8", base, "identity_W", key, stat, v)
            side = {j: pi[j] * own[j] + (1.0 - pi[j]) * (h[j] - e[j]) for j in present}
            (lower, j_lo) = min((side[j], j) for j in _ties(t, "min"))
            (upper, j_hi) = max((side[j], j) for j in _ties(t, "max"))
            for stat, v in (("j_min", j_lo), ("pi_min", pi[j_lo]), ("g_min", own[j_lo]), ("H_min", h[j_lo]),
                            ("eps_min", e[j_lo]), ("lower", lower), ("actual", a_pi), ("upper_nojump", upper),
                            ("j_max", j_hi), ("pi_max", pi[j_hi]), ("g_max", own[j_hi]), ("H_max", h[j_hi]),
                            ("eps_max", e[j_hi])):
                rep.add("8", base, "bound_W", key, stat, v)
            if complete:
                if not abs(resid) <= TOL:
                    rep.problems.append(f"{base} W-account {key}: residual {resid!r}")
                if not (lower <= a_pi + TOL and a_pi <= upper + TOL):
                    rep.problems.append(f"{base} W-account bound {key}: actual {a_pi!r} outside [{lower!r}, {upper!r}]")


def _section5(data: Data, base: str, present: list[int], tabs: dict[int, pd.DataFrame], scal: dict[int, dict],
              gk: CdfFn, pdm: pd.DataFrame, rep: Report) -> None:
    """Per-region rows and shortfalls (section 5)."""
    if not len(pdm):
        return
    ref = pdm[pdm["variant"] == "gam_t_global_f01"]
    for var in ROWS5:
        rows = pdm[pdm["variant"] == var]
        cov = rows["cov"].to_numpy(dtype=np.float64)
        n = cov.size
        cs = e17s.cov_stats(rows)
        out = {"n_deploy": n, "n_ge_nominal": int((cov >= LEVEL - TOL).sum()),
               "share_ge_nominal": float(np.mean(cov >= LEVEL - TOL)) if n else NAN,
               "share_ge_nominal_m01": float(np.mean(cov >= LEVEL - 0.01 - TOL)) if n else NAN,
               "share_ge_nominal_m02": float(np.mean(cov >= LEVEL - 0.02 - TOL)) if n else NAN,
               "share_ge_085": float(np.mean(cov >= 0.85 - TOL)) if n else NAN,
               "cov_mean": cs["cov_mean"], "cov_lo": cs["cov_lo"], "cov_hi": cs["cov_hi"],
               "width_mean": float(np.nanmean(np.where(np.isfinite(rows["width"]), rows["width"], np.nan)))
               if n else NAN, "inf_share_mean": float(rows["inf"].mean()) if n else NAN,
               "is_mean": float(np.nanmean(rows["is"])) if n else NAN}
        if var != "gam_t_global_f01":
            gi = e13r.geo_interval(vo.paired_ratio(rows, ref, "is"))
            out.update({"is_ratio_gm": gi.mean, "is_ratio_lo": gi.lo, "is_ratio_hi": gi.hi, "is_ratio_n": gi.n})
        for stat, v in out.items():
            rep.add("5", base, "row", var, stat, float(v))
    for var, kind, mkey, kkey, rcol in (("fam_pac_t", "norm", "m_pac_t", "K_norm", "r_norm"),
                                        ("fam_pac", "raw", "m_pac", "K_raw", "r_raw")):
        ms = sorted({(int(scal[j][mkey]), int(scal[j][kkey])) for j in present})
        for m, k in ms:
            rep.add("5", base, "pac_rank", var, f"m={m},K={k}", m / (k + 1))
        sig = np.array([max(0.0, LEVEL - gk(kind, k, float(r)))
                        for j in present for k, r in tabs[j][rcol].items() if np.isfinite(r)])
        for stat, v in (("max", sig.max()), ("mean", sig.mean()), ("share_pos", float(np.mean(sig > TOL))),
                        ("median", float(np.median(sig))), ("p90", float(np.quantile(sig, 0.9))),
                        ("p99", float(np.quantile(sig, 0.99))), ("n_pairs", float(sig.size))):
            rep.add("5", base, "shortfall", var, stat, float(v))


def build(data: Data) -> Report:
    """All sections on both bases."""
    rep = Report()
    if not data.fam:
        rep.problems.append("no deployment found")
        return rep
    for base in BASES:
        build_base(data, base, rep)
    return rep


# ----------------------------------------------------------------------------- output


def _fmt(v: object) -> str:
    if isinstance(v, float | np.floating):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return f"{v:.6f}"
    return str(v)


def _table(df: pd.DataFrame, quantity: str, stats: Sequence[str], names: Sequence[str] | None = None) -> list[str]:
    """Markdown table: one line per (base, name), one column per stat."""
    sub = df[df["quantity"] == quantity]
    head = ["base", "name", *stats]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for base in BASES:
        b = sub[sub["base"] == base]
        for name in (names if names is not None else list(dict.fromkeys(b["name"]))):
            r = b[b["name"] == name].set_index("stat")["value"]
            if not len(r):
                continue
            lines.append("| " + " | ".join([base, name, *[_fmt(r.get(s, NAN)) for s in stats]]) + " |")
    return lines


def _id_or_w(problem: str) -> bool:
    """A problem of an identity (sections 4, 6) or of section 8, not of the bounds of section 3."""
    return "identity" in problem or "W-account" in problem


def render(data: Data, rep: Report, command: str) -> str:
    """Markdown text of the report (numbers and definitions only)."""
    df = pd.DataFrame(rep.rows)
    k1 = len(data.units)
    out = []
    if not data.complete:
        out.append(f"**INCOMPLETE**: missing {data.missing}, failed {data.failed}")
    out += [f"# E18 family: {data.dataset} (post hoc analysis after the confirmation)", "",
            (f"Convention: see the docstring of code/e18_family_report.py. K+1 = {k1} administrative units, w = 1/(K+1) = "
             f"{1 / k1:.6f}, alpha = {ALPHA}, {len(data.fam)} deployments read ({len(data.dirs)} block directories)."), "",
            f"Command: `{command}`", ""]
    s = ["mean", "min", "max", "median"]
    out += ["## 1. Easiness gap eps_j(T)", "", *_table(df[df["section"] == "1"], "eps", s), "",
            "Time part w·Σ[C^cal − C^test]:", "", *_table(df[df["section"] == "1"], "eps_time", s), "",
            "Context part w·Σ[C^test − G]:", "", *_table(df[df["section"] == "1"], "eps_context", s), ""]
    out += ["## 2. Actual mean coverage over the left-out units", "", *_table(df[df["section"] == "2"], "avg_cov", ["value"]), "",
            "Largest absolute difference from the deployment-level pooled coverage of the same row of targets.csv:", "",
            *_table(df[df["section"] == "2"], "avg_cov_vs_targets", ["max_abs_diff"]), ""]
    b = ["lower", "actual", "upper", "lower_fine", "upper_fine", "j_min", "j_max"]
    out += ["## 3. The two bounds of Theorem A", "", *_table(df[df["section"] == "3"], "d", ["max_jump", "one_over_min_n"]), "",
            *_table(df[df["section"] == "3"], "bound", b), "",
            "Leave-one-out pool weighted by valid pairs:", "", *_table(df[df["section"] == "3"], "eps_loo_w", s), "",
            *_table(df[df["section"] == "3"], "bound_loo_w", ["w_max", "d_loo", "lower", "actual", "upper"]), "",
            *_table(df[df["section"] == "3"], "loo_w", ["count"]), "",
            "Check of the bounds: " + ("all within the two bounds" if not [p for p in rep.problems if not _id_or_w(p)]
                        else "**violations**: " + "; ".join(p for p in rep.problems if not _id_or_w(p))), ""]
    out += ["## 4. Identity check (ideal function as calibration function)", "", *_table(df[df["section"] == "4"], "identity", ["avg_cov"]), "",
            f"1 − alpha = {LEVEL}; " + ("all ≥ 1 − alpha" if not [p for p in rep.problems if "identity" in p]
                                        else "**violations**"), ""]
    r5 = ["n_deploy", "n_ge_nominal", "share_ge_nominal", "share_ge_nominal_m01", "share_ge_nominal_m02",
          "share_ge_085", "cov_mean", "cov_lo", "cov_hi", "width_mean", "inf_share_mean", "is_mean", "is_ratio_gm",
          "is_ratio_lo", "is_ratio_hi", "is_ratio_n"]
    sub5 = df[df["section"] == "5"]
    pac = sub5[sub5["quantity"] == "pac_rank"]
    out += ["## 5. Per-region guarantee (Theorem B)", "", *_table(sub5, "row", r5, list(ROWS5)), "",
            "PAC rank m and m/(K+1): " + "; ".join(f"{r.base} {r.name} {r.stat} → {r.value:.6f}"
                                             for r in pac.itertuples()), "",
            "Deficit sigma_{k|j} = max(0, 1 − alpha − G_k(r_{k|j})):", "",
            *_table(sub5, "shortfall", ["n_pairs", "share_pos", "median", "mean", "p90", "p99", "max"]), ""]
    out += ["## 6. Accounting identity (equal weights): A = calibration mixture mean at the threshold − mean easiness gap + own-threshold term", "",
            *_table(df[df["section"] == "6"], "identity_E",
                    ["actual", "mixture_at_threshold", "eps_bar", "delta_own", "residual"]), ""]
    out += ["## 7. Sharpened bound of the equal-weight rule with atom: (K+1)(A − (1−alpha)) ≥ G_{j−}(T_{j−}) − K·eps_{j−} (eps normalized by 1/K)", "",
            "tolerance = G_{j−}(T_{j−})/K; margin = tolerance − eps_{j−}; when it is non-negative, the mean coverage is not below 1 − alpha.", "",
            *_table(df[df["section"] == "7"], "sharp",
                    ["lower_sharp", "actual", "upper_sharp", "j_min", "g_min", "eps_min", "tolerance", "margin",
                     "j_max", "g_max", "eps_max"]), ""]
    sub8 = df[df["section"] == "8"] if len(df) else df
    names8 = [f"{n}@{w}" for w in WEIGHT_SCHEMES for n in ID_THRESHOLDS]
    w_probs = [p for p in rep.problems if "W-account" in p]
    out += ["## 8. Weighted accounting identity: A^π = l_bar − eps_bar + omega (pairs: π_k ∝ number of valid pairs; sensors: π_k ∝ n_targets)", "",
            "ν_j = (1 − π_j)/K; H^π_j, ε^π_j normalized by 1/(1 − π_j); lower, upper_nojump use the deployments with the smallest and the largest threshold.", "",
            *_table(sub8, "identity_W", ["actual", "l_bar", "eps_bar", "omega", "residual"], names8), "",
            *_table(sub8, "bound_W", ["j_min", "pi_min", "g_min", "H_min", "eps_min", "lower", "actual",
                                      "upper_nojump", "j_max", "pi_max", "g_max", "H_max", "eps_max"], names8), "",
            "Check of section 8: " + ("residual 0, lower ≤ A^π ≤ upper_nojump" if not w_probs
                          else "**violations**: " + "; ".join(w_probs)), ""]
    if rep.notes:
        out += ["## Notes", "", *[f"- {n}" for n in rep.notes], ""]
    if rep.problems:
        out += ["## Violations (stop and report, do not change the bounds)", "", *[f"- {p}" for p in rep.problems], ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry.

    Returns:
        0 written; 1 incomplete (or refusing to write an incomplete report under evidence/); 2 a bound or the
        identity is violated (outputs written).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--root", type=Path, required=True, help="root of the block directories of one year")
    p.add_argument("--dataset", required=True)
    p.add_argument("--splits-dir", type=Path, required=True, help="fam splits directory with admin_units.csv")
    p.add_argument("--label", required=True, help="e.g. aqs_pm25_2023")
    p.add_argument("--scheme", default="cluster")
    p.add_argument("--out", type=Path, default=None, help="default evidence/E18_family_<label>.md")
    p.add_argument("--allow-incomplete", action="store_true")
    ns = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    out = ns.out if ns.out is not None else PROJECT / "evidence" / f"E18_family_{ns.label}.md"
    data = load(ns.root, ns.dataset, ns.splits_dir, ns.scheme)
    if not data.complete:
        logger.error("incomplete: missing %s, failed %s", data.missing, data.failed)
        if not ns.allow_incomplete:
            return 1
        if (PROJECT / "evidence").resolve() in out.resolve().parents:
            logger.error("an incomplete report is not written under evidence/; give --out elsewhere")
            return 1
    rep = build(data)
    command = f"{shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data, rep, command))
    pd.DataFrame(rep.rows, columns=["section", "base", "quantity", "name", "stat", "value"]).to_csv(
        out.with_suffix(".csv"), index=False)
    for prob in rep.problems:
        logger.error("VIOLATION %s", prob)
    logger.info("wrote %s and %s", out, out.with_suffix(".csv"))
    return 2 if rep.problems else 0


if __name__ == "__main__":
    sys.exit(main())
