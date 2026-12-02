"""Coverage of every held-out area on a map, Split CP and GapCal, AQS 2024 and EEA 2024 (kriging predictor), full width.

One row of four choropleth maps: (a) Split CP and (b) GapCal on the 46 held-out states of AQS 2024 (contiguous US,
EPSG:5070); (c) Split CP and (d) GapCal on the 23 held-out countries of EEA 2024 (Europe, EPSG:3035, clipped to
lon CLIP_EU[0]..CLIP_EU[2], lat CLIP_EU[1]..CLIP_EU[3], so overseas territories such as French Guiana and Svalbard
drop out; Jan Mayen, inside that box, is removed as well). Frozen protocol (calibration and test times
interleaved), the setting of the Cov. and <85 columns of table III (paper/tables/v3/tab_confirm.tex). Each held-out area is filled by the bin of its coverage: below 75%
wine, 75% to below 85% rose, 85% to below 90% sand, 90% and above light blue (palette of figstyle); areas not held
out are light grey; borders white. A held-out area whose projected area on paper is below SMALL_PT2 square points,
and the District of Columbia in any case, also gets a circle of radius MARK_R points at its representative point,
filled with its bin colour. In a free corner of each map: the number of areas below 85%. One legend under the row.

Inputs (only these): paper/figures/data/fig_deploy.csv (coverage per area) and fig_deploy.json (table III strings),
evidence/E27_gaplikeness.csv (area code per deployment: 2-digit state FIPS for AQS, ISO 3166-1 alpha-2 in
parentheses for EEA), and the boundary archives under external/geo/ (US Census 2023 states 1:20m, field STATEFP;
Natural Earth 1:50m admin 0, field ISO_A2_EH), read in place from the zips.

Checks (exit 1, only the log is written): (1) the E27 coverages (cov_splitcp_krg, cov_gapcal_krg) equal the csv
within 1e-6 for every area; (2) 46 AQS and 23 EEA areas, each code matches exactly one boundary polygon; (3) the
count of areas below 85% equals below85_share x n_deploy of the json for each data set and method; (4) every text is
at least 8 pt, inside the figure, overlaps no other text and no other panel, and the count text overlaps no polygon.

Outputs: paper/figures/out/fig_deploy_map.{svg,pdf,png,log} (the log holds the per-area table, the checks, the
figure size and the panel positions).

Run:
    uv run --offline --no-project --python .venv/bin/python --with matplotlib \
        --with geopandas python -I paper/figures/fig_deploy_map.py

"""

from __future__ import annotations

import csv
import itertools
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle

logger = logging.getLogger(__name__)

DATA_CSV = ROOT / "paper" / "figures" / "data" / "fig_deploy.csv"
DATA_JSON = ROOT / "paper" / "figures" / "data" / "fig_deploy.json"
E27_CSV = ROOT / "evidence" / "E27_gaplikeness.csv"
US_ZIP = ROOT / "external" / "geo" / "census_states_2023" / "cb_2023_us_state_20m.zip"
EU_ZIP = ROOT / "external" / "geo" / "naturalearth_50m_admin0" / "ne_50m_admin_0_countries.zip"
OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig_deploy_map"

US_DROP = {"02", "15", "60", "66", "69", "72", "78"}  # Alaska, Hawaii and the territories
US_CRS, EU_CRS = "EPSG:5070", "EPSG:3035"
CLIP_EU = (-11.0, 34.0, 32.0, 71.5)  # lon min, lat min, lon max, lat max (Nordkapp is at 71.2 N)
JAN_MAYEN = (-10.0, 70.5, -7.0, 71.5)  # Norwegian island inside CLIP_EU, overseas like Svalbard: removed
MARGIN = 0.02  # map extent margin, share of the larger span

FIG_W = figstyle.COL2  # 7.16 in, IEEEtran text width
PAD_X, GAP = 0.02, 0.10  # inches: left and right pad, gap between panels
TITLE_H, LEGEND_H = 0.17, 0.20  # inches above the maps (titles) and below them (legend)
FS = 8.0
MIN_FS = 8.0
NOT_HELD = "#DDDDDD"
EDGE_LW = 0.3
SMALL_PT2 = 2.0  # areas below this on paper (square points) get a circle
MARK_R = 2.0  # circle radius in points
ALWAYS_MARK = {"11"}  # District of Columbia
CORNER_INSET = 0.03  # inches from the axes corner to the count text

BINS: tuple[tuple[float, str, str], ...] = (  # (upper bound, colour, legend label); last bin open
    (75.0, figstyle.PALETTE["wine"], "< 75%"),
    (85.0, figstyle.PALETTE["rose"], "75–85%"),
    (90.0, figstyle.PALETTE["sand"], "85–90%"),
    (float("inf"), figstyle.PALETTE["lightblue"], "≥ 90%"),
)
LOW = 85.0
METHODS = ("Split CP", "GapCal")
E27_COL = {"Split CP": "cov_splitcp_krg", "GapCal": "cov_gapcal_krg"}


@dataclass(frozen=True)
class Net:
    """One data set: name, expected number of areas, boundary field, projection."""

    name: str
    n: int
    crs: str


NETS = (Net("AQS 2024", 46, US_CRS), Net("EEA 2024", 23, EU_CRS))
PANELS = (("(a)", "Split CP", 0), ("(b)", "GapCal", 0), ("(c)", "Split CP", 1), ("(d)", "GapCal", 1))


class CheckError(RuntimeError):
    """An input or layout check failed; only the log is written."""


def bin_of(v: float) -> int:
    """Index of the colour bin of coverage v (%)."""
    return next(i for i, (hi, _, _) in enumerate(BINS) if v < hi)


def read_coverage() -> tuple[dict[str, Any], dict[str, dict[str, dict[str, float]]]]:
    """Read the json, the csv and E27; check E27 against the csv (check 1).

    Returns:
        (json, net -> area code -> method -> coverage in %).

    Raises:
        CheckError: A coverage differs, a deployment has no code, or a count is wrong.
    """
    meta = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    csv_cov: dict[tuple[str, str, int], float] = {}
    with DATA_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] in {n.name for n in NETS} and r["method"] in METHODS:
                csv_cov[(r["dataset"], r["method"], int(r["deploy"]))] = float(r["coverage_pct"])
    out: dict[str, dict[str, dict[str, float]]] = {n.name: {} for n in NETS}
    worst = 0.0
    with E27_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["network"] not in out:
                continue
            if r["network"] == "AQS 2024":
                code = r["unit"].strip()
                if not re.fullmatch(r"\d{2}", code):
                    raise CheckError(f"AQS unit {r['unit']!r} is not a 2-digit FIPS code")
            else:
                m = re.search(r"\(([A-Z]{2})\)", r["unit"])
                if m is None:
                    raise CheckError(f"EEA unit {r['unit']!r} has no ISO code in parentheses")
                code = m.group(1)
            if code in out[r["network"]]:
                raise CheckError(f"{r['network']}: code {code} appears twice in E27")
            out[r["network"]][code] = {}
            for meth in METHODS:
                key = (r["network"], meth, int(r["deploy"]))
                if key not in csv_cov:
                    raise CheckError(f"{key} is in E27 but not in {DATA_CSV.name}")
                e27 = float(r[E27_COL[meth]])
                worst = max(worst, abs(e27 - csv_cov[key]))
                if abs(e27 - csv_cov[key]) > 1e-6:
                    raise CheckError(f"{key}: E27 {e27!r}, csv {csv_cov[key]!r}")
                out[r["network"]][code][meth] = csv_cov.pop(key)
    if csv_cov:
        raise CheckError(f"{len(csv_cov)} csv rows have no E27 row, e.g. {next(iter(csv_cov))}")
    for net in NETS:
        if len(out[net.name]) != net.n:
            raise CheckError(f"{net.name}: {len(out[net.name])} areas, expected {net.n}")
    logger.info("check 1 passed: E27 coverage equals %s for all %s areas (largest difference %.2e)",
                DATA_CSV.name, " + ".join(str(len(out[n.name])) for n in NETS), worst)
    return meta, out


def check_counts(meta: dict[str, Any], cov: dict[str, dict[str, dict[str, float]]]) -> dict[tuple[str, str], int]:
    """Check 3: areas below 85% against the json share of table III.

    Returns:
        (net, method) -> number of areas below 85%.
    """
    cells = {(c["dataset"], c["method"]): c for c in meta["cells"]}
    counts: dict[tuple[str, str], int] = {}
    for net in NETS:
        for meth in METHODS:
            k = sum(v[meth] < LOW for v in cov[net.name].values())
            c = cells[(net.name, meth)]
            want = float(c["below85_share"]) * int(c["n_deploy"])
            if int(c["n_deploy"]) != net.n or abs(k - want) > 1e-9:
                raise CheckError(f"{net.name} {meth}: {k} of {net.n} below 85%, json {want} of {c['n_deploy']}")
            counts[(net.name, meth)] = k
            logger.info("check 3 passed: %s %s: %d of %d below 85%% (json share %.6f, table string %s%%)",
                        net.name, meth, k, net.n, float(c["below85_share"]), c["b85_str"])
    return counts


def read_bounds(cov: dict[str, dict[str, dict[str, float]]]) -> dict[str, gpd.GeoDataFrame]:
    """Read, clip and project the boundaries; check 2 (each code matches exactly one polygon).

    Returns:
        net -> frame with columns code, name, held (bool), geometry, in the projection of the net.
    """
    us = gpd.read_file(f"zip://{US_ZIP}")
    us = us[~us["STATEFP"].isin(US_DROP)]
    us = gpd.GeoDataFrame({"code": us["STATEFP"].astype(str), "name": us["NAME"].astype(str)},
                          geometry=us.geometry.values, crs=us.crs)
    eu = gpd.read_file(f"zip://{EU_ZIP}")
    eu = gpd.GeoDataFrame({"code": eu["ISO_A2_EH"].astype(str), "name": eu["NAME"].astype(str)},
                          geometry=eu.geometry.values, crs=eu.crs)
    eu = eu.to_crs("EPSG:4326")
    eu["geometry"] = eu.geometry.intersection(box(*CLIP_EU)).difference(box(*JAN_MAYEN))
    eu = eu[~eu.geometry.is_empty]
    out: dict[str, gpd.GeoDataFrame] = {}
    for net, gdf in zip(NETS, (us, eu), strict=True):
        gdf = gdf.to_crs(net.crs)
        gdf = gdf[gdf.geometry.area > 0].reset_index(drop=True)  # drops slivers of lines or points left by the clip
        for code in cov[net.name]:
            hits = int((gdf["code"] == code).sum())
            if hits != 1:
                raise CheckError(f"{net.name}: code {code} matches {hits} polygons")
        gdf["held"] = gdf["code"].isin(set(cov[net.name]))
        out[net.name] = gdf
        ctx = gdf.loc[~gdf["held"], "name"].tolist()
        logger.info("check 2 passed: %s: %d codes, each matches exactly one polygon; %d areas not held out drawn "
                    "grey: %s", net.name, len(cov[net.name]), len(ctx), ", ".join(sorted(ctx)))
    return out


def extent(gdf: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    """Map extent: bounds of the held-out areas plus MARGIN of the larger span."""
    x0, y0, x1, y1 = gdf.loc[gdf["held"]].total_bounds
    m = MARGIN * max(x1 - x0, y1 - y0)
    return float(x0 - m), float(y0 - m), float(x1 + m), float(y1 + m)


def layout(exts: dict[str, tuple[float, float, float, float]]) -> tuple[float, float, list[tuple[float, ...]]]:
    """Panel boxes in inches: equal map height, widths by aspect ratio, filling the width.

    Returns:
        (figure height, map height, [(left, bottom, width, height)] for the four panels).
    """
    aspect = {k: (e[2] - e[0]) / (e[3] - e[1]) for k, e in exts.items()}
    aspects = [aspect[NETS[i].name] for _, _, i in PANELS]
    h = (FIG_W - 2 * PAD_X - (len(PANELS) - 1) * GAP) / sum(aspects)
    fig_h = math.ceil((LEGEND_H + h + TITLE_H) * 50.0 - 1e-9) / 50.0  # whole pixels at 150 and 300 dpi; slack on top
    boxes: list[tuple[float, ...]] = []
    x = PAD_X
    for a in aspects:
        boxes.append((x, LEGEND_H, a * h, h))
        x += a * h + GAP
    return fig_h, h, boxes


def free_corner(ax: Axes, fig: Figure, gdf: gpd.GeoDataFrame, text: str) -> Text:
    """Put the count text in the first corner (lower left, upper left, lower right, upper right) where it overlaps no
    polygon.

    Raises:
        CheckError: Every corner overlaps a polygon.
    """
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    dx, dy = CORNER_INSET / ax.get_position().width / fig.get_figwidth(), \
        CORNER_INSET / ax.get_position().height / fig.get_figheight()
    for x, y, ha, va in ((dx, dy, "left", "bottom"), (dx, 1 - dy, "left", "top"),
                         (1 - dx, dy, "right", "bottom"), (1 - dx, 1 - dy, "right", "top")):
        t = ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=FS, linespacing=1.0, zorder=6)
        bb = t.get_window_extent(renderer)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        if not gdf.geometry.intersects(box(x0, y0, x1, y1)).any():
            return t
        t.remove()
    raise CheckError(f"no free corner for {text!r}")


def draw(cov: dict[str, dict[str, dict[str, float]]], geo: dict[str, gpd.GeoDataFrame],
         counts: dict[tuple[str, str], int]) -> tuple[Figure, list[Axes], list[Text], list[str], float]:
    """The four maps, titles, count texts and the legend.

    Returns:
        (figure, axes, count texts, names of the areas with a circle, map height in inches).
    """
    exts = {n: extent(g) for n, g in geo.items()}
    fig_h, h, boxes = layout(exts)
    fig = plt.figure(figsize=(FIG_W, fig_h))
    axes: list[Axes] = []
    count_texts: list[Text] = []
    marked: set[str] = set()
    for (tag, meth, i), (l, b, w, hh) in zip(PANELS, boxes, strict=True):
        net = NETS[i]
        gdf = geo[net.name]
        ax = fig.add_axes((l / FIG_W, b / fig_h, w / FIG_W, hh / fig_h))
        ax.set_axis_off()
        x0, y0, x1, y1 = exts[net.name]
        ctx, held = gdf.loc[~gdf["held"]], gdf.loc[gdf["held"]]
        colours = [BINS[bin_of(cov[net.name][c][meth])][1] for c in held["code"]]
        if len(ctx):
            ctx.plot(ax=ax, color=NOT_HELD, edgecolor="white", linewidth=EDGE_LW, zorder=1)
        held.plot(ax=ax, color=colours, edgecolor="white", linewidth=EDGE_LW, zorder=2)
        pt2_per_m2 = (w * 72.0 / (x1 - x0)) ** 2
        for code, name, geom, col in zip(held["code"], held["name"], held.geometry, colours, strict=True):
            if code in ALWAYS_MARK or geom.area * pt2_per_m2 < SMALL_PT2:
                p = geom.representative_point()
                ax.plot([p.x], [p.y], ls="none", marker="o", ms=2 * MARK_R, mfc=col, mec="#222222", mew=0.4,
                        zorder=5)
                marked.add(f"{name} ({code}, {geom.area * pt2_per_m2:.2f} pt2)")
        ax.set_xlim(x0, x1)  # after plotting: GeoDataFrame.plot autoscales
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")
        fig.text((l + w / 2) / FIG_W, (b + hh + 0.03) / fig_h, f"{tag} {meth}, {net.name}", ha="center",
                 va="bottom", fontsize=FS)
        k = counts[(net.name, meth)]
        count_texts.append(free_corner(ax, fig, gdf, f"{k} of {net.n}\nbelow 85%"))
        axes.append(ax)
    handles = [Patch(facecolor=c, edgecolor="none", label=lab) for _, c, lab in BINS]
    handles.append(Patch(facecolor=NOT_HELD, edgecolor="none", label="not held out"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01 / fig_h), ncol=len(handles),
               fontsize=FS, frameon=False, handlelength=1.4, handleheight=0.9, handletextpad=0.4,
               columnspacing=1.6, borderaxespad=0.0, borderpad=0.0)
    return fig, axes, count_texts, sorted(marked), h


def check_layout(fig: Figure, axes: list[Axes], count_texts: list[Text], geo: dict[str, gpd.GeoDataFrame]) -> None:
    """Check 4: text size, text inside the figure, no text overlaps another text or another panel.

    Raises:
        CheckError: A rule is broken.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes: list[tuple[Text, Bbox]] = []
    for t in texts:
        if t.get_fontsize() < MIN_FS - 1e-9:
            raise CheckError(f"text {t.get_text()!r} is {t.get_fontsize()} pt")
        bb = t.get_window_extent(renderer)
        if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
            raise CheckError(f"text {t.get_text()!r} outside the figure: {bb.bounds}")
        boxes.append((t, bb))
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if b1.overlaps(b2):
            raise CheckError(f"texts {t1.get_text()!r} and {t2.get_text()!r} overlap")
    ax_boxes = [ax.get_window_extent(renderer) for ax in axes]
    for a, b in itertools.combinations(ax_boxes, 2):
        if a.overlaps(b):
            raise CheckError("two panels overlap")
    for t, bb in boxes:
        own = t.axes
        for ax, ab in zip(axes, ax_boxes, strict=True):
            if ax is not own and bb.overlaps(ab):
                raise CheckError(f"text {t.get_text()!r} overlaps panel {axes.index(ax)}")
    for ax in axes:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        bb = ax.get_window_extent(renderer)
        if abs((x1 - x0) / bb.width - (y1 - y0) / bb.height) > 1e-6 * (x1 - x0) / bb.width:
            raise CheckError("a map is not drawn at equal scale in x and y")
        if (x0, y0, x1, y1) != extent(geo[NETS[0 if bb.width > bb.height else 1].name]):
            raise CheckError(f"map limits {(x0, y0, x1, y1)} are not the extent of the held-out areas")
    logger.info("check 4 passed: %d texts, all >= %.0f pt, inside the figure, no two overlap; no text overlaps "
                "another panel; panels disjoint; equal x/y scale in every map; the %d count texts overlap no "
                "polygon", len(boxes), MIN_FS, len(count_texts))
    logger.info("  texts: %s", " | ".join(t.get_text().replace("\n", " ") for t, _ in boxes))


def log_table(cov: dict[str, dict[str, dict[str, float]]], geo: dict[str, gpd.GeoDataFrame]) -> None:
    """Per-area table: code, name, coverage and bin for each method."""
    for net in NETS:
        names = dict(zip(geo[net.name]["code"], geo[net.name]["name"], strict=True))
        logger.info("%s (%d areas; coverage in %%, bin label)", net.name, net.n)
        logger.info("  %-4s %-22s %9s %-8s %9s %-8s", "code", "name", "Split CP", "bin", "GapCal", "bin")
        for code in sorted(cov[net.name], key=lambda c: names[c]):
            s, g = cov[net.name][code]["Split CP"], cov[net.name][code]["GapCal"]
            logger.info("  %-4s %-22s %9.3f %-8s %9.3f %-8s", code, names[code], s, BINS[bin_of(s)][2], g,
                        BINS[bin_of(g)][2])


def main() -> int:
    """Read, check, draw and write SVG, PDF, PNG and the log; 1 (log only) when a check fails."""
    log_path = OUT_STEM.with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(message)s")
    logger.setLevel(logging.INFO)
    for hd in (logging.StreamHandler(), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        hd.setFormatter(fmt)
        logger.addHandler(hd)
    logger.info("== paper/figures/fig_deploy_map.py ==")
    try:
        meta, cov = read_coverage()
        geo = read_bounds(cov)
        counts = check_counts(meta, cov)
        figstyle.apply()
        fig, axes, count_texts, marked, h = draw(cov, geo, counts)
        check_layout(fig, axes, count_texts, geo)
    except (CheckError, OSError, KeyError, ValueError) as exc:
        logger.error("CHECK FAILED, nothing but the log written: %s", exc)
        return 1
    log_table(cov, geo)
    logger.info("areas with a circle (DC always; others below %.1f pt2 on paper): %s", SMALL_PT2,
                "; ".join(marked) if marked else "none")
    logger.info("figure %.2f x %.3f in (maps %.3f in high, legend band %.2f in, rest above the maps for the titles)",
                fig.get_figwidth(), fig.get_figheight(), h, LEGEND_H)
    for (tag, meth, i), ax in zip(PANELS, axes, strict=True):
        p = ax.get_position()
        logger.info("  panel %s %s, %s: left %.3f, bottom %.3f, width %.3f, height %.3f in", tag, meth,
                    NETS[i].name, p.x0 * FIG_W, p.y0 * fig.get_figheight(), p.width * FIG_W,
                    p.height * fig.get_figheight())
    for ext, dpi in ((".svg", None), (".pdf", None), (".png", 300)):
        fig.savefig(OUT_STEM.with_suffix(ext), dpi=dpi or "figure")
        logger.info("wrote %s", OUT_STEM.with_suffix(ext).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
