"""Fig. 1 (motivation) of the GapCal paper, v4.22 (2026-11-30), redrawn so that each panel reads at a glance.

Panels (data and selection rules unchanged since v4.6 / v4.21):
(a) the EEA 2024 network around Portugal, whose stations are all removed to make a gap: Natural Earth borders under
    the stations, Portugal shaded; monitored sensors filled grey circles, removed stations hollow rose circles; A (a
    monitored sensor, hidden for calibration) a teal pin, B (one of the removed stations) a rose pin, each with its
    letter inside and its distance to the nearest monitored sensor beside it (no segment: A's 8 km would not show); the
    view is the recorded window moved VIEW_SHIFT_KM east so that A's label fits on its right; the label spots avoid
    the dots, and A's label also keeps clear of the removed stations;
(b) one week at B: readings, prediction, the split CP interval (teal), the GapCal interval (indigo), the readings
    outside the split CP interval (rose crosses); the headline gives B's coverage from July to December 2024 with the
    method names in the colours of their intervals;
(c) over the 23 countries held out in turn, the distance to the nearest monitored sensor of the single hidden
    sensors (teal) and of the locations in the gaps (rose); the dashed line is the 0.9 quantile of the former (median
    over the 23 countries), with arrows saying what lies on each side; A and B marked at their distances.

Colours carry one meaning each across the panels: grey = monitored sensors; teal = single hidden sensors and split
CP, which is calibrated on them; rose = the gap (removed stations, B, and B's readings that split CP misses); indigo =
GapCal; sand = the held-out country. The map, (b) and (c) share their left edge, and the map's legend, (b) and (c)
their right edge.

Data: ``paper/figures/data/fig1_example.csv`` and ``.json`` (``code/fig1_example.py``), ``fig1c_distances.csv`` and
``.json`` (``code/fig1c_distances.py``), coordinates from ``data_e23/eea2024/clean/aqs_pm25.npz``, country borders from
``external/geo/naturalearth_50m_admin0/ne_50m_admin_0_countries.zip`` (public domain, see external/geo/README.md).
Every printed number goes to the log. The v4.21 script is ``paper/figures/old_v1/fig1_motivation_v421.py`` (outputs in
``paper/figures/out/old_v421/``).

Checks: the window holds the number of monitored sensors recorded in the json; A's and B's distances recomputed from
the coordinates equal the json; the pooled share of (c) equals the json; after a full draw no text leaves the figure
or overlaps another text, and the legend row is clear of the map and of (b).

Run:
    uv run --offline --no-project --python 3.12 --with matplotlib --with scipy --with numpy \
        --with geopandas python -I paper/figures/fig1_motivation.py

"""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import Patch, Polygon
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Bbox
from shapely.geometry import box as shp_box

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = ROOT / "paper" / "figures" / "data" / "fig1_example.csv"
DATA_JSON = DATA_CSV.with_suffix(".json")
NPZ = ROOT / "data_e23" / "eea2024" / "clean" / "aqs_pm25.npz"
NE_ZIP = ROOT / "external" / "geo" / "naturalearth_50m_admin0" / "ne_50m_admin_0_countries.zip"
OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig1_motivation"
DIST_CSV = ROOT / "paper" / "figures" / "data" / "fig1c_distances.csv"
DIST_JSON = DIST_CSV.with_suffix(".json")

EARTH_RADIUS_KM = 6371.0088
WIDTH_IN = 3.40
MAP_IN = 1.36  # side of the square map (a)
H_SERIES_IN = 0.86  # axes height of (b)
H_DIST_IN = 0.60  # axes height of (c)
BOTTOM_C_IN = 0.30  # bottom of (c): its tick labels and x label below
GAP_BC_IN = 0.22  # top of (c) to the bottom of (b): the date labels of (b)
LEFT_IN = 0.36  # left edge of (b) and (c): the y labels
RIGHT_PAD_IN = 0.04
DIST_BINS = np.logspace(np.log10(0.3), np.log10(800.0), 22)  # (c): log bins; distances outside go to the end bins
WEEK_H = 168
FS = 7.5  # body text
FS_SMALL = 7.0  # ticks, legend, labels
PIN_S = 34.0  # marker area (pt^2) of the pins A and B
B_SHOW_SENSOR = 1363  # (a) is a schematic: B is drawn at this removed station of central Portugal, ...
B_SHOW_TO = 725  # ... with its line to this monitored sensor up and to the right (checked in draw_map)
VIEW_SHIFT_KM = 80.0  # (a): the view is moved east of the recorded window so that A's label fits on its right
Y_STEP = 10.0
# candidate offsets (points) of a label next to a marker, in order of preference
OFFSETS = ((6.0, 0.0, "left", "center"), (5.0, 5.0, "left", "bottom"), (5.0, -5.0, "left", "top"),
           (0.0, -7.0, "center", "top"), (0.0, 7.0, "center", "bottom"), (-6.0, 0.0, "right", "center"),
           (-5.0, 5.0, "right", "bottom"), (-5.0, -5.0, "right", "top"))
COUNTRY_NAMES = {"PT": "Portugal", "ES": "Spain", "FR": "France", "IT": "Italy", "DE": "Germany"}

INDIGO = figstyle.PALETTE["indigo"]
TEAL = figstyle.PALETTE["teal"]
SAND = figstyle.PALETTE["sand"]
ROSE = figstyle.PALETTE["rose"]
SENSOR_GREY = "#6F6F6F"
READING_GREY = "#8C8C8C"
LAND = "#E4E4E4"
SEA = "#EAF4FA"  # a light tint of the palette's light blue
BORDER = "#FFFFFF"
DARK = "#222222"
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def project_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """Equirectangular projection around (lat0, lon0) in km, as code/fig1_example.project_km."""
    x = EARTH_RADIUS_KM * np.radians(np.asarray(lon) - lon0) * math.cos(math.radians(lat0))
    y = EARTH_RADIUS_KM * np.radians(np.asarray(lat) - lat0)
    return np.column_stack([x, y])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km (uk_core.haversine_matrix formula)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(max(a, 0.0), 1.0)))


def pct(x: float) -> int:
    """Whole percent, half away from zero."""
    return math.floor(100.0 * x + 0.5)


def read_data() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The hourly table of (b) as arrays and the json record.

    Raises:
        RuntimeError: If the json records failed checks or the table is not one week.
    """
    info = json.loads(DATA_JSON.read_text())
    if not info["checks"]["passed"]:
        raise RuntimeError("fig1_example.json records failed checks; not drawing")
    with DATA_CSV.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != WEEK_H:
        raise RuntimeError(f"expected {WEEK_H} hourly rows, got {len(rows)}")
    out: dict[str, np.ndarray] = {}
    for col in rows[0]:
        vals = [r[col] for r in rows]
        if col == "time_utc":
            out[col] = np.array(vals)
        elif vals[0] in ("True", "False"):
            out[col] = np.array([v == "True" for v in vals])
        else:
            out[col] = np.array([float(v) if v != "" else np.nan for v in vals])
    return out, info


def read_distances() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Data of (c): leave-one-out and gap distances (km) pooled over the 23 deployments, and the json record.

    Raises:
        RuntimeError: If the csv disagrees with the json record.
    """
    rec = json.loads(DIST_JSON.read_text())
    loo: list[float] = []
    gap: list[float] = []
    deploys: list[int] = []
    with DIST_CSV.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["group"] == "gap":
                gap.append(float(r["km"]))
                deploys.append(int(r["deploy"]))
            else:
                loo.append(float(r["km"]))
    loo_a, gap_a = np.asarray(loo), np.asarray(gap)
    if gap_a.size != int(rec["n_targets_pooled"]) or rec["n_deploy"] != 23:
        raise RuntimeError("fig1c_distances.csv and .json disagree")
    q90 = {int(p["deploy"]): float(p["loo_q90_km"]) for p in rec["per_deploy"]}
    share = float(np.mean([g > q90[k] for g, k in zip(gap_a, deploys, strict=True)]))
    if abs(share - float(rec["share_sparse_pooled"])) > 1e-12:
        raise RuntimeError(f"pooled share {share} != json {rec['share_sparse_pooled']}")
    return loo_a, gap_a, rec


def place_label(ax: Axes, text: str, at: tuple[float, float], obstacles: tuple[np.ndarray, np.ndarray],
                taken: list[Bbox], bold: bool, size: float, offsets: tuple[tuple[float, float, str, str], ...]
                = OFFSETS, color: str = DARK) -> Text:
    """Put a label next to a point at the first candidate offset that stays inside the axes and covers no obstacle
    point (display distance below its radius plus 0.5 pt) and no text already placed.

    Args:
        ax: Axes (limits and aspect already set).
        text: The label.
        at: Anchor in data coordinates.
        obstacles: (points in data coordinates, radius of each in points).
        taken: Display extents of texts already placed.
        bold: Bold label.
        size: Font size.
        offsets: Candidate offsets.
        color: Text colour.

    Returns:
        The label (the least bad candidate if none is free; logged).
    """
    fig = ax.figure
    r = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    pts = ax.transData.transform(obstacles[0])
    rad = (obstacles[1] + 0.5) * px_per_pt
    kw = {"fontsize": size, "fontweight": "bold" if bold else "normal", "color": color, "zorder": 9,
          "path_effects": HALO}
    best: tuple[int, int] | None = None
    for k, (dx, dy, ha, va) in enumerate(offsets):
        t = ax.annotate(text, xy=at, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, **kw)
        bb = t.get_window_extent(r)
        t.remove()
        cx = np.clip(pts[:, 0], bb.x0, bb.x1)
        cy = np.clip(pts[:, 1], bb.y0, bb.y1)
        hits = int(np.sum(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) < rad))
        hits += sum(1 for other in taken if bb.overlaps(other))
        ab = ax.bbox
        if bb.x0 < ab.x0 + 1 or bb.x1 > ab.x1 - 1 or bb.y0 < ab.y0 + 1 or bb.y1 > ab.y1 - 1:
            hits += 1000
        if best is None or hits < best[0]:
            best = (hits, k)
        if hits == 0:
            break
    assert best is not None
    dx, dy, ha, va = offsets[best[1]]
    logger.info("label %r: offset (%.1f, %.1f) pt, %s/%s, %d conflicts", text, dx, dy, ha, va, best[0])
    return ax.annotate(text, xy=at, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, **kw)


def draw_basemap(ax: Axes, lat0: float, lon0: float, half: float, gap_code: str) -> None:
    """Country polygons of Natural Earth 1:50m under the stations: land light grey, borders white, the held-out
    country sand; clipped to a lon/lat box around the window and projected like the stations."""
    world = gpd.read_file(f"zip://{NE_ZIP}")
    dlat = 1.4 * half / 111.0
    dlon = 1.6 * half / (111.0 * math.cos(math.radians(lat0)))
    clip = shp_box(lon0 - dlon, lat0 - dlat, lon0 + dlon, lat0 + dlat)
    sub = world[world.intersects(clip)]
    n_poly = 0
    for code, geom in zip(sub["ISO_A2_EH"].astype(str), sub.geometry, strict=True):
        part = geom.intersection(clip)
        polys = list(part.geoms) if part.geom_type in ("MultiPolygon", "GeometryCollection") else [part]
        for poly in polys:
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            ring = np.asarray(poly.exterior.coords)
            xy = project_km(ring[:, 1], ring[:, 0], lat0, lon0)
            is_gap = code == gap_code
            ax.add_patch(Polygon(xy, closed=True, facecolor=SAND if is_gap else LAND, alpha=0.55 if is_gap else 1.0,
                                 edgecolor=BORDER, linewidth=0.8, zorder=0.5 if is_gap else 0))
            n_poly += 1
    logger.info("basemap: %d polygons of %d countries (%s)", n_poly, len(sub),
                ", ".join(sorted(set(sub["ISO_A2_EH"].astype(str)))))


def draw_map(ax: Axes, info: dict[str, Any]) -> dict[str, Any]:
    """Panel (a), a schematic map: the held-out country (all its stations removed), monitored sensors, removed
    stations, A and B as small pins with their letters right beside them, and from each pin a line to a nearby
    monitored sensor (an ordinary grey dot) labelled with A's or B's own distance to its nearest monitored sensor.
    Not to scale: A's 8 km neighbour lies under its pin, so its line goes to the nearest dot the pin leaves visible; B
    is drawn at B_SHOW_SENSOR in central Portugal with its line to B_SHOW_TO (see the comment in the body). No scale
    bar."""
    fig = ax.figure
    with np.load(NPZ, allow_pickle=False) as z:
        lat, lon = z["lat"].astype(float), z["lon"].astype(float)
    win = info["map_window"]
    lat0, lon0, half = float(win["lat0"]), float(win["lon0"]), float(win["half_km"])
    xy = project_km(lat, lon, lat0, lon0)
    targets = np.asarray(info["targets"], dtype=int)
    observed = np.setdiff1d(np.arange(lat.size), targets)
    in_win = np.abs(xy[observed]).max(axis=1) <= half
    if int(in_win.sum()) != int(win["n_observed"]):
        raise RuntimeError(f"window holds {int(in_win.sum())} monitored sensors, json says {win['n_observed']}")
    a, b = info["A"], info["B"]
    ia, ib, na, nb = int(a["index"]), int(b["index"]), int(a["nearest_monitored"]), int(b["nearest_monitored"])
    for who, i, j, rec in (("A", ia, na, a), ("B", ib, nb, b)):
        d = haversine_km(lat[i], lon[i], lat[j], lon[j])
        if abs(d - float(rec["nearest_km"])) > 1e-6:
            raise RuntimeError(f"{who}: distance {d} km != json {rec['nearest_km']}")
    ax.set_facecolor(SEA)
    draw_basemap(ax, lat0, lon0, half, info["country_code"])
    sx = VIEW_SHIFT_KM
    in_view = (np.abs(xy[observed][:, 0] - sx) <= half) & (np.abs(xy[observed][:, 1]) <= half)
    logger.info("view: the recorded window (%d monitored sensors) moved %.0f km east; %d monitored sensors in view",
                int(in_win.sum()), sx, int(in_view.sum()))
    obs_xy = xy[observed][in_view]
    ax.scatter(obs_xy[:, 0], obs_xy[:, 1], s=3.2, marker="o", color=SENSOR_GREY, linewidths=0, zorder=3)
    ax.scatter(xy[targets, 0], xy[targets, 1], s=9, marker="o", facecolors="white", edgecolors=ROSE, linewidths=0.75,
               zorder=3)
    ax.set_xlim(-half + sx, half + sx)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal", adjustable="box")
    ax.apply_aspect()
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color(figstyle.GREY)
    # (a) is a schematic. A's line goes to the nearest monitored sensor that its pin does not cover (the one 8 km away
    # lies under the pin). B is drawn at B_SHOW_SENSOR, a removed station of central Portugal, with its line to
    # B_SHOW_TO, up and to the right, about as near as that station's nearest monitored sensor. Both lines end on
    # ordinary grey dots; the numbers are A's and B's own distances.
    px_per_pt = fig.dpi / 72.0
    to_disp = ax.transData.transform
    pin_r = math.sqrt(PIN_S) / 2.0
    rel = (to_disp(obs_xy) - to_disp(xy[ia])) / px_per_pt
    d_pt = np.hypot(rel[:, 0], rel[:, 1])
    visible = d_pt > pin_r + 1.5
    # of the dots about as near as the nearest visible one (within 1 pt), the one most nearly straight above A
    close = visible & (d_pt <= float(np.min(d_pt[visible])) + 1.0)
    up = np.where(close, rel[:, 1] / np.maximum(d_pt, 1e-9), -np.inf)
    a_to = obs_xy[int(np.argmax(up))]
    ib_show = B_SHOW_SENSOR
    if ib_show not in set(targets.tolist()) or B_SHOW_TO not in set(observed.tolist()):
        raise RuntimeError("B_SHOW_SENSOR must be a removed station and B_SHOW_TO a monitored sensor")
    brg = math.degrees(math.atan2(*(xy[B_SHOW_TO] - xy[ib_show])[::-1]))
    if not 20.0 <= brg <= 75.0:
        raise RuntimeError(f"B's schematic line should go up and to the right, not at {brg:.0f} deg")
    b_xy, b_to = xy[ib_show], xy[B_SHOW_TO]
    logger.info("schematic: A's line to a dot %.1f pt away (A's true nearest, %.2f km, is under its pin); B drawn at "
                "removed station %d with its line at %.0f deg (B itself is station %d, %.1f km from its nearest)",
                float(np.hypot(*(to_disp(a_to) - to_disp(xy[ia])))) / px_per_pt, a["nearest_km"], ib_show, brg, ib,
                b["nearest_km"])
    segs = []
    for p0, p1 in ((xy[ia], a_to), (b_xy, b_to)):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=DARK, lw=0.75, zorder=2.5)
        segs.append(np.linspace(p0, p1, 40))
    for (px, py), col in ((xy[ia], TEAL), (b_xy, ROSE)):
        ax.scatter([px], [py], s=PIN_S, marker="o", facecolors=col, edgecolors=DARK, linewidths=0.8, zorder=6)
    # obstacles: dots, removed stations, the two line ends, the two pins (radii in points)
    pts = np.vstack([obs_xy, xy[targets], np.array([a_to, b_to]), np.array([xy[ia], b_xy])])
    rad = np.concatenate([np.full(obs_xy.shape[0], 1.0), np.full(targets.size, 1.8), np.full(2, 1.0),
                          np.full(2, pin_r)])
    placed: dict[str, Text] = {}
    a_km, b_km = round(float(a["nearest_km"])), round(float(b["nearest_km"]))
    # letters first, right beside their pins and away from the lines: A below its pin, B on the sea side
    gap = pin_r + 1.5

    def around(angles: tuple[int, ...]) -> tuple[tuple[float, float, str, str], ...]:
        out = []
        for ang in angles:
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            ha = "left" if c > 0.3 else ("right" if c < -0.3 else "center")
            va = "bottom" if s > 0.3 else ("top" if s < -0.3 else "center")
            out.append((float(gap * c), float(gap * s), ha, va))
        return tuple(out)

    seg_pts = np.vstack(segs)
    order = {"A": (270, 225, 315, 0, 180, 135, 45, 90), "B": (180, 135, 225, 270, 90, 315, 0, 45)}
    for who, (px, py) in (("A", xy[ia]), ("B", b_xy)):
        keep = np.ones(pts.shape[0], dtype=bool)
        keep[-2 + (0 if who == "A" else 1)] = False  # not its own pin
        obst = (np.vstack([pts[keep], seg_pts]), np.concatenate([rad[keep], np.full(seg_pts.shape[0], 0.8)]))
        taken = [tx.get_window_extent() for tx in placed.values()]
        placed[who] = place_label(ax, who, (float(px), float(py)), obst, taken, True, FS + 1.0,
                                  offsets=around(order[who]))
    # then the distances, beside the middle of each line, on either side of it
    for who, p0, p1, km in (("A", xy[ia], a_to, a_km), ("B", b_xy, b_to, b_km)):
        d0, d1 = to_disp(p0), to_disp(p1)
        nrm = np.array([-(d1 - d0)[1], (d1 - d0)[0]]) / max(float(np.hypot(*(d1 - d0))), 1e-9)
        steep = abs(nrm[0]) >= abs(nrm[1])
        side = []
        for s in (1.0, -1.0):
            ox, oy = s * 3.5 * nrm[0], s * 3.5 * nrm[1]
            if steep:
                side.append((float(ox), float(oy), "left" if ox > 0 else "right", "center"))
            else:
                side.append((float(ox), float(oy), "center", "bottom" if oy > 0 else "top"))
        side = tuple(side)
        mid = (float((p0[0] + p1[0]) / 2.0), float((p0[1] + p1[1]) / 2.0))
        if who == "B":  # a long line: also try spots a third and two thirds of the way along it
            seg_d = to_disp(p1) - to_disp(p0)
            extra = []
            for frac in (0.35, 0.65):
                shift = seg_d * (frac - 0.5) / px_per_pt
                for ox, oy, ha, va in side:
                    extra.append((float(ox + shift[0]), float(oy + shift[1]), ha, va))
            side = tuple(side) + tuple(extra)
        if who == "A":  # A's short line: the distance just past its black dot ("A -o 8 km"), else beside the line
            dirv = (d1 - d0) / max(float(np.hypot(*(d1 - d0))), 1e-9)
            half_len_pt = float(np.hypot(*(d1 - d0))) / 2.0 / px_per_pt
            beyond = (float(dirv[0] * (half_len_pt + 3.0)), float(dirv[1] * (half_len_pt + 3.0)),
                      "left" if dirv[0] >= 0 else "right", "center")
            side = (beyond,) + side
        # A is a monitored sensor: its distance must keep clear of the removed stations (it would read as theirs)
        rad_here = rad.copy()
        if who == "A":
            rad_here[obs_xy.shape[0]:obs_xy.shape[0] + targets.size] = 6.0
        taken = [tx.get_window_extent() for tx in placed.values()]
        placed[f"{who}_km"] = place_label(ax, f"{km} km", mid, (pts, rad_here), taken, False, FS_SMALL, offsets=side)
    logger.info("printed: A %d km (%.3f), B %d km (%.3f)", a_km, a["nearest_km"], b_km, b["nearest_km"])
    return placed

def series_limits(d: dict[str, np.ndarray]) -> tuple[float, float]:
    """Data range of (b): every reading at B and every interval end, 4% padding below and above."""
    vals = np.concatenate([
        d["b_reading"], d["b_pred"] - d["b_half_scp"], d["b_pred"] + d["b_half_scp"],
        d["b_pred"] - d["b_half_gapcal"], d["b_pred"] + d["b_half_gapcal"],
    ])
    vals = vals[np.isfinite(vals)]
    lo, hi = float(vals.min()), float(vals.max())
    pad = 0.04 * (hi - lo)
    return lo - pad, hi + pad


def panel_tops(d: dict[str, np.ndarray]) -> np.ndarray:
    """Highest drawn value per hour of (b): reading, Split CP upper end, GapCal upper end."""
    up = [np.where(d["b_valid"], d["b_reading"], -np.inf), d["b_pred"] + d["b_half_scp"],
          d["b_pred"] + d["b_half_gapcal"]]
    return np.max(np.vstack(up), axis=0)


def top_for_box(ax: Axes, bb: Bbox, tops: np.ndarray, lo: float, clear_pt: float = 2.5) -> float:
    """Smallest upper y limit that keeps every drawn value below a box anchored at fixed axes fractions.

    Returns:
        The required upper limit (lo if no value lies under the box).
    """
    ab = ax.bbox
    inv = ax.transData.inverted()
    x = np.arange(tops.size, dtype=float)
    x0, x1 = inv.transform([(bb.x0, ab.y0), (bb.x1, ab.y0)])[:, 0]
    under = (x >= x0 - 1.0) & (x <= x1 + 1.0)
    if not under.any():
        return lo
    frac = (bb.y0 - ab.y0 - clear_pt * ax.figure.dpi / 72.0) / ab.height
    vmax = float(np.max(tops[under]))
    need = lo + (vmax - lo) / frac
    logger.info("headline: hours %.1f to %.1f, lower edge at %.3f of the axes, highest value under it %.2f, needs top "
                ">= %.2f", x0, x1, frac, vmax, need)
    return need


def draw_series(ax: Axes, d: dict[str, np.ndarray], ylim: tuple[float, float]) -> dict[str, Any]:
    """Panel (b): readings, prediction, the split CP and GapCal intervals at B, the readings split CP misses."""
    x = np.arange(d["t_index"].size, dtype=float)
    pred, q = d["b_pred"], d["b_half_scp"]
    y, valid = d["b_reading"], d["b_valid"]
    h = d["b_half_gapcal"]
    ax.fill_between(x, pred - h, pred + h, facecolor=INDIGO, alpha=0.12, linewidth=0, zorder=1)
    for sgn in (-1.0, 1.0):
        ax.plot(x, pred + sgn * h, color=INDIGO, lw=0.6, zorder=2)
    ax.fill_between(x, pred - q, pred + q, facecolor=TEAL, alpha=0.45, linewidth=0, zorder=2.5)
    ax.plot(x, pred, color=DARK, lw=0.6, zorder=4)
    ax.scatter(x[valid], y[valid], s=1.8, color=READING_GREY, linewidths=0, zorder=5)
    missed = d["b_missed_scp"].astype(bool)
    ax.scatter(x[missed], y[missed], s=9, marker="x", color=ROSE, linewidths=0.75, zorder=6)
    ax.set_xlim(0.0, float(WEEK_H))
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MultipleLocator(Y_STEP))
    ax.set_xticks(np.arange(0, WEEK_H + 1, 24))
    ax.tick_params(axis="x", which="major", length=2.5, labelbottom=False)
    ax.tick_params(axis="y", labelsize=FS_SMALL, length=2.5, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return {"n_valid": int(valid.sum()), "n_missed_split_cp": int(missed.sum()),
            "n_missed_gapcal": int(d["b_missed_gapcal"].astype(bool).sum())}


def day_labels(ax: Axes, d: dict[str, np.ndarray]) -> list[str]:
    """Minor ticks at noon labelled with the date."""
    stamps = d["time_utc"]
    days = [dt.datetime.strptime(stamps[k][:10], "%Y-%m-%d") for k in range(0, stamps.size, 24)]
    labels = [f"{dd.strftime('%b')} {dd.day}" for dd in days]
    ax.set_xticks(np.arange(12, stamps.size, 24), labels=labels, minor=True)
    ax.tick_params(axis="x", which="minor", length=0, labelsize=FS_SMALL, pad=2.0)
    return labels


def headline(ax: Axes, cov_scp: int, cov_gap: int) -> AnchoredOffsetbox:
    """One-line headline of (b) with the method names in the colours of their intervals."""
    parts = [("Readings at B covered, Jul–Dec 2024: ", DARK), ("split CP", TEAL), (f" {cov_scp}%, ", DARK),
             ("GapCal", INDIGO), (f" {cov_gap}%", DARK)]
    areas = [TextArea(s, textprops={"color": c, "fontsize": FS}) for s, c in parts]
    for area, (_, c) in zip(areas, parts, strict=True):
        if c != DARK:
            area._text.set_fontweight("bold")
        area._text.set_gid("headline")
    box = AnchoredOffsetbox(loc="upper left", child=HPacker(children=areas, align="baseline", pad=0, sep=0),
                            bbox_to_anchor=(0.012, 0.985), bbox_transform=ax.transAxes, frameon=False, pad=0.0,
                            borderpad=0.0)
    box.set_zorder(9)
    ax.add_artist(box)
    return box


def draw_distances(ax: Axes, loo: np.ndarray, gap: np.ndarray, rec: dict[str, Any], a_km: float,
                   b_km: float) -> dict[str, Any]:
    """Panel (c): share of the single hidden sensors (teal) and of the gap locations (rose) per log-distance bin,
    the 0.9 quantile of the former (median over the 23 deployments) dashed, arrows on each side of it, A and B."""
    lo, hi = DIST_BINS[0], DIST_BINS[-1]
    sh_loo = 100.0 * np.histogram(np.clip(loo, lo, hi), bins=DIST_BINS)[0] / loo.size
    sh_gap = 100.0 * np.histogram(np.clip(gap, lo, hi), bins=DIST_BINS)[0] / gap.size
    for sh, col in ((sh_loo, TEAL), (sh_gap, ROSE)):
        ax.stairs(sh, DIST_BINS, fill=True, facecolor=col, alpha=0.35, linewidth=0, zorder=1)
        ax.stairs(sh, DIST_BINS, color=col, linewidth=0.8, zorder=2)
    q90 = float(rec["loo_q90_median_over_deploy_km"])
    ax.axvline(q90, color=DARK, lw=0.6, ls=(0, (2.5, 1.5)), zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    peak = float(max(sh_loo.max(), sh_gap.max()))
    ax.set_ylim(0.0, 1.62 * peak)
    for who, km, mk, col in (("A", a_km, "o", TEAL), ("B", b_km, "o", ROSE)):
        k = int(np.clip(np.searchsorted(DIST_BINS, km) - 1, 0, sh_loo.size - 1))
        yv = float((sh_loo if who == "A" else sh_gap)[k]) + 0.09 * peak
        ax.scatter([km], [yv], s=PIN_S, marker="o", facecolors=col, edgecolors=DARK, linewidths=0.8, zorder=6)
        ax.annotate(who, xy=(km, yv), xytext=(math.sqrt(PIN_S) / 2.0 + 1.5, 0.0), textcoords="offset points",
                    ha="left", va="center", fontsize=FS + 1.0, fontweight="bold", zorder=7, path_effects=HALO)
    left_share = float(np.mean(loo <= q90))
    kw = {"fontsize": FS_SMALL, "va": "top", "zorder": 8, "transform": ax.get_xaxis_transform()}
    ax.text(q90 / 1.08, 0.97, f"← {pct(left_share)}% of single hidden sensors", ha="right", color=TEAL,
            fontweight="bold", **kw)
    ax.text(q90 * 1.08, 0.97, "most gap locations →", ha="left", color=ROSE, fontweight="bold", **kw)
    ax.set_xticks([1.0, 10.0, 100.0], labels=["1", "10", "100"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.tick_params(axis="x", which="both", labelsize=FS_SMALL, length=2.5, pad=1.5)
    ax.tick_params(axis="x", which="minor", length=1.5)
    ax.yaxis.set_major_locator(MultipleLocator(10.0))
    ax.tick_params(axis="y", labelsize=FS_SMALL, length=2.5, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    logger.info("printed: (c) %d%% of the single hidden sensors (pooled, %.6f) at or below the dashed line %.3f km",
                pct(left_share), left_share, q90)
    return {"q90_km": q90, "peak_share": peak, "left_share": left_share,
            "gap_beyond_line": float(np.mean(gap > q90)), "share_sparse_pooled": float(rec["share_sparse_pooled"])}


def _undrawn_tick_labels(fig: Figure) -> set[int]:
    """ids of tick labels that are not drawn: hidden label sides and ticks outside the view interval."""
    out: set[int] = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                inside = lo - 1e-9 <= tick.get_loc() <= hi + 1e-9
                for lab in (tick.label1, tick.label2):
                    if not (inside and lab.get_visible()):
                        out.add(id(lab))
    return out


def verify_layout(fig: Figure) -> int:
    """Log texts that leave the figure or overlap one another (after a full draw); return the number of problems.
    Pieces of the same headline (gid 'headline') may touch each other."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    skip = _undrawn_tick_labels(fig)
    boxes = [(t, t.get_window_extent(r)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip() and t.get_figure() is not None and id(t) not in skip]
    bad = 0
    for t, bb in boxes:
        if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
            logger.warning("text outside the figure: %r", t.get_text())
            bad += 1
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ti, tj = boxes[i][0], boxes[j][0]
            if ti.get_gid() == "headline" and tj.get_gid() == "headline":
                continue
            if boxes[i][1].overlaps(boxes[j][1]):
                logger.warning("texts overlap: %r / %r", ti.get_text(), tj.get_text())
                bad += 1
    logger.info("layout check: %d texts, %d problems", len(boxes), bad)
    return bad


def centred_ylabel(fig: Figure, text: str, bottom: float, height: float, total_h: float) -> None:
    """A rotated y label at the left edge, centred (measured after drawing) on the axes span."""
    y_mid = (bottom + height / 2.0) / total_h
    lab = fig.text(0.02 / WIDTH_IN, y_mid, text, rotation=90, ha="left", va="center", fontsize=FS)
    fig.canvas.draw()
    bb = lab.get_window_extent()
    lab.set_y(y_mid + (y_mid - (bb.y0 + bb.y1) / 2.0 / fig.bbox.height))


def main() -> int:
    """Build Fig. 1 and write SVG, PDF, PNG and the log."""
    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(),
                                       logging.FileHandler(OUT_STEM.with_suffix(".log"), mode="w")]
    for name in (__name__, "figstyle"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        for hnd in handlers:
            hnd.setFormatter(fmt)
            lg.addHandler(hnd)
    figstyle.apply()
    d, info = read_data()
    a, b, wk = info["A"], info["B"], info["week"]
    logger.info("country %s, deployment %d; A = %s (%s), B = %s (%s)", info["country_code"], info["deploy"],
                a["eoi"], a["name"], b["eoi"], b["name"])
    logger.info("week %s to %s (UTC)", wk["start_utc"], wk["end_utc"])

    # vertical layout in inches, from the bottom: (c), date labels, (b), legend row, map (a)
    bottom_c, h_c = BOTTOM_C_IN, H_DIST_IN
    bottom_b, h_b = bottom_c + h_c + GAP_BC_IN, H_SERIES_IN
    legend_y = bottom_b + h_b + 0.15  # centre of the two-row legend of (b)
    map_bottom = legend_y + 0.165
    H = map_bottom + MAP_IN + 0.03
    W = WIDTH_IN
    fig = plt.figure(figsize=(W, H))

    def box(left: float, bottom: float, w: float, h: float) -> tuple[float, float, float, float]:
        return (left / W, bottom / H, w / W, h / H)

    logger.info("layout (in): figure %.2f x %.2f; map %.2f at bottom %.2f; (b) %.2f high at %.2f; (c) %.2f high at %.2f",
                W, H, MAP_IN, map_bottom, h_b, bottom_b, h_c, bottom_c)

    # (a)
    map_left = LEFT_IN  # the map's left edge lines up with the axes of (b) and (c)
    ax_map = fig.add_axes(box(map_left, map_bottom, MAP_IN, MAP_IN))
    placed = draw_map(ax_map, info)
    fig.text(0.01 / W, (map_bottom + MAP_IN) / H, "(a)", ha="left", va="top", fontsize=FS)
    country = COUNTRY_NAMES.get(info["country_code"], info["country_code"])
    handles_map = [
        Line2D([], [], ls="none", marker="o", ms=2.6, color=SENSOR_GREY, mec="none", label="monitored sensor"),
        Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec=ROSE, mew=0.75, label="station removed"),
        Patch(facecolor=SAND, alpha=0.55, edgecolor="none", label=f"{country}: all its stations\nremoved to make a gap"),
        Line2D([], [], ls="none", marker="o", ms=5.6, mfc=TEAL, mec=DARK, mew=0.8, label="A: hidden for calibration"),
        Line2D([], [], ls="none", marker="o", ms=5.6, mfc=ROSE, mec=DARK, mew=0.8, label="B: a removed station"),
        Line2D([], [], color=DARK, lw=0.75, label="to the nearest\nmonitored sensor"),
    ]
    x_right = (W - RIGHT_PAD_IN) / W  # the legend's right edge lines up with the right edge of (b) and (c)
    leg_a = fig.legend(handles=handles_map, loc="center right", bbox_to_anchor=(x_right, (map_bottom + MAP_IN / 2.0) / H),
                       frameon=False, fontsize=FS, handlelength=1.2, handletextpad=0.45, labelspacing=0.40,
                       borderaxespad=0.0, borderpad=0.0)

    # (b)
    ylim = series_limits(d)
    ylim = (0.0, ylim[1])
    ts_w = W - LEFT_IN - RIGHT_PAD_IN
    ax_b = fig.add_axes(box(LEFT_IN, bottom_b, ts_w, h_b))
    nb_ = draw_series(ax_b, d, ylim)
    labels = day_labels(ax_b, d)
    cov_b_scp = pct(info["coverage_frozen"]["b_split_cp"])
    cov_b_gap = pct(info["coverage_frozen"]["b_gapcal"])
    logger.info("printed: B split CP covered %d%% (frozen %.6f), GapCal covered %d%% (frozen %.6f)", cov_b_scp,
                info["coverage_frozen"]["b_split_cp"], cov_b_gap, info["coverage_frozen"]["b_gapcal"])
    logger.info("week at B (recomputed, not printed): %d valid hours, split CP covered %.4f (%d missed), GapCal "
                "covered %.4f (%d missed)", wk["b_valid_hours"], wk["b_split_cp_cov"], wk["b_missed_split_cp"],
                wk["b_gapcal_cov"], wk["b_missed_gapcal"])
    hl = headline(ax_b, cov_b_scp, cov_b_gap)
    fig.canvas.draw()
    top = max(ylim[1], top_for_box(ax_b, hl.get_window_extent(fig.canvas.get_renderer()), panel_tops(d), ylim[0]))
    ylim = (ylim[0], top)
    ax_b.set_ylim(*ylim)
    fig.text(0.01 / W, (bottom_b + h_b + 0.02) / H, "(b)", ha="left", va="bottom", fontsize=FS)
    centred_ylabel(fig, "PM$_{2.5}$ (µg/m³)", bottom_b, h_b, H)
    logger.info("panel (b): %s; y range %.2f to %.2f (data %.2f to %.2f); day labels %s", nb_, *ylim,
                *series_limits(d), labels)
    # two rows, every element of (b) named: row 1 the two intervals and the prediction, row 2 the readings
    # (matplotlib fills a multi-column legend column by column, hence the order)
    scp_patch = Patch(facecolor=TEAL, alpha=0.45, edgecolor="none", label="split CP interval")
    gap_patch = Patch(facecolor=(*plt.matplotlib.colors.to_rgb(INDIGO), 0.12), edgecolor=INDIGO, linewidth=0.6,
                      label="GapCal interval")
    handles_b = [
        scp_patch,
        Line2D([], [], ls="none", marker="o", ms=2.4, color=READING_GREY, mec="none", label="reading at B"),
        gap_patch,
        Line2D([], [], ls="none", marker="x", ms=3.6, mew=0.8, color=ROSE, label="missed by split CP"),
        Line2D([], [], color=DARK, lw=0.8, label="prediction"),
    ]
    leg = fig.legend(handles=handles_b, loc="center", bbox_to_anchor=((LEFT_IN + ts_w / 2.0) / W, legend_y / H),
                     ncol=3, frameon=False, fontsize=FS_SMALL, handlelength=1.3, handleheight=0.8,
                     handletextpad=0.4, columnspacing=1.2, labelspacing=0.3, borderaxespad=0.0, borderpad=0.0)

    # (c)
    loo, gap, rec = read_distances()
    ax_c = fig.add_axes(box(LEFT_IN, bottom_c, ts_w, h_c))
    drawn_c = draw_distances(ax_c, loo, gap, rec, float(a["nearest_km"]), float(b["nearest_km"]))
    ax_c.set_xlabel("distance to the nearest monitored sensor (km)", fontsize=FS, labelpad=1.0)
    fig.text(0.01 / W, (bottom_c + h_c + 0.02) / H, "(c)", ha="left", va="bottom", fontsize=FS)
    centred_ylabel(fig, "share (%)", bottom_c, h_c, H)
    logger.info("panel (c): %s; medians: single hidden sensors %.3f km, gap locations %.3f km (pooled)", drawn_c,
                float(np.median(loo)), float(np.median(gap)))

    problems = verify_layout(fig)
    lb = leg.get_window_extent()
    for name, other in (("figure", None), ("map", ax_map), ("(b)", ax_b), ("(c)", ax_c)):
        if other is None:
            ok = lb.x0 >= fig.bbox.x0 + 1 and lb.x1 <= fig.bbox.x1 - 1
        else:
            ok = not lb.overlaps(other.get_window_extent())
        if not ok:
            logger.warning("legend row: conflicts with %s", name)
            problems += 1
    svg, pdf, png = (OUT_STEM.with_suffix(s) for s in (".svg", ".pdf", ".png"))
    fig.savefig(svg)
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    logger.info("wrote %s, %s, %s (%.2f x %.2f in); placed %s", svg, pdf, png, W, H, sorted(placed))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
