"""Fig. 2 of the GapCal paper: overview of GapCal (deployment, four steps, and the band with diagnosis and accounting).

Pure schematic: no experimental data is read. The map is seven hand-placed regions (fixed vertices; the border wiggles
and the sensor positions come from fixed seeds), and the residual series, readings, histogram and interval are
illustrative curves from ``SEED``. Everything is drawn in one axes whose data units are inches, so sizes read
directly.

Row: five modules from left to right (Deployment; (1) pseudo-deployments of the gap's family; (2) learned scale; (3)
calibration; (4) interval in the gap), each with a bold title, a circled step number and its section; every section
number follows its own title, and (3) and (4) share Sec. V-D, written once at (3). Module (1) shows the core move: in
each thumbnail one whole region with sensors is hatched and its sensors turn hollow, while the gap stays sand. Module 0
and the thumbnails use the same region polygons. Every drawn element is named in words, with its symbol after it, and
each step ends with one line saying what it produces (scores s, scale sigma, multiplier q-hat, the interval); step (3)
says "conformal 90% quantile", because with the finite-sample correction the multiplier is not the plain 90% quantile
(for GapCal-RW with 22 other countries it is the 94.1% quantile of the finite scores).

Band below the row, drawn rather than written: the diagnosis (Sec. IV, "Why calibration fails in the gap") on the
left, a small chart of the coverage of split CP falling below the target level as the density deficit grows while
GapCal stays at it, with the markers of the legend (teal dots: single hidden sensors of split CP; rose diamonds:
locations in the gap; hollow indigo circles: sensors of the hidden regions of GapCal); the coverage accounting (Sec. VI)
on the right, two bars, GapCal reaching the dashed target level and split CP stopping short of it by its easiness gap.
The axes keep their arrowheads, the density deficit is a bracket, and two dashed feeds join the row and the band: the
diagnosis is about the deployment, the accounting about the pseudo-deployments.

Colours (palette only): the five modules and the two band boxes share one light grey face (the band keeps a dashed
edge: analysis, not a step); monitored sensors are grey as in Fig. 1; indigo is GapCal only, rose the gap's locations
only, sand the gap, teal split CP and its single hidden sensors; text, arrows and the error trace are dark grey.

The figure scripts need matplotlib, which is not part of the lock file; the script is run in an offline throw-away uv
environment. Run:
    uv run --offline --no-project --python 3.12 --with matplotlib \
        python -I paper/figures/fig2_framework.py
"""

from __future__ import annotations

import itertools
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle

logger = logging.getLogger(__name__)

SEED = 20261118
# savefig(bbox_inches='tight', pad_inches=0.02) keeps the whole axes, so the PDF is (W + 0.04) x (H + 0.04):
# 7.16 x 2.75 in, placed at 100% scale by \includegraphics[width=\textwidth].
W, H = figstyle.COL2 - 0.04, 2.71
OUT = Path(__file__).resolve().parent / "out" / "fig2_framework"

INDIGO, TEAL, SAND, ROSE = (figstyle.PALETTE[k] for k in ("indigo", "teal", "sand", "rose"))
GREY, INK, ARROW = figstyle.GREY, "#222222", "#444444"
ERR = "#555555"  # the error trace of step (1): dark grey, so that rose means the gap only
TITLE_PT, BODY_PT, SMALL_PT = 8.0, 7.5, 7.0


def tint(color: str, f: float) -> str:
    """Mix ``color`` with white; ``f`` = 1 keeps the colour, ``f`` = 0 gives white."""
    return to_hex(f * np.array(to_rgb(color)) + (1.0 - f))


# Module faces and edges: one light grey for all panels, row and band alike (v4.23g), so that colour is left to what
# it means: indigo GapCal, teal split CP, rose and sand the gap, grey the monitored sensors (as in Fig. 1).
FACES = ("#F4F4F4",) * 5
EDGES = ("#A6A6A6",) * 5
BAND_FACE = "#F4F4F4"
SENSOR = "#6F6F6F"  # monitored sensors, the grey of Fig. 1
FRAME = "#A6A6A6"  # edges of the small boxes inside step (2)
GAP_FILL = tint(SAND, 0.70)
HIDDEN_FILL, HATCH = tint(INDIGO, 0.10), tint(INDIGO, 0.60)
BORDER, BORDER_LW = "#9A9A9A", 0.4

# Geometry (inches). Widths: module (1) widest, 0 narrowest. Every title line (badge, bold title, section) ends at
# least SEC_CLEAR before the next module's badge (6 pt and more), and the last one inside the figure; the widths
# are the smallest that allow this, module 0 takes what is left.
WIDTHS = (0.841, 2.441, 1.181, 1.073, 1.044)
GAP, LEFT = 0.13, 0.010
SEC_SEP, SEC_CLEAR = 0.035, 0.09  # title -> section; section end -> next module (badge edge is 0.004 further)
LEG_Y = 0.065
BAND_Y0, BAND_H = 0.15, 0.62
ROW_Y0, ROW_H = 1.04, 1.49
ROUTE_Y = 0.94
TITLE_BASE = 0.065  # title baseline above the module top
BADGE_R = 0.056
TITLES = ("Deployment", "Hide other regions, one at a time", "Learned scale", "Calibration",
          "Interval in the gap")
SECTIONS = (None, "Sec. V-B", "Sec. V-C", "Sec. V-D", None)  # (3) and (4) share Sec. V-D; written once

# ---------------------------------------------------------------------------------------------------------------------
# Illustrative map: seven regions on the unit square (not real borders). The regions are the Voronoi cells of seven
# fixed seeds inside an irregular outline, bent by one smooth displacement field so that the borders curve and two
# neighbouring regions still share the same border. Region M3 is the gap: it holds no monitored sensor. The same
# polygons are drawn in module 0 and, smaller, in the three thumbnails of module (1).
OUTLINE = np.array([
    (0.07, 0.09), (0.30, 0.03), (0.55, 0.07), (0.80, 0.02), (0.97, 0.14), (0.93, 0.36), (0.99, 0.56),
    (0.94, 0.79), (0.80, 0.97), (0.56, 0.92), (0.31, 0.98), (0.09, 0.91), (0.03, 0.70), (0.07, 0.47), (0.01, 0.27),
])
SEEDS: dict[str, tuple[float, float]] = {
    "T1": (0.19, 0.80), "T2": (0.56, 0.83), "M1": (0.12, 0.52), "M2": (0.41, 0.55), "M3": (0.80, 0.56),
    "B1": (0.24, 0.20), "B2": (0.64, 0.19),
}
GAP_REGION = "M3"
SENSORS_PER_REGION = {"T1": 4, "T2": 4, "M1": 3, "M2": 4, "B1": 5, "B2": 4}
HIDDEN = ("B1", "T2", "M2")  # region hidden in the thumbnails k = 1, k = 2, k = K
TARGETS = np.array([[0.71, 0.49], [0.89, 0.50], [0.81, 0.42]])
GAP_LABEL_XY = (0.81, 0.665)
BORDER_PAD, MIN_SPACING = 0.045, 0.10


@dataclass(frozen=True)
class Box:
    """A rectangle in figure inches."""

    x0: float
    y0: float
    w: float
    h: float

    @property
    def x1(self) -> float:
        return self.x0 + self.w

    @property
    def y1(self) -> float:
        return self.y0 + self.h

    @property
    def xc(self) -> float:
        return self.x0 + self.w / 2

    @property
    def yc(self) -> float:
        return self.y0 + self.h / 2


def _clip(poly: np.ndarray, normal: np.ndarray, c: float) -> np.ndarray:
    """Clip a polygon to the half-plane ``normal . p <= c`` (Sutherland-Hodgman, one edge)."""
    out: list[np.ndarray] = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        fp, fq = normal @ p - c, normal @ q - c
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            out.append(p + (q - p) * fp / (fp - fq))
    return np.array(out)


def _densify(poly: np.ndarray, step: float = 0.008) -> np.ndarray:
    """Insert points along every edge so that the displacement field bends it smoothly."""
    pts: list[np.ndarray] = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.ceil(np.hypot(*(q - p)) / step)))
        pts.extend(p + (q - p) * t for t in np.arange(n) / n)
    return np.array(pts)


def _bend(p: np.ndarray) -> np.ndarray:
    """Smooth displacement field (unit-map units): curves the straight Voronoi borders."""
    x, y = p[:, 0], p[:, 1]
    dx = 0.022 * np.sin(7.0 * x + 3.1 * y + 0.4) + 0.010 * np.sin(17.0 * y - 5.0 * x + 1.3) \
        + 0.004 * np.sin(41.0 * y + 13.0 * x)
    dy = 0.022 * np.cos(6.0 * y - 4.2 * x + 1.7) + 0.010 * np.cos(15.0 * x + 6.0 * y + 0.2) \
        + 0.004 * np.cos(37.0 * x - 11.0 * y)
    return np.c_[x + dx, y + dy]


def region_polygons() -> dict[str, np.ndarray]:
    """Closed outlines (n x 2, unit-map coordinates) of the seven regions."""
    out: dict[str, np.ndarray] = {}
    for key, si in SEEDS.items():
        cell = OUTLINE.astype(float)
        for other, sj in SEEDS.items():
            if other != key:
                a, b = np.array(si), np.array(sj)
                cell = _clip(cell, 2 * (b - a), float(b @ b - a @ a))
        out[key] = _bend(_densify(cell))
    return out


def _border_distance(p: np.ndarray, poly: np.ndarray) -> float:
    """Distance from point ``p`` to the outline ``poly``."""
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(((p - a) * ab).sum(axis=1) / (ab * ab).sum(axis=1), 0.0, 1.0)
    d = a + t[:, None] * ab - p
    return float(np.sqrt((d * d).sum(axis=1)).min())


def place_sensors(polys: dict[str, np.ndarray], seed: int = SEED) -> dict[str, np.ndarray]:
    """Monitored sensors per region (none in the gap), kept off the borders and apart from each other.

    Raises:
        RuntimeError: when a region cannot hold its sensors with the given spacing.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    placed: list[np.ndarray] = []
    for key, n in SENSORS_PER_REGION.items():
        poly = polys[key]
        path, lo, hi = MplPath(poly), poly.min(axis=0), poly.max(axis=0)
        pts: list[np.ndarray] = []
        for _ in range(50_000):
            if len(pts) == n:
                break
            p = rng.uniform(lo, hi)
            if not path.contains_point(p) or _border_distance(p, poly) < BORDER_PAD:
                continue
            if any(np.hypot(*(p - q)) < MIN_SPACING for q in placed + pts):
                continue
            pts.append(p)
        else:
            raise RuntimeError(f"region {key}: placed {len(pts)} of {n} sensors")
        out[key] = np.array(pts)
        placed += pts
    return out


# ---------------------------------------------------------------------------------------------------------------------
class Fig:
    """Holds the axes and records every text with the box it must stay inside."""

    def __init__(self) -> None:
        figstyle.apply()
        self.fig = plt.figure(figsize=(W, H))
        self.ax: Axes = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.set_axis_off()
        self.checks: list[tuple[Text, Box | None]] = []

    def text(self, x: float, y: float, s: str, box: Box | None, size: float = BODY_PT, **kw: object) -> Text:
        """Add a text and record the box it must stay inside (``None``: not checked against a box)."""
        t = self.ax.text(x, y, s, fontsize=size, color=kw.pop("color", INK), **kw)  # type: ignore[arg-type]
        self.checks.append((t, box))
        return t

    def extent(self, t: Text) -> Box:
        """The drawn extent of a text in figure inches."""
        (x0, y0), (x1, y1) = self.ax.transData.inverted().transform(
            t.get_window_extent(self.fig.canvas.get_renderer()))
        return Box(x0, y0, x1 - x0, y1 - y0)

    def panel(self, b: Box, face: str, edge: str, dashed: bool = False, lw: float = 0.6, radius: float = 0.05,
              zorder: float = 1) -> None:
        """Rounded box."""
        self.ax.add_patch(FancyBboxPatch(
            (b.x0, b.y0), b.w, b.h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=face, ec=edge, lw=lw,
            ls=(0, (3, 2)) if dashed else "-", zorder=zorder))

    def badge(self, x: float, y: float, k: int) -> None:
        """Circled step number centred at (x, y)."""
        self.ax.add_patch(Circle((x, y), BADGE_R, fc="#333333", ec="none", zorder=5))
        self.text(x, y - 0.004, str(k), None, size=7.0, color="white", ha="center", va="center", fontweight="bold",
                  zorder=6)

    def arrow(self, a: tuple[float, float], b: tuple[float, float], dashed: bool = False, scale: float = 6.5,
              **kw: object) -> None:
        """Dark grey arrow from ``a`` to ``b``."""
        self.ax.add_patch(FancyArrowPatch(
            a, b, arrowstyle="-|>", mutation_scale=scale, lw=0.6 if dashed else 0.7, color=ARROW,
            ls=(0, (2.5, 1.6)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=4, **kw))  # type: ignore[arg-type]

    def verify(self) -> int:
        """Log texts that leave their box or overlap one another; return the number of problems."""
        self.fig.canvas.draw()
        ext = [(t, self.extent(t)) for t, _ in self.checks]
        bad = 0
        for (t, box), (_, e) in zip(self.checks, ext):
            if box is None:
                continue
            if e.x0 < box.x0 - 1e-3 or e.x1 > box.x1 + 1e-3 or e.y0 < box.y0 - 1e-3 or e.y1 > box.y1 + 1e-3:
                logger.warning("text out of box: %r extent %s box %s", t.get_text(), e, box)
                bad += 1
        for (ti, ei), (tj, ej) in itertools.combinations(ext, 2):
            if ei.x0 < ej.x1 and ej.x0 < ei.x1 and ei.y0 < ej.y1 and ej.y0 < ei.y1:
                if "white" in (ti.get_color(), tj.get_color()):
                    continue
                logger.warning("texts overlap: %r / %r", ti.get_text(), tj.get_text())
                bad += 1
        xs = [v for _, e in ext for v in (e.x0, e.x1)]
        logger.info("text x-range %.3f..%.3f in (left margin %.3f, right margin %.3f)", min(xs), max(xs), min(xs),
                    W - max(xs))
        return bad


def hatch(ax: Axes, patch: Polygon, xy: np.ndarray, spacing: float, lw: float) -> None:
    """Fill the polygon ``patch`` (vertices ``xy`` in inches) with 45-degree lines clipped to it."""
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    h = y1 - y0
    segs = [((c, y0), (c + h, y1)) for c in np.arange(x0 - h, x1 + spacing, spacing)]
    lines = LineCollection(segs, colors=HATCH, linewidths=lw, zorder=2.4, capstyle="butt")
    lines.set_clip_path(patch)
    ax.add_collection(lines)


def draw_map(f: Fig, area: Box, polys: dict[str, np.ndarray], sensors: dict[str, np.ndarray], hidden: str | None,
             ms: float, spacing: float, targets: bool) -> None:
    """Draw the map into the square ``area``: regions, the sand gap, sensors; ``hidden`` is hatched, hollow sensors."""

    def to(p: np.ndarray) -> np.ndarray:
        return np.c_[area.x0 + p[:, 0] * area.w, area.y0 + p[:, 1] * area.h]

    ax = f.ax
    for key, poly in polys.items():
        ax.add_patch(Polygon(to(poly), closed=True, fc=GAP_FILL if key == GAP_REGION else "white", ec=BORDER,
                             lw=BORDER_LW, joinstyle="round", zorder=2))
    if hidden is not None:
        xy = to(polys[hidden])
        patch = Polygon(xy, closed=True, fc=HIDDEN_FILL, ec="none", zorder=2.3)
        ax.add_patch(patch)
        hatch(ax, patch, xy, spacing, lw=0.45)
        ax.add_patch(Polygon(xy, closed=True, fc="none", ec=HATCH, lw=0.7, joinstyle="round", zorder=2.5))
    for key, pts in sensors.items():
        p = to(pts)
        if key == hidden:
            ax.scatter(p[:, 0], p[:, 1], s=ms * 1.25, marker="o", fc="white", ec=INDIGO, lw=0.6, zorder=3)
        else:
            ax.scatter(p[:, 0], p[:, 1], s=ms, marker="o", fc=SENSOR, ec="none", zorder=3)
    if targets:
        t = to(TARGETS)
        ax.scatter(t[:, 0], t[:, 1], s=ms * 1.7, marker="D", fc="white", ec=ROSE, lw=0.8, zorder=3)


def module_deployment(f: Fig, b: Box, polys: dict[str, np.ndarray], sensors: dict[str, np.ndarray]) -> None:
    """Module 0: the deployment map with the gap and its locations."""
    # the module is narrow, so the map is drawn slightly taller than wide (same polygons as the thumbnails)
    aw, ah = b.w - 0.07, 0.93
    area = Box(b.xc - aw / 2, b.y1 - 0.06 - ah, aw, ah)
    draw_map(f, area, polys, sensors, None, ms=9.0, spacing=0.05, targets=True)
    gx, gy = GAP_LABEL_XY
    f.text(area.x0 + gx * aw, area.y0 + gy * ah, "gap $T$", b, size=SMALL_PT, ha="center", va="center")
    f.text(b.xc, b.y0 + 0.07, "monitored\nsensors $O$", b, size=SMALL_PT, ha="center", va="bottom", color=GREY,
           linespacing=1.1)


def module_pseudo(f: Fig, b: Box, polys: dict[str, np.ndarray], sensors: dict[str, np.ndarray]) -> None:
    """Module (1): three thumbnails, each with one whole region hidden; the scores of the hidden sensors."""
    side, step = 0.64, 0.07
    dots = 0.20  # room for the dots between k = 2 and k = K
    x_first = b.xc - (3 * side + step + dots) / 2
    xs = [x_first, x_first + side + step]
    xs.append(xs[1] + side + dots)
    top = b.y1 - 0.165
    for x, key, label in zip(xs, HIDDEN, ("$k=1$", "$k=2$", "$k=K$")):
        draw_map(f, Box(x, top - side, side, side), polys, sensors, key, ms=5.0, spacing=0.040, targets=False)
        f.text(x + side / 2, b.y1 - 0.045, label, b, size=SMALL_PT, ha="center", va="top")
    f.text((xs[1] + side + xs[2]) / 2, top - side / 2, r"$\cdots$", b, size=BODY_PT, ha="center", va="center")
    f.text(b.xc, top - side - 0.045, "pseudo-deployments of the gap:\npredict the hidden sensors from the rest", b,
           size=SMALL_PT, ha="center", va="top", linespacing=1.15)
    # output of the step: the errors of one hidden sensor over time (dark grey) and, beside them, what they are
    rng = np.random.default_rng(SEED + 2)
    sw, sh, fx = 0.60, 0.15, 0.10
    ry = b.y0 + 0.075
    t1 = f.text(0.0, 0.0, "errors at the hidden sensors (scores $s$)", b, size=SMALL_PT, ha="left", va="bottom")
    t2 = f.text(0.0, 0.0, "from any predictor $f$", b, size=SMALL_PT, ha="left", va="top", color=GREY)
    tw = max(f.extent(t1).w, f.extent(t2).w)
    x0 = b.xc - (sw + fx + tw) / 2
    t1.set_position((x0 + sw + fx, ry + sh / 2 + 0.012))
    t2.set_position((x0 + sw + fx, ry + sh / 2 - 0.012))
    tt = np.linspace(0.0, 1.0, 70)
    r = np.abs(0.45 + 0.30 * np.sin(2 * np.pi * 2.2 * tt + 0.7) + 0.35 * rng.normal(0.0, 1.0, tt.size))
    r = np.minimum(r / r.max(), 1.0)
    f.ax.plot([x0, x0 + sw], [ry, ry], color="#AAAAAA", lw=0.5, zorder=2)
    f.ax.plot(x0 + tt * sw, ry + 0.01 + r * sh, color=ERR, lw=0.75, zorder=3)


def module_scale(f: Fig, b: Box) -> None:
    """Module (2): readings of the nearest sensors -> four features -> boosted quantile regression -> the scale."""
    ax = f.ax
    rng = np.random.default_rng(SEED + 3)
    # Vertical layout, top to bottom: pad, tags (series and their label beside them), gap, regression box, gap,
    # output curve, and under it the line saying what the step produces; the two gaps are equal.
    tw, th, tg = 0.37, 0.10, 0.018
    reg_h, curve_h, pad = 0.25, 0.165, 0.06
    tags_h = 4 * th + 3 * tg
    # three small reading series and their label, in the column left of the tags
    sx0, sw = b.x0 + 0.10, 0.36
    tt = np.linspace(0.0, 1.0, 60)
    ys = (b.y1 - 0.10, b.y1 - 0.175, b.y1 - 0.25)
    for i, yc in enumerate(ys):
        y = np.sin(2 * np.pi * (1.1 + 0.3 * i) * tt + i) + 0.35 * np.cumsum(rng.normal(0, 0.25, tt.size))
        y = (y - y.min()) / (y.max() - y.min()) - 0.5
        ax.plot(sx0 + tt * sw, yc + 0.06 * y, color="#9A9A9A", lw=0.6, zorder=3)
    # four feature tags with a bracket
    tx = b.x1 - 0.05 - tw
    tags_top = b.y1 - pad
    for i, name in enumerate(("level", "spread", "change", "distance")):
        tag = Box(tx, tags_top - (i + 1) * th - i * tg, tw, th)
        f.panel(tag, face="white", edge=FRAME, lw=0.5, radius=0.03, zorder=2)
        f.text(tag.xc, tag.yc, name, tag, size=SMALL_PT, ha="center", va="center")
    tags_bot = tags_top - tags_h
    bx = tx - 0.05
    ax.plot([bx + 0.025, bx, bx, bx + 0.025], [tags_top, tags_top, tags_bot, tags_bot], color=GREY, lw=0.5,
            zorder=3)
    label_col = Box(b.x0, tags_bot, bx - 0.02 - b.x0, tags_top - tags_bot)
    f.text((b.x0 + 0.03 + bx - 0.03) / 2, ys[-1] - 0.055, "readings of the\nnearest sensors", label_col,
           size=SMALL_PT, ha="center", va="top", linespacing=1.1, color=GREY)
    f.arrow((sx0 + sw + 0.04, ys[1]), (bx - 0.015, ys[1]), scale=5.5)
    # output line at the bottom, then the curve above it, then the regression box between tags and curve
    out = f.text(b.xc, b.y0 + 0.055, "likely size of the error\nat each place and time\n(scale $\\sigma$)", b,
                 size=SMALL_PT, ha="center", va="bottom", linespacing=1.12)
    cy = f.extent(out).y1 + 0.05
    gap = (tags_bot - (cy + curve_h) - reg_h) / 2
    reg = Box(b.x0 + 0.10, tags_bot - gap - reg_h, b.w - 0.20, reg_h)
    f.panel(reg, face="white", edge=FRAME, lw=0.5, radius=0.04, zorder=2)
    f.text(reg.xc, reg.yc, "boosted quantile\nregression of $s$", reg, size=SMALL_PT, ha="center", va="center",
           linespacing=1.1)
    f.arrow((tx + tw / 2, tags_bot - 0.012), (tx + tw / 2, reg.y1 + 0.012), scale=5.0)
    # the learned scale: it moves with time
    cw = 0.50
    cx0 = b.xc - cw / 2
    hcurve = 0.45 + 0.28 * np.sin(2 * np.pi * 1.6 * tt + 0.9) + 0.14 * np.sin(2 * np.pi * 3.7 * tt)
    ax.plot([cx0, cx0 + cw], [cy, cy], color="#AAAAAA", lw=0.5, zorder=2)
    ax.plot(cx0 + tt * cw, cy + 0.015 + hcurve * 0.15, color=INDIGO, lw=0.9, zorder=3)
    f.arrow((b.xc, reg.y0 - 0.012), (b.xc, cy + curve_h + 0.012), scale=5.0)
    logger.info("module (2): equal gaps %.3f in (tags -> regression -> curve)", gap)


def module_calibration(f: Fig, b: Box) -> None:
    """Module (3): histogram of the scaled scores with one quantile, and how the sensors are weighted."""
    ax = f.ax
    edges = np.linspace(0, 2.6, 14)
    dens = np.exp(-((edges[:-1] + edges[1:]) / 2) ** 2 / 2)
    q = 1.645  # 90% quantile of the half-normal: illustrative only
    hx0, hw, hy0, hh = b.x0 + 0.08, b.w - 0.16, b.y0 + 0.80, 0.50
    sx = hw / edges[-1]
    for lo, hi, d in zip(edges[:-1], edges[1:], dens):
        inside = hi <= q + 1e-9
        ax.add_patch(Rectangle((hx0 + lo * sx, hy0), (hi - lo) * sx * 0.9, d * hh * 0.85,
                               fc=tint(INDIGO, 0.75) if inside else tint(INDIGO, 0.30), ec="none", zorder=2))
    ax.plot([hx0, hx0 + hw], [hy0, hy0], color=GREY, lw=0.5, zorder=3)
    ax.plot([hx0 + q * sx] * 2, [hy0, hy0 + hh * 0.98], color=INK, lw=0.9, zorder=3)
    f.text(hx0 + q * sx + 0.03, hy0 + hh * 0.98, r"$\hat{q}$", b, size=BODY_PT, ha="left", va="top")
    f.text(hx0 + hw, hy0 - 0.025, r"scaled scores $s/\sigma$", b, size=SMALL_PT, ha="right", va="top", color=GREY)
    f.text(b.xc, b.y0 + 0.055, "conformal 90% quantile\nof $s/\\sigma$ (multiplier $\\hat{q}$);\nsensors weighted equally\n"
           "(GapCal-RW: regions)", b, size=SMALL_PT, ha="center", va="bottom", linespacing=1.12)


def module_interval(f: Fig, b: Box) -> None:
    """Module (4): prediction with the interval of time-varying width at a location in the gap."""
    ax = f.ax
    tt = np.linspace(0.0, 1.0, 200)
    pred = 0.50 + 0.15 * np.sin(2 * np.pi * 1.3 * tt + 0.4) + 0.06 * np.sin(2 * np.pi * 3.1 * tt)
    half = 0.06 + 0.13 * tt + 0.035 * np.sin(2 * np.pi * 2.2 * tt + 1.0) ** 2
    px0, pw, py0, ph = b.x0 + 0.08, b.w - 0.16, b.y0 + 0.44, 0.68
    x = px0 + tt * pw
    lo, hi = py0 + (pred - half) * ph, py0 + (pred + half) * ph
    ax.fill_between(x, lo, hi, color=tint(INDIGO, 0.30), lw=0, zorder=2)
    for edge in (lo, hi):
        ax.plot(x, edge, color=INDIGO, lw=0.5, zorder=3)
    ax.plot(x, py0 + pred * ph, color=INK, lw=0.8, zorder=3)
    ax.plot([px0, px0 + pw], [py0 - 0.02, py0 - 0.02], color="#AAAAAA", lw=0.5, zorder=2)
    f.text(px0 + pw, py0 - 0.04, "time", b, size=SMALL_PT, ha="right", va="top", color=GREY)
    # two-row key at the top left, as in Fig. 1(b): the line and the band are named
    ky = b.y1 - 0.10
    ax.plot([px0, px0 + 0.13], [ky, ky], color=INK, lw=0.8, zorder=3)
    f.text(px0 + 0.17, ky, "prediction", b, size=SMALL_PT, ha="left", va="center")
    ky2 = ky - 0.115
    ax.add_patch(Rectangle((px0, ky2 - 0.03), 0.13, 0.06, fc=tint(INDIGO, 0.30), ec=INDIGO, lw=0.5, zorder=3))
    f.text(px0 + 0.17, ky2, "interval", b, size=SMALL_PT, ha="left", va="center")
    f.text(b.xc, b.y0 + 0.055, "prediction $\\pm\\ \\hat{q}\\,\\times$ scale\n"
           r"$f_t(v\mid O)\pm\hat{q}\,\sigma_t(v\mid O)$", b, size=SMALL_PT, ha="center", va="bottom",
           linespacing=1.3)


def band_diagnosis(f: Fig, band: Box) -> None:
    """Left half of the band, drawn. On one sparsity axis: the single hidden sensors of split CP at the dense end, the
    locations in the gap at the sparse end, and the sensors of the hidden regions of GapCal next to them (hidden groups
    have the sparse surroundings of a gap, Section V-A); the density deficit is the distance between the first two.
    At the right, a small chart: split CP's coverage falls below the target level as the deficit grows, GapCal's does
    not (Fig. 3(a)). Markers as in the legend; split CP teal as in Fig. 1."""
    ax = f.ax
    lx0, lx1, ly = band.x0 + 0.13, band.x0 + 2.55, band.y0 + 0.27
    ax.add_patch(FancyArrowPatch((lx0, ly), (lx1, ly), arrowstyle="-|>", mutation_scale=5.5, lw=0.6, color=GREY,
                                 shrinkA=0, shrinkB=0, zorder=3))
    rb, ra = ly + 0.06, ly + 0.155  # marker rows above the axis
    loo = lx0 + 0.47 + np.linspace(-0.27, 0.27, 7)
    hid = lx0 + 1.25 + np.linspace(-0.17, 0.17, 5)
    gap = lx0 + 1.30 + np.linspace(-0.08, 0.08, 3)
    ax.scatter(loo, np.full(loo.size, rb), s=10.0, marker="o", fc=TEAL, ec="none", zorder=4)
    ax.scatter(gap, np.full(gap.size, rb), s=12.0, marker="D", fc="white", ec=ROSE, lw=0.7, zorder=4)
    ax.scatter(hid, np.full(hid.size, ra), s=12.0, marker="o", fc="white", ec=INDIGO, lw=0.7, zorder=4)
    f.text(float(loo.mean()), rb + 0.045, "single hidden sensors\n(split CP)", band, size=SMALL_PT, ha="center",
           va="bottom", color=TEAL, linespacing=1.05)
    f.text(hid.max() + 0.07, ra, "hidden regions (GapCal)", band, size=SMALL_PT, ha="left", va="center",
           color=INDIGO)
    f.text(gap.max() + 0.07, rb, "locations in the gap", band, size=SMALL_PT, ha="left", va="center", color=ROSE)
    # the density deficit: from the single hidden sensors to the locations in the gap
    m0, m1 = float(loo.mean()), float(gap.mean())
    ax.plot([m0, m0, m1, m1], [ly - 0.02, ly - 0.05, ly - 0.05, ly - 0.02], color=INK, lw=0.6, zorder=3,
            solid_joinstyle="miter")
    f.text((m0 + m1) / 2, ly - 0.07, r"density deficit $\Delta$", band, size=SMALL_PT, ha="center", va="top")
    f.text(lx0, ly - 0.025, "denser", band, size=SMALL_PT, ha="left", va="top", color=GREY)
    f.text(lx1, ly - 0.025, "sparser surroundings", band, size=SMALL_PT, ha="right", va="top", color=GREY)
    # small chart: coverage against the deficit; split CP falls below the target level, GapCal stays at it
    cx0, cx1 = lx1 + 0.55, band.x1 - 0.72
    cy0, cy1 = band.y0 + 0.13, band.y1 - 0.14
    for a, b in (((cx0, cy0), (cx1, cy0)), ((cx0, cy0), (cx0, cy1))):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=5.0, lw=0.6, color=GREY, shrinkA=0,
                                     shrinkB=0, zorder=3))
    yt = cy1 - 0.10
    ax.plot([cx0, cx1 - 0.04], [yt, yt], color=INK, lw=0.7, ls=(0, (2.5, 1.6)), zorder=3)
    yg = yt + 0.035
    ax.plot([cx0, cx1 - 0.06], [yg, yg], color=INDIGO, lw=1.1, zorder=4)
    xe, ye = cx1 - 0.06, cy0 + 0.07
    ax.plot([cx0, xe], [yt, ye], color=TEAL, lw=1.1, zorder=4)
    f.text(cx1 + 0.03, yg + 0.02, "GapCal", band, size=SMALL_PT, ha="left", va="center", color=INDIGO)
    f.text(cx1 + 0.03, yt - 0.05, "target level", band, size=SMALL_PT, ha="left", va="center", color=GREY)
    f.text(xe + 0.06, ye + 0.01, "split CP", band, size=SMALL_PT, ha="left", va="center", color=TEAL)
    f.text(cx1, cy0 - 0.025, r"density deficit $\Delta$", band, size=SMALL_PT, ha="right", va="top", color=GREY)
    f.text(cx0 - 0.04, cy1 + 0.01, "coverage", band, size=SMALL_PT, ha="right", va="top", color=GREY)


def band_accounting(f: Fig, band: Box) -> None:
    """Right half of the band, drawn: the coverage in the gaps is the level reached in calibration less the easiness
    gap (the small term omega of Section VI is left out). Split CP stops short of the level by its easiness gap;
    GapCal, which hides whole regions, reaches it (easiness gap about zero, Section VII-F)."""
    ax = f.ax
    x0 = band.x0 + 0.10
    xb, xl = x0 + 0.50, x0 + 1.62  # bars start; the level
    xf = xl - 0.70  # end of the bar of split CP
    bh = 0.11
    yg = band.y1 - 0.235
    ys = yg - 0.175
    ax.plot([xl, xl], [ys - bh / 2 - 0.035, yg + bh / 2 + 0.035], color=INK, lw=0.7, ls=(0, (2.5, 1.6)), zorder=4)
    f.text(xl, band.y1 - 0.04, "level (in calibration)", band, size=SMALL_PT, ha="center", va="top")
    for y, name, color, end in ((yg, "GapCal", INDIGO, xl), (ys, "split CP", TEAL, xf)):
        f.text(x0, y, name, band, size=SMALL_PT, ha="left", va="center", color=color)
        ax.add_patch(Rectangle((xb, y - bh / 2), end - xb, bh, fc=tint(color, 0.55), ec=color, lw=0.6, zorder=3))
    ax.add_patch(Rectangle((xf, ys - bh / 2), xl - xf, bh, fc="white", ec=TEAL, lw=0.6, ls=(0, (2, 1.5)), zorder=3))
    f.text((xf + xl) / 2, ys, "easiness gap", band, size=SMALL_PT, ha="center", va="center", zorder=5)
    f.text(xl + 0.05, yg, r"$\approx 0$", band, size=SMALL_PT, ha="left", va="center", color=INDIGO)
    # the label ends at the end of the filled bar, under it, with a short tick that stops above the text
    f.text(xf + 0.02, ys - bh / 2 - 0.035, "coverage in the gaps", band, size=SMALL_PT, ha="right", va="top")
    ax.plot([xf, xf], [ys - bh / 2 - 0.028, ys - bh / 2], color=INK, lw=0.5, zorder=4)


def title_line(f: Fig, b: Box, room: float, k: int, title: str, section: str | None) -> None:
    """Badge (k >= 1), bold title and section number on one baseline above box ``b``.

    The line must stay inside ``Box(b.x0, b.y1, room, ...)``; ``room`` ends SEC_CLEAR before the next module, so the
    checker in ``Fig.verify`` reports a section number that runs up to the next badge.
    """
    base = b.y1 + TITLE_BASE
    limit = Box(b.x0, b.y1, room, H - b.y1)
    if k:
        f.badge(b.x0 + BADGE_R + 0.004, base + 0.033, k)
        x = b.x0 + 2 * BADGE_R + 0.024
    else:
        x = b.x0 + 0.03
    t = f.text(x, base, title, limit, size=TITLE_PT, fontweight="bold", ha="left", va="baseline")
    if section:
        f.text(f.extent(t).x1 + SEC_SEP, base, section, limit, size=SMALL_PT, ha="left", va="baseline", color=GREY)


def legend(f: Fig, x: float, y: float) -> None:
    """One-row legend of the map symbols at (x, y): sensors, the hidden region, the gap and its locations."""
    room = Box(0.0, 0.0, W, BAND_Y0)
    ax = f.ax
    items = (("o", SENSOR, "none", "monitored sensor"), ("o", "white", INDIGO, "hidden sensor"),
             ("hidden", None, None, "hidden region"), ("gap", None, None, "gap"),
             ("D", "white", ROSE, "location in the gap"))
    pw, ph = 0.13, 0.075
    for marker, fc, ec, label in items:
        if marker == "hidden":
            xy = np.array([(x, y - ph / 2), (x + pw, y - ph / 2), (x + pw, y + ph / 2), (x, y + ph / 2)])
            patch = Polygon(xy, closed=True, fc=HIDDEN_FILL, ec="none", zorder=2.3)
            ax.add_patch(patch)
            hatch(ax, patch, xy, 0.030, lw=0.45)
            ax.add_patch(Polygon(xy, closed=True, fc="none", ec=HATCH, lw=0.7, zorder=2.5))
            tx = x + pw + 0.05
        elif marker == "gap":
            ax.add_patch(Rectangle((x, y - ph / 2), pw, ph, fc=GAP_FILL, ec=BORDER, lw=BORDER_LW, zorder=2))
            tx = x + pw + 0.05
        else:
            ax.scatter([x + 0.03], [y], s=10.0 if marker == "o" else 12.0, marker=marker, fc=fc, ec=ec, lw=0.7,
                       zorder=3)
            tx = x + 0.09
        t = f.text(tx, y, label, room, size=SMALL_PT, ha="left", va="center")
        x = f.extent(t).x1 + 0.18


def main() -> None:
    """Draw Fig. 2 and write SVG, PDF, PNG and a log to ``paper/figures/out``."""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT.with_suffix(".log"), mode="w")])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    f = Fig()
    polys = region_polygons()
    sensors = place_sensors(polys)
    gap_poly = polys[GAP_REGION]
    for p in np.vstack([TARGETS, GAP_LABEL_XY]):
        if not MplPath(gap_poly).contains_point(p) or _border_distance(p, gap_poly) < BORDER_PAD:
            raise SystemExit(f"point {p} of the gap is not well inside region {GAP_REGION}")
    logger.info("seed %d: sensors per region %s; gap region %s; hidden in thumbnails %s", SEED,
                {k: len(v) for k, v in sensors.items()}, GAP_REGION, HIDDEN)

    boxes: list[Box] = []
    x = LEFT
    for w in WIDTHS:
        boxes.append(Box(x, ROW_Y0, w, ROW_H))
        x += w + GAP
    logger.info("modules (x0, width) in: %s; top row spans %.3f..%.3f", [(round(b.x0, 3), b.w) for b in boxes],
                boxes[0].x0, boxes[-1].x1)
    for k, (b, title, sec) in enumerate(zip(boxes, TITLES, SECTIONS)):
        f.panel(b, FACES[k], EDGES[k])
        room = b.w + GAP - SEC_CLEAR if k < len(boxes) - 1 else W - b.x0 - 0.003
        title_line(f, b, room, k, title, sec)
    for a, b in itertools.pairwise(boxes):
        f.arrow((a.x1 + 0.012, a.yc), (b.x0 - 0.012, b.yc))

    module_deployment(f, boxes[0], polys, sensors)
    module_pseudo(f, boxes[1], polys, sensors)
    module_scale(f, boxes[2])
    module_calibration(f, boxes[3])
    module_interval(f, boxes[4])

    # Band: diagnosis under modules 0-(2), accounting under (3)-(4)
    diag = Box(boxes[0].x0, BAND_Y0, boxes[2].x1 - boxes[0].x0, BAND_H)
    acct = Box(boxes[3].x0, BAND_Y0, boxes[4].x1 - boxes[3].x0, BAND_H)
    feed = {"diag": boxes[0].x0 + 0.15, "acct": acct.x0 + 0.13}
    for band, title, sec, key in ((diag, "Why calibration fails in the gap", "Sec. IV", "diag"),
                                  (acct, "Coverage accounting", "Sec. VI", "acct")):
        f.panel(band, BAND_FACE, "#8C8C8C", dashed=True)
        limit = Box(band.x0, band.y1, band.w, ROW_Y0 - band.y1)
        t = f.text(feed[key] + 0.13, band.y1 + 0.045, title, limit, size=TITLE_PT, fontweight="bold", ha="left",
                   va="baseline")
        f.text(f.extent(t).x1 + 0.05, band.y1 + 0.045, sec, limit, size=SMALL_PT, ha="left", va="baseline",
               color=GREY)
    band_diagnosis(f, diag)
    band_accounting(f, acct)
    logger.info("band: diagnosis %.3f..%.3f, accounting %.3f..%.3f in", diag.x0, diag.x1, acct.x0, acct.x1)

    # Dashed feeds: the layout from module 0 to the diagnosis; the pseudo-deployments to the accounting (removed in
    # v4.23d, back in v4.23f).
    f.arrow((feed["diag"], ROW_Y0), (feed["diag"], diag.y1), dashed=True)
    src = boxes[1].x1 - 0.25
    f.ax.plot([src, src, feed["acct"]], [ROW_Y0, ROUTE_Y, ROUTE_Y], color=ARROW, lw=0.6, ls=(0, (2.5, 1.6)),
              zorder=4, solid_capstyle="butt")
    f.arrow((feed["acct"], ROUTE_Y), (feed["acct"], acct.y1), dashed=True)

    legend(f, boxes[0].x0 + 0.01, LEG_Y)

    bad = f.verify()
    figstyle.save(f.fig, OUT)
    f.fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    logger.info("wrote %s", OUT.with_suffix(".png"))
    logger.info("layout problems: %d", bad)


if __name__ == "__main__":
    main()
