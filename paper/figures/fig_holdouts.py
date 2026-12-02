"""Hold-out figure of the GapCal paper: the four ways in which monitored sensors are held out as unmonitored locations.

Four small maps of the AirQuality-437 network (``data/clean/aqi437.npz``), one deployment each, read from the frozen
split files (read only):

* (a) random, (b) contiguous, (c) isolated: deployment ``SYNTH_DEPLOY`` (the first deployment of the reporting set)
  of ``splits/cloud_c9i_20261111/splits_aqi437_{random,cluster,isolated}_0000-0200.npz``;
* (d) administrative: deployment ``ADMIN_DEPLOY`` of ``splits/admin_20261111/splits_aqi437_cluster_1000-1040.npz``,
  the city shown in Fig. 1 (chosen there by a fixed rule).

The stations form two groups about 1,500 km apart. The maps show the northern group only (all stations north of
the widest latitude gap between consecutive stations), in the same window for the four panels; the counts in the
log are given for the window and for the whole network. The projection is equirectangular around the centroid of
the stations shown (R = 6371.0088 km, as in ``code/uk_core.py``). Markers follow Fig. 1: monitored sensors are indigo dots, unmonitored locations are white
diamonds with a rose edge. Every count drawn or quoted is written to the log
(``paper/figures/out/fig_holdouts.log``).

Run:
    uv run --offline --no-project --python 3.12 \
        --with matplotlib --with numpy python -I paper/figures/fig_holdouts.py \
        > paper/figures/out/fig_holdouts.log 2>&1
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = ROOT / "data" / "clean" / "aqi437.npz"
SYNTH_DIR = ROOT / "splits" / "cloud_c9i_20261111"
ADMIN_NPZ = ROOT / "splits" / "admin_20261111" / "splits_aqi437_cluster_1000-1040.npz"
OUT_STEM = ROOT / "paper" / "figures" / "out" / "fig_holdouts"

EARTH_RADIUS_KM = 6371.0088
SYNTH_DEPLOY = 30  # first deployment of the reporting set
ADMIN_DEPLOY = 1009  # the city of Fig. 1 (fig1_motivation.log: "selected city")
SCALE_BAR_KM = 100.0
PANELS: tuple[tuple[str, str], ...] = (
    ("random", "(a) Random"),
    ("cluster", "(b) Contiguous"),
    ("isolated", "(c) Isolated"),
    ("admin", "(d) Administrative"),
)

INDIGO = figstyle.PALETTE["indigo"]
ROSE = figstyle.PALETTE["rose"]
DARK = "#222222"


def project_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Equirectangular projection around the centroid of the points, in km.

    Args:
        lat: Latitudes in degrees, shape (n,).
        lon: Longitudes in degrees, shape (n,).

    Returns:
        Array of shape (n, 2) with x (east) and y (north) in km.
    """
    lat0, lon0 = float(lat.mean()), float(lon.mean())
    x = EARTH_RADIUS_KM * np.radians(lon - lon0) * np.cos(np.radians(lat0))
    y = EARTH_RADIUS_KM * np.radians(lat - lat0)
    return np.column_stack([x, y])


def northern_group(lat: np.ndarray) -> np.ndarray:
    """Boolean mask of the stations north of the widest latitude gap between consecutive stations.

    Args:
        lat: Latitudes in degrees, shape (n,).

    Returns:
        Mask of shape (n,), True for the northern group.
    """
    order = np.sort(lat)
    k = int(np.argmax(np.diff(order)))
    cut = 0.5 * (float(order[k]) + float(order[k + 1]))
    logger.info("latitude gap: %.2f deg between %.2f and %.2f; cut at %.2f", float(order[k + 1] - order[k]),
                float(order[k]), float(order[k + 1]), cut)
    return lat > cut


def read_targets(path: Path, deploy: int, n_sensors: int) -> np.ndarray:
    """Targets (unmonitored locations) of one deployment of a frozen split file.

    Args:
        path: The split file.
        deploy: Deployment number as stored in the file.
        n_sensors: Number of stations of the dataset, for a consistency check.

    Returns:
        Sorted station indices of the targets.

    Raises:
        RuntimeError: If the file is for another number of stations or does not hold the deployment.
    """
    with np.load(path, allow_pickle=False) as s:
        if int(s["n_sensors"]) != n_sensors:
            raise RuntimeError(f"{path.name}: {int(s['n_sensors'])} sensors, data has {n_sensors}")
        deploys = s["deploy"].tolist()
        if deploy not in deploys:
            raise RuntimeError(f"{path.name}: no deployment {deploy}")
        j = deploys.index(deploy)
        return np.sort(s["T_concat"][s["T_off"][j]:s["T_off"][j + 1]].astype(np.int64))


def draw_panel(ax: Axes, xy: np.ndarray, mask: np.ndarray, title: str, scale_bar: bool) -> None:
    """One map: monitored sensors, unmonitored locations (``mask``), a title and optionally a scale bar."""
    ax.scatter(xy[~mask, 0], xy[~mask, 1], s=3.2, color=INDIGO, linewidths=0, zorder=2)
    ax.scatter(xy[mask, 0], xy[mask, 1], s=7.0, marker="D", facecolors="white", edgecolors=ROSE, linewidths=0.6,
               zorder=3)
    pad_x = 0.04 * float(np.ptp(xy[:, 0]))
    pad_y = 0.04 * float(np.ptp(xy[:, 1]))
    ax.set_xlim(float(xy[:, 0].min()) - pad_x, float(xy[:, 0].max()) + pad_x)
    ax.set_ylim(float(xy[:, 1].min()) - pad_y, float(xy[:, 1].max()) + pad_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_linewidth(0.5)
        side.set_color(figstyle.LIGHT_GREY)
    ax.set_title(title, fontsize=8, pad=2.5)
    if scale_bar:
        # below the frame, right-aligned, so that it never covers a station
        frac = SCALE_BAR_KM / (float(np.ptp(xy[:, 0])) + 2.0 * pad_x)
        ax.plot([1.0 - frac, 1.0], [-0.035, -0.035], transform=ax.transAxes, color=DARK, lw=0.9,
                solid_capstyle="butt", clip_on=False, zorder=4)
        ax.text(1.0 - frac - 0.02, -0.035, f"{SCALE_BAR_KM:.0f} km", transform=ax.transAxes, ha="right",
                va="center", fontsize=7, color=DARK, clip_on=False, zorder=4)


def main() -> None:
    """Build the hold-out figure and write SVG, PDF and the log."""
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
    with np.load(DATA_NPZ, allow_pickle=False) as z:
        lat, lon = z["lat"].astype(float), z["lon"].astype(float)
    n = int(lat.size)
    shown = northern_group(lat)
    xy = project_km(lat[shown], lon[shown])
    logger.info("AirQuality-437: %d stations, %d in the northern group shown; window %.0f km x %.0f km", n,
                int(shown.sum()), float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])))

    fig, axes = plt.subplots(2, 2, figsize=(figstyle.COL1, 3.05))
    for k, (ax, (kind, title)) in enumerate(zip(axes.ravel(), PANELS)):
        if kind == "admin":
            targets = read_targets(ADMIN_NPZ, ADMIN_DEPLOY, n)
            src = f"{ADMIN_NPZ.name} deployment {ADMIN_DEPLOY}"
        else:
            path = SYNTH_DIR / f"splits_aqi437_{kind}_0000-0200.npz"
            targets = read_targets(path, SYNTH_DEPLOY, n)
            src = f"{path.name} deployment {SYNTH_DEPLOY}"
        is_target = np.zeros(n, dtype=bool)
        is_target[targets] = True
        in_win = is_target[shown]
        logger.info("%s: whole network %d unmonitored locations (%.1f%% of the stations), %d monitored sensors; "
                    "in the window %d unmonitored, %d monitored; %s", title, targets.size,
                    100.0 * targets.size / n, n - targets.size, int(in_win.sum()), int((~in_win).sum()), src)
        draw_panel(ax, xy, in_win, title, scale_bar=(k == 3))
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3.0, color=INDIGO, mec="none", label="monitored sensor"),
        Line2D([], [], ls="none", marker="D", ms=3.2, mfc="white", mec=ROSE, mew=0.6, label="unmonitored location"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               handletextpad=0.3, columnspacing=1.5)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.88, wspace=0.04, hspace=0.14)
    figstyle.save(fig, OUT_STEM)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
