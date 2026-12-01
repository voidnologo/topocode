"""Draw the topographic sheet.

Layers, bottom to top: ocean, hillshade, hypsometric tint, lakes, rivers, minor
contours, index contours with labels, coastline, place names, margin block.
"""
from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap
from scipy import ndimage

THEMES = {
    "blueprint": {
        "paper": "#0d1016", "ocean": "#0a0f16", "minor": "#8fa3b8", "index": "#d6e2ef",
        "minor_alpha": 0.46, "index_alpha": 0.88, "river": "#5c8fb5", "lake": "#223449",
        "coast": "#cddae8", "text": "#c6d3e0", "muted": "#6c7e92", "shade": 0.17,
        "tint": ["#111820", "#151d25", "#1a232b", "#202a31", "#273138", "#2f393f"],
    },
    "usgs": {
        "paper": "#f3efe3", "ocean": "#cfe0e8", "minor": "#9a7a56", "index": "#6b4f31",
        "minor_alpha": 0.55, "index_alpha": 0.95, "river": "#4f8fb0", "lake": "#a9ccdd",
        "coast": "#5d6b50", "text": "#3a3528", "muted": "#7b7360", "shade": 0.18,
        "tint": ["#e8eddc", "#dde6cd", "#d2dfc0", "#cfd8ae", "#ded7b0", "#e6ddbe"],
    },
}


def smooth_for_contours(height: np.ndarray, sigma: float = 1.3) -> np.ndarray:
    """Contours trace noise otherwise; a light blur gives cartographic lines."""
    return ndimage.gaussian_filter(height, sigma=sigma)


def hypsometric(theme: dict) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("hyps", theme["tint"], N=256)


def smooth_chain(points: np.ndarray, passes: int = 3, window: int = 5) -> np.ndarray:
    """Moving-average a traced flow path.

    D8 routing can only step in eight directions, so a raster river is a
    staircase. Smoothing the traced path is what turns it into a watercourse.
    """
    if len(points) < window:
        return points
    kernel = np.ones(window) / window
    smoothed = points.astype(float).copy()
    for _ in range(passes):
        for axis in (0, 1):
            padded = np.pad(smoothed[:, axis], window // 2, mode="edge")
            smoothed[:, axis] = np.convolve(padded, kernel, mode="valid")
    # Pin the endpoints so tributaries stay attached to their trunk.
    smoothed[0], smoothed[-1] = points[0], points[-1]
    return smoothed


def trace_rivers(water: dict, mask: np.ndarray, threshold: float,
                 min_cells: int = 6) -> list[tuple[np.ndarray, float]]:
    """Follow the drainage network from each headwater down to its outlet."""
    accum = water["accum"]
    receiver = water["receiver"]
    rows, cols = accum.shape
    flowing = ((accum > threshold) & mask).ravel()
    flat_accum = accum.ravel()

    cells = np.flatnonzero(flowing)
    donors = np.zeros(flat_accum.size, dtype=np.int32)
    for cell in cells:
        target = receiver[cell]
        if target != cell and flowing[target]:
            donors[target] += 1

    visited = np.zeros(flat_accum.size, dtype=bool)
    traced: list[tuple[np.ndarray, float]] = []
    for cell in cells[donors[cells] == 0]:          # headwaters only
        chain = _walk_downstream(cell, receiver, flowing, visited)
        if len(chain) >= min_cells:
            points = np.column_stack((np.array(chain) % cols, np.array(chain) // cols))
            traced.append((smooth_chain(points), float(flat_accum[chain].max())))
    return traced


def _walk_downstream(start: int, receiver: np.ndarray, flowing: np.ndarray,
                     visited: np.ndarray) -> list[int]:
    chain: list[int] = []
    cell = start
    while flowing[cell] and not visited[cell]:
        visited[cell] = True
        chain.append(cell)
        following = receiver[cell]
        if following == cell:
            break
        cell = following
    return chain


def place_labels(ax, labels, theme, world) -> None:
    """Package names in the map's own typography, spaced like engraved type."""
    for text, (x, y), size, weight in labels:
        ax.text(x, y, " ".join(text.upper()), fontsize=size, color=theme["text"],
                ha="center", va="center", alpha=0.80, zorder=14,
                fontweight=weight, family="DejaVu Sans",
                path_effects=None)


def margin_block(fig, ax, theme, meta) -> None:
    """Title, date and census, set in the lower margin like a map collar."""
    fig.text(0.013, 0.045, meta["title"].upper(), fontsize=15, color=theme["text"],
             family="DejaVu Sans", fontweight="bold", alpha=0.92)
    fig.text(0.013, 0.022, meta["subtitle"], fontsize=9.5, color=theme["muted"],
             family="DejaVu Sans", alpha=0.95)
    fig.text(0.987, 0.045, meta["date"], fontsize=13, color=theme["text"],
             family="DejaVu Sans", ha="right", alpha=0.92)
    fig.text(0.987, 0.022, meta["census"], fontsize=9.5, color=theme["muted"],
             family="DejaVu Sans", ha="right", alpha=0.95)


def draw(height: np.ndarray, water: dict, labels: list, meta: dict, out_path,
         settled: np.ndarray | None = None, scars: np.ndarray | None = None,
         draw_rivers: bool = False, collar: bool = True,
         theme_name: str = "blueprint", sea_level: float = 0.0,
         interval: float = 25.0, index_every: int = 5,
         aspect: tuple[int, int] = (16, 9), dpi: int = 160) -> None:
    theme = THEMES[theme_name]
    rows, cols = height.shape
    fig_w = aspect[0] * 1.5
    fig = plt.figure(figsize=(fig_w, fig_w * aspect[1] / aspect[0]), dpi=dpi)
    fig.patch.set_facecolor(theme["paper"])
    # With the collar, the axes is shorter than the figure and imshow's equal
    # aspect insets the map horizontally — so a point in the raster is not where
    # a linear mapping would put it, which matters once the viewer places
    # markers from world coordinates. Without it the axes matches the raster's
    # own aspect and the mapping is exact.
    ax = fig.add_axes([0, 0.075, 1, 0.925] if collar else [0, 0, 1, 1])
    ax.set_facecolor(theme["ocean"])
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.axis("off")

    smooth = smooth_for_contours(height)
    # Everything above sea level was raised by code. Seabed drainage is real but
    # drawing it would bury the sheet in lines across empty world.
    land = smooth > sea_level

    _draw_relief(ax, smooth, theme, land, sea_level)
    _draw_water(ax, water, theme, land, scars, draw_rivers)
    _draw_contours(ax, smooth, theme, land, sea_level, interval, index_every)
    place_labels(ax, labels, theme, None)
    if collar:
        margin_block(fig, ax, theme, meta)

    fig.savefig(out_path, facecolor=theme["paper"], dpi=dpi)
    plt.close(fig)


def _draw_relief(ax, smooth, theme, land, sea_level) -> None:
    """Hypsometric tint under a hillshade, both masked to land."""
    peak = float(smooth.max())
    ax.imshow(np.ma.masked_where(~land, smooth), cmap=hypsometric(theme),
              vmin=sea_level, vmax=max(peak, 1.0), interpolation="bilinear", zorder=1)
    shade = LightSource(azdeg=315, altdeg=42).hillshade(smooth, vert_exag=2.4, dx=1, dy=1)
    ax.imshow(np.ma.masked_where(~land, shade), cmap="Greys_r",
              alpha=theme["shade"], interpolation="bilinear", zorder=2)


def inland_basins(land: np.ndarray) -> np.ndarray:
    """Below-sea ground enclosed by land, as opposed to the open world outside.

    Without this an inland basin renders as the page background and reads as a
    hole punched through the sheet rather than as water.
    """
    below = ~land
    labelled, count = ndimage.label(below)
    if not count:
        return np.zeros_like(below)
    touching = set(labelled[0, :]) | set(labelled[-1, :])
    touching |= set(labelled[:, 0]) | set(labelled[:, -1])
    touching.discard(0)
    return below & ~np.isin(labelled, list(touching))


def _draw_water(ax, water, theme, land, scars, draw_rivers) -> None:
    """Standing water marks deleted code.

    Any dip in a synthesized surface will hold water, and drawing all of them
    would put lakes on the map that mean nothing. Requiring a scar underneath
    makes the rule legible: every lake is ground that code used to occupy.
    """
    lake = (water["lake_depth"] > 4.0) & land
    if scars is not None:
        lake &= scars > 12.0
    lake |= inland_basins(land)
    ax.imshow(np.ma.masked_where(~lake, lake.astype(float)),
              cmap=LinearSegmentedColormap.from_list("lake", [theme["lake"], theme["lake"]]),
              alpha=0.92, interpolation="nearest", zorder=3)
    ax.contour(lake.astype(float), levels=[0.5], colors=theme["coast"],
               linewidths=0.7, alpha=0.75, zorder=5)

    if not draw_rivers:
        return
    segments, widths = [], []
    # Rivers route over the depression-filled surface, where a lake is solid
    # ground, so they must be kept off standing water.
    passable = land & ~lake
    for points, flow in trace_rivers(water, passable, threshold=760.0):
        step = max(4, len(points) // 14)
        for start in range(0, len(points) - 1, step):
            piece = points[start:start + step + 1]
            if len(piece) > 1:
                segments.append(piece)
                widths.append(0.30 + 1.5 * (math.log10(max(flow, 10.0)) - 2.4))
    if segments:
        ax.add_collection(LineCollection(
            segments, colors=theme["river"], linewidths=np.clip(widths, 0.3, 2.6),
            alpha=0.88, capstyle="round", joinstyle="round", zorder=4))


def _draw_contours(ax, smooth, theme, land, sea_level, interval, index_every) -> None:
    peak = float(np.nanmax(smooth))
    if not np.isfinite(peak) or peak <= sea_level + interval:
        return
    masked = np.ma.masked_where(~land, smooth)
    minor = np.arange(sea_level + interval, peak, interval)
    index = np.arange(sea_level, peak, interval * index_every)

    ax.contour(masked, levels=minor, colors=theme["minor"], linewidths=0.38,
               alpha=theme["minor_alpha"], zorder=6)
    lines = ax.contour(masked, levels=index, colors=theme["index"], linewidths=0.95,
                       alpha=theme["index_alpha"], zorder=7)
    ax.clabel(lines, inline=True, fontsize=6.0, fmt="%d", colors=theme["index"])
    ax.contour(smooth, levels=[sea_level], colors=theme["coast"], linewidths=1.2,
               alpha=0.92, zorder=8)
