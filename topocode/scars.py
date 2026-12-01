"""Deletion as geology.

Code that disappears leaves a depression at the place it occupied. Because the
depression is cut before erosion runs, the hydrology acts on it: it fills as a
lake, or breaches its rim and incises an outflow canyon. Nothing draws a canyon
directly — the same code that carves every other valley carves this one.
"""
from __future__ import annotations

import math

import numpy as np

from scipy import ndimage

from .atlas import Atlas
from .terrain import LOC_REF, PEAK_METRES, World, organic_distance

SCAR_DEPTH = 0.85        # depth of a scar relative to the peak the code supported
SCAR_SPREAD = 1.45       # scars are wider than the landform they replaced


def stamp_scar(field: np.ndarray, cx: float, cy: float, radius: float, depth: float,
               key: str) -> None:
    rows, cols = field.shape
    reach = radius * 1.5
    lo_x, hi_x = int(max(0, cx - reach)), int(min(cols, cx + reach + 1))
    lo_y, hi_y = int(max(0, cy - reach)), int(min(rows, cy + reach + 1))
    if lo_x >= hi_x or lo_y >= hi_y or radius < 0.8:
        return
    ys = np.arange(lo_y, hi_y, dtype=np.float32)[:, None] - cy
    xs = np.arange(lo_x, hi_x, dtype=np.float32)[None, :] - cx
    # Same irregular outline the landforms use; a circular lake reads as drawn.
    t = organic_distance(xs, ys, radius, f"scar:{key}")
    bowl = np.clip(1.0 - t * t, 0.0, 1.0) ** 1.5
    # Deepest existing scar wins, so repeated losses at one site do not dig a shaft.
    patch = field[lo_y:hi_y, lo_x:hi_x]
    np.maximum(patch, bowl * depth, out=patch)


def sample_into(field: np.ndarray, source: World, view: World) -> np.ndarray:
    """Resample the world-space scar raster into a camera view.

    Scars persist across surveys, so they cannot live in the camera's pixel
    space — the camera widens as the project grows and every stored scar would
    smear. They are kept on a fixed world grid and projected into each frame.
    """
    world_x, world_y = view.pixel_grid_in_world()
    source_x = (world_x + source.half_w) * source.scale
    source_y = (world_y + source.half_h) * source.scale
    return ndimage.map_coordinates(field, [source_y, source_x], order=1,
                                   mode="constant", cval=0.0).astype(np.float32)


def update(atlas: Atlas, deltas: dict[str, int], world: World, unit: float,
           healing: float) -> np.ndarray:
    """Age existing scars, then cut new ones for code lost since the last run."""
    shape = (world.height, world.width)
    field = atlas.scars
    if field is None or field.shape != shape:
        # A re-projection changes world scale; start clean rather than smear it.
        field = np.zeros(shape, dtype=np.float32)
    # A world that grew leaves the stored scars on the old scale; resample them
    # onto the current frame instead of letting every past deletion drift.
    if atlas.scar_world and abs(atlas.scar_world - world.half_h) > 1e-6:
        previous = World(half_h=atlas.scar_world, width=world.width, height=world.height)
        field = sample_into(field, previous, world)
    atlas.scar_world = world.half_h
    field = field * healing

    for path, delta in deltas.items():
        if delta >= 0:
            continue
        lost = float(-delta)
        node = atlas.nodes.get(path)
        if node is None:
            continue
        px, py = world.to_pixels(*atlas.absolute(path))
        radius = unit * math.sqrt(lost) * SCAR_SPREAD * world.scale
        depth = PEAK_METRES * math.sqrt(lost / LOC_REF) * SCAR_DEPTH
        stamp_scar(field, px, py, radius, depth, path)

    atlas.scars = field
    return field
