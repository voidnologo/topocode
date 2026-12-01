"""Drainage: depression filling, D8 routing, flow accumulation.

Rivers and lakes are never authored. They fall out of the terrain, which is why
a scar left by deleted code becomes a lake or an incised canyon on its own.
"""
from __future__ import annotations

import numpy as np

# 8 neighbours as (row shift, column shift, distance in cells).
NEIGHBOURS = tuple(
    (dy, dx, (dy * dy + dx * dx) ** 0.5)
    for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)
)


def shift(field: np.ndarray, dy: int, dx: int, fill: float) -> np.ndarray:
    """Translate a grid, padding the exposed edge with `fill`."""
    out = np.full_like(field, fill)
    ys = slice(max(dy, 0), field.shape[0] + min(dy, 0))
    xs = slice(max(dx, 0), field.shape[1] + min(dx, 0))
    yt = slice(max(-dy, 0), field.shape[0] + min(-dy, 0))
    xt = slice(max(-dx, 0), field.shape[1] + min(-dx, 0))
    out[ys, xs] = field[yt, xt]
    return out


def drainage_jitter(shape: tuple[int, int]) -> np.ndarray:
    """Fixed per-cell multiplier on the fill gradient.

    Planchon-Darboux raises filled flats by a uniform epsilon, whose gradient
    points along the grid axes. Routing then sends rivers in straight
    horizontal and vertical runs across every basin. Scaling the epsilon by a
    stable random field keeps the increments positive — so drainage stays
    acyclic — while giving flat ground a direction to drain that is not north.
    """
    return 0.4 + np.random.default_rng(97531).random(shape).astype(np.float32) * 1.2


def fill_depressions(height: np.ndarray, epsilon: float = 1e-3,
                     max_passes: int | None = None) -> np.ndarray:
    """Planchon-Darboux: raise closed basins until every cell can drain.

    Vectorized rather than priority-flood because each pass is a handful of
    numpy shifts, which is fast enough and keeps the implementation short.
    The epsilon slope stops filled flats from stalling the router.
    """
    filled = np.full_like(height, np.inf)
    filled[0, :], filled[-1, :] = height[0, :], height[-1, :]
    filled[:, 0], filled[:, -1] = height[:, 0], height[:, -1]

    # Each pass propagates the fill one cell, so a larger grid needs more of
    # them. Running out used to leave infinities in the surface, which then
    # travelled through the slope term into the rendered elevations.
    if max_passes is None:
        max_passes = int(2.2 * sum(height.shape))
    jitter = drainage_jitter(height.shape) * epsilon
    for _ in range(max_passes):
        neighbour_min = np.full_like(filled, np.inf)
        for dy, dx, dist in NEIGHBOURS:
            np.minimum(neighbour_min, shift(filled, dy, dx, np.inf) + jitter * dist,
                       out=neighbour_min)
        updated = np.maximum(height, neighbour_min)
        updated = np.minimum(updated, filled)
        if np.allclose(updated, filled, rtol=0, atol=1e-6):
            return updated
        filled = updated
    # Any cell the fill never reached falls back to its own elevation rather
    # than staying infinite.
    return np.where(np.isfinite(filled), filled, height)


def flow_routing(filled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """D8 steepest descent. Returns flat receiver indices and slope to receiver."""
    rows, cols = filled.shape
    flat = filled.ravel()
    index = np.arange(flat.size, dtype=np.int64).reshape(rows, cols)

    best_slope = np.zeros_like(filled)
    receiver = index.copy()
    for dy, dx, dist in NEIGHBOURS:
        drop = (filled - shift(filled, dy, dx, np.inf)) / dist
        better = drop > best_slope
        best_slope = np.where(better, drop, best_slope)
        receiver = np.where(better, shift(index, dy, dx, 0), receiver)
    return receiver.ravel(), best_slope


def flow_accumulation(filled: np.ndarray, receiver: np.ndarray) -> np.ndarray:
    """Drainage area in cells, by pushing each cell into its receiver.

    Cells are processed from high to low so every contributor is counted before
    the cell it drains into is itself processed.
    """
    order = np.argsort(filled.ravel())[::-1]
    accum = np.ones(filled.size, dtype=np.float32)
    local_receiver = receiver
    for cell in order:
        target = local_receiver[cell]
        if target != cell:
            accum[target] += accum[cell]
    return accum.reshape(filled.shape)


def drainage(height: np.ndarray) -> dict:
    """Everything the renderer and the eroder need about where water goes."""
    filled = fill_depressions(height)
    receiver, slope = flow_routing(filled)
    accum = flow_accumulation(filled, receiver)
    return {
        "filled": filled,
        "receiver": receiver,
        "slope": slope,
        "accum": accum,
        "lake_depth": np.maximum(filled - height, 0.0),
    }
