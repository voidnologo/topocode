"""Landscape evolution: stream-power incision plus hillslope diffusion.

Erosion is recomputed from the synthesized terrain on every run and is never
accumulated between runs. A weekly series would otherwise grind the world flat
by December. History is carried by the atlas's scar field instead.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .hydrology import drainage

STREAM_M = 0.5      # drainage-area exponent in the stream-power law
STREAM_N = 1.0      # slope exponent


def hillslope_diffusion(height: np.ndarray, rate: float) -> np.ndarray:
    """Soil creep: rounds ridge crests and builds talus below steep faces."""
    return height + rate * ndimage.laplace(height)


def incise(height: np.ndarray, water: dict, erodibility: float,
           sea_level: float) -> np.ndarray:
    """Cut valleys in proportion to discharge and slope.

    dh = -K * A^m * S^n is the standard stream-power law. It is what produces
    dendritic networks; smoothing or noise alone never will.
    """
    slope = np.maximum(water["slope"], 0.0)
    ceiling = 0.012 * water["accum"].size
    accum = np.minimum(water["accum"], ceiling)
    cut = erodibility * np.power(accum, STREAM_M) * np.power(slope, STREAM_N)
    # Never cut below the local receiver, which would invert the drainage.
    cut = np.minimum(cut, slope * 0.4)
    eroded = height - cut
    # Submarine ground is left alone; it is not being rained on.
    return np.where(height > sea_level, eroded, height)


def erode(height: np.ndarray, iterations: int, sea_level: float = 0.0,
          erodibility: float = 0.072, diffusion: float = 0.24) -> dict:
    """Run the evolution loop and return the final land plus its drainage."""
    current = height.astype(np.float32)
    water = drainage(current)
    for step in range(max(iterations, 1)):
        current = incise(current, water, erodibility, sea_level)
        current = hillslope_diffusion(current, diffusion)
        # Re-route periodically: valleys move as they cut, but recomputing
        # drainage every step costs more than the extra realism returns.
        if step % 2 == 1 or step == iterations - 1:
            water = drainage(current)
    return {"height": current, "water": water}
