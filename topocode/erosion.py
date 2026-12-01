"""Landscape evolution: stream-power incision plus hillslope diffusion.

Erosion is recomputed from the synthesized terrain on every run and is never
accumulated between runs. A weekly series would otherwise grind the world flat
by December. History is carried by the atlas's scar field instead.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .hydrology import drainage

STREAM_M = 0.5      # drainage-area exponent in the stream-power law
STREAM_N = 1.0      # slope exponent


# An explicit Laplacian is only stable while the coefficient stays at or below
# 0.25 on a 2D grid. Above it the scheme oscillates and the heightfield
# diverges, which renders as an empty sheet.
DIFFUSION_STEP = 0.18


def hillslope_diffusion(height: np.ndarray, rate: float) -> np.ndarray:
    """Soil creep: rounds ridge crests and builds talus below steep faces.

    Applied in sub-steps so the requested amount of creep can exceed what one
    explicit step can carry stably.
    """
    steps = max(1, math.ceil(rate / DIFFUSION_STEP))
    portion = rate / steps
    for _ in range(steps):
        height = height + portion * ndimage.laplace(height)
    return height


def incise(height: np.ndarray, water: dict, erodibility, sea_level: float) -> np.ndarray:
    """Cut valleys in proportion to discharge and slope.

    dh = -K * A^m * S^n is the standard stream-power law. It is what produces
    dendritic networks; smoothing or noise alone never will.
    """
    slope = np.maximum(water["slope"], 0.0)
    ceiling = 0.005 * water["accum"].size
    accum = np.minimum(water["accum"], ceiling)
    cut = erodibility * np.power(accum, STREAM_M) * np.power(slope, STREAM_N)
    # Never cut below the local receiver, which would invert the drainage.
    cut = np.minimum(cut, slope * 0.4)
    eroded = height - cut
    # Submarine ground is left alone; it is not being rained on.
    return np.where(height > sea_level, eroded, height)


def erodibility_field(roughness: np.ndarray, base: float, floor: float = 0.22) -> np.ndarray:
    """Per-cell erodibility, keyed to how convoluted the local code is.

    A uniform rate carves evenly spaced parallel rills into the smooth outer
    slope, because that ground is perfectly homogeneous and has no structure to
    deflect a channel. Real terrain is heterogeneous. Tying resistance to the
    code's own branch density gives the same process something to work with,
    and leaves ground that holds no code nearly uncut.
    """
    strength = np.clip(ndimage.gaussian_filter(roughness, 2.0) / 0.35, 0.0, 1.5)
    return base * (floor + (1.0 - floor) * strength)


def erode(height: np.ndarray, iterations: int, sea_level: float = 0.0,
          erodibility=0.062, diffusion: float = 0.34) -> dict:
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
    if not np.isfinite(current).all():
        raise ValueError("erosion diverged; check the diffusion and erodibility rates")
    return {"height": current, "water": water}
