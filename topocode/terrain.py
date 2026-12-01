"""Turn a positioned code graph into a heightfield.

Landforms are built at every level of the package tree, not only from leaves.
A package contributes a broad swell, a module a peak riding on it, an import a
ridge joining two peaks. Real terrain has relief at every scale; a heightfield
built from one scale alone reads as a field of bumps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .atlas import Atlas
from .layout import build_tree, disc_radius, stable_unit
from .model import CodeGraph

LOC_REF = 400.0          # reference module size; all scaling is relative to this
PEAK_METRES = 300.0      # elevation of a reference-size module at median fan-in
BASE_METRES = 215.0      # height of the continental swell under dense code
SWELL_REFERENCE = 42.0   # blurred relief that counts as fully developed land
SOFT_MAX_P = 3.0         # p-norm exponent for merging overlapping landforms
PLAIN_RELIEF = 16.0      # gentle undulation of the empty world
SHELF_METRES = 58.0      # drop applied everywhere; empty world sits below it
TIE_BREAK_METRES = 2.6   # micro-relief so no ground is exactly flat
KERNEL_SPREAD = 2.05     # terrain reach vs packing radius; see note below


WORLD_GRID = (1024, 576)   # fixed raster the persistent scar field lives on
CAMERA_MARGIN = 1.24
CAMERA_FLOOR = 0.10        # tightest view, as a fraction of the full world


@dataclass
class World:
    """A view onto world space: which square of it a raster covers.

    Terrain is synthesized in the camera's view rather than in fixed world
    coordinates, so early surveys get the full grid resolution instead of a
    handful of pixels in the corner. Module positions never move; only the
    framing does, and it only ever widens.
    """

    half_h: float
    width: int
    height: int

    @property
    def half_w(self) -> float:
        return self.half_h * self.width / self.height

    @property
    def scale(self) -> float:
        """Pixels per world unit; isotropic, so landforms are never distorted."""
        return self.height / (2.0 * self.half_h)

    def to_pixels(self, x: float, y: float) -> tuple[float, float]:
        return ((x + self.half_w) * self.scale, (y + self.half_h) * self.scale)

    def pixel_grid_in_world(self) -> tuple[np.ndarray, np.ndarray]:
        """World coordinates of every pixel centre, for resampling between views."""
        rows, cols = np.mgrid[0:self.height, 0:self.width].astype(np.float32)
        return (cols / self.scale - self.half_w, rows / self.scale - self.half_h)


def fbm(shape: tuple[int, int], rng: np.random.Generator, octaves: int = 7,
        persistence: float = 0.52) -> np.ndarray:
    """Fractal noise by upsampling successively finer random grids."""
    height, width = shape
    field = np.zeros(shape, dtype=np.float32)
    amplitude, total = 1.0, 0.0
    for octave in range(octaves):
        res = 2 ** (octave + 1)
        coarse = rng.random((res, max(2, int(res * width / height)))).astype(np.float32)
        zoom = (height / coarse.shape[0], width / coarse.shape[1])
        field += ndimage.zoom(coarse, zoom, order=3)[:height, :width] * amplitude
        total += amplitude
        amplitude *= persistence
    return field / total


def fan_in_weight(graph: CodeGraph) -> dict[str, float]:
    """Normalized log fan-in: how much of the project leans on each module.

    Dependency counts are heavy-tailed, so a log keeps one very popular module
    from flattening every other peak into the plain.
    """
    raw = {path: math.log1p(m.fan_in) for path, m in graph.modules.items()}
    top = max(raw.values()) if raw else 1.0
    return {path: value / top if top else 0.0 for path, value in raw.items()}


SHAPE_REACH = 1.5        # worst-case outline bulge, used to size the stamp box


def _profile(t: np.ndarray, flat: float) -> np.ndarray:
    """Radial falloff. flat=0 gives a peak; flat>0 gives a mesa with that much level top."""
    if flat <= 0.0:
        return np.clip(1.0 - t * t, 0.0, 1.0) ** 2
    s = np.clip((1.0 - t) / (1.0 - flat), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _shape_params(key: str) -> tuple[float, ...]:
    """Deterministic outline for one landform, derived from its path.

    Perfectly circular kernels are what make a synthesized heightfield read as
    manufactured: every summit ends up ringed by concentric contours. Real hills
    are lobed and elongated. Phases come from the path hash, so a module's
    outline is the same in every survey.
    """
    draws = [stable_unit(key, f"shape{i}") for i in range(6)]
    return (draws[0] * math.tau, draws[1] * math.tau, draws[2] * math.tau,
            draws[3] * math.pi,                       # elongation axis
            0.82 + draws[4] * 0.46,                   # elongation ratio
            0.12 + draws[5] * 0.16)                   # lobe depth


def organic_distance(xs: np.ndarray, ys: np.ndarray, radius: float,
                      key: str) -> np.ndarray:
    """Normalized distance under an elongated, lobed outline."""
    phase_a, phase_b, phase_c, axis, stretch, lobe = _shape_params(key)
    cos_a, sin_a = math.cos(axis), math.sin(axis)
    along = xs * cos_a + ys * sin_a
    across = -xs * sin_a + ys * cos_a
    distance = np.sqrt((along / stretch) ** 2 + (across * stretch) ** 2)

    angle = np.arctan2(across, along)
    bulge = (1.0 + lobe * np.sin(2.0 * angle + phase_a)
             + lobe * 0.62 * np.sin(3.0 * angle + phase_b)
             + lobe * 0.38 * np.sin(5.0 * angle + phase_c))
    return distance / np.maximum(radius * bulge, 1e-6)


def stamp_kernel(acc: np.ndarray, rough_acc: np.ndarray, weight_acc: np.ndarray,
                 cx: float, cy: float, radius: float, height: float,
                 roughness: float, flat: float = 0.0, key: str = "") -> None:
    """Add one compact radial landform, accumulating into the p-norm buffer.

    Overlapping landforms combine by soft maximum rather than by sum: summing
    stacks neighbours into towers, while soft maximum merges them into a massif
    slightly higher than its tallest member, which is how ranges actually build.
    """
    rows, cols = acc.shape
    reach = radius * SHAPE_REACH
    lo_x, hi_x = int(max(0, cx - reach)), int(min(cols, cx + reach + 1))
    lo_y, hi_y = int(max(0, cy - reach)), int(min(rows, cy + reach + 1))
    if lo_x >= hi_x or lo_y >= hi_y or radius < 0.6:
        return

    ys = np.arange(lo_y, hi_y, dtype=np.float32)[:, None] - cy
    xs = np.arange(lo_x, hi_x, dtype=np.float32)[None, :] - cx
    t = organic_distance(xs, ys, radius, key)
    bump = _profile(t, flat)
    contribution = bump * height

    acc[lo_y:hi_y, lo_x:hi_x] += contribution ** SOFT_MAX_P
    rough_acc[lo_y:hi_y, lo_x:hi_x] += bump * roughness
    weight_acc[lo_y:hi_y, lo_x:hi_x] += bump


def stamp_ridge(acc: np.ndarray, p0: tuple[float, float], p1: tuple[float, float],
                height: float, width: float) -> None:
    """Raise a ridge between two coupled modules, forming a saddle or isthmus."""
    rows, cols = acc.shape
    lo_x = int(max(0, min(p0[0], p1[0]) - width))
    hi_x = int(min(cols, max(p0[0], p1[0]) + width + 1))
    lo_y = int(max(0, min(p0[1], p1[1]) - width))
    hi_y = int(min(rows, max(p0[1], p1[1]) + width + 1))
    if lo_x >= hi_x or lo_y >= hi_y:
        return

    ys = np.arange(lo_y, hi_y, dtype=np.float32)[:, None]
    xs = np.arange(lo_x, hi_x, dtype=np.float32)[None, :]
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    length_sq = vx * vx + vy * vy
    if length_sq < 1e-6:
        return
    # Projection parameter clamped to the segment, then perpendicular distance.
    t = np.clip(((xs - p0[0]) * vx + (ys - p0[1]) * vy) / length_sq, 0.0, 1.0)
    dx = xs - (p0[0] + t * vx)
    dy = ys - (p0[1] + t * vy)
    dist = np.sqrt(dx * dx + dy * dy) / width
    profile = np.clip(1.0 - dist * dist, 0.0, 1.0) ** 2
    # Taper toward the ends so a ridge meets each peak rather than cutting it.
    taper = np.clip(1.0 - (2.0 * t - 1.0) ** 2, 0.0, 1.0) ** 0.5
    acc[lo_y:hi_y, lo_x:hi_x] += (profile * taper * height) ** SOFT_MAX_P


def measure_extent(positions: dict, radii: dict, grid: tuple[int, int],
                   weights: dict | None = None, coverage: float = 0.995) -> float:
    """Half-height of a world box holding `coverage` of the code by volume.

    A plain maximum lets one small, weakly-connected module that the packer put
    far out decide the scale of the whole sheet, shrinking everything else. The
    weighted quantile sizes the sheet to where the code is and lets the rare
    outlier sit at the margin.
    """
    width, height = grid
    reach = []
    for path, (x, y) in positions.items():
        radius = radii.get(path, 0.0)
        span = max(abs(y) + radius, (abs(x) + radius) * height / width)
        reach.append((span, weights.get(path, 1.0) if weights else 1.0))
    if not reach:
        return 1.0

    reach.sort()
    target = sum(weight for _, weight in reach) * coverage
    running = 0.0
    for span, weight in reach:
        running += weight
        if running >= target:
            return span
    return reach[-1][0]


def world_frame(atlas: Atlas) -> World:
    """The fixed full-extent frame the persistent scar raster is stored on."""
    return World(half_h=atlas.world, width=WORLD_GRID[0], height=WORLD_GRID[1])


def advance_camera(atlas: Atlas, positions: dict, radii: dict, grid: tuple[int, int],
                   headroom: float, weights: dict | None = None) -> World:
    """Widen the view to hold this survey's land; never tighten it.

    Monotonic by construction: a codebase that shrinks keeps the framing it
    earned, so the animation never appears to zoom back in and the viewer can
    read the loss as loss rather than as a camera move.
    """
    width, height = grid
    needed = measure_extent(positions, radii, grid, weights, coverage=0.999)
    if atlas.world <= 0:
        atlas.world = needed * headroom
    while needed > atlas.world:
        atlas.world *= 1.6
        atlas.reprojections += 1

    target = min(atlas.world, max(needed * CAMERA_MARGIN, atlas.world * CAMERA_FLOOR))
    atlas.camera = max(atlas.camera, target)
    return World(half_h=atlas.camera, width=width, height=height)


def synthesize(graph: CodeGraph, positions: dict, atlas: Atlas, grid: tuple[int, int],
               headroom: float, unit: float, seed: int) -> dict:
    """Build the pre-erosion heightfield and the fields the renderer needs."""
    tree = build_tree(graph)
    radii = {path: disc_radius(node.weight, unit) for path, node in tree.items()}
    all_positions = {path: atlas.absolute(path) for path in tree if path}
    land = {p: all_positions[p] for p, n in tree.items() if p and n.is_leaf}
    land_radii = {p: radii[p] * KERNEL_SPREAD for p in land}
    volumes = {p: graph.modules[p].loc for p in land}
    world = advance_camera(atlas, land, land_radii, grid, headroom, volumes)

    shape = (world.height, world.width)
    base_acc = np.zeros(shape, dtype=np.float32)    # package tablelands + corridors
    peak_acc = np.zeros(shape, dtype=np.float32)    # module relief riding on them
    rough_acc = np.zeros(shape, dtype=np.float32)
    weight_acc = np.zeros(shape, dtype=np.float32)
    centrality = fan_in_weight(graph)

    for path, node in tree.items():
        if not path:
            continue
        px, py = world.to_pixels(*all_positions[path])
        if node.is_leaf:
            module = graph.modules[path]
            size = math.sqrt(max(module.loc, 1) / LOC_REF)
            height = PEAK_METRES * size * (0.35 + 0.65 * centrality.get(path, 0.0))
            # Landforms reach further than the discs they were packed into, so
            # neighbouring modules merge into ranges instead of standing as a
            # field of separate cones. Relative area still tracks lines of code;
            # only the constant changes.
            stamp_kernel(peak_acc, rough_acc, weight_acc, px, py,
                         radii[path] * KERNEL_SPREAD * world.scale, height,
                         module.roughness, key=path)
            continue

    _stamp_all_ridges(base_acc, graph, all_positions, radii, centrality, world)

    peaks = _soften(peak_acc)
    corridors = _soften(base_acc)
    base = continental_swell(peaks + corridors, world.height) + corridors
    rough = rough_acc / np.maximum(weight_acc, 1e-3)
    return {"base": base, "peaks": peaks, "rough": rough, "world": world,
            "radii": radii, "centrality": centrality, "seed": seed}


def _soften(acc: np.ndarray) -> np.ndarray:
    return np.power(np.maximum(acc, 0.0), 1.0 / SOFT_MAX_P)


def continental_swell(relief: np.ndarray, grid_height: int) -> np.ndarray:
    """Broad platform under dense code, from a wide blur of the module field.

    Taking the density of the code itself, rather than the geometry of the
    directory tree, means the coastline is drawn by where modules are.

    The reference is an absolute elevation, not this frame's maximum. Scaling by
    the maximum would couple every coastline to the single densest spot on the
    sheet, so adding a large module anywhere would drown the periphery
    everywhere — and a snapshot could gain code while losing land.
    """
    spread = ndimage.gaussian_filter(relief, sigma=max(4.0, grid_height * 0.055))
    return np.clip(spread / SWELL_REFERENCE, 0.0, 1.8) ** 0.55 * BASE_METRES


def _package_key(path: str, depth: int = 2) -> str:
    return "/".join(path.split("/")[:depth])


def _stamp_all_ridges(acc, graph, all_positions, radii, centrality, world) -> None:
    """Edges become land bridges between packages, weighted by total coupling."""
    corridors: dict[tuple[str, str], int] = {}
    for (src, dst), weight in graph.edges.items():
        a, b = _package_key(src), _package_key(dst)
        if a == b:
            continue        # already joined by the tableland they share
        key = (a, b) if a < b else (b, a)
        corridors[key] = corridors.get(key, 0) + weight

    for (a, b), weight in corridors.items():
        pa, pb = all_positions.get(a), all_positions.get(b)
        if pa is None or pb is None:
            continue
        gap = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        reach = (radii.get(a, 0.0) + radii.get(b, 0.0)) * 0.86
        if gap < reach:
            continue
        coupling = min(1.0, math.log1p(weight) / 6.0)
        height = BASE_METRES * (0.08 + 0.20 * coupling)
        width = max(2.5, min(radii.get(a, 1.0), radii.get(b, 1.0)) * 0.55 * world.scale)
        stamp_ridge(acc, world.to_pixels(*pa), world.to_pixels(*pb), height, width)


def domain_warp(field: np.ndarray, rng: np.random.Generator, amplitude: float,
                octaves: int = 3) -> np.ndarray:
    """Displace the field by low-frequency noise.

    Radial kernels leave circular coastlines and concentric skirts. Warping the
    sampling coordinates bends every one of them at once, which is what gives a
    synthesized heightfield an organic outline.
    """
    rows, cols = field.shape
    offset_y = (fbm(field.shape, rng, octaves=octaves) - 0.5) * amplitude
    offset_x = (fbm(field.shape, rng, octaves=octaves) - 0.5) * amplitude
    grid_y, grid_x = np.mgrid[0:rows, 0:cols].astype(np.float32)
    return ndimage.map_coordinates(field, [grid_y + offset_y, grid_x + offset_x],
                                   order=1, mode="nearest").astype(np.float32)


def apply_relief(fields: dict, scars: np.ndarray | None, sea_level: float) -> np.ndarray:
    """Add fractal detail, drop the shelf to sea level, then cut in the scars."""
    rng = np.random.default_rng(fields["seed"])
    base = fields["base"] + fields["peaks"]
    noise = fbm(base.shape, rng) - 0.5

    peak = float(base.max()) or 1.0
    altitude = np.clip(base / peak, 0.0, 1.0)
    # Rough code gets dissected ground; relief also grows with altitude, as it
    # does in real ranges where high ground is the most heavily worked.
    rough = np.clip(fields["rough"] / 0.35, 0.0, 1.6)
    amplitude = 52.0 + 175.0 * rough * (0.30 + 0.70 * np.sqrt(altitude))

    # The empty world sits below sea level and the code rises out of it. Which
    # paradigm the blank area uses matters less than the contrast between
    # developed ground and the space it is growing into; open water gives the
    # cleanest separation and lets outlying modules read as coastal islands.
    plain = (fbm(base.shape, rng, octaves=4) - 0.5) * PLAIN_RELIEF
    height = base + noise * amplitude + plain - SHELF_METRES
    height = domain_warp(height, rng, amplitude=base.shape[0] * 0.042, octaves=2)
    height = domain_warp(height, rng, amplitude=base.shape[0] * 0.012, octaves=5)
    height += (rng.random(base.shape).astype(np.float32) - 0.5) * TIE_BREAK_METRES
    if scars is not None:
        height -= scars
    return height.astype(np.float32) + sea_level
