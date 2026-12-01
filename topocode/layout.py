"""Anchored hierarchical layout: where each module sits, now and forever.

A force-directed layout recomputed per run would scramble the map between
frames. Rigidly frozen positions have the opposite problem: a new module can
only ever be appended at the rim, never wedged in where it belongs.

The layout is therefore elastic. Every node keeps a spring to where it was last
survey. A new node is seeded among the siblings it depends on and exerts
insertion pressure; its neighbours give way, heavier ones less than light ones.
Displacement is capped per run, so a massif drifts over months rather than
jumping between frames — tectonics, not teleportation.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from dataclasses import dataclass, field

from .atlas import Atlas, Node
from .model import CodeGraph

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


def stable_unit(key: str, salt: str = "") -> float:
    """Deterministic [0,1) value from a path, so jitter never changes between runs."""
    digest = hashlib.blake2b((salt + key).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


@dataclass
class TreeNode:
    path: str
    children: list[str] = field(default_factory=list)
    weight: float = 0.0          # total LOC in this subtree
    is_leaf: bool = False


def build_tree(graph: CodeGraph) -> dict[str, TreeNode]:
    """Every path prefix becomes a node; packages are interior, modules are leaves."""
    tree: dict[str, TreeNode] = {"": TreeNode(path="")}
    for path, module in graph.modules.items():
        parts = path.split("/")
        for depth in range(len(parts)):
            parent_key = "/".join(parts[:depth])
            child_key = "/".join(parts[: depth + 1])
            tree.setdefault(child_key, TreeNode(path=child_key))
            if child_key not in tree[parent_key].children:
                tree[parent_key].children.append(child_key)
        tree[path].is_leaf = True

    for path, module in graph.modules.items():
        parts = path.split("/")
        for depth in range(len(parts) + 1):
            tree["/".join(parts[:depth])].weight += module.loc
    for node in tree.values():
        node.children.sort()
    return tree


def child_on_path(parent: str, path: str) -> str | None:
    """The child of `parent` that contains `path`, or None if unrelated."""
    if parent and not path.startswith(parent + "/"):
        return None
    depth = len(parent.split("/")) if parent else 0
    parts = path.split("/")
    return "/".join(parts[: depth + 1]) if len(parts) > depth else None


def sibling_edges(graph: CodeGraph, parent: str, children: set[str]) -> dict[tuple[str, str], int]:
    """Module edges rolled up to edges between this parent's direct children."""
    rolled: dict[tuple[str, str], int] = {}
    for (src, dst), weight in graph.edges.items():
        a, b = child_on_path(parent, src), child_on_path(parent, dst)
        if a and b and a != b and a in children and b in children:
            key = (a, b) if a < b else (b, a)
            rolled[key] = rolled.get(key, 0) + weight
    return rolled


def disc_radius(weight: float, unit: float) -> float:
    """Area proportional to code volume fixes the exponent: r scales as sqrt(LOC)."""
    return unit * math.sqrt(max(weight, 1.0))


def candidate_ring(target: tuple[float, float], step: float, key: str):
    """Deterministic outward spiral of trial positions around a target point."""
    angle0 = stable_unit(key, "angle") * math.tau
    for ring in range(60):
        radius = step * (0.35 + ring * 0.55)
        count = max(8, int(radius / max(step, 1e-6) * 5))
        for i in range(count):
            angle = angle0 + i * GOLDEN_ANGLE + ring * 0.7
            yield (target[0] + radius * math.cos(angle),
                   target[1] + radius * math.sin(angle))


def fits(spot: tuple[float, float], radius: float,
         placed: list[tuple[float, float, float]], pad: float) -> bool:
    for px, py, pr in placed:
        if math.hypot(spot[0] - px, spot[1] - py) < radius + pr + pad:
            return False
    return True


def seed_target(child: str, radii: dict[str, float], links: dict,
                placed_pos: dict[str, tuple[float, float]]) -> tuple[float, float]:
    """Where a new child wants to be: among the siblings it already talks to."""
    pulls = [(placed_pos[other], weight)
             for (a, b), weight in links.items()
             for other in ((b,) if a == child else (a,) if b == child else ())
             if other in placed_pos]
    if not pulls:
        return (0.0, 0.0)
    total = sum(w for _, w in pulls)
    x = sum(p[0] * w for p, w in pulls) / total
    y = sum(p[1] * w for p, w in pulls) / total
    return (x, y)


DRIFT_BUDGET = 9.0        # per-run displacement cap in world units, before mass
DRIFT_CEILING = 0.45      # and never more than this fraction of own radius
RELAX_STEPS = 48
RELAX_CEILING = 900       # sibling sets larger than this skip relaxation


def _link_arrays(names: list[str], links: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sibling edges as index arrays, for the attraction term."""
    order = {name: i for i, name in enumerate(names)}
    rows, cols, weights = [], [], []
    for (a, b), weight in links.items():
        if a in order and b in order:
            rows.append(order[a])
            cols.append(order[b])
            weights.append(math.log1p(weight))
    return (np.array(rows, dtype=int), np.array(cols, dtype=int),
            np.array(weights, dtype=float))


def relax(names: list[str], atlas: Atlas, tree: dict[str, TreeNode], links: dict,
          stamp: str, pad: float) -> None:
    """Settle a sibling set under insertion pressure, then store the result.

    Three forces: separation where discs overlap, attraction along sibling
    edges, and a spring back to last survey's position. Mass scales with the
    square root of subtree size, so a large package resists being shoved by a
    new file while a small one gives way.
    """
    if len(names) < 2 or len(names) > RELAX_CEILING:
        return

    position = np.array([atlas.nodes[n].local for n in names], dtype=float)
    anchor = position.copy()
    radius = np.array([atlas.nodes[n].radius for n in names], dtype=float)
    fresh = np.array([atlas.nodes[n].first_seen == stamp for n in names])
    mass = np.sqrt(np.array([max(tree[n].weight, 1.0) for n in names]))
    mobility = (mass.mean() / mass) ** 0.5
    rows, cols, link_w = _link_arrays(names, links)
    hold = np.where(fresh, 0.0, 0.14)[:, None]

    for _ in range(RELAX_STEPS):
        delta = position[:, None, :] - position[None, :, :]
        distance = np.linalg.norm(delta, axis=2)
        np.fill_diagonal(distance, np.inf)
        overlap = np.clip(radius[:, None] + radius[None, :] + pad - distance, 0.0, None)
        separation = np.einsum("ij,ijk->ik", overlap * 0.5,
                               delta / np.maximum(distance, 1e-9)[:, :, None])

        attraction = np.zeros_like(position)
        if rows.size:
            span = position[cols] - position[rows]
            force = span * (link_w * 0.012)[:, None]
            np.add.at(attraction, rows, force)
            np.add.at(attraction, cols, -force)

        position += (separation * mobility[:, None] + attraction
                     + (anchor - position) * hold) * 0.5

        # Cap drift so no landform crosses the sheet in a single survey.
        drift = position - anchor
        magnitude = np.linalg.norm(drift, axis=1, keepdims=True)
        cap = np.minimum(DRIFT_BUDGET * mobility, radius * DRIFT_CEILING)[:, None]
        position = anchor + drift * np.minimum(1.0, cap / np.maximum(magnitude, 1e-9))

    for name, spot in zip(names, position):
        atlas.nodes[name].local = (float(spot[0]), float(spot[1]))


def pack_children(parent: str, children: list[str], tree: dict[str, TreeNode],
                  graph: CodeGraph, atlas: Atlas, unit: float,
                  stamp: str, stretch: float = 1.0) -> None:
    """Assign local positions to any child that does not already have one.

    Placed children are never moved. New ones are inserted largest-first into the
    first free spot on an outward spiral from their dependency centroid, so the
    package grows at its rim the way a continent accretes.
    """
    radii = {c: disc_radius(tree[c].weight, unit) for c in children}
    links = sibling_edges(graph, parent, set(children))

    placed: list[tuple[float, float, float]] = []
    placed_pos: dict[str, tuple[float, float]] = {}
    pending: list[str] = []
    for child in children:
        node = atlas.nodes.get(child)
        if node is None:
            pending.append(child)
            continue
        node.radius = max(node.radius, radii[child])
        node.last_seen = stamp
        placed.append((node.local[0], node.local[1], node.radius))
        placed_pos[child] = node.local

    pad = unit * 0.35
    pending.sort(key=lambda c: -tree[c].weight)
    for child in pending:
        radius = radii[child]
        target = seed_target(child, radii, links, placed_pos)
        step = max(radius * 1.6, unit * 1.2)
        spot = next((s for s in candidate_ring(target, step, child)
                     if fits(s, radius, placed, pad)), None)
        spot = spot or (target[0] + step * 8, target[1])
        spot = (spot[0] * stretch, spot[1])
        atlas.nodes[child] = Node(path=child, local=spot, radius=radius,
                                  first_seen=stamp, last_seen=stamp)
        placed.append((spot[0], spot[1], radius))
        placed_pos[child] = spot

    if pending:
        # Only settle when something new arrived; a quiet package stays put.
        relax(children, atlas, tree, links, stamp, pad)
        placed = [(atlas.nodes[c].local[0], atlas.nodes[c].local[1], radii[c])
                  for c in children]

    extent = max((math.hypot(x, y) + r for x, y, r in placed), default=unit)
    own = atlas.nodes.get(parent)
    if own:
        own.radius = max(own.radius, extent * 1.04)


def assign_positions(graph: CodeGraph, atlas: Atlas, stamp: str,
                     unit: float = 1.0, aspect: float = 16 / 9) -> dict[str, tuple[float, float]]:
    """Lay out the whole tree top-down and return absolute module positions."""
    tree = build_tree(graph)
    atlas.nodes.setdefault("", Node(path="", local=(0.0, 0.0), radius=unit,
                                    first_seen=stamp, last_seen=stamp))

    # Root children are stretched horizontally so the landmass fills a wide frame;
    # deeper levels stay circular so individual landforms are not distorted.
    queue = [""]
    while queue:
        parent = queue.pop(0)
        children = tree[parent].children
        if not children:
            continue
        stretch = math.sqrt(aspect) if parent == "" else 1.0
        pack_children(parent, children, tree, graph, atlas, unit, stamp, stretch)
        queue.extend(c for c in children if tree[c].children)

    for path, node in atlas.nodes.items():
        if path and path not in tree:
            node.tombstone = True

    return {path: atlas.absolute(path) for path in graph.modules}
