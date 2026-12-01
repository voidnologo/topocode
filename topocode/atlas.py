"""Persistent cartography: the state that makes a series of maps comparable.

Three things survive between runs and nothing else does:

  positions  a node's place on the map, assigned once and never revised
  scars      accumulated damage from code that was deleted
  world      the world-to-pixel mapping, fixed so frames register with each other

Terrain itself is recomputed from current code every run. History lives here,
not in the heightfield, so a long series cannot drift or erode away.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Node:
    """A directory or file with a position that outlives the code it describes."""

    path: str
    local: tuple[float, float]   # offset from parent centre, in world units
    radius: float                # own disc radius, grows but never shrinks
    first_seen: str = ""
    last_seen: str = ""
    tombstone: bool = False      # deleted; position retained so the hole stays put


@dataclass
class Atlas:
    project: str
    world: float = 0.0                       # half-height of the fixed world square
    camera: float = 0.0                      # half-height currently in view; never shrinks
    scar_world: float = 0.0                  # world half-height the scars were stored at
    nodes: dict[str, Node] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)   # previous run's LOC
    runs: list[dict] = field(default_factory=list)
    scars: np.ndarray | None = None
    reprojections: int = 0

    @classmethod
    def load(cls, directory: Path, project: str) -> "Atlas":
        state = directory / "atlas.json"
        if not state.exists():
            return cls(project=project)
        raw = json.loads(state.read_text())
        atlas = cls(
            project=raw.get("project", project),
            world=raw.get("world", 0.0),
            camera=raw.get("camera", 0.0),
            scar_world=raw.get("scar_world", 0.0),
            sizes=raw.get("sizes", {}),
            runs=raw.get("runs", []),
            reprojections=raw.get("reprojections", 0),
            nodes={key: Node(path=v["path"], local=tuple(v["local"]),
                             radius=v["radius"], first_seen=v.get("first_seen", ""),
                             last_seen=v.get("last_seen", ""),
                             tombstone=v.get("tombstone", False))
                   for key, v in raw.get("nodes", {}).items()},
        )
        atlas.scars = cls._load_scars(directory)
        return atlas

    @staticmethod
    def _load_scars(directory: Path) -> np.ndarray | None:
        """Scars are mostly zeros, so they are stored compressed."""
        packed = directory / "scars.npz"
        if packed.exists():
            with np.load(packed) as bundle:
                return bundle["scars"]
        legacy = directory / "scars.npy"
        return np.load(legacy) if legacy.exists() else None

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "project": self.project,
            "world": self.world,
            "camera": self.camera,
            "scar_world": self.scar_world,
            "reprojections": self.reprojections,
            "nodes": {k: {"path": n.path, "local": list(n.local), "radius": n.radius,
                          "first_seen": n.first_seen, "last_seen": n.last_seen,
                          "tombstone": n.tombstone}
                      for k, n in self.nodes.items()},
            "sizes": self.sizes,
            "runs": self.runs[-500:],
        }
        (directory / "atlas.json").write_text(json.dumps(payload, indent=1))
        if self.scars is not None:
            np.savez_compressed(directory / "scars.npz", scars=self.scars)
            (directory / "scars.npy").unlink(missing_ok=True)

    def absolute(self, path: str) -> tuple[float, float]:
        """Sum local offsets from the root down to this node."""
        x = y = 0.0
        parts = path.split("/") if path else []
        for depth in range(len(parts) + 1):
            key = "/".join(parts[:depth])
            node = self.nodes.get(key)
            if node:
                x += node.local[0]
                y += node.local[1]
        return (x, y)

    def deltas(self, current: dict[str, int]) -> dict[str, int]:
        """Per-module LOC change since the previous run; absent means deleted."""
        changed: dict[str, int] = {}
        for path, loc in current.items():
            before = self.sizes.get(path, 0)
            if loc != before:
                changed[path] = loc - before
        for path, before in self.sizes.items():
            if path not in current and before:
                changed[path] = -before
        return changed
