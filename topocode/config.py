"""Project configuration: what to map, how finely, and in what style.

Defaults exclude anything not hand-written first-party source, because generated
code and vendored dependencies add large inert landmasses that never change and
crowd out the parts of the map a reader cares about.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# Directories that are never project code. Matched against any path component.
DEFAULT_EXCLUDE_DIRS = (
    ".git", ".venv", "venv", "env", "node_modules", "site-packages",
    "__pycache__", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "build", "dist", "target", ".eggs", "vendor", "third_party", "migrations",
    "docs", "doc", ".claude", ".github", "htmlcov", ".idea", ".vscode",
)

# Generated or scaffolded code: present in the repo, not written by the team.
DEFAULT_EXCLUDE_GLOBS = (
    "*/alembic/versions/*",     # Alembic writes these; they only ever accumulate
    "*_pb2.py", "*_pb2_grpc.py",
    "*/_version.py", "*/version.py",
)

QUALITY = {
    # grid is the erosion/hydrology raster; render resolution is independent.
    "draft":    {"grid": (640, 360),   "erosion_iters": 8,  "dpi": 110},
    "standard": {"grid": (1024, 576),  "erosion_iters": 26, "dpi": 160},
    "high":     {"grid": (1600, 900),  "erosion_iters": 40, "dpi": 240},
}


@dataclass
class Config:
    name: str
    root: Path
    analyzer: str = "python"
    include_tests: bool = True
    exclude_dirs: tuple[str, ...] = DEFAULT_EXCLUDE_DIRS
    exclude_globs: tuple[str, ...] = DEFAULT_EXCLUDE_GLOBS
    min_loc: int = 8                 # below this a file is a rock, not a landform
    quality: str = "standard"
    theme: str = "blueprint"
    aspect: tuple[int, int] = (16, 9)
    contour_interval: float = 25.0   # metres between minor contours
    index_every: int = 5             # heavier labelled contour every Nth
    sea_level: float = 0.0
    # Rivers are drainage of the synthesized surface. They read as cartography
    # but encode no property of the code, and a reader will reasonably assume
    # they mean data or call flow. Off unless a project wants the texture.
    draw_rivers: bool = False
    # "sheet" prints place names into the raster, which is what a standalone map
    # needs. "viewer" leaves them out so the page can draw them as live text —
    # zooming then magnifies the terrain without magnifying the lettering.
    label_mode: str = "sheet"
    scar_healing: float = 0.90       # scar depth retained per run
    # Calibration lays the final snapshot out in one pass, but a replay builds
    # it up incrementally and sprawls further, so the world has to allow for
    # more than the calibrated extent or the camera clamps and crops.
    world_headroom: float = 1.80
    # Per-project map state. Relative to the working directory by default so
    # the tool never writes into its own checkout; point it somewhere private
    # when the codebase is.
    state_dir: Path = field(default_factory=lambda: Path("atlases"))

    @property
    def grid(self) -> tuple[int, int]:
        return QUALITY[self.quality]["grid"]

    @property
    def erosion_iters(self) -> int:
        return QUALITY[self.quality]["erosion_iters"]

    @property
    def dpi(self) -> int:
        return QUALITY[self.quality]["dpi"]

    @property
    def atlas_dir(self) -> Path:
        return self.state_dir / self.name

    @classmethod
    def load(cls, path: Path) -> "Config":
        data = tomllib.loads(Path(path).read_text())
        project = data.get("project", {})
        project["root"] = Path(project["root"]).expanduser()
        for key in ("exclude_dirs", "exclude_globs"):
            if key in project:
                project[key] = tuple(project[key])
        if "state_dir" in project:
            project["state_dir"] = Path(project["state_dir"]).expanduser()
        if "aspect" in project:
            project["aspect"] = tuple(project["aspect"])
        return cls(**project)
