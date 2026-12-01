"""Command line: build one map, replay a history, assemble an animation."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from . import scars
from .artifact import build as build_artifact
from .atlas import Atlas
from .config import Config
from .erosion import erode, erodibility_field
from .extract import ANALYZERS, list_files, list_snapshots, materialize
from .layout import assign_positions, build_tree, disc_radius
from .model import CodeGraph
from .narrative import shape_note, structural_events, summarize
from .render import draw
from .terrain import (KERNEL_SPREAD, apply_relief, measure_extent,
                      synthesize, world_frame)

LAYOUT_UNIT = 1.0


def analyze(config: Config, root: Path, label: str, when: str) -> CodeGraph:
    analyzer = ANALYZERS[config.analyzer]()
    files = list_files(root, analyzer.extensions, config.exclude_dirs,
                       config.exclude_globs, config.include_tests)
    graph = analyzer.analyze(root, files, config.min_loc)
    graph.label, graph.when = label, when
    return graph


def calibrate_world(config: Config, root: Path) -> float:
    """Size the world from the project's final extent, using a throwaway atlas.

    Without this the world is fixed from the oldest snapshot, and a replay has to
    re-project every few frames as the project grows — which makes the series
    jump. Calibrating forward means early frames are a small island in a wide
    ocean that grows into the sheet, which is the story worth showing anyway.
    """
    graph = analyze(config, root, "calibration", "")
    scratch = Atlas(project=config.name)
    assign_positions(graph, scratch, stamp="", unit=LAYOUT_UNIT,
                     aspect=config.aspect[0] / config.aspect[1])
    tree = build_tree(graph)
    land = {p: scratch.absolute(p) for p, node in tree.items() if p and node.is_leaf}
    radii = {p: disc_radius(tree[p].weight, LAYOUT_UNIT) * KERNEL_SPREAD for p in land}
    volumes = {p: graph.modules[p].loc for p in land}
    return measure_extent(land, radii, config.grid, volumes) * config.world_headroom


def deconflict(labels: list, world, min_gap: float = 46.0) -> list:
    """Drop labels that would collide, keeping the more prominent one.

    A sheet that prints every name is unreadable; cartographers drop type rather
    than shrink it.
    """
    kept: list = []
    for text, spot, size, weight in sorted(labels, key=lambda l: -l[2]):
        here = world.to_pixels(*spot)
        gap = min_gap * (0.45 + size / 14.0)
        if any(math.hypot(here[0] - kx, here[1] - ky) < gap
               for _, _, (kx, ky), _, _ in kept):
            continue
        kept.append((text, spot, here, size, weight))
    return kept


def build_labels(graph: CodeGraph, atlas: Atlas, world, centrality: dict) -> list:
    """Name the regions, then the highest peaks, and nothing else.

    A topographic sheet labels what a reader navigates by. Labelling every module
    would bury the map in type.
    """
    tree = build_tree(graph)
    total = max(graph.total_loc, 1)
    labels = []

    for path, node in tree.items():
        depth = len(path.split("/")) if path else 0
        share = node.weight / total
        if not path or node.is_leaf or depth > 2 or share < 0.012:
            continue
        size, weight = (13.5, "bold") if depth == 1 else (9.0, "normal")
        labels.append((path.split("/")[-1], atlas.absolute(path), size, weight))

    peaks = sorted(graph.modules.values(),
                   key=lambda m: -(m.loc * (0.35 + 0.65 * centrality.get(m.path, 0))))
    for module in peaks[:14]:
        name = module.path.split("/")[-1].removesuffix(".py")
        labels.append((name, atlas.absolute(module.path), 6.2, "normal"))
    return deconflict(labels, world)


def build_map(config: Config, root: Path, label: str, when: str, out_path: Path,
              advance_state: bool = True, calibrated: float = 0.0) -> dict:
    """One snapshot to one sheet. Returns a census of what was mapped."""
    started = time.time()
    graph = analyze(config, root, label, when)
    atlas = Atlas.load(config.atlas_dir, config.name)
    if atlas.world <= 0 and calibrated:
        atlas.world = calibrated

    positions = assign_positions(graph, atlas, stamp=when, unit=LAYOUT_UNIT,
                                 aspect=config.aspect[0] / config.aspect[1])
    fields = synthesize(graph, positions, atlas, config.grid, config.world_headroom,
                        LAYOUT_UNIT, seed=abs(hash(config.name)) % (2 ** 31))

    current = {path: m.loc for path, m in graph.modules.items()}
    deltas = atlas.deltas(current)
    stored = world_frame(atlas)
    scar_field = scars.update(atlas, deltas, stored, LAYOUT_UNIT, config.scar_healing)
    in_view = scars.sample_into(scar_field, stored, fields["world"])

    height = apply_relief(fields, in_view, config.sea_level)
    # Ground with no code in it resists erosion, so the empty skirt does not
    # develop a corrugation of identical rills.
    resistance = erodibility_field(fields["rough"], base=0.062)
    result = erode(height, config.erosion_iters, config.sea_level, resistance)

    lost = sum(-d for d in deltas.values() if d < 0)
    gained = sum(d for d in deltas.values() if d > 0)
    meta = {
        "title": f"{config.name} — code topography",
        "subtitle": f"contour interval {config.contour_interval:g} m   ·   "
                    f"elevation = size x dependents   ·   area = lines of code",
        "date": when[:10],
        "census": f"{len(graph.modules):,} modules   ·   {graph.total_loc:,} lines   ·   "
                  f"+{gained:,} / -{lost:,} since last survey",
    }
    labels = build_labels(graph, atlas, fields["world"], fields["centrality"])
    printed = [(t, px, size, weight) for t, _, px, size, weight in labels] \
        if config.label_mode == "sheet" else []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    draw(result["height"], result["water"], printed, meta, out_path,
         settled=fields["base"], scars=in_view, draw_rivers=config.draw_rivers,
         collar=config.label_mode == "sheet",
         theme_name=config.theme, sea_level=config.sea_level,
         interval=config.contour_interval, index_every=config.index_every,
         aspect=config.aspect, dpi=config.dpi)

    census = {**graph.summary(), "lost": lost, "gained": gained,
              "seconds": round(time.time() - started, 1), "sheet": str(out_path),
              "camera": round(atlas.camera, 2), "world": round(atlas.world, 2),
              "events": structural_events(deltas, atlas, when),
              "note": shape_note({"gained": gained, "lost": lost}, deltas),
              "labels": [{"t": t, "x": round(wx, 1), "y": round(wy, 1),
                          "s": size, "b": int(weight == "bold")}
                         for t, (wx, wy), _, size, weight in labels]}
    if advance_state:
        atlas.sizes = current
        atlas.runs.append(census)
        atlas.save(config.atlas_dir)
    return census


def cmd_map(args) -> None:
    config = Config.load(Path(args.config))
    _apply_overrides(config, args)
    out = Path(args.out) if args.out else config.atlas_dir / "sheets" / "latest.png"
    when = subprocess.run(("git", "-C", str(config.root), "log", "-1", "--format=%cI"),
                          capture_output=True, text=True).stdout.strip() or "HEAD"
    census = build_map(config, config.root, "HEAD", when, out)
    print(json.dumps(census, indent=1))


def window_activity(root: Path, previous: str | None, rev: str) -> int:
    """How many commits landed in this window. A count, never their contents."""
    span = f"{previous}..{rev}" if previous else rev
    try:
        done = subprocess.run(("git", "-C", str(root), "rev-list", "--count",
                               "--no-merges", span),
                              capture_output=True, text=True, check=True)
        return int(done.stdout.strip() or 0)
    except (subprocess.CalledProcessError, ValueError):
        return 0


def already_surveyed(config: Config) -> dict[str, dict]:
    """Surveys recorded by an earlier run, keyed by revision.

    A fortnightly cadence means one new sheet per run. Re-rendering the whole
    history each time costs an hour and produces identical output, because the
    map is a deterministic function of the code plus the atlas.
    """
    manifest = config.atlas_dir / "manifest.json"
    if not manifest.exists():
        return {}
    frames = json.loads(manifest.read_text()).get("frames", [])
    return {f["rev"]: f for f in frames if f.get("rev")}


def cmd_history(args) -> None:
    config = Config.load(Path(args.config))
    _apply_overrides(config, args)
    snapshots = list_snapshots(config.root, args.since, args.every, args.limit)
    if not snapshots:
        raise SystemExit("no commits matched")

    sheets = config.atlas_dir / "sheets"
    print(f"{len(snapshots)} snapshots from {snapshots[0].when:%Y-%m-%d} "
          f"to {snapshots[-1].when:%Y-%m-%d}")
    if args.fresh:
        shutil.rmtree(config.atlas_dir, ignore_errors=True)

    surveyed = already_surveyed(config)
    outstanding = [s for s in snapshots if s.rev not in surveyed]
    print(f"{len(surveyed)} already surveyed · {len(outstanding)} to render")
    if not outstanding:
        print("nothing new since the last survey")
        return

    world_size = 0.0
    if not surveyed:
        print("calibrating world extent against the final snapshot...")
        with tempfile.TemporaryDirectory(prefix="topocode-cal-") as tmp:
            final = materialize(config.root, snapshots[-1].rev, Path(tmp) / "src")
            world_size = calibrate_world(config, final)
        print(f"  world half-height {world_size:.0f} units")

    # Replayed forward: the atlas is path-dependent, so positions must be
    # assigned in the order the code actually appeared.
    manifest, previous = [], None
    for number, snap in enumerate(snapshots, start=1):
        done = surveyed.get(snap.rev)
        if done:
            # The atlas already carries this survey's effect, so replaying it
            # would both waste the render and advance the state twice.
            manifest.append({**done, "index": number - 1})
            previous = snap.rev
            continue

        activity = window_activity(config.root, previous, snap.rev)
        with tempfile.TemporaryDirectory(prefix="topocode-") as tmp:
            work = materialize(config.root, snap.rev, Path(tmp) / "src")
            out = sheets / f"frame_{number:04d}_{snap.when:%Y%m%d}.png"
            census = build_map(config, work, snap.rev, snap.when.isoformat(), out,
                               calibrated=world_size)
        manifest.append({
            "index": number - 1, "date": f"{snap.when:%Y-%m-%d}", "rev": snap.rev,
            "sheet": out.name, "modules": census["modules"], "loc": census["loc"],
            "gained": census["gained"], "lost": census["lost"],
            "events": census["events"], "commit_count": activity,
            "camera": census["camera"], "labels": census["labels"],
            "note": census["note"],
            "headline": summarize(census["events"], census),
        })
        previous = snap.rev
        print(f"  [{number:>3}/{len(snapshots)}] {snap.when:%Y-%m-%d}  "
              f"{census['modules']:>5} modules  {census['loc']:>8,} loc  "
              f"{census['seconds']:>5}s  {census['events'][:1]}")

    (config.atlas_dir / "manifest.json").write_text(json.dumps(
        {"project": config.name, "frames": manifest}, indent=1))
    print(f"wrote {config.atlas_dir / 'manifest.json'}")


def cmd_animate(args) -> None:
    config = Config.load(Path(args.config))
    sheets = sorted((config.atlas_dir / "sheets").glob("frame_*.png"))
    if not sheets:
        raise SystemExit("no frames; run `topocode history` first")
    out = Path(args.out) if args.out else config.atlas_dir / f"{config.name}.gif"
    _assemble(sheets, out, args.fps, args.width)
    print(f"{len(sheets)} frames -> {out}")


def _assemble(frames: list[Path], out: Path, fps: int, width: int) -> None:
    """ffmpeg with a generated palette; GIF default palettes band these maps badly."""
    listing = out.parent / "_frames.txt"
    listing.write_text("".join(f"file '{f}'\n" for f in frames))
    scale = f"scale={width}:-1:flags=lanczos"
    common = ("-f", "concat", "-safe", "0", "-r", str(fps), "-i", str(listing))
    if out.suffix == ".gif":
        subprocess.run(("ffmpeg", "-y", *common, "-vf",
                        f"{scale},split[a][b];[a]palettegen=stats_mode=diff[p];"
                        f"[b][p]paletteuse=dither=bayer:bayer_scale=3",
                        str(out)), check=True, capture_output=True)
    else:
        subprocess.run(("ffmpeg", "-y", *common, "-vf", scale, "-pix_fmt", "yuv420p",
                        "-crf", "18", str(out)), check=True, capture_output=True)
    listing.unlink()


def cmd_artifact(args) -> None:
    config = Config.load(Path(args.config))
    manifest = config.atlas_dir / "manifest.json"
    if not manifest.exists():
        raise SystemExit("no manifest; run `topocode history` first")
    out = Path(args.out) if args.out else config.atlas_dir / "viewer"
    report = build_artifact(manifest, config.atlas_dir / "sheets", out,
                            width=args.width, quality=args.quality,
                            rebuild=args.rebuild)
    print(json.dumps({**report,
                      "images_mb": round(report["images_bytes"] / 1e6, 1),
                      "page_kb": round(report["page_bytes"] / 1e3, 1)}, indent=1))


def cmd_init(args) -> None:
    root = Path(args.root).expanduser().resolve()
    path = Path(args.out or f"projects/{args.name}.toml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'[project]\nname = "{args.name}"\nroot = "{root}"\nanalyzer = "python"\n'
        f'include_tests = true\nquality = "standard"\ntheme = "blueprint"\n'
        f'min_loc = 8\ncontour_interval = 25.0\n')
    print(f"wrote {path}")


def _apply_overrides(config: Config, args) -> None:
    for field in ("quality", "theme"):
        if getattr(args, field, None):
            setattr(config, field, getattr(args, field))
    if getattr(args, "no_tests", False):
        config.include_tests = False


def main() -> None:
    parser = argparse.ArgumentParser(prog="topocode", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", required=True)
    common.add_argument("--quality", choices=("draft", "standard", "high"))
    common.add_argument("--theme", choices=("blueprint", "usgs"))
    common.add_argument("--no-tests", action="store_true",
                        help="leave test code out of the map")

    one = sub.add_parser("map", parents=[common], help="map the current checkout")
    one.add_argument("--out")
    one.set_defaults(func=cmd_map)

    hist = sub.add_parser("history", parents=[common], help="replay git history")
    hist.add_argument("--since", default=None)
    hist.add_argument("--every", type=int, default=30, help="days between frames")
    hist.add_argument("--limit", type=int, default=None)
    hist.add_argument("--fresh", action="store_true", help="discard existing atlas")
    hist.set_defaults(func=cmd_history)

    anim = sub.add_parser("animate", help="assemble rendered frames")
    anim.add_argument("--config", required=True)
    anim.add_argument("--out")
    anim.add_argument("--fps", type=int, default=6)
    anim.add_argument("--width", type=int, default=1600)
    anim.set_defaults(func=cmd_animate)

    art = sub.add_parser("artifact", help="package the history into a shareable viewer")
    art.add_argument("--config", required=True)
    art.add_argument("--out")
    art.add_argument("--width", type=int, default=2000)
    art.add_argument("--quality", type=int, default=80)
    art.add_argument("--rebuild", action="store_true",
                     help="re-encode every frame instead of reusing packaged ones")
    art.set_defaults(func=cmd_artifact)

    new = sub.add_parser("init", help="write a project config")
    new.add_argument("name")
    new.add_argument("root")
    new.add_argument("--out")
    new.set_defaults(func=cmd_init)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
