"""Tests for the properties the map series depends on.

The emphasis is on invariants that a reader of the maps would be misled by if
they broke: stable positions, monotonic land area, deletions cutting down.
"""
from __future__ import annotations

import numpy as np
import pytest

from topocode.atlas import Atlas
from topocode.extract.python_ast import PythonAnalyzer, count_metrics, resolve
from topocode.hydrology import fill_depressions
from topocode.layout import assign_positions, disc_radius
from topocode.model import CodeGraph, Module
from topocode.terrain import (SOFT_MAX_P, World, continental_swell, measure_extent,
                              organic_distance)

import ast


def graph_of(sizes: dict[str, int], edges=()) -> CodeGraph:
    graph = CodeGraph(modules={p: Module(path=p, loc=n) for p, n in sizes.items()})
    for src, dst, weight in edges:
        graph.add_edge(src, dst, weight)
    graph.compute_degrees()
    return graph


class TestSizeMapping:
    def test_area_is_proportional_to_code(self):
        """Radius scales as sqrt(LOC), so area scales linearly with it."""
        small, large = disc_radius(100, 1.0), disc_radius(400, 1.0)
        assert large / small == pytest.approx(2.0)

    def test_extent_ignores_a_far_outlier(self):
        """One stray module must not set the scale of the whole sheet."""
        positions = {f"m{i}": (float(i), 0.0) for i in range(100)}
        positions["stray"] = (50_000.0, 0.0)
        radii = {name: 1.0 for name in positions}
        weights = {name: 1000 for name in positions}
        weights["stray"] = 1
        assert measure_extent(positions, radii, (16, 9), weights) < 1000


class TestTerrain:
    def test_overlapping_landforms_merge_rather_than_stack(self):
        """Soft maximum keeps a crowded package from becoming a tower."""
        a, b = 300.0, 260.0
        merged = (a ** SOFT_MAX_P + b ** SOFT_MAX_P) ** (1 / SOFT_MAX_P)
        assert max(a, b) < merged < a + b

    def test_landforms_are_not_circular(self):
        """A perfectly round hill is the tell of a generated heightfield."""
        offsets = np.array([[-10.0, 0.0, 10.0, 0.0]])
        across = np.array([[0.0, 10.0, 0.0, -10.0]])
        distances = organic_distance(offsets, across, 10.0, "pkg/thing.py")
        assert distances.std() > 0.05

    def test_swell_does_not_depend_on_the_frame_maximum(self):
        """Land area must track code volume, not relative density.

        Normalising by the frame maximum made a busy region drown the periphery,
        so a snapshot could gain code and lose coastline.
        """
        field = np.zeros((64, 64), dtype=np.float32)
        field[32, 32] = 400.0
        modest = continental_swell(field.copy(), 64)
        field[10, 10] = 4000.0
        with_a_spike = continental_swell(field, 64)
        assert with_a_spike[32, 32] >= modest[32, 32] - 1e-5


class TestLayoutStability:
    def test_existing_modules_barely_move_when_a_sibling_arrives(self):
        """The whole point of the atlas: a massif keeps its place."""
        atlas = Atlas(project="t")
        first = graph_of({f"pkg/m{i}.py": 200 for i in range(6)})
        before = assign_positions(first, atlas, stamp="2026-01-01")

        grown = graph_of({**{f"pkg/m{i}.py": 200 for i in range(6)},
                          "pkg/new.py": 900})
        after = assign_positions(grown, atlas, stamp="2026-02-01")

        moved = [np.hypot(after[p][0] - before[p][0], after[p][1] - before[p][1])
                 for p in before]
        assert max(moved) < disc_radius(200, 1.0)

    def test_a_deleted_module_keeps_its_place(self):
        atlas = Atlas(project="t")
        assign_positions(graph_of({"pkg/gone.py": 300, "pkg/stays.py": 300}),
                         atlas, stamp="2026-01-01")
        where = atlas.absolute("pkg/gone.py")
        assign_positions(graph_of({"pkg/stays.py": 300}), atlas, stamp="2026-02-01")
        assert atlas.nodes["pkg/gone.py"].tombstone
        assert atlas.absolute("pkg/gone.py") == where


class TestDeletionAndWater:
    def test_deltas_report_a_removed_module_as_a_loss(self):
        atlas = Atlas(project="t", sizes={"a.py": 500, "b.py": 100})
        deltas = atlas.deltas({"b.py": 100})
        assert deltas == {"a.py": -500}

    def test_depression_filling_removes_pits(self):
        terrain = np.ones((32, 32), dtype=np.float32) * 100.0
        terrain[16, 16] = 10.0
        filled = fill_depressions(terrain)
        assert filled[16, 16] > terrain[16, 16]
        assert filled.min() >= terrain.min()


class TestExtraction:
    def test_metrics_exclude_blanks_comments_and_docstrings(self):
        source = '"""Doc."""\n\n# comment\nx = 1\nif x:\n    y = 2\n'
        loc, defs, complexity = count_metrics(source, ast.parse(source))
        assert loc == 3           # x = 1, if x:, y = 2
        assert complexity == 1    # the single branch
        assert defs == 0

    def test_imports_resolve_to_the_longest_matching_module(self):
        index = {"app.lib": "app/lib/__init__.py", "app.lib.pay": "app/lib/pay.py"}
        assert resolve(index, "app.lib.pay") == "app/lib/pay.py"
        assert resolve(index, "app.lib.pay.charge") == "app/lib/pay.py"
        assert resolve(index, "requests") is None

    def test_analyzer_links_modules_it_can_see(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "core.py").write_text("def run():\n    return 1\n")
        (tmp_path / "pkg" / "app.py").write_text(
            "from pkg.core import run\n\ndef go():\n    return run()\n")
        graph = PythonAnalyzer().analyze(tmp_path, ["pkg/core.py", "pkg/app.py"], min_loc=1)
        assert ("pkg/app.py", "pkg/core.py") in graph.edges
        assert graph.modules["pkg/core.py"].fan_in == 1


class TestErosionStability:
    def test_strong_diffusion_does_not_diverge(self):
        """An explicit Laplacian is unstable above 0.25; creep is sub-stepped.

        When it diverged the whole sheet came out empty, with no error raised
        anywhere along the way.
        """
        from topocode.erosion import erode, hillslope_diffusion

        rough = np.zeros((48, 48), dtype=np.float32)
        rough[24, 24] = 500.0
        smoothed = hillslope_diffusion(rough, rate=0.9)
        assert np.isfinite(smoothed).all()
        assert smoothed.max() < rough.max()

        result = erode(rough, iterations=4, diffusion=0.9)
        assert np.isfinite(result["height"]).all()


class TestIncrementalSurveys:
    def test_already_surveyed_reads_revisions_from_the_manifest(self, tmp_path):
        """A fortnightly run must render one sheet, not replay the history."""
        import json
        from topocode.cli import already_surveyed
        from topocode.config import Config

        config = Config(name="p", root=tmp_path, state_dir=tmp_path / "state")
        config.atlas_dir.mkdir(parents=True)
        (config.atlas_dir / "manifest.json").write_text(json.dumps({"frames": [
            {"rev": "aaa", "date": "2026-01-01"}, {"rev": "bbb", "date": "2026-01-15"}]}))
        assert set(already_surveyed(config)) == {"aaa", "bbb"}

    def test_no_manifest_means_nothing_surveyed(self, tmp_path):
        from topocode.cli import already_surveyed
        from topocode.config import Config
        assert already_surveyed(Config(name="p", root=tmp_path,
                                       state_dir=tmp_path / "nope")) == {}

    def test_frame_names_follow_the_survey_not_its_position(self):
        """Index-based names repoint every packaged image if one survey moves."""
        from topocode.artifact import frame_name
        taken = set()
        first = frame_name({"date": "2026-02-19"}, taken)
        second = frame_name({"date": "2026-02-19"}, taken)
        assert first == "2026-02-19.webp"
        assert second == "2026-02-19-2.webp"

    def test_packaged_frame_is_reused_until_its_sheet_is_newer(self, tmp_path):
        import os
        from topocode.artifact import _stale
        sheet, packaged = tmp_path / "s.png", tmp_path / "s.webp"
        sheet.write_bytes(b"x")
        packaged.write_bytes(b"y")
        os.utime(sheet, (1, 1))
        os.utime(packaged, (2, 2))
        assert not _stale(sheet, packaged)
        os.utime(sheet, (3, 3))
        assert _stale(sheet, packaged)


class TestSheetMapping:
    def test_a_collarless_sheet_fills_the_frame(self, tmp_path):
        """The viewer places markers from world coordinates, which only works
        if the raster covers the whole image.

        With the collar the axes is shorter than the figure, so imshow's equal
        aspect insets the map about four percent down each side — close enough
        to look right, wrong enough to misplace a flag.
        """
        import numpy as np
        from PIL import Image
        from topocode.hydrology import drainage
        from topocode.render import draw

        land = np.full((90, 160), 300.0, dtype=np.float32)
        water = drainage(land)
        meta = {"title": "t", "subtitle": "s", "date": "d", "census": "c"}

        def land_span(collar: bool) -> float:
            out = tmp_path / f"collar-{collar}.png"
            draw(land, water, [], meta, out, collar=collar, dpi=40, aspect=(16, 9))
            with Image.open(out) as sheet:
                frame = np.asarray(sheet.convert("L"), dtype=float)
            row = frame[frame.shape[0] // 2]
            lit = np.flatnonzero(row > 18)          # land is tinted above the page ground
            return (lit.max() - lit.min() + 1) / len(row) if lit.size else 0.0

        assert land_span(collar=False) > 0.98
        assert land_span(collar=True) < 0.96
