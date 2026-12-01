# topocode

Renders a codebase as a topographic map, and its git history as terraforming. Run it on a schedule and the series becomes an animation: mountains rise where code is written, canyons open where it is deleted, and the continent keeps its geography from one survey to the next.

`DESIGN.md` has the full procedure and the reasoning behind each mapping. The short version:

| Map feature | Code quantity |
|---|---|
| Footprint area | Lines of code — twice the code occupies twice the land |
| Peak elevation | How many modules depend on it, scaled by size |
| Terrain roughness | Branch points per line |
| Ridges and saddles | Import edges, aggregated between packages |
| Canyons, lakes | Code deleted since earlier surveys |
| Rivers | Drainage of the synthesized terrain — emergent, never drawn |

## Use

```bash
uv run --with numpy --with scipy --with matplotlib --with pillow \
  python -m topocode <command> --config projects/example.toml
```

```
init <name> <root>   write a project config
map                  map the current checkout
history              replay git history into a series of sheets
artifact             package that series into a self-hosted viewer page
animate              assemble rendered sheets into a GIF or MP4
```

`artifact` emits a directory holding one HTML page and one image per survey, with a timeline scrubber and a log of what changed each period. It has no backend and no external calls, so it can be opened from disk, dropped on a static host, or published anywhere private.

A new project needs a config and nothing else:

```bash
python -m topocode init myservice ~/Work/myservice
python -m topocode history --config projects/myservice.toml --every 14
python -m topocode artifact --config projects/myservice.toml
```

`--quality draft|standard|high` trades render time against terrain detail. `--theme blueprint|usgs` switches between the dark sheet and a paper one.

## How a series stays coherent

Three things persist between runs, in `atlases/<project>/`; everything else is recomputed from the current code.

- **Positions.** Assigned once and kept. The layout is elastic rather than frozen: each node keeps a spring to where it was, a new module wedges in among whatever it depends on, and its neighbours give way — heavier packages less than light ones. Displacement is capped per run, so a massif drifts over months instead of jumping between frames.
- **Scars.** Where code disappears, a depression is cut into a persistent raster and subtracted before erosion runs. Hydrology then acts on it: it fills as a lake, or breaches its rim and incises an outflow canyon. Nothing draws a canyon; the same code that carves every other valley carves this one. Scars heal slowly, so an old deletion softens into a valley while a recent one is a raw gash.
- **World bounds and camera.** The world is fixed by a calibration pass against the project's final snapshot. The camera only ever widens, so land fills the sheet at every point in the timeline and the animation never appears to zoom back in.

Erosion itself is deliberately **not** carried between runs — a weekly series would grind the world flat by December. History lives in the atlas, not in the heightfield. The same commit always produces the same map.

## Scope

Only first-party source is mapped. Documentation, data files, vendored dependencies and generated code are excluded by default — a migration directory of hundreds of machine-written files would otherwise render as a large inert plateau. Tests are hand-written code and are included as their own region; `--no-tests` drops them.

## Other languages

Extraction is the only language-specific stage. An analyzer takes a file list and returns modules with metrics plus edges; everything downstream works on the generic graph in `model.py`. `extract/python_ast.py` is the reference implementation.

## Tests

```bash
uv run --with numpy --with scipy --with matplotlib --with pillow --with pytest \
  python -m pytest tests/ -q
```
