# topocode — design and procedure

A codebase rendered as a topographic map, built so that running it repeatedly over a project's git history produces a coherent time series: the same code yields the same land, growth raises terrain, and deletion carves into it.

## 1. What the map asserts

A reader should be able to look at the map and answer questions they could not answer from a directory listing. The mapping is therefore chosen so each visual channel carries a distinct signal:

| Map feature | Code quantity | Why this pairing |
|---|---|---|
| Horizontal position | Package hierarchy + call graph | Related code is adjacent; the layout is persisted so places keep their identity |
| Footprint area | Lines of code | A cartogram property: twice the code occupies twice the land |
| Peak elevation | Dependents (fan-in), scaled by size | Height answers "what does this project rest on", which area alone cannot say |
| Terrain roughness | Branch density (complexity per line) | Smooth code reads as rolling hills; densely branching code as dissected, rocky ground |
| Ridges and saddles | Import/call edges | Coupled modules are joined by land; uncoupled subsystems are separated by water |
| Canyons, lakes | Code deleted since earlier runs | Persistent scars, so history is visible in the landform |
| Rivers | Drainage of the synthesized terrain | Emergent, not assigned — they reveal the shape of the dependency basin |

The property worth stating plainly: **a module nobody imports is an island.** Connectivity in the map is connectivity in the graph, not a decoration applied afterward.

## 2. Pipeline

```
git snapshot ──▶ extract ──▶ graph ──▶ layout ──▶ synthesis ──▶ erosion ──▶ hydrology ──▶ render
                   │                     ▲             ▲
                   └── metrics           └── atlas ────┘  (persistent: positions, scars, bounds)
```

### 2.1 Extract

Each source file is parsed to an AST. Per module we record:

- `loc` — lines that are neither blank nor comment-only, counted from the AST's source segment rather than by regex
- `defs` — function and class definitions
- `complexity` — branch points (`if`, `for`, `while`, `except`, `with`, boolean operators, comprehensions, `match` cases), a cyclomatic proxy
- `imports` — resolved to internal modules only

Import resolution maps dotted names onto the known module set, handling packages (`pkg/__init__.py`), relative imports, and `from pkg import submodule`. Edge weight is the number of distinct symbols imported, which approximates coupling strength better than a binary edge.

Only first-party code is mapped. Excluded by default: documentation, data and config files, vendored or installed dependencies, and generated code. The last category matters more than it sounds: a database migration directory can hold hundreds of machine-written files that only ever accumulate, and mapping them produces a large inert plateau that crowds out the code a reader cares about. Tests are first-party and are included as their own region; `--no-tests` drops them.

### 2.2 Layout — stability is the hard constraint

A force-directed layout recomputed per run would scramble the map between frames and make the series useless. The layout is therefore **anchored and persisted**.

The module tree is laid out hierarchically. Each internal node owns a disc; its children are packed inside it. Positions are stored as **local offsets from the parent**, so a node's absolute position is the sum of offsets along its path.

- A node that already has a stored position keeps it, unchanged, forever.
- A new node is placed at the location minimizing overlap with placed siblings plus distance to the weighted centroid of its already-placed call-graph neighbours. Only new nodes are then relaxed; placed nodes are frozen.
- A parent's disc radius only grows. Growth adds area at the rim, so existing children never move — the continent accretes outward.
- World bounds are fixed on the first run with headroom (default 2x), so the world-to-pixel mapping is stable. Exceeding them forces a documented re-projection, which is recorded in the run log.

The consequence asked for: the Views massif stays where the Views massif is.

### 2.3 Size mapping — the central analysis

Let `L` be a module's lines of code and `L₀` a reference unit.

**Footprint radius.** Area should be proportional to code volume, which fixes the exponent:

```
area ∝ L      and     area = πr²      ⟹     r = R₀·√(L/L₀)
```

**Peak elevation.** If height also tracked `L`, the map would restate area twice and say nothing new. Height instead carries importance, modulated by size:

```
h = H₀ · (L/L₀)^0.5 · (0.35 + 0.65·ĉ)
```

where `ĉ` is normalized fan-in — the count of distinct internal modules that import this one, log-scaled because dependency counts are heavy-tailed, then mapped to [0,1].

The `0.5` exponent is not arbitrary. With `r ∝ √L` and `h ∝ √L`, the ratio `h/r` is constant, so landforms are **self-similar across scale** — a large module is a large mountain, not a vertical spike. Real terrain has a characteristic slope distribution; matching it is what keeps a synthesized heightfield from looking manufactured. Any exponent above 0.5 makes big modules steepen without bound.

The four combinations are each legible:

| | low fan-in | high fan-in |
|---|---|---|
| **small `L`** | low hill, foothills | sharp spire — small and depended upon |
| **large `L`** | broad mesa or plateau — bulk, peripheral | high massif — the core |

**Roughness.** Noise amplitude scales with branch density `complexity/L`, so the texture of the ground reports how convoluted the code is, independently of how much of it there is.

### 2.4 Synthesis

Each module contributes a compact radial kernel `h·(1-t²)²` for `t = d/r < 1`. Kernels combine by **p-norm soft maximum**:

```
H = ( Σᵢ hᵢᵖ )^(1/p)        p ≈ 3.5
```

Summation would stack overlapping modules into implausible towers. Soft maximum merges neighbours into a massif slightly higher than its tallest member, which is how ranges actually accumulate. It is also order-independent and fully vectorized, so the result does not depend on module iteration order — a determinism requirement for the series.

Each import edge adds a ridge kernel along the segment joining its endpoints, with height proportional to the lower endpoint's peak times a function of edge weight. Strong coupling yields a high saddle; weak coupling a low isthmus; absence yields open water. Sea level is a fixed absolute elevation, so coastlines are comparable between frames.

Fractal noise is added last, with amplitude modulated by the local roughness field and by elevation.

### 2.5 Erosion and hydrology

Erosion is recomputed from scratch each run and is **not** accumulated — otherwise 52 weekly frames would erode the world flat. History lives in the atlas, not in the heightfield.

1. **Depression filling** — Planchon-Darboux, vectorized. Fill depth is retained: that is where lakes sit.
2. **D8 flow routing** on the filled surface, then flow accumulation over cells sorted by descending elevation.
3. **Stream-power incision** — `dh = −K·Aᵐ·Sⁿ` with `m=0.5, n=1`, the standard landscape-evolution law. This is what produces dendritic valley networks; nothing else makes a heightfield read as real land.
4. **Hillslope diffusion** — `dh = D·∇²h`, which rounds ridges and builds talus slopes.

Rivers are drawn where accumulation crosses a threshold, with width `∝ √A`. They are emergent, never authored.

### 2.6 Deletion as geology

Per run, for each module, `ΔL = L_now − L_prev`. Where `ΔL < 0`, a negative kernel is deposited into a persistent `scars` raster with depth and radius `∝ √|ΔL|`. Deleted modules keep their atlas position permanently as tombstones, so the hole does not wander.

Scars are subtracted before erosion, which means hydrology acts on them: a scar becomes a closed basin that fills as a **lake**, or breaches its rim and incises an **outflow canyon**. The canyon is not drawn — it is carved, by the same code that carves every other valley.

Scars heal at a configurable rate per run (default 0.94), so an old deletion softens into a valley while a recent one is a raw gash. Code that grows back raises terrain over its scar and the canyon fills.

## 3. Running a series

`topocode history` walks commits at a fixed interval, materializes each with `git archive` into a temp directory (the working tree is never touched), and replays them **forward in chronological order** so the atlas and scars accumulate correctly. Frames are then assembled into a GIF or MP4.

Replaying forward matters: the atlas is path-dependent. Rendering 2024 before 2023 would assign positions in the wrong order and the series would not be coherent.

## 4. Determinism

Every random draw is seeded from `hash(project_name) + a fixed constant`. The same commit always produces the same map. Frame-to-frame differences are therefore attributable to code changes, never to sampling.

## 5. Extending to other projects

Extraction is the only language-specific stage, behind an `Analyzer` interface: given a file list, return modules with metrics and edges. Everything downstream operates on the generic graph. A project is configured by a small TOML file naming its roots, excludes and analyzer.
