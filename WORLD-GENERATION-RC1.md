# World generation and streamed terrain

**Engine-independent design specification · Single-player game**

Build a 1,024 × 1,024 km world with varied, believable landscapes. Simulate geology and drainage offline, then generate terrain deterministically as the player moves. Use multiple levels of detail (LOD) to support distant mountain views and 10 cm ground sample spacing near the player. Favor recognizable landforms, consistent rivers and enjoyable travel over physical accuracy.

**Start with milestone M0.** Build a command-line tool that compares three ways of fitting terrain into a 64 × 64 km map. Generate the test terrain locally. No existing code, game engine, terrain dataset or third-party simulation library is required. The implementation language is open.

1. Follow [section 2](#2-density-pilot) to generate test inputs, transform the terrain and measure routes.
2. Deliver a reproducible command, side-by-side maps, elevation profiles, route statistics and automated checks. Include instructions for running the tool and tests from a clean checkout.
3. Use the synthetic terrain to verify the tool. Choose geographic compression at M4 using representative landscapes and a 256 km validation build. The [delivery plan](#9-delivery-plan) defines the milestones from M0 through M8.

**Reading the numbers.** C is the ratio of source width to playable width. V multiplies elevations relative to sea level. The 4× examples show how a 4,096 km source region fits into the target world. Test C = 1, 2 and 4 before selecting a production setting. Performance and storage figures are design targets or calculated capacities.

[Scope](#1-scope) · [Density pilot](#2-density-pilot) · [Offline simulation](#3-offline-simulation) · [Regional refinement](#4-regional-refinement) · [World package](#5-world-package) · [Terrain sampling](#6-terrain-sampling) · [Streaming](#7-streaming) · [Verification](#8-verification) · [Delivery plan](#9-delivery-plan)

## 1. Scope

Generate a large, varied landscape that makes sense from a continental map down to a walk along a riverbank. A player should be able to follow a river from a volcanic ridge through a gorge to a sediment fan, leave the region, and return to the same terrain after the cache is deleted.

The **offline builder** decides where features are and how they connect. It writes an immutable world package. The **runtime generator** uses that package to reconstruct the terrain at any requested location, including locations nobody has visited. The game owns streaming priorities and persistent edits.

For the 256 km validation and 1,024 km production worlds, use a bounded, planar map surrounded by ocean. Use a single-valued ground surface plus separate water geometry. An ocean margin simplifies drainage and allows a regular grid of quadtree roots. Spherical worlds are outside scope.

| Parameter | 256 km validation at 4× | Production at 4× |
|---|---:|---:|
| Playable side length | 256 km | 1,024 km |
| Source simulation side length | 1,024 km | 4,096 km |
| Tectonics and climate, source → game | 2 km → 500 m | 2 km → 500 m |
| Base terrain and drainage, source → game | 500 m → 125 m | 500 m → 125 m |
| Drainage grid, cell centers | 2,048² | 8,192² |
| Finest regional bake, optional | 7.8125 m | 7.8125 m |
| Finest horizontal spacing at runtime | 10 cm | 10 cm |
| Finest tile width | 25 m | 25 m |
| Root tiles | 5 × 5 | 5 × 5 |
| Maximum depth within each root | 11 | 13 |
| Terrain cells per tile | 250² | 250² |

A 5 × 5 grid of quadtrees gives exactly 100 mm between adjacent ground samples at both world sizes. Each root covers 204.8 km on the large map. All 25 root meshes stay available for distant views and teleports. Terrain tiles use a different grid from the offline raster blocks.

The large map spans 10,240,000 finest cells per axis. A dense array of 32-bit heights alone would take 419.43 TB before borders or additional layers. Never enumerate all leaf tiles, even to build an index. Create quadtree nodes only along active paths.

**Priority order** is connected water and stable terrain, recognizable geological regions, attractive local detail, then simulation fidelity. The first release excludes volumetric caves, overhangs, live geological evolution, and simulated water responding to arbitrary player dams.

The player should encounter distinct geological regions more often while still seeing broad plains, long river valleys and recognizable distant ranges. Three controls serve different purposes.

| Control | Example | Effect |
|---|---|---|
| Geographic compression | 4× per horizontal axis | Shortens travel between large features |
| Offline refinement | 125 m down to 7.8125 m locally | Resolves terrain where the coarse simulation misses important structure |
| Runtime mesh spacing | 819.2 m down to 0.1 m | Matches visible detail to the camera and nearby collision needs |

Simulate a 4,096 km square at 500 m spacing. Keep all 8,192 × 8,192 terrain cells and assign each a 125 m footprint in a 1,024 km square. A 160 km gap between volcanoes becomes 40 km. A 12 km valley becomes 3 km wide and still spans 24 cells. Downsampling to 2,048² would leave only six cells across it.

Relative to the source map, the same landmarks occupy one sixteenth the area. Compared with a native 1,024 km simulation, the actual gain depends on how plates, storms and volcanoes are seeded. Set those distributions in source kilometers. Holding the plate count fixed regardless of source size could erase the intended gain.

### Ownership

```text
seed + recipe + optional artist masks
                 |
          offline builder
                 |
   world package + diagnostic atlas
                 |
        read-only world sampler
          /                 \
   terrain tile jobs      point queries
          |                    |
    disposable cache      placement / AI
          |
    LOD mesh + water + collision
          |
    engine adapter and save layer
```

| Decision | Offline authority | Runtime freedom |
|---|---|---|
| Relief | Coast, broad elevation, divides, mountain axes, vent locations | Ridge profiles, gullies, scree, small craters |
| Geology | Rock provinces, layer depths, exposure, sediment supply | Bedding, outcrops, talus, surface material blends |
| Water | Catchments, confluences, lake levels, outlets, river profiles | Bank shape, bed texture, foam and wet margins |
| Climate | Wind, precipitation, temperature, aridity, snow potential | Local exposure, slope effects, vegetation placement |

A tile job may read any indexed part of the world package. It must never require a neighboring tile to have been generated. No runtime job can change an upstream catchment, introduce a permanent lake, or move a shared feature independently.

## 2. Density pilot

Test whether a player encounters a greater variety of recognizable places over a 10 km walk without losing coherent valleys, open country or usable routes. Separate the tools test (M0) from the landscape decision (M4). M0 uses raster analysis on a shared input. Runtime meshes, streaming and the regional solver are outside M0. Section 3 covers the full-world simulation with its own grid and ocean boundary.

Use a **64 × 64 km playable window**. Its 512² base grid at 125 m has 1/256 as many cells as the production grid. Surround it with 16 km of hidden terrain on each side for drainage and slope calculations. Never taper this window to ocean. Treat it as an inland regional extract. Use the 256 km build to test coastlines and larger river systems.

| Compression | Source window | With margin | Vertical factor for controlled comparison |
|---|---:|---:|---:|
| 1× | 64 km | 96 km | 1 |
| 2× | 128 km | 192 km | 0.5 |
| 4× | 256 km | 384 km | 0.25 |

Generate **one shared source per seed**. Use centered crops of the same terrain so the same central ridge or river can be identified in every panel. In this experiment use a common 125 m source spacing. The largest source is 3,072² cells, about 36 MiB per float32 layer. Process one seed at a time. This oversamples the proposed 500 m production source to avoid inventing detail in the 1× control.

Crop 768², 1,536² and 3,072² source cells respectively. Area-average each nonoverlapping 1×1, 2×2 or 4×4 block into one output cell, then scale elevation relative to sea level. Each padded result is 768². Retain the middle 512² for measurement. This filtering is specific to the comparison. The production 4× path keeps its original 500 m samples. Repeat both finalists at their intended source spacings to check sensitivity.

Use proportional vertical scaling first to preserve gradients. Then compare the leading compressed recipes at vertical factors 1/C and 1.5/C, where C is the horizontal compression. This second test isolates the proposed extra steepness. Do not select different seeds, recenter the map, or normalize elevations independently for prettier results.

### M0 input and output contract

Provide a built-in fixture generator and a file input mode. The default run generates the fixtures and passes them through the same file reader used for imported terrain. For the 384 km source square, use 3,072 × 3,072 cells. Sample cell centers at (index + 0.5) × 125 m from the southwest corner on each axis.

Generate a flat field, an eastward plane, a labeled corner grid and a flat center surrounded by rough terrain for the checks below. For a visual comparison include a ridge, a pass, a meandering valley and two landmarks 40 km apart. Give each landmark a stable ID and place the pair 20 km east and west of the source center. Store the fixture parameters with each run. Include a small diagonal path test with blocked cells.

Accept a local square height raster and metadata. Start with little-endian float32 meters, row-major from the southwest, east increasing fastest. Require width, height, spacing, southwest outer corner, sea level, source ID and SHA-256 checksum. Reject nonfinite or missing data, mismatched sizes and unsupported spacing. Rebase heights to sea level zero. Keep water as a separate mask. Treat the analytic inland fixtures as dry unless explicitly marked. For observed terrain require an explicit water mask before scoring access. Accept named landmark IDs with polygon footprints in source meters.

For each axis the transform is game = 32 km + (source − crop center) / C. Use the same center for every variant. Compute means in row-major float64 order and store float32. Derive slope from centered height differences at 125 m. Compute local relief as maximum minus minimum over a centered 17 × 17 window. Retain the padding through all neighborhood operations.

Produce matched shaded relief, slope and connectivity panels with a common scale, north orientation, palette and lighting. Overlay paths and landmarks, plus drainage when available. Export elevation profiles, transformed rasters and a CSV with one row per source, center, factor, vertical scale, route family and route ID. Include endpoints, eligibility, blocked reason, metrics, uncertainty flags and a reference to the exact recipe and source checksums.

### Two distinct comparisons

**Fixed travel distance.** For each source center use 16 eastbound and 16 northbound 10 km segments. Their midpoints use every coordinate pair from {14, 26, 38, 50} km plus 62.5 m on both axes to land on cell centers. Take 81 samples per segment, including endpoints. Keep those game coordinates fixed. Test diagonal paths separately for directional bias. Report the fraction of each segment inside the common source extent. Outer trips sample different terrain by design.

**Matched geography.** Choose named ridges, passes, basins and bends within the central 64 km of the source before seeing variants. Transform the same endpoints and footprints for each factor. A 40 km path becomes 40, 20 and 10 km. Check feature survival against the resulting relief and drainage, not just transformed markers. Record recognizable features and broken connections before reporting encounters per kilometer.

### Measurements

- Use the source-wide landmark inventory for fixed trips and its common subset for matched paths. Count only landmarks verified to survive the transform. Report unique landmark footprints encountered, spacing between successive first encounters and longest quiet stretch including the ends. A route with no landmarks has a quiet stretch equal to its full length. Missing landmark data makes this score unavailable. Predeclare feature families and a minimum source prominence so the same feature cannot be counted repeatedly through subdivisions.
- Record relief transitions as a secondary measure. Use classes below 40 m, 40 to under 150 m, 150 to under 400 m, and 400 m or greater. Confirm changes only after 500 m in the new class. Rerun at ±10% thresholds. Report continuous relief too.
- Use an eight-neighbor shortest path over dry land with slope at most 30°. Orthogonal and diagonal steps cost 125 m and 125√2 m. Require both adjacent axial cells to be open for a diagonal. Report blocked endpoints, disconnected pairs, path length divided by straight distance, and largest connected component as a share of all land. Evaluate slope-only access first, excluding standing water. In a separate run block river crossings except at marked fords or bridges. Never infer a 125 m river width from a routing cell. These are access estimates.
- At M2 route uniform runoff on the padded grid using section 3, with the perimeter as an open outlet. Trace incoming reaches from a larger reference solve and propagate uncertainty downstream where upstream data ends. Count entries into distinct channel crossings above 5 km² contributing area (320 cells). Report excluded crossings separately. If upstream coverage cannot be established, leave the river comparison undecided.

### M0 fixtures and M4 decision

1. A labeled corner raster must preserve orientation. A plane at 10% eastward gradient retains that gradient under proportional scaling and reaches 15% for 4× at 0.375 vertical scale. Two markers 40 km apart become 40, 20 and 10 km apart.
2. Flat ground has zero transitions and a diagonal detour ratio of one. A blocked corner prevents a diagonal shortcut. A rough outer ring around a flat center changes outer trips while preserving central landmarks. Compare repetitive ridges with distinct equal-relief landforms. Repeat runs must reproduce decoded arrays and CSV metrics.
3. At M4 use five independent landscapes (initial generator seeds 7, 42, 137, 901 and 2026) with predeclared centers. For imported data use five identified regions. Aggregate route medians and 90th percentiles within each landscape first. Include quiet routes and review identically lit panels blind to factor. Double the margin for one landscape with the same interior. Investigate any ranking reversal before selection.
4. Proposed decision rule for proportional scaling: choose the smallest factor above 1× gaining at least one median unique encounter per 10 km against native on at least three of five landscapes. Require no more than ten percentage points loss of connected walkable land on each landscape, no lost designated critical pass or trunk, and acceptable blind review for repetition and valley continuity. Record exceptions and abstain if metrics are missing or the ranking is unstable. Keep 1× as fallback. Test extra vertical relief only after the horizontal comparison and recheck access.
5. Confirm the top two options on a 256 km map using 100 fixed 20 km routes per landscape. Hold game spacing at 125 m and log source spacing (125 × C meters). Repeat a common-resolution crop comparison to separate source resolution from compression effects. Scale feature density in source kilometers. Do not select production settings from analytic fixtures alone.

## 3. Offline simulation

Each stage accepts versioned inputs and writes a checkpoint plus preview layers. Record input hashes, parameters, elapsed time, peak memory, and diagnostic counts. A changed input invalidates all dependent stages. Ship only the final package.

Run stages 3.1–3.4 in source coordinates. Transform, refresh climate and reroute in game coordinates using section 3.5, then freeze the network in 3.6. When enabled, run sparse regional refinement against that frozen network before packaging. The source and game passes have separate sediment budgets.

### 3.1 Form the continents

1. Place seeded, roughly evenly spaced plate centers. Assign velocity, crust type, thickness, and age. Distort plate boundaries with smooth displacement in world coordinates.
2. Resolve relative motion along boundary normals and tangents. Use converging continental margins for broad uplift, subduction for trenches and inland volcanic arcs, divergence for rifts, and shear for fault valleys.
3. Accumulate uplift and subsidence over a small number of configurable epochs. Let old ranges lose relief. Add hotspot chains aligned with plate motion. Store vent center, radius, age, crater size, and lava footprint.
4. Choose sea level from a target land fraction, initially 35%. Taper the perimeter into ocean. Rebase all heights to sea level zero. Report the resulting land fraction after erosion.

A simplified uplift field is sufficient. Preserve mountain axes, faults, and volcanic features as curves or points so fine terrain follows the same structures.

### 3.2 Assign geology

Use a regional rock table and a shallow stack of layers. Each layer has a material ID and thickness above the next layer. The bottom layer is unbounded. Loose sediment sits above rock. Eroding through a layer exposes the next material and changes erosion parameters.

| Starting recipe | Generation rule | Expected visual result |
|---|---|---|
| Resistant crystalline rock | Low incision rate, steep stable slopes, fractured ridges | Sharp divides and exposed crags |
| Alternating sandstone and shale | Resistant cap above weaker beds, varying layer thickness | Benches, mesas and stepped canyons |
| Limestone | High dissolution in wet areas, local shallow depressions outside channels | Pitted uplands and irregular drainage texture |
| Young basalt | Low initial weathering, flow lobes from vents | Cones and abrupt lava fronts |
| Loose alluvium | Easy entrainment, low stable slope, abundant fines | Broad floodplains, bars and fans |
| Dry sand | Wind transport only where loose grains are available | Dune fields interrupted by exposed rock |

These are artistic presets. Store erodibility, stable slope, infiltration, solubility, grain size, and wind mobility independently. Vary them within a province. Do not equate biome with rock type.

### 3.3 Compute climate

Run a moisture transport pass from oceans along prevailing winds. Precipitate a fraction as air rises over terrain. Reduce moisture downwind and cool with elevation. Combine rainfall, evaporation, and infiltration into nonnegative runoff. Derive snow persistence and aridity. Recompute after major elevation changes and once before final routing.

Wind affects both rain shadows and sediment. In dry, sediment-rich cells, transfer a bounded amount of loose material downwind and deposit it where transport capacity falls. Save wind direction and sand supply for local dune generation.

### 3.4 Erode, transport, and deposit

Run on the entire drainage grid. Keep bedrock elevation, loose sediment thickness, and the temporary routing surface separate.

1. Find depressions and spill points with a priority flood from the ocean. Preserve selected basins as lakes. For the first version, every inland lake has an outlet. Break flat ties by flood order and then stable cell ID.
2. Route each land cell to one of eight neighbors on the conditioned surface. Collapse each lake into a single graph node. Verify that every path terminates at the ocean.
3. Accumulate runoff times cell area in upstream-to-downstream order. Sum all incoming discharges at junctions.
4. Estimate incision from discharge, slope, and exposed rock erodibility. Use the reference rule below for M2. Limit removal by timestep, available layer thickness, and local relief. Remove loose cover before cutting rock.
5. Carry sediment downstream up to a capacity that increases with discharge and slope. Deposit excess in flatter reaches, lakes, and mouths. Track solid volume with a common reference density. Account separately for sediment exported to sea.
6. Move loose material off slopes above their material-specific stable angle. Apply wind redistribution. Use separate read and write buffers for lateral transfers. Rebuild drainage after elevation changes.

### M2 reference step

Start with uniform runoff, one receiver per cell, two materials, one loose layer and one grain size. Use sea-connected ocean cells as outlets. Apply the pilot border exception in section 2. Select the greatest positive conditioned drop per meter, resolving ties by stable row-major ID. On flats use the earlier priority-flood parent. Verify a topological ordering before accumulation. Use actual nonnegative bed slope for erosion and conditioned elevation only for routing. Artificial fill adds no solids.

Use one model year per step and runoff of 0.5 m/year over land for the initial test. The coefficients below are provisional artistic controls. For cell area A in m², discharge Q in m³/year and dimensionless slope S, define:

```text
q = Q / (500000 m³/year)
f = sqrt(q) × S
capacity = (100000 m³/year) × f × dt
incision_limit = K × f × dt
K = 0.05 m/year for resistant rock, 0.20 m/year for weak rock
```

In topological order, deposit incoming solid volume above capacity in the current cell. Otherwise entrain loose material up to the remaining capacity, then cut exposed bedrock up to the smallest of remaining capacity divided by A, incision limit, current layer thickness and half the positive bed drop. Convert thickness back to volume using A. Pass outgoing volume to the receiver in the same step. Count material entering the sea as export. Freeze geometry for rate calculations until the end of each step. Recompute drainage afterward. Keep wind, feedback and lateral slope relaxation off for this reference test.

**Expected results.** Feed 12 m³ through three cells with prescribed capacities 10, 4 and 6 m³, in that order. Disable bedrock incision. Start the third cell with 3 m³ loose material and the others bare. Expect deposits of 2 and 6 m³, entrainment of 2 m³, and export of 6 m³. Final loose volume is 9 m³. The initial 3 plus incoming 12 equals 9 plus 6. Separately verify that at q = 1 and S = 0.1, a bare 500 m cell with zero incoming load, deep rock and adequate drop cuts 5 mm or 20 mm in one year. Its 10,000 m³ capacity permits 40 mm of removal, so material resistance controls both cuts.

Start with 32 erosion steps as a tuning parameter. Track the balance of initial loose material plus newly eroded rock against final loose material and exports. Keep routing fills out of the sediment budget. If the conditioned route crosses a barrier, explicitly cut a spill channel or retain a lake before export.

### 3.5 Source-to-game transform

For a selected factor C use horizontal scale 1/C and vertical scale V. Preserve the final cell count. Scale vertical thicknesses as well as elevations. The corresponding initial solid volume scales by V/C². Begin a new conservation ledger after transforming. The following example uses 4× and the steeper V = 0.375 variant.

1. **Bake source geography.** Generate the source relief, rock layers, plate boundaries, vents, climate, drainage, and sediment. Record IDs for significant peaks, valleys, outlets, and volcanic chains. Use these as comparison anchors. Keep source checkpoints outside the shipped package.
2. **Transform horizontal geometry.** Divide east, north, feature radii, and horizontal influence widths by four. Preserve IDs, orientation, material types, and normalized masks. Reinterpret the grid transform without resampling. Represent grid origins and spacings as rational numbers during the bake.
3. **Choose vertical relief.** For this example use 0.375 times elevation relative to sea level, including submerged relief. Scale rock thickness and loose cover by the same factor. A 4,000 m peak becomes 1,500 m. Slope gradients increase by 1.5× because the horizontal dimension shrinks faster. The proportional control uses 0.25. Keep sea level at zero.
4. **Preserve climate variety.** Retain broad source climate zones as boundary conditions. Recompute elevation cooling, slope exposure, local wind shadows and runoff on the compressed relief. Do not apply elevation cooling twice. Store sea-level temperature and incoming moisture from the source pass for this purpose.
5. **Rebuild water at game scale.** Use source major valleys as drainage guides. Recondition sinks and route over the transformed terrain. Recalculate catchment area, discharge, width, depth, lake levels and confluences. With unchanged runoff per square meter, a corresponding catchment now supplies 1/16 of its former discharge. Set extraction thresholds in game units. Keep a nominated trunk river as an explicit feature if its discharge falls below the display threshold. Flag dry or disconnected trunks for review.
6. **Settle and freeze.** Run four initial game-scale erosion and deposition steps, updating routing each step. Measure sediment conservation from the transformed starting state. Recheck sea fraction, valley continuity and traversability. Freeze the final graph before refinement.

Do not scale player-sized objects, local noise wavelengths, gameplay movement, or the 10 cm collision spacing. A 2 m boulder remains 2 m wide. Store the transform, thresholds, selected vertical factor and both simulation versions in the package manifest.

### 3.6 Freeze the water network

After the final climate and routing pass, extract connected reaches above a configurable discharge threshold. Simplify the curves within their valleys. Fit non-increasing water elevations downstream with shared junction values. Store width, depth, floodplain extent, and discharge along each reach. End mouths at sea level. Lake polygons share one water elevation with their outlets.

Store the final shoreline, river network, lake outlines, and protected divide lines in a spatial index. Include the full influence width of each feature in its bounds. A tile near a wide river must find it even when its centerline lies outside the tile.

Reject packages with cycles, disconnected reaches, inconsistent junction heights, or missing outlets. Emit previews of elevation, geology, rainfall, drainage, sediment change, and biomes for the same seed.

## 4. Regional refinement

**M7 experiment.** First compare the uniform base plus procedural detail with one hand-selected R1 river patch at identical cameras. Require improved bank or valley fidelity against a finer reference solve, no new seams or diverted trunk, and measured cost within the package budget before enabling automatic selection. If no improvement is demonstrated, ship the uniform baseline. The following limits apply when enabled.

The base field covers ocean and land alike. A refinement block contains 64 × 64 cell-centered samples. One parent splits into four children, each covering one quadrant at twice the sampling density. Parent data stays available for interpolation. This hierarchy is separate from the renderer's 250-cell mesh tiles.

| Level | Spacing | Block side | Maximum fraction of total world area | Maximum stored blocks | Typical use |
|---|---:|---:|---:|---:|---|
| Base | 125 m | 8 km | 100% | 16,384 logical blocks | Global routing, broad relief |
| R1 | 62.5 m | 4 km | 25% | 16,384 | Ranges, coasts, sediment basins |
| R2 | 31.25 m | 2 km | 6.25% | 16,384 | Faults, volcanic slopes, broad valleys |
| R3 | 15.625 m | 1 km | 1.5625% | 16,384 | Gorges, shoreline bends, flood fans |
| R4 | 7.8125 m | 500 m | 0.390625% | 16,384 | Waterfalls, narrow passes, calderas |

Coverage is nested and measured against the entire map, including the ocean. R4 can cover 4,096 km² in total. The base groups 4 × 4 logical blocks into one 256² storage block. The 256 km build uses 1/16 as many blocks per level.

### Selection algorithm

Evaluate candidate parents at each level, starting with the complete base. Derive scores from simulation data and a deterministic half-spacing preview. For the preview evaluate parent interpolation plus the next procedural band and channel guides without erosion. At a given level normalize each metric by its 95th percentile over candidate land and coastal blocks, clamp to [0,1], and use zero for a zero denominator. Quantize scores to millionths before ranking.

| Weight | Metric |
|---:|---|
| 35% | 95th percentile absolute difference between preview heights and reconstructed parent heights |
| 25% | Proximity to high-flow channels, confluences, or lake outlets, weighted by channel curvature |
| 15% | Local slope variation and ridge curvature |
| 15% | Density of rock contacts, faults, and volcanic rims |
| 10% | Shoreline complexity and gradients in deposited sediment |

1. Reserve authored priority areas first, including all ancestors. Report an impossible reservation explicitly.
2. Rank the remaining parents by descending score, breaking ties by ascending Morton code of the parent coordinates. Stop below a starting score of 0.15. Calm areas can remain at base resolution.
3. Hold 20% of each nonfinal level cap for balancing until deeper selection completes. Charge four child blocks per split. Include any extra neighbor splits required to ensure adjacent leaves differ by at most one level across an edge. Count those blocks against their own level caps. If the full set does not fit, skip the candidate and continue. Release unused reserves to eligible balanced splits in score order. Compute the full selection before final regional solves. Test a diagonal gorge spanning isolated blocks under a tight budget.
4. Record area, occupied bytes, scores and skipped requests by level. Export an overview colored by finest available spacing. Compare it with a height-error heatmap to spot wasted coverage.

A river remains a vector feature even when its valley receives no refinement. Core connectivity must never depend on available storage.

### Regional solve and boundaries

For each level in coarse-to-fine order, reconstruct the parent terrain and add geologically guided relief. Use the same deterministic world-space detail bands as the runtime. Solve connected patches together where practical. For bounded memory, process 64² interiors with an eight-cell temporary halo and synchronized exchange after each iteration. Only the owning block writes each cell.

- Initialize fine geology from the parent layer stack. Respect rock contacts, bedding directions and fault offsets. Use the finer grid to redistribute talus, carve gullies and resolve local sediment fans.
- Intersect the frozen river graph with patch boundaries. Fix inlet and outlet positions, water elevations and incoming discharge. Allocate runoff exactly once. Account for upstream inflow separately from rainfall inside the patch.
- Process connected reaches upstream to downstream. Exchange sediment flux across shared faces once per step. Where a reach leaves a refined patch, account for its exported sediment and pass it to the next connected solve or record it as a boundary export.
- Hold protected divides and lake outlets fixed. Reject any refinement that creates an unintended sink, changes the downstream receiver of a trunk, or raises its bed above water. Retry with reduced displacement, then fall back to the parent and record the reason.
- At an exposed edge next to a coarser level, taper the correction to zero over eight fine cells using smoothstep. Encode this taper in the residual once. Do this only at the outer boundary of a refined region. Never fade between adjacent same-level blocks. Recheck water and sediment after blending and quantization. Record any volume introduced by blending separately.

Keep a separate budget for each patch solve. Use parent fluxes as fixed boundary conditions when adjacent patches are absent. Count each interface once within the same ledger. Never sum parent and child budgets across overlapping land. Record taper and quantization corrections as explicit signed terms and reject unexplained imbalances.

### Residual storage and reconstruction

At each fine cell center evaluate a reference terrain containing the procedural bands resolved at that spacing and all decoded parent corrections. Subtract that baseline from the solved terrain. Store the tapered change only. Runtime evaluates the procedural bands once and adds the decoded changes. Omit zero-change blocks entirely when they have no descendants. For required ancestor blocks with no change, store an identity flag that bypasses all overrides. A zero-change regional solve must reproduce the uniform baseline at every LOD.

Use separate arrays with the following 12-byte record per cell. Wetness, fines, roughness and fracture channels are absolute targets blended from inherited values using the same edge and LOD weights. Reserve rock ID zero for inheritance. Use the override at blend weight ≥ 0.5 and blend visual material weights continuously.

| Field | Bytes | Encoding |
|---|---:|---|
| Bedrock height correction | 4 | Signed centimeters |
| Loose cover correction | 2 | Signed centimeters |
| Exposed rock ID | 2 | Unsigned, zero inherits |
| Wetness and deposited fines | 2 | One normalized byte each |
| Local roughness and fracture intensity | 2 | One normalized byte each |

Reject overflow or promote loose cover to a 32-bit block with an explicit format flag. Include promoted bytes in the budget. Index blocks by level and coordinates with a checksum, min/max heights, conservative descendant error, and compressed offset and size. Pack them into indexed archives for shipping.

For each query, reconstruct the filtered base, then add corrections in order. Interpolate continuous fields across block boundaries. Use zero residual outside coverage. Select rock IDs discretely and blend material weights separately. For mesh spacing s and residual spacing r, apply full strength at s ≤ r, fade to zero between r and 2r, and omit it at s ≥ 2r. Include omitted corrections in the LOD error bound.

Missing scheduled data is an I/O error. Retain the previous visual parent while loading. Never treat a slow read as an unrefined region for collision or persistence.

## 5. World package

M0 uses the section 2 raster contract. From M5 onward use a directory of independently readable files. The runtime depends on the schema, not the simulation library.

| File | Contents |
|---|---|
| `manifest.json` | Schema version, seed, recipe hash, builder version, compatible sampler version, world bounds, units, grid transforms, layer encodings, checksums |
| `materials.json` | Stable material IDs, physical coefficients, local terrain profiles, surface palette |
| `fields/<layer>/<level>/<x>_<y>.bin` | Compressed 256² raster blocks with independently addressable mip levels |
| `refine/<level>/<x>_<y>.bin` | Sparse 64² residual blocks in game coordinates, with availability and error bounds in the block index |
| `features.bin` | Stable feature IDs, polylines, polygons, profiles, junctions and vents |
| `index.bin` | Spatial block to feature-ID lists and record offsets |
| `report.json` | Build timings, memory, water and sediment checks, world statistics |

Use little-endian arrays and lossless block compression. Store elevation in signed 32-bit centimeters, fractions in normalized 16-bit integers, wind as two signed components, and categorical IDs as unsigned integers. Declare every scale, offset, grid origin, and missing value in the manifest. Use finer vertical precision internally during erosion.

**Required raster groups**

- Geology contains plate ID, uplift, structural orientation, layer-stack ID, layer depths, and volcanic age or coverage.
- Surface contains bedrock elevation, loose sediment thickness, grain class, slope and local relief.
- Climate contains rainfall, temperature, wind, aridity, and snow persistence.
- Water contains discharge, basin ID, wetness, and signed distance to the coast. Vector geometry takes precedence near shores and channels.

Continuous fields use bilinear interpolation across block boundaries. Select categorical IDs by nearest cell and blend derived material weights near contacts. Average continuous mip levels, renormalize directions, and use majority voting with stable tie-breaking for categories. Keep global hydrology in the feature graph at all scales.

At 8,192², each four-byte field costs 256 MiB uncompressed. Budget memory per active pass. Release temporary fields between passes and process local operations in blocks. Global routing still needs a globally consistent ordering. Profile it before increasing world size.

### Disk and memory budget

At maximum occupancy, each refinement level contains 16,384 × 64² = 67,108,864 cells. At 12 bytes per cell that is 768 MiB per level, or **3 GiB for all four levels** before compression and exceptional blocks.

| Shipped component | Planning allowance before compression |
|---|---:|
| Base grid at an assumed 64 bytes per cell | 4 GiB |
| Base mip levels, approximately one third extra | 1.33 GiB |
| Four sparse refinement levels | 3 GiB |
| Climate, features, indices, bounds and format overhead | 1 GiB |
| Total | About 9.33 GiB |

Target **10 GiB for the world package**. Measure encoded bytes before release. If over budget, remove the lowest-value optional splits with their dependent descendants, rebuild affected boundaries and rerun validation. Do not remove mandatory blocks silently. A disposable disk cache of 0–10 GiB is separate, as are saves, game assets, and development checkpoints. Compression savings are unverified.

Base cost follows sample count regardless of geographic compression. Most savings come from sparse regional refinement. A uniform 7.8125 m grid would need 192 GiB for the 12-byte detail record alone. Solve one level at a time in bounded batches and measure peak memory independently from package size.

Generate a byte ledger by field and level. Include compressed and uncompressed bytes, layer tables, promoted blocks, peak temporary storage and cache use separately. Require a balanced tree after any pruning. Start with indexed blocks and delay archive optimization until profiling.

## 6. Terrain sampling

### Coordinates and identity

Use east and north from the southwest corner, in integer millimeters for positions. Elevation is positive upward. Convert to camera-relative floats only when sending meshes to the renderer. Use global tile indices across all roots. At depth d each axis has 5 × 2^d tiles. Children of tile t have indices 2t and 2t + 1, including across root boundaries.

For each axis at depth d, with vertex index in [0,250], compute:

```text
spacing_mm = 100 << (max_depth - d)
position_mm = (tile_index * 250 + vertex_index) * spacing_mm
```

Use signed 64-bit arithmetic. Subtract the camera origin before casting to float. Tile ownership is half-open except for the outermost world edge. Both neighbors emit their shared vertices.

### API sketch

```text
open_world(path, sampler_version) -> World | CompatibilityError
sample_world(world, east_mm, north_mm) -> WorldFields
sample_ground(world, east_mm, north_mm, edits) -> GroundSample
generate_tile(world, depth, tx, ty, cancellation) -> BaseTile
build_mesh(base_tile, parent_surface, edge_state, morph_weights, edits) -> MeshBundle
```

A base tile contains 251² signed centimeter heights, material weights and IDs, water references, bounds, and an error estimate. Mesh construction supplies normals, transition indices, and clipped water geometry. Ground queries for gameplay interpolate the same finest-level triangles used by collision, with a fixed diagonal convention. They can evaluate just the required vertices.

### Deterministic generation

1. Reconstruct the base and applicable sparse residuals as defined in section 4. Query world fields and all overlapping features, including the margin needed by filters and normals. Sort by stable feature ID.
2. Reconstruct broad elevation from bedrock and cover. Blend local profiles using geology, slope, humidity, wind, and age. Align ridges with geological structure and dunes with wind.
3. Using the uncorrected baseline controls for every band already included in a patch predictor, add deterministic bands of detail in absolute world coordinates. Use a specified integer hash of seed, feature domain, band, and lattice coordinates. Never seed terrain noise from a tile ID, request order, frame time, or worker ID.
4. Reduce displacement near protected divides, river corridors, and shorelines. Apply explicit channel and shore profiles last. For a river, set the center bed below its water surface by the stored depth, meet water level at half-width, then blend banks into the surrounding valley. At junctions combine cuts by minimum bed elevation using the shared water level.
5. Quantize once, then compute normals from shared world samples. Generate material weights from final slope, exposed rock, sediment, wetness, and snow. Normalize weights with a stable tie break.

### Multiscale surface

Define one deterministic surface per depth. A depth adds finer structure to the same landscape. Its output never depends on which LOD the camera previously requested.

| Large map depth | Tile width | Sample spacing | Detail visible at this scale |
|---:|---:|---:|---|
| 0 | 204.8 km | 819.2 m | Continental silhouettes and major ranges |
| 1 | 102.4 km | 409.6 m | Mountain chains, major valleys |
| 4 | 12.8 km | 51.2 m | Ridges, tributaries, lava flows |
| 7 | 1.6 km | 6.4 m | Bluffs, ravines, wide channels |
| 10 | 200 m | 80 cm | Banks, exposed strata, bouldery ground |
| 12 | 50 m | 20 cm | Rills, rock shelves, sand ripples |
| 13 | 25 m | 10 cm | Shallow grooves, fractured stone, soil relief |

Intermediate levels halve spacing at every split. Select detail bands by physical spacing so that the prototype and large map use the same local recipes.

- Sample filtered world fields at the requested spacing. Use a fixed world-space lattice for each procedural band. Include only wavelengths of at least four sample intervals, fading in over the next octave. At 10 cm spacing, features around 40 cm wide begin to resolve. Smaller grains and pebbles use material normals or instanced geometry.
- Modulate each band by geology and local conditions. For example, on dry sand align ripples transverse to wind. On exposed layered rock, cut steps along bedding. On wet slopes align shallow rills downhill. Start the finest band with a displacement cap of 3 cm on soil and 8 cm on rock. Fade it to zero at constrained water edges.
- Evaluate the same bands directly at any location without generating parents. Filter narrow features for distant views and preserve their coverage in material masks. Never create a coarse canyon by sampling a narrow channel at a single point.
- Equal-depth neighbors must agree exactly. Different depths may differ at coincident coordinates because finer levels add relief. Resolve those differences when building the visible mesh. Gameplay always queries the full-detail surface, independent of render LOD.
- Avoid independent hydraulic simulations on streamed tiles. If needed, bake regional erosion into overlapping, reconciled patches before streaming.

Pin the M5 CPU implementation, compiler settings and target. Use binary64 calculations with a fixed operation order and round final centimeters to nearest, ties to even. Use southwest-to-northeast diagonals throughout. Use the southwest world origin for all noise lattices. Before freezing a sampler version, publish the exact noise function, unsigned hash constants, integer overflow behavior, interpolation rule and fixtures for positive and negative lattice coordinates. Pin the version in saves. Cross-platform bitwise equality requires separate validation. Parallel jobs write disjoint buffers. GPU decoration may vary visually but cannot affect collision or saved placement. Offline rebuilds are required to match on the pinned reference build. Distribute the baked package and its compatible sampler together.

### Worked boundary example

On the large map, depth 13 tiles (259, 186) and (260, 186) share a point at (6,500 m, 4,660 m) at local vertices (250, 100) and (0, 100). Depth 12 tile (130, 93) starts on that edge and reaches the point at (0, 50). Compare the first two as raw samples. Compare the third against the stitched boundary when it replaces the eastern fine tile.

Put a straight north–south reach at 6,495 m east with width 10 m, water elevation 120 m, and center depth 2 m. Disable edits. At full detail the shared bank must read 12,000 cm and the center bed 11,800 cm. Verify that the clipped water geometry meets the bank through refinement.

## 7. Streaming

### View selection

Traverse from all 25 roots every frame, frustum-culling against bounds that include possible finer relief and edits. Keep the entire world eligible for display. A distance cutoff must not remove a mountain visible against the sky. Use camera-relative coordinates and a reversed depth buffer where supported.

For each visible tile compute a screen-space error estimate:

```text
focal_px = viewport_height_px / (2 * tan(vertical_fov / 2))
error_px = height_error_m * focal_px / max(distance_to_tile_bounds_m, near_plane_m)
```

Build a min/max and deviation pyramid for baked relief. Bound deviation against the tile triangle surface, including filter differences, omitted procedural amplitudes, water cuts and edits. Use the full local height range when no tighter bound is known. Every band must declare a maximum displacement. A measured parent-to-child difference alone cannot bound all descendants.

Split above 2 px and merge below 1 px, subject to maximum depth and residency. At 1080p and 60° vertical FOV, a 100 m relief error at 40 km projects to about 2.34 px, so refine that ridge. Prioritize visible tiles by projected error. If the budget is exhausted, keep parents and report the worst outstanding error.

### Transitions

Balance visible neighbors to at most one depth difference, including across roots. Keep a parent until its four children and transition data are ready. Start the children on the exact parent triangle surface, using the same diagonal convention, then blend to their own heights over a proposed 200 ms. Reverse the blend before merging.

On mixed edges, snap even fine vertices to the current coarse edge and omit odd edge vertices using stitched indices. Constrain shared corners to the coarsest incident mesh. Equal-depth neighbors share edge morph weights. Blend normals and material weights with the same transition. Apply constraints to the visible mesh only. Cached raw samples never change with camera movement.

### Near-field guarantee

Keep full 10 cm geometry and matching collision within 25 m of a walking player. Request all intersecting tiles plus a guard ring so stitching and morphing occur outside that radius. Pin collision independently of the view direction. Prefetch by speed times (measured p99 load and collision preparation time plus morph duration), then add braking distance. Gate movement or teleport arrival until the destination is ready. A remote camera can request extra detail without changing physics.

One finest tile contains 63,001 heights (252,004 bytes at 32 bits) and 125,000 triangles before stitching. A centered 5 × 5 neighborhood can cover the guaranteed area and guard ring, costing about 6 MiB of raw heights and 3.125 million triangles before culling. Share index buffers, cull mesh blocks, and benchmark this case before increasing the radius. Stream distant meshes without collision. Decouple visual detail below 10 cm from gameplay.

At 20 m/s the player crosses a 25 m tile in 1.25 seconds. Shifting a 5 × 5 window one column requires five tiles, averaging four new tiles per second along an axis. A 200 ms morph takes 4 m of travel. Measure diagonal bursts and GPU uploads separately. Reuse shared grids and height textures for the first rendering benchmark.

### Water and persistence

- Render distant rivers as map ribbons or material masks when their width falls below mesh spacing. Use bank-conforming water meshes nearby. Clip using shared boundary intersections and stable water IDs.
- Cache base tiles by package content hash, sampler version, depth, and tile coordinates. Use bounded memory and disk caches. Cancel stale jobs and discard incomplete writes. A cache miss changes latency only.
- Save the package ID, sampler version, and ordered world-space edits separately. Apply edits after base generation to rendering and collision. Invalidate affected tiles, normal margins, and ancestors. Pin old worlds to their original generator or explicitly migrate them. Never silently regenerate a save with a different recipe.

## 8. Verification

| Test | Pass condition |
|---|---|
| Repeatability | Generate 100 fixed tiles in random orders with 1 and 8 workers, then after cache deletion. Decoded height and material buffers match byte for byte. |
| Seams | All shared edge samples match on a 16 × 16 patch. Check each mixed-depth edge orientation for cracks and incorrect winding. |
| LOD stability | Fly from ground to a 100 km view and back, including a root crossing. Require identical settled meshes for identical camera and residency histories. Different histories may retain different valid LODs in the hysteresis band. Check bounds and continuity. No cracks, missing terrain, or cache-dependent raw heights. |
| Distant relief | Place a 100 m error fixture at 40 km. At 1080p and 60° vertical FOV it must request refinement. Record remaining pixel error after streaming settles. |
| Near detail | Check 100 mm vertex intervals and identical collision under camera rotation, zoom, and cache eviction. Confirm a 1 m wide test groove survives at full detail and fades out at distance. |
| Water | Every inland reach drains to sea, no profile rises downstream, junction levels match, and sampled channel centers remain below water at finest detail. |
| Sediment | Absolute unexplained volume error at most max(0.000001 m³, 0.001 × total supplied volume) per ledger, including initial stock, erosion and boundary inputs in supply, with exports included. Test a flat basin, a steep ridge, and a closed bowl with a spill point. |
| Geology | Under identical forcing, a weaker test layer incises more than a resistant one. Removing a cap changes the exposed material and subsequent incision. |
| Diversity | Review six fixed camera routes covering a wet ridge, dry rain shadow, layered canyon, volcanic field, dune margin and depositional plain. Check both overhead and walking views. |
| Gameplay | Ground queries and finest collision agree within 1 cm on 10,000 sampled points, including seams and saved edits. |
| Persistence | Save an edit spanning four tiles, evict them, reload in reverse order, and verify identical geometry and collision. |
| Performance | Record cold and warm tile latency, p95 frame time, peak memory, cache hit rate and bake duration on named hardware. Test a 20 m/s traversal and a teleport. |

Also test a river entering and leaving the pilot margin, a 16 km² basin becoming 1 km² at 4× with discharge reduced by 16 under unchanged runoff, a root corner during edits, and a river crossing both a regional and a mesh boundary. Shuffle reads and verify that an evicted block changes latency only. Disable refinement and verify that all trunk connections remain valid.

Initial performance goals on a desktop with 8 CPU cores and 32 GiB RAM are a large bake under 8 hours, peak builder memory below 24 GiB, a 1 GiB runtime terrain cache in RAM, and under 2 ms of main-thread terrain work per frame at 60 FPS. These are engineering targets pending measurement. Report CPU generation and GPU upload separately.

## 9. Delivery plan

| Stage | Deliverable | Exit condition |
|---|---|---|
| M0 | Headless comparison tool, input reader and analytic fixtures | Section 2 orientation, transform, route and repetition checks pass |
| M1 | Seeded relief, uplift, vents and diagnostic atlas | Rebuild a representative landscape and inspect individual layers |
| M2 | Drainage, simple incision and deposition | Reference volumes, slope response, inlets and outlets pass |
| M3 | Material layers, wind and climate | Controlled exposure, rain-shadow and deposition examples pass |
| M4 | Density decision on representative maps | Record 64 km results, 256 km confirmation and chosen C and V or an inconclusive decision |
| M5 | Reference sampler and export | Sample queries agree with decoded tiles across borders and cache rebuilds |
| M6 | Camera-driven 3D terrain and collision | Demonstrate a continuous approach from 100 km to walking height |
| M7 | One optional refined patch, then automatic selection if justified | Document improvement and cost, or retain the uniform baseline |
| M8 | Production bake, packaging, streaming and saves | Run section 8 and publish measured limits and remaining failures |

Keep individual stages executable with the same recipe. For evaluation export a 16-bit grayscale PNG with a JSON sidecar specifying height scale, offset, bounds and sea level. Offer cropped floating-point EXR for inspecting simulation fields. The runtime reads the package directly.

### Decisions deferred until needed

Choose a language and tools for M0 that can read binary rasters, write images and CSV files, and run tests. Before M1 choose plate density and uplift parameters. Before M3 calibrate the climate, wind and material coefficients. Before M5 freeze the sampler fixtures. Before M8 define edit ordering by persistent sequence number and test migration or version pinning. Possible later extensions include glacial valleys, groundwater, coastal processes, vegetation feedback, artist constraints and volumetric cave regions. None is needed for the pilot.
