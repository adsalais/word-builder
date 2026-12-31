# Working in this repository

world-builder generates the world of a game: one seed, played for a long time.
Diverse and surprising landscapes matter more than physical accuracy.

## Where things are

- `src/`: the generator in Rust. `world.rs` runs the epochs, `relief.rs` then
  carves the final relief at 328 m, `atlas.rs` lists what is saved.
  `lakes.rs` balances what each lake receives with what it loses.
  `tables.rs` places the tablelands and moves their cliffs back.
  `fjords.rs` raises highlands on cold coasts, then cuts the troughs of old
  glaciers through them and lets the glaciers of today flow down.
  `life.rs` finds the biomes of the fine relief.
  `niches.rs` finds the places that the climate alone does not tell apart: fog,
  fresh lava, badlands and salt lakes.
  `shores.rs` gives lakes their deltas and swamps, and spreads the air of the
  sea and the lakes over the land, once the epochs are over.
  `dunes.rs` finds where the wind gathers the sand of the deserts, and lays the
  dunes on the fine relief.
  `wonders.rs` names the natural wonders and places the lagoon dunes.
  `standing.rs` gives the towers their true shape on the finest cells.
  `towers.rs` places the wonders made of towers of rock, and the common hills of
  limestone.
  `hollows.rs` makes the wonders that hold water: the giant crater, the ring lake
  and the inland delta. `scars.rs` cuts the granite valley and the meteor crater
  into the fine relief. `craters.rs` holds the shape of both craters.
  `ranges.rs` draws sharp mountains and hills on the fine relief, and `ribs.rs` the gullies of their
  faces on the finer cells.
  `cliffs.rs` tells where rock wears unevenly, and sets walls with rubble at their foot on the
  finest cells.
  `geology.rs` shares the land between six kinds of country, each with its own
  rocks. `rock.rs` holds the rocks and how they resist.
  `landforms.rs` gives each kind of country the relief it had before the first
  epoch, then its domes and small lakes on the fine relief.
  `coast.rs` builds land at the mouths of rivers and cuts the sea cliffs.
  `plants.rs` tells how plants hold the ground during the epochs.
  `beaches.rs` lays sand at the bottom of bays and behind reefs.
  `reefs.rs` raises old volcanoes in the open sea, then grows the coral reefs on
  the fine relief.
  `local.rs` carves finer cells into a region of a saved atlas, `gpu.rs` and
  `erode.wgsl` do the erosion itself on the graphics card.
  `mud.rs` tells how muddy the water is, down the rivers and out into the sea.
  `whole.rs` carves the whole world at 82 m, in chunks that advance together.
  `seams.rs` joins the chunks of the finer cells. `courses.rs` turns the rivers into
  curves, `streams.rs` lays them on the finished 41 m ground, carves their beds and tells the game of them, and
  `finished.rs` keeps that ground on the disk meanwhile. `glaciers.rs` digs the lakes that glaciers end in and lays level ice on the 41 m ground. `sheet.rs` writes what the game must know of a world, and where it starts.
- `store/`: the crate `world-store`, which the game (`../karst-core`) uses too.
  `tiles.rs` keeps the layers of all levels, `streams.rs` packs the rivers, `about.rs`
  is the sheet, `climate.rs` holds the latitudes and temperatures that the world was made with, and `bits.rs` packs numbers. What changes there changes for both.
- `worlds/`: atlases and pictures made by the Rust version, not in git.
- `experiments/`: the Python prototype the Rust was ported from. It is kept but
  no longer updated: the Rust has moved on, and the same seed gives another
  world there. Only it holds the local erosion, not ported yet. It has its own
  virtual environment, `experiments/.venv` (uv).
- `experiments/data/`: generated worlds and pictures, not in git.
- `WORLD-GENERATION-RC1.md`: the specification.

## Memory limits for tests and world builds

The machine has 15 GB, shared with a desktop and a browser. Six Python worlds
started at once filled it, and the system killed the session.

- One world build, preview or test suite at a time. No pool of worker
  processes, and nothing else heavy beside it.
- Always under a hard limit, so that a mistake fails instead of taking the
  machine down:

      ulimit -v 6000000; export OPENBLAS_NUM_THREADS=2

- Compiling counts as heavy too, here and in `../karst-core`: one compiler took 4.5 GB, beside the
  tests of the game, and the system killed the session and the browser. Never start two
  builds, or a build and tests or pictures, at the same time, not even in two calls sent together.
- `ulimit -v` makes the compiler abort. Cap the memory it really uses instead, with few jobs, then
  run the tests under `ulimit`:

      systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=0 cargo test --no-run -j 2

- Look at `free -g` first. Under 4 GB available, wait or ask.
- Measured for one Python world: 1.6 GB to create at 4 km, 1.3 GB and 8.5
  minutes for a whole run at 2 km. Measure a finer grid alone
  (`/usr/bin/time -v`) before relying on it.
- Whole runs in Rust: 3.1 GB and 55 seconds with the relief at 328 m. Memory traffic is the limit, not arithmetic: 8 threads are as fast as
  16, so `main.rs` starts no more. Fewer passes over the grid help more than
  faster formulas.
- `main.rs` keeps freed memory for the next arrays, as asking the system for it
  again took a tenth of the time. Drop large arrays of the fine relief as soon as
  they are no longer used: one of them takes 90 MB.
- Try an idea on the coarsest grid that shows it (`--cell 18` or `19`).

## Building a world

    cargo run --release -- --seed 42 --out worlds/world-42.npz

It simulates cells of 1311 m, then carves a relief of 328 m. It writes the atlas
and a picture (`.png`): the relief, the biomes and a legend of their colours,
drawn from the 328 m map.
`--cell 18` gives a world of the same kind, faster. `--fine 0` leaves out the
relief, `--fine 17` tries it on wide cells.
`--cell 19 --fine 0` is the preview of the game's menu: 5 s, and nearly the same coasts.
`--progress` tells what is being made, for the bar of that menu: `progress.rs`, whose
shares come from measured times (`WORLD_TIMES=1` prints them). `bake` has it too.

Cells have the sizes of the game: 2^level cm, so that each one holds exactly four
of the level below, and nothing is ever resampled. The simulation is level 17
(1310.72 m), the relief level 15 (327.68 m). The widest cells of the game are of
level 14. The map is 9 by 15 chunks of 64 cells of level 17: 755 by 1258 km.
`spacing` and `fine_spacing` in the atlas are in centimetres. Say "the wide map" and
"the fine relief" rather than their sizes.

The layers `fine_*` hold the relief: height, rock, sediment, lake depth, river
flow, ice and biome. The others describe the same world on the wide map. Rivers have the
same course in both, within one cell. Mesas and canyons only exist in the fine
relief: on the wide map their province is a plain, up to 300 m lower than their tops.
The layer `tablelands` lists the provinces: east, north and radius in metres,
and style (0 buttes, 1 stepped canyons, 2 towers).

Mountains only have their crests in the fine relief: between cells of the simulation a
range was a row of domes. Where the land rises by more than 420 m within 9 km, `ranges.rs`
draws the slopes anew from the rivers up, and finds the rivers again, until the slopes of
two valleys meet in a crest. No face is steeper than `FACE`, where rock would slide: that is
what landslides leave in the end, without simulating them. It runs before the erosion of the
fine relief, and again after it. So summits come to 5500 m in the fine relief, and stay under
3500 m on the wide map. `ribs.rs` adds the gullies of the faces at 82 and 41 m. They
depend on the place and its slope alone, so chunks agree.

On even slopes, streams run straight along the rows, columns and diagonals of the cells:
world 42 had 1600 valleys of more than 3 km without a bend. So the steepness changes within
a kilometre or two (`UNEVEN` in `relief.rs`), which leaves 600. With twice as much, 400 are
left, but the ranges fall apart into lumps.

Walls come last, on the finest cells (`cliffs.rs`), as erosion wears away all that is steeper
than 0.65. A wall shares out the heights of its slope anew, in the same order: part of it becomes
sheer, the rest leans less. It has two causes: old ice in cold country (one height above
the river) and hard beds (one height above the sea). Blocks of rock stand out or back, then stones
fall and rest at a slope of 0.64. Rivers and lakes keep their heights. Walls need 220 m of relief
within 2.6 km, or 70 to 190 m in dry country.

Only a share of the slopes that could have walls get them (`share` in `cliffs.rs`): 90% in deserts,
30% in most countries, down to 25% in rainforest. Outside deserts height changes it, from
15 points less under 600 m to 30 more above 3800 m, so valleys stay open and summits are
sheer. The user found valleys walled everywhere ugly. In deserts a wall is the edge of a table
(`TABLE`): sheer over two thirds of its height, over a short foot of sand (the user wanted more wall and less
sand), measured from the lowest ground around, not the river.

No rock is as hard everywhere: on the finer cells, the cracks between its blocks wear up to 1.5
times as fast, more where water freezes in them. `wears` holds this for each cell, hills
included. Above 1.5 the heights blew up.

Hills are drawn the same way, from 50 m of relief within 9 km on, with gentler slopes
(`HILLS` and `GENTLE`). Only their small streams get steeper (`BROOK`): with the larger ones
the land rose by 300 m, valley after valley. `geology::hills` and a wide noise make them
livelier in one country than in the next. Without this, hills looked washed out. The erosion
of the fine relief is not what flattens them: with half its rounds they gain 2%. The wide
map holds only 70 m of relief within 1.6 km where the finished hills have 340 m.

A basin below the sea without a way out starts as a low plain, as it would become a huge
lake. From 15,000 km2 on it is an inland sea instead: `open_seas` in `continent.rs` cuts a strait
to the deep ocean, where no range rises, if less than 200 km of land and shallows are in the
way. A small change of the map used to turn such a sea into a plain. A strait that is shallow
anywhere closes again during the epochs, and only a full run shows it: at `--cell 19` it may
stay open.

Fjords are sea on both maps. `ice` and `fine_ice` are the depth of ice over the
ground, which `z` leaves out: add them to draw the surface. A glacier that ends
in the sea stands on ground just above it. The layer `fjords` lists the highland
coasts: east, north and radius in metres.

Sand seas are rare: about 1% of the land. The relief only holds their sand
mountains, a few kilometres wide. `dunes` tells the local terrain what to add: 1
crescents on bare ground, 2 smaller dunes among mountains that stand apart, 3
the same among massifs. `Shapes::dunes` draws the mountains with all their
smaller dunes. `sand` and `fine_sand` are the depth of the sand, already part of
the height and the sediment. `wind` is where the main wind blows to, east then
north, shorter where it is less steady. The layer `sand_seas` lists them: east,
north, area in km2, wind (two numbers) and kind.

The processes were tuned at 2 km. What moves by a number of cells or passes
must take its count from `Grid::steps_along`, or `Grid::steps_around` when it spreads,
or a finer grid weakens it. `Grid::across` gives the blocks of cells to average.

Plants only act during the epochs, on the wide map: roots weaken small streams and hold
the soil on steeper slopes, bare dry ground is cut into gullies. At a cover of one
half they change nothing. The fine relief must not draw them. `plants` is their
cover, from 0 to 1.

The layer `country` gives the kind of country: 0 old shield (granite, gneiss), 1
folded belt, 2 limestone and chalk platform, 3 sandstone basin, 4 volcanic, 5 soft
lowland. Every world has all six. `strata` is how far their beds are bent up or
down, in metres. Rocks differ much more against waves than against rivers, so
coasts take their shape from them while mountains stay high.

100,000 years are too short for rocks alone to make different landscapes, so each
country starts with the relief its beds would already have: ridges on the hard beds of
the folds, steps in sandstone and lava, cones of old volcanoes, level limestone, wide
lowlands. The epochs carve it. Small streams hardly cut limestone and granite, and
slopes of granite and marl lose their edges. On the fine relief, warm shields carry
domes of bare granite, cold ones lakes of 2 to 14 km2. Mud fills ponds under 0.4 km2.

Waves turn towards the capes and spare the bays. Mangroves and corals weaken them,
so warm coasts are flatter. A river only gains land from the sea above 4 m3/s, or 15
on the steep coasts of the shields, folds and volcanoes, and more where the sea is
rough. The fine relief ends with the sea cliffs: where hills stand behind an exposed
shore, the waves cut their foot back. Plains have none.

Coral only lives in the southern quarter of the map. It grows on the seaward edge of
shallows under 45 m, where the sea is warmer than about 21 °C and no river brings
mud. A chain of five volcanoes crosses a warm open sea: one still active, one behind
a barrier reef, three sunk to atolls. A narrow sea holds fewer. The layer `atolls`
lists all rings of reef: east, north and area in km2. The simulation holds their
volcanoes, only the fine relief their reefs.

Sand beaches lie at the bottom of bays that some waves reach, and here and there
behind reefs. Headlands, muddy mouths and frozen shores have none: about a tenth of
the shore. They are a biome of the fine relief. During the epochs, bays and corals
take away up to 80% of the wear by waves. The tide keeps low lagoons near the sea
open, so they are sea on both maps.

Ten biomes depend on more than rain and warmth. New ones go at the end of the list
in `biomes.rs`, since atlases store their number. Fray every limit with `blend`, or
borders follow straight bands of rain and latitude.

- Badlands: soft rock where some rain falls but few plants grow, 1.2% of the land.
  Their ridges and flat-topped hills come after the erosion of the fine relief, as they
  are too soft to outlast it. Gullies of 5 to 50 m belong to the local terrain.
- Moor and peat bog: takes the place of marsh on the river plains north of about 47°.
  It is rare.
- Cloud forest, then high moor above it: mountains of the tropics.
- Lava field: lava of the last epochs, sooner green where it rains.
- Fog desert and giant tree forest: western coasts, where cold water brings fog. A
  world whose deserts have no such coast holds almost no fog desert.
- Salt lake: a lake without outlet in dry air.
- Kelp forest: rocky and lively sea of 3 to 32 m, colder than corals like.
- Flooded grassland: only in the inland delta, about 100 km2.

The layer `salt_lake` marks the salt lakes, and `badlands` how much of each cell is
badlands, from 0 to 1.

## Finer relief on the graphics card

The game reads these tiles: `karst-world` in `../karst-core`. Its trial world is
`worlds/game-42`, baked at depth 2.

    cargo run --release --bin bake -- target/trial/world-42.npz 2 worlds/game-42
    cargo run --release --bin local -- worlds/world-42.npz 512 1920 256 16 2 gpu patch.npz

`bake` carves a whole world at 82 m (depth 1), 41 m (2) or 20 m (3, not tried on a whole
world). The folder it writes holds all of a world: the store in `tiles`, the map of the game's
menu in `world.png` and the wonders in `world.txt`. The atlas is not needed any more. A last
number is the most megabytes to take of the card. `local` carves one region, also down to
10 m, to try things.

- `State::erode` in `local.rs` and `erode.wgsl` do the same steps. Change both: a test
  compares them. The card is about 20 times faster. It does not give the same bytes.
- At 82 m the chunks meet every 4 rounds and see as far as anything can travel in
  between (`REACH`). So there are no borders: a wider view gives the same bytes. A step that
  reads further must raise `REACH`.
- Between two meetings, soil, water and load wait on 16 bits. The load of a large river is
  too much for them as it is (`HEAVY`): it became infinite, and rivers stopped laying
  anything down without a word.
- Finer cells are carved chunk by chunk with a margin of 16 cells of the atlas. The join
  winds through the cells where both chunks agree: at 41 m its highest step is 1.4 m, and
  99.99% are under 0.3 m. A straight join has steps of 39 m.
- These chunks are 42 km wide, or 21 km when the card has no room (`PARTS` in `bake.rs`, 21 km
  not tried yet). The card needs about 150 MB down to 41 m. Chunks of 84 km take as long, and
  only bring the highest step down to 1.3 m. Another size gives slightly other heights.
- "Out of Memory" from wgpu may mean the limit of `ulimit -v`, not the card: what is sent
  waits in the memory of the program. A bake to 41 m comes near 5.3 GB of the 6 with chunks
  of 84 km, for 3.3 GB really used.
- Measured for world 42 on an RTX 3060 Laptop: 9 minutes and 4.9 GB of memory at the most, 130 s of it at 82 m, 280 s more
  at 41 m, 40 s for the rivers. More than half of the first part is moving data to the card and back.
  Run a bake whole under `ulimit` before calling it done: in pieces it never showed that the last step had no memory left.
- Where rivers go (`Land::next`) is the steepest way down, but on flat ground, such as lakes that mud
  has filled, all is as high. Rivers ran in circles there and ended in the middle of a valley: 3634 times in
  world 42. `Land::way_out` gives such cells the lowest way out, then the shortest. 29 small ones are left.
- The simulation itself stays on the processor: no function takes more than a tenth of its
  time, and rivers and lakes need the whole map in order.

The store is a quadtree of tiles of 64 by 64 cells, levels 12 to 17 (fjall, one keyspace for
each layer, key: level, then east and north mixed bit by bit). A tile only holds what its
parent does not tell, and needs it to be read: 85 us for all layers with the parents at hand.
A tile that adds nearly nothing is left out with those under it.

- Rivers are laid once the 41 m ground is finished, as its valleys are then where they stay. That ground does not fit in
  memory: it waits in `ground.part`, 1.6 GB on the disk, which `bake` removes at the end. `dam` raises dry cells beside water over it.
- Shores bend by `astray` and `coves` in `local.rs`: they followed the grid of the 328 m cells.
- `heights`, `soil` and `ice` are means: a cell is the mean of the four under it, so the
  levels cannot disagree. Heights are in steps of 1/16 m, the finest level within 22 cm. Soil
  is told finely where it is thin (`to_soil`).
- `water` (surface of lakes and sea, `DRY` on land), `biomes` and `rocks` are sorts: a cell is
  what most of the four under it are. Never average them.
- Heights, soil, water and ice go down to the finest level. Biomes and rocks stop at 328 m, as
  the atlas knows no more, and finer tiles repeat them: the game must fray their borders.
- `bare` is the share of bare rock in each cell, a mean, from the slope at 41 m. The game cannot
  find it itself: wider cells have gentler slopes, so far mountains lost their rock. The
  depth of soil does not tell it, as the steepest faces still hold some. It stops at
  82 m, since the game frays its borders with noise.
  Ribs hold more of it than the gullies between them, where snow gathers (`RIBS` in `bake.rs`).
- `mud` tells how muddy water is, at 328 m: lakes, sea and rivers (`mud.rs`). Rivers are clear in
  the mountains and cloud as they go down, more on soft and deep ground. Lakes let it sink,
  mouths cloud what they run into, waves stir some up along the shores. Islets give none, or
  the reefs would lie in cloudy water.
- Lakes that touch have one surface (`level_out` in `local.rs`): each cell of the lagoon dunes had its own, and
  the game drew their water in triangles.
- The carved ground says where a shore is, not the cells of the atlas. `water` goes on under the
  land for up to 230 m (`UNDER` in `local.rs`), and `Land::bank` keeps all ground beyond higher than
  it, as nothing else does: erosion and deep beds left holes 40 m lower than the sea beside.
- `about` holds the sheet: seed, size, finest level, start, names and colours of the
  biomes, and the wonders. It is written last, so a world without one was not finished.
  Raise `FORMAT` in `about.rs` when tiles change, and `OLDEST` when older worlds can no
  longer be read. Format 1 has lower mountains and no `bare`. Format 4 has carved rivers, and the game draws none in
  older worlds. Format 5 has their valleys and tells the game of bends, threads and mouths: it draws no rivers in
  older ones. Before format 3
  half of the finest shore cells were lower than the water beside them, and there was no `mud`.
- `Store::area` reads a block of tiles and each parent once: 40% less time than one by one.
- `streams` holds the rivers from 0.2 m3/s on: a point every 4 m with place, level, width, speed and foam, in tiles of
  level 11, and every sixth in tiles of level 14 for the view from afar. `streams::cells` opens a tile into cells for the game.
  Each also has `bend` (-1 to 1), `braid` (parts into threads) and `sea` (has become the lake it runs into).
  Cells themselves took 1035 MB, the points take 83, and 188 since there are brooks.
- A river lies under all the land beside it (`levels`), never on a dam: that is what looked wrong most. `sunk` says how deep it has cut into the plains, by its width and
  the country, and `carve` cuts that valley: a level floor, bluffs, steep outside the bends and gentle inside. Side rivers cut down to meet it.
- The atlas knows no river under 0.05 m3/s. `Ways` in `streams.rs` finds the brooks above them: water from all land, down to the known rivers. A brook begins
  where enough land drains to it (`DRAINS`), less among mountains than among hills, and none in plains. It is drawn with more water than it has (`drawn`):
  the user asked for that. `valley_way` lays it on the 41 m ground, as cells of 328 m miss narrow valleys, and it begins below any ridge it would cut (`THROUGH`).
- Down a wall (`WALL` in `streams.rs`) water falls and slides all the way, in stretches no two of which are alike: cut into level steps it was a staircase. A fall ends in
  a small level lake that it has dug (`plunge`). A river may not widen faster than `WIDENS`, and `nearest` of the store fills each line from its middle: a river that grew from 18 to
  30 m within three points gave all its cells to the widest one, and the water ran in rings there.
- Every glacier gives rise to a river (`SNOUT`). On ground that is level enough it ends in a lake, which lies lower than all land round it (`glaciers::thaw`), and the
  river leaves that. World 42 has 305 ends of glaciers and 115 such lakes. They are only in the store, not in the atlas nor in its picture.
- In deserts, semi-deserts, badlands and salt flats a river under 4 m3/s (`LASTS`) has a bed but no water (`dry` in each spot), and in dry scrub one under 1 m3/s: the user found
  water everywhere in deserts illogical. The large ones keep theirs, in their fertile valley, and so do rivers of glaciers in the cold desert. In world 42 that is a seventh of the length.
  The store keeps `dry` as a negative `sea`, so the format is the same. The game draws such beds as sand and gravel, and buries them under the dunes of a sand sea.
- Where the waters of two rivers come near, the smaller one turns straight into the larger. They ran on side by side, and the bank between them was all teeth.
- Ice is kept at 41 m, as a level surface less the ground (`glaciers::Sheet`): laid as deep all over, it looked like snow on rocks. It thins towards its rim (`RISES`), or
  a blue wall stood all round, but never below `STAYS`, or thin glaciers vanish.
  Each limit must fade out before the edge of what it looks at (`RIM`), and the surface is read as a smooth curve (`level`): cut off there, it left steps along squares of 6 km.
- A dip one cell wide in the bed of a large river is no lake (`Land::drain`): they cut it into pieces that ended in ponds.

World 42 down to 41 m takes 614 MB, 188 of them rivers. Before the walls and the carved rivers, in MB: heights 219, soil 89, bare rock 12.5, rivers 4.5, rocks 2.0, water
0.9, biomes 0.6, ice 0.3, so 329. On the disk it takes up to 64 MB more: fjall keeps its last journal.

## Natural wonders

A natural wonder is a feature that happens once in the world. Each one looks for
the best place that its nature allows. It must grow out of the country around it:
its rock is there already, higher land stands nearby, and its border thins out
into lower hills. A world without such a place goes without it. The `.txt` beside
the atlas tells where each wonder is, or what its best place lacked. The layer
`wonders` lists them: kind, east, north and area in km2. `wonders_left_out` lists
the kinds that are missing.

1. Lagoon dunes, after the Lençóis Maranhenses in Brazil: about 300 km2 of white
   dunes under 40 m, on a hot coast with one rainy season, down the wind of the
   mouth of a river. The lagoons of `fine_water` are those of the end of the
   rains. Most dry out before the next ones.
2. Tepuis, after those of Venezuela: tables of quartzite with walls of up to
   900 m, in a hot and wet land.
3. Stone pillars, after Zhangjiajie in China: sandstone, in a mild and wet land.
4. River towers, after Yangshuo in China: limestone, on a warm plain with a river.
5. Drowned towers, after Ha Long Bay in Vietnam: the same towers in a warm bay.
6. The highest waterfall. Only on the fine relief, and its area is 0.
7. Rock drums, after Meteora in Greece: a few huge towers of conglomerate, in a
   temperate land.
8. Sea stacks, after the Old Man of Hoy in Scotland: cliffs of 150 m and stacks,
   on a coast of the north.
9. Blue hole, after the one of Belize: a round hole 125 m deep in the lagoon of an
   atoll. Only on the fine relief.
10. Pink lake, after Lake Natron in Tanzania: the salt lake that is warmest, driest
    and shallowest for its size. The other salt lakes are pale.
11. Giant crater, after Ngorongoro in Tanzania: a volcano that fell in, 20 km wide
    and about 600 m deep, with savanna and a small lake on its floor. In volcanic
    country, warm and half dry.
12. Ring lake, after Manicouagan in Canada: old glaciers dug out the ring that a
    meteor left. 28 km wide, on the cold shield. The ring is narrow, about 2.7 km, and
    up to eight valleys around it are drowned. An island must leave water along both
    shores, or it closes the ring.
13. Meteor crater, after the one of Arizona: a young bowl of 2.6 km with a raised
    rim, in a flat desert away from hills and lakes. Only on the fine relief.
14. Granite valley, after Yosemite in California: a trough with walls of up to 1 km,
    where side streams fall. It often holds the highest waterfall. Only on the fine
    relief.
15. Inland delta, after the Okavango in Botswana: a river spreads over a flat plain in
    the desert, 45 km from the sea at the very least, and the air takes most of its
    water. Channels lined with reeds, flooded grass and islands. There `fine_water` is
    the height of the flood, under 40 cm on the grass.

2 to 5 and 7 are steps of one story: cracks open in a thick rock and its walls
move back. They come after the erosion of the fine relief, as rain sinks into
such rock. Their walls are thinner than its cells, so it holds their mean height.
`standing.rs` stands them up again in their true shape on the finest cells, from the same places, with
smaller ones between: without it erosion left round green hills. The plateau of the sea stacks gets its
sea cliff there too. Tepuis are tables, and stay as they are.

11, 12 and 15 are hollows of both maps, made by `World::hollow` after the last epoch.
The balance of the lakes then fills them, so the crater and the delta need the right
share of water: too little leaves salt, too much drowns the grass. No glacier or river
may cut the banks of the ring lake, or it runs empty.

Erosion wears a young crater down, and its cells are too wide for a sharp rim. So the
shapes of 11 and 13 are set down again after the erosion of the fine relief
(`Hollows::renew`, `Meteor::dig`), then once more on the finest cells (`Land::renew` in
`local.rs`), with gullies in their walls and the rubble around them.

`karst` tells how far rain has dissolved bare limestone, from 0 to 1. The layer
`waterfalls` lists the falls of the fine relief: east, north, height in metres
and flow in m3/s.

## Testing

    cargo test
    cargo clippy --all-targets

Python, only when `experiments/` changes:

    cd experiments
    .venv/bin/python -m unittest discover -p 'test_*.py'

The Python suite takes about 5 minutes. Run the test file concerned while
working, the whole suite at the end. Look at the picture before believing a number.

Files of a trial (pictures, worlds, scripts, old builds) go to `target/trial`. Empty that
folder once done with the trial: old worlds had filled it with gigabytes.

## Profiling

Profile the code when speed matters, rather than guess what is slow. Debug
symbols go in a build of their own:

    CARGO_PROFILE_RELEASE_DEBUG=true cargo build --release --target-dir target/profile
    perf record -o target/perf.data target/profile/release/world-builder --cell 18 --out target/profile/world.npz
    perf report -i target/perf.data

`perf` needs `kernel.perf_event_paranoid` at 2 or lower to record our own
programs. If `cat /proc/sys/kernel/perf_event_paranoid` shows more, ask the
user to change it. Do not change it yourself, nor work around it.

At 2, the kernel refuses call chains: with `-g` (or any `--call-graph`) `perf` says "Failure to open
any events for recording", even for `true`. Without it, it works, and tells which functions are slow
but not who calls them. To know the callers, ask the user for level 1. (Seen with perf 7.0.14 on
Linux 7.0.0-48, December 2026.)

A faster version must give the same world, byte for byte: keep an atlas from
before, and compare all layers. Sums and ties depend on the order of the cells, so
a loop that is made parallel must keep that order. Fat link-time optimisation was
tried: it saves less than a second a world and costs 34 more for each build.

## Commits

No AI model or agent is ever added to a commit: no `Co-Authored-By`, no
"Generated with", neither author nor committer. Claude's part is recorded in
`CONTRIBUTORS.md` and nowhere else.
