# Working in this repository

world-builder generates the world of a game: one seed, played for a long time.
Diverse and surprising landscapes matter more than physical accuracy.

## Where things are

- `src/`: the generator in Rust. `world.rs` runs the epochs, `relief.rs` then
  carves the final relief at 250 m, `atlas.rs` lists what is saved.
  `lakes.rs` balances what each lake receives with what it loses.
  `tables.rs` places the tablelands and moves their cliffs back.
  `fjords.rs` raises highlands on cold coasts, then cuts the troughs of old
  glaciers through them and lets the glaciers of today flow down.
  `life.rs` finds the biomes of the fine relief.
  `shores.rs` gives lakes their deltas and swamps, and spreads the air of the
  sea and the lakes over the land, once the epochs are over.
  `dunes.rs` finds where the wind gathers the sand of the deserts, and lays the
  dunes on the fine relief.
  `wonders.rs` places the natural wonders.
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

- Look at `free -g` first. Under 4 GB available, wait or ask.
- Measured for one Python world: 1.6 GB to create at 4 km, 1.3 GB and 8.5
  minutes for a whole run at 2 km. Measure a finer grid alone
  (`/usr/bin/time -v`) before relying on it.
- Whole runs in Rust: 5.0 GB and 120 seconds with the relief at 250 m, 1.9 GB
  and 50 seconds without it (`--fine 0`), 0.6 GB and 18 seconds without it at
  2 km. Memory traffic is the limit, not arithmetic: 4 threads are as fast as
  16. Fewer passes over the grid help more than faster formulas.
- Try an idea on the coarsest grid that shows it (`--cells 128` or `256`).

## Building a world

    cargo run --release -- --seed 42 --out worlds/world-42.npz

It simulates cells of 1 km, then carves a relief of 250 m. It writes the atlas
and a picture (`.png`): the relief, the biomes and a legend of their colours,
drawn from the 250 m map.
`--spacing 2000` gives much the same world, faster. `--fine 0` leaves out the
relief, `--fine 1000` tries it on wide cells.

The layers `fine_*` hold the relief: height, rock, sediment, lake depth, river
flow, ice and biome. The others describe the same world at 1 km. Rivers have the
same course in both, within one cell. Mesas and canyons only exist in the fine
relief: at 1 km their province is a plain, up to 300 m lower than their tops.
The layer `tablelands` lists the provinces: east, north and radius in metres,
and style (0 buttes, 1 stepped canyons, 2 towers).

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
must scale with `Grid::detail`, or a finer grid weakens it.

## Natural wonders

A natural wonder is a feature that happens once in the world. Each one looks for
the best place that its nature allows, and a world without any such place goes
without it. The layer `wonders` lists them: kind, east, north and area in km2.

1. Lagoon dunes, after the Lençóis Maranhenses in Brazil: about 300 km2 of white
   dunes under 40 m, on a hot coast with one rainy season, down the wind of the
   mouth of a river. The lagoons of `fine_water` are those of the end of the
   rains. Most dry out before the next ones.

## Testing

    cargo test
    cargo clippy --all-targets

Python, only when `experiments/` changes:

    cd experiments
    .venv/bin/python -m unittest discover -p 'test_*.py'

The Python suite takes about 5 minutes. Run the test file concerned while
working, the whole suite at the end. Look at the picture before believing a number.

## Profiling

Profile the code when speed matters, rather than guess what is slow. Debug
symbols go in a build of their own:

    CARGO_PROFILE_RELEASE_DEBUG=true cargo build --release --target-dir target/profile
    perf record -g -o target/perf.data target/profile/release/world-builder --spacing 2000 --out target/profile/world.npz
    perf report -i target/perf.data

`perf` needs `kernel.perf_event_paranoid` at 2 or lower to record our own
programs. If `cat /proc/sys/kernel/perf_event_paranoid` shows more, ask the
user to change it. Do not change it yourself, nor work around it.

## Commits

No AI model or agent is ever added to a commit: no `Co-Authored-By`, no
"Generated with", neither author nor committer. Claude's part is recorded in
`CONTRIBUTORS.md` and nowhere else.
