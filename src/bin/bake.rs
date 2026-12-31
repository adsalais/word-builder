//! Carves a whole world on finer cells, and writes it at every level of the game into a
//! store. Tells how long it takes, how well the parts meet, and what each layer takes on
//! the disk.

use std::path::Path;
use std::process::exit;
use std::time::Instant;
use world_builder::biomes::MELTWATER_LAKE;
use world_builder::atlas::{Values, load};
use world_builder::finished::Finished;
use world_builder::glaciers::Sheet;
use world_builder::gpu::Gpu;
use world_builder::grid;
use world_builder::local::{LEVELS, Land};
use world_builder::progress;
use world_builder::seams::Row;
use world_builder::sheet;
use world_builder::streams::{Squares, Streams};
use world_builder::whole::Whole;
use world_store::tiles::{
    self, ALL_BARE, ALL_MUD, ATLAS, DRY, Layer, Region, Store, TOP, Wide, to_soil, to_steps,
};

const USAGE: &str = "\
bake WORLD.npz DEPTH FOLDER [MEGABYTES] [--progress]
  carves the world at 82 m (DEPTH 1), 41 m (2) or 20 m (3) into FOLDER: the store in
  `tiles`, the map in `world.png` and the wonders in `world.txt`. Takes
  MEGABYTES of the graphics card at most. With --progress, tells how much is done";

/// Rounds between two meetings of the chunks.
const TOGETHER: usize = 4;
/// Cells of the atlas that a part sees around itself.
const MARGIN: usize = 16;
/// Cells of the atlas on a side of a part. The first that the card has room for. Parts of
/// 256 take as long, three times the room, and hold more empty sea.
const PARTS: [usize; 2] = [128, 64];
/// Slopes where the ground begins to be bare rock, and where all of it is.
const BARE: [f32; 2] = [0.66, 0.9];
/// How much steeper ribs are taken to be, and gullies less so, for how high they stand over
/// the ground beside: snow and soil gather in gullies.
const RIBS: f32 = 2.5;
/// Depth of ice in metres that hides all rock.
const HIDDEN: f64 = 6.0;

fn main() {
    world_builder::limit_threads();
    let (told, words): (Vec<String>, Vec<String>) = std::env::args()
        .skip(1)
        .partition(|word| word == "--progress");
    if !told.is_empty() {
        progress::show();
    }
    let number = |k: usize| words.get(k)?.parse::<usize>().ok();
    let (Some(depth @ 1..=3), Some(folder)) = (number(1), words.get(2)) else {
        eprintln!("{USAGE}");
        exit(2);
    };
    if let Err(error) = bake(&words[0], depth, Path::new(folder), number(3)) {
        eprintln!("{error}");
        exit(1);
    }
}

type Failure = Box<dyn std::error::Error>;

fn bake(world: &str, depth: usize, folder: &Path, most: Option<usize>) -> Result<(), Failure> {
    let land = Land::open(Path::new(world))?;
    println!("{} km2 of lakes before glaciers", land.thawed_area());
    let mut gpu = Gpu::new().ok_or("no graphics card")?;
    gpu.most = most.map(|megabytes| megabytes << 20);
    let times = LEVELS[depth - 1].0;
    let margin = if depth > 1 { MARGIN } else { 0 };
    let cells = |part: usize| ((part + 2 * margin) * times).pow(2);
    let part = PARTS.into_iter().find(|&part| gpu.fits(cells(part)));
    let part = part.ok_or("the graphics card has too little room")?;
    let tiles = folder.join("tiles");
    if tiles.exists() {
        return Err(format!("{} is already there", tiles.display()).into());
    }
    std::fs::create_dir_all(folder)?;
    let store = Store::open(&tiles)?;
    println!(
        "{}: parts of {:.0} km, {} MB",
        gpu.name,
        part as f64 * land.grid.h / 1000.0,
        Gpu::bytes(cells(part)) >> 20
    );
    let start = Instant::now();
    progress::part(0.4, "rain over the whole world");
    let mut whole = Whole::new(&land, &gpu, TOGETHER);
    println!("82 m: {:.1} s", start.elapsed().as_secs_f64());

    progress::part(0.86, "the finest hills");
    let start = Instant::now();
    let mut steps = Vec::new();
    let level = ATLAS - times.ilog2();
    let (cols, rows) = (land.grid.cols, land.grid.rows);
    // Where nothing is carved, the atlas is enough.
    let atlas = |layer, value: &dyn Fn(usize) -> i32| {
        Wide::new(layer, cols, (0..cols * rows).map(value).collect())
    };
    let surface = |v: Option<f32>| v.map_or(DRY, to_steps);
    let mut heights = atlas(Layer::Height, &|c| to_steps(land.ground(c).0));
    let mut soils = atlas(Layer::Soil, &|c| to_soil(land.ground(c).1));
    let mut bares = atlas(Layer::Bare, &|_| 0);
    let ice = load(Path::new(world), &["fine_ice"])?.remove(0).values;
    let Values::F32(ice) = ice else {
        unreachable!("depths");
    };
    let mut waters = atlas(Layer::Water, &|c| surface(land.water(c)));
    let (side, around) = (part * times, margin * times);
    let mut ices = atlas(Layer::Ice, &|c| to_steps(ice[c]));
    let sheet = Sheet::new(&land, &ice);
    let mut south: Option<Row> = None;
    let mut finished = Finished::new(&land, &folder.join("ground.part"), side, times)?;
    // A row of parts is written once the one north of it is joined.
    for north in 0..=rows / part {
        let done = north as f64 / (rows / part) as f64;
        progress::at(done, "valleys and gullies, 41 m wide");
        let mut row = Row::new(cols / part, side, around);
        let at = |east: usize| (east * part, north * part);
        let land_there =
            |east: &usize| north < rows / part && !land.is_sea(at(*east), part, MARGIN);
        for east in (0..cols / part).filter(land_there) {
            let patch = whole.deepen(at(east), part, margin, depth, &gpu);
            let soil: Vec<u8> = patch.soil.iter().map(|v| to_soil(*v) as u8).collect();
            row.add(east, &patch.z, &soil, &mut steps);
        }
        whole.forget((north * part + part).saturating_sub(MARGIN));
        if let Some(mut done) = south.take() {
            done.join(&mut row, &mut steps);
            for east in (0..cols / part).filter(|&k| done.here[k]) {
                let from = (east * part, (north - 1) * part);
                let region =
                    |values| Region::new((from.0 * times, from.1 * times), level, side, values);
                let (z, soil) = done.chunk(east);
                finished.put((east, north - 1), &z)?;
                store.add(
                    region(soil.into_iter().map(i32::from).collect()),
                    &mut soils,
                )?;
                let water = land.waters(from, part, times);
                store.add(
                    region(water.into_iter().map(surface).collect()),
                    &mut waters,
                )?;
            }
        }
        south = Some(row);
    }
    // (Rivers need the room: nothing is carved on the card from here on.)
    drop((whole, gpu, south));
    println!("{:.0} m: {:.1} s", grid::side(level), start.elapsed().as_secs_f64());
    progress::part(0.96, "rivers find their beds");
    let start = Instant::now();
    let Values::U8(lives) = load(Path::new(world), &["fine_biome"])?.remove(0).values else {
        unreachable!("biomes are numbers of kinds");
    };
    let streams = Streams::new(&land, &finished, &ice, &lives);
    let (count, long) = streams.told();
    println!("{count} rivers, {long:.0} km, of which {:.0} km dry, laid in {:.1} s", streams.dry(), start.elapsed().as_secs_f64());
    let [cut, fill] = streams.fit(&finished);
    println!("cut into the ground: mean {:.2} m, 99% {:.1}, most {:.0}; filled under them: {:.2}, {:.1}, {:.0}", cut[0], cut[1], cut[2], fill[0], fill[1], fill[2]);
    let start = Instant::now();
    let squares = Squares::to_carve(&streams, grid::side(level));
    let chunks = finished.chunks();
    for (k, &(east, north)) in chunks.iter().enumerate() {
        progress::at(k as f64 / chunks.len() as f64, "rivers carve their beds");
        let from = (east * part, north * part);
        let first = (from.0 * times, from.1 * times);
        let mut z = finished.get((east, north))?;
        let icy = |c: usize| {
            let at = |k: usize, from: usize| (k as f64 + 0.5) / times as f64 + from as f64;
            land.grid.between(|c| [ice[c] as f64 / HIDDEN], (at(c % side, from.0), at(c / side, from.1)))[0].min(1.0)
        };
        let water = land.waters(from, part, times);
        let held: Vec<bool> = (0..z.len()).map(|c| water[c].is_some_and(|w| w > z[c])).collect();
        streams.carve(&squares, [first.0, first.1], side, grid::side(level), &mut z, |c| held[c] || icy(c) > 0.0);
        dam(&mut z, &water, side, |i, j| {
            let at = |k: isize, from: usize| (k as f64 + 0.5) * grid::side(level) + (from * times) as f64 * grid::side(level);
            land.water_at(at(j, from.0), at(i, from.1))
        });
        let ice = sheet.depths(from, side, times, &z);
        let bare = bare(&z, side, grid::side(level) as f32).into_iter().enumerate();
        let bare = bare.map(|(c, v)| if v > 0 { (v as f64 * (1.0 - ice[c] as f64 / HIDDEN).max(0.0)) as i32 } else { 0 });
        store.add(bare_region(from, times, side, bare.collect()), &mut bares)?;
        store.add(Region::new(first, level, side, ice.into_iter().map(to_steps).collect()), &mut ices)?;
        store.add(Region::new(first, level, side, z.into_iter().map(to_steps).collect()), &mut heights)?;
    }
    drop((squares, finished));
    println!("the ground carved to them: {:.1} s", start.elapsed().as_secs_f64());
    let start = Instant::now();
    progress::part(0.99, "water runs in the rivers");
    streams.write(&store)?;
    drop(streams);
    println!("their water: {:.1} s", start.elapsed().as_secs_f64());
    let start = Instant::now();
    progress::part(1.0, "rocks and biomes are written down");
    let same = load(Path::new(world), &["fine_biome", "fine_rock"])?;
    let mud = land.mud();
    let muds = atlas(Layer::Mud, &|c| (mud[c] * ALL_MUD as f32).round() as i32);
    let mut all = vec![heights, soils, waters, bares, muds, ices];
    let kinds = [Layer::Biome, Layer::Rock];
    all.extend(kinds.into_iter().zip(same).map(|(layer, from)| {
        let values = match from.values {
            Values::U8(v) if matches!(layer, Layer::Biome) => v.into_iter().enumerate().map(|(c, kind)| if land.thaws(c) { MELTWATER_LAKE } else { kind } as i32).collect(),
            Values::U8(v) => v.into_iter().map(i32::from).collect(),
            _ => unreachable!("these layers hold numbers of kinds"),
        };
        Wide::new(layer, cols, values)
    }));
    for wide in &all {
        store.close(wide)?;
    }
    // All that belongs to a world goes with it.
    for kind in ["png", "txt"] {
        let (from, to) = (Path::new(world).with_extension(kind), folder.join("world"));
        let to = to.with_extension(kind);
        if from.exists() && from != to {
            std::fs::copy(from, to)?;
        }
    }
    // Last, so that a world that was not finished has none.
    store.describe(&sheet::about(Path::new(world), level)?)?;
    store.finish()?;
    println!(
        "the rest of the store: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    tell(steps);
    sizes(&store);
    let dry = |c: &usize| !land.is_sea((c % cols, c / cols), 1, 0);
    let places: Vec<_> = (0..cols * rows)
        .step_by(4099)
        .filter(dry)
        .take(1000)
        .collect();
    let places: Vec<_> = places.iter().map(|c| (c % cols, c / cols)).collect();
    read(&store, level, &places)?;
    Ok(())
}

/// The share of bare rock that is kept: on cells of 82 m, as the game frays its borders with
/// noise, and finer cells would take as much room again.
fn bare_region(from: (usize, usize), times: usize, side: usize, mut bare: Vec<i32>) -> Region {
    let (mut n, mut times) = (side, times);
    while times > LEVELS[0].0 {
        let four = |c: usize| {
            let at = c / (n / 2) * 2 * n + c % (n / 2) * 2;
            (bare[at] + bare[at + 1] + bare[at + n] + bare[at + n + 1] + 2) / 4
        };
        bare = (0..n * n / 4).map(four).collect();
        (n, times) = (n / 2, times / 2);
    }
    let level = ATLAS - times.ilog2();
    Region::new((from.0 * times, from.1 * times), level, n, bare)
}

/// Where the store holds no more water, the ground is over that of the cells beside: a hollow there would be dry, with
/// a wall of water along it. `beyond`: the water of a cell (row, column) outside.
fn dam(z: &mut [f32], water: &[Option<f32>], n: usize, beyond: impl Fn(isize, isize) -> Option<f32>) {
    let at = |i: isize, j: isize| {
        let inside = (0..n as isize).contains(&i) && (0..n as isize).contains(&j);
        if inside { water[i as usize * n + j as usize] } else { beyond(i, j) }
    };
    for c in (0..n * n).filter(|&c| water[c].is_none()) {
        let (i, j) = ((c / n) as isize, (c % n) as isize);
        for k in (0..9).filter(|&k| k != 4) {
            if let Some(level) = at(i + k / 3 - 1, j + k % 3 - 1) {
                z[c] = z[c].max(level + 0.4);
            }
        }
    }
}

/// How much of each cell is bare rock, from the slope of `n` by `n` heights, `h` metres apart.
fn bare(z: &[f32], n: usize, h: f32) -> Vec<i32> {
    let slope = |low: usize, high: usize, step: usize| {
        (z[high] - z[low]) / (((high - low) / step).max(1) as f32 * h)
    };
    let part = |c: usize| {
        let (i, j) = (c / n, c % n);
        let east = slope(c - (j > 0) as usize, c + (j + 1 < n) as usize, 1);
        let south = if i > 0 { c - n } else { c };
        let north = if i + 1 < n { c + n } else { c };
        let steep = east.hypot(slope(south, north, n));
        // (Only between two sides: a slope alone is no rib.)
        let over = |step: usize, inside: bool| {
            if inside {
                z[c] - (z[c - step] + z[c + step]) / 2.0
            } else {
                0.0
            }
        };
        let rib = over(2, j > 1 && j + 2 < n) + over(2 * n, i > 1 && i + 2 < n);
        let steep = steep + (RIBS * rib / (4.0 * h)).clamp(-0.4, 0.4) * steep.min(1.0);
        let part = grid::ramp(((steep - BARE[0]) / (BARE[1] - BARE[0])) as f64);
        (part * ALL_BARE as f64).round() as i32
    };
    (0..n * n).map(part).collect()
}

fn sizes(store: &Store) {
    let counts = store.counts.lock().expect("no other thread failed");
    let names = Layer::ALL.iter().map(|l| l.name()).chain(["rivers"]);
    let mega = |bytes: usize| bytes as f64 / 1e6;
    let mut all = 0;
    for (name, levels) in names.zip(counts.iter()) {
        let whole: usize = levels.iter().map(|c| c.bytes).sum();
        all += whole;
        let each = levels.iter().enumerate().rev().filter(|v| v.1.kept > 0);
        let each = each.map(|(level, c)| {
            let share = 100 * c.left_out / (c.kept + c.left_out);
            format!("{level}: {:.1} ({share}% left out)", mega(c.bytes))
        });
        let each: Vec<_> = each.collect();
        println!("{name}: {:.1} MB; levels {}", mega(whole), each.join(", "));
    }
    println!("all: {:.1} MB", mega(all));
}

/// How long all layers of a tile take to read, with the parents in memory.
fn read(store: &Store, level: u32, places: &[(usize, usize)]) -> Result<(), Failure> {
    let wide = 1 << (ATLAS - level);
    let place = |&(x, y): &(usize, usize)| (x * wide / tiles::SIDE, y * wide / tiles::SIDE);
    let mut spent = 0.0;
    for (x, y) in places.iter().map(place) {
        for layer in Layer::ALL {
            let parent = store.tile(layer, level + 1, x / 2, y / 2)?;
            let parent = parent.expect("inside the map");
            let start = Instant::now();
            let tile = store.child(layer, (level, x, y), &parent)?;
            spent += start.elapsed().as_secs_f64();
            assert_eq!(tile.len(), tiles::SIDE * tiles::SIDE);
        }
    }
    println!(
        "all layers of a tile of {:.0} m: {:.0} us with their parents (levels up to {TOP})",
        grid::side(level),
        spent / places.len() as f64 * 1e6
    );
    Ok(())
}

/// How high the steps are that the joins between parts make in the ground.
fn tell(mut steps: Vec<f32>) {
    if steps.is_empty() {
        return;
    }
    steps.sort_unstable_by(f32::total_cmp);
    let at = |part: f64| steps[(part * (steps.len() - 1) as f64) as usize];
    println!(
        "steps where parts join: 99% under {:.3} m, 99.9% under {:.3}, 99.99% under {:.2}, most {:.1}",
        at(0.99),
        at(0.999),
        at(0.9999),
        at(1.0)
    );
}
