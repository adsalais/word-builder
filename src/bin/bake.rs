//! Carves a whole world on finer cells, and writes its heights at every level of the
//! game into a store. Tells how long it takes, how well the chunks meet, and what each
//! level takes on the disk.

use std::path::Path;
use std::process::exit;
use std::time::Instant;
use world_builder::gpu::Gpu;
use world_builder::local::{LEVELS, Land};
use world_builder::seams::Row;
use world_builder::tiles::{self, Count, Store, TOP};
use world_builder::whole::{SIDE, Whole};

const USAGE: &str = "\
bake WORLD.npz DEPTH FOLDER [MARGIN]
  carves the world at 82 m (DEPTH 1), 41 m (2) or 20 m (3) into the store in FOLDER. Finer
  cells are carved chunk by chunk, with MARGIN cells of the atlas around (16)";

/// Rounds between two meetings of the chunks.
const TOGETHER: usize = 4;
/// Level of the cells of the atlas.
const ATLAS: u32 = 15;

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let number = |k: usize| words.get(k)?.parse::<usize>().ok();
    let (Some(depth @ 1..=3), Some(folder)) = (number(1), words.get(2)) else {
        eprintln!("{USAGE}");
        exit(2);
    };
    let margin = number(3).unwrap_or(16);
    if let Err(error) = bake(&words[0], depth, Path::new(folder), margin) {
        eprintln!("{error}");
        exit(1);
    }
}

fn bake(
    world: &str,
    depth: usize,
    folder: &Path,
    margin: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let land = Land::open(Path::new(world))?;
    let gpu = Gpu::new().ok_or("no graphics card")?;
    if folder.exists() {
        return Err(format!("{} is already there", folder.display()).into());
    }
    let store = Store::open(folder)?;
    let start = Instant::now();
    let mut whole = Whole::new(&land, &gpu, TOGETHER);
    println!("82 m: {:.1} s", start.elapsed().as_secs_f64());

    let start = Instant::now();
    let times = LEVELS[depth - 1].0;
    let level = ATLAS - times.ilog2();
    let mut counts = vec![Count::default(); TOP as usize + 1];
    let mut writing = 0.0;
    let mut add = |at, level, heights: &[f32]| -> fjall::Result<()> {
        let start = Instant::now();
        for (sum, count) in counts.iter_mut().zip(store.add(at, level, heights)?) {
            sum.kept += count.kept;
            sum.left_out += count.left_out;
            sum.bytes += count.bytes;
        }
        writing += start.elapsed().as_secs_f64();
        Ok(())
    };
    let chunks: Vec<_> = whole.chunks().collect();
    let (cols, rows) = (land.grid.cols / SIDE, land.grid.rows / SIDE);
    let (side, around) = (SIDE * times, margin * times);
    let mut steps = Vec::new();
    let mut south: Option<Row> = None;
    // A row of chunks is written once the one north of it is joined.
    for north in 0..=rows {
        let mut row = Row::new(cols, side, around);
        for at in chunks.iter().copied().filter(|at| at.1 == north) {
            let patch = whole.deepen(at, margin, depth, &gpu);
            whole.forget(at);
            row.add(at.0, &patch.z, &mut steps);
        }
        if let Some(mut done) = south.take() {
            done.join(&mut row, &mut steps);
            for east in 0..cols {
                let at = (east, north - 1);
                if done.here[east] {
                    add(at, level, &done.chunk(east))?;
                } else {
                    // The sea floor of the atlas is enough.
                    let first = at.1 * SIDE * land.grid.cols + at.0 * SIDE;
                    let rows =
                        (0..SIDE).flat_map(|i| land.heights(first + i * land.grid.cols, SIDE));
                    add(at, ATLAS, &rows.copied().collect::<Vec<f32>>())?;
                }
            }
        }
        south = Some(row);
    }
    store.finish()?;
    println!(
        "{:.0} m and the store: {:.1} s, {writing:.1} s of it writing",
        tiles_side(level),
        start.elapsed().as_secs_f64()
    );
    tell(steps);
    let mut all = 0;
    for (level, count) in counts.iter().enumerate().rev().filter(|v| v.1.kept > 0) {
        all += count.bytes;
        println!(
            "level {level} ({:.0} m): {} tiles, {} left out, {:.1} MB, {:.1} MB with those above",
            tiles_side(level as u32),
            count.kept,
            count.left_out,
            count.bytes as f64 / 1e6,
            all as f64 / 1e6
        );
    }
    read(&store, level, &chunks)?;
    Ok(())
}

fn tiles_side(level: u32) -> f64 {
    world_builder::grid::side(level)
}

/// How long a tile takes to read when its parent is in memory, and when nothing is.
fn read(store: &Store, level: u32, chunks: &[(usize, usize)]) -> fjall::Result<()> {
    const COUNT: usize = 2000;
    let wide = 1 << (TOP - level);
    let place = |k: usize| {
        let (east, north) = chunks[k * 7 % chunks.len()];
        let far = |k: usize| k * 7919 % wide;
        (east * wide + far(k), north * wide + far(k / 3 + 1))
    };
    let start = Instant::now();
    let mut sum = 0i64;
    for (x, y) in (0..COUNT).map(place) {
        let tile = store.tile(level, x, y)?.expect("inside the map");
        assert_eq!(tile.len(), tiles::SIDE * tiles::SIDE);
        sum += tile[0] as i64;
    }
    let alone = start.elapsed().as_secs_f64() / COUNT as f64;
    let parents: Vec<_> = (0..COUNT)
        .map(place)
        .map(|(x, y)| store.tile(level + 1, x / 2, y / 2))
        .collect::<fjall::Result<_>>()?;
    let start = Instant::now();
    for ((x, y), parent) in (0..COUNT).map(place).zip(&parents) {
        sum += store.child(level, x, y, parent.as_ref().expect("inside"))?[0] as i64;
    }
    println!(
        "a tile of {:.0} m: {:.0} us with its parent, {:.0} us alone (sum {sum})",
        tiles_side(level),
        start.elapsed().as_secs_f64() / COUNT as f64 * 1e6,
        alone * 1e6
    );
    Ok(())
}

/// How high the steps are that the joins between chunks make in the ground.
fn tell(mut steps: Vec<f32>) {
    if steps.is_empty() {
        return;
    }
    steps.sort_unstable_by(f32::total_cmp);
    let at = |part: f64| steps[(part * (steps.len() - 1) as f64) as usize];
    println!(
        "steps where chunks join: 99% under {:.3} m, 99.9% under {:.3}, 99.99% under {:.2}, most {:.1}",
        at(0.99),
        at(0.999),
        at(0.9999),
        at(1.0)
    );
}
