//! Carves one region of an atlas on finer cells, and tells how long it takes.

use std::path::Path;
use std::process::exit;
use std::time::Instant;
use world_builder::atlas::{Layer, Values, save};
use world_builder::gpu::Gpu;
use world_builder::local::{LEVELS, Land};

const USAGE: &str = "\
local WORLD.npz EAST NORTH SIDE MARGIN DEPTH cpu|gpu OUT.npz
  carves SIDE by SIDE cells of the atlas from the cell EAST NORTH, with MARGIN more
  all around, on DEPTH grids: 1 for 82 m, 2 for 41 m, 3 for 20 m, 4 for 10 m";

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let number = |k: usize| words.get(k)?.parse::<usize>().ok();
    let numbers: Option<Vec<usize>> = (1..6).map(number).collect();
    let (Some([east, north, side, margin, depth]), Some(engine), Some(out)) =
        (numbers.as_deref(), words.get(6), words.get(7))
    else {
        eprintln!("{USAGE}");
        exit(2);
    };
    if !(1..=LEVELS.len()).contains(depth) || !["cpu", "gpu"].contains(&engine.as_str()) {
        eprintln!("{USAGE}");
        exit(2);
    }
    let start = Instant::now();
    let land = Land::open(Path::new(&words[0])).unwrap_or_else(|error| {
        eprintln!("cannot read {}: {error}", words[0]);
        exit(1);
    });
    println!("atlas read in {:.2} s", start.elapsed().as_secs_f64());
    let start = Instant::now();
    let gpu = (engine == "gpu").then(|| {
        Gpu::new().unwrap_or_else(|| {
            eprintln!("no graphics card");
            exit(1);
        })
    });
    if let Some(gpu) = &gpu {
        println!(
            "{} ready in {:.2} s",
            gpu.name,
            start.elapsed().as_secs_f64()
        );
    }
    let start = Instant::now();
    let patch = land.carve((*east, *north), *side, *margin, *depth, gpu.as_ref());
    let n = patch.frame.n;
    println!(
        "{n} x {n} cells of {:.2} m in {:.2} s, {:.2} s of it erosion",
        patch.frame.h,
        start.elapsed().as_secs_f64(),
        patch.erosion
    );
    let layer = |name, shape: &[usize], values| Layer {
        name,
        shape: shape.to_vec(),
        values,
    };
    let layers = [
        layer("z", &[n, n], Values::F32(patch.z)),
        layer("soil", &[n, n], Values::F32(patch.soil)),
        layer("wet", &[n, n], Values::Bool(patch.wet)),
        layer("flow", &[n, n], Values::F32(patch.flow)),
        layer("corner", &[2], Values::F64(patch.frame.corner.to_vec())),
    ];
    if let Err(error) = save(Path::new(out), &layers) {
        eprintln!("cannot write {out}: {error}");
        exit(1);
    }
}
