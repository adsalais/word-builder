//! Carves neighbouring patches, each on its own, and tells how long they take.

use std::path::Path;
use std::process::exit;
use std::time::Instant;
use world_builder::atlas::{Layer, Values, save};
use world_builder::local::{Land, SIDE};

const USAGE: &str = "\
local WORLD.npz EAST NORTH MARGIN OUT.npz [COUNT]
  carves COUNT patches (2) from west to east, the first around the place EAST
  NORTH in km, each with MARGIN metres around it";

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let number = |k: usize| words.get(k).and_then(|v| v.parse::<f64>().ok());
    let (Some(east), Some(north), Some(margin), Some(out)) =
        (number(1), number(2), number(3), words.get(4))
    else {
        eprintln!("{USAGE}");
        exit(2);
    };
    let start = Instant::now();
    let land = Land::open(Path::new(&words[0])).unwrap_or_else(|error| {
        eprintln!("cannot read {}: {error}", words[0]);
        exit(1);
    });
    println!("atlas read in {:.2} s", start.elapsed().as_secs_f64());
    let first = [east, north].map(|v| (v * 1000.0 / SIDE) as usize);
    let mut layers = Vec::new();
    const NAMES: [[&str; 4]; 4] = [
        ["z0", "soil0", "wet0", "flow0"],
        ["z1", "soil1", "wet1", "flow1"],
        ["z2", "soil2", "wet2", "flow2"],
        ["z3", "soil3", "wet3", "flow3"],
    ];
    let count = number(5).unwrap_or(2.0) as usize;
    for (k, names) in NAMES.iter().enumerate().take(count) {
        let start = Instant::now();
        let patch = land.carve((first[0] + k, first[1]), margin);
        let n = patch.frame.n;
        println!(
            "patch {k}: {n} x {n} cells of {:.2} m in {:.2} s",
            patch.frame.h,
            start.elapsed().as_secs_f64()
        );
        let values = [
            Values::F32(patch.z),
            Values::F32(patch.soil),
            Values::Bool(patch.wet),
            Values::F32(patch.flow),
        ];
        layers.extend(names.iter().zip(values).map(|(name, values)| Layer {
            name,
            shape: vec![n, n],
            values,
        }));
        layers.push(Layer {
            name: ["corner0", "corner1", "corner2", "corner3"][k],
            shape: vec![2],
            values: Values::F64(patch.frame.corner.to_vec()),
        });
    }
    if let Err(error) = save(Path::new(out), &layers) {
        eprintln!("cannot write {out}: {error}");
        exit(1);
    }
}
