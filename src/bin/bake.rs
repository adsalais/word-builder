//! Carves a whole world on finer cells, one chunk of the map after the other, and
//! tells how long it takes and how well the chunks meet.

use std::path::Path;
use std::process::exit;
use std::time::Instant;
use world_builder::atlas::{Layer, Values, save};
use world_builder::gpu::Gpu;
use world_builder::local::{LEVELS, Land};

const USAGE: &str = "\
bake WORLD.npz MARGIN DEPTH OUT.npz
  carves every chunk that is not all sea, with MARGIN more cells of the atlas around,
  on DEPTH grids: 1 for 82 m, 2 for 41 m, 3 for 20 m. Writes the heights at 82 m";

/// Cells of the atlas on a side of a chunk.
const SIDE: usize = 256;

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let number = |k: usize| words.get(k)?.parse::<usize>().ok();
    let (Some(margin), Some(depth), Some(out)) = (number(1), number(2), words.get(3)) else {
        eprintln!("{USAGE}");
        exit(2);
    };
    let land = Land::open(Path::new(&words[0])).unwrap_or_else(|error| {
        eprintln!("cannot read {}: {error}", words[0]);
        exit(1);
    });
    let gpu = Gpu::new().unwrap_or_else(|| {
        eprintln!("no graphics card");
        exit(1);
    });
    let start = Instant::now();
    let times = LEVELS[depth - 1].0;
    // Cells of the finest grid in one of 82 m.
    let wide = times / LEVELS[0].0;
    let (cols, rows) = (land.grid.cols, land.grid.rows);
    let width = cols * LEVELS[0].0;
    let mut map = vec![0f32; width * rows * LEVELS[0].0];
    let (side, around) = (SIDE * times, margin * times);
    // Heights that the last chunks give to the first row or column of the next one.
    let mut above: Vec<Option<Vec<f32>>> = vec![None; cols / SIDE];
    let mut gaps: Vec<f32> = Vec::new();
    let (mut made, mut erosion) = (0, 0.0);
    for north in 0..rows / SIDE {
        let mut beside: Option<Vec<f32>> = None;
        for (east, above) in above.iter_mut().enumerate() {
            let at = (east * SIDE, north * SIDE);
            if land.is_sea(at, SIDE, margin) {
                (*above, beside) = (None, None);
                continue;
            }
            let patch = land.carve(at, SIDE, margin, depth, Some(&gpu));
            (made, erosion) = (made + 1, erosion + patch.erosion);
            let n = patch.frame.n;
            let cell = |i: usize, j: usize| (i + around) * n + j + around;
            let column = |j: usize| (0..side).map(|i| cell(i, j)).collect::<Vec<_>>();
            let row = |i: usize| (0..side).map(|j| cell(i, j)).collect::<Vec<_>>();
            for (other, cells) in [(&beside, column(0)), (&*above, row(0))] {
                let Some(other) = other else { continue };
                let dry = cells.iter().zip(other).filter(|(c, _)| !patch.wet[**c]);
                gaps.extend(dry.map(|(&c, other)| (patch.z[c] - other).abs()));
            }
            let read = |cells: Vec<usize>| Some(cells.iter().map(|&c| patch.z[c]).collect());
            (beside, *above) = (read(column(side)), read(row(side)));
            // Each wide cell is the mean of those inside it.
            let share = 1.0 / (wide * wide) as f32;
            for i in 0..side {
                for j in 0..side {
                    let (y, x) = (
                        north * SIDE * LEVELS[0].0 + i / wide,
                        east * SIDE * LEVELS[0].0 + j / wide,
                    );
                    map[y * width + x] += patch.z[cell(i, j)] * share;
                }
            }
        }
    }
    println!(
        "{made} chunks on cells of {:.2} m in {:.1} s, {erosion:.1} s of it erosion",
        land.grid.h / times as f64,
        start.elapsed().as_secs_f64()
    );
    gaps.sort_unstable_by(f32::total_cmp);
    let at = |part: f64| gaps[(part * (gaps.len() - 1) as f64) as usize];
    let square = gaps.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
    println!(
        "gaps between chunks: median {:.2} m, 90% under {:.2}, 99% under {:.2}, most {:.1}, rms {:.2}",
        at(0.5),
        at(0.9),
        at(0.99),
        at(1.0),
        (square / gaps.len() as f64).sqrt()
    );
    let layer = Layer {
        name: "z",
        shape: vec![rows * LEVELS[0].0, width],
        values: Values::F32(map),
    };
    if let Err(error) = save(Path::new(out), &[layer]) {
        eprintln!("cannot write {out}: {error}");
        exit(1);
    }
}
