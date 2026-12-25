//! A picture of an atlas: relief on the left, biomes on the right, north up.

use crate::atlas::{Atlas, Values};
use crate::biomes::{BIOMES, ICE, LAKE, SEA_ICE, STEPPE};
use crate::grid::{AROUND, Grid};
use crate::world::YEAR;
use rayon::prelude::*;
use std::io;
use std::path::Path;

type Color = [f64; 3];

/// Pixels per kilometre.
const SCALE: f64 = 1.5;
/// Space between the two maps, in pixels.
const GAP: usize = 24;
/// Rivers below this many m3/s are not drawn.
const DRAWN: f32 = 5.0;
const LAKE_COLOR: Color = [59.0, 164.0, 203.0];
const RIVER_COLOR: Color = [29.0, 98.0, 145.0];
const BARE: Color = [128.0, 116.0, 106.0];
const SPRING: Color = [31.0, 163.0, 107.0];

const LAND: [(f64, Color); 9] = [
    (0.0, [74.0, 134.0, 106.0]),
    (100.0, [105.0, 156.0, 100.0]),
    (300.0, [154.0, 178.0, 107.0]),
    (550.0, [200.0, 187.0, 124.0]),
    (850.0, [198.0, 158.0, 105.0]),
    (1150.0, [164.0, 123.0, 95.0]),
    (1500.0, [150.0, 126.0, 116.0]),
    (1900.0, [210.0, 202.0, 183.0]),
    (2350.0, [254.0, 251.0, 242.0]),
];
const SEA: [(f64, Color); 5] = [
    (-1000.0, [10.0, 35.0, 60.0]),
    (-400.0, [19.0, 59.0, 86.0]),
    (-150.0, [23.0, 88.0, 114.0]),
    (-50.0, [40.0, 136.0, 149.0]),
    (0.0, [112.0, 191.0, 180.0]),
];

fn mix(a: Color, b: Color, t: f64) -> Color {
    [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t)
}

fn palette(stops: &[(f64, Color)], v: f64) -> Color {
    let k = stops
        .partition_point(|s| s.0 <= v)
        .clamp(1, stops.len() - 1);
    let (low, high) = (stops[k - 1], stops[k]);
    mix(
        low.1,
        high.1,
        ((v - low.0) / (high.0 - low.0)).clamp(0.0, 1.0),
    )
}

/// Read values between cell centres. `at` is in cells from the corner.
fn between<const N: usize>(grid: &Grid, v: &[[f64; N]], at: (f64, f64)) -> [f64; N] {
    let split = |v: f64, n: usize| {
        let v = (v - 0.5).clamp(0.0, (n - 1) as f64);
        let i = (v as usize).min(n - 2);
        (i, v - i as f64)
    };
    let ((j, x), (i, y)) = (split(at.0, grid.cols), split(at.1, grid.rows));
    let c = i * grid.cols + j;
    std::array::from_fn(|k| {
        let south = v[c][k] * (1.0 - x) + v[c + 1][k] * x;
        let north = v[c + grid.cols][k] * (1.0 - x) + v[c + grid.cols + 1][k] * x;
        south * (1.0 - y) + north * y
    })
}

/// How far each place lies under the surface of a lake, negative on its banks.
/// The outline then follows the ground instead of the cells.
fn flooded(grid: &Grid, z: &[f32], water: &[f32]) -> Vec<[f64; 1]> {
    const SHALLOW: f64 = 1.5;
    grid.each(|i, j| {
        let c = i * grid.cols + j;
        let depth = water[c] as f64;
        if depth > SHALLOW {
            return [depth - SHALLOW];
        }
        let surface = AROUND
            .iter()
            .filter_map(|&side| grid.near(i, j, side))
            .filter(|&n| water[n] as f64 > SHALLOW)
            .map(|n| (z[n] + water[n]) as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        [(surface - z[c] as f64 - SHALLOW).clamp(-120.0, -0.25)]
    })
}

struct Canvas {
    wide: usize,
    high: usize,
    pixels: Vec<Color>,
}

impl Canvas {
    fn blend(&mut self, x: isize, y: isize, color: Color, share: f64) {
        if (0..self.wide as isize).contains(&x) && (0..self.high as isize).contains(&y) {
            let p = &mut self.pixels[y as usize * self.wide + x as usize];
            *p = mix(*p, color, share.clamp(0.0, 1.0));
        }
    }

    /// A line with round ends. A dot when both ends are the same.
    fn line(&mut self, a: (f64, f64), b: (f64, f64), width: f64, color: Color) {
        let reach = width / 2.0 + 1.0;
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let span = |a: f64, b: f64| {
            (a.min(b) - reach).floor() as isize..=(a.max(b) + reach).ceil() as isize
        };
        for y in span(a.1, b.1) {
            for x in span(a.0, b.0) {
                let (u, v) = (x as f64 + 0.5 - a.0, y as f64 + 0.5 - a.1);
                let t = ((u * dx + v * dy) / (dx * dx + dy * dy).max(1e-9)).clamp(0.0, 1.0);
                let away = (u - t * dx).hypot(v - t * dy);
                self.blend(x, y, color, width / 2.0 + 0.5 - away);
            }
        }
    }
}

impl Atlas {
    fn real(&self, name: &str) -> &[f32] {
        match self.layer(name) {
            Values::F32(v) => v,
            _ => panic!("{name} does not hold real numbers"),
        }
    }

    fn flags(&self, name: &str) -> &[bool] {
        match self.layer(name) {
            Values::Bool(v) => v,
            _ => panic!("{name} does not hold flags"),
        }
    }

    /// One map from the colour of each cell and its shading, rivers and lakes
    /// drawn finer than the cells.
    fn map(&self, colors: &[Color], hidden: &[bool]) -> Canvas {
        let grid = &self.grid;
        let scale = SCALE * grid.h / 1000.0;
        let wide = (grid.cols as f64 * scale).round() as usize;
        let high = (grid.rows as f64 * scale).round() as usize;
        let mut pixels = vec![[0.0; 3]; wide * high];
        pixels
            .par_chunks_mut(wide)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, p) in row.iter_mut().enumerate() {
                    let up = (high - y) as f64 - 0.5;
                    *p = between(grid, colors, ((x as f64 + 0.5) / scale, up / scale));
                }
            });
        let mut canvas = Canvas { wide, high, pixels };
        let (river, q, width) = (self.flags("river"), self.real("q"), self.real("width"));
        let Values::I32(step) = self.layer("step") else {
            panic!("steps are whole numbers")
        };
        let padded = (grid.cols + 2 * crate::grid::PAD) as f64;
        for c in 0..grid.cells() {
            if !river[c] || q[c] < DRAWN * YEAR as f32 || hidden[c] {
                continue;
            }
            let north = (step[c] as f64 / padded).round();
            let east = step[c] as f64 - north * padded;
            let (x, y) = grid.place(c);
            let at = |x: f64, y: f64| (x / grid.h * scale, high as f64 - y / grid.h * scale);
            let to = at(x + east * grid.h, y + north * grid.h);
            canvas.line(
                at(x, y),
                to,
                1.0 + (width[c] as f64 / 32.0).sqrt().min(3.0),
                RIVER_COLOR,
            );
        }
        let depth = flooded(grid, self.real("z"), self.real("water"));
        let row = |y: usize| (high - y) as f64 - 0.5;
        canvas
            .pixels
            .par_chunks_mut(wide)
            .enumerate()
            .for_each(|(y, line)| {
                for (x, p) in line.iter_mut().enumerate() {
                    let at =
                        |dx: f64, dy: f64| ((x as f64 + 0.5 + dx) / scale, (row(y) + dy) / scale);
                    // Four samples smooth the shore.
                    let wet = [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)]
                        .iter()
                        .filter(|&&(dx, dy)| between(grid, &depth, at(dx, dy))[0] > 0.0)
                        .count();
                    *p = mix(*p, LAKE_COLOR, wet as f64 / 4.0);
                }
            });
        canvas
    }

    pub fn draw(&self, path: &Path) -> io::Result<()> {
        let grid = &self.grid;
        let z: Vec<f64> = self.real("z").iter().map(|&v| v as f64).collect();
        let slope = grid.gradient(&z);
        let sea = self.flags("sea");
        let Values::U8(biome) = self.layer("biome") else {
            panic!("biomes are bytes")
        };
        let light = |c: usize, base: f64, depth: f64, soft: f64| {
            let (dy, dx) = slope[c];
            let slant = (dx + dy) / (soft + dx * dx + dy * dy).sqrt();
            (base - depth * slant).clamp(0.5, 1.3)
        };
        let shaded = |color: Color, light: f64| color.map(|v| (v * light).min(255.0));
        let relief = grid.each(|i, j| {
            let c = i * grid.cols + j;
            if sea[c] {
                palette(&SEA, z[c])
            } else {
                shaded(palette(&LAND, z[c]), light(c, 0.96, 0.45, 0.015))
            }
        });
        let life = grid.each(|i, j| {
            let c = i * grid.cols + j;
            // The outline of the lakes is drawn later.
            let kind = if biome[c] == LAKE { STEPPE } else { biome[c] };
            let color = BIOMES[kind as usize].rgb.map(f64::from);
            if sea[c] {
                return if kind == SEA_ICE {
                    color
                } else {
                    palette(&SEA, z[c])
                };
            }
            // Bare rock shows through on steep ground.
            let steep = slope[c].0.hypot(slope[c].1);
            let bare = if kind == ICE {
                0.0
            } else {
                ((steep - 0.09) / 0.16).clamp(0.0, 0.8)
            };
            shaded(mix(color, BARE, bare), light(c, 0.98, 0.5, 0.006))
        });
        let left = self.map(&relief, &vec![false; grid.cells()]);
        let ice: Vec<bool> = biome.iter().map(|&b| b == ICE).collect();
        let mut right = self.map(&life, &ice);
        if let Values::F64(oases) = self.layer("oases") {
            for spot in oases.chunks(3) {
                let k = SCALE / 1000.0;
                let at = (spot[0] * k, right.high as f64 - spot[1] * k);
                right.line(at, at, 10.0, [13.0, 63.0, 51.0]);
                right.line(at, at, 7.0, SPRING);
            }
        }

        let wide = left.wide + GAP + right.wide;
        let mut bytes = Vec::with_capacity(wide * left.high * 3);
        for y in 0..left.high {
            let row = |c: &Canvas| c.pixels[y * c.wide..(y + 1) * c.wide].to_vec();
            for p in [row(&left), vec![[18.0, 26.0, 34.0]; GAP], row(&right)].concat() {
                bytes.extend(p.map(|v| v.round() as u8));
            }
        }
        let file = io::BufWriter::new(std::fs::File::create(path)?);
        let mut encoder = png::Encoder::new(file, wide as u32, left.high as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.write_header()?.write_image_data(&bytes)?;
        Ok(())
    }
}
