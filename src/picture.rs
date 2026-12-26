//! A picture of a world: relief, biomes, and what their colours mean. North up.

use crate::atlas::{Atlas, Values};
use crate::biomes::{AT_SEA, BIOMES, GLACIER, ICE, LAKE, LAKES, OCEAN, SEA_ICE, STEPPE};
use crate::grid::{AROUND, Grid};
use crate::relief::Relief;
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
/// Water less deep than this many metres is not drawn.
const SHALLOW: f64 = 1.5;
const LAKE_COLOR: Color = [59.0, 164.0, 203.0];
const RIVER_COLOR: Color = [29.0, 98.0, 145.0];
const BARE: Color = [128.0, 116.0, 106.0];
const SPRING: Color = [31.0, 163.0, 107.0];
/// Around the maps, and the text on it.
const PAPER: Color = [18.0, 26.0, 34.0];
const TEXT: Color = [226.0, 232.0, 236.0];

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

const FROZEN: [(f64, Color); 3] = [
    (5.0, [228.0, 236.0, 240.0]),
    (80.0, [206.0, 228.0, 240.0]),
    (300.0, [168.0, 208.0, 232.0]),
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

/// How far each place lies under the surface of a lake, negative on its banks.
/// The outline then follows the ground instead of the cells.
fn flooded(grid: &Grid, z: &[f32], water: &[f32]) -> Vec<[f64; 1]> {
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

/// Colour of land lit from the north-west.
fn lit(color: Color, (north, east): (f64, f64), base: f64, depth: f64, soft: f64) -> Color {
    let slant = (east + north) / (soft + east * east + north * north).sqrt();
    let light = (base - depth * slant).clamp(0.5, 1.3);
    color.map(|v| (v * light).min(255.0))
}

fn write(path: &Path, wide: usize, high: usize, bytes: &[u8]) -> io::Result<()> {
    let file = io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, wide as u32, high as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder
        .write_header()?
        .write_image_data(bytes)
        .map_err(io::Error::from)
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

    /// Text from `x` on, centred on the height `y`.
    fn text(&mut self, (wide, shapes): &(usize, Vec<u8>), x: usize, y: f64, text: &str) {
        let (across, high) = (wide / 95, shapes.len() / wide);
        let top = y as isize - high as isize / 2;
        for (k, letter) in text.bytes().enumerate() {
            let first = (letter - b' ') as usize * across;
            for (i, j) in (0..high).flat_map(|i| (0..across).map(move |j| (i, j))) {
                let share = shapes[i * wide + first + j] as f64 / 255.0;
                let x = (x + k * across + j) as isize;
                self.blend(x, top + i as isize, TEXT, share);
            }
        }
    }

    fn spring(&mut self, at: (f64, f64)) {
        self.line(at, at, 10.0, [13.0, 63.0, 51.0]);
        self.line(at, at, 7.0, SPRING);
    }

    /// Mark the oases, at `scale` pixels per metre.
    fn springs(&mut self, oases: &[[f64; 3]], scale: f64) {
        for [x, y, _] in oases {
            self.spring((x * scale, self.high as f64 - y * scale));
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
                    *p = grid.between(|c| colors[c], ((x as f64 + 0.5) / scale, up / scale));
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
                        .filter(|&&(dx, dy)| grid.between(|c| depth[c], at(dx, dy))[0] > 0.0)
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
        let relief = grid.each(|i, j| {
            let c = i * grid.cols + j;
            if sea[c] {
                palette(&SEA, z[c])
            } else {
                lit(palette(&LAND, z[c]), slope[c], 0.96, 0.45, 0.015)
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
            let bare = if [ICE, GLACIER].contains(&kind) {
                0.0
            } else {
                ((steep - 0.09) / 0.16).clamp(0.0, 0.8)
            };
            lit(mix(color, BARE, bare), slope[c], 0.98, 0.5, 0.006)
        });
        let left = self.map(&relief, &vec![false; grid.cells()]);
        let ice: Vec<bool> = biome.iter().map(|&b| b == ICE).collect();
        let mut right = self.map(&life, &ice);
        right.springs(&self.life.oases, SCALE / 1000.0);

        let key = legend(left.high, biome.iter().copied());
        join(path, &[left, right, key])
    }
}

/// Pictures side by side.
fn join(path: &Path, parts: &[Canvas]) -> io::Result<()> {
    let wide = parts.iter().map(|p| p.wide).sum::<usize>() + GAP * (parts.len() - 1);
    let high = parts[0].high;
    let mut bytes = Vec::with_capacity(wide * high * 3);
    for y in 0..high {
        for (k, part) in parts.iter().enumerate() {
            let gap = if k > 0 { GAP } else { 0 };
            let row = &part.pixels[y * part.wide..(y + 1) * part.wide];
            for p in vec![PAPER; gap].iter().chain(row) {
                bytes.extend(p.map(|v| v.round() as u8));
            }
        }
    }
    write(path, wide, high, &bytes)
}

/// Shapes of the characters from space to tilde, side by side: DejaVu Sans Mono.
fn letters() -> (usize, Vec<u8>) {
    let file = io::Cursor::new(include_bytes!("letters.png"));
    let mut reader = png::Decoder::new(file).read_info().expect("letters");
    let mut bytes = vec![0; reader.output_buffer_size().expect("letters")];
    let info = reader.next_frame(&mut bytes).expect("letters");
    (info.width as usize, bytes)
}

/// Names of the biomes that a world holds, with their share of its land.
fn legend(high: usize, biomes: impl Iterator<Item = u8>) -> Canvas {
    const WIDE: usize = 520;
    let mut count = [0usize; BIOMES.len()];
    biomes.for_each(|b| count[b as usize] += 1);
    let at_sea = |k: usize| AT_SEA.contains(&(k as u8));
    let land: usize = (0..count.len())
        .filter(|&k| !at_sea(k))
        .map(|k| count[k])
        .sum();
    let mut kinds: Vec<usize> = (0..count.len()).filter(|&k| count[k] > 0).collect();
    kinds.sort_by_key(|&k| (at_sea(k), std::cmp::Reverse(count[k])));
    let mut canvas = Canvas {
        wide: WIDE,
        high,
        pixels: vec![PAPER; WIDE * high],
    };
    let shapes = letters();
    let step = (high as f64 / (kinds.len() + 5) as f64).min(52.0);
    let row = |k: usize| (k as f64 + 1.0) * step;
    canvas.text(&shapes, 24, row(0), "biome");
    canvas.text(&shapes, WIDE - 24 - 13 * 15, row(0), "share of land");
    for (k, &kind) in kinds.iter().enumerate() {
        let y = row(k + 1);
        let color = BIOMES[kind].rgb.map(f64::from);
        canvas.line((42.0, y), (66.0, y), (step - 12.0).min(32.0), color);
        canvas.text(&shapes, 100, y, BIOMES[kind].name);
        if !at_sea(kind) {
            let share = match 100.0 * count[kind] as f64 / land.max(1) as f64 {
                v if v < 0.05 => "<0.1%".to_string(),
                v => format!("{v:.1}%"),
            };
            canvas.text(&shapes, WIDE - 24 - 15 * share.len(), y, &share);
        }
    }
    let y = row(kinds.len() + 1);
    canvas.line((30.0, y), (78.0, y), 5.0, RIVER_COLOR);
    canvas.text(&shapes, 100, y, "river");
    let y = row(kinds.len() + 2);
    canvas.spring((54.0, y));
    canvas.text(&shapes, 100, y, "oasis");
    canvas
}

impl Relief {
    /// The fine relief and its biomes, with their rivers and lakes.
    pub fn draw(&self, path: &Path, biome: &[u8], oases: &[[f64; 3]]) -> io::Result<()> {
        /// Side of a pixel in metres.
        const PIXEL: f64 = 500.0;
        let grid = &self.grid;
        // Rivers are drawn wider than they are, by their flow: 250 m for 1 m3/s,
        // 1.5 km for 200.
        let mut ink = vec![0f32; self.z.len()];
        for c in (0..ink.len()).filter(|&c| self.flow[c] > 1.0) {
            let half = 125.0 * self.flow[c].powf(0.34);
            let wide = (half / grid.h).ceil() as isize;
            for (y, x) in (-wide..=wide).flat_map(|y| (-wide..=wide).map(move |x| (y, x))) {
                if let Some(k) = grid.near(c / grid.cols, c % grid.cols, (y, x)) {
                    let far = grid.h * (y as f64).hypot(x as f64);
                    let part = ((half - far) / grid.h + 0.5).clamp(0.0, 1.0);
                    ink[k] = ink[k].max(part as f32);
                }
            }
        }
        // A lake hides the river that crosses it, unless it is only a flooded
        // stretch of its valley.
        let mut open = vec![false; self.z.len()];
        let around = || (-3..=3).flat_map(|y| (-3..=3).map(move |x| (y, x)));
        let near = |c: usize, side| grid.near(c / grid.cols, c % grid.cols, side);
        for c in grid.core().filter(|&c| self.water[c] > 0.0) {
            if around().all(|side| near(c, side).is_some_and(|k| self.water[k] > 0.0)) {
                around().for_each(|side| open[near(c, side).unwrap()] = true);
            }
        }
        let mut top = self.z.clone();
        crate::grid::add(&mut top, &self.ice);
        let color = |c: usize, living: bool| {
            let z = self.z[c];
            if self.sea[c] {
                return if living && biome[c] != OCEAN {
                    BIOMES[biome[c] as usize].rgb.map(f64::from)
                } else {
                    palette(&SEA, z)
                };
            }
            let slope = grid.slopes(&top, c / grid.cols, c % grid.cols);
            let kind = if biome[c] == LAKE { STEPPE } else { biome[c] };
            let alive = BIOMES[kind as usize].rgb.map(f64::from);
            if living && [ICE, GLACIER].contains(&kind) {
                return lit(alive, slope, 0.98, 0.4, 0.03);
            }
            if self.ice[c] > 5.0 {
                return lit(palette(&FROZEN, self.ice[c]), slope, 0.98, 0.4, 0.03);
            }

            let land = if living {
                // Bare rock shows through on steep ground.
                let bare = ((slope.0.hypot(slope.1) - 0.3) / 0.6).clamp(0.0, 0.6);
                lit(mix(alive, BARE, bare), slope, 0.98, 0.45, 0.03)
            } else {
                lit(palette(&LAND, z), slope, 0.96, 0.5, 0.03)
            };
            // Shallow water lets the ground show through.
            let water = (self.water[c] / SHALLOW).min(1.0).sqrt();
            let lake = if living && LAKES.contains(&kind) {
                alive
            } else {
                LAKE_COLOR
            };
            let color = mix(land, lake, water);
            mix(
                color,
                RIVER_COLOR,
                if open[c] { 0.0 } else { ink[c] as f64 },
            )
        };
        let times = (PIXEL / grid.h).max(1.0) as usize;
        let coarse = grid.coarser(times);
        let wide = coarse.cols - 2 * coarse.pad;
        let high = coarse.rows - 2 * coarse.pad;
        let map = |living: bool| {
            let mut pixels = vec![[0.0; 3]; wide * high];
            pixels.par_iter_mut().enumerate().for_each(|(p, out)| {
                let (i, j) = (high - 1 - p / wide + coarse.pad, p % wide + coarse.pad);
                let cells = coarse.block(times, i * coarse.cols + j);
                let sum = cells.fold([0.0; 3], |s, c| {
                    let v = color(c, living);
                    [0, 1, 2].map(|k| s[k] + v[k])
                });
                *out = sum.map(|v| v / (times * times) as f64);
            });
            Canvas { wide, high, pixels }
        };
        let (left, mut right) = (map(false), map(true));
        right.springs(oases, 1.0 / coarse.h);
        let key = legend(high, grid.core().map(|c| biome[c]));
        join(path, &[left, right, key])
    }
}
