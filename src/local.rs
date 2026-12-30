//! Relief finer than that of the atlas, down to cells of 10 m. A region reads the
//! saved atlas and nothing else, so it is the same whenever and in whatever order it
//! is made. Heights in metres above the sea, water in m3/s.
//!
//! Streams cut, slopes creep, and what they wear moves down and settles. Wide
//! shapes form on wide cells first, as a finer grid carries water no faster.
//! The rivers of the atlas keep their course, their flow and their level: they
//! hold together regions that never see each other.

use crate::atlas::{Layer, Values, load};
use crate::cliffs::{Atlas, Cliffs, VALLEY};
use crate::standing::Standing;
use crate::craters::Crater;
use crate::gpu::Gpu;
use crate::grid::{Grid, ramp};
use crate::mud::Ground;
use crate::noise::Noise;
use crate::ribs;
use crate::rivers::section;
use crate::rock::KINDS;
use crate::world::YEAR;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::io;
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

/// Least flow of a river that the atlas owns, in m3/s.
pub(crate) const RIVER: f32 = 0.05;

/// Cells of each grid in one cell of the atlas, and the rounds of erosion there.
/// They are the levels 13 to 10 of the game: 82, 41, 20 and 10 m.
pub const LEVELS: [(usize, usize); 4] = [(4, 60), (8, 60), (16, 50), (32, 40)];
/// Steps that water takes in one round, and those of what it carries.
pub(crate) const HOPS: usize = 16;
pub(crate) const CARRIED: usize = 6;
/// Part of each drop that loose ground creeps down in one round.
const LOOSE: f32 = 0.01;
/// How fast the load settles where the water is only that of the cell itself. More
/// water holds it longer. Were it to depend on the slope, the ground would settle in
/// waves.
pub(crate) const SETTLE: f32 = 1.0;
/// How far the load may settle above the ground of the atlas, in metres.
const FILL: f32 = 2.0;
/// Where less than this part of the atlas around is water, the ground is a bank that stands
/// over it. The water goes on under it as far as `UNDER`, and beyond `FALLS` it falls away by
/// `BANK_FALLS` metres for each metre: a cell of 41 m is an eighth of one of the atlas.
const BANK: f32 = 0.5;
const UNDER: f32 = 0.3;
const FALLS: f32 = 0.06;
const BANK_FALLS: f32 = 0.7;
/// How far the blocks of rock stand out before the first round, as a part of what they do in walls.
const BLOCKS: f64 = 0.3;
/// Around a cell, as (row, column). `7 - k` is the opposite of `k`.
const AROUND: [(isize, isize); 8] = crate::grid::AROUND;

/// What the patches read from an atlas.
pub struct Land {
    pub grid: Grid,
    /// Ground, and surface of the water where there is some.
    z: Vec<f32>,
    pub(crate) top: Vec<f32>,
    /// Lakes and sea.
    pub(crate) wet: Vec<bool>,
    /// Lakes that glaciers end in, which a river leaves (`glaciers::thaw`).
    pub(crate) thawed: Vec<bool>,
    /// Where a river goes on, for the cells of flat ground.
    pub(crate) turns: HashMap<usize, usize>,
    pub(crate) sea: Vec<bool>,
    pub(crate) flow: Vec<f32>,
    soil: Vec<f32>,
    pub(crate) rock: Vec<u8>,
    /// Water that runs off, in metres a year, on cells of `wide`.
    runoff: Vec<f64>,
    wide: Grid,
    seed: u64,
    /// Small relief, as (width, field).
    hills: Vec<(f64, Noise)>,
    pub(crate) bends: [Noise; 2],
    shore: Noise,
    /// How far off shores are, to the east and the north: far, then less.
    coves: [Noise; 4],
    young: Vec<Young>,
    /// Wonders made of towers.
    standing: Vec<Standing>,
    /// None in tests.
    cliffs: Option<Cliffs>,
}

/// A crater whose walls are steeper than the cells of the atlas can tell.
struct Young {
    crater: Crater,
    /// The atlas without the crater, on `wide` cells on a side from the cell `first` (east,
    /// north).
    rest: Vec<f64>,
    first: [isize; 2],
    wide: usize,
}

impl Young {
    fn new(crater: Crater, grid: &Grid, z: &[f32]) -> Self {
        let reach = (crater.reach() / grid.h) as isize + 4;
        let first = crater.at.map(|v| (v / grid.h) as isize - reach);
        let wide = 2 * reach as usize + 1;
        let rest = (0..wide * wide).into_par_iter().map(|k| {
            let (j, i) = (
                first[0] + (k % wide) as isize,
                first[1] + (k / wide) as isize,
            );
            let c = inside(i, grid.rows) * grid.cols + inside(j, grid.cols);
            let (x, y) = ((j as f64 + 0.5) * grid.h, (i as f64 + 0.5) * grid.h);
            z[c] as f64 - crater.mean(grid.h, x, y)
        });
        Young {
            rest: rest.collect(),
            crater,
            first,
            wide,
        }
    }

    /// Height of the ground with the true shape of the crater, on cells of side `h`.
    fn height(&self, side: f64, x: f64, y: f64) -> f64 {
        let last = self.wide as isize - 1;
        let read = |i: isize, j: isize| {
            let at = |k: isize, first: isize| (k - first).clamp(0, last) as usize;
            self.rest[at(i, self.first[1]) * self.wide + at(j, self.first[0])]
        };
        spline(side, x, y, read) + self.crater.height(x, y) + self.crater.grain(x, y)
    }
}

/// Give lakes that touch one surface. The lagoons between the dunes stand each at the height of
/// the water in the ground, some metres from one cell to the next: their sheets were cut along
/// straight lines. Those that are nearly level become one, and a ridge of sand parts the others.
fn level_out(z: &mut [f32], water: &mut [f32], sea: &[bool], cols: usize) {
    /// Most that the surfaces of lakes that become one differ by.
    const NEARLY: f32 = 2.5;
    let rows = z.len() / cols;
    let wet = |water: &[f32], c: usize| !sea[c] && water[c] > 0.5;
    let beside = |c: usize| {
        let (i, j) = (c / cols, c % cols);
        let sides = [(0, 1), (1, 0), (1, 1), (1, -1)];
        sides.into_iter().filter_map(move |(a, b): (usize, isize)| {
            let j = j.checked_add_signed(b).filter(|&j| j < cols)?;
            (i + a < rows).then_some((i + a) * cols + j)
        })
    };
    let mut pairs: Vec<(f32, usize, usize)> = (0..z.len())
        .filter(|&c| wet(water, c))
        .flat_map(|c| beside(c).map(move |d| (c, d)))
        .filter(|&(_, d)| wet(water, d))
        .map(|(c, d)| ((z[c] + water[c] - z[d] - water[d]).abs(), c, d))
        .collect();
    if pairs.iter().all(|p| p.0 < 0.1) {
        return;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    // (Each lake by one of its cells: its lowest and highest surface, and how large it is.)
    let mut of: HashMap<usize, usize> = HashMap::new();
    let mut lakes: HashMap<usize, (f32, f32, usize)> = HashMap::new();
    fn first(of: &HashMap<usize, usize>, mut c: usize) -> usize {
        while let Some(&up) = of.get(&c) {
            c = up;
        }
        c
    }
    for &(_, c, d) in &pairs {
        let [a, b] = [c, d].map(|c| first(&of, c));
        if a == b {
            continue;
        }
        let [x, y] = [a, b].map(|c| *lakes.entry(c).or_insert((z[c] + water[c], z[c] + water[c], 1)));
        let both = (x.0.min(y.0), x.1.max(y.1), x.2 + y.2);
        if both.1 - both.0 <= NEARLY {
            of.insert(b, a);
            lakes.insert(a, both);
        }
    }
    let ends: Vec<(usize, usize)> = pairs.iter().flat_map(|p| [p.1, p.2]).map(|c| (c, first(&of, c))).collect();
    let ends: HashMap<usize, usize> = ends.into_iter().collect();
    for (&c, lake) in &ends {
        let top = lakes[lake].0;
        z[c] = top - water[c];
    }
    for (_, c, d) in pairs {
        let [a, b] = [ends[&c], ends[&d]];
        if a == b || !wet(water, c) || !wet(water, d) {
            continue;
        }
        let dry = if lakes[&a].2 < lakes[&b].2 { c } else { d };
        z[dry] = (z[c] + water[c]).max(z[d] + water[d]) + 1.5;
        water[dry] = 0.0;
    }
}

/// The index `k`, or the closest one in the map.
fn inside(k: isize, n: usize) -> usize {
    k.clamp(0, n as isize - 1) as usize
}

/// Height between cells `side` metres wide, smooth, and close to the values that `read`
/// gives for a row and a column.
fn spline(side: f64, x: f64, y: f64, read: impl Fn(isize, isize) -> f64) -> f64 {
    let split = |v: f64| {
        let v = v / side - 0.5;
        let t = v - v.floor();
        let s = 1.0 - t;
        let shares = [
            s * s * s / 6.0,
            (4.0 - 6.0 * t * t + 3.0 * t * t * t) / 6.0,
            (4.0 - 6.0 * s * s + 3.0 * s * s * s) / 6.0,
            t * t * t / 6.0,
        ];
        (v.floor() as isize - 1, shares)
    };
    let ((j, across), (i, up)) = (split(x), split(y));
    // The spline lowers the crests. Give the values what it takes from them.
    let sharp = |i: isize, j: isize| {
        let side = read(i - 1, j) + read(i + 1, j) + read(i, j - 1) + read(i, j + 1);
        let corner =
            read(i - 1, j - 1) + read(i + 1, j + 1) + read(i + 1, j - 1) + read(i - 1, j + 1);
        let own = read(i, j);
        2.0 * own - (16.0 * own + 4.0 * side + corner) / 36.0
    };
    let mut sum = 0.0;
    for (a, up) in up.iter().enumerate() {
        for (b, across) in across.iter().enumerate() {
            sum += up * across * sharp(i + a as isize, j + b as isize);
        }
    }
    sum
}

/// Square cells over a part of the world.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// South-west corner in metres.
    pub corner: [f64; 2],
    /// Cells on a side, and their width.
    pub n: usize,
    pub h: f64,
}

pub struct Patch {
    pub frame: Frame,
    pub z: Vec<f32>,
    /// Loose ground.
    pub soil: Vec<f32>,
    /// Lakes and sea.
    pub wet: Vec<bool>,
    /// Flow of the streams.
    pub flow: Vec<f32>,
    /// Seconds spent in the erosion itself.
    pub erosion: f64,
}

impl Frame {
    fn place(&self, c: usize) -> (f64, f64) {
        let at = |k: usize, corner: f64| corner + (k as f64 + 0.5) * self.h;
        (
            at(c % self.n, self.corner[0]),
            at(c / self.n, self.corner[1]),
        )
    }

    pub(crate) fn each<T: Send>(&self, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
        let row = |i: usize| i * self.n..(i + 1) * self.n;
        (0..self.n * self.n)
            .into_par_iter()
            .with_min_len(row(0).len())
            .map(f)
            .collect()
    }
}

impl Land {
    pub fn open(path: &Path) -> io::Result<Self> {
        let names = [
            "fine_z",
            "fine_water",
            "fine_flow",
            "fine_sediment",
            "rain",
            "temperature",
            "z",
            "fine_sea",
            "fine_rock",
            "fine_biome",
            "wonders",
            "seed",
            "spacing",
            "fine_spacing",
            "fine_ice",
        ];
        let layers = load(path, &names)?;
        let sides = |l: &Layer| (l.shape[0], l.shape[1]);
        let ((rows, cols), (tall, broad)) = (sides(&layers[0]), sides(&layers[4]));
        let mut layers = layers.into_iter().map(|l| l.values);
        let mut floats = || match layers.next() {
            Some(Values::F32(v)) => v,
            _ => panic!("layer of another type"),
        };
        let [mut z, mut water, flow, soil, rain, warm, wide_z] = std::array::from_fn(|_| floats());
        let (Some(Values::Bool(sea)), Some(Values::U8(rock)), Some(Values::U8(biomes))) =
            (layers.next(), layers.next(), layers.next())
        else {
            panic!("layer of another type");
        };
        let Some(Values::F64(wonders)) = layers.next() else {
            panic!("layer of another type");
        };
        level_out(&mut z, &mut water, &sea, broad);
        let mut number = || match layers.next() {
            Some(Values::I32(v)) => v[0],
            _ => panic!("layer of another type"),
        };
        let [seed, spacing, fine] = std::array::from_fn(|_| number());
        let grid = |rows, cols, h: i32| Grid {
            rows,
            cols,
            h: h as f64 / 100.0,
            pad: 0,
        };
        // Dry air takes most of a small rain.
        let left = |rain: &f32| {
            let rain = *rain as f64;
            rain * rain / (rain + 0.8)
        };
        let runoff = rain.iter().map(left).collect();
        let Some(Values::F32(ice)) = layers.next() else {
            panic!("layer of another type");
        };
        let mut land = Self::new(
            seed as u64,
            grid(rows, cols, fine),
            (z, water, flow, soil),
            (sea, rock),
            (grid(tall, broad, spacing), runoff),
        );
        // The lakes before the glaciers are dug, and all is found again with them.
        let (z, water, thawed) = crate::glaciers::thaw(&land, &ice);
        land = land.with_lakes(z, water, thawed);
        // (As warm as it would be at the sea.)
        let warm: Vec<f64> = warm
            .iter()
            .zip(&wide_z)
            .map(|(t, z)| *t as f64 + 0.0065 * z.max(0.0) as f64)
            .collect();
        land.cliffs = Some(land.find_cliffs(&warm, &biomes));
        for wonder in wonders.as_chunks::<4>().0 {
            let at = [wonder[1], wonder[2]];
            let crater = Crater::new(land.seed, wonder[0] as u8, at);
            land.standing.extend(Standing::new(
                land.seed,
                wonder[0] as u8,
                at,
                &land.grid,
                &land.z,
                &land.sea,
                &land.wet,
                &land.flow,
            ));
            land.young
                .extend(crater.map(|c| Young::new(c, &land.grid, &land.z)));
        }
        Ok(land)
    }

    /// Is a cell of the atlas a lake before a glacier?
    pub fn thaws(&self, c: usize) -> bool {
        self.thawed[c]
    }

    /// How large all lakes before glaciers are (km2).
    pub fn thawed_area(&self) -> f64 {
        (self.thawed.iter().filter(|t| **t).count() as f64 * self.grid.h * self.grid.h / 1e6).round()
    }

    /// The same with other lakes.
    pub(crate) fn with_lakes(self, z: Vec<f32>, water: Vec<f32>, thawed: Vec<bool>) -> Self {
        let mut land = Self::new(self.seed, self.grid, (z, water, self.flow, self.soil), (self.sea, self.rock), (self.wide, self.runoff));
        land.thawed = thawed.into_iter().zip(&land.wet).map(|(t, w)| t && *w).collect();
        land
    }

    fn new(
        seed: u64,
        grid: Grid,
        (z, water, flow, soil): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>),
        (sea, rock): (Vec<bool>, Vec<u8>),
        (wide, runoff): (Grid, Vec<f64>),
    ) -> Self {
        let level = |c: usize| if sea[c] { 0.0 } else { z[c] + water[c] };
        let mut land = Land {
            seed,
            top: (0..z.len()).map(level).collect(),
            wet: (0..z.len()).map(|c| sea[c] || water[c] > 0.5).collect(),
            hills: [400.0, 200.0, 100.0, 50.0, 25.0]
                .map(|w| (w, Noise::new(seed, 400 + w as u64, w)))
                .into(),
            bends: [380, 381].map(|key| Noise::new(seed, key, 420.0)),
            shore: Noise::new(seed, 382, 180.0),
            coves: [(383, 760.0), (384, 760.0), (385, 240.0), (386, 240.0)].map(|(key, w)| Noise::new(seed, key, w)),
            turns: HashMap::new(),
            thawed: vec![false; z.len()],
            young: Vec::new(),
            standing: Vec::new(),
            cliffs: None,
            grid,
            z,
            sea,
            flow,
            soil,
            rock,
            runoff,
            wide,
        };
        land.turns = land.way_out();
        land.drain();
        land
    }

    /// Where rivers go on flat ground, such as lakes that mud has filled. All is as high there, so
    /// `steepest` runs in circles. They take the lowest way out, then the shortest.
    fn way_out(&self) -> HashMap<usize, usize> {
        const UNKNOWN: u8 = 0;
        const HERE: u8 = 1;
        const OUT: u8 = 2;
        const LOST: u8 = 3;
        let river = |c: usize| !self.wet[c] && self.flow[c] >= RIVER;
        let mut state = vec![UNKNOWN; self.z.len()];
        let (mut lost, mut way) = (Vec::new(), Vec::new());
        for c in (0..self.z.len()).filter(|&c| river(c)) {
            let mut at = Some(c);
            while let Some(k) = at.filter(|&k| river(k) && state[k] == UNKNOWN) {
                state[k] = HERE;
                way.push(k);
                at = self.steepest(k);
            }
            let end = match at {
                Some(k) if river(k) && state[k] != OUT => LOST,
                _ => OUT,
            };
            if end == LOST {
                lost.extend(&way);
            }
            way.drain(..).for_each(|k| state[k] = end);
        }
        // From where the way is known, up the rivers that are lost.
        let mut turns = HashMap::new();
        let mut open = BinaryHeap::new();
        let up = |v: f32| (v * 64.0).round() as i64;
        let reach = |c: usize, a: usize| self.wet[c] || self.flow[c] >= 0.95 * self.flow[a];
        for &a in &lost {
            for (_, c) in self.grid.sides(a) {
                if (self.wet[c] || state[c] == OUT) && reach(c, a) {
                    open.push(Reverse((up(self.top[c].max(self.top[a])), 0, a, c)));
                }
            }
        }
        while let Some(Reverse((high, far, a, c))) = open.pop() {
            if state[a] != LOST {
                continue;
            }
            state[a] = OUT;
            if self.steepest(a) != Some(c) {
                turns.insert(a, c);
            }
            for (_, b) in self.grid.sides(a) {
                if state[b] == LOST && reach(a, b) {
                    open.push(Reverse((high.max(up(self.top[b])), far + 1, b, a)));
                }
            }
        }
        turns
    }

    fn find_cliffs(&self, warm: &[f64], biomes: &[u8]) -> Cliffs {
        let grid = &self.grid;
        let wide = |c: usize| {
            let (x, y) = grid.place(c);
            (x / self.wide.h, y / self.wide.h)
        };
        let valley = |c: usize| {
            let [runoff] = self.wide.between(|k| [self.runoff[k]], wide(c));
            self.wet[c] || self.flow[c] as f64 > VALLEY * runoff / YEAR
        };
        Cliffs::new(
            self.seed,
            *grid,
            Atlas {
                top: &self.top,
                kinds: &self.rock,
                biomes,
            },
            |c| self.next(c),
            valley,
            |c| self.falls(c)[2],
            |c| self.wide.between(|k| [warm[k]], wide(c))[0],
        )
    }

    /// Ground of one cell of the atlas, and the soil on it.
    pub fn ground(&self, c: usize) -> (f32, f32) {
        (self.z[c], self.soil[c])
    }

    /// Whether a region holds no land, margin included.
    pub fn is_sea(&self, (east, north): (usize, usize), side: usize, margin: usize) -> bool {
        let range =
            |from: usize, n: usize| from.saturating_sub(margin)..(from + side + margin).min(n);
        range(north, self.grid.rows)
            .all(|i| range(east, self.grid.cols).all(|j| self.sea[i * self.grid.cols + j]))
    }

    /// Cell of the atlas around a place in metres.
    pub(crate) fn cell(&self, x: f64, y: f64) -> usize {
        let index = |v: f64, n: usize| ((v / self.grid.h).max(0.0) as usize).min(n - 1);
        index(y, self.grid.rows) * self.grid.cols + index(x, self.grid.cols)
    }

    /// Next cell on the way of a river.
    pub(crate) fn next(&self, c: usize) -> Option<usize> {
        self.turns.get(&c).copied().or_else(|| self.steepest(c))
    }

    fn steepest(&self, c: usize) -> Option<usize> {
        let mut best = (f32::INFINITY, None);
        for (k, n) in self.grid.sides(c) {
            let slope = (self.top[n] - self.top[c]) / self.grid.reach(k) as f32;
            if (self.wet[n] || self.flow[n] >= 0.95 * self.flow[c]) && slope < best.0 {
                best = (slope, Some(n));
            }
        }
        best.1
    }

    /// Height between the cells of the atlas, smooth, and close to its values.
    pub(crate) fn height(&self, x: f64, y: f64) -> f64 {
        let grid = &self.grid;
        let read = |i, j| self.z[inside(i, grid.rows) * grid.cols + inside(j, grid.cols)] as f64;
        spline(grid.h, x, y, read)
    }

    fn between<const N: usize>(&self, x: f64, y: f64, v: impl Fn(usize) -> [f64; N]) -> [f64; N] {
        self.grid.between(v, (x / self.grid.h, y / self.grid.h))
    }
}

/// Spread the height that blocks lost far enough to leave no trace of them or of single
/// cliffs.
pub(crate) fn spread(blocks: &Grid, mut lost: Vec<f64>) -> Vec<f64> {
    for _ in 0..3 {
        for up in [false, true] {
            lost = blocks.each(|i, j| {
                let (k, all, step) = if up {
                    (i, blocks.rows, blocks.cols)
                } else {
                    (j, blocks.cols, 1)
                };
                let c = i * blocks.cols + j;
                let low = if k == 0 { c } else { c - step };
                let high = if k == all - 1 { c } else { c + step };
                0.25 * lost[low] + 0.5 * lost[c] + 0.25 * lost[high]
            });
        }
    }
    lost
}

/// What does not change while one grid erodes.
pub(crate) struct Setting {
    /// Lakes and sea, and the rim: they take what arrives, and stay as they are.
    pub fixed: Vec<bool>,
    pub wet: Vec<bool>,
    /// Flow of the rivers of the atlas, zero elsewhere, and their bed, infinite
    /// elsewhere.
    pub river: Vec<f32>,
    pub bed: Vec<f32>,
    /// Water that each cell adds.
    pub rain: Vec<f32>,
    /// How easily the rock wears, in parts of `WEARS`.
    pub wears: Vec<u8>,
}

impl Setting {
    fn new(land: &Land, frame: &Frame, last: bool, z: &mut [f32]) -> Self {
        let shore = land.shores(frame);
        for (z, (wet, level)) in z.iter_mut().zip(&shore) {
            *z = if *wet {
                z.min(level - 0.5)
            } else {
                z.max(level + 0.3)
            };
        }
        let wet: Vec<bool> = shore.iter().map(|v| v.0).collect();
        let (river, bed) = land.rivers(frame, last);
        for (z, bed) in z
            .iter_mut()
            .zip(&bed)
            .zip(&wet)
            .filter(|v| !v.1)
            .map(|v| v.0)
        {
            *z = z.min(*bed);
        }
        // The limits of the rocks do not follow the cells either.
        let wears = frame.each(|c| {
            let (x, y) = frame.place(c);
            let [u, v] = [0, 1].map(|k| 110.0 * land.bends[k].at(y, x));
            let own = ease(land.rock[land.cell(x + u, y + v)]);
            let uneven = land.cliffs.as_ref().map_or(1.0, |cliffs| cliffs.wear(x, y));
            (own * uneven as f32).min(FASTEST).mul_add(WEARS, 0.5) as u8
        });
        Setting {
            fixed: wet.clone(),
            rain: frame.each(|c| {
                let (x, y) = frame.place(c);
                (land.runoff_at(x, y) * frame.h * frame.h / YEAR) as f32
            }),
            wears,
            wet,
            river,
            bed,
        }
    }

    /// Hold the rim of a region of `n` by `n` cells as it is.
    pub(crate) fn close(&mut self, n: usize) {
        for k in 0..n {
            for c in [k, k * n, k * n + n - 1, (n - 1) * n + k] {
                self.fixed[c] = true;
            }
        }
    }
}

/// The weakest crack wears no faster, or the ground would jump from round to round.
const FASTEST: f32 = 1.5;
/// Steps of `Setting::wears` in 1.
pub(crate) const WEARS: f32 = 100.0;

/// Part of the work of the water that wears a rock.
pub(crate) fn ease(rock: u8) -> f32 {
    1.0 - 0.8 * KINDS[rock as usize].strength as f32
}

impl Land {
    /// Where to look for the shore that a place gets: on flat ground nothing else bends it, and shores
    /// ran straight along the cells of the atlas for kilometres, with square corners.
    fn astray(&self, x: f64, y: f64) -> (f64, f64) {
        let [u, v] = [0, 1].map(|k| 110.0 * self.coves[k].at(y, x) + 45.0 * self.coves[k + 2].at(y, x));
        (x + u, y + v)
    }

    /// Whether each cell lies in a lake or the sea, and the surface of the water in or
    /// near it. Shores follow the ground, on an uneven line between the cells.
    fn shores(&self, frame: &Frame) -> Vec<(bool, f32)> {
        frame.each(|c| {
            let (x, y) = frame.place(c);
            let (x, y) = self.astray(x, y);
            let [part, level] = self.between(x, y, |k| {
                let wet = self.wet[k] as u8 as f64;
                [wet, wet * self.top[k] as f64]
            });
            if part == 0.0 {
                return (false, f32::NEG_INFINITY);
            }
            let line = part + 0.3 * (1.0 - part) * part.min(0.5) * 4.0 * self.shore.at(x, y);
            (line >= 0.5, (level / part) as f32)
        })
    }

    /// For each cell near a shore, how much of the atlas around it is water, and the surface
    /// of that water. It is level, even between two lakes: that of the closest one.
    fn margins(&self, frame: &Frame) -> Vec<Option<(f32, f32)>> {
        frame.each(|c| {
            let (x, y) = frame.place(c);
            self.margin(x, y)
        })
    }

    /// The same at one place.
    fn margin(&self, x: f64, y: f64) -> Option<(f32, f32)> {
        let (x, y) = self.astray(x, y);
            let [part] = self.between(x, y, |k| [self.wet[k] as u8 as f64]);
            if part == 0.0 {
                return None;
            }
            // (The four cells whose middles are around, and how close each is.)
            let split = |v: f64| {
                let v = v / self.grid.h - 0.5;
                (v.floor() as isize, v - v.floor())
            };
            let ((j, t), (i, u)) = (split(x), split(y));
            let four = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(a, b)| {
                let c =
                    inside(i + a, self.grid.rows) * self.grid.cols + inside(j + b, self.grid.cols);
                let near = |far: f64, k: isize| if k == 0 { 1.0 - far } else { far };
                (near(u, a) * near(t, b), c)
            });
            let wet = four.into_iter().filter(|v| self.wet[v.1]);
            let (_, c) = wet.max_by(|a, b| a.0.total_cmp(&b.0))?;
            Some((part as f32, self.top[c]))
    }

    /// The surface that `waters` tells for a cell whose middle is there.
    pub fn water_at(&self, x: f64, y: f64) -> Option<f32> {
        self.margin(x, y).filter(|m| m.0 >= UNDER).map(|m| m.1)
    }

    /// Keep the water in: no dry ground beyond a shore is lower than the water beside it.
    /// Erosion and the deep beds next to steep coasts would leave holes there.
    fn bank(&self, frame: &Frame, z: &mut [f32], bed: &[f32]) {
        for (c, margin) in self.margins(frame).into_iter().enumerate() {
            let Some((part, level)) = margin.filter(|m| m.0 < BANK) else {
                continue;
            };
            // (Rivers come in and go out just above it.)
            let river = bed.get(c).is_some_and(|b| b.is_finite());
            let above = if river { 0.05 } else { 0.3 };
            let away = (FALLS - part).max(0.0) * self.grid.h as f32;
            z[c] = z[c].max(level + above - BANK_FALLS * away);
        }
    }

    /// Surface of the lakes and the sea, `times` cells to one of the atlas. It goes on under
    /// the land as far as the banks: the shore is where the ground rises over it. None further.
    pub fn waters(
        &self,
        (east, north): (usize, usize),
        side: usize,
        times: usize,
    ) -> Vec<Option<f32>> {
        let frame = Frame {
            corner: [east, north].map(|k| k as f64 * self.grid.h),
            n: side * times,
            h: self.grid.h / times as f64,
        };
        let margins = self.margins(&frame).into_iter();
        margins
            .map(|m| m.filter(|m| m.0 >= UNDER).map(|m| m.1))
            .collect()
    }

    /// How muddy the water is on each cell of the atlas (`mud.rs`).
    pub fn mud(&self) -> Vec<f32> {
        let ground = Ground {
            grid: &self.grid,
            top: &self.top,
            wet: &self.wet,
            sea: &self.sea,
            flow: &self.flow,
            soil: &self.soil,
            hard: &|c| KINDS[self.rock[c] as usize].strength as f32,
            next: &|c| self.next(c),
        };
        ground.mud()
    }

    /// The surface of the water on one cell of the atlas.
    pub fn water(&self, c: usize) -> Option<f32> {
        self.wet[c].then_some(self.top[c])
    }

    /// Water that a cell adds in m3/s, `times` cells to one of the atlas. One value for
    /// each cell of the atlas.
    pub(crate) fn rain(&self, times: usize) -> Vec<f32> {
        let h = self.grid.h / times as f64;
        self.grid
            .each(|i, j| (self.runoff_at(self.grid.x(j), self.grid.y(i)) * h * h / YEAR) as f32)
    }

    /// Water that runs off, in metres a year.
    fn runoff_at(&self, x: f64, y: f64) -> f64 {
        let at = (x / self.wide.h, y / self.wide.h);
        self.wide.between(|k| [self.runoff[k]], at)[0]
    }

    /// Flow and bed of the rivers of the atlas. Their curves only depend on the
    /// cells around, so that all patches draw the same.
    fn rivers(&self, frame: &Frame, last: bool) -> (Vec<f32>, Vec<f32>) {
        let n = frame.n;
        let (mut flow, mut bed) = (vec![0f32; n * n], vec![f32::INFINITY; n * n]);
        let wide = frame.n as f64 * frame.h;
        let grid = &self.grid;
        let range = |corner: f64, cells: usize| {
            let at = |v: f64| ((v / grid.h).floor().max(0.0) as usize).min(cells);
            at(corner - 2.0 * grid.h)..at(corner + wide + 3.0 * grid.h)
        };
        let columns = range(frame.corner[0], grid.cols);
        let cells =
            range(frame.corner[1], grid.rows).flat_map(|i| columns.clone().map(move |j| (i, j)));
        let river = |c: usize| !self.wet[c] && self.flow[c] >= RIVER;
        for b in cells.map(|(i, j)| i * grid.cols + j).filter(|&c| river(c)) {
            let d = self.next(b).unwrap_or(b);
            let mut from: Vec<_> = self.feeders(b).collect();
            if from.is_empty() {
                from.push(b);
            }
            for a in from {
                let curve = self.curve(a, b, d);
                let (high, low, q) = (curve.high, curve.low, curve.flow);
                let slope = ((high - low) as f64 / curve.length().max(1.0)).clamp(1e-4, 0.5);
                let (depth, width) = section(q as f64, slope);
                // Wide cells only hold the surface of the river.
                let depth = if last { depth as f32 } else { 0.0 };
                let reach = (0.72 * frame.h).max(width / 2.0);
                let steps = (2.0 * grid.h / frame.h) as usize;
                for k in 0..=steps {
                    let t = k as f64 / steps as f64;
                    let (x, y) = self.along(&curve, t);
                    let (x, y) = (x - frame.corner[0], y - frame.corner[1]);
                    let level = high + (low - high) * t as f32 - depth;
                    let near = |v: f64| {
                        let low = ((v - reach) / frame.h - 0.5).ceil().max(0.0) as usize;
                        let high = ((v + reach) / frame.h - 0.5).floor();
                        low..(high + 1.0).clamp(0.0, n as f64) as usize
                    };
                    for i in near(y) {
                        for j in near(x) {
                            let at = |k: usize| (k as f64 + 0.5) * frame.h;
                            if (at(j) - x).hypot(at(i) - y) <= reach {
                                let c = i * n + j;
                                flow[c] = flow[c].max(q);
                                bed[c] = bed[c].min(level);
                            }
                        }
                    }
                }
            }
        }
        (flow, bed)
    }

    /// The ground of the atlas on the cells of the first grid.
    pub(crate) fn begin(&self, frame: &Frame) -> State {
        let ground = frame.each(|c| {
            let (x, y) = frame.place(c);
            self.height(x, y) as f32
        });
        State {
            full: ground.iter().map(|z| z + FILL).collect(),
            z: ground,
            soil: frame.each(|c| {
                let (x, y) = frame.place(c);
                self.between(x, y, |k| [self.soil[k] as f64])[0] as f32
            }),
            water: Vec::new(),
            load: vec![0.0; frame.n * frame.n],
        }
    }

    /// Give the ground the small relief, the shores and the rivers of one grid. Each
    /// cell only depends on its place, not on the region.
    pub(crate) fn prepare(&self, frame: &Frame, level: usize, state: &mut State) -> Setting {
        self.roughen(frame, level, &mut state.z);
        Setting::new(self, frame, LEVELS[level].0 == 32, &mut state.z)
    }

    /// Carve `side` by `side` cells of the atlas from the cell (east, north), on the
    /// first `depth` grids of `LEVELS`, on the graphics card if there is one. `margin`
    /// more cells are carved all around, and kept in the result.
    pub fn carve(
        &self,
        (east, north): (usize, usize),
        side: usize,
        margin: usize,
        depth: usize,
        gpu: Option<&Gpu>,
    ) -> Patch {
        let cells = side + 2 * margin;
        let corner = [east, north].map(|k| (k as f64 - margin as f64) * self.grid.h);
        let frame = |times: usize| Frame {
            corner,
            n: cells * times,
            h: self.grid.h / times as f64,
        };
        let state = self.begin(&frame(LEVELS[0].0));
        self.deepen(state, corner, cells, 0..depth, gpu)
    }

    /// Carve `cells` by `cells` cells of the atlas on the grids `levels`. `state` is the
    /// ground on the first of them, or on the one before when it is not the very first.
    pub(crate) fn deepen(
        &self,
        mut state: State,
        corner: [f64; 2],
        cells: usize,
        levels: Range<usize>,
        gpu: Option<&Gpu>,
    ) -> Patch {
        let frame = |times: usize| Frame {
            corner,
            n: cells * times,
            h: self.grid.h / times as f64,
        };
        let last = levels.end - 1;
        let (mut wet, mut bed, mut spent) = (Vec::new(), Vec::new(), 0.0);
        for level in levels {
            let (times, rounds) = LEVELS[level];
            let frame = frame(times);
            if level > 0 {
                state = state.finer(&frame);
            }
            let mut set = self.prepare(&frame, level, &mut state);
            set.close(frame.n);
            let before = state.z.clone();
            let start = Instant::now();
            match gpu {
                Some(gpu) => gpu.erode(&mut state, frame.n, frame.h as f32, &set, rounds),
                None => state.erode(&frame, &set, rounds),
            }
            spent += start.elapsed().as_secs_f64();
            if level < last {
                self.lift(&frame, times, &set, &before, &mut state.z);
            }
            (wet, bed) = (set.wet, set.bed);
            if level == last {
                for (water, river) in state.water.iter_mut().zip(&set.river) {
                    *water = water.max(*river);
                }
            }
        }
        if let Some(cliffs) = &self.cliffs {
            let frame = frame(LEVELS[last].0);
            let held: Vec<bool> = wet
                .iter()
                .zip(&bed)
                .map(|(w, b)| *w || b.is_finite())
                .collect();
            let start = Instant::now();
            cliffs.set(
                frame.corner,
                (frame.n, frame.h),
                &mut state.z,
                &mut state.soil,
                &held,
            );
            spent += start.elapsed().as_secs_f64();
        }
        self.renew(&frame(LEVELS[last].0), &mut state, &wet, &bed);
        self.stand(&frame(LEVELS[last].0), &mut state, &wet, &bed);
        self.bank(&frame(LEVELS[last].0), &mut state.z, &bed);
        Patch {
            erosion: spent,
            frame: frame(LEVELS[last].0),
            z: state.z,
            soil: state.soil,
            wet,
            flow: state.water,
        }
    }

    /// Stamp the young craters, which erosion has worn. Their steep walls hold no soil.
    fn renew(&self, frame: &Frame, state: &mut State, wet: &[bool], bed: &[f32]) {
        let wide = frame.n as f64 * frame.h;
        let seen = |crater: &Crater| {
            let far = |k: usize| {
                let v = crater.at[k] - frame.corner[k];
                (-v).max(v - wide).max(0.0)
            };
            far(0).max(far(1)) < crater.reach()
        };
        for young in self.young.iter().filter(|y| seen(&y.crater)) {
            let new = frame.each(|c| {
                let (x, y) = frame.place(c);
                let at = young.crater.at;
                let near = (x - at[0]).hypot(y - at[1]) < young.crater.reach();
                if !near || wet.get(c) == Some(&true) || bed.get(c).is_some_and(|b| b.is_finite()) {
                    return None;
                }
                let part = young.crater.fresh(x, y);
                (part > 0.0).then(|| (part as f32, young.height(self.grid.h, x, y) as f32))
            });
            for (c, new) in new.into_iter().enumerate() {
                let Some((part, height)) = new else { continue };
                let change = part * (height - state.z[c]);
                state.z[c] += change;
                state.soil[c] = (state.soil[c] - change.abs()).max(0.0);
            }
        }
    }

    /// How much of the atlas round a place is the sea, smooth across its cells and uneven.
    fn coast(&self, x: f64, y: f64) -> f64 {
        let split = |v: f64| {
            let v = v / self.grid.h;
            let t = v - v.floor();
            (v.floor() as isize - 1, [0.5 * (1.0 - t).powi(2), 0.75 - (t - 0.5).powi(2), 0.5 * t * t])
        };
        let ((j, across), (i, up)) = (split(x), split(y));
        let sea = |a: usize, b: usize| {
            let (i, j) = (inside(i + a as isize, self.grid.rows), inside(j + b as isize, self.grid.cols));
            up[a] * across[b] * self.sea[i * self.grid.cols + j] as u8 as f64
        };
        let share: f64 = (0..9).map(|k| sea(k / 3, k % 3)).sum();
        share + 0.35 * share * (1.0 - share) * 4.0 * self.shore.at(x, y)
    }

    /// Stand up the towers of the wonders, of which erosion has left round hills.
    fn stand(&self, frame: &Frame, state: &mut State, wet: &[bool], bed: &[f32]) {
        let wide = frame.n as f64 * frame.h;
        for towers in &self.standing {
            let at = towers.middle();
            let away = |k: usize| {
                let v = at[k] - frame.corner[k];
                (-v).max(v - wide).max(0.0)
            };
            if away(0).max(away(1)) > towers.reach() {
                continue;
            }
            let new = frame.each(|c| {
                let (x, y) = frame.place(c);
                let [sea] = self.between(x, y, |k| [self.sea[k] as u8 as f64]);
                let lake = wet.get(c) == Some(&true) && sea < 0.5;
                if lake || bed.get(c).is_some_and(|b| b.is_finite()) {
                    return None;
                }
                towers.stand(x, y, state.z[c] as f64, sea, self.coast(x, y))
            });
            for (c, new) in new.into_iter().enumerate() {
                let Some(new) = new else { continue };
                let change = new as f32 - state.z[c];
                state.z[c] += change;
                state.soil[c] = (state.soil[c] - change.max(0.0)).max(0.0);
            }
        }
    }

    /// Give wide regions back the height that they lost since `before`, or mountains
    /// would sink as the player comes near. Rivers stay, and cut into it again.
    fn lift(&self, frame: &Frame, times: usize, set: &Setting, before: &[f32], z: &mut [f32]) {
        let side = frame.n / times;
        let blocks = Grid {
            rows: side,
            cols: side,
            h: self.grid.h,
            pad: 0,
        };
        let lost = blocks.average(times, |c| (before[c] - z[c]) as f64);
        let lost = spread(&blocks, lost);
        let lift = frame.each(|c| {
            let at = |k: usize| (k as f64 + 0.5) / times as f64;
            blocks.between(|k| [lost[k]], (at(c % frame.n), at(c / frame.n)))[0] as f32
        });
        for c in (0..z.len()).filter(|&c| !set.wet[c]) {
            z[c] = (z[c] + lift[c]).min(set.bed[c]);
        }
    }

    /// How the ground rises to the east and the north around a cell of the atlas, and
    /// the slope of its steeper sides.
    fn falls(&self, c: usize) -> [f64; 3] {
        let (cols, rows) = (self.grid.cols, self.grid.rows);
        let (i, j) = (c / cols, c % cols);
        if self.wet[c] || i == 0 || j == 0 || i + 1 == rows || j + 1 == cols {
            return [0.0; 3];
        }
        let sides = |step: usize| sides(self.z[c - step], self.z[c], self.z[c + step], self.grid.h);
        let ((east, a), (north, b)) = (sides(1), sides(cols));
        [east, north, a.hypot(b)]
    }

    /// Add the small relief that this grid is the first to hold.
    fn roughen(&self, frame: &Frame, level: usize, z: &mut [f32]) {
        let hills = match level {
            0 => &self.hills[..2],
            k => &self.hills[k + 1..k + 2],
        };
        let rough = |k: usize| {
            if self.wet[k] {
                return [0.0];
            }
            let around = self.grid.sides(k).map(|v| self.z[v.1]);
            let (low, high) = around.fold((self.z[k], self.z[k]), |(low, high), z| {
                (low.min(z), high.max(z))
            });
            // Plains are never quite level, but for the shores.
            let least = 0.16 * ramp((self.z[k] as f64 - 2.0) / 12.0);
            [((high - low) as f64 / 100.0).clamp(0.03f64.max(least), 1.0)]
        };
        let add = frame.each(|c| {
            let (x, y) = frame.place(c);
            let small: f64 = hills.iter().map(|(w, g)| 0.042 * w * g.at(x, y)).sum();
            (small * self.between(x, y, rough)[0]) as f32
        });
        // Ribs follow the slopes that the grid before could hold.
        let ribs: &[f64] = match level {
            0 => &[900.0, 430.0],
            1 => &[210.0],
            2 => &[105.0],
            _ => &[],
        };
        let n = frame.n;
        let fall = |c: usize| {
            if level == 0 {
                let (x, y) = frame.place(c);
                return self.between(x, y, |k| self.falls(k));
            }
            let (i, j) = (c / n, c % n);
            let (west, east) = (j.saturating_sub(2), (j + 2).min(n - 1));
            let (south, north) = (i.saturating_sub(2), (i + 2).min(n - 1));
            let (east, a) = sides(z[i * n + west], z[c], z[i * n + east], 2.0 * frame.h);
            let (north, b) = sides(z[south * n + j], z[c], z[north * n + j], 2.0 * frame.h);
            [east, north, a.hypot(b)]
        };
        let more = frame.each(|c| {
            let fall = fall(c);
            let place = frame.place(c);
            let rib = |w: &f64| ribs::at(self.seed ^ *w as u64, *w, place, fall);
            ribs.iter().map(rib).sum::<f64>() as f32
        });
        // Rugged land is made of blocks of rock, and streams find the cracks between them.
        if let (0, Some(cliffs)) = (level, &self.cliffs) {
            let blocks = frame.each(|c| {
                let (x, y) = frame.place(c);
                let rugged = ramp((self.between(x, y, rough)[0] - 0.2) / 0.6);
                if rugged > 0.0 {
                    (BLOCKS * rugged * cliffs.blocks(x, y)) as f32
                } else {
                    0.0
                }
            });
            z.iter_mut().zip(blocks).for_each(|(z, more)| *z += more);
        }
        let all = z.iter_mut().zip(add).zip(more);
        all.for_each(|((z, add), more)| *z += add + more);
    }
}

/// Slope through three heights, `way` metres apart, and that of the steeper side.
fn sides(low: f32, own: f32, high: f32, way: f64) -> (f64, f64) {
    let (a, b) = ((own - low) as f64 / way, (high - own) as f64 / way);
    ((a + b) / 2.0, a.abs().max(b.abs()))
}

/// The ground while it erodes.
pub(crate) struct State {
    pub z: Vec<f32>,
    /// Loose ground, part of the height.
    pub soil: Vec<f32>,
    pub water: Vec<f32>,
    /// Ground of the atlas. The load does not fill valleys above it, as all patches
    /// agree on it.
    pub full: Vec<f32>,
    /// What the water carries, as a depth of ground.
    pub load: Vec<f32>,
}

/// Change the inner cells row by row. `f` gets the first cell of the row.
fn rows(n: usize, out: &mut [f32], f: impl Fn(usize, &mut [f32]) + Sync) {
    let all = out.par_chunks_mut(n).enumerate().skip(1).take(n - 2);
    all.with_min_len(8).for_each(|(i, row)| f(i * n, row));
}

/// The eight rows of `v` that the neighbours of a row read, starting at its
/// second cell.
fn beside(v: &[f32], n: usize, start: usize) -> [&[f32]; 8] {
    AROUND.map(|(i, j)| {
        let first = (start as isize + i * n as isize + j + 1) as usize;
        &v[first..first + n - 2]
    })
}

/// What arrives in each inner cell, on top of what `own` adds. Each row of `share`
/// holds eight rows: the part of the load that goes to each neighbour.
fn arrive(n: usize, share: &[f32], load: &[f32], own: &[f32], out: &mut [f32]) {
    rows(n, out, |start, out| {
        let loads = beside(load, n, start);
        let shares: [&[f32]; 8] = std::array::from_fn(|k| {
            let (i, j) = AROUND[k];
            let row = (start / n).wrapping_add_signed(i) * 8 + 7 - k;
            let first = (row * n + 1).wrapping_add_signed(j);
            &share[first..first + n - 2]
        });
        let own = &own[start + 1..start + n - 1];
        let m = n - 2;
        let out = &mut out[1..n - 1];
        for j in 0..m {
            let mut sum = own[j];
            for k in 0..8 {
                sum += shares[k][j] * loads[k][j];
            }
            out[j] = sum;
        }
    });
}

impl State {
    /// The same ground on cells half as wide.
    fn finer(&self, frame: &Frame) -> Self {
        let from = frame.n / 2;
        let read = |v: &[f32], c: usize, shares: [f32; 4]| {
            let (i, j) = (c / frame.n, c % frame.n);
            let split = |k: usize| {
                // An even cell lies west of the middle of its parent.
                let odd = k % 2 == 1;
                let first = (k / 2) as isize - if odd { 1 } else { 2 };
                (first, odd)
            };
            let ((i, up), (j, right)) = (split(i), split(j));
            let share = |k: usize, odd: bool| if odd { shares[k] } else { shares[3 - k] };
            let mut sum = 0.0;
            for a in 0..4 {
                let row = (i + a as isize).clamp(0, from as isize - 1) as usize * from;
                for b in 0..4 {
                    let col = (j + b as isize).clamp(0, from as isize - 1) as usize;
                    sum += share(a, up) * share(b, right) * v[row + col];
                }
            }
            sum
        };
        const CURVE: [f32; 4] = [-0.0703125, 0.8671875, 0.2265625, -0.0234375];
        const LINE: [f32; 4] = [0.0, 0.75, 0.25, 0.0];
        State {
            z: frame.each(|c| read(&self.z, c, CURVE)),
            soil: frame.each(|c| read(&self.soil, c, LINE)),
            full: frame.each(|c| read(&self.full, c, LINE)),
            load: frame.each(|c| read(&self.load, c, LINE)),
            // The slopes send less to each of the smaller cells.
            water: frame.each(|c| 0.5 * self.water[c / frame.n / 2 * from + c % frame.n / 2]),
        }
    }

    // Numbered loops over several rows at once are what the compiler makes fast.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn erode(&mut self, frame: &Frame, set: &Setting, rounds: usize) {
        let (n, h) = (frame.n, frame.h as f32);
        let cells = n * n;
        let far: [f32; 8] = AROUND.map(|(i, j)| 1.0 / (h * ((i * i + j * j) as f32).sqrt()));
        // What waits in a pit until it is full.
        let mut held = vec![0f32; cells];
        let mut share = vec![0f32; 8 * cells];
        let [mut slope, mut spare, mut load, mut moved, mut power] =
            std::array::from_fn(|_| vec![0f32; cells]);
        if self.water.is_empty() {
            self.water = set.rain.clone();
        }
        // Least flow that makes a channel.
        let stream = 0.003 * h / 80.0;
        for _ in 0..rounds {
            // How the water and its load part between the lower neighbours.
            {
                let z = &self.z;
                let all = share.par_chunks_mut(8 * n).zip(slope.par_chunks_mut(n));
                let all = all.enumerate().skip(1).take(n - 2).with_min_len(8);
                all.for_each(|(i, (share, slope))| {
                    let mut out = share.chunks_mut(n);
                    let out: [&mut [f32]; 8] =
                        std::array::from_fn(|_| &mut out.next().expect("eight rows")[1..n - 1]);
                    let start = i * n;
                    let sides = beside(z, n, start);
                    let own = &z[start + 1..start + n - 1];
                    let fixed = &set.fixed[start + 1..start + n - 1];
                    let slope = &mut slope[1..n - 1];
                    for j in 0..n - 2 {
                        let live = if fixed[j] { 0.0 } else { 1.0 };
                        let mut most = 0f32;
                        let mut total = 1e-30f32;
                        let mut part = [0f32; 8];
                        for k in 0..8 {
                            let s = (own[j] - sides[k][j]).max(0.0) * far[k] * live;
                            most = most.max(s);
                            part[k] = s * s * s;
                            total += part[k];
                        }
                        for k in 0..8 {
                            out[k][j] = part[k] / total;
                        }
                        slope[j] = most;
                    }
                });
            }
            for _ in 0..HOPS {
                arrive(n, &share, &self.water, &set.rain, &mut spare);
                std::mem::swap(&mut self.water, &mut spare);
            }
            // What the water lifts and cuts.
            let water = &self.water;
            rows(n, &mut power, |start, out| {
                let sides = beside(water, n, start);
                for j in 1..n - 1 {
                    let c = start + j;
                    // A channel is narrower than a cell: blur its force a little.
                    let around: f32 = sides.iter().map(|v| v[j - 1]).sum();
                    let flow = (0.68 * water[c] + 0.04 * around).max(set.river[c]);
                    out[j] = 70.0 * flow.sqrt() * slope[c];
                }
            });
            let (z, soil) = (&self.z, &self.soil);
            let work = |c: usize| {
                let (slope, power) = (slope[c], power[c]);
                let flow = (power / (70.0 * slope.max(1e-9))).powi(2);
                let channel = (flow / stream).min(1.0).powf(1.7);
                let work = (0.035 * h)
                    .min(0.22 * h * slope)
                    .min(0.042 * h * power * (0.025 + channel) + 0.2 * h * (slope - 0.65).max(0.0));
                // Rivers stop at their bed.
                if set.bed[c].is_finite() {
                    work.min((z[c] - set.bed[c]).max(0.0))
                } else {
                    work
                }
            };
            // Loose ground first, then rock.
            rows(n, &mut load, |start, out| {
                for j in 1..n - 1 {
                    let c = start + j;
                    if set.fixed[c] {
                        out[j] = 0.0;
                        continue;
                    }
                    let work = work(c);
                    let most = (0.18 * h * slope[c]).min(0.065 * h * power[c]);
                    let lifted = soil[c].min((2.0 * work).max(most));
                    out[j] = lifted + (work - 0.5 * lifted).max(0.0) * set.wears[c] as f32 / WEARS;
                }
            });
            let taken = |soil: &mut Vec<f32>, z: &mut Vec<f32>, load: &[f32]| {
                let both = soil.par_chunks_mut(n).zip(z.par_chunks_mut(n));
                both.with_min_len(8).enumerate().for_each(|(i, (soil, z))| {
                    for j in 0..n {
                        let load = load[i * n + j];
                        soil[j] = (soil[j] - load).max(0.0);
                        z[j] -= load;
                    }
                });
            };
            // Creep sends the ground down in proportion to each drop.
            rows(n, &mut moved, |start, out| {
                let sides = beside(z, n, start);
                for j in 1..n - 1 {
                    let c = start + j;
                    let drop: f32 = sides.iter().map(|v| (z[c] - v[j - 1]).max(0.0)).sum();
                    let most = (0.035 * h - load[c]).max(0.0);
                    // Loose ground creeps faster. It would settle in waves otherwise.
                    let creep = (0.0025 * drop + soil[c].min(LOOSE * drop)).min(most);
                    out[j] = if set.fixed[c] || drop <= 0.0 {
                        0.0
                    } else {
                        creep / drop
                    };
                }
            });
            // Its balance: what arrives less what leaves.
            rows(n, &mut spare, |start, out| {
                let (sides, rates) = (beside(z, n, start), beside(&moved, n, start));
                for j in 1..n - 1 {
                    let c = start + j;
                    let mut sum = 0.0;
                    for k in 0..8 {
                        let drop = sides[k][j - 1] - z[c];
                        sum += rates[k][j - 1] * drop.max(0.0) - moved[c] * (-drop).max(0.0);
                    }
                    out[j] = if set.fixed[c] { 0.0 } else { sum };
                }
            });
            taken(&mut self.soil, &mut self.z, &load);
            let settle = |soil: &mut Vec<f32>, z: &mut Vec<f32>, more: &[f32]| {
                let both = soil.par_chunks_mut(n).zip(z.par_chunks_mut(n));
                both.with_min_len(8).enumerate().for_each(|(i, (soil, z))| {
                    for j in 0..n {
                        let c = i * n + j;
                        if set.fixed[c] {
                            continue;
                        }
                        soil[j] = (soil[j] + more[c]).max(0.0);
                        z[j] += more[c];
                        // Rivers carry off what falls into them.
                        let over = (z[j] - set.bed[c]).max(0.0).min(soil[j]);
                        soil[j] -= over;
                        z[j] -= over;
                    }
                });
            };
            settle(&mut self.soil, &mut self.z, &spare);
            // Part of the load that goes on at each step.
            let water = &self.water;
            rows(n, &mut power, |start, out| {
                for j in 1..n - 1 {
                    let c = start + j;
                    let flow = water[c].max(set.river[c]);
                    out[j] = (-SETTLE * set.rain[c] / flow.max(1e-12)).exp();
                }
            });
            // What still moves goes on with what has just been lifted.
            let old = &self.load;
            load.par_iter_mut()
                .zip(old)
                .with_min_len(4096)
                .for_each(|(v, old)| *v += old);
            for _ in 0..CARRIED {
                rows(n, &mut held, |start, out| {
                    for j in 1..n - 1 {
                        let c = start + j;
                        out[j] = if slope[c] > 0.0 { 0.0 } else { load[c] };
                    }
                });
                arrive(n, &share, &load, &held, &mut moved);
                // Part of the load goes on, the rest settles, but never higher than
                // the ground around.
                let (z, full) = (&self.z, &self.full);
                rows(n, &mut load, |start, out| {
                    let sides = beside(z, n, start);
                    for j in 1..n - 1 {
                        let c = start + j;
                        let high = sides.iter().map(|v| v[j - 1]).fold(f32::MIN, f32::max);
                        let room = 0.5 * (high.min(full[c]) - z[c]).max(0.0);
                        let goes = if slope[c] > 0.0 { power[c] } else { 0.0 };
                        out[j] = if set.fixed[c] {
                            0.0
                        } else {
                            moved[c] - (moved[c] * (1.0 - goes)).min(room)
                        };
                    }
                });
                moved
                    .par_iter_mut()
                    .zip(&load)
                    .with_min_len(4096)
                    .for_each(|(v, load)| *v -= load);
                settle(&mut self.soil, &mut self.z, &moved);
            }
            std::mem::swap(&mut self.load, &mut load);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::rock::LIMESTONE;

    /// A made-up atlas: hilly land with a river, and sea around.
    pub fn land(rows: usize, cols: usize) -> Land {
        let grid = Grid {
            rows,
            cols,
            h: 327.68,
            pad: 0,
        };
        let hills = Noise::new(9, 1, 6000.0);
        let mut z: Vec<f32> = (0..rows * cols)
            .map(|c| {
                let (x, y) = grid.place(c);
                let edge = x
                    .min(y)
                    .min(cols as f64 * grid.h - x)
                    .min(rows as f64 * grid.h - y);
                let rise = (edge / 6000.0 - 1.0).clamp(-0.1, 1.0);
                (rise * (500.0 + 300.0 * hills.at(x, y))) as f32
            })
            .collect();
        // It crosses the land from east to west, and falls all along.
        let mut flow = vec![0.0; z.len()];
        for j in 0..cols {
            let c = rows / 2 * cols + j;
            if z[c] > 0.0 {
                (z[c], flow[c]) = (z[c].min(1.0 + 0.3 * j as f32), 20.0);
            }
        }
        let sea = z.iter().map(|z| *z <= 0.0).collect();
        let wide = Grid {
            rows: rows / 4,
            cols: cols / 4,
            h: 4.0 * grid.h,
            pad: 0,
        };
        let (water, soil) = (vec![0.0; z.len()], vec![1.0; z.len()]);
        let rock = vec![LIMESTONE; z.len()];
        let runoff = vec![0.5; wide.cells()];
        Land::new(3, grid, (z, water, flow, soil), (sea, rock), (wide, runoff))
    }

    #[test]
    fn lakes_that_touch_have_one_surface() {
        let cols = 6;
        let mut water = vec![0.0f32; 36];
        let mut z = vec![9.0f32; 36];
        // Two nearly level, one far lower beside them, and one alone.
        for (c, top) in [(7, 10.0), (8, 11.0), (9, 4.0), (29, 7.0)] {
            (z[c], water[c]) = (top - 2.0, 2.0);
        }
        level_out(&mut z, &mut water, &[false; 36], cols);
        assert_eq!((z[7] + water[7], z[8] + water[8]), (10.0, 10.0));
        assert_eq!((water[9], z[9]), (0.0, 11.5));
        assert_eq!((z[29], water[29]), (5.0, 2.0));
    }

    #[test]
    fn carving_cuts_valleys_and_leaves_the_sea() {
        let patch = land(64, 64).carve((16, 16), 24, 4, 1, None);
        assert!(patch.z.iter().chain(&patch.soil).all(|v| v.is_finite()));
        assert!(patch.soil.iter().chain(&patch.flow).all(|v| *v >= 0.0));
        // Streams gather the water of many cells.
        let most = patch.flow.iter().copied().fold(0.0, f32::max);
        assert!(most >= 20.0);
        let land = land(64, 64);
        assert!(land.is_sea((0, 0), 4, 2) && !land.is_sea((0, 0), 30, 4));
    }

    #[test]
    fn rivers_leave_flat_ground() {
        let mut land = land(64, 64);
        let row = 32 * 64;
        // A lake that mud has filled, much wider than the river, in the way of the river.
        for c in (27..38).flat_map(|i| i * 64 + 24..i * 64 + 40) {
            (land.top[c], land.flow[c]) = (land.top[row + 24], 20.0);
        }
        let out = |land: &Land, from: usize| {
            let mut at = from;
            for _ in 0..200 {
                match land.next(at) {
                    Some(to) if !land.wet[to] => at = to,
                    to => return to.is_some(),
                }
            }
            false
        };
        land.turns.clear();
        let all = |land: &Land| (27..38).all(|i| (24..40).all(|j| out(land, i * 64 + j)));
        assert!(!all(&land));
        land.turns = land.way_out();
        assert!(all(&land));
        assert!(out(&land, row + 45));
    }
}
