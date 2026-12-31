//! Rivers as cells of water, 64 by 64 to a tile, only where there is water or a bank beside it.
//!
//! The finest are of 2.56 m (`FINEST`). A cell does not tell whether it is water: it tells how far its
//! middle is from the middle of the river, and how wide that is there. Both change so evenly
//! from cell to cell that a reader finds the shore between them, much finer than they are.
//! Wider cells hold the same rivers for whoever is further off, and `share`: how much of the
//! cell is water. So a river thins out with distance and is never lost.
//!
//! Written one by one, the cells of a world took 1 GB. But all of them follow from the places along the bed that they
//! are nearest to (`Spot`, one every 4 m). So those are what the disk holds, in 2% of the room, and
//! `cells` opens a tile when it is read.

use crate::bits::{Bits, Reader};
use crate::tiles::{SIDE, side};

/// Level of the finest cells, and of the widest.
pub const FINEST: u32 = 8;
pub const WIDEST: u32 = 14;
/// The finest cells go on past the shore as far as this (m).
pub const BANK: f32 = 22.0;
/// Falls are kept in tiles of this level.
pub const FALLS: u32 = 15;
/// Spots are kept in tiles of the first of these levels, for the cells up to that width in level `CLOSE`. Every few of them in tiles
/// of the second, for wider cells.
pub const KEPT: [u32; 2] = [11, 14];
pub const CLOSE: u32 = 10;
/// Metres from one spot to the next, and every how many are kept for the wide cells.
pub const STEP: f64 = 4.0;
pub const FAR: usize = 6;

/// Places are told in this many parts of a metre, levels, widths and times in these of a metre and a second, speeds in these of a metre a second.
const PLACES: f64 = 8.0;
const LEVELS: f32 = 32.0;
const WIDTHS: f32 = 8.0;
const TIMES: f32 = 8.0;
const SPEEDS: f32 = 8.0;
/// Shares from 0 to 1 are told in this many parts.
const PARTS: f32 = 15.0;
/// Numbers that share one length of code.
const BLOCK: usize = 32;

/// A place along a river.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spot {
    /// East and north on the map (m).
    pub at: [f64; 2],
    /// Surface of the water above the sea (m).
    pub level: f32,
    /// Half its width (m).
    pub half: f32,
    /// How long the water takes from the source to here (s), and how fast it is (m/s).
    pub time: f32,
    pub speed: f32,
    /// How white it is, how much it falls rather than runs, and how rocky its banks are, from 0 to 1.
    pub foam: f32,
    pub falls: f32,
    pub rocky: f32,
    /// How much of it is already the lake or the sea that it runs into, from 0 to 1.
    pub sea: f32,
    /// How sharply it bends, from -1 (to the right) to 1 (to the left).
    pub bend: f32,
    /// How much it parts into threads between banks of gravel, from 0 to 1.
    pub braid: f32,
    /// How dry its bed is, from 0 to 1: no water runs in it at 1. (Kept in the room of `sea`, as less than 0, so that older worlds can be read: no dry bed is a mouth.)
    pub dry: f32,
}

/// The same of a cell.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cell {
    pub level: f32,
    /// How far it is from the middle of the river (m): more than 0 to the left of where the water goes.
    pub aside: f32,
    /// 0: no river is near.
    pub half: f32,
    pub time: f32,
    pub speed: f32,
    pub foam: f32,
    pub falls: f32,
    pub rocky: f32,
    pub sea: f32,
    pub bend: f32,
    pub braid: f32,
    pub dry: f32,
    /// How much of the cell is water, from 0 to 1.
    pub share: f32,
}

impl Cell {
    pub fn is_there(&self) -> bool {
        self.half > 0.0
    }

    /// How far off the shore is (m): less than 0 in the water.
    pub fn off(&self) -> f32 {
        self.aside.abs() - self.half
    }
}

/// Where water comes down: the foot, on the water there. Metres, and m3/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fall {
    /// East and north of the south-west corner of the tile.
    pub at: [f32; 2],
    pub level: f32,
    pub height: f32,
    pub half: f32,
    pub flow: f32,
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Depth of a river in its middle (m), by half its width.
pub fn deep(half: f32) -> f32 {
    0.25 + 0.30 * half.powf(0.55)
}

const PLANES: usize = 12;

fn numbers(spot: &Spot) -> [i32; PLANES] {
    let part = |v: f32| (v * PARTS).round() as i32;
    [
        (spot.at[0] * PLACES).round() as i32,
        (spot.at[1] * PLACES).round() as i32,
        (spot.level * LEVELS).round() as i32,
        (spot.half * WIDTHS).round().max(1.0) as i32,
        (spot.time * TIMES).round() as i32,
        (spot.speed * SPEEDS).round() as i32,
        part(spot.foam),
        part(spot.falls),
        part(spot.rocky),
        if part(spot.dry) > 0 { -part(spot.dry) } else { part(spot.sea) },
        part(spot.bend),
        part(spot.braid),
    ]
}

/// What the numbers before tell of the next one: places and times go on as they did.
fn guess(rows: &[[i32; PLANES]], k: usize, plane: usize) -> i32 {
    match (k, plane) {
        (0, _) => 0,
        (2.., 0 | 1 | 4) => 2 * rows[k - 1][plane] - rows[k - 2][plane],
        _ => rows[k - 1][plane],
    }
}

/// Write pieces of rivers.
pub fn pack(lines: &[Vec<Spot>]) -> Vec<u8> {
    let mut out = Bits::default();
    out.push(lines.len() as u32, 20);
    for line in lines {
        out.push(line.len() as u32, 20);
        let rows: Vec<_> = line.iter().map(numbers).collect();
        for plane in 0..PLANES {
            let told: Vec<i32> = (0..rows.len()).map(|k| rows[k][plane] - guess(&rows, k, plane)).collect();
            // (The first is far larger than the others.)
            let (first, rest) = told.split_at(1);
            out.numbers(first);
            rest.chunks(BLOCK).for_each(|block| out.numbers(block));
        }
    }
    out.end()
}

pub fn unpack(bytes: &[u8]) -> Vec<Vec<Spot>> {
    let mut from = Reader::new(bytes);
    let count = from.take(20);
    (0..count).map(|_| {
        let mut rows = vec![[0; PLANES]; from.take(20) as usize];
        for plane in 0..PLANES {
            let mut told = vec![0; rows.len()];
            let (first, rest) = told.split_at_mut(1);
            from.numbers(first);
            rest.chunks_mut(BLOCK).for_each(|block| from.numbers(block));
            for (k, v) in told.into_iter().enumerate() {
                rows[k][plane] = v + guess(&rows, k, plane);
            }
        }
        rows.into_iter().map(|[x, y, level, half, time, speed, foam, falls, rocky, sea, bend, braid]| {
            let part = |v: i32| v as f32 / PARTS;
            Spot { at: [x, y].map(|v| v as f64 / PLACES), level: level as f32 / LEVELS, half: half as f32 / WIDTHS, time: time as f32 / TIMES, speed: speed as f32 / SPEEDS, foam: part(foam), falls: part(falls), rocky: part(rocky), sea: part(sea.max(0)), bend: part(bend), braid: part(braid), dry: part((-sea).max(0)) }
        }).collect()
    }).collect()
}

/// For each of `n` by `n` cells `h` metres wide from a corner of the map, the river whose water is nearest, if it is within `reach` of a river half as wide as that is told.
/// `lines`: pieces of rivers, each from its first spot to its last.
pub fn nearest<'a>(lines: impl Iterator<Item = &'a [Spot]>, corner: [f64; 2], n: usize, h: f64, reach: impl Fn(f32) -> f64) -> Vec<Cell> {
    let mut out = vec![Cell::default(); n * n];
    let wide = n as f64 * h;
    // (Of one river a cell takes the nearest place of its middle, and only between two rivers the nearest shore: by the shore alone, a place where it
    // widens quickly had all cells round it, and its water went in rings.)
    let mut mine: Vec<Cell> = Vec::new();
    for spots in lines {
        mine.clear();
        mine.resize(n * n, Cell::default());
        let mut a = 0;
        while a + 1 < spots.len() {
            // (A wide river needs no cell looked at once for every 4 m of it.)
            let b = (a + ((spots[a].half as f64 / (3.0 * STEP)) as usize).clamp(1, 8)).min(spots.len() - 1);
            let from = std::mem::replace(&mut a, b);
            let (p, q) = (spots[from].at, spots[b].at);
            let widest = spots[from].half.max(spots[b].half);
            let reach = reach(widest);
            let out_to = widest as f64 + reach;
            if (0..2).any(|k| p[k].max(q[k]) + out_to < corner[k] || p[k].min(q[k]) - out_to > corner[k] + wide) {
                continue;
            }
            let along = [q[0] - p[0], q[1] - p[1]];
            let long = (along[0] * along[0] + along[1] * along[1]).max(1e-9);
            let range = |k: usize| {
                let cell = |v: f64| (v - corner[k]) / h - 0.5;
                let low = cell(p[k].min(q[k]) - out_to).ceil().max(0.0) as usize;
                low..((cell(p[k].max(q[k]) + out_to).floor() + 1.0).max(0.0) as usize).min(n)
            };
            for i in range(1) {
                for j in range(0) {
                    let off = [corner[0] + (j as f64 + 0.5) * h - p[0], corner[1] + (i as f64 + 0.5) * h - p[1]];
                    let t = ((off[0] * along[0] + off[1] * along[1]) / long).clamp(0.0, 1.0);
                    let far = (off[0] - along[0] * t).hypot(off[1] - along[1] * t);
                    if far > out_to {
                        continue;
                    }
                    // (Between two spots of all there are.)
                    let on = from as f64 + t * (b - from) as f64;
                    let k = (on as usize).min(b - 1);
                    let t = (on - k as f64) as f32;
                    let (u, v) = (&spots[k], &spots[k + 1]);
                    let half = mix(u.half, v.half, t);
                    let apart = far as f32 - half;
                    let cell = &mut mine[i * n + j];
                    if apart > reach as f32 || cell.is_there() && cell.aside.abs() <= far as f32 {
                        continue;
                    }
                    let left = along[0] * off[1] - along[1] * off[0] >= 0.0;
                    // (As much of it as the river takes of its width.)
                    let covers = (half.min(far as f32 + 0.5 * h as f32) - (-half).max(far as f32 - 0.5 * h as f32)).max(0.0) / h as f32;
                    *cell = Cell {
                        level: mix(u.level, v.level, t),
                        aside: if left { far as f32 } else { -far as f32 },
                        half,
                        time: mix(u.time, v.time, t),
                        speed: mix(u.speed, v.speed, t),
                        foam: mix(u.foam, v.foam, t),
                        falls: mix(u.falls, v.falls, t),
                        rocky: mix(u.rocky, v.rocky, t),
                        sea: mix(u.sea, v.sea, t),
                        bend: mix(u.bend, v.bend, t),
                        braid: mix(u.braid, v.braid, t),
                        dry: mix(u.dry, v.dry, t),
                        share: covers * (1.0 - mix(u.dry, v.dry, t)),
                    };
                }
            }
        }
        for (cell, new) in out.iter_mut().zip(&mine).filter(|(_, new)| new.is_there()) {
            if !cell.is_there() || new.off() < cell.off() {
                *cell = *new;
            }
        }
    }
    out
}

/// How far from the water cells of a level go (m): any place within `BANK` has cells all round it.
pub fn reach(level: u32) -> f64 {
    BANK as f64 + 1.7 * side(level)
}

/// Which of the kept tiles holds the spots for a tile of cells.
pub fn holds((level, x, y): (u32, usize, usize)) -> (u32, usize, usize) {
    let kept = KEPT[(level > CLOSE) as usize];
    (kept, x >> (kept - level), y >> (kept - level))
}

/// The cells of a tile, row by row from the south-west, from the spots of the tile that `holds` them.
pub fn cells(lines: &[Vec<Spot>], (level, x, y): (u32, usize, usize)) -> Option<Vec<Cell>> {
    let wide = SIDE as f64 * side(level);
    let out = nearest(lines.iter().map(|l| &l[..]), [x as f64 * wide, y as f64 * wide], SIDE, side(level), |_| reach(level));
    out.iter().any(Cell::is_there).then_some(out)
}

pub fn pack_falls(falls: &[Fall]) -> Vec<u8> {
    falls.iter().flat_map(|f| [f.at[0], f.at[1], f.level, f.height, f.half, f.flow]).flat_map(f32::to_le_bytes).collect()
}

pub fn unpack_falls(bytes: &[u8]) -> Vec<Fall> {
    let numbers: Vec<f32> = bytes.chunks(4).filter_map(|b| Some(f32::from_le_bytes(b.try_into().ok()?))).collect();
    numbers.chunks(6).filter(|v| v.len() == 6).map(|v| Fall { at: [v[0], v[1]], level: v[2], height: v[3], half: v[4], flow: v[5] }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A river that runs aslant, a bend in it.
    fn river() -> Vec<Spot> {
        (0..200).map(|k| {
            let far = k as f64 * STEP;
            Spot { at: [100.0 + 0.9 * far, 50_000.0 + 0.3 * far + 20.0 * (far / 60.0).sin()], level: 80.0 - 0.02 * far as f32, half: 6.0 + 0.01 * far as f32, time: 90_000.0 + 0.8 * far as f32, speed: 1.25, foam: 0.2, falls: 0.0, rocky: 1.0, bend: -0.4, ..Spot::default() }
        }).collect()
    }

    #[test]
    fn spots_come_back() {
        let mut lines = vec![river(), river()[..5].to_vec()];
        lines[0][7].dry = 1.0;
        lines[0][9].sea = 1.0;
        let bytes = pack(&lines);
        let back = unpack(&bytes);
        assert_eq!(back[1].len(), 5);
        for (a, b) in lines[0].iter().zip(&back[0]) {
            assert!((0..2).all(|k| (a.at[k] - b.at[k]).abs() < 0.07) && (a.level - b.level).abs() < 0.02 && (a.half - b.half).abs() < 0.07);
            assert!((a.time - b.time).abs() < 0.07 && a.speed == b.speed && a.rocky == b.rocky && a.falls == b.falls && a.bend == b.bend && a.dry == b.dry && a.sea == b.sea);
        }
        assert!(bytes.len() < 450, "{} bytes", bytes.len());
        let falls = [Fall { at: [1.5, 20_000.0], level: 12.0, height: 30.0, half: 4.0, flow: 0.5 }; 3];
        assert_eq!(unpack_falls(&pack_falls(&falls)), falls);
    }

    #[test]
    fn as_much_water_is_seen_on_cells_of_any_width() {
        let lines = [river()];
        let area = |level: u32| -> f32 {
            let wide = SIDE as f64 * side(level);
            let first = [0.0, 49_000.0].map(|v| (v / wide) as usize);
            let last = [1200.0, 51_000.0].map(|v| (v / wide) as usize);
            let tiles = (first[1]..=last[1]).flat_map(|y| (first[0]..=last[0]).map(move |x| (level, x, y)));
            tiles.filter_map(|at| cells(&lines, at)).flatten().map(|c| c.share).sum::<f32>() * (side(level) * side(level)) as f32
        };
        let finest = area(FINEST);
        for level in FINEST + 1..=WIDEST {
            assert!((area(level) / finest - 1.0).abs() < 0.25, "{} m2 on level {level}, {finest} on the finest", area(level));
        }
    }

    #[test]
    fn a_cell_tells_where_the_shore_is() {
        let lines = [river()];
        let tile = (FINEST, 0, (50_000.0 / 163.84) as usize);
        let cells = cells(&lines, tile).unwrap();
        let middle = |c: usize| [(c % SIDE) as f64 * 2.56 + 1.28, tile.2 as f64 * 163.84 + (c / SIDE) as f64 * 2.56 + 1.28];
        for (c, cell) in cells.iter().enumerate().filter(|(_, c)| c.is_there()) {
            let at = middle(c);
            // (To the straight lines between the spots, at sixteen places of each.)
            let between = lines[0].windows(2).flat_map(|s| (0..16).map(move |k| [0, 1].map(|a| s[0].at[a] + (s[1].at[a] - s[0].at[a]) * k as f64 / 16.0)));
            let far = between.map(|s| (s[0] - at[0]).hypot(s[1] - at[1])).fold(f64::MAX, f64::min);
            assert!((cell.aside.abs() as f64 - far).abs() < 0.15 && cell.off() as f64 <= reach(FINEST));
        }
    }
}
