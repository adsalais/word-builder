//! The rivers of the finished ground: where they run, how high their water stands, and the beds
//! that they have there.
//!
//! The erosion works on cells of 41 m, wider than most rivers. So once it is over, each river
//! looks for the floor of its valley on that ground (`Tracer::line`), and its water is laid along it: it only goes
//! down, and cuts and fills the ground as little as that allows (`falling`). Then the ground is carved
//! to it, on the cells of 41 m (`Streams::carve`), so that no river runs in a ditch of its own or on a
//! dam. Last, the water is written down (`Streams::write`): the store makes cells of 2.56 m and wider ones of it.
//!
//! Rivers are made from the largest to the smallest, as the small ones end in the large.

use crate::biomes;
use crate::courses::Curve;
use crate::grid::ramp;
use crate::local::{Land, RIVER};
use crate::rock;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::f32::consts::PI;
use world_store::streams::{CLOSE, Cell, FALLS, FAR, Fall, KEPT, STEP, Spot, WIDEST, deep, nearest, reach};
use world_store::tiles::{SIDE, Store, side};

/// Least flow of a river that has water of its own in the game wherever it runs (m3/s): under it a brook is under 5 m wide.
pub const LEAST: f32 = 0.2;
/// In hills and mountains a brook begins where so much land drains to a place (km2), in the least hills and in high mountains: each valley that water
/// has cut has one. That much water it has at the least (m3/s), or the land is too dry.
const DRAINS: [f32; 2] = [11.0, 1.9];
const TRICKLE: f32 = 0.004;
/// How much ice melts, for each km2 of a glacier (m3/s), and how much ice gives rise to a river where it ends (km2).
const MELTS: f32 = 0.05;
pub(crate) const SNOUT: f32 = 2.5;
/// From this flow on a river keeps its water through dry country: such ones have a fertile valley there (m3/s). All others are beds of sand and gravel.
const LASTS: f32 = 4.0;
/// The same where only dry scrub grows (m3/s).
const LASTS_IN_SCRUB: f32 = 1.0;
/// How long it must have been out of dry country to run again (m).
const AGAIN: f32 = 3000.0;
/// How deep a brook may cut into the land it crosses (m).
const THROUGH: f32 = 28.0;
/// How far the land rises and falls within some 1.3 km there (m).
const RELIEF: [f32; 2] = [50.0, 260.0];
/// How far a line may leave the curve that the erosion went by (m), and the steps in which it looks.
const ASIDE: usize = 14;
const LOOK: f64 = 8.0;
/// How high the ground beside stands over the water of a brook (m).
const SHORE: f32 = 0.5;
const GRAVITY: f32 = 9.8;

/// What the rivers have to know of the finished ground, in metres.
pub trait Ground: Sync {
    /// How high it is.
    fn at(&self, x: f64, y: f64) -> f32;
    /// How high the lake or the sea stands there, if it covers the ground.
    fn lake(&self, x: f64, y: f64) -> Option<f32>;
}

/// The flow that a river is drawn with, for the one it has (m3/s). Brooks are drawn larger than they are, or none would see them in their valleys.
fn drawn(flow: f32) -> f32 {
    flow + 1.2 * flow.sqrt() * (-flow / 4.0).exp()
}

/// Half the width of a river (m) by its flow (m3/s). Natural rivers are about
/// 7 times the root of their flow wide. The small ones have more here, or they are lost in the land.
pub fn section(flow: f32) -> f32 {
    0.5 * (2.8 + 7.4 * flow.sqrt())
}

/// How far from the water of a river that wide the ground is carved to it (m).
fn valley(half: f32) -> f64 {
    (110.0 + 7.0 * half as f64).min(560.0)
}

/// How deep a river that wide has cut into its plain (m): from the land down to the water. In some countries hardly, in
/// others the larger ones run in valleys far under the plain.
fn sunk(half: f32, [x, y]: [f64; 2]) -> f32 {
    let country = 0.25 + 0.75 * smooth(0.40, 0.72, 0.7 * over_map([x, y], 31_000.0, 55) + 0.3 * over_map([x, y], 9_000.0, 56));
    ((0.6 + 0.24 * half) * (1.0 + 3.6 * country * smooth(4.0, 18.0, half))).min(46.0)
}

/// How high the shore stands over the water (m).
fn shore(half: f32) -> f32 {
    SHORE + (0.02 * half).min(1.0)
}

/// How a rock lies in the bed of a river: how much of it breaks into steps, and how much is left as blocks. Soft rock does neither.
fn steps_and_blocks(rock: u8) -> [f32; 2] {
    match rock {
        rock::GRANITE | rock::GNEISS => [0.35, 1.0],
        rock::BASALT | rock::ANDESITE | rock::RHYOLITE => [0.9, 0.8],
        rock::LIMESTONE | rock::DOLOMITE | rock::MARBLE => [1.0, 0.5],
        rock::SANDSTONE | rock::CLIFF | rock::CONGLOMERATE | rock::QUARTZITE => [1.0, 0.7],
        rock::SCHIST | rock::SLATE => [0.7, 0.6],
        rock::MORAINE | rock::SCREE => [0.2, 1.0],
        rock::TUFF | rock::CHALK => [0.4, 0.3],
        _ => [0.1, 0.25],
    }
}

/// How a river ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Lake,
    /// In another one, at a cell of the atlas.
    Joins(usize, usize),
    Lost,
}

/// From which slope on it runs down a wall.
const WALL: f32 = 0.5;
/// How much wider half of it may get for each metre.
const WIDENS: f32 = 0.7;

/// A river from its source, a lake or a glacier down to where it ends, as cells of the atlas.
struct Course {
    cells: Vec<usize>,
    end: End,
}

/// One that has been laid on the ground.
struct Line {
    spots: Vec<Spot>,
    falls: Vec<Fall>,
}

/// How many tiles are written at a time.
const BATCH: usize = 512;

pub struct Streams {
    lines: Vec<Line>,
}

/// A piece of a line: which, and from which of its spots to which.
type Piece = (u32, u32, u32);

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smooth(from: f32, to: f32, x: f32) -> f32 {
    ramp(((x - from) / (to - from)) as f64) as f32
}

/// A number from 0 to 1 for two whole ones.
fn lot(i: i64, j: i64, kind: u64) -> f32 {
    let mut w = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ kind.wrapping_mul(0x1656_67B1_9E37_79F9);
    w = (w ^ (w >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    w = (w ^ (w >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((w ^ (w >> 31)) >> 40) as f32 / (1u32 << 24) as f32
}

/// A smooth noise along a line, 0 to 1, whose bumps are 1 long.
fn uneven(at: f64, of: i64, kind: u64) -> f32 {
    let i = at.floor();
    let t = (at - i) as f32;
    mix(lot(i as i64, of, kind), lot(i as i64 + 1, of, kind), t * t * (3.0 - 2.0 * t))
}

fn apart(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Where the water of each cell of the atlas goes, and which cells have a river that is drawn. The atlas only knows those from `RIVER` on: the
/// ways of the brooks above them come from its ground.
pub(crate) struct Ways {
    pub(crate) next: Vec<u32>,
    /// Flow it is drawn with (m3/s).
    flow: Vec<f32>,
    river: Vec<bool>,
    /// How much ice drains to each cell (km2).
    pub(crate) melts: Vec<f32>,
    land: Vec<Thirst>,
}

/// What a country does to a river that is not large.
#[derive(Clone, Copy, PartialEq)]
enum Thirst {
    /// Its water sinks into the ground, if it has less than this (m3/s).
    Dries(f32),
    /// The green strip by a large river, or by a lake: as the country round it.
    Beside,
    Rains,
}

pub(crate) const NOWHERE: u32 = u32::MAX;

impl Ways {
    pub(crate) fn new(land: &Land, ice: &[f32], lives: &[u8]) -> Ways {
        let cells = land.wet.len();
        let grid = &land.grid;
        let known = |c: usize| !land.thawed[c] && (land.wet[c] || land.flow[c] >= RIVER);
        // From the rivers and lakes up over all land, the lowest first: so each cell has a way down, over the lowest pass where it lies in a hollow.
        let up = |v: f32| (v * 64.0).round() as i32;
        let mut full = vec![i32::MAX; cells];
        let mut next = vec![NOWHERE; cells];
        let mut order: Vec<u32> = Vec::new();
        let mut open = BinaryHeap::new();
        for c in (0..cells).filter(|&c| known(c)) {
            full[c] = up(land.top[c]);
            open.push(Reverse((full[c], c as u32)));
            if !land.wet[c] {
                next[c] = land.next(c).map_or(NOWHERE, |n| n as u32);
            }
        }
        while let Some(Reverse((high, c))) = open.pop() {
            if !known(c as usize) {
                order.push(c);
            }
            for (_, n) in grid.sides(c as usize) {
                if full[n] == i32::MAX {
                    (full[n], next[n]) = (high.max(up(land.top[n])), c);
                    open.push(Reverse((full[n], n as u32)));
                }
            }
        }
        // Where it is steeper another way, that way.
        let steeper: Vec<u32> = order.par_iter().map(|&c| {
            let c = c as usize;
            let down = |(k, n): (usize, usize)| ((full[c] - full[n]) as f64 / grid.reach(k), n as u32);
            grid.sides(c).map(down).filter(|v| v.0 > 0.0).max_by(|a, b| a.0.total_cmp(&b.0)).map_or(next[c], |v| v.1)
        }).collect();
        order.iter().zip(steeper).for_each(|(&c, n)| next[c as usize] = n);
        // How much land drains to each (km2), and how much water that gives.
        let rain = land.rain(1);
        let own = (grid.h * grid.h / 1e6) as f32;
        let mut drains = vec![own; cells];
        let mut flow: Vec<f32> = (0..cells).map(|c| if known(c) { land.flow[c] } else { rain[c] + if ice[c] > 0.0 { MELTS * own } else { 0.0 } }).collect();

        order.sort_unstable_by_key(|&c| Reverse(full[c as usize]));
        let level = |order: &[u32]| -> Vec<u32> {
            // (Cells of one height, as in hollows that are full, in the order that the water takes.)
            let mut into: HashMap<u32, u32> = order.iter().map(|&c| (c, 0)).collect();
            for &c in order {
                if let Some(count) = into.get_mut(&next[c as usize]) {
                    *count += 1;
                }
            }
            let mut out: Vec<u32> = order.iter().copied().filter(|c| into[c] == 0).collect();
            let mut k = 0;
            while k < out.len() {
                if let Some(count) = into.get_mut(&next[out[k] as usize]) {
                    *count -= 1;
                    if *count == 0 {
                        out.push(next[out[k] as usize]);
                    }
                }
                k += 1;
            }
            out
        };
        for same in order.chunk_by(|a, b| full[*a as usize] == full[*b as usize]) {
            let sorted = if same.len() > 1 { level(same) } else { same.to_vec() };
            for c in sorted.into_iter().map(|c| c as usize) {
                let n = next[c] as usize;
                if !known(n) {
                    drains[n] += drains[c];
                    flow[n] += flow[c];
                }
            }
        }
        // And how much ice, down the known rivers too: most glaciers have one under them.
        let mut melts: Vec<f32> = ice.iter().map(|&v| if v > 0.0 { own } else { 0.0 }).collect();
        let mut into = vec![0u8; cells];
        next.iter().filter(|&&n| n != NOWHERE).for_each(|&n| into[n as usize] += 1);
        let mut free: Vec<u32> = (0..cells as u32).filter(|&c| into[c as usize] == 0).collect();
        while let Some(c) = free.pop() {
            let n = next[c as usize];
            if n != NOWHERE {
                melts[n as usize] += melts[c as usize];
                into[n as usize] -= 1;
                if into[n as usize] == 0 {
                    free.push(n);
                }
            }
        }
        flow.iter_mut().zip(&melts).for_each(|(v, m)| *v = v.max(MELTS * m));
        // (Over some 1.3 km: a brook belongs to the slopes round it, not to the floor it runs on.)
        let (low, high) = (spread_out(land, f32::min), spread_out(land, f32::max));
        let hills = |c: usize| ((high[c] - low[c] - RELIEF[0]) / (RELIEF[1] - RELIEF[0])).clamp(0.0, 1.0);
        let begins = |c: usize| {
            let hills = hills(c);
            if land.wet[c] || ice[c] > 0.0 {
                return false;
            }
            // Each glacier gives rise to a river, where it ends or where the lake before it runs over.
            if grid.sides(c).any(|(_, n)| next[n] == c as u32 && (ice[n] > 0.0 || land.thawed[n]) && melts[n] >= SNOUT) {
                return true;
            }
            land.flow[c] >= LEAST || hills > 0.0 && (flow[c] >= TRICKLE && drains[c] >= mix(DRAINS[0], DRAINS[1], hills.sqrt()))
        };
        let mut river: Vec<bool> = (0..cells).into_par_iter().map(begins).collect();
        // What has begun goes on, whatever land it comes to.
        for c in 0..cells {
            let mut at = c;
            while river[at] && next[at] != NOWHERE {
                at = next[at] as usize;
                if river[at] || land.wet[at] || ice[at] > 0.0 {
                    break;
                }
                river[at] = true;
            }
        }
        flow.par_iter_mut().for_each(|v| *v = drawn(*v));
        let of = |c: usize| match lives.get(c).copied().unwrap_or(biomes::TEMPERATE_FOREST) {
            // (A glacier feeds its river all summer.)
            biomes::COLD_DESERT if melts[c] >= SNOUT => Thirst::Rains,
            biomes::COLD_DESERT | biomes::HOT_DESERT | biomes::SEMI_DESERT | biomes::FOG_DESERT | biomes::SAND_SEA | biomes::SALT_FLAT | biomes::BADLANDS => Thirst::Dries(LASTS),
            biomes::DRY_SCRUB => Thirst::Dries(LASTS_IN_SCRUB),
            biomes::FERTILE_VALLEY => Thirst::Beside,
            _ => Thirst::Rains,
        };
        let country = (0..cells).map(of).collect();
        Ways { next, flow, river, melts, land: country }
    }

    #[cfg(test)]
    pub(crate) fn river(&self, c: usize) -> bool {
        self.river[c]
    }

    fn next(&self, c: usize) -> Option<usize> {
        (self.next[c] != NOWHERE).then_some(self.next[c] as usize)
    }
}

/// The least or the most height of the atlas within four cells.
fn spread_out(land: &Land, pick: fn(f32, f32) -> f32) -> Vec<f32> {
    let mut out = land.top.clone();
    for _ in 0..4 {
        out = (0..out.len()).into_par_iter().map(|c| land.grid.sides(c).fold(out[c], |v, (_, n)| pick(v, out[n]))).collect();
    }
    out
}

/// The rivers of the atlas, the ones that others end in before those.
fn courses(land: &Land, ways: &Ways) -> Vec<Vec<Course>> {
    let cells = land.wet.len();
    let river = |c: usize| ways.river[c];
    let main = |b: usize| land.grid.sides(b).map(|v| v.1).filter(|&a| river(a) && ways.next(a) == Some(b)).max_by(|a, b| ways.flow[*a].total_cmp(&ways.flow[*b]).then(b.cmp(a)));
    let heads: Vec<usize> = (0..cells).into_par_iter().filter(|&c| river(c) && main(c).is_none()).collect();
    let all: Vec<(Vec<usize>, Option<usize>, End)> = heads.into_par_iter().map(|head| {
        let mut way = vec![head];
        loop {
            let here = way[way.len() - 1];
            match ways.next(here) {
                Some(next) if land.wet[next] => return (way, None, End::Lake),
                Some(next) if river(next) && way.len() < 20_000 => {
                    if main(next) != Some(here) {
                        return (way, Some(next), End::Lost);
                    }
                    way.push(next);
                }
                _ => return (way, None, End::Lost),
            }
        }
    }).collect();
    // Which river holds each cell, and how many others lie between a river and the sea.
    let mut of = vec![u32::MAX; cells];
    for (k, (way, ..)) in all.iter().enumerate() {
        way.iter().for_each(|&c| of[c] = k as u32);
    }
    let into = |k: usize| all[k].1.map(|c| of[c]).filter(|&k| k != u32::MAX).map(|k| k as usize);
    let rank = |k: usize| std::iter::successors(Some(k), |&k| into(k)).take(200).count() - 1;
    let mut order: Vec<(usize, usize)> = (0..all.len()).map(|k| (rank(k), k)).collect();
    order.sort_unstable();
    let mut place = vec![0; all.len()];
    order.iter().enumerate().for_each(|(n, &(_, k))| place[k] = n);
    let ranks = order.last().map_or(0, |v| v.0 + 1);
    let mut out: Vec<Vec<Course>> = (0..ranks).map(|_| Vec::new()).collect();
    for (rank, k) in order {
        let (way, cell, end) = &all[k];
        let end = match (cell, into(k)) {
            (Some(cell), Some(into)) => End::Joins(place[into], *cell),
            _ => *end,
        };
        out[rank].push(Course { cells: way.clone(), end });
    }
    out
}

/// The highest that never rises on the way and is as near to `want` as can be: to cut costs one, to fill twelve times as much.
fn falling(want: &[f32]) -> Vec<f32> {
    let mut out: Vec<f32> = want.to_vec();
    for _ in 0..4 {
        let mut blocks: Vec<(f64, f64, usize)> = Vec::new();
        for (&v, &now) in want.iter().zip(&out) {
            let weight = if now > v { 12.0 } else { 1.0 };
            blocks.push((v as f64 * weight, weight, 1));
            while blocks.len() > 1 {
                let (a, b) = (blocks[blocks.len() - 2], blocks[blocks.len() - 1]);
                if a.0 / a.1 >= b.0 / b.1 {
                    break;
                }
                blocks.pop();
                let last = blocks.len() - 1;
                blocks[last] = (a.0 + b.0, a.1 + b.1, a.2 + b.2);
            }
        }
        let mut k = 0;
        for (sum, weight, count) in blocks {
            out[k..k + count].fill((sum / weight) as f32);
            k += count;
        }
    }
    out
}

/// Even out a row of places, but its ends.
fn evened(at: &mut [[f64; 2]], rounds: usize) {
    for _ in 0..rounds {
        let was = at.to_vec();
        for k in 1..at.len().saturating_sub(1) {
            at[k] = [0, 1].map(|a| 0.5 * was[k][a] + 0.25 * (was[k - 1][a] + was[k + 1][a]));
        }
    }
}

/// The same line with a place every `step` metres, and what `of` tells at each of the old ones.
fn spaced(at: &[[f64; 2]], of: &[f32], step: f64) -> (Vec<[f64; 2]>, Vec<f32>) {
    let mut far = vec![0.0; at.len()];
    for k in 1..at.len() {
        far[k] = far[k - 1] + apart(at[k - 1], at[k]);
    }
    let long = far[far.len() - 1];
    let count = (long / step).round().max(1.0) as usize;
    let mut k = 1;
    (0..=count).map(|n| {
        let here = long * n as f64 / count as f64;
        while k + 1 < at.len() && far[k] < here {
            k += 1;
        }
        let t = ((here - far[k - 1]) / (far[k] - far[k - 1]).max(1e-9)).clamp(0.0, 1.0);
        ([0, 1].map(|a| at[k - 1][a] + (at[k][a] - at[k - 1][a]) * t), mix(of[k - 1], of[k], t as f32))
    }).unzip()
}

/// The ways aside from a line at each of its places (to the left).
fn asides(at: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let last = at.len() - 1;
    (0..at.len()).map(|k| {
        let (a, b) = (at[k.saturating_sub(2)], at[(k + 2).min(last)]);
        let long = apart(a, b).max(1e-6);
        [(a[1] - b[1]) / long, (b[0] - a[0]) / long]
    }).collect()
}

struct Tracer<'a, G> {
    land: &'a Land,
    ways: &'a Ways,
    ground: &'a G,
    lines: &'a [Line],
}

impl<G: Ground> Tracer<'_, G> {
    /// The curve that the erosion carved, with the flow at each place.
    fn raw(&self, course: &Course) -> (Vec<[f64; 2]>, Vec<f32>) {
        let (mut at, mut flow) = (Vec::new(), Vec::new());
        let cells = &course.cells;
        for (k, &b) in cells.iter().enumerate() {
            let a = if k > 0 { cells[k - 1] } else { b };
            let curve: Curve = self.land.curve(a, b, self.ways.next(b).unwrap_or(b));
            let own = self.ways.flow[b];
            for n in 0..20 {
                let (x, y) = self.land.along(&curve, n as f64 / 20.0);
                at.push([x, y]);
                flow.push(own);
            }
            if k + 1 == cells.len() {
                let (x, y) = self.land.along(&curve, 1.0);
                at.push([x, y]);
                flow.push(own);
            }
        }
        (at, flow)
    }

    /// The best way along the floor of the valley: from place to place, aside from the curve by as much as is worth it.
    fn floor(&self, at: &[[f64; 2]]) -> Vec<[f64; 2]> {
        const WAYS: usize = 2 * ASIDE + 1;
        let ways = asides(at);
        let place = |k: usize, o: usize| {
            let far = (o as f64 - ASIDE as f64) * LOOK;
            [at[k][0] + ways[k][0] * far, at[k][1] + ways[k][1] * far]
        };
        let mut from = vec![[0u8; WAYS]; at.len()];
        let mut cost = [0.0f32; WAYS];
        for (k, came) in from.iter_mut().enumerate() {
            let high: [f32; WAYS] = std::array::from_fn(|o| {
                let [x, y] = place(k, o);
                self.ground.at(x, y)
            });
            let low = high.iter().copied().fold(f32::MAX, f32::min);
            let was = cost;
            for o in 0..WAYS {
                let (mut best, mut way) = (f32::MAX, o);
                for (p, was) in was.iter().enumerate().take(o + 3).skip(o.saturating_sub(2)) {
                    let v = was + 0.35 * (p as f32 - o as f32).powi(2);
                    if v < best {
                        (best, way) = (v, p);
                    }
                }
                came[o] = way as u8;
                let out = (o as f32 - ASIDE as f32) / ASIDE as f32;
                cost[o] = best + (high[o] - low).min(25.0) + 0.4 * out * out;
            }
            // (Only their differences count, and a long river adds up to more than an f32 tells apart.)
            let least = cost.iter().copied().fold(f32::MAX, f32::min);
            cost.iter_mut().for_each(|c| *c -= least);
        }
        let mut o = (0..WAYS).min_by(|a, b| cost[*a].total_cmp(&cost[*b])).expect("some way");
        let mut out = vec![[0.0; 2]; at.len()];
        for k in (0..at.len()).rev() {
            out[k] = place(k, o);
            o = from[k][o] as usize;
        }
        out
    }

    /// The way of a brook down through these cells of the atlas, on the finished ground: the one that climbs the least, then the shortest. The atlas does not
    /// know the valleys that are narrower than its cells, and a brook laid by it alone cut through their sides.
    fn valley_way(&self, cells: &[usize], goal: [f64; 2]) -> Vec<[f64; 2]> {
        const FINE: usize = 8;
        let grid = &self.land.grid;
        let h = grid.h / FINE as f64;
        // (Each cell of the atlas and those round it, as pieces of 8 by 8.)
        let mut pieces: HashMap<usize, u32> = HashMap::new();
        for &c in cells {
            for n in std::iter::once(c).chain(grid.sides(c).map(|v| v.1)) {
                let next = pieces.len() as u32;
                pieces.entry(n).or_insert(next);
            }
        }
        let wide = grid.cols * FINE;
        let index = |i: usize, j: usize| pieces.get(&(i / FINE * grid.cols + j / FINE)).map(|&p| p as usize * FINE * FINE + i % FINE * FINE + j % FINE);
        let place = |i: usize, j: usize| [(j as f64 + 0.5) * h, (i as f64 + 0.5) * h];
        let mut high = vec![f32::NAN; pieces.len() * FINE * FINE];
        for (&c, &p) in &pieces {
            for k in 0..FINE * FINE {
                let [x, y] = place(c / grid.cols * FINE + k / FINE, c % grid.cols * FINE + k % FINE);
                high[p as usize * FINE * FINE + k] = self.ground.at(x, y);
            }
        }
        // From its end up to its source, so that what it climbs is what falls that way.
        let (gi, gj) = ((goal[1] / h) as usize, (goal[0] / h) as usize);
        let head = cells[0];
        let mut cost = vec![f32::MAX; high.len()];
        let mut from = vec![u32::MAX; high.len()];
        let mut open = BinaryHeap::new();
        let Some(end) = index(gi, gj) else { return Vec::new() };
        cost[end] = 0.0;
        open.push(Reverse((0u32, (gi * wide + gj) as u32)));
        let source = (head / grid.cols * FINE + FINE / 2, head % grid.cols * FINE + FINE / 2);
        let mut last = None;
        while let Some(Reverse((far, at))) = open.pop() {
            let (i, j) = (at as usize / wide, at as usize % wide);
            let here = index(i, j).expect("it was there");
            if far > (cost[here] * 256.0) as u32 {
                continue;
            }
            if (i, j) == source {
                last = Some(at);
                break;
            }
            for (di, dj) in crate::grid::AROUND {
                let (Some(a), Some(b)) = (i.checked_add_signed(di), j.checked_add_signed(dj)) else { continue };
                if b >= wide {
                    continue;
                }
                let Some(n) = index(a, b) else { continue };
                let long = if di != 0 && dj != 0 { 1.414 } else { 1.0 } * h as f32;
                let next = cost[here] + (high[here] - high[n]).max(0.0) + 0.012 * long;
                if next < cost[n] {
                    (cost[n], from[n]) = (next, at);
                    open.push(Reverse(((next * 256.0) as u32, (a * wide + b) as u32)));
                }
            }
        }
        let mut out = Vec::new();
        while let Some(at) = last {
            let (i, j) = (at as usize / wide, at as usize % wide);
            out.push(place(i, j));
            last = index(i, j).map(|k| from[k]).filter(|&f| f != u32::MAX);
        }
        out
    }

    /// Bends of its own, where the ground is level enough for them.
    fn meander(&self, at: &mut [[f64; 2]], flow: &[f32], of: i64) {
        let ways = asides(at);
        let last = at.len() - 1;
        let mut free = vec![0.0f32; at.len()];
        for (k, free) in free.iter_mut().enumerate() {
            let heights = [-60.0, -30.0, 0.0, 30.0, 60.0].map(|far| self.ground.at(at[k][0] + ways[k][0] * far, at[k][1] + ways[k][1] * far));
            let (low, high) = heights.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            let (up, down) = (at[k.saturating_sub(20)], at[(k + 20).min(last)]);
            let falls = (self.ground.at(up[0], up[1]) - self.ground.at(down[0], down[1])) / apart(up, down).max(1.0) as f32;
            *free = (1.0 - smooth(2.0, 7.0, high - low)) * (1.0 - smooth(0.006, 0.03, falls));
        }
        // (Evenly, and none at the ends.)
        for _ in 0..12 {
            for k in 1..last.max(1) {
                free[k] = 0.25 * free[k - 1] + 0.5 * free[k] + 0.25 * free[(k + 1).min(last)];
            }
        }
        let mut turn = 0.0f32;
        for k in 1..at.len() {
            let wide = 2.0 * section(flow[k]);
            let step = apart(at[k - 1], at[k]) as f32;
            // (Each bend is as long and as wide as it likes, many hardly bend at all: even ones looked like a wave.)
            let bend = (turn / PI).floor();
            let luck = |kind| lot(bend as i64, of, kind);
            turn = (turn + PI * step / (5.5 * wide.max(9.0) * (0.5 + 1.5 * luck(21) * luck(23)))).min((bend + 1.0) * PI + 1e-3);
            let ends = smooth(0.0, 12.0, k.min(last - k) as f32);
            let much = (2.5 * wide).min(170.0) * (0.5 + 1.5 * luck(21) * luck(23)).min(1.3) * (0.08 + 0.92 * luck(22));
            let push = (much * free[k] * ends * (turn + 0.35 * turn.sin()).sin()) as f64;
            at[k] = [0, 1].map(|a| at[k][a] + ways[k][a] * push);
        }
    }

    /// Small turns this way and that, where stones and rock are in the way: none of its bends is gone from the steep places then.
    fn wander(&self, at: &mut [[f64; 2]], flow: &[f32], step: f64, of: i64) {
        let ways = asides(at);
        let last = at.len() - 1;
        for k in 1..last {
            let far = k as f64 * step;
            let wide = 2.0 * section(flow[k]) as f64;
            // (Most of a noise is near its mean: drawn out, or whole stretches had no turn.)
            let turns = smooth(0.2, 0.8, 0.7 * uneven(far / (6.5 * wide + 16.0), of, 31) + 0.3 * uneven(far / (3.0 * wide + 10.0), of, 32)) - 0.5;
            let ends = smooth(0.0, 12.0, k.min(last - k) as f32) as f64;
            // (And longer ones, that the straight run of a valley does not tell.)
            let long = 0.7 * uneven(far / (15.0 * wide + 40.0), of, 33) + 0.3 * uneven(far / (31.0 * wide + 90.0), of, 34) - 0.5;
            let push = ends * ((3.4 * wide).min(60.0) * turns as f64 + (8.0 * wide).min(120.0) * long as f64);
            at[k] = [0, 1].map(|a| at[k][a] + ways[k][a] * push);
        }
        evened(at, 2);
    }

    /// The nearest spot of a line to a place, among those round the spot `near`.
    fn on(&self, line: &Line, at: [f64; 2], near: usize, reach: usize) -> usize {
        let range = near.saturating_sub(reach)..(near + reach).min(line.spots.len());
        range.min_by(|&a, &b| apart(line.spots[a].at, at).total_cmp(&apart(line.spots[b].at, at))).unwrap_or(0)
    }

    /// The nearest water of a lake or the sea.
    fn shore(&self, from: [f64; 2]) -> Option<[f64; 2]> {
        let near = |way: usize, far: f64| {
            let (sin, cos) = (way as f64 * std::f64::consts::TAU / 24.0).sin_cos();
            [from[0] + far * cos, from[1] + far * sin]
        };
        (1..=35).flat_map(|k| (0..24).map(move |way| near(way, k as f64 * 20.0))).find(|p| self.ground.lake(p[0], p[1]).is_some())
    }

    /// A river, laid on the ground. None: nothing is left of it.
    fn line(&self, course: &Course) -> Option<Line> {
        let of = course.cells[0] as i64;
        let (raw, mut flow) = self.raw(course);
        // As far as it is a brook, by the fine ground; then where the erosion has led the river.
        let brook = course.cells.iter().position(|&c| self.land.flow[c] >= LEAST).unwrap_or(course.cells.len());
        let rest = brook * 20;
        let mut at = Vec::new();
        if brook > 0 {
            let goal = raw[rest.min(raw.len() - 1)];
            let way = self.valley_way(&course.cells[..(brook + 1).min(course.cells.len())], goal);
            if way.len() > 2 {
                // (As many places as it had, so that each keeps its flow.)
                let count = rest.min(raw.len());
                let long: f64 = way.windows(2).map(|w| apart(w[0], w[1])).sum();
                let (mut found, _) = spaced(&way, &vec![0.0; way.len()], long / (count - 1).max(1) as f64);
                found.resize(count, goal);
                at = found;
            }
        }
        let laid = at.len();
        if laid < raw.len() {
            at.extend(self.floor(&raw[laid..]));
        }
        let widest = section(flow[flow.len() - 1]) as f64;
        evened(&mut at, 6);
        // Where it ends.
        let last = at.len() - 1;
        let lake = |p: [f64; 2]| self.ground.lake(p[0], p[1]);
        let mut into = None;
        let goal = match course.end {
            // (Those that run in a circle, of which there are a few, have none to end in.)
            End::Joins(k, _) if self.lines.get(k).is_some_and(|l| !l.spots.is_empty()) => {
                let main = &self.lines[k];
                // (The large ones have many spots: every fifth first.)
                let far = |n: &usize| apart(main.spots[*n].at, at[last]);
                let near = (0..main.spots.len()).step_by(5).min_by(|a, b| far(a).total_cmp(&far(b)))?;
                let on = self.on(main, at[last], near, 8);
                let past = (on + (main.spots[on].half as f64 / STEP) as usize + 2).min(main.spots.len() - 1);
                into = Some((k, past));
                Some(main.spots[past].at).filter(|p| apart(*p, at[last]) < 900.0)
            }
            End::Lost => None,
            _ if lake(at[last]).is_some() => None,
            _ => self.shore(at[last]),
        };
        if let Some(goal) = goal {
            // (The last stretch leans over to it.)
            let miss = [0, 1].map(|a| goal[a] - at[last][a]);
            let long = (miss[0].hypot(miss[1]) * 2.5).max(200.0) / 16.0;
            for (k, p) in at[..=last].iter_mut().enumerate() {
                let t = ramp(1.0 - (last - k) as f64 / long);
                *p = [0, 1].map(|a| p[a] + miss[a] * t);
            }
        } else if into.is_some() {
            into = None;
        }
        // (And it goes on out into the lake, as far as there is one, to become it there.)
        if into.is_none() && let (Some(from), Some(mut p)) = (goal.or_else(|| lake(at[last]).map(|_| at[last])), Some(at[last])) {
            let back = at[last.saturating_sub(12)];
            let long = apart(back, from).max(1.0);
            let way = [0, 1].map(|a| (from[a] - back[a]) / long * 16.0);
            let far = 40.0 + 9.0 * widest;
            while apart(p, from) < far {
                p = [0, 1].map(|a| p[a] + way[a]);
                if lake(p).is_none() {
                    break;
                }
                at.push(p);
                flow.push(flow[last]);
            }
        }
        // (One that leaves a lake begins in it.)
        if lake(at[0]).is_none() && (self.land.feeders(course.cells[0]).any(|a| self.land.wet[a]) || self.land.grid.sides(course.cells[0]).any(|(_, a)| self.land.thawed[a]))
            && let Some(p) = self.shore(at[0])
        {
            at.insert(0, p);
            flow.insert(0, flow[0]);
        }
        let step = (1.2 * widest).clamp(6.0, 14.0);
        let (mut at, mut flow) = spaced(&at, &flow, step);
        self.meander(&mut at, &flow, of);
        // As smooth as it is wide: no bend is tighter than the water in it.
        let rounds = (0.6 * (widest / step).powi(2)) as usize + 3;
        evened(&mut at, rounds.min(80));
        self.wander(&mut at, &flow, step, of);
        for _ in 0..rounds.min(80) + 10 {
            for k in 1..flow.len().saturating_sub(1) {
                flow[k] = 0.25 * flow[k - 1] + 0.5 * flow[k] + 0.25 * flow[k + 1];
            }
        }
        let (mut at, mut flow) = spaced(&at, &flow, STEP);
        // No more of it than between its lakes, and up to the middle of the river it joins.
        let mut end_level = None;
        if let Some((k, on)) = into {
            let main = &self.lines[k];
            for n in 0..at.len() {
                let near_by = main.spots.len().min(at.len() - n + 400).min(400);
                if apart(at[n], main.spots[on].at) > 1200.0 {
                    continue;
                }
                let spot = &main.spots[self.on(main, at[n], on, near_by)];
                let own = section(flow[n]);
                let near = apart(at[n], spot.at);
                // (Where their waters come near it turns into it: some ran on side by side, and the bank between them was all teeth.)
                if n > 12 && near < (spot.half + 1.8 * own + 6.0) as f64 {
                    let to = main.spots[(self.on(main, at[n], on, near_by) + (0.7 * near / STEP) as usize).min(main.spots.len() - 1)];
                    let long = apart(at[n], to.at);
                    let back = at[n - 6];
                    let ahead = apart(back, at[n]).max(0.1);
                    let bend = [0, 1].map(|a| at[n][a] + (at[n][a] - back[a]) / ahead * 0.45 * long);
                    let from = at[n];
                    at.truncate(n + 1);
                    flow.truncate(n + 1);
                    let count = (long / STEP).ceil().max(1.0);
                    for q in 1..=count as usize {
                        let t = q as f64 / count;
                        let p = [0, 1].map(|a| (1.0 - t) * (1.0 - t) * from[a] + 2.0 * t * (1.0 - t) * bend[a] + t * t * to.at[a]);
                        if long * (1.0 - t) < 0.35 * to.half as f64 {
                            break;
                        }
                        at.push(p);
                        flow.push(flow[n]);
                    }
                    end_level = Some(to.level);
                    break;
                }
                if near < (spot.half - 0.6 * own).max(0.35 * spot.half) as f64 {
                    at.truncate(n + 1);
                    flow.truncate(n + 1);
                    end_level = Some(spot.level);
                    break;
                }
            }
            end_level = end_level.or(Some(main.spots[on].level));
        }
        let wet: Vec<bool> = at.iter().map(|&p| lake(p).is_some()).collect();
        let more = (30.0 / STEP) as usize + (2.0 * section(flow[0]) as f64 / STEP) as usize;
        let first = wet.iter().position(|w| !w)?.saturating_sub(more);
        let dry = wet.iter().rposition(|w| !w)?;
        let more = (40.0 / STEP) as usize + (7.0 * widest / STEP) as usize;
        let end = (dry + more).min(at.len() - 1);
        let mouth = (dry + 1 < at.len() && wet[dry + 1]).then(|| lake(at[dry + 1])).flatten();
        let outlet = lake(at[first]);
        // A brook that would have to cut through a ridge, which the atlas is too coarse to know of, begins below that. (And one that ends in what is no
        // longer there has no place.)
        if brook > 0 && course.end != End::Lost && goal.is_none() && lake(at[dry]).is_none() && mouth.is_none() {
            return None;
        }
        let (mut first, mut outlet) = (first, outlet);
        for _ in 0..4 {
            let (at, flow) = (&at[first..=end], &flow[first..=end]);
            if at.len() < 12 {
                return None;
            }
            let level = self.levels(at, flow, outlet, mouth.or(end_level));
            let small = drawn(LEAST);
            let through = (0..at.len()).rev().find(|&k| flow[k] < small && self.ground.at(at[k][0], at[k][1]) - level[k] > THROUGH);
            match through.filter(|&k| k + 1 < at.len()) {
                None => return Some(self.run(at, flow, &level, (outlet.is_some(), mouth.map(|_| dry - first)), of)),
                Some(k) => {
                    // (Down to where the ground is low again: the far side of the ridge.)
                    let past = (k..at.len()).find(|&n| self.ground.at(at[n][0], at[n][1]) - level[n] < 4.0).unwrap_or(at.len());
                    (first, outlet) = (first + past.max(k + 1), None);
                    if first + 40 > dry {
                        return None;
                    }
                }
            }
        }
        None
    }

    /// How high its water stands: under all the land beside it, the deeper the larger it is, and never higher than before.
    fn levels(&self, at: &[[f64; 2]], flow: &[f32], outlet: Option<f32>, end: Option<f32>) -> Vec<f32> {
        let ways = asides(at);
        let last = at.len() - 1;
        let want: Vec<f32> = at.iter().zip(flow).zip(&ways).enumerate().map(|(k, ((p, &flow), way))| {
            if let Some(lake) = self.ground.lake(p[0], p[1]) {
                return lake;
            }
            let half = section(flow);
            // (The lowest of the land beside, or it would stand on a dam: further off that may be a little lower.)
            let beside = |off: f64| self.ground.at(p[0] + way[0] * off, p[1] + way[1] * off);
            let near = (half + 4.0) as f64;
            let low = [(near, 0.0), (near + 26.0, 0.5), (near + 70.0, 1.6)].iter().fold(beside(0.0), |low, &(off, more)| low.min(beside(off) + more).min(beside(-off) + more));
            // (It takes a while to cut in where it leaves a lake.)
            let cut = if outlet.is_some() { smooth(0.0, 1500.0, k as f32 * STEP as f32) } else { 1.0 };
            // (Nor may it cut deeper than what it falls until its end, by far.)
            let deep = sunk(half, *p).min(end.map_or(f32::MAX, |end| (0.45 * (low - end)).max(SHORE)));
            low - SHORE - (deep - SHORE).max(0.0) * cut
        }).collect();
        let mut level = falling(&want);
        if let Some(outlet) = outlet {
            level.iter_mut().for_each(|v| *v = v.min(outlet));
        }
        // Evened out, which keeps it falling.
        for _ in 0..10 {
            let was = level.clone();
            for k in 1..level.len() - 1 {
                level[k] = 0.25 * was[k - 1] + 0.5 * was[k] + 0.25 * was[k + 1];
            }
        }
        if let Some(end) = end {
            // The river that it joins has cut deeper: it has followed, but for a high step.
            let over = (level[last] - end).clamp(0.0, 48.0);
            let long = (60.0 * over).min(1500.0);
            if over > 0.1 {
                level.iter_mut().enumerate().for_each(|(k, v)| {
                    let near = 1.0 - ((last - k) as f32 * STEP as f32 / long).min(1.0);
                    *v -= over * near * near;
                });
            }
            level.iter_mut().for_each(|v| *v = v.max(end));
        }
        level
    }

    /// How sharply it bends at each place, -1 to 1: as much as rivers do whose bends are some three times as wide as they.
    fn bends(at: &[[f64; 2]], flow: &[f32]) -> Vec<f32> {
        let last = at.len() - 1;
        let mut bend: Vec<f32> = (0..=last).map(|k| {
            let half = section(flow[k]) as f64;
            let by = ((1.5 * half / STEP) as usize).max(4);
            let (a, b, c) = (at[k.saturating_sub(by)], at[k], at[(k + by).min(last)]);
            let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
            let turn = (u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]);
            (turn / (by as f64 * STEP) * half.max(5.0) * 4.0).clamp(-1.0, 1.0) as f32
        }).collect();
        for _ in 0..6 {
            for k in 1..last.max(1) {
                bend[k] = 0.25 * bend[k - 1] + 0.5 * bend[k] + 0.25 * bend[k + 1];
            }
        }
        bend
    }

    /// Where it parts into threads: on level valley floors that it falls along fast enough to carry gravel, here and there.
    fn braids(&self, at: &[[f64; 2]], flow: &[f32], lean: &[(f32, f32)], of: i64) -> Vec<f32> {
        const EVERY: usize = 12;
        let ways = asides(at);
        let last = at.len() - 1;
        let some: Vec<f32> = (0..=last / EVERY + 1).map(|n| {
            let k = (n * EVERY).min(last);
            let (lean, far) = lean[k];
            let much = smooth(2.5, 8.0, flow[k]) * smooth(0.0015, 0.004, lean) * (1.0 - smooth(0.016, 0.03, lean)) * smooth(0.36, 0.48, 0.75 * uneven(far as f64 / 4200.0, of, 5) + 0.25 * uneven(far as f64 / 1100.0, of, 6));
            if much <= 0.0 {
                return 0.0;
            }
            let own = self.ground.at(at[k][0], at[k][1]);
            let rises = [-130.0, 130.0].map(|off| self.ground.at(at[k][0] + ways[k][0] * off, at[k][1] + ways[k][1] * off) - own);
            much * (1.0 - smooth(9.0, 26.0, rises[0].max(rises[1])))
        }).collect();
        let mut out: Vec<f32> = (0..=last).map(|k| mix(some[k / EVERY], some[k / EVERY + 1], (k % EVERY) as f32 / EVERY as f32)).collect();
        for _ in 0..200 {
            for k in 1..last.max(1) {
                out[k] = 0.25 * out[k - 1] + 0.5 * out[k] + 0.25 * out[k + 1];
            }
        }
        out
    }

    /// The small lake at the foot of a fall `high` m high, that it has dug there: level, and as wide as suits the fall. Where the river goes on behind it.
    fn plunge(&self, foot: usize, high: f32, flow: &[f32], base: &[f32], level: &mut [f32], lake: &mut [f32]) -> usize {
        let last = base.len() - 1;
        let half = section(flow[foot]);
        let wide = (1.5 * half + 1.1 * high.powf(0.55)).min(34.0).min(9.0 * half);
        // (Not so long that it would lie in a pit of its own.)
        let deepest = 1.0 + 0.05 * high.min(100.0);
        let end = (foot + 1..=last).take((2.0 * wide / STEP as f32) as usize + 1).take_while(|&n| base[foot] - base[n] < deepest).last().unwrap_or(foot);
        if end < foot + 2 {
            return foot;
        }
        let stands = base[end].min(level[foot]);
        let long = (end - foot) as f32;
        for n in foot..=end {
            let t = (n - foot) as f32 / long;
            level[n] = level[n].min(stands).max(base[end]);
            // (Round, and widest a little beyond the foot.)
            lake[n] = wide.min(0.8 * long * STEP as f32) * (1.0 - (2.0 * t.powf(0.8) - 1.0).powi(2)).max(0.0).sqrt();
        }
        end
    }

    /// How dry its bed is at each place, from 0 to 1.
    fn dry(&self, at: &[[f64; 2]]) -> Vec<f32> {
        let cells: Vec<usize> = at.iter().map(|p| self.land.cell(p[0], p[1])).collect();
        let land = |c: usize| self.ways.land[c];
        let first = cells.iter().map(|&c| land(c)).find(|&v| v != Thirst::Beside);
        let (mut under, mut out_for) = (if let Some(Thirst::Dries(under)) = first { under } else { 0.0 }, 0.0f32);
        let mut out: Vec<f32> = cells.iter().map(|&c| {
            match land(c) {
                Thirst::Dries(least) => (under, out_for) = (least, 0.0),
                Thirst::Beside => {}
                Thirst::Rains => {
                    out_for += STEP as f32;
                    if out_for >= AGAIN {
                        under = 0.0;
                    }
                }
            }
            (self.land.flow[c] < under) as i32 as f32
        }).collect();
        // (The water does not end at once: over some hundred metres.)
        for wide in [40, 25] {
            let mut sums = vec![0.0f32; out.len() + 1];
            (0..out.len()).for_each(|k| sums[k + 1] = sums[k] + out[k]);
            out = (0..out.len()).map(|k| {
                let (a, b) = (k.saturating_sub(wide), (k + wide + 1).min(out.len()));
                (sums[b] - sums[a]) / (b - a) as f32
            }).collect();
        }
        out
    }

    /// Its water: pools, falls and cascades where it is steep, how wide, how fast and how white it is.
    fn run(&self, at: &[[f64; 2]], flow: &[f32], base: &[f32], (from_lake, mouth): (bool, Option<usize>), of: i64) -> Line {
        let count = at.len();
        let last = count - 1;
        let step = STEP as f32;
        let slope = |k: usize| {
            let (a, b) = (k.saturating_sub(4), (k + 11).min(last));
            (base[a] - base[b]) / ((b - a).max(1) as f32 * step)
        };
        let mut level = base.to_vec();
        let mut falls = vec![0.0f32; count];
        let mut foam = vec![0.0f32; count];
        let mut steep = vec![0.0f32; count];
        let mut pool = vec![0.0f32; count];
        let mut lake = vec![0.0f32; count];
        let mut found = Vec::new();
        let kinds: Vec<[f32; 2]> = at.iter().map(|p| steps_and_blocks(self.land.rock[self.land.cell(p[0], p[1])])).collect();
        let bends = Self::bends(at, flow);
        let mut k = 0;
        while k < last {
            let lean = slope(k);
            let luck = |kind| lot(at[k][0] as i64, at[k][1] as i64, kind);
            let [stepped, _] = kinds[k];
            if lean < 0.018 + 0.04 * luck(3) + 0.08 * (1.0 - stepped) * luck(8) {
                k += 1;
                continue;
            }
            // Down a wall it falls and slides all the way: now sheer, now over a face that leans, and no two stretches alike. (Cut into level steps, it was a staircase.)
            let down = |n: usize| (base[n] - base[(n + 5).min(last)]) / (5.0 * step);
            if down(k) > WALL {
                // (Its foot is where it goes on level: at a shelf half way down it had its lake and its spray, and fell on below them.)
                let still = |n: usize| (n..(n + 14).min(last)).all(|n| down(n) < 0.6 * WALL);
                let mut foot = (k + 1..last).find(|&n| still(n)).unwrap_or(last);
                while foot < last && base[foot] - base[foot + 1] > 0.2 * step {
                    foot += 1;
                }
                let top = level[k].min(base[k]);
                let whole = top - base[foot];
                let mut a = k;
                while a < foot {
                    let lot = |kind| lot(at[a][0] as i64, at[a][1] as i64, kind);
                    let b = (a + 2 + (15.0 * lot(4) * lot(5)) as usize).min(foot);
                    let (from, to) = (if a == k { top } else { base[a] }, base[b]);
                    // (Sheer at first, for so much of it, then aslant.)
                    let sheer = ((b - a) as f32 * mix(0.15, 0.5, lot(6))).ceil();
                    let share = mix(0.35, 0.8, lot(7)).max(sheer / (b - a) as f32);
                    for n in a + 1..=b {
                        let t = (n - a) as f32;
                        let past = ((t - sheer) / ((b - a) as f32 - sheer).max(1.0)).clamp(0.0, 1.0);
                        level[n] = (from - (from - to) * if t <= sheer { share * t / sheer } else { share + (1.0 - share) * past }).min(level[n]);
                        falls[n] = if t <= sheer { 1.0 } else { 0.85 };
                        steep[n] = 1.0;
                        foam[n] = smooth(0.0, 5.0, (n - k) as f32);
                    }
                    a = b;
                }
                if whole > 2.0 {
                    found.push((foot, whole));
                }
                k = self.plunge(foot, whole, flow, base, &mut level, &mut lake);
                continue;
            }
            // A step: down by `high`, then on nearly level until the ground is as low.
            let long = mix(12.0, 60.0, luck(4) * luck(5)) * (1.0 + 0.12 * flow[k].sqrt());
            let high = (lean * long).clamp(0.4, 160.0);
            let next = (k + 1..=last).find(|&n| base[n] <= base[k] - high).unwrap_or(last);
            let (top, low) = (level[k].min(base[k]), base[next]);
            let room = next - k;
            let sheer = luck(6) < 0.15 + 0.6 * stepped || high > 40.0;
            let run = if sheer { 0.05 * high } else { high * mix(0.5, 1.5, luck(7)) };
            let run = ((run / step).round() as usize).clamp(1, (room / 2).max(1));
            // (The steeper all of it is, the more of that goes on down behind the step.)
            let slides = 0.7 * smooth(0.10, 0.45, lean) * mix(0.5, 1.0, luck(9));
            let under = low + (0.008 * room as f32 * step).min(0.15 * (top - low)).max(slides * (top - low));
            let drop = top - under;
            if drop < 0.15 || room < 2 {
                k = next;
                continue;
            }
            let much = smooth(0.3, 4.0, drop);
            let foot = k + run;
            for n in k..=foot {
                let t = (n - k) as f32 / run as f32;
                level[n] = top - drop * t;
                steep[n] = 1.0;
                falls[n] = if n == k { 0.0 } else if sheer { 1.0 } else { 0.35 };
                foam[n] = smooth(0.0, 0.3, t);
            }
            for n in foot..=next {
                let t = (n - foot) as f32 / (next - foot).max(1) as f32;
                level[n] = mix(under, low, t);
                let half = section(flow[n]);
                pool[n] = if sheer { much } else { 0.6 * much } * (-((n - foot) as f32) * step / (5.0 * half)).exp();
            }
            if drop > 2.0 {
                // (Told from the tile's corner once it is written.)
                found.push((foot, drop));
            }
            k = if sheer && drop > 4.0 { self.plunge(foot, drop, flow, base, &mut level, &mut lake).max(next) } else { next };
        }
        let ways: Vec<(f32, f32)> = (0..count).map(|k| (slope(k), k as f32 * step)).collect();
        let braids = self.braids(at, flow, &ways, of);
        // How large the lake is that it comes to: it opens out no wider than suits that.
        let open = mouth.map_or(0.0, |dry| {
            let out = 14.0 * section(flow[dry]) as f64 + 150.0;
            let round = (0..24).map(|k| (k as f64 * std::f64::consts::TAU / 24.0).sin_cos());
            let wet = round.flat_map(|(sin, cos)| [0.5, 1.0].map(|far| [at[dry][0] + far * out * cos, at[dry][1] + far * out * sin])).filter(|p| self.ground.lake(p[0], p[1]).is_some());
            smooth(0.15, 0.45, wet.count() as f32 / 48.0)
        });
        let mut spots: Vec<Spot> = (0..count).map(|k| {
            let braid = braids[k];
            let half = section(flow[k]);
            let (lean, far) = ways[k];
            let [_, blocks] = kinds[k];
            // In the mountains it runs wide and shallow among its stones, and narrower again where it falls.
            let steep_bed = smooth(0.008, 0.045, lean) * (0.45 + 0.55 * blocks) * (1.0 - braid);
            let wide = half as f64;
            let bumps = 1.0 + mix(0.5, 0.9, steep_bed) * (uneven(far as f64 / (24.0 + 9.0 * wide), of, 1) - 0.5) + mix(0.3, 0.6, steep_bed) * (uneven(far as f64 / (12.0 + 3.0 * wide), of, 2) - 0.5);
            let spread = (1.0 + 1.1 * steep_bed / (1.0 + 0.03 * flow[k])) * (1.0 - 0.45 * smooth(0.10, 0.35, lean)) * (1.0 - 0.25 * falls[k]) * (1.0 + 4.2 * braid / (1.0 + 0.02 * flow[k]));
            // (Where it begins, a trickle.)
            let begins = if from_lake { 1.0 } else { 0.08 + 0.92 * smooth(0.0, 160.0, far).sqrt() };
            // Where it comes to a lake or the sea it opens out, and becomes that.
            let past = mouth.map_or(f32::MIN, |dry| (k as f32 - dry as f32) * step);
            let opens = 1.0 + 1.5 * open * smooth(-22.0 * half, 2.0 * half, past);
            Spot {
                at: at[k],
                level: level[k],
                half: (half * bumps * begins * opens * spread * (1.0 + 0.45 * pool[k])).max(0.25),
                rocky: (smooth(0.007, 0.05, lean) * (0.35 + 0.65 * blocks) * (1.0 - 0.7 * braid))
                    .max(pool[k]).max(steep[k]).min(1.0) * (1.0 - 0.65 * smooth(0.0, 6.0, lake[k])),
                falls: falls[k],
                sea: smooth(-9.0 * half, 2.5 * half, past),
                bend: bends[k],
                braid,
                ..Spot::default()
            }
        }).collect();
        for (spot, wide) in spots.iter_mut().zip(&lake) {
            spot.half = spot.half.max(*wide);
        }
        // (No spot is much wider than the next.)
        for k in 1..count {
            spots[k].half = spots[k].half.min(spots[k - 1].half + WIDENS * step);
        }
        for k in (0..last).rev() {
            spots[k].half = spots[k].half.min(spots[k + 1].half + WIDENS * step);
        }
        for _ in 0..3 {
            for k in 1..last {
                spots[k].half = 0.25 * spots[k - 1].half + 0.5 * spots[k].half + 0.25 * spots[k + 1].half;
            }
        }
        // (Out in a lake it lies just over the lake's water, then sinks into it.)
        if let Some(dry) = mouth {
            for (k, spot) in spots[dry..count].iter_mut().enumerate() {
                let t = k as f32 / (last - dry).max(1) as f32;
                spot.level += mix(0.03, -0.12, smooth(0.1, 0.5, t));
            }
        }
        // Rapids and calmer reaches, one after the other.
        let rapid: Vec<f32> = (0..count).map(|k| {
            let (lean, far) = ways[k];
            let long = 14.0 + 7.0 * section(flow[k]) as f64;
            smooth(0.004, 0.045, lean) * (0.25 + 0.75 * smooth(0.3, 0.6, uneven(far as f64 / long, of, 3) + 0.5 * smooth(0.03, 0.09, lean))) * (1.0 - 0.7 * braids[k])
        }).collect();
        timed(&mut spots, &falls, &foam, &rapid, &lake);
        let dry = self.dry(at);
        for (spot, &dry) in spots.iter_mut().zip(&dry) {
            // (Such a bed is wide, and full of sand.)
            (spot.dry, spot.half) = (dry, spot.half * (1.0 + 0.35 * dry));
            spot.rocky *= 1.0 - 0.6 * dry * (1.0 - spot.falls);
            spot.sea *= 1.0 - smooth(0.0, 0.05, dry);
        }
        let falls = found.into_iter().filter(|&(k, _)| dry[k] < 0.5).map(|(k, height)| {
            let at = spots[k].at;
            Fall { at: at.map(|v| v as f32), level: spots[k].level, height, half: spots[k].half, flow: flow[k] }
        }).collect();
        Line { spots, falls }
    }
}

/// How fast the water goes, how white it is, and how long it takes.
fn timed(spots: &mut [Spot], falls: &[f32], white: &[f32], rapid: &[f32], lake: &[f32]) {
    let (mut speed, mut foam) = (0.0f32, 0.0f32);
    let last = spots.len() - 1;
    for k in 0..spots.len() {
        let (before, own) = (spots[k.saturating_sub(1)], spots[k]);
        let ahead = spots[(k + 2).min(last)];
        let long = apart(before.at, own.at).max(0.05) as f32;
        let lean = ((before.level - ahead.level) / (3.0 * STEP as f32)).clamp(0.0006, 0.3);
        if falls[k] > 0.0 {
            let drop = (before.level - own.level).max(0.0);
            speed = (speed * speed + 2.0 * GRAVITY * drop * falls[k].max(0.3)).sqrt().min(22.0);
            foam = foam.max(white[k]);
        } else {
            let own_speed = ((0.6 * deep(own.half)).powf(0.667) * lean.sqrt() / 0.05).clamp(0.25, 4.5);
            // (A pool takes all of it in some metres.)
            let still = lake[k] > 0.0;
            speed += (own_speed - speed) * if k == 0 { 1.0 } else { (long / if still { 9.0 } else { 3.0 + 2.0 * own.half }).min(1.0) };
            foam = (foam * if still { (-long / (0.35 * own.half + 3.0)).exp() } else { (-long / speed / 3.5).exp() }).max(0.8 * rapid[k]).max(0.85 * smooth(0.02, 0.09, lean));
        }
        let long = long.hypot(before.level - own.level);
        spots[k].speed = speed;
        spots[k].foam = foam.clamp(0.0, 1.0);
        spots[k].time = if k == 0 { 0.0 } else { before.time + long / (0.5 * (before.speed + speed)) };
    }
}

impl Streams {
    /// All rivers of the world, on its finished ground.
    pub fn new(land: &Land, ground: &impl Ground, ice: &[f32], lives: &[u8]) -> Streams {
        let mut lines: Vec<Line> = Vec::new();
        let ways = Ways::new(land, ice, lives);
        for rank in courses(land, &ways) {
            let tracer = Tracer { land, ways: &ways, ground, lines: &lines };
            let more: Vec<Line> = rank.par_iter().map(|course| tracer.line(course).unwrap_or(Line { spots: Vec::new(), falls: Vec::new() })).collect();
            lines.extend(more);
        }
        Streams { lines }
    }

    /// How many there are, and how long all are (km).
    pub fn told(&self) -> (usize, f64) {
        let there = || self.lines.iter().filter(|l| !l.spots.is_empty());
        (there().count(), there().map(|l| l.spots.len() as f64 * STEP / 1000.0).sum())
    }

    /// How long all that have no water are (km).
    pub fn dry(&self) -> f64 {
        self.lines.iter().flat_map(|l| &l.spots).filter(|s| s.dry > 0.5).count() as f64 * STEP / 1000.0
    }

    /// How much is cut from the ground under the middle of the water, and filled up under it: `[mean, 99%, most]` of either (m).
    pub fn fit(&self, ground: &impl Ground) -> [[f32; 3]; 2] {
        let mut off: Vec<f32> = self.lines.par_iter().flat_map_iter(|line| line.spots.iter().step_by(25).filter_map(|s| {
            let [x, y] = s.at;
            ground.lake(x, y).is_none().then(|| ground.at(x, y) - s.level)
        })).collect();
        off.sort_unstable_by(f32::total_cmp);
        [1.0, -1.0].map(|way| {
            let mut v: Vec<f32> = off.iter().map(|v| (v * way).max(0.0)).collect();
            v.sort_unstable_by(f32::total_cmp);
            let mean = v.iter().sum::<f32>() / v.len().max(1) as f32;
            [mean, v[(v.len() - 1) * 99 / 100], v[v.len() - 1]]
        })
    }

    /// The pieces of all lines by the square of `wide` metres that they come near to (`reach` past the water).
    pub fn squares(&self, wide: f64, reach: impl Fn(f32) -> f64) -> Squares {
        const LONG: usize = 32;
        let mut map: HashMap<[u32; 2], Vec<Piece>> = HashMap::new();
        for (n, line) in self.lines.iter().enumerate() {
            for from in (0..line.spots.len().saturating_sub(1)).step_by(LONG) {
                let to = (from + LONG).min(line.spots.len() - 1);
                let [lo, hi] = self.span((n as u32, from as u32, to as u32), &reach);
                let square = |v: f64| (v / wide).floor().max(0.0) as u32;
                for j in square(lo[1])..=square(hi[1]) {
                    for i in square(lo[0])..=square(hi[0]) {
                        map.entry([i, j]).or_default().push((n as u32, from as u32, to as u32));
                    }
                }
            }
        }
        Squares { wide, map }
    }

    /// The box round a piece.
    fn span(&self, (n, from, to): Piece, reach: &impl Fn(f32) -> f64) -> [[f64; 2]; 2] {
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for spot in &self.lines[n as usize].spots[from as usize..=to as usize] {
            let out = spot.half as f64 + reach(spot.half);
            for (a, v) in spot.at.into_iter().enumerate() {
                lo[a] = lo[a].min(v - out);
                hi[a] = hi[a].max(v + out);
            }
        }
        [lo, hi]
    }

    fn piece(&self, (n, from, to): Piece) -> &[Spot] {
        &self.lines[n as usize].spots[from as usize..=to as usize]
    }

    /// Carve `n` by `n` cells of ground to the rivers, from the cell `first` on. Each has cut its valley: a level floor beside the
    /// water, wider here and narrower there, then slopes up to the land around. `held` cells stay as they are.
    pub fn carve(&self, squares: &Squares, first: [usize; 2], n: usize, h: f64, z: &mut [f32], held: impl Fn(usize) -> bool + Sync) {
        let blocks = n / SIDE;
        assert_eq!(squares.wide, SIDE as f64 * h);
        // For each cell the highest that it may be, and the lowest beside the nearest river.
        type Limits = (f32, f32);
        let done: Vec<(usize, Vec<Limits>)> = (0..blocks * blocks).into_par_iter().filter_map(|b| {
            let at = [first[0] / SIDE + b % blocks, first[1] / SIDE + b / blocks];
            let pieces = squares.map.get(&at.map(|v| v as u32))?;
            let corner = at.map(|v| v as f64 * squares.wide);
            let mut limits = vec![(f32::MAX, f32::MIN); SIDE * SIDE];
            let mut nearest_off = vec![f32::MAX; SIDE * SIDE];
            // (River by river: where two valleys meet, the ground is as low as either makes it.)
            for of_one in pieces.chunk_by(|a, b| a.0 == b.0) {
                let near = nearest(of_one.iter().map(|&p| self.piece(p)), corner, SIDE, h, valley);
                for (k, near) in near.iter().enumerate().filter(|(_, c)| c.is_there()) {
                    let place = [corner[0] + (k % SIDE) as f64 * h, corner[1] + (k / SIDE) as f64 * h];
                    let (high, low) = profile(near, place);
                    limits[k].0 = limits[k].0.min(high);
                    if near.off() < nearest_off[k] {
                        nearest_off[k] = near.off();
                        limits[k].1 = low;
                    }
                }
            }
            Some((b, limits))
        }).collect();
        for (b, limits) in done {
            for (k, (high, low)) in limits.into_iter().enumerate() {
                let c = (b / blocks * SIDE + k / SIDE) * n + b % blocks * SIDE + k % SIDE;
                if high < f32::MAX && !held(c) {
                    z[c] = z[c].max(low).min(high);
                }
            }
        }
    }


    /// Write the water, close and far, and the falls.
    pub fn write(&self, store: &Store) -> Result<(), Box<dyn std::error::Error>> {
        for (kept, (level, finest)) in KEPT.into_iter().zip([(CLOSE, true), (WIDEST, false)]) {
            // (All that the cells of the tile are near to.)
            let squares = self.squares(SIDE as f64 * side(kept), |_| reach(level) + 2.0 * STEP);
            let mut all: Vec<_> = squares.map.into_iter().collect();
            all.sort_unstable_by_key(|v| (v.0[1], v.0[0]));
            // (Some at a time: each tile has its own copy of the spots, and those of all tiles at once are three gigabytes.)
            for all in all.chunks(BATCH) {
                let tiles: Vec<([u32; 2], Vec<Vec<Spot>>)> = all.par_iter().map(|(at, pieces)| {
                    let mut pieces = pieces.clone();
                    // (Those that go on one from the other are one.)
                    pieces.sort_unstable();
                    let mut whole: Vec<Piece> = Vec::new();
                    for (n, from, to) in pieces {
                        match whole.last_mut() {
                            Some(last) if last.0 == n && last.2 == from => last.2 = to,
                            _ => whole.push((n, from, to)),
                        }
                    }
                    let lines = whole.into_iter().map(|piece| {
                        let spots = self.piece(piece);
                        if finest {
                            return spots.to_vec();
                        }
                        let last = spots.len() - 1;
                        (0..last).step_by(FAR).chain([last]).map(|k| spots[k]).collect()
                    });
                    (*at, lines.collect())
                }).collect();
                for ([x, y], lines) in tiles {
                    store.add_streams((kept, x as usize, y as usize), &lines)?;
                }
            }
        }
        let wide = SIDE as f64 * side(FALLS);
        let mut falls: HashMap<[usize; 2], Vec<Fall>> = HashMap::new();
        for fall in self.lines.iter().flat_map(|l| &l.falls) {
            let tile = fall.at.map(|v| (v as f64 / wide) as usize);
            let at = [0, 1].map(|a| (fall.at[a] as f64 - tile[a] as f64 * wide) as f32);
            falls.entry(tile).or_default().push(Fall { at, ..*fall });
        }
        for ([x, y], falls) in falls {
            store.add_falls((x, y), &falls)?;
        }
        Ok(())
    }
}

/// The highest and the lowest that the ground may be at a cell of 41 m near a river.
fn profile(near: &Cell, place: [f64; 2]) -> (f32, f32) {
    let (off, half) = (near.off(), near.half);
    let edge = near.level + shore(half);
    if off < 0.0 {
        // (A cell under wide water is its bed.)
        let into = (1.0 + off / half).clamp(0.0, 1.0);
        return (edge - (shore(half) + deep(half)) * (1.0 - into * into), f32::MIN);
    }
    let calm = 1.0 - near.rocky;
    // (Two noises over the map, so that both sides differ and the slopes have spurs and bays.)
    let over = |wide: f64, kind| over_map(place, wide, kind);
    let uneven = 0.65 * over(220.0, 51) + 0.35 * over(90.0, 52);
    // It cuts into the outside of its bends, and leaves level ground inside.
    let inside = near.bend * near.aside.signum();
    let floor = calm * (5.0 + 2.4 * half) * (0.15 + 1.6 * uneven) * (1.0 + 0.75 * inside).max(0.2);
    let out = (off - floor).max(0.0);
    let leans = mix(mix(0.12, 0.60, over(230.0, 53)) * (1.0 - 0.6 * inside), 0.6, near.rocky);
    let high = edge + 0.012 * off.min(floor) + leans * (out - 3.0).max(0.0) + 0.0011 * out * out;
    // Land lower than the water rises to it from far, and is no dam.
    let reach = valley(half) as f32;
    let low = near.level + 0.7 * shore(half) - 0.015 * (off - 25.0).max(0.0);
    // (It lets go toward the end of its reach.)
    let gone = smooth(0.6, 1.0, off / reach);
    (high + 200.0 * gone * gone, low - 200.0 * gone * gone)
}

/// A smooth noise over the map, 0 to 1, whose bumps are `wide` m wide.
fn over_map([x, y]: [f64; 2], wide: f64, kind: u64) -> f32 {
    let (i, t) = ((y / wide).floor(), (y / wide).fract() as f32);
    mix(uneven(x / wide, i as i64, kind), uneven(x / wide, i as i64 + 1, kind), t * t * (3.0 - 2.0 * t))
}

/// See `Streams::squares`.
pub struct Squares {
    wide: f64,
    map: HashMap<[u32; 2], Vec<Piece>>,
}

impl Squares {
    /// Those that `Streams::carve` needs, for cells `h` wide.
    pub fn to_carve(streams: &Streams, h: f64) -> Squares {
        streams.squares(SIDE as f64 * h, valley)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A valley that falls to the west like the river of `local::tests::land`, its floor 30 m south of the curve, with bumps in it. The sea stands in the west.
    struct Valley(f64);

    impl Ground for Valley {
        fn at(&self, x: f64, y: f64) -> f32 {
            let bumps = 1.5 * (x / 90.0).sin() * (y / 70.0).cos();
            (0.004 * (x - 7000.0) + 0.08 * (y - self.0 + 30.0).abs() + bumps) as f32
        }

        fn lake(&self, x: f64, y: f64) -> Option<f32> {
            (self.at(x, y) < 0.0 && x < 9000.0).then_some(0.0)
        }
    }

    fn made() -> (Streams, Valley) {
        let land = crate::local::tests::land(128, 128);
        let valley = Valley(64.5 * land.grid.h);
        let ice = vec![0.0; 128 * 128];
        (Streams::new(&land, &valley, &ice, &vec![biomes::TEMPERATE_FOREST; 128 * 128]), valley)
    }

    #[test]
    fn water_only_goes_down_and_lies_on_the_floor() {
        let (streams, valley) = made();
        let line = streams.lines.iter().max_by_key(|l| l.spots.len()).unwrap();
        assert!(line.spots.len() as f64 * STEP > 10_000.0);
        assert!(line.spots.windows(2).all(|p| p[1].level <= p[0].level + 0.04 && p[1].time > p[0].time));
        // (Its steps are no wider than they should, so no bend is a loop.)
        assert!(line.spots.windows(2).all(|p| (0.3 * STEP..1.6 * STEP).contains(&apart(p[0].at, p[1].at))));
        let [cut, fill] = streams.fit(&valley);
        // (It has cut its valley as deep as rivers of its width do there, and is nowhere on a dam.)
        let asked = line.spots.iter().map(|s| sunk(s.half, s.at)).sum::<f32>() / line.spots.len() as f32;
        assert!((0.5 * asked..1.4 * asked).contains(&cut[0]) && fill[0] < 0.6, "cut {cut:?} for {asked}, filled {fill:?}");
    }

    #[test]
    fn brooks_run_down_to_water_and_never_in_circles() {
        let land = crate::local::tests::land(128, 128);
        let ways = Ways::new(&land, &vec![0.0; 128 * 128], &vec![biomes::TEMPERATE_FOREST; 128 * 128]);
        let brooks: Vec<usize> = (0..land.wet.len()).filter(|&c| ways.river[c] && land.flow[c] < LEAST).collect();
        assert!(brooks.len() > 100, "{} cells of brooks", brooks.len());
        for &c in &brooks {
            let mut at = c;
            let mut steps = 0;
            while !land.wet[at] && land.flow[at] < LEAST {
                at = ways.next(at).expect("a brook goes on");
                assert!(ways.river[at] || land.wet[at], "a brook ends on dry land");
                steps += 1;
                assert!(steps < land.wet.len(), "a brook runs in a circle");
            }
        }
        // Under ice none begins.
        let ways = Ways::new(&land, &vec![50.0; 128 * 128], &vec![biomes::TEMPERATE_FOREST; 128 * 128]);
        assert!((0..land.wet.len()).all(|c| !ways.river[c]));
    }

    #[test]
    fn small_rivers_have_no_water_in_deserts() {
        let land = crate::local::tests::land(128, 128);
        let valley = Valley(64.5 * land.grid.h);
        let of = |lives: u8| Streams::new(&land, &valley, &vec![0.0; 128 * 128], &vec![lives; 128 * 128]);
        assert_eq!(of(biomes::STEPPE).dry(), 0.0);
        let desert = of(biomes::HOT_DESERT);
        assert!(desert.dry() > 1.0);
        for spot in desert.lines.iter().flat_map(|l| &l.spots) {
            let flow = land.flow[land.cell(spot.at[0], spot.at[1])];
            assert!(spot.dry < 1.0 || flow < 4.0 * LASTS, "a river of {flow} m3/s is dry");
        }
    }

    #[test]
    fn it_falls_as_near_as_can_be() {
        let level = falling(&[9.0, 8.0, 8.5, 3.0, 6.0, 5.0, 1.0]);
        assert!(level.windows(2).all(|p| p[1] <= p[0]));
        // (Rather cut a bump than fill what lies before it.)
        assert!(level[3] < 4.0 && level[0] == 9.0 && level[6] == 1.0, "{level:?}");
    }

    #[test]
    fn the_ground_is_carved_to_the_water() {
        let (streams, valley) = made();
        let (h, n) = (40.96, 512);
        let first = [512, 256];
        let place = |c: usize| [(first[0] + c % n) as f64 * h + h / 2.0, (first[1] + c / n) as f64 * h + h / 2.0];
        let mut z: Vec<f32> = (0..n * n).map(|c| { let [x, y] = place(c); valley.at(x, y) }).collect();
        let was = z.clone();
        streams.carve(&Squares::to_carve(&streams, h), first, n, h, &mut z, |_| false);
        assert!(z.iter().zip(&was).any(|(a, b)| a != b));
        // Far from it nothing changes.
        assert!(z.iter().zip(&was).take(n * 20).all(|(a, b)| a == b));
    }
}
