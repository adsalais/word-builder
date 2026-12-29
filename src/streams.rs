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

use crate::courses::Curve;
use crate::grid::ramp;
use crate::local::Land;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f32::consts::PI;
use world_store::streams::{CLOSE, Cell, FALLS, FAR, Fall, KEPT, STEP, Spot, WIDEST, deep, nearest, reach};
use world_store::tiles::{SIDE, Store, side};

/// Least flow of a river that has water of its own in the game (m3/s): under it a brook is under 5 m wide.
pub const LEAST: f32 = 0.2;
/// How far a line may leave the curve that the erosion went by (m), and the steps in which it looks.
const ASIDE: usize = 14;
const LOOK: f64 = 8.0;
/// How far from the water the ground of 41 m is carved to it (m).
const CARVED: f64 = 75.0;
/// How high the ground beside stands over the water (m).
const SHORE: f32 = 0.5;
const GRAVITY: f32 = 9.8;

/// What the rivers have to know of the finished ground, in metres.
pub trait Ground: Sync {
    /// How high it is.
    fn at(&self, x: f64, y: f64) -> f32;
    /// How high the lake or the sea stands there, if it covers the ground.
    fn lake(&self, x: f64, y: f64) -> Option<f32>;
}

/// Half the width and the depth of a river (m) by its flow (m3/s). Natural rivers are about
/// 7 times the root of their flow wide.
pub fn section(flow: f32) -> (f32, f32) {
    let half = 0.5 * (1.8 + 7.0 * flow.sqrt());
    (half, deep(half))
}

/// How a river ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Lake,
    /// In another one, at a cell of the atlas.
    Joins(usize, usize),
    Lost,
}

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

/// The rivers of the atlas, the ones that others end in before those. `ice` is its depth on each cell.
fn courses(land: &Land, ice: &[f32]) -> Vec<Vec<Course>> {
    let cells = land.wet.len();
    let river = |c: usize| !land.wet[c] && land.flow[c] >= LEAST && ice[c] <= 0.0;
    let main = |b: usize| land.feeders(b).filter(|&a| river(a)).max_by(|a, b| land.flow[*a].total_cmp(&land.flow[*b]).then(b.cmp(a)));
    let heads: Vec<usize> = (0..cells).into_par_iter().filter(|&c| river(c) && main(c).is_none()).collect();
    let all: Vec<(Vec<usize>, Option<usize>, End)> = heads.into_par_iter().map(|head| {
        let mut way = vec![head];
        loop {
            let here = way[way.len() - 1];
            match land.next(here) {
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

/// The highest that never rises on the way and is as near to `want` as can be: to cut costs one, to fill four times as much.
fn falling(want: &[f32]) -> Vec<f32> {
    let mut out: Vec<f32> = want.to_vec();
    for _ in 0..4 {
        let mut blocks: Vec<(f64, f64, usize)> = Vec::new();
        for (&v, &now) in want.iter().zip(&out) {
            let weight = if now > v { 4.0 } else { 1.0 };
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
            let curve: Curve = self.land.curve(a, b, self.land.next(b).unwrap_or(b));
            for n in 0..20 {
                let (x, y) = self.land.along(&curve, n as f64 / 20.0);
                at.push([x, y]);
                flow.push(curve.flow);
            }
            if k + 1 == cells.len() {
                let (x, y) = self.land.along(&curve, 1.0);
                at.push([x, y]);
                flow.push(curve.flow);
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
        for k in 0..at.len() {
            let high: [f32; WAYS] = std::array::from_fn(|o| {
                let [x, y] = place(k, o);
                self.ground.at(x, y)
            });
            let low = high.iter().copied().fold(f32::MAX, f32::min);
            let was = cost;
            for o in 0..WAYS {
                let (mut best, mut way) = (f32::MAX, o);
                for p in o.saturating_sub(2)..=(o + 2).min(WAYS - 1) {
                    let v = was[p] + 0.35 * (p as f32 - o as f32).powi(2);
                    if v < best {
                        (best, way) = (v, p);
                    }
                }
                from[k][o] = way as u8;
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
            *free = (1.0 - smooth(1.0, 4.0, high - low)) * (1.0 - smooth(0.004, 0.02, falls));
        }
        // (Evenly, and none at the ends.)
        for _ in 0..12 {
            for k in 1..last.max(1) {
                free[k] = 0.25 * free[k - 1] + 0.5 * free[k] + 0.25 * free[(k + 1).min(last)];
            }
        }
        let mut turn = 0.0f32;
        for k in 1..at.len() {
            let wide = 2.0 * section(flow[k]).0;
            let step = apart(at[k - 1], at[k]) as f32;
            // (Each bend is as long and as wide as it likes, many hardly bend at all: even ones looked like a wave.)
            let bend = (turn / PI).floor();
            let luck = |kind| lot(bend as i64, of, kind);
            turn = (turn + PI * step / (5.5 * wide.max(9.0) * (0.5 + 1.5 * luck(21) * luck(23)))).min((bend + 1.0) * PI + 1e-3);
            let ends = smooth(0.0, 12.0, k.min(last - k) as f32);
            let much = (2.3 * wide).min(95.0) * (0.5 + 1.5 * luck(21) * luck(23)).min(1.3) * (0.08 + 0.92 * luck(22));
            let push = (much * free[k] * ends * (turn + 0.35 * turn.sin()).sin()) as f64;
            at[k] = [0, 1].map(|a| at[k][a] + ways[k][a] * push);
        }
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
        let mut at = self.floor(&raw);
        let widest = section(flow[flow.len() - 1]).0 as f64;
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
            for k in 0..=last {
                let t = ramp(1.0 - (last - k) as f64 / long);
                at[k] = [0, 1].map(|a| at[k][a] + miss[a] * t);
            }
        } else if into.is_some() {
            into = None;
        }
        // (One that leaves a lake begins in it.)
        if lake(at[0]).is_none() && self.land.feeders(course.cells[0]).any(|a| self.land.wet[a])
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
                let near = main.spots.len().min(at.len() - n + 400);
                if apart(at[n], main.spots[on].at) > 1200.0 {
                    continue;
                }
                let spot = &main.spots[self.on(main, at[n], on, near.min(400))];
                let own = section(flow[n]).0;
                if apart(at[n], spot.at) < (spot.half - 0.6 * own).max(0.35 * spot.half) as f64 {
                    at.truncate(n + 1);
                    flow.truncate(n + 1);
                    end_level = Some(spot.level);
                    break;
                }
            }
            end_level = end_level.or(Some(main.spots[on].level));
        }
        let wet: Vec<bool> = at.iter().map(|&p| lake(p).is_some()).collect();
        let more = (30.0 / STEP) as usize + (2.0 * section(flow[0]).0 as f64 / STEP) as usize;
        let first = wet.iter().position(|w| !w)?.saturating_sub(more);
        let dry = wet.iter().rposition(|w| !w)?;
        let more = (40.0 / STEP) as usize + (7.0 * widest / STEP) as usize;
        let end = (dry + more).min(at.len() - 1);
        let mouth = (dry + 1 < at.len() && wet[dry + 1]).then(|| lake(at[dry + 1])).flatten();
        let outlet = lake(at[first]);
        let (at, flow) = (&at[first..=end], &flow[first..=end]);
        if at.len() < 12 {
            return None;
        }
        let level = self.levels(at, flow, outlet, mouth.or(end_level));
        Some(self.run(at, flow, &level, (outlet.is_some(), mouth.map(|_| dry - first)), of))
    }

    /// How high its water stands: a little under the ground, and never higher than before.
    fn levels(&self, at: &[[f64; 2]], flow: &[f32], outlet: Option<f32>, end: Option<f32>) -> Vec<f32> {
        let ways = asides(at);
        let want: Vec<f32> = at.iter().zip(flow).zip(&ways).map(|((p, &flow), way)| {
            if let Some(lake) = self.ground.lake(p[0], p[1]) {
                return lake;
            }
            // (The lower of its banks tells how high it can stand.)
            let off = (section(flow).0 + 4.0) as f64;
            let [a, b, c] = [-off, 0.0, off].map(|off| self.ground.at(p[0] + way[0] * off, p[1] + way[1] * off));
            0.5 * (b + a.min(c).min(b)) - SHORE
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
            level.iter_mut().for_each(|v| *v = v.max(end));
        }
        level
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
        let mut found = Vec::new();
        let mut k = 0;
        while k < last {
            let lean = slope(k);
            let luck = |kind| lot(at[k][0] as i64, at[k][1] as i64, kind);
            if lean < 0.035 + 0.04 * luck(3) {
                k += 1;
                continue;
            }
            // A step: down by `high`, then on nearly level until the ground is as low.
            let long = mix(14.0, 60.0, luck(4) * luck(5)) * (1.0 + 0.12 * flow[k].sqrt());
            let high = (lean * long).clamp(0.6, 160.0);
            let next = (k + 1..=last).find(|&n| base[n] <= base[k] - high).unwrap_or(last);
            let (top, low) = (level[k].min(base[k]), base[next]);
            let room = next - k;
            let sheer = luck(6) < 0.5 || high > 40.0;
            let run = if sheer { 0.05 * high } else { high * mix(0.5, 1.5, luck(7)) };
            let run = ((run / step).round() as usize).clamp(1, (room / 2).max(1));
            let under = low + (0.008 * room as f32 * step).min(0.15 * (top - low));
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
                let half = section(flow[n]).0;
                pool[n] = if sheer { much } else { 0.6 * much } * (-((n - foot) as f32) * step / (5.0 * half)).exp();
            }
            if drop > 2.0 {
                // (Told from the tile's corner once it is written.)
                found.push((foot, drop));
            }
            k = next;
        }
        let ways: Vec<(f32, f32)> = (0..count).map(|k| (slope(k), k as f32 * step)).collect();
        let mut spots: Vec<Spot> = (0..count).map(|k| {
            let (half, _) = section(flow[k]);
            let (lean, far) = ways[k];
            let much = smooth(0.03, 0.25, lean);
            let wide = half as f64;
            let bumps = 1.0 + 0.45 * (uneven(far as f64 / (24.0 + 9.0 * wide), of, 1) - 0.5) + 0.3 * (uneven(far as f64 / (12.0 + 3.0 * wide), of, 2) - 0.5);
            // (Where it begins, a trickle; where it runs out into a lake, wider.)
            let begins = if from_lake { 1.0 } else { 0.08 + 0.92 * smooth(0.0, 160.0, far).sqrt() };
            // (There its bed becomes narrower and shallower under the lake, or it ended in a round hole.)
            let out = mouth.map_or(0.0, |dry| k.saturating_sub(dry) as f32 / (last - dry).max(1) as f32);
            let ends = mouth.map_or(1.0, |dry| 1.0 + 0.8 * smooth(-7.0 * half, 2.0 * half, (k as f32 - dry as f32) * step)) * (1.0 - 0.95 * smooth(0.15, 1.0, out));
            Spot {
                at: at[k],
                level: level[k],
                half: (half * bumps * begins * ends * (1.0 - 0.3 * much) * (1.0 + 0.45 * pool[k])).max(0.25),
                rocky: smooth(0.02, 0.10, lean).max(pool[k]).max(steep[k]).min(1.0),
                falls: falls[k],
                ..Spot::default()
            }
        }).collect();
        // (No spot is much wider than the next.)
        for _ in 0..3 {
            for k in 1..last {
                spots[k].half = 0.25 * spots[k - 1].half + 0.5 * spots[k].half + 0.25 * spots[k + 1].half;
            }
        }
        // (Out in a lake it lies just over the lake's water, then sinks into it.)
        if let Some(dry) = mouth {
            for k in dry..count {
                let t = (k - dry) as f32 / (last - dry).max(1) as f32;
                spots[k].level += mix(0.03, -0.12, smooth(0.1, 0.5, t));
            }
        }
        timed(&mut spots, &falls, &foam);
        let falls = found.into_iter().map(|(k, height)| {
            let at = spots[k].at;
            Fall { at: at.map(|v| v as f32), level: spots[k].level, height, half: spots[k].half, flow: flow[k] }
        }).collect();
        Line { spots, falls }
    }
}

/// How fast the water goes, how white it is, and how long it takes.
fn timed(spots: &mut [Spot], falls: &[f32], white: &[f32]) {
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
            speed += (own_speed - speed) * if k == 0 { 1.0 } else { (long / (3.0 + 2.0 * own.half)).min(1.0) };
            foam = (foam * (-long / speed / 3.5).exp()).max(0.85 * smooth(0.012, 0.09, lean));
        }
        let long = long.hypot(before.level - own.level);
        spots[k].speed = speed;
        spots[k].foam = foam.clamp(0.0, 1.0);
        spots[k].time = if k == 0 { 0.0 } else { before.time + long / (0.5 * (before.speed + speed)) };
    }
}

impl Streams {
    /// All rivers of the world, on its finished ground.
    pub fn new(land: &Land, ground: &impl Ground, ice: &[f32]) -> Streams {
        let mut lines: Vec<Line> = Vec::new();
        for rank in courses(land, ice) {
            let tracer = Tracer { land, ground, lines: &lines };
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
    pub fn squares(&self, wide: f64, reach: f64) -> Squares {
        const LONG: usize = 32;
        let mut map: HashMap<[u32; 2], Vec<Piece>> = HashMap::new();
        for (n, line) in self.lines.iter().enumerate() {
            for from in (0..line.spots.len().saturating_sub(1)).step_by(LONG) {
                let to = (from + LONG).min(line.spots.len() - 1);
                let [lo, hi] = self.span((n as u32, from as u32, to as u32), reach);
                let square = |v: f64| (v / wide).floor().max(0.0) as u32;
                for j in square(lo[1])..=square(hi[1]) {
                    for i in square(lo[0])..=square(hi[0]) {
                        map.entry([i, j]).or_default().push((n as u32, from as u32, to as u32));
                    }
                }
            }
        }
        Squares { wide, reach, map }
    }

    /// The box round a piece.
    fn span(&self, (n, from, to): Piece, reach: f64) -> [[f64; 2]; 2] {
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for spot in &self.lines[n as usize].spots[from as usize..=to as usize] {
            let out = spot.half as f64 + reach;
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

    /// Carve `n` by `n` cells of ground to the rivers, from the cell `first` on: no higher beside the water than its
    /// valley allows, and no lower than its banks. `held` cells stay as they are.
    pub fn carve(&self, squares: &Squares, first: [usize; 2], n: usize, h: f64, z: &mut [f32], held: impl Fn(usize) -> bool + Sync) {
        let blocks = n / SIDE;
        assert_eq!((squares.reach, squares.wide), (CARVED, SIDE as f64 * h));
        let done: Vec<(usize, Vec<Cell>)> = (0..blocks * blocks).into_par_iter().filter_map(|b| {
            let at = [first[0] / SIDE + b % blocks, first[1] / SIDE + b / blocks];
            let pieces = squares.map.get(&at.map(|v| v as u32))?;
            Some((b, nearest(pieces.iter().map(|&p| self.piece(p)), at.map(|v| v as f64 * squares.wide), SIDE, h, CARVED)))
        }).collect();
        for (b, near) in done {
            for (k, near) in near.into_iter().enumerate() {
                let c = (b / blocks * SIDE + k / SIDE) * n + b % blocks * SIDE + k % SIDE;
                if !near.is_there() || held(c) {
                    continue;
                }
                let (off, spot) = (near.off(), near);
                let high = if off < 0.0 {
                    // (A cell under wide water is its bed.)
                    let into = (1.0 + off / spot.half).clamp(0.0, 1.0);
                    spot.level + SHORE - (SHORE + deep(spot.half)) * (1.0 - into * into)
                } else {
                    // (Steeper sides where it is steep.)
                    let rises = mix(0.16, 0.6, spot.rocky);
                    spot.level + SHORE + rises * (off - 6.0).max(0.0) + 0.006 * (off - 6.0).max(0.0).powi(2)
                };
                let low = if off < 0.0 { f32::MIN } else { spot.level + 0.7 * SHORE - 0.02 * (off - 30.0).max(0.0) };
                // (It lets go of the ground toward the end of its reach.)
                let hold = 1.0 - smooth(0.6, 1.0, off / CARVED as f32);
                let to = z[c].min(high).max(low);
                z[c] += (to - z[c]) * hold;
            }
        }
    }

    /// Write the water, close and far, and the falls.
    pub fn write(&self, store: &Store) -> Result<(), Box<dyn std::error::Error>> {
        for (kept, (level, finest)) in KEPT.into_iter().zip([(CLOSE, true), (WIDEST, false)]) {
            // (All that the cells of the tile are near to.)
            let squares = self.squares(SIDE as f64 * side(kept), reach(level) + 2.0 * STEP);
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

/// See `Streams::squares`.
pub struct Squares {
    wide: f64,
    reach: f64,
    map: HashMap<[u32; 2], Vec<Piece>>,
}

impl Squares {
    /// Those that `Streams::carve` needs, for cells `h` wide.
    pub fn to_carve(streams: &Streams, h: f64) -> Squares {
        streams.squares(SIDE as f64 * h, CARVED)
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
        (Streams::new(&land, &valley, &ice), valley)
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
        assert!(cut[0] < 2.0 && fill[0] < 0.6, "cut {cut:?}, filled {fill:?}");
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
