//! Where water runs, how much of it, and what it carves.

use crate::flood::{Groups, ocean};
use crate::grid::{AROUND, Grid, each, update};
use crate::lakes::{Join, Lakes, Spot, Way};
use crate::noise::Noise;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};

/// Cells that must drain through a place before its water keeps to one bed.
const STREAM: f64 = 4.0;

/// Most that the outlet of a lake wears in one go, in metres. The lake keeps the
/// gravel that would grind it.
const SPILL: f64 = 20.0;

/// Largest advantage of a preferred side over a steeper one.
const STRAY: f64 = 0.6;

/// A fixed number in [0, 1) for each pair of cells.
pub(crate) fn luck(a: usize, b: usize) -> f64 {
    let mixed = (a as u64 ^ (b as u64) << 32).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mixed = (mixed ^ mixed >> 29).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (mixed >> 40) as f64 / (1u64 << 24) as f64
}

/// No cell: the end of a way.
const NONE: u32 = u32::MAX;

/// Still water that goes nowhere, while ways are sought.
const END: u32 = NONE - 1;

/// Drainage of one surface, in metres above the sea.
pub struct Routes {
    pub sea: Vec<bool>,
    pub lake: Vec<bool>,
    pub depth: Vec<f64>,
    /// Next cell on the way to the sea, or to a lake without outlet.
    next: Vec<u32>,
    /// Bottom that each cell drains to, where the lakes depend on it.
    bottom: Vec<u32>,
}

/// Number of the bottom that each cell drains to, from the next cell on its way. A
/// bottom leads to itself. They are numbered from 1 in the order they are met, and
/// 0 is the sea. Returns how many numbers there are too.
fn name(ways: Vec<AtomicU32>) -> (u32, Vec<u32>) {
    const NAMED: u32 = 1 << 31;
    // Threads shorten the ways of each other. Any of them leads to the same bottom.
    (0..ways.len())
        .into_par_iter()
        .with_min_len(4096)
        .filter(|&c| ways[c].load(Relaxed) != NONE)
        .for_each(|c| {
            let mut end = c as u32;
            loop {
                let next = ways[end as usize].load(Relaxed);
                if next == end {
                    break;
                }
                end = next;
                if end == NONE {
                    break;
                }
            }
            // Also stops where another thread has already led the way to the sea.
            let mut at = c as u32;
            while at != end && at != NONE {
                at = ways[at as usize].swap(end, Relaxed);
            }
        });
    let mut count = 1;
    let mut last = NONE;
    for way in &ways {
        let end = way.load(Relaxed);
        // A bottom that has its number already shows it here, as the sea does.
        if end == last || end & NAMED != 0 {
            continue;
        }
        last = end;
        let end = &ways[end as usize];
        if end.load(Relaxed) & NAMED == 0 {
            end.store(NAMED | count, Relaxed);
            count += 1;
        }
    }
    let number = each(ways.len(), |c| match ways[c].load(Relaxed) {
        NONE => 0,
        k if k & NAMED != 0 => k & !NAMED,
        k => ways[k as usize].load(Relaxed) & !NAMED,
    });
    (count, number)
}

/// The hollows of one surface. Each has one or more bottoms.
struct Hollows {
    sea: Vec<bool>,
    /// Bottom that each cell drains to. The sea is number 0.
    bottom: Vec<u32>,
    /// Hollow of each bottom, and its number there.
    hollow: Vec<(u32, u32)>,
    /// Outlets, from the sea upwards: a hollow drains to an earlier one.
    exits: Vec<Join>,
    /// Lowest ways between the bottoms of one hollow, from the lowest up.
    joins: Vec<Join>,
}

impl Hollows {
    /// Each cell first runs down to a bottom. Then only the bottoms have to be
    /// joined, by their lowest passes, until all of them reach the sea.
    fn new(grid: &Grid, z: &[f64]) -> Self {
        let n = z.len();
        let steps = grid.steps();
        let sea = ocean(grid, z);
        let ways = each(n, |c| {
            AtomicU32::new(if sea[c] {
                NONE
            } else {
                down(grid, |k| if sea[k] { 0.0 } else { z[k] }, c).unwrap_or(c as u32)
            })
        });
        let (count, bottom) = name(ways);

        let height = |c: usize| if sea[c] { 0.0 } else { z[c] };
        let lowest = |a: &Join, b: &Join| a.height.total_cmp(&b.height).then(a.ends.cmp(&b.ends));
        const BAND: usize = 32;
        let mut passes: Vec<Join> = (0..(grid.rows - 1).div_ceil(BAND))
            .into_par_iter()
            .flat_map_iter(|band| {
                let rows = band * BAND..((band + 1) * BAND).min(grid.rows - 1);
                let mut passes = Vec::new();
                for c in rows.start * grid.cols..rows.end * grid.cols {
                    // The other four sides are seen from the other cell.
                    for step in &steps[4..] {
                        let k = c.wrapping_add_signed(*step);
                        if k < n && bottom[k] != bottom[c] {
                            let (a, b) = (bottom[c], bottom[k]);
                            let join = Join {
                                height: height(c).max(height(k)),
                                ends: [c as u32, k as u32],
                            };
                            passes.push(((a.min(b), a.max(b)), join));
                        }
                    }
                }
                // Two bottoms can only join over the lowest pass between them.
                passes.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(lowest(&a.1, &b.1)));
                passes.dedup_by_key(|v| v.0);
                passes.into_iter().map(|v| v.1)
            })
            .collect();
        passes.par_sort_unstable_by(lowest);
        let mut groups = Groups::new(count as usize);
        // Bottoms of each group, as a chain.
        let mut chain: Vec<(u32, u32)> = (0..count).map(|k| (NONE, k)).collect();
        let mut hollow = vec![(NONE, 0); count as usize];
        let mut exits = Vec::new();
        let mut joins = Vec::new();
        for pass in passes {
            let [a, b] = pass.ends.map(|c| groups.find(bottom[c as usize]));
            if a == b {
                continue;
            }
            let (low, high) = (a.min(b), a.max(b));
            if low == 0 {
                let mut k = high;
                let mut number = 0;
                while k != NONE {
                    hollow[k as usize] = (exits.len() as u32, number);
                    number += 1;
                    k = chain[k as usize].0;
                }
                let [from, to] = pass.ends;
                exits.push(Join {
                    height: pass.height,
                    ends: if a == high { [from, to] } else { [to, from] },
                });
            } else {
                let last = chain[low as usize].1;
                chain[last as usize].0 = high;
                chain[low as usize].1 = chain[high as usize].1;
                joins.push(pass);
            }
            groups.join(low, high);
        }
        Hollows {
            sea,
            bottom,
            hollow,
            exits,
            joins,
        }
    }

    fn of(&self, c: usize) -> usize {
        self.hollow[self.bottom[c] as usize].0 as usize
    }

    /// Height of the outlet. A slope down to the sea has none.
    fn brim(&self, c: usize) -> f64 {
        self.exits.get(self.of(c)).map_or(0.0, |e| e.height)
    }
}

/// Dry ground drains down its steepest side. Each cell prefers some sides a
/// little, always the same, or streams on smooth ground would run dead straight
/// along the eight directions.
fn down(grid: &Grid, level: impl Fn(usize) -> f64, c: usize) -> Option<u32> {
    let stray = if grid.detail() > 1 { STRAY } else { 0.0 };
    let mut best = (0.0, None);
    for (step, (y, x)) in grid.steps().iter().zip(AROUND) {
        let k = c.wrapping_add_signed(*step);
        let slope = (level(c) - level(k)) / length(y, x);
        if slope > 0.0 && slope * (1.0 + stray * luck(c, k)) > best.0 {
            best = (slope * (1.0 + stray * luck(c, k)), Some(k as u32));
        }
    }
    best.1
}

/// Still water on its way from one cell to the next, which is `END` where it
/// dries up.
struct Outlet {
    surface: f64,
    ends: [u32; 2],
}

impl Routes {
    /// Fill every hollow up to its outlet.
    pub fn new(grid: &Grid, z: &[f64]) -> Self {
        let hollows = Hollows::new(grid, z);
        let level = each(z.len(), |c| {
            if hollows.sea[c] {
                0.0
            } else {
                z[c].max(hollows.brim(c))
            }
        });
        let outlets = hollows.exits.iter().map(|e| Outlet {
            surface: e.height,
            ends: e.ends,
        });
        let still = Self::still(grid, z, &hollows.sea, &level, outlets, |_, _| true);
        let next = each(z.len(), |c| {
            if hollows.sea[c] {
                return NONE;
            }
            let next = down(grid, |k| level[k], c).unwrap_or(still[c]);
            assert!(next != NONE, "water has no way out");
            next
        });
        Self::with(z, hollows.sea, &level, next)
    }

    /// Fill each hollow with the water it receives. `runoff` is what each cell
    /// yields in a year, and `loss` what it takes when a lake covers it, both in
    /// m3. Returns also what each lake loses, at the cell where it flows out.
    pub fn balanced(
        grid: &Grid,
        z: &[f64],
        runoff: impl Fn(usize) -> f64,
        loss: impl Fn(usize) -> f64 + Sync,
    ) -> (Self, Vec<f32>) {
        let n = z.len();
        let hollows = Hollows::new(grid, z);
        let (sea, bottom) = (&hollows.sea, &hollows.bottom);
        let mut inflow = vec![0.0; hollows.hollow.len()];
        let mut low = vec![(f64::INFINITY, 0); inflow.len()];
        for c in (0..n).filter(|&c| !sea[c]) {
            let b = bottom[c] as usize;
            inflow[b] += runoff(c);
            if z[c] < low[b].0 {
                low[b] = (z[c], c as u32);
            }
        }
        // Everything by hollow, from the lowest up.
        let mut under: Vec<(u32, u32)> = (0..n)
            .into_par_iter()
            .filter(|&c| !sea[c] && z[c] < hollows.brim(c))
            .map(|c| (hollows.of(c) as u32, c as u32))
            .collect();
        under.par_sort_unstable_by(|a, b| {
            let height = |c: u32| z[c as usize];
            (a.0.cmp(&b.0))
                .then(height(a.1).total_cmp(&height(b.1)))
                .then(a.1.cmp(&b.1))
        });
        let mut joins = hollows.joins.clone();
        joins.sort_by_key(|j| hollows.of(j.ends[0] as usize));
        let mut bottoms: Vec<u32> = (1..inflow.len() as u32).collect();
        bottoms.sort_unstable_by_key(|&b| hollows.hollow[b as usize]);

        let mut level = each(n, |c| if sea[c] { 0.0 } else { z[c] });
        let mut drain = vec![0f32; n];
        let mut outlets = Vec::new();
        // Lake of each bottom, numbered like the outlets.
        let mut lake = vec![NONE; hollows.hollow.len()];
        let (mut under, mut joins, mut bottoms) = (&under[..], &joins[..], &bottoms[..]);
        // Upper hollows spill into lower ones, so they come first.
        for (e, exit) in hollows.exits.iter().enumerate().rev() {
            let cells = last(&mut under, |v| v.0 as usize == e);
            let joins = last(&mut joins, |j| hollows.of(j.ends[0] as usize) == e);
            let bottoms = last(&mut bottoms, |&b| {
                hollows.hollow[b as usize].0 as usize == e
            });
            let number = |c: u32| hollows.hollow[bottom[c as usize] as usize].1 as usize;
            let spots: Vec<Spot> = cells
                .iter()
                .map(|&(_, c)| Spot {
                    z: z[c as usize],
                    bottom: number(c),
                    loss: loss(c as usize),
                })
                .collect();
            let feed: Vec<(f64, f64)> = bottoms
                .iter()
                .map(|&b| (low[b as usize].0, inflow[b as usize]))
                .collect();
            let lakes = Lakes::new(&spots, joins, exit.height, &feed, number);
            for &(_, c) in cells {
                let c = c as usize;
                level[c] = z[c].max(lakes.lakes[lakes.of[number(c as u32)]].surface);
            }
            let first = outlets.len() + lakes.lakes.len() - 1;
            for (&b, of) in bottoms.iter().zip(&lakes.of) {
                lake[b as usize] = (first - of) as u32;
            }
            for lake in lakes.lakes.iter().rev() {
                let ends = match lake.way {
                    Way::End(b) => [low[bottoms[b] as usize].1, END],
                    Way::Over(ends) => ends,
                    Way::Out => exit.ends,
                };
                drain[ends[0] as usize] = lake.lost as f32;
                outlets.push(Outlet {
                    surface: lake.surface,
                    ends,
                });
            }
            inflow[bottom[exit.ends[1] as usize] as usize] += lakes.out;
        }
        // The water must take the ways that the lakes counted on. On flat land,
        // another one would lead a river into a puddle.
        let count = outlets.len();
        let mine = |i: usize, c: usize| lake[bottom[c] as usize] as usize == count - 1 - i;
        let outlets = outlets.into_iter().rev();
        let still = Self::still(grid, z, sea, &level, outlets, mine);
        let next = each(n, |c| match still[c] {
            _ if sea[c] => NONE,
            NONE => {
                down(grid, |k| if sea[k] { 0.0 } else { z[k] }, c).expect("water has no way out")
            }
            END => NONE,
            way => way,
        });
        let mut routes = Self::with(z, hollows.sea, &level, next);
        routes.bottom = hollows.bottom;
        (routes, drain)
    }

    /// Ways over still water, and over flat land. `outlets` go from the sea
    /// upwards, and `mine` tells which cells may use each of them.
    fn still(
        grid: &Grid,
        z: &[f64],
        sea: &[bool],
        level: &[f64],
        outlets: impl Iterator<Item = Outlet>,
        mine: impl Fn(usize, usize) -> bool,
    ) -> Vec<u32> {
        let n = z.len();
        let steps = grid.steps();
        // Still water has no slope. Its way to the outlet follows the deepest
        // ground, as a river would once the hollow is dry.
        let mut still = vec![NONE; n];
        // Rivers wander over flat land, where nothing else leads them.
        static BENDS: LazyLock<[Noise; 2]> =
            LazyLock::new(|| [(180, 14000.0), (181, 5000.0)].map(|(key, w)| Noise::new(0, key, w)));
        let bends = &*BENDS;
        let mut near = BinaryHeap::new();
        for (i, Outlet { surface, ends }) in outlets.enumerate() {
            near.clear();
            near.push(Reverse((0u64, ends[0], ends[1])));
            while let Some(Reverse((far, c, way))) = near.pop() {
                let c = c as usize;
                if still[c] != NONE {
                    continue;
                }
                still[c] = way;
                let (x, y) = grid.place(c);
                let wander = || (2.2 * bends[0].at(x, y) + 1.6 * bends[1].at(x, y)).exp();
                // Most cells have no way left to give.
                let mut bend = None;
                for (step, (y, x)) in steps.iter().zip(AROUND) {
                    let k = c.wrapping_add_signed(*step);
                    if still[k] == NONE && level[k] == surface && !sea[k] && mine(i, k) {
                        let effort =
                            length(y, x) * (1.0 + luck(c, k)) * *bend.get_or_insert_with(wander);
                        let effort = 1e6 * effort / (0.2 + surface - z[k]).min(20.0);
                        near.push(Reverse((far + effort as u64, k as u32, c as u32)));
                    }
                }
            }
        }
        still
    }

    fn with(z: &[f64], sea: Vec<bool>, level: &[f64], next: Vec<u32>) -> Self {
        let lake = each(z.len(), |c| !sea[c] && level[c] > z[c]);
        Routes {
            depth: each(z.len(), |c| if lake[c] { level[c] - z[c] } else { 0.0 }),
            sea,
            lake,
            next,
            bottom: Vec::new(),
        }
    }

    pub fn dry(&self, c: usize) -> bool {
        !(self.sea[c] || self.lake[c])
    }

    /// Break long straight runs where another way down is nearly as steep.
    fn bend(&mut self, grid: &Grid, level: &[f64]) {
        const STRAIGHT: u16 = 6;
        let steps = grid.steps();
        // Straight run that ends at each cell, and its step. Side by side, as they
        // are read together.
        let mut runs = vec![(0u16, 0i32); level.len()];
        for c in downstream(level.len(), |c| [self.next[c]; 1]) {
            let c = c as usize;
            let mut to = self.next[c] as usize;
            let step = to as isize - c as isize;
            let (run, incoming) = runs[c];
            let mut length_run = if step == incoming as isize {
                run + 1
            } else {
                1
            };
            if length_run >= STRAIGHT && self.dry(c) && self.dry(to) && level[c] > level[to] {
                let slope = |k: usize| {
                    (level[c] - level[c.wrapping_add_signed(steps[k])])
                        / length(AROUND[k].0, AROUND[k].1)
                };
                let along = steps.iter().position(|&s| s == step).unwrap();
                let fits = |k: usize| {
                    let to = c.wrapping_add_signed(steps[k]);
                    let same = self.bottom.is_empty() || self.bottom[to] == self.bottom[c];
                    k != along && same && self.dry(to)
                };
                let other = (0..8)
                    .filter(|&k| fits(k))
                    .max_by(|&a, &b| slope(a).total_cmp(&slope(b)));
                if let Some(k) = other.filter(|&k| slope(k) >= 0.83 * slope(along)) {
                    to = c.wrapping_add_signed(steps[k]);
                    self.next[c] = to as u32;
                    length_run = 1;
                }
            }
            if length_run > runs[to].0 {
                runs[to] = (length_run, (to as isize - c as isize) as i32);
            }
        }
    }
}

/// Cells that water leaves, in an order where it only moves forward. It follows
/// each stream as far as it can, so neighbours in the order are neighbours on
/// the map. `ways` are the cells that one cell gives water to.
fn downstream<const N: usize>(
    n: usize,
    ways: impl Fn(usize) -> [u32; N] + Sync + Send,
) -> Vec<u32> {
    // Ways into each cell that are still to come.
    let count = each(n, |_| AtomicU8::new(0));
    let leaves = |&c: &usize| {
        let to = ways(c);
        if to[0] != NONE {
            to.iter()
                .for_each(|&k| _ = count[k as usize].fetch_add(1, Relaxed));
        }
        to[0] != NONE
    };
    let land = (0..n)
        .into_par_iter()
        .with_min_len(4096)
        .filter(leaves)
        .count();
    let mut waiting: Vec<u8> = count.into_iter().map(AtomicU8::into_inner).collect();
    const DONE: u8 = u8::MAX;
    let mut order = Vec::with_capacity(land);
    let mut ready = Vec::new();
    for first in 0..n {
        if waiting[first] != 0 {
            continue;
        }
        ready.push(first);
        while let Some(c) = ready.pop() {
            let to = ways(c);
            waiting[c] = DONE;
            if to[0] == NONE {
                continue;
            }
            order.push(c as u32);
            for k in to {
                waiting[k as usize] -= 1;
                if waiting[k as usize] == 0 {
                    ready.push(k as usize);
                }
            }
        }
    }
    assert_eq!(order.len(), land, "water runs in circles");
    order
}

/// Take the items at the end of a list that fit.
fn last<'a, T>(list: &mut &'a [T], fits: impl Fn(&T) -> bool) -> &'a [T] {
    let count = list.iter().rev().take_while(|v| fits(v)).count();
    let (rest, taken) = list.split_at(list.len() - count);
    *list = rest;
    taken
}

fn length(y: isize, x: isize) -> f64 {
    if y != 0 && x != 0 {
        std::f64::consts::SQRT_2
    } else {
        1.0
    }
}

/// Ways down from one cell. Water on open slopes splits between two of them.
#[derive(Clone, Copy, Default)]
pub struct Split {
    pub main: u32,
    pub side: u32,
    /// Share that goes to the side.
    pub share: f64,
}

/// Steepest direction down, between two neighbours when it points there.
fn split(grid: &Grid, level: &[f64], c: usize, next: u32) -> Split {
    let n = grid.cols as isize;
    let at = |y: isize, x: isize| c.wrapping_add_signed(y * n + x);
    let mut out = Split {
        main: next,
        side: next,
        share: 0.0,
    };
    let mut best = AROUND
        .iter()
        .map(|&(y, x)| (level[c] - level[at(y, x)]) / length(y, x))
        .fold(0.0, f64::max);
    for (y, x) in [(0, 1), (1, 0), (0, -1), (-1, 0)] {
        let near = level[at(y, x)];
        let u = level[c] - near;
        for sign in [-1, 1] {
            let corner = at(y + sign * x, x - sign * y);
            let v = near - level[corner];
            let slope = u.hypot(v);
            if u > v && v > 0.0 && slope > best {
                best = slope;
                out = Split {
                    main: at(y, x) as u32,
                    side: corner as u32,
                    share: v / u,
                };
            }
        }
    }
    out
}

/// Water on its way over one surface.
pub struct Flow {
    pub routes: Routes,
    /// Cells that water leaves. It only moves forward.
    pub order: Vec<u32>,
    pub split: Vec<Split>,
    /// Discharge in m3 per year.
    pub q: Vec<f64>,
    /// Drained area in m2.
    pub area: Vec<f64>,
}

impl Flow {
    /// `runoff` is in metres per year. `keep` tells how much of the water that
    /// reaches a cell stays there.
    pub fn new(
        grid: &Grid,
        z: &[f64],
        mut routes: Routes,
        runoff: impl Fn(usize) -> f64 + Sync + Send,
        mut keep: impl FnMut(usize, f64) -> f64,
    ) -> Self {
        let cell = grid.h * grid.h;
        let level = each(z.len(), |c| z[c] + routes.depth[c]);
        routes.bend(grid, &level);
        routes.bottom = Vec::new();
        let above = each(z.len(), |c| level[c].max(0.0));
        let mut split = each(z.len(), |c| {
            if routes.dry(c) && routes.next[c] != NONE {
                split(grid, &above, c, routes.next[c])
            } else {
                Split {
                    main: routes.next[c],
                    side: routes.next[c],
                    share: 0.0,
                }
            }
        });
        let mut q = each(z.len(), |c| runoff(c) * cell);
        let mut count = each(z.len(), |c| if routes.dry(c) { 1.0 } else { 0.0 });
        let mut single = routes.lake.clone();
        let supplied: f64 = q.par_iter().sum();
        let mut kept = 0.0;
        let order = downstream(z.len(), |c| {
            let Split { main, side, .. } = split[c];
            [routes.next[c], main, side]
        });
        for &c in &order {
            let c = c as usize;
            let way = &mut split[c];
            // One outlet for every lake, and one bed for the stream below it.
            if single[c] || count[c] >= STREAM {
                let next = routes.next[c];
                *way = Split {
                    main: next,
                    side: next,
                    share: 0.0,
                };
            }
            if single[c] {
                single[way.main as usize] = true;
            }
            if way.share > 0.5 {
                *way = Split {
                    main: way.side,
                    side: way.main,
                    share: 1.0 - way.share,
                };
            }
            let loss = keep(c, q[c]);
            assert!(0.0 <= loss && loss <= q[c]);
            q[c] -= loss;
            kept += loss;
            count[way.main as usize] += count[c] * (1.0 - way.share);
            q[way.main as usize] += q[c] * (1.0 - way.share);
            if way.share > 0.0 {
                count[way.side as usize] += count[c] * way.share;
                q[way.side as usize] += q[c] * way.share;
            }
        }
        let arrived: f64 = (0..z.len())
            .into_par_iter()
            .filter(|&c| routes.next[c] == NONE)
            .map(|c| q[c])
            .sum();
        assert!((arrived + kept - supplied).abs() <= 1e-9 * supplied.abs() + 1e-6);
        update(&mut count, |_, v| *v *= cell);
        Flow {
            routes,
            order,
            split,
            q,
            area: count,
        }
    }

    /// Where most of the water of a cell goes.
    pub fn next(&self, c: usize) -> Option<usize> {
        let to = self.split[c].main;
        (to != NONE).then_some(to as usize)
    }

    /// Water over lakes that take what they receive. `runoff` is what the ground
    /// yields and `loss` what open water loses, in metres per year.
    pub fn balanced(
        grid: &Grid,
        z: &[f64],
        runoff: &[f64],
        loss: impl Fn(usize) -> f64 + Sync,
    ) -> Self {
        Self::fed(grid, z, |c| runoff[c], loss)
    }

    /// As `balanced`, with the runoff of each cell worked out when asked.
    pub fn fed(
        grid: &Grid,
        z: &[f64],
        runoff: impl Fn(usize) -> f64 + Sync + Send,
        loss: impl Fn(usize) -> f64 + Sync,
    ) -> Self {
        let cell = grid.h * grid.h;
        let (routes, drain) = Routes::balanced(grid, z, |c| runoff(c) * cell, |c| loss(c) * cell);
        Flow::new(grid, z, routes, runoff, |c, q| q.min(drain[c] as f64))
    }

    /// Depth worn by running water, from the sea upwards. `power` weighs the
    /// flow against the slope. A river cuts down to the water below it, not to
    /// the floor of that water, and lakes sink with their outlet.
    pub fn incision(&self, grid: &Grid, z: &[f64], power: &[f64], limit: f64) -> Vec<f64> {
        let mut h = z.to_vec();
        let mut surface = each(z.len(), |c| (z[c] + self.routes.depth[c]).max(0.0));
        let lake = &self.routes.lake;
        let mut outlet = vec![false; z.len()];
        for &c in &self.order {
            let to = self.split[c as usize].main as usize;
            outlet[to] |= lake[c as usize] && !lake[to];
        }
        let straight = |c: usize, to: usize| {
            let step = c.abs_diff(to);
            if step == 1 || step == grid.cols {
                1.0
            } else {
                std::f64::consts::FRAC_1_SQRT_2
            }
        };
        for &c in self.order.iter().rev() {
            let c = c as usize;
            let Split { main, side, share } = self.split[c];
            let (main, side) = (main as usize, side as usize);
            // A lake bed wears only where the falling water leaves it bare.
            if lake[c] && h[c] <= surface[main] {
                surface[c] = surface[main];
                continue;
            }
            let u = power[c] * (1.0 - share) * straight(c, main);
            let v = power[c] * share * straight(c, side);
            let drop = |to: usize| (h[c] - surface[to]).max(0.0);
            let limit = if outlet[c] { limit.min(SPILL) } else { limit };
            h[c] -= limit.min((u * drop(main) + v * drop(side)) / (1.0 + u + v));
            surface[c] = h[c].max(0.0);
        }
        update(&mut h, |c, v| *v = z[c] - *v);
        h
    }
}

/// Depth and width of a river bed carrying `q` m3/s down a slope.
pub fn section(q: f64, slope: f64) -> (f64, f64) {
    const ROUGHNESS: f64 = 0.045;
    const BANK: f64 = 1.5;
    let bottom = 0.12 + 2.6 * q.sqrt();
    let carried = |h: f64| {
        let area = h * (bottom + BANK * h);
        let wet = bottom + 2.0 * h * 1f64.hypot(BANK);
        area * (area / wet).powf(2.0 / 3.0) * slope.sqrt() / ROUGHNESS
    };
    let (mut low, mut high) = (0.0, 20.0);
    assert!(carried(high) > q, "river too deep");
    for _ in 0..60 {
        let h = (low + high) / 2.0;
        if carried(h) < q { low = h } else { high = h }
    }
    let h = (low + high) / 2.0;
    (h, bottom + 2.0 * BANK * h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cone() -> (Grid, Vec<f64>) {
        let grid = Grid {
            rows: 41,
            cols: 51,
            h: 1000.0,
            pad: 0,
        };
        let z = grid.each(|i, j| {
            let r = (i as f64 - 20.0).hypot(j as f64 - 25.0);
            // A crater on top holds a lake.
            if r < 4.0 {
                500.0 + 10.0 * r
            } else {
                900.0 - 50.0 * r - 0.01 * j as f64
            }
        });
        (grid, z)
    }

    #[test]
    fn bottoms_are_numbered_in_the_order_they_are_met() {
        // 0 and 1 run to 3, 2 is sea, 4 runs to 5, 6 and 7 run to the sea.
        let ways = [1, 3, NONE, 3, 5, 5, 7, 2].map(AtomicU32::new).into();
        assert_eq!(name(ways), (3, vec![1, 1, 0, 1, 2, 2, 0, 0]));
    }

    #[test]
    fn water_goes_down_and_all_of_it_reaches_the_sea() {
        let (grid, z) = cone();
        let routes = Routes::new(&grid, &z);
        assert!(routes.lake[20 * 51 + 25] && !routes.sea[20 * 51 + 25]);
        let flow = Flow::new(&grid, &z, routes, |_| 1.0, |_, _| 0.0);
        let mut rank = vec![usize::MAX; z.len()];
        for (i, &c) in flow.order.iter().enumerate() {
            rank[c as usize] = i;
        }
        for &c in &flow.order {
            let Split { main, side, .. } = flow.split[c as usize];
            let here = rank[c as usize];
            assert!(rank[main as usize] > here && rank[side as usize] > here);
        }
        let cut = flow.incision(&grid, &z, &vec![0.3; z.len()], 60.0);
        assert!(cut.iter().all(|&v| (0.0..=60.0).contains(&v)) && cut.iter().any(|&v| v > 5.0));
    }

    #[test]
    fn a_lake_keeps_what_it_receives_or_spills() {
        let (grid, z) = cone();
        let run = |loss: f64| Flow::balanced(&grid, &z, &vec![1.0; z.len()], |_| loss);
        let size = |flow: &Flow| flow.routes.lake.iter().filter(|&&v| v).count();
        let ends = |flow: &Flow| {
            let land = |c: &usize| !flow.routes.sea[*c] && flow.next(*c).is_none();
            (0..z.len()).filter(land).count()
        };
        // Water that nothing takes fills the crater and runs out.
        let full = run(0.0);
        assert!(size(&full) > 40 && ends(&full) == 0);
        // Dry air keeps the lake small. Streams run down to it and end there.
        let small = run(8.0);
        assert!(size(&small) > 0 && size(&small) < size(&full) / 4);
        assert_eq!(ends(&small), 1);
        let level = |c: usize| z[c] + small.routes.depth[c];
        for c in (0..z.len()).filter(|&c| !small.routes.sea[c]) {
            assert!(small.next(c).is_none_or(|k| level(k) <= level(c)));
        }
    }

    #[test]
    fn puddles_on_a_flat_plain_do_not_swallow_a_river() {
        let grid = Grid {
            rows: 40,
            cols: 60,
            h: 1000.0,
            pad: 0,
        };
        // Hills in the west feed a dead flat plain full of small holes.
        let z = grid.each(|i, j| match (i, j) {
            _ if grid.is_edge(i, j) || j > 52 => -10.0,
            (0..4 | 36..40, _) => 400.0 - j as f64,
            (_, 0..15) => 20.0 * (16.0 - j as f64) + (i as f64 - 20.0).abs(),
            _ if luck(i, j) < 0.15 => 0.9 - luck(j, i),
            _ => 0.9,
        });
        let runoff = grid.each(|_, j| if j < 15 { 1.0 } else { 0.0 });
        let flow = Flow::balanced(&grid, &z, &runoff, |_| 0.7);
        let sum = |take: &dyn Fn(usize) -> bool| -> f64 {
            (0..z.len())
                .filter(|&c| take(c))
                .map(|c| flow.q[c] / 1e6)
                .sum()
        };
        // What ends on land is no more than the holes can lose.
        let holes = (0..z.len()).filter(|&c| z[c] > 0.0 && z[c] < 0.9).count() as f64;
        let inland = sum(&|c| !flow.routes.sea[c] && flow.next(c).is_none());
        let reached = sum(&|c| flow.routes.sea[c] && c % 60 > 15);
        assert!(
            inland < 0.7 * holes && reached > 150.0,
            "{holes} {inland} {reached}"
        );
        for c in (0..z.len()).filter(|&c| !flow.routes.sea[c] && flow.next(c).is_none()) {
            assert!(flow.q[c] < 0.7e6 * 60.0);
        }
    }

    #[test]
    fn a_river_drains_the_lakes_it_leaves() {
        // Two lakes in a valley, with a sill at 300 m below the upper one and
        // another at 280 m below the lower one.
        let grid = Grid {
            rows: 5,
            cols: 40,
            h: 1000.0,
            pad: 0,
        };
        let along = |j: usize| match j {
            0 => -10.0,
            1..=9 => 28.0 * j as f64,
            10 => 280.0,
            11..=19 => 200.0,
            20 => 300.0,
            21..=30 => 220.0,
            31..=37 => 310.0 + j as f64,
            38 => 900.0,
            _ => -10.0,
        };
        let mut z = grid.each(|i, j| if i == 2 { along(j) } else { 900.0 + j as f64 });
        for j in 0..40 {
            z[j] = -10.0;
            z[4 * 40 + j] = -10.0;
        }
        (z[40 + 39], z[3 * 40 + 39]) = (-10.0, -10.0);
        (z[40], z[3 * 40]) = (-10.0, -10.0);
        let row = |j: usize| 2 * 40 + j;
        let brim = |z: &[f64], j: usize| z[row(j)] + Routes::new(&grid, z).depth[row(j)];
        assert_eq!((brim(&z, 25), brim(&z, 15)), (300.0, 280.0));
        for _ in 0..60 {
            let flow = Flow::new(&grid, &z, Routes::new(&grid, &z), |_| 1.0, |_, _| 0.0);
            let below = [brim(&z, 25), brim(&z, 15)];
            let cut = flow.incision(&grid, &z, &vec![8.0; 200], 60.0);
            (0..200).for_each(|c| z[c] -= cut[c]);
            // No sill is cut below the water that it drains to.
            assert!(brim(&z, 25) <= below[0] && brim(&z, 15) <= below[1]);
            assert!(z[row(20)] >= brim(&z, 15) - 1e-9 && cut[row(15)] <= 60.0);
        }
        let left = Routes::new(&grid, &z);
        assert!((1..39).all(|j| left.depth[row(j)] < 1e-9), "a lake is left");
    }

    #[test]
    fn a_bigger_river_is_wider_and_deeper() {
        let (h, w) = section(10.0, 0.002);
        let (deep, wide) = section(500.0, 0.002);
        assert!(deep > h && wide > w && h > 0.3 && w > 8.0);
    }
}
