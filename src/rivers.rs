//! Where water runs, how much of it, and what it carves.

use crate::grid::{AROUND, Grid, each};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Cells that must drain through a place before its water keeps to one bed.
const STREAM: f64 = 4.0;

/// Largest advantage of a preferred side over a steeper one.
const STRAY: f64 = 0.6;

/// A fixed number in [0, 1) for each pair of cells.
fn luck(a: usize, b: usize) -> f64 {
    let mixed = (a as u64 ^ (b as u64) << 32).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mixed = (mixed ^ mixed >> 29).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (mixed >> 40) as f64 / (1u64 << 24) as f64
}

/// Drainage of one surface, in metres above the sea.
pub struct Routes {
    pub sea: Vec<bool>,
    pub lake: Vec<bool>,
    /// Depth of a full lake.
    pub depth: Vec<f64>,
    /// Cells out of the sea, from the highest down. Water only moves forward.
    pub order: Vec<usize>,
    pub next: Vec<usize>,
}

impl Routes {
    /// Fill every hollow up to its outlet, from the edge of the grid inwards.
    pub fn new(grid: &Grid, z: &[f64]) -> Self {
        let n = z.len();
        let steps = grid.steps();
        let mut seen = vec![false; n];
        let mut next = vec![usize::MAX; n];
        let mut fill = vec![0.0; n];
        // The sea first, in any order. The land around it starts the climb.
        let mut shore = Vec::new();
        let mut sea: Vec<usize> = (0..n)
            .filter(|&c| grid.is_edge(c / grid.cols, c % grid.cols))
            .collect();
        for &c in &sea {
            assert!(z[c] <= 0.0, "the edge of the map must be sea");
            seen[c] = true;
        }
        while let Some(c) = sea.pop() {
            for step in steps {
                let k = c.wrapping_add_signed(step);
                if k < n && !seen[k] {
                    seen[k] = true;
                    if z[k] <= 0.0 {
                        sea.push(k)
                    } else {
                        shore.push(k)
                    }
                }
            }
        }
        // Height, then cell, in one number. Bits of positive heights sort alike.
        let key = |level: f64, c: usize| Reverse((level.to_bits() as u128) << 64 | c as u128);
        let mut order = Vec::with_capacity(n);
        let mut heap: BinaryHeap<_> = shore.iter().map(|&c| key(z[c], c)).collect();
        shore.iter().for_each(|&c| fill[c] = z[c]);
        while let Some(Reverse(first)) = heap.pop() {
            let c = first as u64 as usize;
            order.push(c);
            for step in steps {
                let k = c.wrapping_add_signed(step);
                if !seen[k] {
                    seen[k] = true;
                    next[k] = c;
                    fill[k] = z[k].max(fill[c]);
                    heap.push(key(fill[k], k));
                }
            }
        }
        // Dry ground drains down its steepest side. Lakes keep the way of the fill.
        // Each cell prefers some sides a little, always the same, or streams on
        // smooth ground would run dead straight along the eight directions.
        let stray = if grid.detail() > 1 { STRAY } else { 0.0 };
        let next = each(n, |c| {
            if fill[c] == 0.0 {
                return usize::MAX;
            }
            let mut best = (0.0, next[c]);
            for (step, (y, x)) in steps.iter().zip(AROUND) {
                let k = c.wrapping_add_signed(*step);
                let slope = (fill[c] - fill[k]) / length(y, x) * (1.0 + stray * luck(c, k));
                if slope > best.0 {
                    best = (slope, k);
                }
            }
            best.1
        });
        order.reverse();
        let lake = each(n, |c| fill[c] != 0.0 && fill[c] > z[c]);
        Routes {
            sea: each(n, |c| fill[c] == 0.0),
            depth: each(n, |c| if lake[c] { fill[c] - z[c] } else { 0.0 }),
            lake,
            order,
            next,
        }
    }

    pub fn dry(&self, c: usize) -> bool {
        !(self.sea[c] || self.lake[c])
    }

    /// Break long straight runs where another way down is nearly as steep.
    fn bend(&mut self, grid: &Grid, level: &[f64]) {
        const STRAIGHT: u16 = 6;
        let steps = grid.steps();
        let mut run = vec![0u16; level.len()];
        let mut incoming = vec![0isize; level.len()];
        for &c in &self.order {
            let mut to = self.next[c];
            let step = to as isize - c as isize;
            let mut length_run = if step == incoming[c] { run[c] + 1 } else { 1 };
            if length_run >= STRAIGHT && self.dry(c) && self.dry(to) && level[c] > level[to] {
                let slope = |k: usize| {
                    (level[c] - level[c.wrapping_add_signed(steps[k])])
                        / length(AROUND[k].0, AROUND[k].1)
                };
                let along = steps.iter().position(|&s| s == step).unwrap();
                let other = (0..8)
                    .filter(|&k| k != along && self.dry(c.wrapping_add_signed(steps[k])))
                    .max_by(|&a, &b| slope(a).total_cmp(&slope(b)));
                if let Some(k) = other.filter(|&k| slope(k) >= 0.83 * slope(along)) {
                    to = c.wrapping_add_signed(steps[k]);
                    self.next[c] = to;
                    length_run = 1;
                }
            }
            if length_run > run[to] {
                run[to] = length_run;
                incoming[to] = to as isize - c as isize;
            }
        }
    }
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
    pub main: usize,
    pub side: usize,
    /// Share that goes to the side.
    pub share: f64,
}

/// Steepest direction down, between two neighbours when it points there.
fn split(grid: &Grid, level: &[f64], c: usize, next: usize) -> Split {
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
                    main: at(y, x),
                    side: corner,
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
    pub split: Vec<Split>,
    /// Discharge in m3 per year.
    pub q: Vec<f64>,
    /// Drained area in m2.
    pub area: Vec<f64>,
}

impl Flow {
    /// `runoff` is in metres per year. `keep` tells how much of the water that
    /// reaches a lake cell stays there.
    pub fn new(
        grid: &Grid,
        z: &[f64],
        mut routes: Routes,
        runoff: &[f64],
        mut keep: impl FnMut(usize, f64) -> f64,
    ) -> Self {
        let cell = grid.h * grid.h;
        let level = each(z.len(), |c| z[c] + routes.depth[c]);
        routes.bend(grid, &level);
        let above: Vec<f64> = level.iter().map(|v| v.max(0.0)).collect();
        let mut split = each(z.len(), |c| {
            if routes.dry(c) {
                split(grid, &above, c, routes.next[c])
            } else {
                Split {
                    main: routes.next[c],
                    side: routes.next[c],
                    share: 0.0,
                }
            }
        });
        let mut q: Vec<f64> = runoff.iter().map(|v| v * cell).collect();
        let mut count = each(z.len(), |c| if routes.dry(c) { 1.0 } else { 0.0 });
        let mut single = routes.lake.clone();
        let supplied: f64 = q.iter().sum();
        let mut kept = 0.0;
        for &c in &routes.order {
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
                single[way.main] = true;
            }
            if way.share > 0.5 {
                *way = Split {
                    main: way.side,
                    side: way.main,
                    share: 1.0 - way.share,
                };
            }
            if routes.lake[c] {
                let loss = keep(c, q[c]);
                assert!(0.0 <= loss && loss <= q[c]);
                q[c] -= loss;
                kept += loss;
            }
            count[way.main] += count[c] * (1.0 - way.share);
            q[way.main] += q[c] * (1.0 - way.share);
            if way.share > 0.0 {
                count[way.side] += count[c] * way.share;
                q[way.side] += q[c] * way.share;
            }
        }
        let arrived: f64 = (0..z.len()).filter(|&c| routes.sea[c]).map(|c| q[c]).sum();
        assert!((arrived + kept - supplied).abs() <= 1e-9 * supplied.abs() + 1e-6);
        count.iter_mut().for_each(|v| *v *= cell);
        Flow {
            routes,
            split,
            q,
            area: count,
        }
    }

    /// Depth worn by running water, from the sea upwards. `power` weighs the
    /// flow against the slope.
    pub fn incision(&self, grid: &Grid, z: &[f64], power: &[f64], limit: f64) -> Vec<f64> {
        let mut h = z.to_vec();
        let straight = |c: usize, to: usize| {
            let step = c.abs_diff(to);
            if step == 1 || step == grid.cols {
                1.0
            } else {
                std::f64::consts::FRAC_1_SQRT_2
            }
        };
        for &c in self.routes.order.iter().rev() {
            let Split { main, side, share } = self.split[c];
            let u = power[c] * (1.0 - share) * straight(c, main);
            let v = power[c] * share * straight(c, side);
            let drop = |to: usize| (h[c] - h[to].max(0.0)).max(0.0);
            h[c] -= limit.min((u * drop(main) + v * drop(side)) / (1.0 + u + v));
        }
        each(z.len(), |c| z[c] - h[c])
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
    fn water_goes_down_and_all_of_it_reaches_the_sea() {
        let (grid, z) = cone();
        let routes = Routes::new(&grid, &z);
        assert!(routes.lake[20 * 51 + 25] && !routes.sea[20 * 51 + 25]);
        let flow = Flow::new(&grid, &z, routes, &vec![1.0; z.len()], |_, _| 0.0);
        let mut rank = vec![usize::MAX; z.len()];
        for (i, &c) in flow.routes.order.iter().enumerate() {
            rank[c] = i;
        }
        for &c in &flow.routes.order {
            assert!(rank[flow.split[c].main] > rank[c] && rank[flow.split[c].side] > rank[c]);
        }
        let cut = flow.incision(&grid, &z, &vec![0.3; z.len()], 60.0);
        assert!(cut.iter().all(|&v| (0.0..=60.0).contains(&v)) && cut.iter().any(|&v| v > 5.0));
    }

    #[test]
    fn a_bigger_river_is_wider_and_deeper() {
        let (h, w) = section(10.0, 0.002);
        let (deep, wide) = section(500.0, 0.002);
        assert!(deep > h && wide > w && h > 0.3 && w > 8.0);
    }
}
