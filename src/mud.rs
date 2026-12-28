//! How muddy the water is, from clear mountain streams to the dark rivers of the plains.
//!
//! A river takes up mud on its way: more where the ground is soft and deep, and low. Water
//! that comes from the mountains is clear, and clouds little by little as it goes down.
//! A lake lets the mud sink, the larger the better, and what flows out of it is clearer
//! again. Off the mouths of rivers mud clouds the lakes and the sea.

use crate::grid::{Grid, ramp};
use rayon::prelude::*;

/// Mud of the open sea, and the least of any river.
const SEA: f32 = 0.04;
/// Heights in metres under which rivers are as muddy as the ground lets them, and above which clear.
const LOW: f64 = 100.0;
const HIGH: f64 = 1700.0;
/// A river has taken on two thirds of the mud of the land it crosses after so many metres.
const TAKEN: f64 = 50_000.0;
/// A lake of this many km2 keeps half of the mud that comes in.
const SETTLED: f64 = 250.0;
/// Reach in metres of the cloud off a mouth, times the root of the flow in m3/s, and the furthest.
const CLOUD: f64 = 1300.0;
const FURTHEST: f64 = 25_000.0;
/// Part of the mud of the land beside that waves stir up along a shore, and how much of it is
/// left one cell further out.
const STIRRED: f32 = 0.45;
const LEFT: f32 = 0.72;
/// Cells of the largest island that gives none.
const ISLET: usize = 150;
/// The least river in m3/s that makes one.
const MOUTH: f32 = 0.5;

/// What the water runs over, for each cell.
pub struct Ground<'a> {
    pub grid: &'a Grid,
    /// Surface of the ground or of the water.
    pub top: &'a [f32],
    pub wet: &'a [bool],
    pub sea: &'a [bool],
    pub flow: &'a [f32],
    pub soil: &'a [f32],
    /// How hard the rock is, from 0 to 1.
    pub hard: &'a (dyn Fn(usize) -> f32 + Sync),
    /// Next cell on the way of a river.
    pub next: &'a (dyn Fn(usize) -> Option<usize> + Sync),
}

impl Ground<'_> {
    /// Mud that a river has if it only knows the land around the cell.
    fn own(&self, c: usize) -> f32 {
        let low = 1.0 - ramp((self.top[c] as f64 - LOW) / (HIGH - LOW)) as f32;
        let deep = self.soil[c].max(0.0) / (self.soil[c].max(0.0) + 1.5);
        SEA + (1.0 - SEA) * low * (0.3 + 0.7 * deep) * (1.0 - 0.6 * (self.hard)(c))
    }

    /// Number of the lake each cell lies in, or none, and the cells of each lake.
    fn lakes(&self) -> (Vec<u32>, Vec<Vec<u32>>) {
        let mut lake = vec![u32::MAX; self.top.len()];
        let mut all: Vec<Vec<u32>> = Vec::new();
        for c in 0..lake.len() {
            if !self.wet[c] || self.sea[c] || lake[c] != u32::MAX {
                continue;
            }
            let number = all.len() as u32;
            let mut cells = vec![c as u32];
            lake[c] = number;
            let mut k = 0;
            while k < cells.len() {
                for (_, n) in self.grid.sides(cells[k] as usize) {
                    if self.wet[n] && !self.sea[n] && lake[n] == u32::MAX {
                        lake[n] = number;
                        cells.push(n as u32);
                    }
                }
                k += 1;
            }
            all.push(cells);
        }
        (lake, all)
    }

    /// Mud in the water of each cell, from 0 (clear) to 1. Dry cells hold that of the river
    /// that crosses them, and those along a shore that of the water beside.
    pub fn mud(&self) -> Vec<f32> {
        let n = self.top.len();
        let (lake, lakes) = self.lakes();
        let next: Vec<u32> = (0..n)
            .into_par_iter()
            .map(|c| if self.wet[c] { None } else { (self.next)(c) }.map_or(u32::MAX, |d| d as u32))
            .collect();
        // Down the land: rivers and lakes from the highest on. At the same height the lakes
        // come last, as they take what arrives.
        let mut order: Vec<u32> = (0..n as u32)
            .filter(|&c| !self.wet[c as usize])
            .chain(lakes.iter().map(|cells| cells[0]))
            .collect();
        order.par_sort_by(|&a, &b| {
            let (a, b) = (a as usize, b as usize);
            let high = self.top[b].total_cmp(&self.top[a]);
            high.then(self.wet[a].cmp(&self.wet[b])).then(a.cmp(&b))
        });
        let mut mud = vec![0f32; n];
        let mut still = vec![SEA; lakes.len()];
        // Twice: some rivers leave a lake at the height of its surface, before it is known.
        for _ in 0..2 {
            // Water that has arrived, and mud in it.
            let mut came = vec![[0f32; 2]; n];
            let mut filled = vec![[0f32; 2]; lakes.len()];
            for &c in &order {
                let c = c as usize;
                if self.wet[c] {
                    let k = lake[c] as usize;
                    let [water, load] = filled[k];
                    let around = self.own(c);
                    let mean = if water > 0.0 { load / water } else { around };
                    let area = lakes[k].len() as f64 * (self.grid.h / 1000.0).powi(2);
                    let kept = 1.0 / (1.0 + (area / SETTLED).sqrt()) as f32;
                    still[k] = SEA.max((0.5 * mean + 0.5 * around) * kept);
                    continue;
                }
                let own = self.own(c);
                let [water, load] = came[c];
                // What did not come by a river came out of the lake beside, or from the slopes.
                let missing = (self.flow[c] - water).max(0.0);
                let beside = self.grid.sides(c).map(|(_, n)| lake[n]);
                let beside = beside.filter(|&k| k != u32::MAX).min();
                let from = beside.map_or(own, |k| still[k as usize]);
                let all = water + missing;
                let mixed = if all > 0.0 {
                    (load + missing * from) / all
                } else {
                    own
                };
                let taken = 1.0 - (-self.grid.h / TAKEN).exp() as f32;
                mud[c] = mixed + (own - mixed) * taken;
                if next[c] != u32::MAX {
                    let d = next[c] as usize;
                    let into = match lake[d] {
                        u32::MAX => &mut came[d],
                        k => &mut filled[k as usize],
                    };
                    into[0] += self.flow[c];
                    into[1] += self.flow[c] * mud[c];
                }
            }
        }
        let base = |c: usize| {
            if lake[c] == u32::MAX {
                SEA
            } else {
                still[lake[c] as usize]
            }
        };
        for c in (0..n).filter(|&c| self.wet[c]) {
            mud[c] = base(c);
        }
        self.stir(&mut mud);
        self.cloud(&next, &mut mud);
        self.soften(&base, &mut mud);
        mud
    }

    /// Whether each cell is dry and lies on more than `ISLET` cells of land. Reefs and islets
    /// have no mud to give.
    fn large(&self) -> Vec<bool> {
        let mut large = vec![false; self.wet.len()];
        let mut seen = self.wet.to_vec();
        for c in 0..seen.len() {
            if seen[c] {
                continue;
            }
            seen[c] = true;
            let mut cells = vec![c];
            let mut k = 0;
            while k < cells.len() {
                for (_, n) in self.grid.sides(cells[k]) {
                    if !seen[n] {
                        seen[n] = true;
                        cells.push(n);
                    }
                }
                k += 1;
            }
            if cells.len() > ISLET {
                cells.iter().for_each(|&c| large[c] = true);
            }
        }
        large
    }

    /// Mud that waves take from the land along the shores.
    fn stir(&self, mud: &mut [f32]) {
        let large = self.large();
        let shore = |c: usize| self.grid.sides(c).any(|(_, n)| large[n]);
        let mut edge: Vec<(usize, f32)> = (0..mud.len())
            .filter(|&c| self.wet[c] && shore(c))
            .map(|c| {
                let land = self.grid.sides(c).filter(|&(_, n)| large[n]);
                (
                    c,
                    STIRRED * land.map(|(_, n)| self.own(n)).fold(0.0, f32::max),
                )
            })
            .collect();
        while !edge.is_empty() {
            let mut next = Vec::new();
            for (c, v) in edge {
                if v <= mud[c] {
                    continue;
                }
                mud[c] = v;
                let water = self.grid.sides(c).filter(|&(_, n)| self.wet[n]);
                next.extend(water.map(|(_, n)| (n, v * LEFT)));
            }
            edge = next;
        }
    }

    /// The clouds off the mouths, through water only.
    fn cloud(&self, next: &[u32], mud: &mut [f32]) {
        let cols = self.grid.cols;
        let mut seen = vec![u32::MAX; mud.len()];
        for c in (0..mud.len()).filter(|&c| next[c] != u32::MAX && self.flow[c] >= MOUTH) {
            let mouth = next[c] as usize;
            if !self.wet[mouth] {
                continue;
            }
            let reach = (CLOUD * (self.flow[c] as f64).sqrt()).min(FURTHEST) / self.grid.h;
            let far = |k: usize| {
                let across = (k % cols) as f64 - (mouth % cols) as f64;
                let up = (k / cols) as f64 - (mouth / cols) as f64;
                across.hypot(up) / reach
            };
            let mut open = vec![mouth];
            seen[mouth] = c as u32;
            while let Some(k) = open.pop() {
                let left = (1.0 - far(k)).max(0.0) as f32;
                mud[k] = mud[k].max(mud[c] * left * (0.6 + 0.4 * left));
                for (_, n) in self.grid.sides(k) {
                    if self.wet[n] && seen[n] != c as u32 && far(n) < 1.0 {
                        seen[n] = c as u32;
                        open.push(n);
                    }
                }
            }
        }
    }

    /// Let the clouds run into each other, and give the shores the mud of their water.
    fn soften(&self, base: &(dyn Fn(usize) -> f32 + Sync), mud: &mut Vec<f32>) {
        for _ in 0..6 {
            let old = &*mud;
            *mud = (0..old.len())
                .into_par_iter()
                .map(|c| {
                    if !self.wet[c] {
                        return old[c];
                    }
                    let near = self.grid.sides(c).filter(|&(_, n)| self.wet[n]);
                    let (sum, count) =
                        near.fold((old[c], 1.0), |(s, k), (_, n)| (s + old[n], k + 1.0));
                    (sum / count).max(base(c))
                })
                .collect();
        }
        let mut known = self.wet.to_vec();
        for _ in 0..3 {
            let (old, was) = (&*mud, &known);
            let new: Vec<(f32, bool)> = (0..old.len())
                .into_par_iter()
                .map(|c| {
                    if was[c] {
                        return (old[c], true);
                    }
                    let near = self.grid.sides(c).filter(|&(_, n)| was[n]);
                    let (sum, count) =
                        near.fold((0.0, 0.0), |(s, k), (_, n)| (s + old[n], k + 1.0));
                    if count > 0.0 {
                        (sum / count, true)
                    } else {
                        (old[c], false)
                    }
                })
                .collect();
            (*mud, known) = new.into_iter().unzip();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A river runs east down a valley into a lake, and out of it into the sea.
    #[test]
    fn rivers_cloud_as_they_go_down_and_lakes_clear_them() {
        let (rows, cols) = (31, 240);
        let grid = Grid {
            rows,
            cols,
            h: 1311.0,
            pad: 0,
        };
        let (mid, n) = (15, rows * cols);
        let lake = 120..150;
        let sea: Vec<bool> = (0..n).map(|c| c % cols >= 200).collect();
        let in_lake = |c: usize| lake.contains(&(c % cols)) && (c / cols).abs_diff(mid) < 12;
        let wet: Vec<bool> = (0..n).map(|c| sea[c] || in_lake(c)).collect();
        let level = |j: usize| {
            if j < 120 {
                2400.0 - 17.0 * j as f32
            } else {
                200.0 - (j - 120) as f32
            }
        };
        let top: Vec<f32> = (0..n)
            .map(|c| {
                if sea[c] {
                    0.0
                } else if in_lake(c) {
                    200.0
                } else {
                    level(c % cols).min(if c % cols >= 120 { 160.0 } else { 9e9 })
                        + 9.0 * (c / cols).abs_diff(mid) as f32
                }
            })
            .collect();
        let flow: Vec<f32> = (0..n)
            .map(|c| if c / cols == mid { 60.0 } else { 0.01 })
            .collect();
        let soil = vec![4.0; n];
        let next = |c: usize| (c / cols == mid && c % cols + 1 < cols).then_some(c + 1);
        let ground = Ground {
            grid: &grid,
            top: &top,
            wet: &wet,
            sea: &sea,
            flow: &flow,
            soil: &soil,
            hard: &|_| 0.2,
            next: &next,
        };
        let mud = ground.mud();
        let at = |j: usize| mud[mid * cols + j];
        assert!(mud.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(at(5) < 0.08, "a clear mountain stream: {}", at(5));
        assert!(
            at(60) > at(5) && at(115) > 1.5 * at(60),
            "{} {} {}",
            at(5),
            at(60),
            at(115)
        );
        assert!(
            at(121) > 1.2 * at(135),
            "a cloud off the mouth: {} {}",
            at(121),
            at(135)
        );
        assert!(
            at(153) < at(115),
            "clearer out of the lake: {} {}",
            at(153),
            at(115)
        );
        assert!(
            at(201) > 2.0 * at(238),
            "a cloud in the sea: {} {}",
            at(201),
            at(238)
        );
        // A shore has the mud of its water.
        let shore = (mid + 13) * cols + 135;
        assert!((mud[shore] - mud[shore - 2 * cols]).abs() < 0.05);
    }
}
