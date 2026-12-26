//! Waves on the shore, and what settles in shallow water. Thicknesses in metres.

use crate::flood::{basins, connected};
use crate::grid::{AROUND, Grid, each, ramp, update};
use crate::reefs::way;
use crate::rivers::luck;
use crate::towers::highest;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f64::consts::SQRT_2;

/// Strength of the waves, 0 to 1: open water up the wind, in eight directions.
pub fn waves(grid: &Grid, z: &[f64], sea: &[bool]) -> Vec<f64> {
    // The same prevailing winds as the rain, blowing east, north, west and south.
    const WINDS: [f64; 4] = [0.38, 0.155, 0.26, 0.205];
    let deep = each(z.len(), |c| (-z[c] / 25.0).clamp(0.0, 1.0).sqrt());
    let sweep = |turn: usize, diagonal: bool| {
        let (lanes, steps) = if turn.is_multiple_of(2) {
            (grid.rows, grid.cols)
        } else {
            (grid.cols, grid.rows)
        };
        let part = WINDS[turn] * if diagonal { 0.35 } else { 0.65 };
        let length = grid.h * if diagonal { SQRT_2 } else { 1.0 };
        let mut fetch = vec![0f64; lanes];
        let mut energy = vec![0.0; z.len()];
        for step in 0..steps {
            if diagonal {
                fetch.copy_within(..lanes - 1, 1);
                fetch[0] = 0.0;
            }
            for (lane, fetch) in fetch.iter_mut().enumerate() {
                let c = grid.turned(turn, lane, step);
                if *fetch > 0.0 {
                    energy[c] = part * (-*fetch / 42000.0).exp_m1();
                }
                *fetch = if sea[c] {
                    *fetch + length * deep[c]
                } else {
                    0.0
                };
            }
        }
        energy
    };
    let winds: Vec<Vec<f64>> = (0..8)
        .into_par_iter()
        .map(|k| sweep(k / 2, k % 2 == 1))
        .collect();
    each(z.len(), |c| {
        winds.iter().fold(0.0, |v, w| v - w[c]).clamp(0.0, 1.0)
    })
}

/// What the sea does with the sediment of one epoch.
pub struct Shelf<'a> {
    pub rock: &'a [f64],
    pub sea: &'a [bool],
    /// Water that must stay open: the outer ocean and the mouths of big rivers.
    pub open: &'a [bool],
    /// Sediment brought by rivers, and rock worn from the shore by waves.
    pub river: &'a [f64],
    pub worn: &'a [f64],
    pub waves: &'a [f64],
    /// What mangroves and corals leave of the waves.
    pub force: &'a [f64],
    /// Rivers in m3/s.
    pub flow: &'a [f64],
    /// Height that new land reaches above the sea, at the mouth of a river.
    pub plain: &'a [f64],
    /// Height at which drifting sediment stops: above the sea in calm water only.
    pub top: &'a [f64],
    /// Hard coasts fall steeply into the sea. Only large rivers gain land there.
    pub steep: &'a [bool],
    pub years: f64,
}

impl Shelf<'_> {
    /// Settle sediment on `stock`. Returns what settled, and the volume lost to
    /// the deep sea.
    pub fn settle(&self, grid: &Grid, stock: &mut [f64]) -> (Vec<f64>, f64) {
        /// Most that settles in one go, in metres.
        const LIMIT: f64 = 20.0;
        let n = stock.len();
        let sea = self.sea;
        let wet = each(n, |c| if sea[c] { 1.0 } else { 0.0 });
        // Debris from worn coastal rock enters the sea cells beside it.
        let shares = grid.around(&wet);
        let debris = grid.around(&each(n, |c| self.worn[c] / shares[c].max(1.0)));
        let depth = each(n, |c| (-self.rock[c] - stock[c]).max(0.0));
        // Waves stir the bottom, less where it is deep.
        let stirred = each(n, |c| {
            if !sea[c] {
                return 0.0;
            }
            let force = 0.025 * self.years * self.waves[c] * (-depth[c] / 12.0).exp();
            (-stock[c] * (-force).exp_m1()).min(LIMIT)
        });
        update(stock, |c, v| *v -= stirred[c]);
        let mut load = each(n, |c| self.river[c] + wet[c] * debris[c] + stirred[c]);
        let brought: f64 = load.iter().sum();
        let delta = self.deltas(grid, stock, &mut load);
        crate::grid::add(stock, &delta);
        // Shallow water that must stay open fills only up to a submerged ceiling.
        let room = grid.each(|i, j| {
            let c = i * grid.cols + j;
            if !sea[c] || grid.is_edge(i, j) {
                return 0.0;
            }
            let ceiling = if self.open[c] { -0.30 } else { self.top[c] };
            let ceiling = ceiling.min(self.top[c]);
            (ceiling - self.rock[c] - stock[c]).clamp(0.0, LIMIT)
        });
        // Sediment spreads towards shallow water.
        let weight = each(n, |c| wet[c] * (0.15 + 0.85 * (-depth[c] / 35.0).exp()));
        let total = grid.around(&weight);
        let mut settled = vec![0.0; n];
        let wander = grid.detail().pow(2);
        let steps = 5 * wander + 1;
        // Part of the load that each step leaves behind.
        let trap = each(n, |c| {
            (0.22 + 0.43 * (-depth[c] / 20.0).exp()) * (1.0 - 0.65 * self.waves[c]) / wander as f64
        });
        let mut leaving = vec![0.0; n];
        // Most of the map is too far from any sediment. Less than a millimetre
        // stays in suspension, and leaves with what is lost.
        let spans = grid.spans(|c| load[c] > 1e-3, steps);
        for step in 0..steps {
            let last = step == steps - 1;
            let rows = settled
                .par_chunks_mut(grid.cols)
                .zip(load.par_chunks_mut(grid.cols))
                .zip(leaving.par_chunks_mut(grid.cols))
                .zip(&spans);
            rows.for_each(|(((settled, load), leaving), spans)| {
                for c in spans.iter().cloned().flatten() {
                    let j = c % grid.cols;
                    let part = if last { 1.0 } else { trap[c] };
                    let amount = (room[c] - settled[j]).min(load[j] * part);
                    settled[j] += amount;
                    load[j] -= amount;
                    leaving[j] = if total[c] > 0.0 {
                        load[j] / total[c]
                    } else {
                        0.0
                    };
                }
            });
            if !last {
                grid.along(&spans, &mut load, |c, v| {
                    let kept = if total[c] > 0.0 { 0.0 } else { *v };
                    *v = weight[c] * grid.ring(&leaving, c) + kept;
                });
            }
        }
        update(stock, |c, v| *v -= delta[c]);
        crate::grid::add(&mut settled, &delta);
        self.reopen(grid, stock, &mut settled);
        crate::grid::add(stock, &settled);
        let lost = brought - settled.iter().sum::<f64>();
        (settled, lost)
    }

    /// Rivers fill the sea from their mouth outwards, and gain land. Takes what
    /// they lay down from `load`.
    fn deltas(&self, grid: &Grid, stock: &[f64], load: &mut [f64]) -> Vec<f64> {
        /// Least load of a river that builds land, in m over 1 km2.
        const LEAST: f64 = 60.0;
        /// Least flow of that river in m3/s, on a flat and on a steep coast.
        const FLAT: f64 = 4.0;
        const STEEP: f64 = 15.0;
        /// Deepest water that it fills, and farthest from the mouth, in metres.
        const DEEP: f64 = 90.0;
        const FAR: f64 = 70000.0;
        let cell = grid.h * grid.h / 1e6;
        let mut out = vec![0.0; stock.len()];
        let mut mouths: Vec<usize> = (0..stock.len())
            .filter(|&c| self.sea[c] && self.river[c] * cell > LEAST)
            // Small rivers gain no land, and a larger one is needed where the sea is
            // rough or deep.
            .filter(|&c| {
                let least = if self.steep[c] { STEEP } else { FLAT };
                self.flow[c] > least * (1.0 + 2.0 * self.force[c])
            })
            .collect();
        mouths.sort_by(|&a, &b| self.river[b].total_cmp(&self.river[a]).then(a.cmp(&b)));
        let mut seen = vec![usize::MAX; stock.len()];
        for (number, &mouth) in mouths.iter().enumerate() {
            // Waves carry away what an open coast receives.
            let share = 0.7 * (1.0 - 0.6 * self.force[mouth]);
            let mut left = share * self.river[mouth];
            load[mouth] -= left;
            let mut near = BinaryHeap::from([Reverse((0u64, mouth))]);
            while let Some(Reverse((far, c))) = near.pop() {
                if seen[c] == number || left <= 0.0 {
                    continue;
                }
                seen[c] = number;
                let room = (self.plain[c] - self.rock[c] - stock[c] - out[c]).max(0.0);
                let laid = room.min(left);
                out[c] += laid;
                left -= laid;
                for side in AROUND {
                    let Some(k) = grid.near(c / grid.cols, c % grid.cols, side) else {
                        continue;
                    };
                    let depth = -self.rock[k] - stock[k];
                    let ocean = self.open[k] && self.river[k] == 0.0;
                    let (i, j) = (k / grid.cols, k % grid.cols);
                    if !self.sea[k] || ocean || depth > DEEP || grid.is_edge(i, j) {
                        continue;
                    }
                    // Arms of the river push out here and there.
                    let step = grid.h * (side.0 as f64).hypot(side.1 as f64);
                    let step = step * (0.4 + 1.6 * luck(c, k)) * (1.0 + depth.max(0.0) / 40.0);
                    let far = far + step as u64;
                    if seen[k] != number && far < FAR as u64 {
                        near.push(Reverse((far, k)));
                    }
                }
            }
            load[mouth] += left;
        }
        out
    }

    /// New land may close a lagoon, but not a bay. Those get a channel back to
    /// the ocean, by the shortest way.
    fn reopen(&self, grid: &Grid, stock: &[f64], settled: &mut [f64]) {
        /// Largest lagoon, in m2.
        const LAGOON: f64 = 150e6;
        let n = stock.len();
        let bar = each(n, |c| {
            self.sea[c] && self.rock[c] + stock[c] + settled[c] > 0.0
        });
        let wet = each(n, |c| self.sea[c] && !bar[c]);
        let joined = connected(grid, &wet);
        let cut = each(n, |c| wet[c] && !joined[c]);
        let mut bays = basins(grid, &cut);
        bays.retain(|b| b.len() as f64 * grid.h * grid.h > LAGOON);
        if bays.is_empty() {
            return;
        }
        // Ways from the ocean over the new land.
        const NONE: usize = usize::MAX;
        let mut from = vec![NONE; n];
        let mut rank = vec![NONE; n];
        let mut queue: Vec<usize> = (0..n).filter(|&c| joined[c]).collect();
        queue.iter().for_each(|&c| from[c] = c);
        let mut next = 0;
        while next < queue.len() {
            let c = queue[next];
            rank[c] = next;
            next += 1;
            for side in AROUND {
                if let Some(k) = grid.near(c / grid.cols, c % grid.cols, side)
                    && self.sea[k]
                    && from[k] == NONE
                {
                    from[k] = c;
                    queue.push(k);
                }
            }
        }
        for bay in bays {
            let mut c = *bay.iter().min_by_key(|&&c| rank[c]).unwrap();
            while from[c] != NONE && from[c] != c {
                if bar[c] {
                    settled[c] = 0.0;
                }
                c = from[c];
            }
        }
    }
}

/// Waves eat the foot of the slopes back to where the ground stands high, and leave
/// a cliff over a flat floor. `force` is their strength on a shore, `ease` how soft
/// its rock is. Returns the new sea floor.
pub fn cliffs(
    grid: &Grid,
    z: &[f64],
    sea: &[bool],
    force: impl Fn(usize) -> f64 + Sync + Send,
    ease: &[f64],
) -> Vec<(usize, f64)> {
    /// Farthest that they reach into the softest slope, in metres.
    const REACH: f64 = 1100.0;
    /// Ground must rise this high within that way. Plains have no cliffs.
    const RISE: f64 = 32.0;
    let near = (REACH / grid.h).ceil() as usize;
    let shore = way(grid, |c| sea[c]);
    let high = highest(z, grid.cols, near);
    let eaten = each(z.len(), |c| {
        if sea[c] || shore[c] as f64 > REACH + grid.h || high[c] < RISE {
            return false;
        }
        let force = force(c);
        // Hard rock holds a high wall. Soft rock slumps when it is higher.
        let wall = 14.0 + 60.0 * (1.2 - ease[c]).clamp(0.0, 1.0);
        let reach = REACH * (0.35 + 0.65 * ease[c].min(1.0)) * ramp((force - 0.1) / 0.4);
        z[c] < wall && shore[c] as f64 <= reach
    });
    // Only what the sea can reach.
    let wet = connected(grid, &each(z.len(), |c| sea[c] || eaten[c]));
    (0..z.len())
        .filter(|&c| eaten[c] && wet[c])
        .map(|c| (c, -1.5 - 2.5 * (1.0 - shore[c] as f64 / REACH).max(0.0)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_river_builds_a_delta_and_nothing_is_lost() {
        let grid = Grid {
            rows: 30,
            cols: 40,
            h: 2000.0,
            pad: 0,
        };
        let rock = grid.each(|_, j| {
            if j > 30 {
                20.0
            } else {
                1.5 * (j as f64 - 31.0)
            }
        });
        let sea: Vec<bool> = rock.iter().map(|&v| v < 0.0).collect();
        let zero = vec![0.0; rock.len()];
        let mut river = zero.clone();
        river[15 * 40 + 30] = 60.0;
        let waves = waves(&grid, &rock, &sea);
        assert!(waves[15 * 40 + 29] > 0.1 && waves[15 * 40 + 36] == 0.0);
        let shelf = Shelf {
            rock: &rock,
            sea: &sea,
            open: &vec![false; rock.len()],
            river: &river,
            worn: &zero,
            waves: &waves,
            force: &waves,
            flow: &vec![9.0; rock.len()],
            plain: &vec![0.8; rock.len()],
            top: &vec![0.8; rock.len()],
            steep: &vec![false; rock.len()],
            years: 2000.0,
        };
        let mut stock = zero.clone();
        let (settled, lost) = shelf.settle(&grid, &mut stock);
        assert!(settled[15 * 40 + 30] > 1.0);
        assert!((settled.iter().sum::<f64>() + lost - 60.0).abs() < 1e-9);

        // A big river gains land from the sea, around its mouth.
        let big: Vec<f64> = river.iter().map(|v| v * 50.0).collect();
        let shelf = Shelf {
            river: &big,
            ..shelf
        };
        let mut stock = zero.clone();
        let (settled, lost) = shelf.settle(&grid, &mut stock);
        let land = |i: usize, j: usize| rock[i * 40 + j] + stock[i * 40 + j] > 0.0;
        let gained = |i: usize| (0..=30).filter(|&j| land(i, j)).count();
        assert!((13..18).map(gained).sum::<usize>() > 15 && gained(2) == 0);
        assert!((settled.iter().sum::<f64>() + lost - 3000.0).abs() < 1e-6);
    }

    #[test]
    fn waves_leave_a_cliff_under_a_hill_and_spare_a_plain() {
        let grid = Grid {
            rows: 40,
            cols: 60,
            h: 250.0,
            pad: 0,
        };
        // A slope in the south, a plain in the north.
        let z = grid.each(|i, j| match j as f64 - 20.0 {
            _ if grid.is_edge(i, j) => -30.0,
            x if x < 0.0 => 2.0 * x - 1.0,
            x if i < 20 => 6.0 + 12.0 * x,
            _ => 2.0,
        });
        let sea: Vec<bool> = z.iter().map(|&v| v < 0.0).collect();
        let cut = |ease: f64| cliffs(&grid, &z, &sea, |_| 0.6, &vec![ease; z.len()]);
        let row = |v: &[(usize, f64)], i: usize| v.iter().filter(|c| c.0 / 60 == i).count();
        let (hard, soft) = (cut(0.35), cut(1.0));
        assert!(row(&hard, 10) >= 2 && row(&hard, 32) == 0);
        assert!(row(&soft, 10) >= 1 && row(&soft, 32) == 0);
        assert!(hard.iter().all(|v| v.1 < 0.0));
        assert!(cliffs(&grid, &z, &sea, |_| 0.0, &vec![0.6; z.len()]).is_empty());
    }

    #[test]
    fn new_land_closes_lagoons_but_not_bays() {
        let grid = Grid {
            rows: 40,
            cols: 60,
            h: 1000.0,
            pad: 0,
        };
        // Land with a bay and a cove, both filled across their mouth.
        let rock = grid.each(|i, j| {
            let water = j > 40 || (5..25).contains(&i) && j > 15 || (30..33).contains(&i) && j > 30;
            if water || grid.is_edge(i, j) {
                -5.0
            } else {
                9.0
            }
        });
        let sea: Vec<bool> = rock.iter().map(|&v| v < 0.0).collect();
        let zero = vec![0.0; rock.len()];
        let shelf = Shelf {
            rock: &rock,
            sea: &sea,
            open: &vec![false; rock.len()],
            river: &zero,
            worn: &zero,
            waves: &zero,
            force: &zero,
            flow: &zero,
            plain: &vec![0.8; rock.len()],
            top: &vec![0.8; rock.len()],
            steep: &vec![false; rock.len()],
            years: 2000.0,
        };
        let mut settled = grid.each(|_, j| if (36..40).contains(&j) { 5.8 } else { 0.0 });
        let laid = settled.iter().sum::<f64>();
        shelf.reopen(&grid, &zero, &mut settled);
        let wet = each(rock.len(), |c| rock[c] + settled[c] < 0.0);
        let joined = connected(&grid, &wet);
        assert!(joined[15 * 60 + 20] && !joined[31 * 60 + 33]);
        // The channel is narrow: most of the new land stays.
        assert!(settled.iter().sum::<f64>() > 0.9 * laid);
    }
}
