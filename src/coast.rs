//! Waves on the shore, and what settles in shallow water. Thicknesses in metres.

use crate::flood::{connected, spread};
use crate::grid::{Grid, each, update};

/// Strength of the waves, 0 to 1: open water up the wind, in eight directions.
pub fn waves(grid: &Grid, z: &[f64], sea: &[bool]) -> Vec<f64> {
    // The same prevailing winds as the rain, blowing east, north, west and south.
    const WINDS: [f64; 4] = [0.38, 0.155, 0.26, 0.205];
    let deep = each(z.len(), |c| (-z[c] / 25.0).clamp(0.0, 1.0).sqrt());
    let mut energy = vec![0.0; z.len()];
    for (turn, wind) in WINDS.iter().enumerate() {
        let across = turn % 2 == 0;
        let (lanes, steps) = if across {
            (grid.rows, grid.cols)
        } else {
            (grid.cols, grid.rows)
        };
        for (diagonal, part) in [(false, 0.65), (true, 0.35)] {
            let length = grid.h
                * if diagonal {
                    std::f64::consts::SQRT_2
                } else {
                    1.0
                };
            let mut fetch = vec![0f64; lanes];
            for step in 0..steps {
                if diagonal {
                    fetch.copy_within(..lanes - 1, 1);
                    fetch[0] = 0.0;
                }
                for (lane, fetch) in fetch.iter_mut().enumerate() {
                    let c = grid.turned(turn, lane, step);
                    energy[c] -= wind * part * (-*fetch / 42000.0).exp_m1();
                    *fetch = if sea[c] {
                        *fetch + length * deep[c]
                    } else {
                        0.0
                    };
                }
            }
        }
    }
    energy.iter().map(|v| v.clamp(0.0, 1.0)).collect()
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
    pub years: f64,
}

impl Shelf<'_> {
    /// Settle sediment on `stock`. Returns what settled, and the volume lost to
    /// the deep sea.
    pub fn settle(&self, grid: &Grid, stock: &mut [f64]) -> (Vec<f64>, f64) {
        const LIMIT: f64 = 12.0;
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
        // Shallow water that must stay open fills only up to a submerged ceiling.
        let room = grid.each(|i, j| {
            let c = i * grid.cols + j;
            if !sea[c] || grid.is_edge(i, j) {
                return 0.0;
            }
            let ceiling = if self.open[c] { -0.30 } else { 0.65 };
            (ceiling - self.rock[c] - stock[c]).clamp(0.0, LIMIT)
        });
        // Sediment spreads towards shallow water.
        let weight = each(n, |c| wet[c] * (0.15 + 0.85 * (-depth[c] / 35.0).exp()));
        let total = grid.around(&weight);
        let mut settled = vec![0.0; n];
        let wander = grid.detail().pow(2);
        let steps = 5 * wander + 1;
        for step in 0..steps {
            let last = step == steps - 1;
            let amount = each(n, |c| {
                let trap = (0.22 + 0.43 * (-depth[c] / 20.0).exp()) * (1.0 - 0.65 * self.waves[c])
                    / wander as f64;
                (room[c] - settled[c]).min(load[c] * if last { 1.0 } else { trap })
            });
            crate::grid::add(&mut settled, &amount);
            update(&mut load, |c, v| *v -= amount[c]);
            if !last {
                let moved = grid.around(&each(n, |c| {
                    if total[c] > 0.0 {
                        load[c] / total[c]
                    } else {
                        0.0
                    }
                }));
                update(&mut load, |c, v| {
                    *v = weight[c] * moved[c] + if total[c] > 0.0 { 0.0 } else { *v };
                });
            }
        }
        self.reopen(grid, stock, &mut settled, &mut load);
        crate::grid::add(stock, &settled);
        (settled, load.iter().sum())
    }

    /// A new bar must not cut water off from the ocean. Take back the bars that
    /// would.
    fn reopen(&self, grid: &Grid, stock: &[f64], settled: &mut [f64], load: &mut [f64]) {
        let n = stock.len();
        let bar = each(n, |c| {
            self.sea[c] && self.rock[c] + stock[c] + settled[c] > 0.0
        });
        let wet = each(n, |c| self.sea[c] && !bar[c]);
        let joined = connected(grid, &wet);
        let cut = each(n, |c| if wet[c] && !joined[c] { 1.0 } else { 0.0 });
        let beside = grid.around(&cut);
        let seeds: Vec<usize> = (0..n).filter(|&c| bar[c] && beside[c] > 0.0).collect();
        if seeds.is_empty() {
            return;
        }
        for (c, _) in spread(grid, &bar, &[seeds])
            .iter()
            .enumerate()
            .filter(|(_, k)| **k > 0)
        {
            load[c] += settled[c];
            settled[c] = 0.0;
        }
    }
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
            years: 2000.0,
        };
        let mut stock = zero.clone();
        let (settled, lost) = shelf.settle(&grid, &mut stock);
        assert!(settled[15 * 40 + 30] > 1.0);
        assert!((settled.iter().sum::<f64>() + lost - 60.0).abs() < 1e-9);
    }
}
