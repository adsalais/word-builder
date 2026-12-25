//! Rockfalls, landslides and creeping soil, and the water held in the ground.

use crate::grid::{AROUND, Grid, each, update};

/// Depths moved since the start of a call.
pub struct Moved {
    pub falls: Vec<f64>,
    pub slides: Vec<f64>,
    pub creep: Vec<f64>,
    pub received: Vec<f64>,
}

/// What one cell can lose on each side during one pass.
#[derive(Clone, Copy, Default)]
struct Ground {
    failure: f64,
    friction: f64,
    creep: f64,
    bare: f64,
    soil: f64,
}

impl Ground {
    /// Rubble, sliding soil and creeping soil that go down one side.
    fn sends(&self, drop: f64, reach: f64, h: f64) -> [f64; 3] {
        let over = |slope: f64| (drop - reach * slope).max(0.0);
        let rubble = self.bare * (h * 0.012).min(over(self.failure) * 0.36);
        let slip = self.soil.min(over(self.friction) * 0.55 / 8.0);
        let drift = (self.soil - slip).min(drop * self.creep / 8.0);
        [rubble, slip, drift]
    }
}

/// Move rubble and soil down to stable slopes. `wet` is how soaked the ground is.
pub fn gravity(
    grid: &Grid,
    z: &mut [f64],
    stock: &mut [f64],
    rock: &[f64],
    wet: &[f64],
    level: f64,
) -> Moved {
    let zero = || vec![0.0; z.len()];
    let mut moved = Moved {
        falls: zero(),
        slides: zero(),
        creep: zero(),
        received: zero(),
    };
    let wander = grid.detail().pow(2) as f64;
    for _ in 0..3 {
        let grounds = each(z.len(), |c| {
            if z[c] <= level {
                return Ground::default();
            }
            Ground {
                // Thresholds at the scale of the grid, not angles of rock faces.
                failure: (0.43 - 0.14 * (rock[c] - 1.0) - 0.10 * wet[c]).clamp(0.21, 0.56),
                friction: (0.33 - 0.21 * wet[c]).clamp(0.12, 0.33),
                creep: (0.006 + 0.012 * wet[c]) * wander,
                // Each of eight faces can spend at most one eighth of each budget.
                bare: (-stock[c] / 8.0).exp() / 8.0,
                soil: stock[c] / 8.0,
            }
        });
        let sent = |a: usize, b: usize, k: usize| {
            grounds[a].sends((z[a] - z[b]).max(0.0), grid.reach(k), grid.h)
        };
        let sums = grid.each(|i, j| {
            let c = i * grid.cols + j;
            let mut sums = [0.0; 3];
            for (k, &side) in AROUND.iter().enumerate() {
                if let Some(n) = grid.near(i, j, side) {
                    let part = sent(c, n, k);
                    (0..3).for_each(|m| sums[m] += part[m]);
                }
            }
            sums
        });
        let gain = grid.received(|a, b, k| sent(a, b, k).iter().sum());
        update(stock, |c, v| {
            *v = (*v + gain[c] - sums[c][1] - sums[c][2]).max(0.0)
        });
        update(z, |c, v| {
            *v += gain[c] - sums[c][0] - sums[c][1] - sums[c][2]
        });
        update(&mut moved.falls, |c, v| *v += sums[c][0]);
        update(&mut moved.slides, |c, v| *v += sums[c][1]);
        update(&mut moved.creep, |c, v| *v += sums[c][2]);
        crate::grid::add(&mut moved.received, &gain);
    }
    moved
}

/// Water the ground can hold, in metres.
pub fn capacity(perm: f64) -> f64 {
    50.0 + 175.0 * perm
}

/// One layer of ground water flowing to the sea and to springs. Takes what
/// seeps from `runoff`, returns what the springs give, per year.
pub fn aquifer(
    grid: &Grid,
    z: &[f64],
    sea: &[bool],
    runoff: &mut [f64],
    perm: &[f64],
    stock: &mut [f64],
    years: f64,
) -> Vec<f64> {
    let seeping = each(z.len(), |c| {
        if sea[c] {
            return 0.0;
        }
        (runoff[c] * years * (0.08 + 0.45 * perm[c])).min(120.0 + 240.0 * perm[c])
    });
    crate::grid::add(stock, &seeping);
    for _ in 0..4 * grid.detail().pow(2) {
        let head = |c: usize| {
            if sea[c] {
                0.0
            } else {
                z[c] + (stock[c] - capacity(perm[c])) / 0.22
            }
        };
        let most = |c: usize| if sea[c] { 0.0 } else { 0.24 * stock[c] };
        // From a cell to the next one north or east, negative the other way.
        let flux = |a: usize, b: usize| {
            let mobility = 0.012 + 0.04 * perm[a].min(perm[b]);
            ((head(a) - head(b)) * mobility).clamp(-most(b), most(a))
        };
        let change = grid.each(|i, j| {
            let c = i * grid.cols + j;
            let side = |y, x| grid.near(i, j, (y, x));
            let out = [side(1, 0), side(0, 1)]
                .into_iter()
                .flatten()
                .map(|n| flux(c, n));
            let into = [side(-1, 0), side(0, -1)]
                .into_iter()
                .flatten()
                .map(|n| flux(n, c));
            into.sum::<f64>() - out.sum::<f64>()
        });
        crate::grid::add(stock, &change);
    }
    let springs = each(z.len(), |c| {
        let room = capacity(perm[c]);
        if sea[c] {
            stock[c]
        } else {
            (stock[c] - room).max(0.0) + stock[c].min(room) * (0.13 + 0.44 * perm[c])
        }
    });
    update(stock, |c, v| *v -= springs[c]);
    update(runoff, |c, v| *v += (springs[c] - seeping[c]) / years);
    springs.iter().map(|v| v / years).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cliff_falls_and_nothing_is_lost() {
        let grid = Grid {
            rows: 20,
            cols: 20,
            h: 100.0,
            pad: 0,
        };
        let mut z = grid.each(|_, j| if j < 10 { 400.0 } else { 10.0 });
        let mut stock = vec![1.0; 400];
        let before: f64 = z.iter().sum();
        let moved = gravity(&grid, &mut z, &mut stock, &[1.0; 400], &[0.5; 400], 0.0);
        assert!((z.iter().sum::<f64>() - before).abs() < 1e-6);
        let loose = 400.0 + moved.falls.iter().sum::<f64>();
        assert!((stock.iter().sum::<f64>() - loose).abs() < 1e-6);
        assert!(z[5 * 20 + 9] < 399.0 && z[5 * 20 + 10] > 11.0);
    }

    #[test]
    fn ground_water_keeps_its_balance() {
        let grid = Grid {
            rows: 20,
            cols: 20,
            h: 1000.0,
            pad: 0,
        };
        let z = grid.each(|i, _| 30.0 * i as f64 - 60.0);
        let sea: Vec<bool> = z.iter().map(|&v| v < 0.0).collect();
        let (mut runoff, mut stock) = (vec![0.5; 400], vec![20.0; 400]);
        let springs = aquifer(
            &grid,
            &z,
            &sea,
            &mut runoff,
            &[0.4; 400],
            &mut stock,
            2000.0,
        );
        let water = runoff.iter().sum::<f64>() * 2000.0 + stock.iter().sum::<f64>();
        assert!((water - 400.0 * (0.5 * 2000.0 + 20.0)).abs() < 1e-6);
        assert!(springs.iter().all(|&v| v >= 0.0) && stock.iter().all(|&v| v >= 0.0));
    }
}
