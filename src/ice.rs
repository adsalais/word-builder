//! Glaciers: snow, flow, scouring and the rubble they leave. Water equivalent
//! metres.

use crate::grid::{AROUND, Grid, each, update};

/// Years in one step.
pub const WINDOW: f64 = 50.0;

pub struct Ice {
    pub depth: Vec<f64>,
    /// Rubble carried by the ice.
    pub debris: Vec<f64>,
    pub peak: Vec<f64>,
    /// Rock and soil taken since the start.
    pub wear: Vec<f64>,
}

/// What one step did to the ground.
#[derive(Clone, Copy, Default)]
pub struct Work {
    /// Water left for the rivers, per year.
    pub runoff: f64,
    pub lifted: f64,
    pub cut: f64,
    pub released: f64,
}

#[derive(Clone, Copy, Default)]
struct Cell {
    ice: f64,
    debris: f64,
    moving: f64,
    carried: f64,
    /// Sum of the drops to the lower neighbours.
    drops: f64,
    work: Work,
}

impl Ice {
    pub fn new(cells: usize) -> Self {
        let zero = || vec![0.0; cells];
        Ice {
            depth: zero(),
            debris: zero(),
            peak: zero(),
            wear: zero(),
        }
    }

    /// `temp` is at sea level, `loose` the soil over the rock, `runoff` the
    /// water per year that may fall as snow.
    pub fn step(
        &mut self,
        grid: &Grid,
        z: &[f64],
        dry: &[bool],
        temp: &[f64],
        runoff: &[f64],
        loose: &[f64],
    ) -> Vec<Work> {
        let h = grid.h;
        let fresh = each(z.len(), |c| {
            let temp = temp[c] - 0.0065 * z[c].max(0.0);
            if !dry[c] {
                return (0.0, 0.0, 0.0);
            }
            let snow = runoff[c] * WINDOW * ((1.0 - temp) / 3.0).clamp(0.0, 1.0);
            let ice = self.depth[c] + snow;
            let melt = ice.min(0.65 * WINDOW * temp.max(0.0));
            (ice - melt, snow, melt)
        });
        let cells = grid.each(|i, j| {
            let c = i * grid.cols + j;
            let (ice, snow, melt) = fresh[c];
            let (mut drops, mut steep, mut side) = (0.0, 0.0, 0f64);
            for (k, &neighbour) in AROUND.iter().enumerate() {
                let Some(n) = grid.near(i, j, neighbour) else {
                    continue;
                };
                let drop = (z[c] + ice - z[n] - fresh[n].0).max(0.0);
                drops += drop;
                steep += (drop / grid.reach(k)).powi(2);
                // A higher flank in contact with moving ice is scoured toward the
                // lower bed. The cross-section is never prescribed.
                let relief = (z[c] - z[n]).max(0.0);
                let contact = ((fresh[n].0 - relief) / 40.0).clamp(0.0, 1.0);
                side = side.max(contact * relief / grid.reach(k));
            }
            let speed = (steep.sqrt() * 6.0).min(1.0);
            let share = (WINDOW * 15.0 / h).min(0.75) * speed * (ice / 40.0).clamp(0.0, 1.0);
            let mobile = speed * (ice / 70.0).clamp(0.0, 1.0);
            let removal = if dry[c] {
                (WINDOW * (0.012 * mobile + 0.17 * side).min(0.06)).min(0.01 * h)
            } else {
                0.0
            };
            let lifted = loose[c].min(removal);
            let debris = self.debris[c] + removal;
            // A cell gives at most a sixteenth of the drops around it.
            let moving = (ice * share).min(drops / 16.0);
            let carried = if ice > 0.0 {
                debris * moving / ice
            } else {
                0.0
            };
            let work = Work {
                runoff: (runoff[c] + (melt - snow) / WINDOW).max(0.0),
                lifted,
                cut: removal - lifted,
                released: 0.0,
            };
            Cell {
                ice,
                debris,
                moving,
                carried,
                drops,
                work,
            }
        });
        update(&mut self.wear, |c, v| {
            *v += cells[c].work.lifted + cells[c].work.cut
        });
        update(&mut self.peak, |c, v| *v = v.max(cells[c].ice));
        // Each lower neighbour gets a part in proportion to its drop.
        let spread = |amount: fn(&Cell) -> f64| {
            grid.received(|a, b, _| {
                let from = &cells[a];
                if from.moving == 0.0 {
                    return 0.0;
                }
                let drop = (z[a] + from.ice - z[b] - cells[b].ice).max(0.0);
                amount(from) * drop / from.drops
            })
        };
        let (ice, debris) = (spread(|c| c.moving), spread(|c| c.carried));
        update(&mut self.depth, |c, v| {
            // Ice that reaches water breaks off and leaves.
            *v = if dry[c] {
                cells[c].ice - cells[c].moving + ice[c]
            } else {
                0.0
            };
        });
        update(&mut self.debris, |c, v| {
            *v = cells[c].debris - cells[c].carried + debris[c]
        });
        let mut work: Vec<Work> = cells.iter().map(|c| c.work).collect();
        update(&mut work, |c, w| {
            let most = self.debris[c].min(0.02 * h * WINDOW / 25.0);
            w.released = most * (1.0 - self.depth[c] / 30.0).clamp(0.0, 1.0);
        });
        update(&mut self.debris, |c, v| *v -= work[c].released);
        work
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cold_summit_grows_a_glacier_that_keeps_its_rubble_in_balance() {
        let grid = Grid {
            rows: 40,
            cols: 40,
            h: 2000.0,
            pad: 0,
        };
        let z = grid.each(|i, j| 2500.0 - 120.0 * (i as f64 - 20.0).hypot(j as f64 - 20.0));
        let dry: Vec<bool> = z.iter().map(|&v| v > 0.0).collect();
        let mut ice = Ice::new(z.len());
        let mut left = 0.0;
        for _ in 0..20 {
            let work = ice.step(&grid, &z, &dry, &[8.0; 1600], &[1.0; 1600], &[2.0; 1600]);
            left += work.iter().map(|w| w.released).sum::<f64>();
        }
        assert!(ice.depth[20 * 40 + 20] > 50.0 && ice.depth[5 * 40 + 20] == 0.0);
        let wear: f64 = ice.wear.iter().sum();
        assert!(wear > 0.0);
        assert!((wear - left - ice.debris.iter().sum::<f64>()).abs() < 1e-7 * wear);
    }
}
