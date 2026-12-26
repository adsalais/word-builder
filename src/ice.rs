//! Glaciers: snow, flow, scouring and the rubble they leave. Water equivalent
//! metres.

use crate::grid::{Grid, each};
use crate::zones;
use rayon::prelude::*;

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

/// What one step did to the ground of one cell.
pub struct Work {
    pub cell: usize,
    /// Water given to the rivers per year, negative where snow stays.
    pub water: f64,
    pub lifted: f64,
    pub cut: f64,
    pub released: f64,
}

/// Ice about to leave a cell.
#[derive(Clone, Copy, Default)]
struct Leaving {
    ice: f64,
    debris: f64,
    /// Sum of the drops to the lower neighbours.
    drops: f64,
}

/// Snow that falls and ice that can melt in a year, in metres of water. `runoff`
/// is the water that may fall as snow, `temp` is at sea level.
pub fn balance(runoff: f64, temp: f64, z: f64) -> (f64, f64) {
    let temp = temp - zones::LAPSE * z.max(0.0);
    (
        runoff * ((1.0 - temp) / 3.0).clamp(0.0, 1.0),
        0.65 * temp.max(0.0),
    )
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
    /// water per year that may fall as snow. Returns the cells the ice touches.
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
            if !dry[c] {
                return (0.0, 0.0);
            }
            let (snow, melt) = balance(runoff[c], temp[c], z[c]);
            let snow = WINDOW * snow;
            let ice = self.depth[c] + snow;
            let melt = ice.min(WINDOW * melt);
            (ice - melt, melt - snow)
        });
        // Most of the map has no ice.
        let cells =
            grid.touched(|c| fresh[c].0 > 0.0 || self.depth[c] > 0.0 || self.debris[c] > 0.0);
        let moves: Vec<(Leaving, Work)> = cells
            .par_iter()
            .map(|&c| {
                let ice = fresh[c].0;
                let (mut drops, mut steep, mut side) = (0.0, 0.0, 0f64);
                for (k, n) in grid.sides(c) {
                    let drop = (z[c] + ice - z[n] - fresh[n].0).max(0.0);
                    drops += drop;
                    steep += (drop / grid.reach(k)).powi(2);
                    // A higher flank in contact with moving ice is scoured toward
                    // the lower bed. The cross-section is never prescribed.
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
                // A cell gives at most a sixteenth of the drops around it.
                let moving = (ice * share).min(drops / 16.0);
                let part = if ice > 0.0 { moving / ice } else { 0.0 };
                let leaving = Leaving {
                    ice: moving,
                    debris: (self.debris[c] + removal) * part,
                    drops,
                };
                let work = Work {
                    cell: c,
                    water: fresh[c].1 / WINDOW,
                    lifted,
                    cut: removal - lifted,
                    released: 0.0,
                };
                (leaving, work)
            })
            .collect();
        let mut leaving = vec![Leaving::default(); z.len()];
        for (from, work) in &moves {
            leaving[work.cell] = *from;
        }
        // Each lower neighbour gets a part in proportion to its drop.
        let arriving: Vec<(f64, f64)> = cells
            .par_iter()
            .map(|&c| {
                let (mut ice, mut debris) = (0.0, 0.0);
                for (_, n) in grid.sides(c).filter(|&(_, n)| leaving[n].ice > 0.0) {
                    let drop = (z[n] + fresh[n].0 - z[c] - fresh[c].0).max(0.0);
                    let part = drop / leaving[n].drops;
                    ice += leaving[n].ice * part;
                    debris += leaving[n].debris * part;
                }
                (ice, debris)
            })
            .collect();
        let mut done = Vec::with_capacity(cells.len());
        for ((from, mut work), (ice, debris)) in moves.into_iter().zip(arriving) {
            let c = work.cell;
            let removal = work.lifted + work.cut;
            self.wear[c] += removal;
            self.peak[c] = self.peak[c].max(fresh[c].0);
            // Ice that reaches water breaks off and leaves.
            self.depth[c] = if dry[c] {
                fresh[c].0 - from.ice + ice
            } else {
                0.0
            };
            let carried = self.debris[c] + removal - from.debris + debris;
            let most = carried.min(0.02 * h * WINDOW / 25.0);
            work.released = most * (1.0 - self.depth[c] / 30.0).clamp(0.0, 1.0);
            self.debris[c] = carried - work.released;
            done.push(work);
        }
        done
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
