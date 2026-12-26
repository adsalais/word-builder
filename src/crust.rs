//! How the crust bends: folds pushed up by compression, and slow sinking or
//! rising under the weight it carries. Metres and years.

use crate::fourier::Fourier;
use crate::grid::{Grid, each};
use rayon::prelude::*;
use std::f64::consts::PI;

/// Largest permanent uplift by thrusting. Elastic folds add to it.
const THICKENING: f64 = 350.0;
/// Largest elastic arch and trough. Folds texture a range, they do not build it.
const ARCH: f64 = 450.0;
const TROUGH: f64 = 150.0;

/// A transform on a larger grid, so that opposite coasts do not meet.
struct Padded {
    fourier: Fourier,
    filter: Vec<f64>,
    rows: usize,
    cols: usize,
}

impl Padded {
    /// `filter` takes the squared wave number in rad/m.
    fn new(grid: &Grid, pad: usize, filter: impl Fn(f64) -> f64 + Sync) -> Self {
        let fourier = Fourier::new(grid.rows + pad, grid.cols + pad);
        let wave = 2.0 * PI / grid.h;
        let filter = fourier.filter(|x, y| filter(wave * wave * (x * x + y * y)));
        Padded {
            fourier,
            filter,
            rows: grid.rows,
            cols: grid.cols,
        }
    }

    fn apply(&self, z: &[f64]) -> Vec<f64> {
        let wide = self.fourier.cols;
        let mut large = vec![0.0; self.fourier.rows * wide];
        let rows = large.par_chunks_mut(wide).zip(z.par_chunks(self.cols));
        rows.for_each(|(row, z)| row[..self.cols].copy_from_slice(z));
        let large = self.fourier.apply(&large, &self.filter);
        let mut out = vec![0.0; self.rows * self.cols];
        let rows = out.par_chunks_mut(self.cols).zip(large.par_chunks(wide));
        rows.for_each(|(out, row)| out.copy_from_slice(&row[..self.cols]));
        out
    }
}

/// Reduced elastic plate under compression. Folds and the bending of the crust
/// are many kilometres wide, so both are worked out on cells of the tuned grid.
pub struct Folding {
    ground: Grid,
    /// Directions of compression: east, mixed, north.
    along: [Vec<f64>; 3],
    curvature: [Vec<f64>; 3],
    mask: Vec<f64>,
    weakness: Vec<f64>,
    stress: [Vec<f64>; 3],
    /// Elastic height, and the part that became permanent.
    height: Vec<f64>,
    plastic: Vec<f64>,
    far: Padded,
    near: Fourier,
    stiff: Vec<f64>,
    soft: Vec<f64>,
}

impl Folding {
    /// `normal` is the direction across the nearest plate boundary.
    pub fn new(ground: &Grid, normal: &[(f64, f64)], rock: &[f64], mask: &[f64]) -> Self {
        let times = ground.detail();
        let grid = &ground.coarser(times);
        let n = grid.cells();
        let mean = |f: &(dyn Fn(usize) -> f64 + Sync + Send)| grid.average(times, f);
        let rock = mean(&|c| rock[c]);
        let pad = 2 * (120000.0 / grid.h / 16.0).ceil() as usize * 16;
        let near = Fourier::new(grid.rows, grid.cols);
        let wave = 2.0 * PI / grid.h * 5450.0;
        let spectral =
            |f: &(dyn Fn(f64, f64) -> f64 + Sync)| near.filter(|x, y| f(wave * x, wave * y));
        let bent = |x: f64, y: f64| (x * x + y * y).powi(2);
        Folding {
            along: [
                mean(&|c| normal[c].0 * normal[c].0),
                mean(&|c| normal[c].0 * normal[c].1),
                mean(&|c| normal[c].1 * normal[c].1),
            ],
            curvature: [
                spectral(&|x, _| x * x),
                spectral(&|x, y| 2.0 * x * y),
                spectral(&|_, y| y * y),
            ],
            mask: mean(&|c| mask[c]),
            weakness: each(n, |c| (0.78 + 1.35 * (rock[c] - 1.0)).clamp(0.15, 1.65)),
            stress: std::array::from_fn(|_| vec![0.0; n]),
            height: vec![0.0; n],
            plastic: vec![0.0; n],
            far: Padded::new(grid, pad, |k2| (-0.5 * 85000f64.powi(2) * k2).exp()),
            stiff: spectral(&|x, y| 1.0 / (1.0 + 0.62 * bent(x, y))),
            soft: spectral(&|x, y| 1.0 / (1.0 + 0.19 * bent(x, y))),
            near,
            ground: *ground,
        }
    }

    /// Vertical motion of one epoch under a load of uplift on the surface `z`,
    /// and the height that became permanent.
    pub fn advance(&mut self, load: &[f64], z: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let times = self.ground.detail();
        let grid = self.ground.coarser(times);
        let (load, z) = (
            grid.average(times, |c| load[c]),
            grid.average(times, |c| z[c]),
        );
        let n = z.len();
        // Compression acts on the curvature of the deformed plate, with a small
        // contribution from surface loading and erosion.
        let top = self
            .near
            .forward(&each(n, |c| self.height[c] + 0.22 * z[c]));
        let mut bending = vec![0.0; n];
        for axis in 0..3 {
            let far = self.far.apply(&each(n, |c| load[c] * self.along[axis][c]));
            crate::grid::update(&mut self.stress[axis], |c, s| {
                *s = 0.91 * *s + 0.09 * far[c]
            });
            let shape = self.near.shaped(&top, &self.curvature[axis]);
            crate::grid::update(&mut bending, |c, b| *b += self.stress[axis][c] * shape[c]);
        }
        let pressure = each(n, |c| (self.stress[0][c] + self.stress[2][c]).max(0.0));
        // Implicit fourth-order bending, buoyant restoration, bounded strain.
        let push = each(n, |c| {
            let force = 0.55 * bending[c] * self.weakness[c] / (0.6 + pressure[c]);
            0.94 * self.height[c] + ARCH * (force / ARCH).tanh()
        });
        let push = self.near.forward(&push);
        let [stiff, soft] = [&self.stiff, &self.soft].map(|f| self.near.shaped(&push, f));
        let cells = each(n, |c| {
            let trial = stiff[c] + (soft[c] - stiff[c]) * self.weakness[c] / 1.65;
            let limit = if trial < 0.0 { TROUGH } else { ARCH };
            let trial = limit * (trial / limit).tanh();
            let change = 30.0 * ((trial - self.height[c]) / 30.0).tanh() * self.mask[c];
            // When compression pushes an arch past yield, part of its shortening
            // becomes permanent. It moves between the two without adding uplift.
            let yields = 0.4 * (410.0 - 155.0 * self.weakness[c]);
            let height = self.height[c] + change;
            let transfer = 0.32 * (height - yields).max(0.0) * pressure[c] / (0.5 + pressure[c])
                // Stacked thrusts harden. Each metre leaves less room for the next.
                * (1.0 - self.plastic[c] / THICKENING).max(0.0);
            (change, height - transfer, transfer)
        });
        crate::grid::update(&mut self.height, |c, v| *v = cells[c].1);
        crate::grid::update(&mut self.plastic, |c, v| *v += cells[c].2);
        let fine = |part: &dyn Fn(usize) -> f64| {
            let coarse: Vec<f64> = (0..n).map(part).collect();
            self.ground.refine(times, &coarse)
        };
        (fine(&|c| cells[c].0), fine(&|c| cells[c].2))
    }
}

const MANTLE: f64 = 3300.0;
pub const ROCK: f64 = 2700.0 / MANTLE;
/// The glaciers count ice as water.
pub const WATER: f64 = 1000.0 / MANTLE;
/// Flexural parameter, for an elastic thickness near 20 km.
const LENGTH: f64 = 35000.0;
/// Mantle relaxation time.
const DELAY: f64 = 4000.0;

/// Thin elastic plate over a viscous mantle, unloaded beyond the map. Solved
/// once for the whole map, so that neighbouring regions share one border.
pub struct Flexure {
    ground: Grid,
    plate: Padded,
}

impl Flexure {
    pub fn new(ground: &Grid) -> Self {
        let grid = &ground.coarser(ground.detail());
        // Six flexural parameters keep opposite coasts apart.
        let pad = 2 * (6.0 * LENGTH / grid.h).ceil() as usize;
        Flexure {
            ground: *ground,
            plate: Padded::new(grid, pad, |k2| 1.0 / (1.0 + LENGTH.powi(4) * k2 * k2)),
        }
    }

    /// Motion during `years` towards the balance of a load, in metres of mantle.
    pub fn change(&self, before: &[f64], load: &[f64], years: f64) -> Vec<f64> {
        let times = self.ground.detail();
        let wide = self.ground.coarser(times).average(times, |c| load[c]);
        let sunk = self.ground.refine(times, &self.plate.apply(&wide));
        let part = -(-years / DELAY).exp_m1();
        each(load.len(), |c| part * (-sunk[c] - before[c]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_load_sinks_the_crust_around_it() {
        let grid = Grid {
            rows: 60,
            cols: 80,
            h: 8000.0,
            pad: 0,
        };
        let load = grid.each(|i, j| {
            if i.abs_diff(30) < 12 && j.abs_diff(40) < 12 {
                1000.0
            } else {
                0.0
            }
        });
        let flexure = Flexure::new(&grid);
        let still = vec![0.0; grid.cells()];
        let after = flexure.change(&still, &load, 1e6);
        assert!(after[30 * 80 + 40] < -900.0 && after[30 * 80 + 53] < -100.0);
        assert!(after[0].abs() < 5.0);
        let half = flexure.change(&still, &load, DELAY * 2f64.ln());
        assert!((half[30 * 80 + 40] / after[30 * 80 + 40] - 0.5).abs() < 1e-9);
    }
}
