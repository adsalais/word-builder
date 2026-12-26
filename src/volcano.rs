//! Eruptions, and the lava that runs from them. Metres.

use crate::grid::Grid;
use crate::random::Random;
use rayon::prelude::*;
use std::f64::consts::PI;

pub struct Eruption {
    pub at: [f64; 2],
    pub height: f64,
    pub vent: u64,
    pub epoch: u64,
}

impl Eruption {
    /// Add the fresh lava to `pulse`.
    pub fn pour(&self, seed: u64, grid: &Grid, pulse: &mut [f64]) {
        // All pulses at a site share a fissure. Vents move along it.
        let mut site = Random::new(&[seed, 161, self.vent]);
        let angle = site.uniform(0.0, 2.0 * PI);
        let length = site.uniform(13000.0, 23000.0);
        let width = length * site.uniform(0.49, 0.85);
        let collapsed = site.unit() < 0.42;
        let shift = Random::new(&[seed, 162, self.vent, self.epoch]).uniform(-0.6, 0.6);
        let epoch = self.epoch as f64;
        let mut target = 0.0;
        let mut raw = Vec::new();
        let near = |n: usize, at: f64, place: &dyn Fn(usize) -> f64| -> Vec<(usize, f64)> {
            let all = (0..n).map(|k| (k, place(k) - at));
            all.filter(|(_, d)| d.abs() < 50000.0).collect()
        };
        let across = near(grid.cols, self.at[0], &|j| grid.x(j));
        let up = near(grid.rows, self.at[1], &|i| grid.y(i));
        let cells = up.iter().flat_map(|a| across.iter().map(move |b| (a, b)));
        for (&(i, dy), &(j, dx)) in cells {
            let c = i * grid.cols + j;
            let u = (dx * angle.cos() + dy * angle.sin()) / length;
            let v = (dy * angle.cos() - dx * angle.sin()) / width;
            let round = v.atan2(u);
            let r = (u - shift * 0.46).hypot(v + 0.17 * (4.0 * u + angle).sin())
                * (1.0 + 0.14 * (3.0 * round + angle).sin() + 0.09 * (5.0 * round + epoch).cos());
            let mut main = (1.0 - r.powf(1.45)).max(0.0).powi(2);
            if collapsed {
                main *= 1.0 - 0.88 * (-(u / 0.29).powi(2) - (v / 0.34).powi(2)).exp();
            }
            let flank = if u.abs() < 2.0 && v.abs() < 2.0 {
                (-((u - 1.6 * shift) / 0.32).powi(2) - ((v - 0.30 * epoch.cos()) / 0.44).powi(2))
                    .exp()
            } else {
                0.0
            };
            raw.push((c, main + 0.52 * flank));
            target += (1.0 - dx.hypot(dy) / 15000.0).max(0.0) * self.height;
        }
        // The same volume on every grid.
        let total: f64 = raw.iter().map(|v| v.1).sum();
        for (c, v) in raw {
            pulse[c] += v * target / total.max(1e-12);
        }
    }
}

/// Let lava run down before it freezes. It stops on gentle slopes.
pub fn run(grid: &Grid, z: &[f64], mut lava: Vec<f64>) -> Vec<f64> {
    for _ in 0..4 * grid.detail().pow(2) {
        let push = |a: usize, b: usize, k: usize| {
            (z[a] + lava[a] - z[b] - lava[b] - 0.055 * grid.reach(k)).max(0.0) / 16.0
        };
        let cells = grid.touched(|c| lava[c] > 0.0);
        // What leaves each cell, and the part of the push it can afford.
        let leaving: Vec<(f64, f64)> = cells
            .par_iter()
            .map(|&c| {
                if lava[c] == 0.0 {
                    return (0.0, 0.0);
                }
                let total: f64 = grid.sides(c).map(|(k, n)| push(c, n, k)).sum();
                let part = (lava[c] / total.max(1e-12)).min(1.0);
                (total * part, part)
            })
            .collect();
        let mut parts = vec![0.0; z.len()];
        for (&c, leaving) in cells.iter().zip(&leaving) {
            parts[c] = leaving.1;
        }
        let gain: Vec<f64> = cells
            .par_iter()
            .map(|&c| {
                grid.arrives(c, |a, b, k| {
                    if parts[a] > 0.0 {
                        push(a, b, k) * parts[a]
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        for ((&c, leaving), gain) in cells.iter().zip(&leaving).zip(&gain) {
            lava[c] = (lava[c] - leaving.0).max(0.0) + gain;
        }
    }
    lava
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lava_spreads_and_keeps_its_volume() {
        let grid = Grid {
            rows: 60,
            cols: 60,
            h: 2000.0,
            pad: 0,
        };
        let mut pulse = vec![0.0; grid.cells()];
        Eruption {
            at: [60000.0, 60000.0],
            height: 155.0,
            vent: 1,
            epoch: 3,
        }
        .pour(42, &grid, &mut pulse);
        let before: f64 = pulse.iter().sum();
        let peak = pulse.iter().copied().fold(0.0, f64::max);
        assert!(peak > 50.0);
        let steep = grid.each(|i, _| 400.0 * i as f64);
        let after = run(&grid, &steep, pulse);
        assert!((after.iter().sum::<f64>() - before).abs() < 1e-8 * before);
        assert!(after.iter().copied().fold(0.0, f64::max) < peak);
    }
}
