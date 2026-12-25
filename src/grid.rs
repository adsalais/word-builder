//! Rows of cells from south to north, columns from west to east, in metres.

use crate::noise::Noise;
use rayon::prelude::*;

/// Cells kept around the map, always sea, cut from what is saved.
pub const PAD: usize = 32;

/// The eight neighbours as (row, column), in the order fluxes are added.
pub const AROUND: [(isize, isize); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub rows: usize,
    pub cols: usize,
    /// Side of a cell.
    pub h: f64,
    /// Cells outside the map on each side.
    pub pad: usize,
}

impl Grid {
    /// A map with its padding.
    pub fn padded(east: usize, north: usize, h: usize) -> Self {
        Grid {
            rows: north / h + 2 * PAD,
            cols: east / h + 2 * PAD,
            h: h as f64,
            pad: PAD,
        }
    }

    /// The same ground cut `times` finer.
    pub fn finer(&self, times: usize) -> Self {
        Grid {
            rows: self.rows * times,
            cols: self.cols * times,
            h: self.h / times as f64,
            pad: self.pad * times,
        }
    }

    pub fn cells(&self) -> usize {
        self.rows * self.cols
    }

    pub fn x(&self, j: usize) -> f64 {
        (j as f64 + 0.5 - self.pad as f64) * self.h
    }

    pub fn y(&self, i: usize) -> f64 {
        (i as f64 + 0.5 - self.pad as f64) * self.h
    }

    pub fn place(&self, c: usize) -> (f64, f64) {
        (self.x(c % self.cols), self.y(c / self.cols))
    }

    pub fn near(&self, i: usize, j: usize, side: (isize, isize)) -> Option<usize> {
        let (i, j) = (i.wrapping_add_signed(side.0), j.wrapping_add_signed(side.1));
        (i < self.rows && j < self.cols).then(|| i * self.cols + j)
    }

    /// Steps between flat indices for `AROUND`.
    pub fn steps(&self) -> [isize; 8] {
        AROUND.map(|(y, x)| y * self.cols as isize + x)
    }

    /// Cells of the map itself, without the padding.
    pub fn core(&self) -> impl Iterator<Item = usize> + Clone + use<> {
        let g = *self;
        (g.pad..g.rows - g.pad)
            .flat_map(move |i| (g.pad..g.cols - g.pad).map(move |j| i * g.cols + j))
    }

    /// Cell met by a wind after `step` steps along its `lane`. Quarter turns: 0
    /// blows east, 1 north, 2 west, 3 south.
    pub fn turned(&self, turn: usize, lane: usize, step: usize) -> usize {
        let (i, j) = match turn {
            0 => (lane, step),
            1 => (step, self.cols - 1 - lane),
            2 => (self.rows - 1 - lane, self.cols - 1 - step),
            _ => (self.rows - 1 - step, lane),
        };
        i * self.cols + j
    }

    pub fn is_edge(&self, i: usize, j: usize) -> bool {
        i == 0 || j == 0 || i == self.rows - 1 || j == self.cols - 1
    }

    pub fn noise(&self, seed: u64, key: u64, spacing: f64) -> Vec<f64> {
        let noise = Noise::new(seed, key, spacing);
        self.each(|i, j| noise.at(self.x(j), self.y(i)))
    }

    /// One value per cell, computed in parallel by row.
    pub fn each<T: Default + Clone + Send>(&self, f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
        let mut out = vec![T::default(); self.cells()];
        out.par_chunks_mut(self.cols)
            .enumerate()
            .for_each(|(i, row)| {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = f(i, j);
                }
            });
        out
    }

    /// Sum over the eight neighbours, nothing beyond the edge.
    pub fn around(&self, v: &[f64]) -> Vec<f64> {
        self.each(|i, j| {
            AROUND
                .iter()
                .filter_map(|&side| self.near(i, j, side))
                .map(|k| v[k])
                .sum()
        })
    }

    /// What each cell receives, when `sent(a, b, k)` goes from `a` to its
    /// neighbour `b` at `AROUND[k]`. Computed where it arrives: storing every
    /// flow costs more than working it out twice.
    pub fn received(&self, sent: impl Fn(usize, usize, usize) -> f64 + Sync) -> Vec<f64> {
        self.each(|i, j| {
            let c = i * self.cols + j;
            // The neighbour sees this cell on its opposite side.
            (0..8)
                .filter_map(|k| self.near(i, j, AROUND[k]).map(|n| sent(n, c, 7 - k)))
                .sum()
        })
    }

    /// Distance to the neighbour `AROUND[k]`.
    pub fn reach(&self, k: usize) -> f64 {
        self.h * (AROUND[k].0 as f64).hypot(AROUND[k].1 as f64)
    }

    /// Slopes to the north and to the east.
    pub fn gradient(&self, z: &[f64]) -> Vec<(f64, f64)> {
        let slope = |low: usize, high: usize, cells: f64| (z[high] - z[low]) / (cells * self.h);
        self.each(|i, j| {
            let c = i * self.cols + j;
            let (south, north) = (i.saturating_sub(1), (i + 1).min(self.rows - 1));
            let (west, east) = (j.saturating_sub(1), (j + 1).min(self.cols - 1));
            (
                slope(
                    south * self.cols + j,
                    north * self.cols + j,
                    (north - south) as f64,
                ),
                slope(c - j + west, c - j + east, (east - west) as f64),
            )
        })
    }
}

/// One value per index, computed in parallel.
pub fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    (0..n).into_par_iter().with_min_len(4096).map(f).collect()
}

/// Change every value in parallel, knowing its index.
pub fn update<T: Send>(v: &mut [T], f: impl Fn(usize, &mut T) + Sync + Send) {
    v.par_iter_mut()
        .with_min_len(4096)
        .enumerate()
        .for_each(|(c, v)| f(c, v));
}

pub fn add(v: &mut [f64], more: &[f64]) {
    update(v, |c, v| *v += more[c]);
}

/// Smooth step from 0 to 1.
pub fn ramp(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
