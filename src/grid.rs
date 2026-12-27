//! Rows of cells from south to north, columns from west to east, in metres.

use crate::noise::Noise;
use rayon::prelude::*;
use std::f64::consts::SQRT_2;
use std::ops::Range;

/// Cells kept around the map, always sea, cut from what is saved.
pub const PAD: usize = 32;

/// Side of the cells on which the processes were tuned, in metres.
const TUNED: f64 = 2000.0;
/// Level of the widest cells that show the climate and the crust as they were
/// tuned. A finer grid leaves both to cells of this level.
pub const WIDE: u32 = 18;

/// Side in metres of a cell of `level`: 2^level cm, as in the game, so that each
/// cell holds exactly four of the level below.
pub fn side(level: u32) -> f64 {
    (1u64 << level) as f64 / 100.0
}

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
    /// A map with its padding, in cells of `level`.
    pub fn padded(east: usize, north: usize, level: u32) -> Self {
        Grid {
            rows: north + 2 * PAD,
            cols: east + 2 * PAD,
            h: side(level),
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

    /// The same ground in cells `times` wider.
    pub fn coarser(&self, times: usize) -> Self {
        assert!(
            [self.rows, self.cols, self.pad]
                .iter()
                .all(|n| n.is_multiple_of(times))
        );
        Grid {
            rows: self.rows / times,
            cols: self.cols / times,
            h: self.h * times as f64,
            pad: self.pad / times,
        }
    }

    /// Cells across one cell of the level `WIDE`.
    pub fn detail(&self) -> usize {
        (side(WIDE) / self.h).max(1.0) as usize
    }

    /// Cells across one tuned cell, not a whole number, and never under 1.
    pub fn fineness(&self) -> f64 {
        (TUNED / self.h).max(1.0)
    }

    /// Steps that go as far as `count` steps did when they were tuned, for what
    /// moves one cell at a time.
    pub fn steps_along(&self, count: usize) -> usize {
        (count as f64 * self.fineness()).round() as usize
    }

    /// The same for what wanders or spreads, and needs the square of it.
    pub fn steps_around(&self, count: usize) -> usize {
        (count as f64 * self.fineness().powi(2)).round() as usize
    }

    /// Cells across about `metres`: a power of two, so that wider cells fit.
    pub fn across(&self, metres: f64) -> usize {
        1 << (metres / self.h).log2().round().max(0.0) as u32
    }

    /// Fine cells inside one cell of `self`, where the fine grid is `times` finer.
    pub fn block(&self, times: usize, c: usize) -> impl Iterator<Item = usize> + use<> {
        let (i, j) = (c / self.cols, c % self.cols);
        let wide = self.cols * times;
        (0..times * times).map(move |k| (i * times + k / times) * wide + j * times + k % times)
    }

    /// Means over the cells of a grid `times` finer.
    pub fn average(&self, times: usize, fine: impl Fn(usize) -> f64 + Sync + Send) -> Vec<f64> {
        let share = 1.0 / (times * times) as f64;
        each(self.cells(), |c| {
            self.block(times, c).map(&fine).sum::<f64>() * share
        })
    }

    /// Values of a grid `times` coarser, read between its cell centres.
    pub fn refine(&self, times: usize, coarse: &[f64]) -> Vec<f64> {
        if times == 1 {
            return coarse.to_vec();
        }
        let from = self.coarser(times);
        self.each(|i, j| {
            let at = (
                (j as f64 + 0.5) / times as f64,
                (i as f64 + 0.5) / times as f64,
            );
            from.between(|c| [coarse[c]], at)[0]
        })
    }

    /// Read values between cell centres. `at` is in cells from the corner.
    pub fn between<const N: usize>(
        &self,
        v: impl Fn(usize) -> [f64; N],
        at: (f64, f64),
    ) -> [f64; N] {
        let split = |v: f64, n: usize| {
            let v = (v - 0.5).clamp(0.0, (n - 1) as f64);
            let i = (v as usize).min(n - 2);
            (i, v - i as f64)
        };
        let ((j, x), (i, y)) = (split(at.0, self.cols), split(at.1, self.rows));
        let c = i * self.cols + j;
        let (a, b) = (v(c), v(c + 1));
        let (d, e) = (v(c + self.cols), v(c + self.cols + 1));
        std::array::from_fn(|k| {
            let south = a[k] * (1.0 - x) + b[k] * x;
            let north = d[k] * (1.0 - x) + e[k] * x;
            south * (1.0 - y) + north * y
        })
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

    /// Whether a cell lies outside the map that is kept.
    pub fn is_padding(&self, c: usize) -> bool {
        let inside = |k: usize, n: usize| (self.pad..n - self.pad).contains(&k);
        !inside(c / self.cols, self.rows) || !inside(c % self.cols, self.cols)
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
        each(self.cells(), |c| self.ring(v, c))
    }

    /// Sum of `v` over the neighbours of one cell.
    pub fn ring(&self, v: &[f64], c: usize) -> f64 {
        let n = self.cols;
        if self.is_edge(c / n, c % n) {
            return self.sides(c).map(|(_, k)| v[k]).sum();
        }
        let (s, h, n) = (&v[c - n - 1..][..3], &v[c - 1..][..3], &v[c + n - 1..][..3]);
        s[0] + s[1] + s[2] + h[0] + h[2] + n[0] + n[1] + n[2]
    }

    /// What one cell receives, when `sent(a, b, k)` goes from `a` to its
    /// neighbour `b` at `AROUND[k]`. Computed where it arrives: storing every
    /// flow costs more than working it out twice.
    pub fn arrives(&self, c: usize, sent: impl Fn(usize, usize, usize) -> f64) -> f64 {
        // The neighbour sees this cell on its opposite side.
        self.sides(c).map(|(k, n)| sent(n, c, 7 - k)).sum()
    }

    /// Neighbours of a cell, with their place in `AROUND`.
    pub fn sides(&self, c: usize) -> impl Iterator<Item = (usize, usize)> + use<> {
        let g = *self;
        let (i, j) = (c / g.cols, c % g.cols);
        (0..8).filter_map(move |k| Some((k, g.near(i, j, AROUND[k])?)))
    }

    /// Cells where something is, and their neighbours, in order.
    pub fn touched(&self, is: impl Fn(usize) -> bool + Sync) -> Vec<usize> {
        // Most of the map holds nothing: only look around what is there.
        self.spans(&is, 1)
            .into_par_iter()
            .flat_map_iter(|runs| runs.into_iter().flatten())
            .filter(|&c| is(c) || self.sides(c).any(|(_, n)| is(n)))
            .collect()
    }

    /// Runs of cells along each row that hold every cell where something is, and
    /// `more` cells around them.
    pub fn spans(&self, is: impl Fn(usize) -> bool + Sync, more: usize) -> Vec<Vec<Range<usize>>> {
        let n = self.cols;
        // Short gaps are not worth a new run.
        let join = |runs: &mut Vec<Range<usize>>, next: Range<usize>| match runs.last_mut() {
            Some(last) if next.start <= last.end + 8 => last.end = last.end.max(next.end),
            _ => runs.push(next),
        };
        let own = |i: usize| {
            let mut runs = Vec::new();
            for j in (0..n).filter(|j| is(i * n + j)) {
                join(&mut runs, j.saturating_sub(more)..(j + more + 1).min(n));
            }
            runs
        };
        let own: Vec<_> = (0..self.rows).into_par_iter().map(own).collect();
        let near = |i: usize| {
            let rows = &own[i.saturating_sub(more)..(i + more + 1).min(self.rows)];
            let mut all: Vec<_> = rows.iter().flatten().cloned().collect();
            all.sort_unstable_by_key(|r| r.start);
            let mut runs = Vec::new();
            all.into_iter().for_each(|r| join(&mut runs, r));
            runs.iter()
                .map(|r| i * n + r.start..i * n + r.end)
                .collect()
        };
        (0..self.rows).into_par_iter().map(near).collect()
    }

    /// Change the values inside `spans`, knowing their index.
    pub fn along<T: Send>(
        &self,
        spans: &[Vec<Range<usize>>],
        v: &mut [T],
        f: impl Fn(usize, &mut T) + Sync,
    ) {
        let rows = v.par_chunks_mut(self.cols).zip(spans).enumerate();
        rows.for_each(|(i, (row, spans))| {
            let first = i * self.cols;
            for span in spans {
                let part = &mut row[span.start - first..span.end - first];
                for (c, v) in span.clone().zip(part) {
                    f(c, v);
                }
            }
        });
    }

    /// Way in metres from each cell to the nearest one of `there`, within a few percent.
    pub fn way_to(&self, there: impl Fn(usize) -> bool) -> Vec<f64> {
        let mut way: Vec<f64> = (0..self.cells())
            .map(|c| if there(c) { 0.0 } else { f64::INFINITY })
            .collect();
        let near = |way: &mut [f64], c: usize| {
            let best = self.sides(c).map(|(k, n)| way[n] + self.reach(k));
            way[c] = best.fold(way[c], f64::min);
        };
        // There and back: each way is made of steps to cells that are known already.
        (0..self.cells()).for_each(|c| near(&mut way, c));
        (0..self.cells()).rev().for_each(|c| near(&mut way, c));
        way
    }

    /// Distance to the neighbour `AROUND[k]`.
    pub fn reach(&self, k: usize) -> f64 {
        let (y, x) = AROUND[k];
        let diagonal = y != 0 && x != 0;
        self.h * if diagonal { SQRT_2 } else { 1.0 }
    }

    /// Slopes to the north and to the east.
    pub fn gradient(&self, z: &[f64]) -> Vec<(f64, f64)> {
        self.each(|i, j| self.slopes(z, i, j))
    }

    /// Slopes of one cell, as in `gradient`.
    pub fn slopes(&self, z: &[f64], i: usize, j: usize) -> (f64, f64) {
        let slope =
            |low: usize, high: usize, cells: usize| (z[high] - z[low]) / (cells as f64 * self.h);
        let c = i * self.cols + j;
        let (south, north) = (i.saturating_sub(1), (i + 1).min(self.rows - 1));
        let (west, east) = (j.saturating_sub(1), (j + 1).min(self.cols - 1));
        (
            slope(south * self.cols + j, north * self.cols + j, north - south),
            slope(c - j + west, c - j + east, east - west),
        )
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plane_survives_a_coarser_grid() {
        let fine = Grid {
            rows: 40,
            cols: 60,
            h: side(WIDE - 1),
            pad: 4,
        };
        let plane = fine.each(|i, j| 3.0 * fine.y(i) - 2.0 * fine.x(j));
        let coarse = fine.coarser(2);
        assert_eq!((fine.detail(), coarse.detail()), (2, 1));
        assert!((coarse.x(5) - (fine.x(10) + fine.x(11)) / 2.0).abs() < 1e-6);
        let back = fine.refine(2, &coarse.average(2, |c| plane[c]));
        for i in 1..39 {
            for j in 1..59 {
                assert!((back[i * 60 + j] - plane[i * 60 + j]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn steps_go_as_far_on_every_grid() {
        let grid = |level| Grid::padded(64, 64, level);
        assert_eq!((side(0), side(17)), (0.01, 1310.72));
        assert_eq!((grid(18).steps_along(5), grid(18).steps_around(4)), (5, 4));
        assert_eq!((grid(17).steps_along(4), grid(17).steps_around(4)), (6, 9));
        let across = [250.0, 1000.0, 8000.0].map(|m| grid(15).across(m));
        assert_eq!(across, [1, 4, 32]);
    }

    #[test]
    fn touched_cells_are_those_within_one_cell() {
        let grid = Grid {
            rows: 5,
            cols: 6,
            h: 1.0,
            pad: 0,
        };
        assert_eq!(grid.touched(|c| c == 0), [0, 1, 6, 7]);
        assert_eq!(grid.touched(|c| c == 14).len(), 9);
    }
}
