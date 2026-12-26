//! Which water belongs together: the open sea, and the hollows inland.

use crate::grid::{Grid, each};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;

/// Spread each group of seeds over the open cells. The first to arrive keeps a
/// cell. 0 stays where nothing arrives, groups count from 1.
pub fn spread(grid: &Grid, open: &[bool], groups: &[Vec<usize>]) -> Vec<u8> {
    let mut label = vec![0u8; open.len()];
    let mut queue = Vec::new();
    for (k, seeds) in groups.iter().enumerate() {
        for &c in seeds {
            if open[c] && label[c] == 0 {
                label[c] = k as u8 + 1;
                queue.push(c);
            }
        }
    }
    let mut next = 0;
    while next < queue.len() {
        let c = queue[next];
        next += 1;
        let (i, j) = (c / grid.cols, c % grid.cols);
        for side in crate::grid::AROUND {
            if let Some(k) = grid.near(i, j, side)
                && open[k]
                && label[k] == 0
            {
                label[k] = label[c];
                queue.push(k);
            }
        }
    }
    label
}

/// Wet cells joined to the edge of the grid.
pub fn connected(grid: &Grid, wet: &[bool]) -> Vec<bool> {
    // Whole runs of wet cells join, row by row. There are far fewer than cells, and
    // all rows are read at once.
    let n = grid.cols;
    let runs: Vec<Vec<Range<usize>>> = wet.par_chunks(n).map(wet_runs).collect();
    let mut first = vec![1];
    first.extend(runs.iter().scan(1, |sum, row| {
        *sum += row.len();
        Some(*sum)
    }));
    // Group 0 is what touches the edge.
    let mut groups = Groups::new(first[runs.len()]);
    for (i, row) in runs.iter().enumerate() {
        let sides = i == 0 || i == grid.rows - 1;
        for (k, run) in row.iter().enumerate() {
            if sides || run.start == 0 || run.end == n {
                groups.unite(0, (first[i] + k) as u32);
            }
        }
        let Some(above) = runs.get(i + 1) else { break };
        let (mut a, mut b) = (0, 0);
        while let (Some(low), Some(high)) = (row.get(a), above.get(b)) {
            // Corners touch as well.
            if low.start <= high.end && high.start <= low.end {
                groups.unite((first[i] + a) as u32, (first[i + 1] + b) as u32);
            }
            if low.end < high.end { a += 1 } else { b += 1 }
        }
    }
    let joined: Vec<bool> = (0..first[runs.len()] as u32)
        .map(|k| groups.find(k) == 0)
        .collect();
    let mut out = vec![false; wet.len()];
    out.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
        for (k, run) in runs[i].iter().enumerate() {
            row[run.clone()].fill(joined[first[i] + k]);
        }
    });
    out
}

/// Runs of wet cells in one row.
fn wet_runs(row: &[bool]) -> Vec<Range<usize>> {
    let mut runs = Vec::new();
    let mut at = 0;
    while let Some(start) = row[at..].iter().position(|&v| v) {
        let start = at + start;
        let end = row[start..].iter().position(|&v| !v);
        at = end.map_or(row.len(), |k| start + k);
        runs.push(start..at);
    }
    runs
}

/// Groups that join one after the other. Each has the number of its first member.
pub struct Groups(Vec<u32>);

impl Groups {
    pub fn new(count: usize) -> Self {
        Groups((0..count as u32).collect())
    }

    pub fn find(&mut self, mut a: u32) -> u32 {
        while self.0[a as usize] != a {
            let above = self.0[self.0[a as usize] as usize];
            self.0[a as usize] = above;
            a = above;
        }
        a
    }

    /// `low` and `high` lead their groups.
    pub fn join(&mut self, low: u32, high: u32) {
        self.0[high as usize] = low;
    }

    fn unite(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        self.join(a.min(b), a.max(b));
    }
}

/// Cells below zero joined to the edge. Inland basins are land.
pub fn ocean(grid: &Grid, z: &[f64]) -> Vec<bool> {
    connected(grid, &each(z.len(), |c| z[c] <= 0.0))
}

/// Lowest level of the sea that floods each cell, between `low` and `high`.
/// `low` where it is lower still, infinite where it is higher.
pub fn flooded(grid: &Grid, z: &[f64], low: f64, high: f64) -> Vec<f64> {
    let deep = connected(grid, &each(z.len(), |c| z[c] <= low));
    let mut level = each(z.len(), |c| if deep[c] { low } else { f64::INFINITY });
    let mut heap = BinaryHeap::new();
    // Bits of positive heights sort like the heights.
    let key = |v: f64, c: usize| Reverse(((v - low).to_bits(), v.to_bits(), c));
    let shore = |c: &usize| !deep[*c] && z[*c] <= high && grid.sides(*c).any(|(_, k)| deep[k]);
    for c in (0..z.len())
        .into_par_iter()
        .filter(shore)
        .collect::<Vec<_>>()
    {
        level[c] = z[c].max(low);
        heap.push(key(level[c], c));
    }
    while let Some(Reverse((_, v, c))) = heap.pop() {
        for (_, k) in grid.sides(c) {
            if level[k] == f64::INFINITY && z[k] <= high {
                level[k] = z[k].max(f64::from_bits(v));
                heap.push(key(level[k], k));
            }
        }
    }
    level
}

/// The ocean without the bays whose way out is shallower than `sill`. Shallow
/// water belongs to whichever deep part is nearest.
pub fn ocean_beyond(grid: &Grid, z: &[f64], sill: f64) -> Vec<bool> {
    let open = connected(grid, &each(z.len(), |c| z[c] <= -sill));
    let cells = |f: &dyn Fn(usize) -> bool| (0..z.len()).filter(|&c| f(c)).collect::<Vec<_>>();
    let groups = [cells(&|c| open[c]), cells(&|c| z[c] <= -sill && !open[c])];
    let water: Vec<bool> = z.iter().map(|&v| v <= 0.0).collect();
    spread(grid, &water, &groups)
        .iter()
        .map(|&k| k == 1)
        .collect()
}

/// Groups of touching cells.
pub fn basins(grid: &Grid, inside: &[bool]) -> Vec<Vec<usize>> {
    let mut left = inside.to_vec();
    let mut out = Vec::new();
    for first in 0..inside.len() {
        if !left[first] {
            continue;
        }
        left[first] = false;
        let mut group = vec![first];
        let mut next = 0;
        while next < group.len() {
            let c = group[next];
            next += 1;
            for side in crate::grid::AROUND {
                if let Some(k) = grid.near(c / grid.cols, c % grid.cols, side)
                    && left[k]
                {
                    left[k] = false;
                    group.push(k);
                }
            }
        }
        out.push(group);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_join_as_cells_do() {
        let grid = Grid {
            rows: 40,
            cols: 50,
            h: 1.0,
            pad: 0,
        };
        for density in [3, 4, 5, 6] {
            let wet = grid.each(|i, j| (i * 7919 + j * 104729 + i * j * 31) % 10 < density);
            let edge = (0..wet.len()).filter(|c| grid.is_edge(c / 50, c % 50));
            let cells = spread(&grid, &wet, &[edge.collect()]);
            let cells: Vec<bool> = cells.iter().map(|&k| k == 1).collect();
            assert_eq!(connected(&grid, &wet), cells);
        }
    }

    #[test]
    fn a_shallow_strait_does_not_open_a_deep_bay() {
        let grid = Grid {
            rows: 5,
            cols: 9,
            h: 1.0,
            pad: 0,
        };
        let mut z = vec![50.0; 45];
        for c in (0..45).filter(|c| grid.is_edge(c / 9, c % 9)) {
            z[c] = -500.0;
        }
        for j in 1..8 {
            z[2 * 9 + j] = -500.0;
        }
        z[2 * 9 + 2] = -10.0;
        z[2 * 9 + 6] = -10.0;
        let bay = 2 * 9 + 4;
        assert!(ocean(&grid, &z)[bay]);
        // The strait opens when the sea stands above its floor.
        let level = flooded(&grid, &z, -50.0, 50.0);
        assert_eq!((level[0], level[bay], level[9 + 1]), (-50.0, -10.0, 50.0));
        assert!(!ocean_beyond(&grid, &z, 200.0)[bay]);
        assert_eq!(
            basins(&grid, &z.iter().map(|&v| v > 0.0).collect::<Vec<_>>()).len(),
            2
        );
    }
}
