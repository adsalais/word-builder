//! Which water belongs together: the open sea, and the hollows inland.

use crate::grid::{Grid, each};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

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

fn edge(grid: &Grid) -> Vec<usize> {
    (0..grid.cells())
        .filter(|c| grid.is_edge(c / grid.cols, c % grid.cols))
        .collect()
}

/// Wet cells joined to the edge of the grid.
pub fn connected(grid: &Grid, wet: &[bool]) -> Vec<bool> {
    spread(grid, wet, &[edge(grid)])
        .iter()
        .map(|&k| k == 1)
        .collect()
}

/// Cells below zero joined to the edge. Inland basins are land.
pub fn ocean(grid: &Grid, z: &[f64]) -> Vec<bool> {
    connected(grid, &z.iter().map(|&v| v <= 0.0).collect::<Vec<_>>())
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
    let open = connected(grid, &z.iter().map(|&v| v <= -sill).collect::<Vec<_>>());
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
    fn a_shallow_strait_does_not_open_a_deep_bay() {
        let grid = Grid {
            rows: 5,
            cols: 9,
            h: 1.0,
            pad: 0,
        };
        let mut z = vec![50.0; 45];
        for c in edge(&grid) {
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
