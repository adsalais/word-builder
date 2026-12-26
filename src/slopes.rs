//! Rockfalls, landslides and creeping soil, and the water held in the ground.

use crate::grid::{AROUND, Grid, each, update};
use crate::plants;
use rayon::prelude::*;

/// Depths moved in one cell since the start of a call.
#[derive(Clone, Copy, Default)]
pub struct Moved {
    pub falls: f64,
    pub slides: f64,
    pub creep: f64,
    pub received: f64,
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
    /// Rubble, sliding soil and creeping soil that go down one side. `most` is the
    /// rubble that one bare face can lose.
    #[inline(always)]
    fn sends(&self, drop: f64, reach: f64, most: f64) -> [f64; 3] {
        let over = |slope: f64| (drop - reach * slope).max(0.0);
        let rubble = self.bare * most.min(over(self.failure) * 0.36);
        let slip = self.soil.min(over(self.friction) * 0.55 / 8.0);
        let drift = (self.soil - slip).min(drop * self.creep / 8.0);
        [rubble, slip, drift]
    }
}

/// What the size of the cells changes on a slope.
pub struct Slopes {
    /// Steepness of the slopes that hold. Wide cells even out rock faces.
    pub steep: f64,
    /// Creep of the soil.
    pub creep: f64,
}

/// Move rubble and soil down to stable slopes. `wet` is how soaked the ground is,
/// `cover` how many plants hold it. Adds what moves to `moved`, which may be empty.
#[allow(clippy::too_many_arguments)]
pub fn gravity(
    grid: &Grid,
    z: &mut Vec<f64>,
    stock: &mut Vec<f64>,
    rock: &[f64],
    wet: &[f64],
    level: f64,
    slopes: &Slopes,
    cover: impl Fn(usize) -> f64 + Sync,
    moved: &mut [Moved],
) {
    const BAND: usize = 16;
    let n = grid.cols;
    let reach: [f64; 8] = std::array::from_fn(|k| grid.reach(k));
    let most = grid.h * 0.012;
    let (mut lower, mut thinner) = (vec![0.0; z.len()], vec![0.0; z.len()]);
    for _ in 0..3 {
        let (height, soil): (&[f64], &[f64]) = (z, stock);
        let ground = |c: usize| {
            if height[c] <= level {
                return Ground::default();
            }
            let cover = cover(c);
            Ground {
                // Thresholds at the scale of the grid, not angles of rock faces.
                failure: slopes.steep
                    * (0.43 - 0.14 * (rock[c] - 1.0) - 0.10 * wet[c]).clamp(0.21, 0.56),
                friction: slopes.steep
                    * ((0.33 - 0.21 * wet[c]).clamp(0.12, 0.33) + plants::grip(cover)).max(0.1),
                creep: (0.006 + 0.012 * wet[c]) * slopes.creep * plants::creep(cover),
                // Each of eight faces can spend at most one eighth of each budget.
                bare: (-soil[c] / 8.0).exp() / 8.0,
                soil: soil[c] / 8.0,
            }
        };
        let fill = |row: &mut Vec<Ground>, i: usize| {
            row.clear();
            row.extend((i * n..(i + 1) * n).map(ground));
        };
        let mut notes: Vec<&mut [Moved]> = moved.chunks_mut(n * BAND).collect();
        notes.resize_with(grid.rows.div_ceil(BAND), Default::default);
        lower
            .par_chunks_mut(n * BAND)
            .zip(thinner.par_chunks_mut(n * BAND))
            .zip(notes)
            .enumerate()
            .for_each(|(band, ((lower, thinner), moved))| {
                let first = band * BAND;
                // One pass over the memory: only three rows of `Ground` exist at once.
                let mut rows = [Vec::new(), Vec::new(), Vec::new()];
                if first > 0 {
                    fill(&mut rows[1], first - 1);
                }
                fill(&mut rows[2], first);
                for (at, lower) in lower.iter_mut().enumerate() {
                    let (i, j) = (first + at / n, at % n);
                    if j == 0 {
                        rows.rotate_left(1);
                        if i + 1 < grid.rows {
                            fill(&mut rows[2], i + 1);
                        }
                    }
                    let c = i * n + j;
                    let here = height[c];
                    let inside = i > 0 && j > 0 && i + 1 < grid.rows && j + 1 < n;
                    let near: [f64; 8] = if inside {
                        let row =
                            |c: usize| -> &[f64; 3] { height[c - 1..][..3].try_into().unwrap() };
                        let (s, h, n) = (row(c - n), row(c), row(c + n));
                        [s[0], s[1], s[2], h[0], h[2], n[0], n[1], n[2]]
                    } else {
                        // As high as this cell: nothing moves over the edge.
                        AROUND.map(|side| grid.near(i, j, side).map_or(here, |k| height[k]))
                    };
                    // Nothing moves at the bottom of the sea.
                    if here <= level && near.iter().all(|&v| v <= level) {
                        *lower = here;
                        thinner[at] = soil[c].max(0.0);
                        continue;
                    }
                    // What leaves on each account, then what comes in.
                    let (mut out, mut gain) = ([0.0; 3], 0.0);
                    for (k, &(y, x)) in AROUND.iter().enumerate() {
                        // Only the higher of the two cells sends anything.
                        let drop = here - near[k];
                        if drop > 0.0 {
                            if here > level {
                                let part = rows[1][j].sends(drop, reach[k], most);
                                (0..3).for_each(|m| out[m] += part[m]);
                            }
                        } else if near[k] > level && drop < 0.0 {
                            let row = &rows[1usize.wrapping_add_signed(y)];
                            let from = &row[j.wrapping_add_signed(x)];
                            let part = from.sends(-drop, reach[k], most);
                            gain += part.iter().sum::<f64>();
                        }
                    }
                    *lower = here + (gain - out[0] - out[1] - out[2]);
                    thinner[at] = (soil[c] + gain - out[1] - out[2]).max(0.0);
                    if let Some(moved) = moved.get_mut(at) {
                        moved.falls += out[0];
                        moved.slides += out[1];
                        moved.creep += out[2];
                        moved.received += gain;
                    }
                }
            });
        std::mem::swap(z, &mut lower);
        std::mem::swap(stock, &mut thinner);
    }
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
    let n = grid.cols;
    // Ease of flow to the next cell north and east.
    let ease = grid.each(|i, j| {
        let c = i * n + j;
        [(1, 0), (0, 1)].map(|side| {
            let next = grid.near(i, j, side);
            next.map_or(0.0, |k| 0.012 + 0.04 * perm[c].min(perm[k]))
        })
    });
    // Nothing moves out at sea.
    let spans = grid.spans(|c| !sea[c], 1);
    let mut state = vec![(0.0, 0.0); z.len()];
    for _ in 0..4 * grid.detail().pow(2) {
        // Height of the water, and the most that may leave on one side.
        grid.along(&spans, &mut state, |c, v| {
            if !sea[c] {
                let head = z[c] + (stock[c] - capacity(perm[c])) / 0.22;
                *v = (head, 0.24 * stock[c]);
            }
        });
        // From a cell to the next one north or east, negative the other way.
        let flux = |a: usize, b: usize, side: usize| {
            let ((high, most), (low, back)) = (state[a], state[b]);
            ((high - low) * ease[a][side]).max(-back).min(most)
        };
        grid.along(&spans, stock, |c, v| {
            let (i, j) = (c / n, c % n);
            let north = if i + 1 < grid.rows {
                flux(c, c + n, 0)
            } else {
                0.0
            };
            let east = if j + 1 < n { flux(c, c + 1, 1) } else { 0.0 };
            let south = if i > 0 { flux(c - n, c, 0) } else { 0.0 };
            let west = if j > 0 { flux(c - 1, c, 1) } else { 0.0 };
            *v += (south + west) - (north + east);
        });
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
        let slopes = Slopes {
            steep: 1.0,
            creep: 1.0,
        };
        let mut moved = [Moved::default(); 400];
        gravity(
            &grid,
            &mut z,
            &mut stock,
            &[1.0; 400],
            &[0.5; 400],
            0.0,
            &slopes,
            |_| 0.5,
            &mut moved,
        );
        assert!((z.iter().sum::<f64>() - before).abs() < 1e-6);
        let loose = 400.0 + moved.iter().map(|m| m.falls).sum::<f64>();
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
