//! Sharp mountains and hills on the fine relief. The simulation is too coarse for a crest:
//! read between its cells, a range is a row of domes. Where the land is rugged, its
//! slopes are drawn anew from the rivers up, as steep as the water that crosses them
//! allows, until those of two valleys meet. Metres.

use crate::fourier::blur;
use crate::grid::{Grid, each, ramp};
use crate::rivers::Flow;

/// Way over which the height of the land tells a range from hills.
const AROUND: f64 = 9000.0;
/// Differences of height over that way where mountains begin, and where they are whole.
const FROM: f64 = 420.0;
const WHOLE: f64 = 950.0;
/// The same for hills, and how steep these are for the slopes of mountains. Plains have
/// less.
const HILLS: [f64; 2] = [50.0, 330.0];
const GENTLE: f64 = 0.36;
/// Square metres that a slope of hills drains at the most, or nearly. Streams that drain more
/// keep the fall they had, or the land would rise from the sea on, valley after valley.
const BROOK: f64 = 1.2e6;
/// Slope of a stream that drains 1 km2, and how fast it falls with the water.
const STREAM: f64 = 0.48;
const FALL: f64 = 0.42;
/// Slope of the faces, which no stream has cut.
const FACE: f64 = 0.72;
/// Part of a range from which its streams are those of mountains.
const WILD: f64 = 0.7;
/// Times that the rivers are found again. Crests move until both sides agree.
pub const FIRST: usize = 8;
/// And once erosion has worn them round.
pub const AGAIN: usize = 3;

/// How much of a range each cell of the simulation is, from 0 to 1: around `GENTLE` are
/// hills. `free` is 0 where the land has another story, and `lively` how much of the slopes of
/// hills the country has, 1 for most.
pub fn part(
    grid: &Grid,
    z: &[f64],
    free: impl Fn(usize) -> f64 + Sync,
    lively: impl Fn(usize) -> f64 + Sync,
) -> Vec<f64> {
    let reach = (0.5 * AROUND / grid.h).round() as isize;
    // Farthest values along rows, then along columns.
    let widest = |pick: fn(f64, f64) -> f64| {
        let mut v = each(z.len(), |c| z[c].max(0.0));
        for side in [(0, 1), (1, 0)] {
            let from = v.clone();
            v = grid.each(|i, j| {
                (-reach..=reach)
                    .filter_map(|k| grid.near(i, j, (side.0 * k, side.1 * k)))
                    .fold(from[i * grid.cols + j], |best, c| pick(best, from[c]))
            });
        }
        v
    };
    let (high, low) = (widest(f64::max), widest(f64::min));
    let rugged = blur(
        &each(z.len(), |c| high[c] - low[c]),
        grid.cols,
        0.4 * AROUND / grid.h,
    );
    each(z.len(), |c| {
        let mountain = ramp((rugged[c] - FROM) / (WHOLE - FROM));
        let hill = GENTLE * ramp((rugged[c] - HILLS[0]) / (HILLS[1] - HILLS[0])) * lively(c);
        (hill + (1.0 - hill) * mountain) * free(c)
    })
}

/// Draws the ranges into `z`. `part` is as above for each fine cell, `still` tells what
/// keeps its height, `hard` how well the rock stands, 1 for most.
pub fn draw(
    grid: &Grid,
    z: &mut [f64],
    part: &[f32],
    still: impl Fn(usize) -> bool + Sync,
    hard: &[f32],
    rounds: usize,
    rivers: impl Fn(&[f64]) -> Flow,
) {
    let old = z.to_vec();
    for _ in 0..rounds {
        let flow = rivers(z);
        let depth = &flow.routes.depth;
        let mut top = each(z.len(), |c| (z[c] + depth[c]).max(0.0));
        for &c in flow.order.iter().rev() {
            let c = c as usize;
            let part = part[c] as f64;
            if part <= 0.0 || flow.routes.sea[c] {
                continue;
            }
            if still(c) {
                continue;
            }
            let way = flow.split[c];
            let (main, side) = (way.main as usize, way.side as usize);
            let straight = |to: usize| matches!(c.abs_diff(to), 1) || c.abs_diff(to) == grid.cols;
            // The water leaves between a side and a corner of the cell.
            let corner = if straight(main) {
                way.share
            } else {
                1.0 - way.share
            };
            let turn = corner.atan();
            let long = grid.h
                * ((1.0 - corner) * turn.cos()
                    + corner
                        * std::f64::consts::SQRT_2
                        * (std::f64::consts::FRAC_PI_4 - turn).cos());
            let mean = |v: &[f64]| v[main] * (1.0 - way.share) + v[side] * way.share;
            let below = mean(&top);
            let all = ramp(part / 0.1);
            let hard = hard[c] as f64;
            let sharp = (STREAM * (flow.area[c] / 1e6).powf(-FALL)).min(FACE) * hard;
            let was = ((old[c] - mean(&old)) / long).clamp(0.0, sharp);
            let part = if part < WILD {
                let slope = 1.0 / (1.0 + (flow.area[c] / BROOK).powi(2));
                part * (slope + (1.0 - slope) * ramp((part - GENTLE) / (WILD - GENTLE)))
            } else {
                part
            };
            let new = below + long * (was + (sharp - was) * part);
            top[c] = old[c] + (new - old[c]) * all;
        }
        for (c, z) in z.iter_mut().enumerate() {
            if part[c] > 0.0 && !flow.routes.sea[c] && !still(c) {
                *z = top[c];
            }
        }
    }
}
