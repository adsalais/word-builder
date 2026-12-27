//! The map before the first epoch: plates, relief and the first shoreline.

use crate::flood::{basins, ocean_beyond};
use crate::fourier::blur;
use crate::grid::{Grid, WIDE, each, ramp, side};
use crate::noise::Noise;
use crate::plates::{Boundary, PLATES, collide};
use crate::random::Random;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f64::consts::PI;

/// Metres of guaranteed ocean inside each edge.
pub const MARGIN: f64 = 16000.0;
/// Depth of water that keeps a bay open for the whole run.
const STRAIT: f64 = 200.0;
/// Area in square metres from which a closed basin is an inland sea, not a plain.
const INLAND: f64 = 1.5e10;
/// The longest way through land and shallows that joins one to the ocean, and the highest
/// ground on it.
const LONGEST: f64 = 200000.0;
const HIGHEST: f64 = 400.0;
/// Half the width of the strait, and its depth in the middle: with less of either, the
/// low sea of the ice age and the mud of rivers close it.
const WIDTH: f64 = 18000.0;
const DEEP: f64 = 600.0;

pub struct Continent {
    pub height: Vec<f64>,
    /// Relief of folds far older than the run, part of `height`.
    pub old_folds: Vec<f64>,
    /// How easily the ground wears, around 1.
    pub rock: Vec<f64>,
    /// 0 in the ocean around the map, 1 inland.
    pub mask: Vec<f64>,
    pub boundary: Vec<Boundary>,
    pub motion: Vec<[f64; 2]>,
    phase: Vec<f64>,
    strength: Vec<f64>,
}

fn quantile(mut v: Vec<f64>, share: f64) -> f64 {
    let at = share * (v.len() - 1) as f64;
    let i = at as usize;
    let (_, &mut low, above) = v.select_nth_unstable_by(i, f64::total_cmp);
    let high = above.iter().copied().fold(f64::INFINITY, f64::min);
    if above.is_empty() {
        low
    } else {
        low + (at - i as f64) * (high - low)
    }
}

struct Draft {
    height: Vec<f64>,
    rock: Vec<f64>,
    boundary: Vec<Boundary>,
    motion: Vec<[f64; 2]>,
}

/// Continents and ranges on cells of the level `WIDE`. Plate boundaries are narrow:
/// sampled there for every grid, they show the same continent.
fn draft(seed: u64, grid: &Grid, size: [f64; 2]) -> Draft {
    let g = |key, spacing| grid.noise(seed, key, spacing);
    // Plate edges are straight. Bend them at every scale down to a few cells, or
    // both coastlines and mountain fronts inherit ruled lines.
    let bend = [0, 10].map(|k| {
        [
            (52000.0, 247000.0),
            (38000.0, 72000.0),
            (16000.0, 23800.0),
            (6500.0, 10500.0),
        ]
        .iter()
        .enumerate()
        .map(|(i, &(reach, spacing))| (reach, Noise::new(seed, k + i as u64, spacing)))
        .collect::<Vec<_>>()
    });
    let place = grid.each(|i, j| {
        let (x, y) = (grid.x(j), grid.y(i));
        let moved = |k: usize| {
            bend[k]
                .iter()
                .map(|(reach, n)| reach * n.at(x, y))
                .sum::<f64>()
        };
        [x + moved(0), y + moved(1)]
    });
    let plates = collide(seed, grid, &place, size);
    drop(place);

    let up: Vec<f64> = plates.uplift.iter().map(|v| v.max(0.0)).collect();
    let stress = blur(&up, grid.cols, 5.0);
    let root = blur(&stress, grid.cols, 14.0);
    let fine = blur(&up, grid.cols, 4.0);
    let crust = blur(&plates.crust, grid.cols, 6.0);
    let waves = [g(61, 52000.0), g(62, 26000.0), g(63, 95000.0)];
    let broad = [g(30, 416000.0), g(31, 95000.0), g(32, 41000.0)];
    let ridges = [g(64, 29000.0), g(65, 12500.0), g(66, 6100.0)];
    let mut height = each(grid.cells(), |c| {
        let belt = ((stress[c] + 0.9 * root[c]) / 32.0).clamp(0.0, 1.5);
        let phase = fine[c] / 16.0 + 2.0 * waves[0][c] + waves[1][c];
        // Plates decide where the continents lie, noise only shapes them.
        1.05 * crust[c]
            + 380.0 * broad[0][c]
            + 210.0 * broad[1][c]
            + 120.0 * broad[2][c]
            + belt
                * (1100.0
                    + 460.0 * waves[2][c]
                    + 225.0 * phase.cos()
                    + 105.0 * (2.15 * phase).sin())
            + (0.24 + belt)
                * (230.0 * (0.45 - ridges[0][c].abs())
                    + 95.0 * (0.45 - ridges[1][c].abs())
                    + 43.0 * ridges[2][c])
    });
    let sea = quantile(grid.core().map(|c| height[c]).collect(), 0.4);
    crate::grid::update(&mut height, |c, z| {
        let t = ((frame(grid, size, c) + 60000.0) / 44000.0).clamp(0.0, 1.0);
        *z = t * (*z - sea) - 900.0 * (1.0 - t);
    });
    let (soft, hard) = (g(68, 36500.0), g(83, 14100.0));
    let rock = each(grid.cells(), |c| {
        (0.95 + 0.5 * soft[c] + 0.33 * hard[c]).clamp(0.2, 1.7)
    });
    Draft {
        height,
        rock,
        boundary: plates.boundary,
        motion: plates.motion,
    }
}

/// Distance to the nearest side of the map, negative outside.
fn frame(grid: &Grid, size: [f64; 2], c: usize) -> f64 {
    let (x, y) = grid.place(c);
    x.min(y).min(size[0] - x).min(size[1] - y)
}

/// Carry a draft to cells `times` smaller, with small hills and harder rocks
/// that its own cells cannot hold. On smooth ground the water would follow the
/// axes of the grid, in parallel furrows.
fn refine(seed: u64, wide: Draft, to: &Grid) -> Draft {
    let times = to.detail();
    let from = to.coarser(times);
    let g = |key, spacing| to.noise(seed, key, spacing);
    let (hills, grain) = (
        [g(130, 5200.0), g(131, 2600.0)],
        [g(132, 5700.0), g(133, 2500.0)],
    );
    let (mut height, mut rock) = (to.refine(times, &wide.height), to.refine(times, &wide.rock));
    crate::grid::update(&mut height, |c, z| {
        // Higher ground is rougher.
        let rough = 0.3 + (*z / 900.0).clamp(0.0, 1.0);
        *z += rough * (70.0 * hills[0][c] + 35.0 * hills[1][c]);
    });
    crate::grid::update(&mut rock, |c, v| {
        *v = (*v + 0.4 * grain[0][c] + 0.3 * grain[1][c]).clamp(0.2, 1.7);
    });
    Draft {
        height,
        rock,
        boundary: to.each(|i, j| wide.boundary[i / times * from.cols + j / times]),
        motion: wide.motion,
    }
}

/// Average heights, keep thin volcanic arcs, and take the rest at the centre.
fn coarsen(fine: Draft, from: &Grid, to: &Grid) -> Draft {
    let times = from.rows / to.rows;
    if times == 1 {
        return fine;
    }
    Draft {
        height: to.average(times, |c| fine.height[c]),
        rock: to.average(times, |c| fine.rock[c]),
        boundary: to.each(|i, j| {
            let half = times / 2;
            let block = to.block(times, i * to.cols + j);
            let inside: Vec<&Boundary> = block.map(|c| &fine.boundary[c]).collect();
            Boundary {
                arc: inside.iter().any(|b| b.arc),
                score: inside.iter().map(|b| b.score).fold(0.0, f64::max),
                ..*inside[half * times + half]
            }
        }),
        motion: fine.motion,
    }
}

/// Where the two old collisions folded the ground, from 0 to 1, and the way across
/// the folds of the first.
pub fn old_belts(seed: u64, grid: &Grid) -> (Vec<f64>, Vec<f64>) {
    let first = PI * Random::new(&[seed, 124]).unit();
    let (east, north) = (first.cos(), first.sin());
    let g = |key, spacing| grid.noise(seed, key, spacing);
    let places = [g(129, 170000.0), g(135, 170000.0)];
    let bends = [g(1401, 190000.0), g(1402, 62000.0), g(1403, 21000.0)];
    let belts = each(grid.cells(), |c| {
        ramp(0.3 + 1.5 * places[0][c].max(places[1][c]))
    });
    let across = each(grid.cells(), |c| {
        let (x, y) = grid.place(c);
        x * east + y * north + 42000.0 * bends[0][c] + 24000.0 * bends[1][c] + 6500.0 * bends[2][c]
    });
    (belts, across)
}

/// Relief much older than the run: folds worn down to broken ridges, and
/// scattered hills elsewhere. Quiet interiors far from today's plate boundaries
/// have no other.
fn worn_folds(seed: u64, grid: &Grid) -> Vec<f64> {
    // Two old collisions, each with its own direction and its own provinces.
    // Where both left folds, they cross in domes and basins. Turning one
    // direction with position would squeeze the ridges far from the origin.
    let mut random = Random::new(&[seed, 124]);
    let first = PI * random.unit();
    let second = first + PI * random.uniform(0.25, 0.5);
    let g = |key, spacing| grid.noise(seed, key, spacing);
    let sets = [
        (first, 129, 1400, [(27000.0, 330.0), (14500.0, 170.0)]),
        (second, 135, 1410, [(19000.0, 260.0), (11000.0, 130.0)]),
    ]
    .map(|(angle, province, key, waves)| {
        (
            (angle.cos(), angle.sin()),
            g(province, 170000.0),
            // Bends at every scale, or the ridges would be ruled bands.
            [
                g(key + 1, 190000.0),
                g(key + 2, 62000.0),
                g(key + 3, 21000.0),
            ],
            waves.map(|(wave, height)| (wave, height, g(key + wave as u64, 1.5 * wave))),
        )
    });
    let hills = [g(1420, 34000.0), g(1421, 15000.0), g(1422, 7000.0)];
    each(grid.cells(), |c| {
        let (x, y) = grid.place(c);
        let mut relief = 0.0;
        let mut bare = 1.0;
        for ((east, north), province, bends, waves) in &sets {
            // Only some provinces were ever folded.
            let folded = ramp(0.3 + 1.5 * province[c]);
            bare *= 1.0 - folded;
            let along = x * east
                + y * north
                + 42000.0 * bends[0][c]
                + 24000.0 * bends[1][c]
                + 6500.0 * bends[2][c];
            for (wave, height, gaps) in waves {
                let crest = 0.5 + 0.5 * (2.0 * PI * along / wave).cos();
                // Crests rise and die out along strike. The gaps let rivers through.
                let plunge = (0.35 + 1.5 * gaps[c]).clamp(0.0, 1.3);
                relief += 1.2 * folded * height * plunge * (crest.powf(1.3) - 0.4);
            }
        }
        relief + bare * (330.0 * hills[0][c] + 210.0 * hills[1][c] + 90.0 * hills[2][c])
    })
}

struct Shore {
    height: Vec<f64>,
    sea: Vec<bool>,
    folds: Vec<f64>,
    strait: Option<Vec<f64>>,
}

impl Continent {
    /// `land` is the share of the map above the sea, lakes included.
    pub fn new(seed: u64, grid: &Grid, land: f64) -> Self {
        let size = [grid.cols, grid.rows].map(|n| (n - 2 * grid.pad) as f64 * grid.h);
        let Draft {
            height: z,
            rock,
            boundary,
            motion,
        } = if grid.detail() > 1 {
            refine(seed, draft(seed, &grid.coarser(grid.detail()), size), grid)
        } else {
            let fine = grid.finer((grid.h / side(WIDE)) as usize);
            coarsen(draft(seed, &fine, size), &fine, grid)
        };
        let g = |key, spacing| grid.noise(seed, key, spacing);

        let coast = [
            g(107, 220000.0),
            g(108, 73000.0),
            g(109, 23500.0),
            g(117, 11000.0),
        ];
        let bays = [g(120, 150000.0), g(118, 61000.0), g(119, 27000.0)];
        let ripples = [g(121, 39000.0), g(122, 17000.0), g(123, 8500.0)];
        let deep = g(110, 121000.0);
        let old = worn_folds(seed, grid);
        // A larger continent needs a narrower shelf inside the same frame.
        let shelf = 90000.0 - 50000.0 * ((land - 0.45) / 0.2).clamp(0.0, 1.0);
        let mask = each(grid.cells(), |c| {
            // The frame only keeps the sea around the map. It cuts plates that
            // reach it along gulfs and headlands, never along a line.
            let edge = frame(grid, size, c);
            let d = edge.min(outline(grid.place(c), size)) - 12000.0
                + 60000.0 * bays[0][c]
                + 34000.0 * bays[1][c]
                + 16000.0 * bays[2][c];
            let coast = 58000.0 * coast[0][c]
                + 25000.0 * coast[1][c]
                + 8800.0 * coast[2][c]
                + 14000.0 * coast[3][c];
            ramp((d.min(edge) - MARGIN) / (shelf * (1.0 + (coast / 100000.0).clamp(-0.6, 0.8))))
        });

        let shape = |lift: f64| {
            let cells = each(grid.cells(), |c| {
                let fade = mask[c];
                let mut base = z[c] + lift;
                // Compress the inherited heights. Uplift during the run adds to them.
                if base > 900.0 {
                    base = 900.0 + 0.6 * (base - 900.0);
                }
                // Most land on a planet lies low. High ground is the exception.
                if base > 0.0 {
                    base *= 0.2 + 0.8 * (base / 1150.0).min(1.0);
                }
                // Old folds texture the uplands, not the plains or the young ranges.
                let folds = old[c]
                    * ramp((base - 150.0) / 350.0)
                    * (1.0 - ramp((base - 1300.0) / 500.0))
                    * fade;
                base = (base + folds) * fade + (-1250.0 + 220.0 * deep[c]) * (1.0 - fade);
                // Small relief moves the shore only where the coast is gentle.
                let ripple = 150.0 * ripples[0][c] + 90.0 * ripples[1][c] + 45.0 * ripples[2][c];
                (
                    base + ripple * (-(base / 350.0).powi(2)).exp() * fade,
                    folds,
                )
            });
            let (mut height, folds): (Vec<f64>, Vec<f64>) = cells.into_iter().unzip();
            // A closed basin below sea level would become a huge lake, as would a
            // bay behind a strait that uplift and the glacial lowstand can close.
            // Old basins are full of sediment, so start them as low plains. The largest
            // are seas of their own: a small change of the map must not empty them.
            let mut sea = ocean_beyond(grid, &height, STRAIT);
            let strait = open_seas(grid, &mut height, &sea);
            if strait.is_some() {
                sea = ocean_beyond(grid, &height, STRAIT);
            }
            for (z, sea) in height.iter_mut().zip(&sea) {
                if !sea && *z < 0.0 {
                    *z *= -0.25;
                }
            }
            Shore {
                height,
                sea,
                folds,
                strait,
            }
        };
        let share = |s: &Shore| {
            grid.core().filter(|&c| !s.sea[c]).count() as f64 / grid.core().count() as f64
        };
        let (mut low, mut high) = (-2000.0, 2000.0);
        for _ in 0..15 {
            let lift = (low + high) / 2.0;
            if share(&shape(lift)) < land {
                low = lift;
            } else {
                high = lift;
            }
        }
        // Closing a bay makes the share jump. Keep the nearer side.
        let (low, high) = (shape(low), shape(high));
        let miss = |s: &Shore| (share(s) - land).abs();
        let shore = if miss(&high) < miss(&low) { high } else { low };

        // A strait is a rift: no range rises across it.
        let mut mask = mask;
        if let Some(strait) = &shore.strait {
            crate::grid::update(&mut mask, |c, v| *v *= 1.0 - strait[c]);
        }

        let phase = [g(113, 72000.0), g(114, 24000.0)];
        let strength = [g(115, 100000.0), g(116, 42000.0)];
        Continent {
            height: shore.height,
            old_folds: shore.folds,
            rock,
            mask,
            boundary,
            motion,
            phase: each(grid.cells(), |c| phase[0][c] + 0.4 * phase[1][c]),
            strength: each(grid.cells(), |c| {
                (0.86 + 0.36 * strength[0][c] + 0.23 * strength[1][c]).clamp(0.3, 1.35)
            }),
        }
    }

    /// Uplift at the plate boundaries during one epoch, 1 to 50. Each boundary has
    /// its own episode, and its range migrates across the belt.
    pub fn forcing(&self, grid: &Grid, epoch: usize) -> Vec<f64> {
        const EPISODES: [(f64, f64); 5] = [
            (0.0, 14.0),
            (8.0, 25.0),
            (19.0, 36.0),
            (29.0, 47.0),
            (39.0, 51.0),
        ];
        let k = epoch as f64;
        let load = each(grid.cells(), |c| {
            let b = &self.boundary[c];
            let (low, high) = (
                b.overriding.min(b.descending) as usize,
                b.overriding.max(b.descending) as usize,
            );
            let (start, end) = EPISODES[((low * PLATES + high) * 37 + 11) % 5];
            let weight = ramp((k - start) / 3.0) * ramp((end - k) / 3.0);
            let d = b.offset - 16000.0 * ((k - start) / (end - start) - 0.5);
            // Broad ranges with foothills. The rock is folded elsewhere.
            let width = 30000.0 + 4300.0 * self.phase[c];
            b.convergence.max(0.0) * weight * (-0.5 * (d / width).powi(2)).exp()
        });
        let load = blur(&load, grid.cols, 4200.0 / grid.h);
        each(grid.cells(), |c| {
            72.0 * load[c] * self.mask[c] * self.strength[c]
        })
    }
}

/// Cuts a strait from each large basin to the ocean, along the lowest way, if there is a short
/// one. Returns how much of each cell is strait, from 0 to 1, if any was cut.
fn open_seas(grid: &Grid, z: &mut [f64], sea: &[bool]) -> Option<Vec<f64>> {
    let closed = each(z.len(), |c| z[c] <= 0.0 && !sea[c]);
    let mut ways = Vec::new();
    for basin in basins(grid, &closed) {
        if (basin.len() as f64) * grid.h * grid.h < INLAND {
            continue;
        }
        if let Some(way) = way_out(grid, z, sea, &basin) {
            ways.extend(way);
        }
    }
    (!ways.is_empty()).then(|| dig(grid, z, &ways))
}

/// The easiest way from the deep part of a basin to that of the ocean: high ground counts for
/// more than its length.
fn way_out(grid: &Grid, z: &[f64], sea: &[bool], basin: &[usize]) -> Option<Vec<usize>> {
    let mut far = vec![f64::INFINITY; z.len()];
    let mut from = vec![usize::MAX; z.len()];
    let mut heap = BinaryHeap::new();
    for &c in basin.iter().filter(|&&c| z[c] <= -STRAIT) {
        far[c] = 0.0;
        heap.push(Reverse((0u64, c)));
    }
    // Bits of positive numbers sort like the numbers.
    while let Some(Reverse((bits, c))) = heap.pop() {
        let here = f64::from_bits(bits);
        if here > far[c] {
            continue;
        }
        if sea[c] && z[c] <= -DEEP {
            let mut way = vec![c];
            while from[way[way.len() - 1]] != usize::MAX {
                way.push(from[way[way.len() - 1]]);
            }
            let long = way.iter().filter(|&&c| z[c] > -STRAIT).count() as f64 * grid.h;
            let high = way.iter().map(|&c| z[c]).fold(f64::NEG_INFINITY, f64::max);
            return (long < LONGEST && high < HIGHEST).then_some(way);
        }
        for (k, n) in grid.sides(c) {
            let next = here + grid.reach(k) * (1.0 + (z[n] + STRAIT).max(0.0) / 80.0);
            if next < far[n] {
                (far[n], from[n]) = (next, c);
                heap.push(Reverse((next.to_bits(), n)));
            }
        }
    }
    None
}

/// Lowers the ground along ways, less and less to their sides.
fn dig(grid: &Grid, z: &mut [f64], way: &[usize]) -> Vec<f64> {
    let reach = (2.0 * WIDTH / grid.h).ceil() as isize;
    let mut near = vec![f64::INFINITY; z.len()];
    for &c in way {
        for (i, j) in (-reach..=reach).flat_map(|i| (-reach..=reach).map(move |j| (i, j))) {
            if let Some(k) = grid.near(c / grid.cols, c % grid.cols, (i, j)) {
                near[k] = near[k].min((i as f64).hypot(j as f64) * grid.h);
            }
        }
    }
    let part = each(z.len(), |c| 1.0 - ramp((near[c] / WIDTH - 0.3) / 1.7));
    crate::grid::update(z, |c, z| {
        // The old relief still shapes the shores.
        if part[c] > 0.0 {
            *z += part[c] * ((-DEEP).min(*z) - *z);
        }
    });
    part
}

/// Distance inside two rounded caps joined by straight sides.
fn outline(at: (f64, f64), size: [f64; 2]) -> f64 {
    const POWER: f64 = 2.7;
    let short = size[0].min(size[1]);
    let beyond = |v: f64, side: f64| ((v - side / 2.0).abs() - (side - short) / 2.0).max(0.0);
    let (u, v) = (beyond(at.0, size[0]), beyond(at.1, size[1]));
    1.2 * short / 2.0 - (u.powf(POWER) + v.powf(POWER)).powf(1.0 / POWER)
}
