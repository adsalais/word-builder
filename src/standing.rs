//! The towers of rock in their true shape, on the finest cells. The fine relief only holds
//! their mean height, and erosion then wears that down to round hills under grass. So they are
//! stood up again after it, from the same places (`Hills` in `towers.rs`), with smaller ones
//! between them, and the plateau of the sea stacks gets its cliffs. Metres.

use crate::grid::{Grid, ramp};
use crate::noise::Noise;
use crate::towers::{
    DRUM, Hills, Look, PILLAR, RADII, SMALL_DRUM, SMALL_PILLAR, SMALL_STACK, SMALL_TOWER, STACK, TOWER,
    edge, edges,
};
use crate::wonders::{DROWNED_TOWERS, DRUMS, PILLARS, SEA_STACKS, TEPUIS};

/// Flow of the rivers that keep a plain between the towers (m3/s).
const RIVER: f32 = 1.5;
/// Most of what the hills left of worn towers rise by is taken away.
const CLEARED: f64 = 0.7;

pub(crate) struct Standing {
    kind: u8,
    at: [f64; 2],
    radius: f64,
    edges: [Noise; 2],
    sets: [(f64, Hills); 2],
    /// The low ground, the high ground and the room beside rivers and lakes, on `wide` cells of the atlas from `first` (east, north).
    ground: Vec<[f32; 3]>,
    first: [isize; 2],
    wide: usize,
    side: f64,
}

impl Standing {
    /// None for the other wonders. `wet`: lakes and sea.
    #[allow(clippy::too_many_arguments)]
    pub fn new(seed: u64, kind: u8, at: [f64; 2], grid: &Grid, z: &[f32], sea: &[bool], wet: &[bool], flow: &[f32]) -> Option<Self> {
        if kind == TEPUIS {
            // (Tables, which the fine relief holds.)
            return None;
        }
        let radius = RADII.iter().find(|r| r.0 == kind)?.1;
        let looks: [&'static Look; 2] = match kind {
            PILLARS => [&PILLAR, &SMALL_PILLAR],
            DRUMS => [&DRUM, &SMALL_DRUM],
            SEA_STACKS => [&STACK, &SMALL_STACK],
            _ => [&TOWER, &SMALL_TOWER],
        };
        let key = seed ^ kind as u64;
        let reach = (1.7 * radius / grid.h) as isize + 4;
        let first = at.map(|v| (v / grid.h) as isize - reach);
        let wide = 2 * reach as usize + 1;
        let cell = |i: isize, j: isize| {
            let (i, j) = (i.clamp(0, grid.rows as isize - 1), j.clamp(0, grid.cols as isize - 1));
            i as usize * grid.cols + j as usize
        };
        let around = |k: usize, out: isize| {
            let (i, j) = (first[1] + (k / wide) as isize, first[0] + (k % wide) as isize);
            (-out..=out).flat_map(move |a| (-out..=out).map(move |b| (i + a, j + b, a * a + b * b)))
        };
        let mut ground: Vec<[f32; 3]> = (0..wide * wide)
            .map(|k| {
                let near = || around(k, 2).map(|(i, j, _)| cell(i, j)).filter(|&c| !sea[c]);
                let low = near().map(|c| z[c]).fold(f32::INFINITY, f32::min);
                let high = near().map(|c| z[c]).fold(0.0, f32::max);
                let river = around(k, 2).filter(|&(i, j, _)| {
                    let c = cell(i, j);
                    flow[c] >= RIVER || wet[c] && !sea[c]
                });
                let far = river.map(|(_, _, far)| (far as f32).sqrt()).fold(3.0, f32::min);
                [if low.is_finite() { low } else { 0.0 }, high, ramp((far as f64 - 0.7) / 1.6) as f32]
            })
            .collect();
        // (Even: a step between two cells would be a wall.)
        for _ in 0..3 {
            for step in [1, wide] {
                let old = ground.clone();
                for c in step..wide * wide - step {
                    ground[c] = std::array::from_fn(|v| 0.25 * old[c - step][v] + 0.5 * old[c][v] + 0.25 * old[c + step][v]);
                }
            }
        }
        Some(Standing {
            kind,
            at,
            radius,
            edges: edges(seed),
            sets: [0, 1].map(|k| (looks[k].high, Hills::new(key ^ (k as u64 * 77) << 8, looks[k]))),
            ground,
            first,
            wide,
            side: grid.h,
        })
    }

    pub fn reach(&self) -> f64 {
        1.7 * self.radius
    }

    pub fn middle(&self) -> [f64; 2] {
        self.at
    }

    /// The ground at a place that is `z` high now, `water` how much of the atlas round it is
    /// the sea (0 to 1), and `coast` the same without the corners of its cells. None where nothing changes.
    pub fn stand(&self, x: f64, y: f64, z: f64, water: f64, coast: f64) -> Option<f64> {
        let far = (x - self.at[0]).hypot(y - self.at[1]) / self.radius;
        if far > 1.7 {
            return None;
        }
        let within = ramp(edge(&self.edges, far, x, y) / 0.6);
        let at = [x, y].map(|v| v / self.side - 0.5);
        let split = |a: usize| {
            let v = (at[a] - self.first[a] as f64).clamp(0.0, self.wide as f64 - 1.001);
            (v as usize, v.fract())
        };
        let ((j, f), (i, g)) = (split(0), split(1));
        let read = |v: usize| {
            let at = |i: usize, j: usize| self.ground[i * self.wide + j][v] as f64;
            (1.0 - g) * ((1.0 - f) * at(i, j) + f * at(i, j + 1)) + g * ((1.0 - f) * at(i + 1, j) + f * at(i + 1, j + 1))
        };
        let [low, high, room] = [0, 1, 2].map(read);
        let part = within * room;
        if part < 0.02 {
            return None;
        }
        let sea = water >= 0.5;
        if sea && !matches!(self.kind, DROWNED_TOWERS | SEA_STACKS) {
            return None;
        }
        let young = match self.kind {
            DROWNED_TOWERS => ramp((z + 20.0) / 40.0),
            SEA_STACKS => 0.0,
            PILLARS => 0.4,
            _ => 0.3,
        };
        let up = self.sets.iter().map(|(high, hills)| high * hills.at(x, y, young, part)).fold(0.0, f64::max);
        if sea {
            // They stand on their own foot, not on the floor of the sea. None in the deep.
            let top = up * ramp((z + 110.0) / 40.0) - 12.0;
            return (top > z.max(-6.0)).then_some(top);
        }
        if self.kind == SEA_STACKS {
            // The plateau ends in a wall over the shore.
            let top = high.max(70.0);
            let back = ramp((0.40 - coast) / 0.09) * ramp(coast / 0.05);
            let next = z + part * back * (top - z).max(0.0);
            return (next > z + 0.5).then_some(next);
        }
        let plain = z - CLEARED * part * (z - low).max(0.0);
        Some(plain + up)
    }
}
