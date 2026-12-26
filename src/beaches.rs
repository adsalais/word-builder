//! Sand beaches. Waves turn towards the headlands and drop their sand at the
//! bottom of the bays, and corals make sand of their own. Both then shelter the
//! shore behind them. Metres.

use crate::fourier::blur;
use crate::grid::{Grid, each, ramp};
use crate::life::Life;
use crate::noise::Noise;
use crate::reefs::{self, way};
use crate::relief::{Lens, Relief};

/// Mean of `value` around each cell, over about `scale` metres. Taken on cells of
/// `side` metres, as nothing finer shows.
pub fn smooth(
    grid: &Grid,
    value: impl Fn(usize) -> f64 + Sync + Send,
    side: f64,
    scale: f64,
) -> Vec<f32> {
    let times = ((side / grid.h) as usize).max(1);
    let wide = grid.coarser(times);
    let mean = blur(&wide.average(times, value), wide.cols, scale / wide.h);
    each(grid.cells(), |c| {
        let at = |v: usize| (v as f64 + 0.5) / times as f64;
        let place = (at(c % grid.cols), at(c / grid.cols));
        wide.between(|k| [mean[k]], place)[0] as f32
    })
}

/// Share of land around each cell. High at the bottom of a bay, low on a cape.
pub fn embrace(grid: &Grid, sea: &[bool]) -> Vec<f32> {
    smooth(grid, |c| if sea[c] { 0.0 } else { 1.0 }, 2000.0, 5000.0)
}

/// How much a shore with this share of land around is the bottom of a bay.
pub fn bay(land: f32) -> f64 {
    ramp((land as f64 - 0.57) / 0.09)
}

fn cape(land: f32) -> f64 {
    ramp((0.54 - land as f64) / 0.16)
}

/// How much each shore is the bottom of a cove, that only the fine relief shows.
fn coves(grid: &Grid, sea: &[bool]) -> Vec<f32> {
    let land = smooth(grid, |c| if sea[c] { 0.0 } else { 1.0 }, 500.0, 1500.0);
    each(land.len(), |c| ramp((land[c] as f64 - 0.57) / 0.1) as f32)
}

/// What the shape of the shore and the `coral` before it make of the wear by waves:
/// they turn towards the capes, and sand protects the bays.
pub fn exposure(land: f32, coral: f64) -> f64 {
    (1.0 - 0.7 * bay(land)) * (1.0 + 0.7 * cape(land)) * (1.0 - 0.5 * coral)
}

/// Lay the beaches on the fine relief.
pub fn lay(life: &Life, relief: &mut Relief) {
    /// Highest ground that a beach covers. Behind it stand cliffs.
    const HIGH: f64 = 11.0;
    /// Way behind a reef over which its sand comes ashore.
    const BEHIND: f64 = 3000.0;
    let grid = relief.grid;
    let sea = &relief.sea;
    let lens = Lens::new(&life.grid, grid, life.seed);
    let (land, cove) = (embrace(&grid, sea), coves(&grid, sea));
    let mud = reefs::mud(relief);
    let shore = way(&grid, |c| sea[c]);
    let coral = way(&grid, |c| relief.reefs.part[c] == 1);
    let [stretch, width] =
        [(250, 4500.0), (251, 1800.0)].map(|(key, w)| Noise::new(life.seed, key, w));
    // Widest at the bottom of a bay.
    let wide =
        |hollow: f64, x: f64, y: f64| (270.0 + 380.0 * hollow + 200.0 * width.at(x, y)).max(grid.h);
    let beach = each(grid.cells(), |c| {
        if relief.reefs.part[c] == 2 {
            return true;
        }
        let (x, y) = grid.place(c);
        let hollow = bay(land[c]).max(0.9 * cove[c] as f64);
        let bare = relief.water[c] == 0.0 && relief.ice[c] == 0.0 && relief.flow[c] < 1.0;
        if sea[c] || !bare || relief.z[c] > HIGH || shore[c] as f64 > wide(hollow, x, y) {
            return false;
        }
        let near = |k: usize| [life.sky[k].temp, life.sky[k].waves, life.lagoons.part[k]];
        let [temp, waves, dunes] = life.grid.between(near, lens.at(c));
        // Still water leaves mud. Ice grinds the shores of the far north.

        let bay = hollow * ramp((waves - 0.04) / 0.12);
        // Corals give sand to straight shores as well, but only here and there.
        let coral = ramp(1.5 * (1.0 - coral[c] as f64 / BEHIND)) * (0.3 + 0.7 * hollow);
        let sand = bay.max(coral) * ramp((temp + 1.0) / 4.0) * (1.0 - mud[c] as f64);
        dunes == 0.0 && sand + 0.4 * stretch.at(x, y) > 0.55
    });
    let near = way(&grid, |c| beach[c]);
    let shaped = each(grid.cells(), |c| {
        let z = relief.z[c];
        if beach[c] {
            // Gently up from the water, to a low ridge.
            let up = 0.8 + 2.4 * (shore[c] as f64 / 750.0).min(1.0);
            z.min(up).max(0.3)
        } else if sea[c] && near[c] < 800.0 && relief.reefs.part[c] == 0 {
            // The sand goes on under the water.
            z.max((-0.8 - 0.012 * near[c] as f64).min(z + 5.0))
        } else {
            z
        }
    });
    for (c, z) in shaped.into_iter().enumerate() {
        relief.sediment[c] = (relief.sediment[c] + z - relief.z[c]).max(0.0);
        if beach[c] {
            relief.sediment[c] = relief.sediment[c].max(3.0);
        }
        relief.z[c] = z;
    }
    relief.beach = beach;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bay_has_its_beach_and_a_headland_none() {
        let grid = Grid {
            rows: 80,
            cols: 80,
            h: 1000.0,
            pad: 0,
        };
        // Sea in the west, with a bay to the east and a headland to the west.
        let sea = grid.each(|i, j| {
            let bay = (15..27).contains(&i);
            let head = (50..60).contains(&i);
            j < if bay {
                52
            } else if head {
                28
            } else {
                40
            }
        });
        let land = embrace(&grid, &sea);
        let (bottom, head) = (land[21 * 80 + 52], land[55 * 80 + 28]);
        assert!(bay(bottom) > 0.9 && bay(head) < 0.05);
        assert!(bay(land[70 * 80 + 40]) < 0.3);
        assert!(exposure(head, 0.0) > 4.0 * exposure(bottom, 0.0));
    }
}
