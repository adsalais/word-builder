//! Moisture carried by the wind. Depths are metres of water per year.

use crate::grid::{Grid, each};
use crate::zones;
use rayon::prelude::*;

/// Sideways spread of moist air, variance per metre travelled over 2 h.
const MIXING: f64 = 30000.0;
/// Climb in metres that wrings out most of the vapour.
const LIFT: f64 = 2300.0;
/// Rain near a coast where the air is neither lifted nor sinking.
const VAPOUR: f64 = 195000.0;
/// Share of the evaporated water that falls again further down the wind.
const RECYCLED: f64 = 0.62;

pub struct Climate {
    /// Summer and winter rain, each as an annual rate.
    pub rain: [Vec<f64>; 2],
    /// Rain that neither plants nor soil take.
    pub liquid: Vec<f64>,
    pub lake_loss: Vec<f64>,
}

impl Climate {
    pub fn mean(&self, c: usize) -> f64 {
        (self.rain[0][c] + self.rain[1][c]) / 2.0
    }
}

/// One wind crossing the whole map.
struct Wind {
    /// As in `Grid::turned`.
    turn: usize,
    /// Drift by one lane every second step, to the left or right of the path.
    /// Winds along the grid axes alone would rule straight edges into the rain.
    slant: isize,
}

struct Air<'a> {
    grid: &'a Grid,
    height: &'a [f64],
    sea: &'a [bool],
    /// Vapour the air can hold.
    room: &'a [f64],
    /// Readiness of the air to rain.
    rise: &'a [f64],
    source: Option<&'a [f64]>,
}

impl Wind {
    fn blow(&self, air: &Air) -> Vec<f64> {
        let grid = air.grid;
        let h = grid.h;
        let (lanes, steps) = if self.turn % 2 == 0 {
            (grid.rows, grid.cols)
        } else {
            (grid.cols, grid.rows)
        };
        let path = h * 1f64.hypot(0.5);
        let falling = 1.0 - (-path / 16000.0).exp();
        let mixing = (MIXING / h).round().max(1.0) as usize;
        let mut rain = vec![0.0; grid.cells()];
        let mut vapour = vec![0.0; lanes];
        let mut cloud = vec![0.0; lanes];
        let mut last = vec![0.0; lanes];
        let mut spare = vec![0.0; lanes];
        for step in 0..steps {
            if step % 2 == 1 {
                // The air that leaves the side of the map is gone.
                for v in [&mut vapour, &mut cloud, &mut last] {
                    if self.slant > 0 {
                        v.copy_within(..lanes - 1, 1);
                        v[0] = 0.0;
                    } else {
                        v.copy_within(1.., 0);
                        v[lanes - 1] = 0.0;
                    }
                }
            }
            // Eddies spread moisture sideways, or each lane would rain on its own.
            for _ in 0..mixing {
                mix(&mut vapour, &mut spare);
                mix(&mut cloud, &mut spare);
            }
            for lane in 0..lanes {
                let c = grid.turned(self.turn, lane, step);
                let v = &mut vapour[lane];
                if air.sea[c] {
                    *v = v.max(VAPOUR * air.room[c]);
                }
                if let Some(source) = air.source {
                    *v += source[c] * h;
                }
                let height = air.height[c].max(0.0);
                let climb = (height - last[lane]).max(0.0);
                last[lane] = height;
                let rise = air.rise[c];
                let share =
                    -(-path / 260000.0 * rise - climb / LIFT * (0.25 + rise).min(1.0)).exp_m1();
                let condensed = share * *v;
                *v -= condensed;
                cloud[lane] += condensed;
                let release = cloud[lane] * falling;
                cloud[lane] -= release;
                rain[c] = release / h;
            }
        }
        rain
    }
}

fn mix(v: &mut Vec<f64>, spare: &mut Vec<f64>) {
    let end = v.len() - 1;
    spare[0] = v[0] + 0.25 * (v[1] - v[0]);
    for (out, v) in spare[1..].iter_mut().zip(v.windows(3)) {
        *out = v[1] + (0.25 * (v[2] - v[1]) - 0.25 * (v[1] - v[0]));
    }
    spare[end] = v[end] - 0.25 * (v[end] - v[end - 1]);
    std::mem::swap(v, spare);
}

/// `temp` is the mean at sea level, `stored` the depth of the lakes. `dryness`
/// from 0 to 1 sets how dry the sinking air is, world by world.
pub fn climate(
    ground: &Grid,
    z: &[f64],
    sea: &[bool],
    stored: &[f64],
    temp: &[f64],
    lat: &[f64],
    dryness: f64,
) -> Climate {
    // Wind passes over relief finer than the tuned grid without feeling it.
    let times = ground.detail();
    let grid = &ground.coarser(times);
    let n = grid.cells();
    let height = grid.average(times, |c| z[c].max(0.0));
    let water = grid.average(times, |c| if sea[c] { 1.0 } else { 0.0 });
    let water: Vec<bool> = water.iter().map(|&v| v >= 0.5).collect();
    let warmth = grid.average(times, |c| temp[c]);
    let north = grid.average(times, |c| lat[c]);
    // Warm air holds more vapour. Sinking air is dry.
    let room = each(n, |c| {
        (0.045 * (warmth[c] - 15.0)).exp().clamp(0.4, 1.7)
            * (1.0 - 0.93 * dryness * zones::bump(north[c], 25.0, 11.0))
    });
    let seasons = [zones::SHIFT, -zones::SHIFT].map(|shift| {
        // In northern summer the belts move north. The thermal equator stays on
        // the map, so both seasons rain at its southern edge.
        let local = |c: usize| {
            let lat = north[c];
            let blend = ((lat - 12.0) / 12.0).clamp(0.0, 1.0);
            (1.0 - blend) * (lat - 0.5 * (shift + zones::SHIFT)).abs() + blend * (lat - shift)
        };
        (
            each(n, |c| zones::belts(local(c))),
            each(n, |c| zones::winds(local(c))),
        )
    });
    let fall = |source: Option<&[f64]>| -> [Vec<f64>; 2] {
        let runs: Vec<Vec<f64>> = (0..16)
            .into_par_iter()
            .map(|k| {
                let (rise, winds) = &seasons[k / 8];
                let turn = k % 8 / 2;
                let wind = Wind {
                    turn,
                    slant: if k % 2 == 0 { -1 } else { 1 },
                };
                let air = Air {
                    grid,
                    height: &height,
                    sea: &water,
                    room: &room,
                    rise,
                    source,
                };
                let mut rain = wind.blow(&air);
                for (v, w) in rain.iter_mut().zip(winds) {
                    *v *= 0.5 * w[turn];
                }
                rain
            })
            .collect();
        [0, 8].map(|first| {
            let rain = each(n, |c| runs[first..first + 8].iter().map(|r| r[c]).sum());
            ground.refine(times, &rain)
        })
    };
    let first = fall(None);
    let losses = each(z.len(), |c| {
        if sea[c] {
            return (0.0, 0.0);
        }
        let warmth = zones::at_ground(temp[c], z[c], lat[c]);
        let (potential, loss) = zones::evaporation((first[0][c] + first[1][c]) / 2.0, warmth);
        (loss, (stored[c] / 2000.0).min((potential - loss).max(0.0)))
    });
    let source = grid.average(times, |c| RECYCLED * losses[c].0 + losses[c].1);
    let mut rain = fall(Some(&source));
    for season in &mut rain {
        crate::grid::update(season, |c, v| {
            if sea[c] {
                *v = 0.0;
            }
        });
    }
    let liquid = each(z.len(), |c| {
        let mean = (rain[0][c] + rain[1][c]) / 2.0;
        let warmth = zones::at_ground(temp[c], z[c], lat[c]);
        (mean - zones::evaporation(mean, warmth).1).max(0.0)
    });
    Climate {
        rain,
        liquid,
        lake_loss: losses.iter().map(|v| v.1).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_is_wet_before_the_wind_and_dry_behind() {
        let grid = Grid {
            rows: 40,
            cols: 120,
            h: 4000.0,
            pad: 0,
        };
        let height = grid.each(|_, j| {
            let ridge = 2500.0 * (-((j as f64 - 60.0) / 6.0).powi(2)).exp();
            if j < 20 { -100.0 } else { 50.0 + ridge }
        });
        let sea: Vec<bool> = height.iter().map(|&v| v < 0.0).collect();
        let one = vec![1.0; height.len()];
        let air = Air {
            grid: &grid,
            height: &height,
            sea: &sea,
            room: &one,
            rise: &one,
            source: None,
        };
        let rain = Wind { turn: 0, slant: 1 }.blow(&air);
        let at = |j: usize| rain[20 * 120 + j];
        assert!(at(57) > 1.4 * at(30) && at(90) < 0.1 * at(30));
        // Every turn sees each cell once.
        for turn in 0..4 {
            let (lanes, steps) = if turn % 2 == 0 { (40, 120) } else { (120, 40) };
            let mut seen = vec![0; grid.cells()];
            (0..lanes).for_each(|l| (0..steps).for_each(|s| seen[grid.turned(turn, l, s)] += 1));
            assert!(seen.iter().all(|&k| k == 1));
        }
    }
}
