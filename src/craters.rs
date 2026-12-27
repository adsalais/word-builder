//! The true shape of the two young craters: the one of a giant volcano and the one of a
//! meteor. No cell of the relief is fine enough for their walls, and erosion wears them
//! as if they were old. So they are stamped again after it, on the fine relief and on
//! the finest cells (`Land` in `local.rs`), from the same shape. Metres.

use crate::grid::ramp;
use crate::noise::Noise;
use crate::ribs;
use crate::wonders::{CRATER, METEOR};
use std::f64::consts::PI;

/// Radius of the giant crater at its rim, way down from the rim to the floor, and way
/// over which the cone falls outside.
pub const RIM: f64 = 10500.0;
const WALL: f64 = 1500.0;
pub const CONE: f64 = 13000.0;
/// Height of its rim over the country, and depth of the floor under the rim.
pub const TALL: f64 = 360.0;
pub const DEPTH: f64 = 640.0;

/// Radius of the meteor crater at its rim, its depth under the rim, and the height of the
/// rim over the plain.
pub const PIT: f64 = 1300.0;
pub const DEEP: f64 = 335.0;
const LIP: f64 = 80.0;

#[derive(Clone)]
pub struct Crater {
    pub kind: u8,
    pub at: [f64; 2],
    /// The lowest part of the floor of the giant crater.
    pub lake: [f64; 2],
    bend: [Noise; 4],
    seed: u64,
}

impl Crater {
    /// None for the other wonders.
    pub fn new(seed: u64, kind: u8, at: [f64; 2]) -> Option<Self> {
        let widths = match kind {
            CRATER => [9000.0, 2600.0, 1100.0, 14000.0],
            METEOR => [1500.0, 500.0, 230.0, 2600.0],
            _ => return None,
        };
        let key = seed ^ (kind as u64) << 8;
        let turn = Noise::new(seed ^ kind as u64, 346, 1000.0).at(at[0], at[1]) * 3.0 * PI;
        let [x, y] = at;
        Some(Crater {
            kind,
            at,
            lake: [x + 0.4 * RIM * turn.cos(), y + 0.4 * RIM * turn.sin()],
            bend: std::array::from_fn(|k| Noise::new(key, 370 + k as u64, widths[k])),
            seed,
        })
    }

    pub fn radius(&self) -> f64 {
        if self.kind == CRATER { RIM } else { PIT }
    }

    /// Way over which it changes the ground.
    pub fn reach(&self) -> f64 {
        if self.kind == CRATER {
            1.4 * (RIM + CONE)
        } else {
            3.4 * PIT
        }
    }

    /// Way from the middle in radii of the rim, which is not quite round. Slides have
    /// bitten into it.
    pub fn far(&self, x: f64, y: f64) -> f64 {
        let far = (x - self.at[0]).hypot(y - self.at[1]) / self.radius();
        let [wide, small, bites] = [0, 1, 2].map(|k| self.bend[k].at(x, y));
        let parts = if self.kind == CRATER {
            [0.09, 0.045, 0.022]
        } else {
            [0.06, 0.025, 0.008]
        };
        far * (1.0 + parts[0] * wide + parts[1] * small + parts[2] * bites)
    }

    /// Part of the way from the country up to the rim, outside.
    pub fn near(&self, far: f64) -> f64 {
        if self.kind == CRATER {
            (1.0 - (far - 1.0).max(0.0) * RIM / CONE).max(0.0).powf(1.9)
        } else {
            far.max(1.0).powi(-3) * ramp((3.2 - far) / 1.4)
        }
    }

    /// Height over the country around.
    pub fn height(&self, x: f64, y: f64) -> f64 {
        let far = self.far(x, y);
        if self.kind == METEOR {
            if far >= 1.0 {
                return LIP * self.near(far);
            }
            // A flat floor of fallen rubble, then steeper and steeper walls, and a cliff.
            let up = ((far - 0.36) / 0.64).max(0.0);
            let up = 0.76 * up.powf(1.7) + 0.24 * ramp((up - 0.86) / 0.14);
            return LIP - DEEP * (1.0 - up);
        }
        let top = TALL * (1.0 + 0.22 * self.bend[3].at(x, y));
        if far >= 1.0 {
            return top * self.near(far);
        }
        let way = (x - self.lake[0]).hypot(y - self.lake[1]);
        // The floor falls gently to a small lake.
        let bowl = 9.0 * ramp((2300.0 - way) / 1500.0);
        let floor = TALL - DEPTH + 70.0 * way / (1.5 * RIM) + 3.0 * self.bend[1].at(x, y) - bowl;
        // A cliff under the rim, then rubble down to the floor.
        let down = ((1.0 - far) * RIM / WALL).min(1.0);
        let down = 0.42 * ramp(down / 0.2) + 0.58 * (1.0 - (1.0 - down).powf(1.8));
        top + down * (floor - top)
    }

    /// Mean height over a cell of side `h`.
    pub fn mean(&self, h: f64, x: f64, y: f64) -> f64 {
        const TIMES: usize = 6;
        let step = |k: usize| h * ((k as f64 + 0.5) / TIMES as f64 - 0.5);
        let sum: f64 = (0..TIMES * TIMES)
            .map(|k| self.height(x + step(k % TIMES), y + step(k / TIMES)))
            .sum();
        sum / (TIMES * TIMES) as f64
    }

    /// How much of the ground is that of the crater itself, not worn yet.
    pub fn fresh(&self, x: f64, y: f64) -> f64 {
        let far = self.far(x, y);
        if self.kind == CRATER {
            1.0 - ramp((far - 1.04) / 0.16)
        } else {
            1.0 - ramp((far - 1.9) / 0.9)
        }
    }

    /// The small relief of its walls and of what it threw out, for the finest cells.
    pub fn grain(&self, x: f64, y: f64) -> f64 {
        const STEP: f64 = 25.0;
        let slope = |a: [f64; 2], b: [f64; 2]| {
            (self.height(b[0], b[1]) - self.height(a[0], a[1])) / (2.0 * STEP)
        };
        let east = slope([x - STEP, y], [x + STEP, y]);
        let north = slope([x, y - STEP], [x, y + STEP]);
        let fall = [east, north, east.hypot(north)];
        let widths: &[f64] = if self.kind == CRATER {
            &[640.0, 300.0, 140.0]
        } else {
            &[190.0, 95.0]
        };
        let ribs = widths
            .iter()
            .map(|w| ribs::at(self.seed ^ *w as u64, *w, (x, y), fall));
        let blocks = if self.kind == METEOR {
            let far = self.far(x, y);
            let [wide, small] = [1, 2].map(|k| self.bend[k].at(x, y));
            // Heaps here and there, of no single size.
            let heap = 5.0 * small * ramp(0.4 + 1.6 * wide) + 5.0 * wide;
            heap * ramp((far - 0.95) / 0.1) * ramp((2.4 - far) / 1.2)
        } else {
            0.0
        };
        let much = if self.kind == CRATER { 0.9 } else { 0.5 };
        much * ribs.sum::<f64>() + blocks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn young_craters_have_steep_walls_and_a_flat_floor() {
        for (kind, steep) in [(CRATER, 0.7), (METEOR, 0.8)] {
            let crater = Crater::new(3, kind, [50000.0, 50000.0]).unwrap();
            let at = |far: f64| crater.height(50000.0 + far * crater.radius(), 50000.0);
            let step = 30.0 / crater.radius();
            let most = (0..400)
                .map(|k| (at(0.7 + 0.001 * k as f64 + step) - at(0.7 + 0.001 * k as f64)) / 30.0);
            let most = most.fold(0.0, f64::max);
            assert!(most > steep, "{most}");
            assert!((at(0.05) - at(-0.05)).abs() < 25.0);
            assert!(at(0.0) < -200.0);
        }
        assert!(Crater::new(3, crate::wonders::RING_LAKE, [0.0; 2]).is_none());
    }
}
