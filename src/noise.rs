//! Smooth random fields in world coordinates, the same at every grid spacing.

use crate::grid::each;
use crate::random::Random;
use std::f64::consts::PI;

const SIDE: usize = 512;

#[derive(Clone)]
pub struct Noise {
    spacing: f64,
    turn: (f64, f64),
    slopes: Vec<(f64, f64)>,
}

impl Noise {
    pub fn new(seed: u64, key: u64, spacing: f64) -> Self {
        let mut random = Random::new(&[seed, 998, key]);
        // Each lattice is turned, or several fields would share their axes.
        let angle = random.unit() * PI;
        let turns: Vec<f64> = (0..SIDE * SIDE)
            .map(|_| random.uniform(0.0, 2.0 * PI))
            .collect();
        let slopes = each(turns.len(), |k| (turns[k].cos(), turns[k].sin()));
        Noise {
            spacing,
            turn: (angle.cos(), angle.sin()),
            slopes,
        }
    }

    /// Roughly between -1 and 1, most often within a half of zero.
    pub fn at(&self, x: f64, y: f64) -> f64 {
        let (c, s) = self.turn;
        let (u, v) = (
            (x * c + y * s) / self.spacing,
            (y * c - x * s) / self.spacing,
        );
        let (i, j) = (u.floor(), v.floor());
        let (a, b) = (u - i, v - j);
        let ease = |t: f64| t * t * t * (10.0 + t * (6.0 * t - 15.0));
        let (tx, ty) = (ease(a), ease(b));
        let wrap = |k: f64| (k as i64).rem_euclid(SIDE as i64) as usize;
        let corner = |di: usize, dj: usize| {
            let slope = self.slopes[(wrap(i) + di) % SIDE * SIDE + (wrap(j) + dj) % SIDE];
            slope.0 * (a - di as f64) + slope.1 * (b - dj as f64)
        };
        let z = (1.0 - tx) * (1.0 - ty) * corner(0, 0)
            + (1.0 - tx) * ty * corner(0, 1)
            + tx * (1.0 - ty) * corner(1, 0)
            + tx * ty * corner(1, 1);
        z * 2.15
    }
}
