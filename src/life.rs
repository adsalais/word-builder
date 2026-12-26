//! What decides the biomes, kept from the simulation so that the fine relief can
//! find its own.

use crate::biomes::{BEACH, COLD_DESERT, CORAL_REEF, HOT_DESERT, Place, SAND_SEA};
use crate::dunes::Sands;
use crate::grid::{Grid, each};
use crate::relief::{Lens, Relief};
use crate::towers::Towers;
use crate::wonders::{self, Lagoons};
use crate::zones;

/// What changes slowly from place to place.
#[derive(Clone, Copy, Default)]
pub struct Sky {
    /// Mean temperature at sea level.
    pub temp: f64,
    pub lat: f64,
    pub rain: [f64; 2],
    /// As in `Place`.
    pub stage: f64,
    pub slope: f64,
    pub lakeside: f64,
    pub maritime: f64,
    pub calm: f64,
    pub blend: f64,
    /// Strength of the waves.
    pub waves: f64,
}

/// What a cell of the simulation is or is not.
#[derive(Clone, Copy, Default)]
pub struct Traits {
    pub shore: bool,
    pub salt: bool,
    pub swamp: bool,
}

pub struct Life {
    pub seed: u64,
    pub grid: Grid,
    pub sky: Vec<Sky>,
    pub traits: Vec<Traits>,
    /// Oases: east, north and radius in metres.
    pub oases: Vec<[f64; 3]>,
    pub sands: Sands,
    pub lagoons: Lagoons,
    pub towers: Towers,
}

impl Life {
    /// Biome of each cell of the fine relief.
    pub fn biomes(&self, relief: &Relief) -> Vec<u8> {
        /// Least depth of a lake, and of ice, in metres.
        const LAKE: f64 = 0.5;
        const ICE: f64 = 5.0;
        /// Least sand of a sand sea.
        const SAND: f64 = 2.0;
        /// Way from a river that its water reaches, from a big one and from any.
        const WIDE: f64 = 2000.0;
        const NARROW: f64 = 500.0;
        let grid = &relief.grid;
        let n = grid.cells();
        let mut river = vec![0f32; n];
        let mut beside = vec![0f32; n];
        // Weaker rivers change nothing.
        for c in (0..n).filter(|&c| relief.flow[c] > 4.0 && relief.water[c] < LAKE) {
            let flow = relief.flow[c] as f32;
            let spread = |v: &mut [f32], reach: f64| {
                let wide = (reach / grid.h) as isize;
                for (y, x) in (-wide..=wide).flat_map(|y| (-wide..=wide).map(move |x| (y, x))) {
                    if y * y + x * x > wide * wide {
                        continue;
                    }
                    if let Some(k) = grid.near(c / grid.cols, c % grid.cols, (y, x)) {
                        v[k] = v[k].max(flow);
                    }
                }
            };
            spread(&mut river, NARROW);
            if flow > 40.0 {
                spread(&mut beside, WIDE);
            }
        }
        let lens = Lens::new(&self.grid, *grid, self.seed);
        each(n, |c| {
            if relief.sea[c] && relief.reefs.part.get(c).is_some_and(|v| *v > 0) {
                return CORAL_REEF;
            }
            if relief.beach[c] {
                return BEACH;
            }
            let at = lens.at(c);
            let near = |k: usize| {
                let s = &self.sky[k];
                let [summer, winter] = s.rain;
                [
                    s.temp, s.lat, summer, winter, s.stage, s.slope, s.lakeside, s.maritime,
                    s.calm, s.blend,
                ]
            };
            let [
                temp,
                lat,
                summer,
                winter,
                stage,
                slope,
                lakeside,
                maritime,
                calm,
                blend,
            ] = self.grid.between(near, at);
            let Traits { shore, salt, swamp } = self.traits[lens.cell(at)];
            // A dune has the climate of the ground under it.
            let z = relief.z[c] - relief.sand[c];
            let icy = relief.ice[c] > ICE;
            let biome = Place {
                z,
                slope,
                sea: relief.sea[c],
                lake: relief.water[c] > LAKE && !icy,
                shore,
                ice: if icy { f64::INFINITY } else { 0.0 },
                glacier: icy && relief.glacier[c],
                temp: zones::at_ground(temp, z, lat),
                rain: [summer, winter],
                lat,
                stage,
                salt,
                river: river[c] as f64,
                beside: beside[c] as f64,
                swamp,
                lakeside,
                maritime,
                calm,
                blend,
            }
            .biome();
            if relief.sand[c] > SAND && [HOT_DESERT, COLD_DESERT].contains(&biome) {
                return SAND_SEA;
            }
            let part = self.grid.between(|k| [self.lagoons.part[k]], at)[0];
            if relief.sand[c] > 0.0 {
                wonders::biome(biome, part)
            } else {
                biome
            }
        })
    }
}
