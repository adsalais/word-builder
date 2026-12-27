//! What decides the biomes, kept from the simulation so that the fine relief can
//! find its own.

use crate::beaches::smooth;
use crate::biomes::{
    BEACH, COLD_DESERT, CORAL_REEF, DRY_SCRUB, FLOODED_GRASSLAND, HOT_DESERT, KELP_FOREST, Place,
    SALT_FLAT, SAND_SEA, SAVANNA, SEMI_DESERT, SWAMP,
};
use crate::dunes::Sands;
use crate::flood::basins;
use crate::grid::{Grid, each, ramp};
use crate::hollows::{Hollows, Marsh};
use crate::niches::{Niche, Water};
use crate::noise::Noise;
use crate::reefs;
use crate::relief::{Lens, Relief};
use crate::scars::{Meteor, Valley};
use crate::towers::Towers;
use crate::wonders::{self, Lagoons, PinkLake};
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
    pub water: Water,
}

pub struct Life {
    pub seed: u64,
    pub grid: Grid,
    pub sky: Vec<Sky>,
    pub traits: Vec<Traits>,
    pub niches: Vec<Niche>,
    /// Oases: east, north and radius in metres.
    pub oases: Vec<[f64; 3]>,
    pub sands: Sands,
    pub lagoons: Lagoons,
    pub pink: PinkLake,
    pub towers: Towers,
    pub hollows: Hollows,
    pub valley: Valley,
    pub meteor: Meteor,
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
        // A lake is salt as a whole. Its shores differ a little on the two maps.
        let mut water = vec![Water::Fresh; n];
        for lake in basins(grid, &each(n, |c| relief.water[c] > LAKE)) {
            let count = |kind: Water| {
                let same = |c: &&usize| self.traits[lens.cell(lens.at(**c))].water == kind;
                lake.iter().filter(same).count()
            };
            let (salt, pink) = (count(Water::Salt), count(Water::Pink));
            if 2 * (salt + pink) > lake.len() {
                let kind = if pink > salt {
                    Water::Pink
                } else {
                    Water::Salt
                };
                lake.into_iter().for_each(|c| water[c] = kind);
            }
        }
        let kelp = self.kelp(relief, &lens);
        // Lava runs down the low ground, in tongues.
        let wide = smooth(grid, |c| relief.z[c].max(0.0), 1000.0, 1600.0);
        let tongues = [(317, 5200.0), (318, 1700.0)].map(|(k, w)| Noise::new(self.seed, k, w));

        each(n, |c| {
            if relief.sea[c] && relief.reefs.part.get(c).is_some_and(|v| *v > 0) {
                return CORAL_REEF;
            }
            if relief.beach[c] {
                return BEACH;
            }
            match relief.marsh.get(c) {
                Some(Marsh::Flooded) => return FLOODED_GRASSLAND,
                Some(Marsh::Reeds) => return SWAMP,
                Some(Marsh::Island) => return SAVANNA,
                _ => (),
            }
            if kelp[c] {
                return KELP_FOREST;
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
            let Traits {
                shore, salt, swamp, ..
            } = self.traits[lens.cell(at)];
            let mut niche = Niche::from(self.grid.between(|k| self.niches[k].values(), at));
            if niche.lava > 0.5 {
                let (x, y) = grid.place(c);
                let low = ((wide[c] as f64 - relief.z[c]) / 45.0).clamp(-0.6, 0.8);
                let luck = 0.9 * tongues[0].at(x, y) + 0.5 * tongues[1].at(x, y);
                niche.lava *= (0.75 + low + luck).max(0.0);
            }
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
                water: water[c],
                niche,
            }
            .biome();
            let [x, y] = lens.metres(c);
            if [HOT_DESERT, SEMI_DESERT, DRY_SCRUB, SALT_FLAT].contains(&biome)
                && self.hollows.grassy(x, y, biome == SALT_FLAT)
            {
                return SAVANNA;
            }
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

    /// Forests of kelp: on the rocky floor of cold and lively water, where light
    /// still falls.
    fn kelp(&self, relief: &Relief, lens: &Lens) -> Vec<bool> {
        let grid = &relief.grid;
        let [stretch, gaps] =
            [(315, 21000.0), (316, 2600.0)].map(|(key, w)| Noise::new(self.seed, key, w));
        let mud = reefs::mud(relief);
        let shore = reefs::way(grid, |c| !relief.sea[c]);
        each(grid.cells(), |c| {
            if !relief.sea[c] || !(-32.0..-3.0).contains(&relief.z[c]) || shore[c] > 5000.0 {
                return false;
            }
            let near = |k: usize| [self.sky[k].temp, self.sky[k].waves, self.niches[k].rocky];
            let [temp, waves, rocky] = self.grid.between(near, lens.at(c));
            let cold = ramp((temp - 3.0) / 2.0) * ramp((16.5 - temp) / 2.0);
            let floor = rocky * ramp((waves - 0.05) / 0.1) * (1.0 - mud[c] as f64);
            let (x, y) = grid.place(c);
            cold * floor + 0.9 * stretch.at(x, y) + 0.45 * gaps.at(x, y) > 0.95
        })
    }
}
