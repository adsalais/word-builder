//! What grows where: biomes from climate, ground and water, and rare oases.

use crate::grid::{AROUND, Grid};
use crate::niches::{Niche, Water};
use crate::random::Random;
use crate::zones;

pub struct Biome {
    pub name: &'static str,
    pub rgb: [u8; 3],
}

const fn biome(name: &'static str, rgb: [u8; 3]) -> Biome {
    Biome { name, rgb }
}

pub const OCEAN: u8 = 0;
pub const LAKE: u8 = 1;
pub const ICE: u8 = 2;
pub const TUNDRA: u8 = 3;
pub const TAIGA: u8 = 4;
pub const TEMPERATE_FOREST: u8 = 5;
pub const TEMPERATE_RAINFOREST: u8 = 6;
pub const STEPPE: u8 = 7;
pub const COLD_DESERT: u8 = 8;
pub const MEDITERRANEAN: u8 = 9;
pub const HOT_DESERT: u8 = 10;
pub const SAVANNA: u8 = 11;
pub const TROPICAL_DRY_FOREST: u8 = 12;
pub const RAINFOREST: u8 = 13;
pub const ALPINE: u8 = 14;
pub const WETLAND: u8 = 15;
pub const MANGROVE: u8 = 16;
pub const SALT_FLAT: u8 = 17;
pub const FERTILE_VALLEY: u8 = 18;
pub const SEA_ICE: u8 = 19;
pub const SWAMP: u8 = 20;
pub const GLACIER: u8 = 21;
pub const SEMI_DESERT: u8 = 22;
pub const DRY_SCRUB: u8 = 23;
pub const SAND_SEA: u8 = 24;
pub const WHITE_DUNES: u8 = 25;
pub const CORAL_REEF: u8 = 26;
pub const BEACH: u8 = 27;
pub const BADLANDS: u8 = 28;
pub const MOOR: u8 = 29;
pub const CLOUD_FOREST: u8 = 30;
pub const HIGH_MOOR: u8 = 31;
pub const LAVA_FIELD: u8 = 32;
pub const FOG_DESERT: u8 = 33;
pub const GIANT_FOREST: u8 = 34;
pub const SALT_LAKE: u8 = 35;
pub const KELP_FOREST: u8 = 36;
pub const PINK_LAKE: u8 = 37;
pub const FLOODED_GRASSLAND: u8 = 38;
/// Before a glacier: milky with the rock that the ice has ground (`glaciers::thaw`). Only in the store.
pub const MELTWATER_LAKE: u8 = 39;

/// Biomes that are open water on land.
pub const LAKES: [u8; 3] = [LAKE, SALT_LAKE, PINK_LAKE];

/// Biomes that lie under the sea or on it.
pub const AT_SEA: [u8; 4] = [OCEAN, SEA_ICE, CORAL_REEF, KELP_FOREST];

/// Append only. The index is stored in the atlas.
pub const BIOMES: [Biome; 40] = [
    biome("ocean", [19, 59, 86]),
    biome("lake", [59, 164, 203]),
    biome("ice", [238, 246, 250]),
    biome("tundra", [158, 165, 140]),
    biome("taiga", [62, 96, 84]),
    biome("temperate forest", [88, 138, 72]),
    biome("temperate rainforest", [44, 112, 84]),
    biome("steppe", [184, 178, 108]),
    biome("cold desert", [190, 172, 148]),
    biome("mediterranean", [150, 150, 78]),
    biome("hot desert", [232, 200, 134]),
    biome("savanna", [206, 178, 84]),
    biome("tropical dry forest", [124, 158, 62]),
    biome("rainforest", [26, 104, 48]),
    biome("alpine", [142, 132, 128]),
    biome("wetland", [98, 146, 150]),
    biome("mangrove", [40, 128, 104]),
    biome("salt flat", [240, 232, 220]),
    biome("fertile valley", [112, 196, 72]),
    biome("sea ice", [206, 224, 234]),
    biome("swamp", [112, 98, 62]),
    biome("glacier", [176, 212, 232]),
    biome("semi-desert", [214, 158, 98]),
    biome("mediterranean scrub", [172, 144, 80]),
    biome("sand sea", [252, 220, 126]),
    biome("lagoon dunes", [250, 240, 228]),
    biome("coral reef", [255, 142, 124]),
    biome("sand beach", [255, 246, 196]),
    biome("badlands", [198, 104, 92]),
    biome("moor and peat bog", [136, 98, 120]),
    biome("cloud forest", [98, 172, 146]),
    biome("tropical high moor", [178, 194, 136]),
    biome("lava field", [62, 54, 60]),
    biome("fog desert", [206, 208, 204]),
    biome("giant tree forest", [16, 70, 74]),
    biome("salt lake", [146, 212, 200]),
    biome("kelp forest", [118, 122, 44]),
    biome("pink lake", [236, 128, 170]),
    biome("flooded grassland", [150, 206, 140]),
    biome("meltwater lake", [96, 176, 178]),
];

/// One cell as the plants see it.
pub struct Place {
    pub z: f64,
    pub slope: f64,
    pub sea: bool,
    pub lake: bool,
    /// Within one cell of the sea.
    pub shore: bool,
    pub ice: f64,
    /// Ice that flows down a valley.
    pub glacier: bool,
    /// Annual mean at the ground.
    pub temp: f64,
    /// Summer and winter rain, as annual rates.
    pub rain: [f64; 2],
    pub lat: f64,
    /// Share of the ground water that is full.
    pub stage: f64,
    /// Bottom of an evaporated lake.
    pub salt: bool,
    /// Rivers in m3/s, here and in the largest of the four cells beside.
    pub river: f64,
    pub beside: f64,
    /// Low land at the mouth of a river in a lake.
    pub swamp: bool,
    /// 1 at a lake, falling to 0 away from it, further from a large one.
    pub lakeside: f64,
    /// Influence of the sea, from 1 on the shore to 0 inland.
    pub maritime: f64,
    /// Influence of the sea and of the large lakes on the seasons.
    pub calm: f64,
    /// A small noise that interlaces neighbouring biomes at their border.
    pub blend: f64,
    pub water: Water,
    pub niche: Niche,
}

impl Place {
    pub fn biome(&self) -> u8 {
        let Place {
            z,
            temp,
            lat,
            blend,
            ..
        } = *self;
        let [summer, winter] = self.rain;
        let total = (summer + winter) / 2.0;
        // Open water keeps some of the summer for the winter.
        let swing = zones::swing(lat) * zones::steadied(self.calm);
        let cold = temp - swing;
        let warm = temp + swing + 3.0 * blend;
        let potential = zones::evaporation(total, temp).0;
        let wet = total / potential.max(0.05) * blend.exp();
        let desert = wet < zones::DESERT;
        let coastal = self.maritime + 0.4 * blend;
        let dry = wet < 0.4;

        // From what overrides everything down to what grows by default.
        if self.sea {
            return if temp + 3.0 * blend < -1.2 {
                SEA_ICE
            } else {
                OCEAN
            };
        }
        if self.lake {
            return match self.water {
                Water::Fresh => LAKE,
                Water::Salt => SALT_LAKE,
                Water::Pink => PINK_LAKE,
            };
        }
        if self.glacier {
            return GLACIER;
        }
        if self.ice > 20.0 || warm < 0.0 || lat < 40.0 && temp < 0.5 {
            return ICE;
        }
        let Niche {
            fog,
            grove,
            lava,
            gullies,
            brine,
            ..
        } = self.niche;
        // Plants are quick to come back where it rains.
        if lava > 5.0 * (0.5 + wet.min(2.0)) {
            return LAVA_FIELD;
        }
        // The tide reaches far into the flat land of a delta.
        let tidal = self.shore && z < 12.0 || self.slope < 0.002 && z < 5.0;
        // On a dry coast, mangroves need the fresh water of a river.
        let fresh = self.river > 4.0 || self.beside > 40.0;
        if tidal && cold > 17.0 && (wet > 0.4 || fresh) && !self.salt {
            return MANGROVE;
        }
        if self.swamp && warm > 9.0 {
            return SWAMP;
        }
        // A lake waters a belt around it.
        let belt = self.lakeside + 0.3 * blend > 0.5 && self.slope < 0.04;
        if belt && wet < 0.75 && warm > 12.0 && !self.salt && brine < 0.5 {
            return FERTILE_VALLEY;
        }
        // A river from wetter mountains keeps a green strip through dry country.
        let watered = self.river > 4.0 || self.beside > 40.0 && self.slope < 0.02;
        if watered && dry && warm > 12.0 && !self.salt {
            return FERTILE_VALLEY;
        }
        if self.salt && dry && temp > 4.0 {
            return SALT_FLAT;
        }
        if gullies > 0.5 && wet < 0.75 {
            return BADLANDS;
        }
        let flat = self.slope < 0.004 && z < 250.0;
        if flat && self.stage > 0.8 && wet > 0.75 && warm > 9.0 {
            // The marshes of the north are cool enough for peat.
            return if lat + 8.0 * blend > 47.0 {
                MOOR
            } else {
                WETLAND
            };
        }
        // Mountains of the tropics have no winter. Clouds hang on their flanks, and
        // above the trees grow giant herbs and tussocks.
        if lat + 8.0 * blend < 30.0 && z > 600.0 && wet > 0.75 && cold > -1.0 && temp < 19.0 {
            if temp + 1.5 * blend < 10.5 {
                return HIGH_MOOR;
            }
            return CLOUD_FOREST;
        }
        // Cold limits follow the warmest season, as the tree line does.
        if warm < 11.5 {
            let below = temp + zones::LAPSE * z.max(0.0) + zones::relief_cooling(z, lat);
            // Snow lies all year on high mountains, unless the air is dry.
            if below > 4.0 && warm < 5.5 && wet > 0.4 {
                return ICE;
            }
            return if below > 4.0 { ALPINE } else { TUNDRA };
        }
        if temp < 5.0 && wet >= 0.3 {
            return TAIGA;
        }
        // Dry summers and mild winters, near the sea only.
        let mild = cold > 5.0 && temp > 14.0 && lat > 24.0;
        if mild && summer < 0.52 * winter && !desert {
            // Low scrub on stony ground, towards the desert and the inland.
            if coastal > 0.42 && wet < 0.34 || coastal > 0.27 && coastal <= 0.42 && wet < 0.45 {
                return DRY_SCRUB;
            }
            if coastal > 0.42 && wet < 1.3 {
                return MEDITERRANEAN;
            }
        }
        if desert && fog + 0.6 * blend > 0.5 && z < 600.0 && temp > 10.0 {
            return FOG_DESERT;
        }
        if desert {
            return if temp + 5.0 * blend > 17.0 {
                HOT_DESERT
            } else {
                COLD_DESERT
            };
        }
        // Savanna thins out to thorn bushes on sand before the desert.
        if temp > 17.0 && wet < 0.36 {
            return SEMI_DESERT;
        }
        if cold > 15.0 {
            return if wet >= 0.95 && summer.min(winter) > 0.7 {
                RAINFOREST
            } else if wet >= 0.62 {
                TROPICAL_DRY_FOREST
            } else {
                SAVANNA
            };
        }
        // Far from the sea, drought opens the forest: savanna where it is hot,
        // steppe where winters are cold. Sea air keeps the coast green.
        if wet < 0.56 && temp > 18.0 {
            SAVANNA
        } else if wet < 0.56 && coastal < 0.3 {
            STEPPE
        } else if grove + 0.8 * blend > 0.5 && total > 0.9 && cold > 2.0 && z < 700.0 {
            GIANT_FOREST
        } else if total * blend.exp() > 1.35 {
            TEMPERATE_RAINFOREST
        } else {
            TEMPERATE_FOREST
        }
    }
}

/// Rare desert springs, as east, north and radius of the pond in metres. The
/// atlas only picks places. Ponds are far smaller than its cells, so the local
/// terrain shapes them. Springs favour low ground with a full aquifer.
/// `grid` has no padding here.
pub fn oases(
    seed: u64,
    grid: &Grid,
    biome: &[u8],
    z: &[f64],
    stage: &[f64],
    river: &[bool],
) -> Vec<[f64; 3]> {
    const MOST: usize = 40;
    const APART: f64 = 70000.0;
    let mut random = Random::new(&[seed, 160]);
    let mut score = Vec::with_capacity(grid.cells());
    for c in 0..grid.cells() {
        let luck = random.unit();
        if ![HOT_DESERT, COLD_DESERT].contains(&biome[c]) || river[c] {
            score.push(f64::NEG_INFINITY);
            continue;
        }
        let (i, j) = ((c / grid.cols) as isize, (c % grid.cols) as isize);
        let at = |y: isize, x: isize| {
            let y = (i + y).clamp(0, grid.rows as isize - 1) as usize;
            y * grid.cols + (j + x).clamp(0, grid.cols as isize - 1) as usize
        };
        let around: f64 = (-2..=2)
            .flat_map(|y| (-2..=2).map(move |x| (y, x)))
            .map(|(y, x)| z[at(y, x)])
            .sum();
        score.push(((around / 25.0 - z[c]) / 25.0).clamp(-1.0, 2.0) + stage[c] + 0.6 * luck);
    }
    let mut out = Vec::new();
    while out.len() < MOST {
        let mut best = 0;
        for c in 0..score.len() {
            if score[c] > score[best] {
                best = c;
            }
        }
        if score[best] == f64::NEG_INFINITY {
            break;
        }
        let (x, y) = grid.place(best);
        let shift = [0, 1].map(|_| random.uniform(-0.3, 0.3) * grid.h);
        out.push([x + shift[0], y + shift[1], random.uniform(140.0, 420.0)]);
        let gap = APART * random.uniform(0.7, 1.6);
        for (c, score) in score.iter_mut().enumerate() {
            let (px, py) = grid.place(c);
            if (px - x).powi(2) + (py - y).powi(2) < gap * gap {
                *score = f64::NEG_INFINITY;
            }
        }
    }
    out
}

/// Whether each cell lies within one cell of the sea.
pub fn shore(grid: &Grid, sea: &[bool]) -> Vec<bool> {
    grid.each(|i, j| {
        sea[i * grid.cols + j]
            || AROUND
                .iter()
                .filter_map(|&side| grid.near(i, j, side))
                .any(|k| sea[k])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: Place = Place {
        z: 100.0,
        slope: 0.01,
        sea: false,
        lake: false,
        shore: false,
        ice: 0.0,
        glacier: false,
        temp: 10.0,
        rain: [0.8, 0.8],
        lat: 48.0,
        stage: 0.3,
        salt: false,
        river: 0.0,
        beside: 0.0,
        swamp: false,
        lakeside: 0.0,
        maritime: 0.5,
        calm: 0.5,
        blend: 0.0,
        water: Water::Fresh,
        niche: Niche {
            fog: 0.0,
            grove: 0.0,
            lava: 0.0,
            gullies: 0.0,
            brine: 0.0,
            rocky: 0.0,
        },
    };

    #[test]
    fn climate_decides_the_biome() {
        let hot = Place {
            temp: 25.0,
            lat: 22.0,
            rain: [0.1, 0.1],
            ..PLAIN
        };
        assert_eq!(PLAIN.biome(), TEMPERATE_FOREST);
        assert_eq!(hot.biome(), HOT_DESERT);
        let grown = |rain: f64| Place {
            rain: [rain; 2],
            ..hot
        };
        assert_eq!(grown(0.5).biome(), SEMI_DESERT);
        assert_eq!(grown(0.8).biome(), SAVANNA);
        assert_eq!(
            Place {
                river: 300.0,
                ..hot
            }
            .biome(),
            FERTILE_VALLEY
        );
        assert_eq!(Place { salt: true, ..hot }.biome(), SALT_FLAT);
        let shore = Place {
            lakeside: 0.8,
            ..hot
        };
        assert_eq!(shore.biome(), FERTILE_VALLEY);
        assert_eq!(
            Place {
                swamp: true,
                ..shore
            }
            .biome(),
            SWAMP
        );
        let mist = Place {
            shore: true,
            z: 3.0,
            rain: [0.5; 2],
            ..hot
        };
        assert_eq!(mist.biome(), SEMI_DESERT);
        assert_eq!(
            Place {
                river: 30.0,
                ..mist
            }
            .biome(),
            MANGROVE
        );
        let coast = Place {
            temp: 17.0,
            lat: 36.0,
            rain: [0.25, 0.9],
            maritime: 0.9,
            ..PLAIN
        };
        assert_eq!(coast.biome(), MEDITERRANEAN);
        let drier = Place {
            rain: [0.1, 0.62],
            ..coast
        };
        assert_eq!(drier.biome(), DRY_SCRUB);
        let inland = Place {
            maritime: 0.1,
            temp: 19.0,
            ..coast
        };
        assert_eq!(inland.biome(), SAVANNA);
        let plain = |maritime| Place {
            maritime,
            temp: 9.0,
            rain: [0.3; 2],
            ..PLAIN
        };
        assert_eq!(plain(0.1).biome(), STEPPE);
        assert_eq!(plain(0.8).biome(), TEMPERATE_FOREST);
        let equator = Place {
            temp: 26.0,
            lat: 2.0,
            rain: [2.5, 2.5],
            ..PLAIN
        };
        assert_eq!(equator.biome(), RAINFOREST);
        assert_eq!(
            Place {
                temp: -1.0,
                z: 2900.0,
                ..equator
            }
            .biome(),
            ICE
        );
        assert_eq!(
            Place {
                temp: -2.0,
                lat: 66.0,
                rain: [0.4; 2],
                ..PLAIN
            }
            .biome(),
            TUNDRA
        );
    }

    #[test]
    fn niches_hold_the_rarer_biomes() {
        let niche = Niche::default();
        let hot = Place {
            temp: 24.0,
            lat: 22.0,
            rain: [0.2; 2],
            ..PLAIN
        };
        let fog = Niche { fog: 1.0, ..niche };
        assert_eq!(Place { niche: fog, ..hot }.biome(), FOG_DESERT);
        let gullies = Niche {
            gullies: 1.0,
            ..niche
        };
        assert_eq!(
            Place {
                niche: gullies,
                rain: [0.6; 2],
                ..hot
            }
            .biome(),
            BADLANDS
        );
        let lake = Place { lake: true, ..hot };
        assert_eq!(lake.biome(), LAKE);
        assert_eq!(
            Place {
                water: Water::Salt,
                ..lake
            }
            .biome(),
            SALT_LAKE
        );
        // Lava of the same age is still bare in a desert, and green in the rain.
        let lava = Niche { lava: 6.0, ..niche };
        assert_eq!(Place { niche: lava, ..hot }.biome(), LAVA_FIELD);
        assert_ne!(
            Place {
                niche: lava,
                ..PLAIN
            }
            .biome(),
            LAVA_FIELD
        );

        let coast = Place {
            temp: 8.0,
            rain: [1.2; 2],
            maritime: 0.9,
            calm: 0.9,
            lat: 54.0,
            ..PLAIN
        };
        let marsh = Place {
            stage: 0.9,
            slope: 0.001,
            z: 20.0,
            ..coast
        };
        assert_eq!(coast.biome(), TEMPERATE_FOREST);
        assert_eq!(marsh.biome(), MOOR);
        assert_eq!(Place { lat: 38.0, ..marsh }.biome(), WETLAND);
        let grove = Niche {
            grove: 1.0,
            ..niche
        };
        let mild = Place {
            temp: 12.0,
            lat: 42.0,
            niche: grove,
            ..coast
        };
        assert_eq!(mild.biome(), GIANT_FOREST);

        let mountain = |temp, z| Place {
            temp,
            z,
            lat: 8.0,
            rain: [1.8; 2],
            ..PLAIN
        };
        assert_eq!(mountain(15.0, 1500.0).biome(), CLOUD_FOREST);
        assert_eq!(mountain(7.0, 2100.0).biome(), HIGH_MOOR);
        assert_eq!(mountain(24.0, 300.0).biome(), RAINFOREST);
    }
}
