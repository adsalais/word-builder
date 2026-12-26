//! Kinds of rock, and the layers they form under the map. Metres.

use crate::random::draw;
use crate::tables;
use std::f64::consts::PI;

pub struct Kind {
    pub name: &'static str,
    /// 0 to 1.
    pub strength: f64,
    pub permeability: f64,
    /// Weakness to frost and to dissolution.
    pub frost: f64,
    pub chemical: f64,
}

const fn kind(
    name: &'static str,
    strength: f64,
    permeability: f64,
    frost: f64,
    chemical: f64,
) -> Kind {
    Kind {
        name,
        strength,
        permeability,
        frost,
        chemical,
    }
}

pub const GRANITE: u8 = 0;
pub const BASALT: u8 = 1;
pub const ANDESITE: u8 = 2;
pub const LIMESTONE: u8 = 3;
pub const DOLOMITE: u8 = 4;
pub const SANDSTONE: u8 = 5;
pub const SCHIST: u8 = 6;
pub const SLATE: u8 = 7;
pub const GNEISS: u8 = 8;
pub const TUFF: u8 = 9;
pub const CLAY: u8 = 10;
pub const ALLUVIUM: u8 = 11;
pub const MORAINE: u8 = 12;
pub const SCREE: u8 = 13;
pub const ASH: u8 = 14;
pub const REGOLITH: u8 = 15;
pub const MUDSTONE: u8 = 16;
pub const SHALE: u8 = 17;
/// Massive sandstone that stands in cliffs.
pub const CLIFF: u8 = 18;
pub const CONGLOMERATE: u8 = 19;
pub const SAND: u8 = 20;
pub const QUARTZITE: u8 = 21;
pub const CHALK: u8 = 22;

/// Append only. The index is stored in the atlas.
pub const KINDS: [Kind; 23] = [
    kind("granite", 0.90, 0.09, 0.67, 0.32),
    kind("basalt", 0.86, 0.18, 0.54, 0.42),
    kind("andesite", 0.76, 0.14, 0.73, 0.47),
    kind("limestone", 0.57, 0.48, 0.68, 1.0),
    kind("dolomite", 0.72, 0.29, 0.55, 0.68),
    kind("sandstone", 0.48, 0.61, 0.81, 0.41),
    kind("schist", 0.44, 0.15, 0.98, 0.50),
    kind("slate", 0.68, 0.06, 0.89, 0.28),
    kind("gneiss", 0.84, 0.12, 0.60, 0.28),
    kind("tuff", 0.32, 0.56, 0.95, 0.69),
    kind("clay and silt", 0.09, 0.04, 0.52, 0.33),
    kind("alluvium", 0.16, 0.52, 0.41, 0.34),
    kind("moraine", 0.26, 0.34, 0.76, 0.37),
    kind("scree", 0.25, 0.72, 0.67, 0.24),
    kind("ash", 0.10, 0.39, 0.71, 0.64),
    kind("regolith", 0.19, 0.28, 0.52, 0.45),
    kind("mudstone", 0.33, 0.035, 0.86, 0.54),
    kind("shale", 0.14, 0.03, 0.90, 0.40),
    kind("massive sandstone", 0.80, 0.42, 0.45, 0.30),
    kind("conglomerate", 0.86, 0.30, 0.40, 0.25),
    kind("wind-blown sand", 0.06, 0.70, 0.30, 0.20),
    kind("quartzite", 0.95, 0.12, 0.35, 0.12),
    kind("chalk", 0.42, 0.55, 0.80, 0.95),
];

/// Ease of wearing, and permeability, of a rock weathered from 0 to 1.
pub fn physical(rock: u8, weathered: f64) -> (f64, f64) {
    let kind = &KINDS[rock as usize];
    let strength = kind.strength * (1.0 - 0.36 * weathered);
    (
        (1.7 - 1.5 * strength).clamp(0.2, 1.7),
        (kind.permeability + 0.13 * weathered).clamp(0.0, 0.8),
    )
}

/// What the layers under one place depend on.
pub struct Column {
    /// Ground before the run, and where uplift has carried it.
    pub before: f64,
    pub datum: f64,
    pub folds: f64,
    /// Volcanic rock on top: its thickness, and the part from a hot spot.
    pub cap: f64,
    pub hot: f64,
    /// Bottom of that cap.
    pub base: f64,
    /// Height of the sea.
    pub level: f64,
    /// Style of a tableland, and the top of its beds.
    pub table: Option<(u8, f64)>,
}

/// Folded and faulted sedimentary layers over a basement, cut by dykes.
pub struct Layers {
    dip: (f64, f64),
}

impl Layers {
    pub fn new(seed: u64) -> Self {
        let angle = draw(seed, "dip", 0, 0) * PI;
        Layers {
            dip: (angle.cos(), angle.sin()),
        }
    }

    /// Rock at a place, `z` metres above the sea.
    pub fn at(&self, (x, y): (f64, f64), z: f64, column: &Column) -> u8 {
        let (c, s) = self.dip;
        let (u, v) = (x * c + y * s, y * c - x * s);
        let before = column.before;
        let folds = column.folds.abs();
        // Inclined feeder sheets cut older layers near volcanic centres.
        if column.cap > 35.0 && z > column.base - 1100.0 {
            let dip = 0.24 * (u / 1930.0).sin() + 0.16 * (v / 1510.0).cos();
            let cross = v
                + 310.0 * (u / 1150.0).sin()
                + 200.0 * (v / 1030.0).cos()
                + dip * (z - column.base);
            let width = 13.0 + 6.0 * ((u + v) / 396.0).sin();
            if ((u - v) / 1120.0).cos() > -0.52 && (630.0 * (cross / 630.0).sin()).abs() < width {
                return if column.hot > column.cap * 0.5 {
                    BASALT
                } else {
                    ANDESITE
                };
            }
        }
        if let Some((style, top)) = column.table {
            return tables::rock(style, top - z);
        }
        let fault = ((u + 0.42 * v + 185.0 * (v / 513.0).sin() + 0.73 * (z + column.level))
            / 1820.0)
            .floor();
        let wave = (u / 820.0 + 1.4 * (v / 1650.0).sin()).sin();
        let basin = ((900.0 - before) / 1100.0).clamp(0.0, 1.0);
        let roof = column.datum - 0.28 * column.folds
            + 85.0 * wave
            + 39.0 * (1.7 * fault).sin()
            + 46.0 * ((u - v) / 2860.0).sin();
        // Each contact is measured down from the one above.
        let depth = roof - z;
        let first = 45.0 + 24.0 * (v / 1270.0).sin() + 35.0 * basin;
        let second = first + 87.0 + 45.0 * ((u + v) / 1950.0).sin() + 35.0 * basin;
        let third = second + 48.0 + 28.0 * (u / 730.0).sin();
        let bottom = third + 100.0 + 65.0 * basin + 45.0 * (v / 870.0).sin();
        if depth < first {
            match before {
                b if b < 230.0 => LIMESTONE,
                b if b < 460.0 => DOLOMITE,
                _ => SANDSTONE,
            }
        } else if depth < second {
            if folds > 175.0 { SCHIST } else { SLATE }
        } else if depth < third {
            LIMESTONE
        } else if depth < bottom {
            SANDSTONE
        } else if before < -500.0 {
            BASALT
        } else if folds > 220.0 {
            GNEISS
        } else {
            GRANITE
        }
    }
}
