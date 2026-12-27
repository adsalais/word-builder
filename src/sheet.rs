//! The sheet that goes with a baked world: what the game has to know before its tiles.

use crate::atlas::{Layer, Values, load};
use crate::biomes::{
    BIOMES, FERTILE_VALLEY, KELP_FOREST, LAKES, MEDITERRANEAN, OCEAN, TEMPERATE_FOREST,
    TEMPERATE_RAINFOREST,
};
use crate::wonders;
use std::collections::BTreeSet;
use std::io;
use std::path::Path;
use world_store::about::{About, Biome, FORMAT, Wonder};
use world_store::tiles::{ATLAS, side};

/// Cells of the atlas between two places looked at for the start, and how far each one
/// looks around: 5 and 8 km.
const APART: usize = 16;
const AROUND: usize = 24;
/// Mild countries, where a game may start.
const MILD: [u8; 4] = [
    TEMPERATE_FOREST,
    TEMPERATE_RAINFOREST,
    MEDITERRANEAN,
    FERTILE_VALLEY,
];

/// The sheet of a saved atlas whose finest tiles are of level `finest`.
pub fn about(path: &Path, finest: u32) -> io::Result<About> {
    let layers = load(path, &["seed", "wonders", "fine_biome", "fine_z"])?;
    let [seed, wonders, biome, z] = &layers[..] else {
        unreachable!("as many as asked for");
    };
    let (Values::I32(seed), Values::F64(list), Values::U8(biome), Values::F32(height)) =
        (&seed.values, &wonders.values, &biome.values, &z.values)
    else {
        panic!("layer of another type");
    };
    let size = |l: &Layer| [l.shape[1], l.shape[0]];
    let named = |b: &crate::biomes::Biome| Biome {
        name: b.name.to_string(),
        rgb: b.rgb,
    };
    let wonder = |v: &[f64; 4]| Wonder {
        name: wonders::NAMES[v[0] as usize - 1].to_string(),
        at: [v[1], v[2]],
        area: v[3],
    };
    Ok(About {
        format: FORMAT,
        seed: seed[0] as u32,
        size: size(z),
        finest,
        start: start(biome, height, size(z)),
        biomes: BIOMES.iter().map(named).collect(),
        wonders: list.as_chunks::<4>().0.iter().map(wonder).collect(),
    })
}

/// Low ground in a mild country, where the most kinds of land and the most relief are
/// near. The middle of the map in a world without such a place.
fn start(biome: &[u8], height: &[f32], [cols, rows]: [usize; 2]) -> [f64; 2] {
    let score = |x: usize, y: usize| {
        let here = y * cols + x;
        if !MILD.contains(&biome[here]) || !(3.0..250.0).contains(&height[here]) {
            return None;
        }
        let around = (y - AROUND..y + AROUND).step_by(3).flat_map(|i| {
            (x - AROUND..x + AROUND)
                .step_by(3)
                .map(move |j| i * cols + j)
        });
        let (mut kinds, mut top) = (BTreeSet::new(), 0f32);
        for c in around {
            top = top.max(height[c]);
            // Kinds of sea do not show from the land.
            let sea = [OCEAN, KELP_FOREST].contains(&biome[c]);
            let kind = if sea { OCEAN } else { biome[c] };
            kinds.insert(if LAKES.contains(&kind) {
                LAKES[0]
            } else {
                kind
            });
        }
        Some(kinds.len() as f32 + (top / 400.0).min(4.0))
    };
    let mut best = (0.0, [cols / 2, rows / 2]);
    for y in (AROUND..rows - AROUND).step_by(APART) {
        for x in (AROUND..cols - AROUND).step_by(APART) {
            if let Some(v) = score(x, y).filter(|v| *v > best.0) {
                best = (v, [x, y]);
            }
        }
    }
    best.1.map(|k| (k as f64 + 0.5) * side(ATLAS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biomes::{HOT_DESERT, STEPPE};

    #[test]
    fn a_game_starts_in_mild_country_beside_other_kinds_of_land() {
        let (cols, rows) = (192, 128);
        let biome = |c: usize| match (c % cols, c / cols) {
            (x, _) if x < 64 => HOT_DESERT,
            (_, y) if y > 100 => STEPPE,
            _ => TEMPERATE_FOREST,
        };
        let biomes: Vec<u8> = (0..cols * rows).map(biome).collect();
        let [x, y] = start(&biomes, &vec![20.0; cols * rows], [cols, rows]);
        let at = [x, y].map(|v| (v / side(ATLAS)) as usize);
        assert_eq!(biomes[at[1] * cols + at[0]], TEMPERATE_FOREST);
        assert!(at[0] < 64 + AROUND && at[1] > 100 - AROUND, "{at:?}");
        let sea = vec![OCEAN; cols * rows];
        let [x, y] = start(&sea, &vec![-20.0; cols * rows], [cols, rows]);
        let middle = [96.5, 64.5].map(|v| v * side(ATLAS));
        assert_eq!([x, y], middle);
    }
}
