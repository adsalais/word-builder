//! A whole small world, on the coarsest grid.

use world_builder::atlas::{Atlas, Values};
use world_builder::biomes::{AT_SEA, BIOMES};
use world_builder::relief::Relief;
use world_builder::world::{Settings, World, YEAR};
use world_builder::{beaches, dunes, hollows, reefs, wonders};

fn grown(seed: u64, epochs: usize) -> Atlas {
    let mut world = World::new(&Settings {
        spacing: 8000,
        ..Settings::new(seed)
    });
    // Each step checks that no rock is lost and that the frame stays under water.
    (0..epochs).for_each(|_| _ = world.step());
    Atlas::new(&world)
}

fn real<'a>(atlas: &'a Atlas, name: &str) -> &'a [f32] {
    let Values::F32(v) = atlas.layer(name) else {
        panic!("{name}")
    };
    v
}

#[test]
fn a_world_is_varied_and_the_same_every_time() {
    let atlas = grown(42, 12);
    let z = real(&atlas, "z");
    assert_eq!(z.len(), 96 * 160);
    let Values::Bool(sea) = atlas.layer("sea") else {
        panic!()
    };
    let land = sea.iter().filter(|s| !**s).count() as f64 / z.len() as f64;
    assert!((0.4..0.65).contains(&land), "land {land}");
    let peak = z.iter().copied().fold(0.0, f32::max);
    assert!((1500.0..4500.0).contains(&peak), "peak {peak}");
    let Values::U8(biome) = atlas.layer("biome") else {
        panic!()
    };
    let kinds = (0..BIOMES.len() as u8)
        .filter(|k| biome.contains(k))
        .count();
    assert!(kinds >= 12, "{kinds} biomes");
    assert_eq!(z, real(&grown(42, 12), "z"));
    assert_ne!(z, real(&grown(7, 12), "z"));
}

#[test]
fn a_finer_grid_shows_the_same_world() {
    let look = |spacing: usize| {
        let mut world = World::new(&Settings {
            spacing,
            size: (512, 512),
            ..Settings::new(42)
        });
        (0..6).for_each(|_| _ = world.step());
        let atlas = Atlas::new(&world);
        let Values::Bool(sea) = atlas.layer("sea") else {
            panic!()
        };
        // Mean over the land.
        ["z", "rain"].map(|name| {
            let land = real(&atlas, name).iter().zip(sea).filter(|(_, sea)| !**sea);
            let (sum, count) = land.fold((0.0, 0.0), |(s, n), (v, _)| (s + *v as f64, n + 1.0));
            sum / count
        })
    };
    let (coarse, fine) = (look(2000), look(1000));
    for (a, b) in coarse.iter().zip(&fine) {
        assert!((b / a - 1.0).abs() < 0.1, "{coarse:?} {fine:?}");
    }
}

#[test]
fn the_fine_relief_keeps_the_world_and_its_rivers() {
    let mut world = World::new(&Settings {
        spacing: 4000,
        size: (512, 512),
        ..Settings::new(42)
    });
    (0..12).for_each(|_| _ = world.step());
    world.hollow();
    let life = Atlas::new(&world).life;
    let mut relief = Relief::new(&world, 1000, &life);
    let above = |z: &[f64]| {
        let land: Vec<f64> = z.iter().copied().filter(|v| *v > 0.0).collect();
        (
            land.len() as f64 / z.len() as f64,
            land.iter().sum::<f64>() / land.len() as f64,
        )
    };
    // The sea has entered the fjords on both maps.
    let waters = world.waters();
    let (wide, fine) = (above(&waters.z), above(&relief.z));
    assert!((fine.0 / wide.0 - 1.0).abs() < 0.03, "{wide:?} {fine:?}");
    assert!((fine.1 / wide.1 - 1.0).abs() < 0.05, "{wide:?} {fine:?}");
    // A fjord can drown the trunk of a river, and part its branches.
    let land = (0..waters.z.len()).filter(|&c| !waters.flow.routes.sea[c]);
    let river = land.map(|c| waters.flow.q[c]).fold(0.0, f64::max) / YEAR;
    let flow = relief.flow.iter().copied().fold(0.0, f64::max);
    assert!((flow / river - 1.0).abs() < 0.3, "{river} {flow}");
    assert!(
        relief
            .water
            .iter()
            .chain(&relief.sediment)
            .all(|v| *v >= 0.0)
    );
    let before = relief.z.clone();
    dunes::raise(&life, &mut relief);
    let water = relief.water.clone();
    wonders::raise(&life, &mut relief);
    for (c, &sand) in relief.sand.iter().enumerate() {
        assert_eq!(relief.z[c], before[c] + sand);
        let wet = relief.sea[c] || water[c] > 0.0 || relief.flow[c] > 1.0;
        assert!(sand == 0.0 || sand > 0.0 && !wet);
    }
    hollows::raise(&life, &mut relief);
    reefs::raise(&life, &mut relief);
    beaches::lay(&life, &mut relief);
    let sandy = (0..relief.z.len()).filter(|&c| relief.beach[c]);
    assert!(sandy.clone().count() > 20);
    for c in sandy {
        assert!(!relief.sea[c] && (0.0..4.0).contains(&relief.z[c]) && relief.sediment[c] >= 2.0);
    }
    let biome = life.biomes(&relief);

    for (c, &kind) in biome.iter().enumerate() {
        assert_eq!(AT_SEA.contains(&kind), relief.sea[c]);
    }
    let kinds: std::collections::HashSet<u8> = biome.into_iter().collect();
    assert!(kinds.len() > 5, "{kinds:?}");
    assert_eq!(before, Relief::new(&world, 1000, &life).z);
}
