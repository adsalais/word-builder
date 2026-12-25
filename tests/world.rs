//! A whole small world, on the coarsest grid.

use world_builder::atlas::{Atlas, Values};
use world_builder::biomes::BIOMES;
use world_builder::world::{Settings, World};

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
