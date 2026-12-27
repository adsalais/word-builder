use std::io;
use std::path::{Path, PathBuf};
use std::process::exit;
use world_builder::atlas::Atlas;
use world_builder::relief::Relief;
use world_builder::world::{Settings, World};
use world_builder::{beaches, dunes, hollows, progress, reefs, wonders};

const USAGE: &str = "\
world-builder [options]
  --seed N            world to make (42)
  --size EAST NORTH   extent in chunks of 83.9 km (9 15)
  --cell LEVEL        cells of 2^LEVEL cm: 17 for 1311 m, 18 or 19 (17)
  --land SHARE        target share of land, 0.2 to 0.65 (0.5)
  --epochs N          steps of 2000 years (50)
  --fine LEVEL        cells of the final relief: 15 for 328 m, 16 or 17, 0 for
                      none (15)
  --out FILE          atlas to write, with a picture and a list of the natural
                      wonders beside it (world.npz)
  --progress          tell what is being made, and how much is done";

struct Args {
    settings: Settings,
    epochs: usize,
    fine: u32,
    out: PathBuf,
}

fn parse() -> Option<Args> {
    let mut args = Args {
        settings: Settings::new(42),
        epochs: 50,
        fine: 15,
        out: PathBuf::from("world.npz"),
    };
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        let mut next = || words.next();
        match word.as_str() {
            "--seed" => args.settings.seed = next()?.parse().ok()?,
            "--size" => args.settings.size = (next()?.parse().ok()?, next()?.parse().ok()?),
            "--cell" => args.settings.cell = next()?.parse().ok()?,
            "--land" => args.settings.land = next()?.parse().ok()?,
            "--epochs" => args.epochs = next()?.parse().ok()?,
            "--fine" => args.fine = next()?.parse().ok()?,
            "--out" => args.out = next()?.into(),
            "--progress" => progress::show(),
            _ => return None,
        }
    }
    Some(args)
}

/// Keep the memory of large arrays for the next ones. Each step makes some and drops
/// them, and giving them back to the system every time took a tenth of a run.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn keep_memory() {
    unsafe extern "C" {
        fn mallopt(what: i32, value: i32) -> i32;
    }
    const TRIM_THRESHOLD: i32 = -1;
    const MMAP_MAX: i32 = -4;
    // SAFETY: both only change settings of the allocator, before any thread starts.
    unsafe {
        mallopt(MMAP_MAX, 0);
        mallopt(TRIM_THRESHOLD, -1);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn keep_memory() {}

fn main() {
    keep_memory();
    world_builder::limit_threads();
    let Some(Args {
        settings,
        epochs,
        fine,
        out,
    }) = parse()
    else {
        eprintln!("{USAGE}");
        exit(2);
    };
    progress::part(0.02, "plates and continents");
    let mut world = World::new(&settings);
    progress::part(if fine > 0 { 0.4 } else { 0.8 }, "the first rain");
    println!("year sea_level_m peak_m ice_max_m max_flow_m3_s export_sum_m");
    for k in 0..epochs {
        progress::at(k as f64 / epochs as f64, &world.tells());
        let e = world.step();
        println!(
            "{} {:.2} {:.1} {:.1} {:.0} {:.1}",
            e.year, e.level, e.peak, e.ice, e.river, e.export
        );
    }
    progress::part(if fine > 0 { 0.49 } else { 1.0 }, "climate and biomes");
    world.hollow();
    let written = |path: &Path, result: io::Result<()>| {
        if let Err(error) = result {
            eprintln!("cannot write {}: {error}", path.display());
            exit(1);
        }
    };
    let mut atlas = Atlas::new(&world);
    let picture = out.with_extension("png");

    if fine > 0 {
        progress::part(0.94, "mountains and valleys");
        let mut relief = Relief::new(&world, fine, &atlas.life);
        drop(world);
        progress::part(0.97, "dunes and natural wonders");
        dunes::raise(&atlas.life, &mut relief);
        wonders::raise(&atlas.life, &mut relief);
        hollows::raise(&atlas.life, &mut relief);
        progress::at(0.5, "coral reefs and beaches");
        reefs::raise(&atlas.life, &mut relief);
        beaches::lay(&atlas.life, &mut relief);
        progress::part(1.0, "forests and deserts");
        let biome = atlas.life.biomes(&relief);
        progress::at(0.4, "the map is drawn");
        written(&picture, relief.draw(&picture, &biome, &atlas.life.oases));
        atlas.refine(relief, &biome);
    } else {
        written(&picture, atlas.draw(&picture));
    }
    let log = atlas.log();
    print!("{log}");
    let path = out.with_extension("txt");
    written(&path, std::fs::write(&path, &log));
    written(&out, atlas.save(&out));
}
