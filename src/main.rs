use std::io;
use std::path::{Path, PathBuf};
use std::process::exit;
use world_builder::atlas::Atlas;
use world_builder::relief::Relief;
use world_builder::world::{Settings, World};
use world_builder::{beaches, dunes, hollows, reefs, wonders};

const USAGE: &str = "\
world-builder [options]
  --seed N            world to make (42)
  --size EAST NORTH   extent in km, multiples of 256 (768 1280)
  --spacing M         side of a cell in metres: 1000, 2000, 4000 or 8000 (1000)
  --land SHARE        target share of land, 0.2 to 0.65 (0.5)
  --epochs N          steps of 2000 years (50)
  --fine M            side of a cell of the final relief in metres: 250, 500 or
                      1000, 0 for none (250)
  --out FILE          atlas to write, with a picture and a list of the natural
                      wonders beside it (world.npz)";

struct Args {
    settings: Settings,
    epochs: usize,
    fine: usize,
    out: PathBuf,
}

fn parse() -> Option<Args> {
    let mut args = Args {
        settings: Settings::new(42),
        epochs: 50,
        fine: 250,
        out: PathBuf::from("world.npz"),
    };
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        let mut next = || words.next();
        match word.as_str() {
            "--seed" => args.settings.seed = next()?.parse().ok()?,
            "--size" => args.settings.size = (next()?.parse().ok()?, next()?.parse().ok()?),
            "--spacing" => args.settings.spacing = next()?.parse().ok()?,
            "--land" => args.settings.land = next()?.parse().ok()?,
            "--epochs" => args.epochs = next()?.parse().ok()?,
            "--fine" => args.fine = next()?.parse().ok()?,
            "--out" => args.out = next()?.into(),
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

/// More threads than this wait for the memory, and only heat the machine.
/// `RAYON_NUM_THREADS` asks for another number.
fn limit_threads() {
    const MOST: usize = 8;
    let free = std::thread::available_parallelism().map_or(1, |n| n.get());
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(free.min(MOST));
        pool.build_global().expect("no thread runs yet");
    }
}

fn main() {
    keep_memory();
    limit_threads();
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
    let mut world = World::new(&settings);
    println!("year sea_level_m peak_m ice_max_m max_flow_m3_s export_sum_m");
    for _ in 0..epochs {
        let e = world.step();
        println!(
            "{} {:.2} {:.1} {:.1} {:.0} {:.1}",
            e.year, e.level, e.peak, e.ice, e.river, e.export
        );
    }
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
        let mut relief = Relief::new(&world, fine, &atlas.life);
        drop(world);
        dunes::raise(&atlas.life, &mut relief);
        wonders::raise(&atlas.life, &mut relief);
        hollows::raise(&atlas.life, &mut relief);
        reefs::raise(&atlas.life, &mut relief);
        beaches::lay(&atlas.life, &mut relief);
        let biome = atlas.life.biomes(&relief);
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
