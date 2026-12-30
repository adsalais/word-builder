//! Generates the world of a game from a seed: a continental atlas made by a
//! coarse simulation of plates, climate, water and ice, then a finer relief.

pub mod atlas;
pub mod beaches;
pub mod beds;
pub mod biomes;
pub mod cliffs;
pub mod coast;
pub mod continent;
pub mod courses;
pub mod finished;
pub mod streams;
pub mod craters;
pub mod crust;
pub mod dunes;
pub mod fjords;
pub mod flood;
pub mod fourier;
pub mod geology;
pub mod glaciers;
pub mod gpu;
pub mod grid;
pub mod hollows;
pub mod ice;
pub mod lakes;
pub mod landforms;
pub mod life;
pub mod local;
pub mod mud;
pub mod niches;
pub mod noise;
pub mod picture;
pub mod plants;
pub mod plates;
pub mod progress;
pub mod rain;
pub mod random;
pub mod ranges;
pub mod reefs;
pub mod relief;
mod ribs;
pub mod rivers;
pub mod rock;
pub mod scars;
pub mod seams;
pub mod sheet;
pub mod shores;
pub mod slopes;
pub mod tables;
pub mod standing;
pub mod towers;
pub mod volcano;
pub mod whole;
pub mod wonders;
pub mod world;
pub mod zones;

/// More threads than this wait for the memory, and only heat the machine.
/// `RAYON_NUM_THREADS` asks for another number. To be called before any other work.
pub fn limit_threads() {
    const MOST: usize = 8;
    let free = std::thread::available_parallelism().map_or(1, |n| n.get());
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(free.min(MOST));
        pool.build_global().expect("no thread runs yet");
    }
}
