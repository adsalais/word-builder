//! Tells another program what is being made and how much is done, for a bar that players
//! look at while they wait: lines `progress DONE WHAT` on the standard output, DONE from
//! 0 to 1. Nothing is told until `show` is called.

use std::sync::Mutex;
use std::time::Instant;

struct Told {
    /// Where the part that is being made starts and ends, from 0 to 1.
    part: (f64, f64),
    /// How far the bar is.
    done: f64,
    what: String,
    /// Tells the time of each line too, to share the bar out.
    since: Option<Instant>,
}

static TOLD: Mutex<Option<Told>> = Mutex::new(None);

/// From now on, tell. With `WORLD_TIMES` in the environment, with the seconds since now.
pub fn show() {
    *TOLD.lock().expect("no other thread failed") = Some(Told {
        part: (0.0, 0.0),
        done: 0.0,
        what: String::new(),
        since: std::env::var_os("WORLD_TIMES").map(|_| Instant::now()),
    });
}

fn change(change: impl FnOnce(&mut Told)) {
    let mut told = TOLD.lock().expect("no other thread failed");
    if let Some(told) = told.as_mut() {
        change(told);
        let time = told.since.map(|since| since.elapsed().as_secs_f64());
        let time = time.map_or(String::new(), |s| format!(" ({s:.1} s)"));
        println!("progress {:.4} {}{time}", told.done, told.what);
    }
}

/// A new part begins, that takes the bar up to `end`.
pub fn part(end: f64, what: &str) {
    change(|told| {
        told.part = (told.part.1, end);
        (told.done, told.what) = (told.part.0, what.into());
    });
}

/// `done` of the part is made, from 0 to 1, and `what` comes next.
pub fn at(done: f64, what: &str) {
    change(|told| {
        told.done = told.part.0 + done * (told.part.1 - told.part.0);
        told.what = what.into();
    });
}
