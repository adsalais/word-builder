//! Local erosion of a whole world, on cells of 82 m, in chunks that advance together.
//! Every few rounds each chunk takes what it sees around it from its neighbours again.
//! Nothing travels further than that in so few rounds, so the land is the same as if it
//! were carved in one piece, and has no borders.

use crate::gpu::Gpu;
use crate::grid::Grid;
use crate::local::{CARRIED, Frame, HOPS, LEVELS, Land, Patch, Setting, State, spread};
use crate::progress;
use half::f16;
use rayon::prelude::*;
use std::collections::VecDeque;

/// Cells of the atlas on a side of a chunk of the map.
pub const SIDE: usize = 256;
/// Cells of the first grid in one of the atlas, and on a side of a chunk.
const TIMES: usize = LEVELS[0].0;
const WIDE: usize = SIDE * TIMES;
/// Cells that one round reads across: the route of the water, its hops, what it cuts,
/// the creep, then two for each step of the load.
const REACH: usize = 3 + HOPS + 2 * CARRIED;

/// The ground of one chunk, without anything around it. All of them are in memory at
/// once: what takes room is packed.
struct Piece {
    z: Vec<f32>,
    soil: Vec<f16>,
    water: Vec<f16>,
    /// In units of `HEAVY`.
    load: Vec<f16>,
    /// As in `State`, in steps of `STEP` above `LOW`.
    full: Vec<u16>,
    wet: Vec<bool>,
    wears: Vec<u8>,
    /// Cells of the rivers in order, with their flow and their bed.
    rivers: Vec<(u32, f32, f32)>,
}

/// A chunk after some rounds: its ground, then soil, water and load.
type Carved = (usize, Vec<f32>, [Vec<f16>; 3]);

/// Large rivers carry more than the 65504 m of ground that 16 bits can tell.
const HEAVY: f32 = 64.0;
const LOW: f32 = -2000.0;
const STEP: f32 = 0.1;

pub struct Whole<'a> {
    land: &'a Land,
    cols: usize,
    rows: usize,
    /// Water that the cells of the first grid add, one value for each cell of the atlas.
    rain: Vec<f32>,
    /// None where all is sea.
    pieces: Vec<Option<Piece>>,
}

impl<'a> Whole<'a> {
    /// Carve the first grid of the whole world. The chunks meet every `together` rounds.
    pub fn new(land: &'a Land, gpu: &Gpu, together: usize) -> Self {
        Self::with(land, gpu, together, REACH * together + 1)
    }

    /// `halo` cells around each chunk. More than are needed change nothing.
    fn with(land: &'a Land, gpu: &Gpu, together: usize, halo: usize) -> Self {
        let (cols, rows) = (land.grid.cols / SIDE, land.grid.rows / SIDE);
        assert!(
            halo <= WIDE / 4,
            "a skipped chunk is all sea as far as others see"
        );
        assert!(
            gpu.fits((WIDE + 2 * halo).pow(2)),
            "this takes 150 MB of the graphics card"
        );
        let mut blocks = vec![0.0; land.grid.cells()];
        let mut whole = Whole {
            land,
            cols,
            rows,
            rain: land.rain(TIMES),
            pieces: Vec::new(),
        };
        for k in 0..cols * rows {
            let at = (k % cols * SIDE, k / cols * SIDE);
            if land.is_sea(at, SIDE, SIDE / 4) {
                whole.pieces.push(None);
                continue;
            }
            let frame = Frame {
                corner: [at.0, at.1].map(|k| k as f64 * land.grid.h),
                n: WIDE,
                h: land.grid.h / TIMES as f64,
            };
            let mut state = land.begin(&frame);
            let set = land.prepare(&frame, 0, &mut state);
            state.water = set.rain;
            let cells = (0..WIDE * WIDE).filter(|&c| set.bed[c].is_finite());
            whole.pieces.push(Some(Piece {
                rivers: cells
                    .map(|c| (c as u32, set.river[c], set.bed[c]))
                    .collect(),
                full: state
                    .full
                    .iter()
                    .map(|v| ((v - LOW) / STEP) as u16)
                    .collect(),
                z: state.z,
                soil: thin(&state.soil, 1.0),
                water: thin(&state.water, 1.0),
                load: thin(&state.load, HEAVY),
                wet: set.wet,
                wears: set.wears,
            }));
        }
        whole.weigh(&mut blocks, 1.0);
        let n = WIDE + 2 * halo;
        let view = |k: usize| View {
            east: (k % cols * WIDE) as isize - halo as isize,
            north: (k / cols * WIDE) as isize - halo as isize,
            n,
        };
        let mut left = LEVELS[0].1;
        while left > 0 {
            let rounds = left.min(together);
            left -= rounds;
            let begun = 1.0 - (left + rounds) as f64 / LEVELS[0].1 as f64;
            let share = rounds as f64 / LEVELS[0].1 as f64;
            // The chunks after this one still need the ground as it was.
            let mut waiting = VecDeque::new();
            for k in 0..cols * rows {
                if k % cols == 0 {
                    // (The setting of all chunks takes a tenth of the time.)
                    let done = 0.1 + 0.9 * (begun + share * k as f64 / (cols * rows) as f64);
                    progress::at(done, "streams and hills, 82 m wide");
                }
                if whole.pieces[k].is_some() {
                    let mut state = whole.gather(view(k));
                    let mut set = whole.setting(view(k));
                    set.close(n);
                    gpu.erode(
                        &mut state,
                        n,
                        land.grid.h as f32 / TIMES as f32,
                        &set,
                        rounds,
                    );
                    let rest = [
                        (&state.soil, 1.0),
                        (&state.water, 1.0),
                        (&state.load, HEAVY),
                    ];
                    let rest = rest.map(|(v, unit)| thin(&middle(v, n, halo), unit));
                    waiting.push_back((k, middle(&state.z, n, halo), rest));
                }
                while waiting.front().is_some_and(|w| w.0 + cols < k) {
                    whole.keep(waiting.pop_front().expect("just seen"));
                }
            }
            waiting.into_iter().for_each(|w| whole.keep(w));
        }
        whole.weigh(&mut blocks, -1.0);
        whole.lift(spread(&land.grid, blocks));
        whole
    }

    fn keep(&mut self, (k, z, [soil, water, load]): Carved) {
        let piece = self.pieces[k].as_mut().expect("carved");
        (piece.z, piece.soil, piece.water, piece.load) = (z, soil, water, load);
    }

    /// Add `sign` times the mean height of each cell of the atlas to `blocks`.
    fn weigh(&self, blocks: &mut [f64], sign: f64) {
        let grid = Grid {
            rows: SIDE,
            cols: SIDE,
            ..self.land.grid
        };
        for (k, piece) in self.pieces.iter().enumerate() {
            let Some(piece) = piece else { continue };
            let mean = grid.average(TIMES, |c| piece.z[c] as f64);
            let first = k / self.cols * SIDE * self.land.grid.cols + k % self.cols * SIDE;
            for (i, row) in mean.chunks(SIDE).enumerate() {
                let to = &mut blocks[first + i * self.land.grid.cols..][..SIDE];
                to.iter_mut().zip(row).for_each(|(v, m)| *v += sign * m);
            }
        }
    }

    /// As `Land::lift`, over the whole world.
    fn lift(&mut self, lost: Vec<f64>) {
        let (grid, cols) = (self.land.grid, self.cols);
        for (k, piece) in self.pieces.iter_mut().enumerate() {
            let Some(piece) = piece else { continue };
            let (east, north) = (k % cols * SIDE, k / cols * SIDE);
            let wet = &piece.wet;
            piece.z.par_iter_mut().enumerate().for_each(|(c, z)| {
                if !wet[c] {
                    let at = |k: usize| (k as f64 + 0.5) / TIMES as f64;
                    let at = (at(c % WIDE) + east as f64, at(c / WIDE) + north as f64);
                    *z += grid.between(|k| [lost[k]], at)[0] as f32;
                }
            });
            for &(c, _, bed) in piece.rivers.iter().filter(|r| !wet[r.0 as usize]) {
                piece.z[c as usize] = piece.z[c as usize].min(bed);
            }
        }
    }

    /// Values of `n` by `n` cells, `other` where nothing is carved.
    fn read<T: Copy + Send + Sync>(
        &self,
        view: View,
        other: T,
        pick: impl for<'b> Fn(&'b Piece) -> &'b [T] + Sync,
    ) -> Vec<T> {
        let View { east, north, n } = view;
        let mut out = vec![other; n * n];
        out.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
            let north = north + i as isize;
            // One stretch for each chunk that the row crosses.
            let mut j = 0;
            while j < n {
                let at = east + j as isize;
                let from = at.rem_euclid(WIDE as isize) as usize;
                let count = (WIDE - from).min(n - j);
                if let Some(piece) = self.piece(at, north) {
                    let first = north as usize % WIDE * WIDE + from;
                    row[j..j + count].copy_from_slice(&pick(piece)[first..][..count]);
                }
                j += count;
            }
        });
        out
    }

    /// The chunk around a cell of the first grid.
    fn piece(&self, east: isize, north: isize) -> Option<&Piece> {
        let index =
            |v: isize, n: usize| usize::try_from(v).ok().map(|v| v / WIDE).filter(|v| *v < n);
        let (east, north) = (index(east, self.cols)?, index(north, self.rows)?);
        self.pieces[north * self.cols + east].as_ref()
    }

    /// Flow and bed of the rivers.
    fn rivers(&self, View { east, north, n }: View) -> [Vec<f32>; 2] {
        let (mut river, mut bed) = (vec![0.0; n * n], vec![f32::INFINITY; n * n]);
        for (k, piece) in self.pieces.iter().enumerate() {
            let Some(piece) = piece else { continue };
            // From the corner of the view to that of the chunk.
            let x = (k % self.cols * WIDE) as isize - east;
            let y = (k / self.cols * WIDE) as isize - north;
            let seen = |v: isize| v < n as isize && v + WIDE as isize > 0;
            if !seen(x) || !seen(y) {
                continue;
            }
            for &(c, flow, level) in &piece.rivers {
                let (i, j) = (c as usize / WIDE, c as usize % WIDE);
                let inside = |v: isize| usize::try_from(v).ok().filter(|v| *v < n);
                if let (Some(i), Some(j)) = (inside(y + i as isize), inside(x + j as isize)) {
                    (river[i * n + j], bed[i * n + j]) = (flow, level);
                }
            }
        }
        [river, bed]
    }

    fn gather(&self, view: View) -> State {
        let full = self.read(view, 0, |p| &p.full);
        State {
            z: self.read(view, -10.0, |p| &p.z),
            soil: thick(self.read(view, f16::ZERO, |p| &p.soil), 1.0),
            water: thick(self.read(view, f16::ZERO, |p| &p.water), 1.0),
            full: full.iter().map(|&v| v as f32 * STEP + LOW).collect(),
            load: thick(self.read(view, f16::ZERO, |p| &p.load), HEAVY),
        }
    }

    fn setting(&self, view: View) -> Setting {
        let [river, bed] = self.rivers(view);
        let n = view.n;
        let mut rain = vec![0.0; n * n];
        let grid = &self.land.grid;
        let at = |from: isize, k: usize, all: usize| {
            let k = usize::try_from(from + k as isize).ok()? / TIMES;
            (k < all).then_some(k)
        };
        rain.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
            if let Some(i) = at(view.north, i, grid.rows) {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = at(view.east, j, grid.cols).map_or(0.0, |j| self.rain[i * grid.cols + j]);
                }
            }
        });
        Setting {
            fixed: self.read(view, true, |p| &p.wet),
            wet: Vec::new(),
            river,
            bed,
            rain,
            wears: self.read(view, 0, |p| &p.wears),
        }
    }

    /// Forget the chunks that lie south of a row of cells of the atlas.
    pub fn forget(&mut self, row: usize) {
        let last = row / SIDE * self.cols;
        self.pieces[..last].iter_mut().for_each(|p| *p = None);
    }

    /// Carve `side` by `side` cells of the atlas from the cell (east, north) down to the
    /// grid `depth`, with `margin` cells around.
    pub fn deepen(
        &self,
        (east, north): (usize, usize),
        side: usize,
        margin: usize,
        depth: usize,
        gpu: &Gpu,
    ) -> Patch {
        let from = |k: usize| k as isize - margin as isize;
        let cells = side + 2 * margin;
        let state = self.gather(View {
            east: from(east) * TIMES as isize,
            north: from(north) * TIMES as isize,
            n: cells * TIMES,
        });
        let corner = [east, north].map(|k| from(k) as f64 * self.land.grid.h);
        self.land.deepen(state, corner, cells, 1..depth, Some(gpu))
    }
}

/// `n` by `n` cells of the first grid, from a corner that may lie outside the map.
#[derive(Clone, Copy)]
struct View {
    east: isize,
    north: isize,
    n: usize,
}

/// A region without the `halo` cells around it.
fn middle(v: &[f32], n: usize, halo: usize) -> Vec<f32> {
    let mut out = vec![0.0; WIDE * WIDE];
    out.par_chunks_mut(WIDE).enumerate().for_each(|(i, row)| {
        row.copy_from_slice(&v[(i + halo) * n + halo..][..WIDE]);
    });
    out
}

/// Chunks wait on 16 bits. All read the same rounded numbers, so they still agree.
fn thin(v: &[f32], unit: f32) -> Vec<f16> {
    v.par_iter().map(|v| f16::from_f32(v / unit)).collect()
}

fn thick(v: Vec<f16>, unit: f32) -> Vec<f32> {
    v.par_iter().map(|v| v.to_f32() * unit).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_that_see_further_carve_the_same_land() {
        let Some(gpu) = Gpu::new() else {
            eprintln!("no graphics card: nothing compared");
            return;
        };
        let land = crate::local::tests::land(SIDE, 2 * SIDE);
        let halo = REACH * 4 + 1;
        let [near, far] = [halo, halo + 60].map(|halo| Whole::with(&land, &gpu, 4, halo));
        assert_eq!(near.pieces.iter().flatten().count(), 2);
        for (a, b) in near
            .pieces
            .iter()
            .flatten()
            .zip(far.pieces.iter().flatten())
        {
            let load = a.load.iter().map(|v| v.to_f32() * HEAVY);
            assert!(load.clone().all(f32::is_finite) && load.fold(0.0, f32::max) > 65504.0);
            assert!(a.z == b.z && a.soil == b.soil && a.water == b.water && a.load == b.load);
        }
    }
}
