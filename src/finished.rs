//! The ground of the whole world on its finest cells, once the erosion is over. It is too large
//! for the memory, so it waits in a file until the rivers are laid on it.

use crate::local::Land;
use crate::streams::Ground;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use world_store::tiles::SIDE;

/// Bytes of a block of `SIDE` by `SIDE` heights.
const BLOCK: usize = 4 * SIDE * SIDE;
/// Blocks that a thread keeps at hand.
const KEPT: usize = 600;

type Blocks = HashMap<(u32, u32), Option<Rc<[f32]>>>;

thread_local! {
    static BLOCKS: RefCell<(u64, Blocks)> = RefCell::new((0, HashMap::new()));
}

pub struct Finished<'a> {
    land: &'a Land,
    file: File,
    path: PathBuf,
    /// Cells on a side of a chunk, chunks to a row, and the width of a cell.
    side: usize,
    cols: usize,
    h: f64,
    /// Where each chunk is in the file. None: open sea.
    slots: Vec<Option<u64>>,
    used: u64,
}

impl<'a> Finished<'a> {
    pub fn new(land: &'a Land, path: &Path, side: usize, times: usize) -> io::Result<Self> {
        let cols = land.grid.cols * times / side;
        Ok(Finished {
            land,
            file: File::options().read(true).write(true).create(true).truncate(true).open(path)?,
            path: path.to_path_buf(),
            side,
            cols,
            h: land.grid.h / times as f64,
            slots: vec![None; cols * (land.grid.rows * times / side)],
            used: 0,
        })
    }

    /// Put in the chunk (east, north), row by row.
    pub fn put(&mut self, (east, north): (usize, usize), z: &[f32]) -> io::Result<()> {
        let blocks = self.side / SIDE;
        let mut bytes = Vec::with_capacity(4 * z.len());
        for b in 0..blocks * blocks {
            for i in 0..SIDE {
                let first = (b / blocks * SIDE + i) * self.side + b % blocks * SIDE;
                bytes.extend(z[first..][..SIDE].iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        self.file.write_all_at(&bytes, self.used)?;
        self.slots[north * self.cols + east] = Some(self.used);
        self.used += bytes.len() as u64;
        Ok(())
    }

    /// The chunks that are there, as (east, north).
    pub fn chunks(&self) -> Vec<(usize, usize)> {
        (0..self.slots.len()).filter(|&k| self.slots[k].is_some()).map(|k| (k % self.cols, k / self.cols)).collect()
    }

    pub fn get(&self, (east, north): (usize, usize)) -> io::Result<Vec<f32>> {
        let from = self.slots[north * self.cols + east].ok_or(io::ErrorKind::NotFound)?;
        let blocks = self.side / SIDE;
        let mut out = vec![0.0; self.side * self.side];
        for b in 0..blocks * blocks {
            let block = self.block(from + (b * BLOCK) as u64)?;
            for (i, row) in block.chunks(SIDE).enumerate() {
                let first = (b / blocks * SIDE + i) * self.side + b % blocks * SIDE;
                out[first..][..SIDE].copy_from_slice(row);
            }
        }
        Ok(out)
    }

    fn block(&self, from: u64) -> io::Result<Vec<f32>> {
        let mut bytes = vec![0; BLOCK];
        self.file.read_exact_at(&mut bytes, from)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// The block that holds a cell: blocks are counted from the south-west.
    fn held(&self, blocks: &mut Blocks, at: (u32, u32)) -> Option<Rc<[f32]>> {
        if let Some(block) = blocks.get(&at) {
            return block.clone();
        }
        if blocks.len() >= KEPT {
            blocks.clear();
        }
        let wide = self.side / SIDE;
        let (x, y) = (at.0 as usize, at.1 as usize);
        let slot = if x / wide < self.cols { self.slots.get(y / wide * self.cols + x / wide).copied().flatten() } else { None };
        // (A disk that cannot be read is no ground to go on with.)
        let block = slot.map(|from| self.block(from + ((y % wide * wide + x % wide) * BLOCK) as u64).expect("read the finished ground").into());
        blocks.insert(at, block.clone());
        block
    }
}

impl Drop for Finished<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Ground for Finished<'_> {
    /// Smooth between the cells, as the game draws it.
    fn at(&self, x: f64, y: f64) -> f32 {
        let split = |v: f64| {
            let v = (v / self.h).max(1.0);
            (v as usize, v.fract() as f32)
        };
        let ((j, f), (i, g)) = (split(x), split(y));
        let weights = |f: f32| [0.5 * (1.0 - f) * (1.0 - f), 0.75 - (f - 0.5) * (f - 0.5), 0.5 * f * f];
        let (across, down) = (weights(f), weights(g));
        BLOCKS.with_borrow_mut(|(of, blocks)| {
            // (Another file, another world.)
            let own = self.slots.as_ptr() as u64;
            if *of != own {
                blocks.clear();
                *of = own;
            }
            let side = SIDE;
            let of_cell = |i: usize, j: usize| ((j / side) as u32, (i / side) as u32);
            if of_cell(i - 1, j - 1) == of_cell(i + 1, j + 1) {
                let Some(block) = self.held(blocks, of_cell(i, j)) else { return self.land.height(x, y) as f32 };
                let first = (i - 1) % side * side + (j - 1) % side;
                return (0..3).map(|k| down[k] * (0..3).map(|n| across[n] * block[first + k * side + n]).sum::<f32>()).sum();
            }
            let mut sum = 0.0;
            for (k, down) in down.iter().enumerate() {
                for (n, across) in across.iter().enumerate() {
                    let (i, j) = (i + k - 1, j + n - 1);
                    let v = match self.held(blocks, of_cell(i, j)) {
                        Some(block) => block[i % side * side + j % side],
                        None => self.land.height((j as f64 + 0.5) * self.h, (i as f64 + 0.5) * self.h) as f32,
                    };
                    sum += down * across * v;
                }
            }
            sum
        })
    }

    fn lake(&self, x: f64, y: f64) -> Option<f32> {
        let middle = |v: f64| ((v / self.h).floor() + 0.5) * self.h;
        self.land.water_at(middle(x), middle(y)).filter(|level| *level > self.at(x, y) + 0.1)
    }
}
