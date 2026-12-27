//! Heights of a world at every level of the game, in a store on disk (fjall). A tile is
//! 64 by 64 cells. Each cell is the mean of the four under it, so no level can disagree
//! with another, and a tile only holds what its parent does not tell: three numbers for
//! four cells, less what the slope of the parent foretells.
//!
//! A tile that would add nearly nothing is left out with all those under it: plains and
//! sea floors stop at wide cells.

use fjall::{Database, Keyspace, KeyspaceCreateOptions, PersistMode};
use rayon::prelude::*;
use std::path::Path;

/// Cells on a side of a tile.
pub const SIDE: usize = 64;
/// Level of the cells of the widest tiles. One covers a chunk of the map.
pub const TOP: u32 = 17;
/// Heights are whole numbers of this many metres.
pub const STEP: f32 = 1.0 / 16.0;
/// The finest level of a chunk is kept in numbers of 2^ROUGH steps: a cell may be 22 cm
/// off, and means stay exact. No tile lies under it to add to the fault.
const ROUGH: u32 = 2;
/// Largest number that a tile may lose, in steps.
const LOSS: i32 = 3;
/// Cells of the parent under a tile, on a side.
const HALF: usize = SIDE / 2;
/// Cells on a side of the blocks that share one length of code.
const BLOCK: usize = 8;

/// Heights in steps, row by row from the south-west.
pub type Tile = Vec<i32>;

pub struct Store {
    db: Database,
    heights: Keyspace,
}

/// Level first, then east and north mixed bit by bit: neighbours lie together.
fn key(level: u32, x: usize, y: usize) -> [u8; 9] {
    let spread = |v: usize| (0..32).fold(0u64, |sum, k| sum | (v as u64 >> k & 1) << (2 * k));
    let mut key = [level as u8; 9];
    key[1..].copy_from_slice(&(spread(x) | spread(y) << 1).to_be_bytes());
    key
}

/// What the four cells `[a, b, c, d]` (south-west, south-east, north-west, north-east)
/// make: their mean, then three differences that give them back.
fn join([a, b, c, d]: [i32; 4]) -> (i32, [i32; 3]) {
    let (south, north) = (b - a, d - c);
    let (low, high) = (a + (south >> 1), c + (north >> 1));
    let (up, twist) = (high - low, north - south);
    (low + ((up + 1) >> 1), [south + (twist >> 1), up, twist])
}

fn part(mean: i32, [east, up, twist]: [i32; 3]) -> [i32; 4] {
    let south = east - (twist >> 1);
    let north = south + twist;
    let low = mean - ((up + 1) >> 1);
    let high = low + up;
    let (a, c) = (low - (south >> 1), high - (north >> 1));
    [a, a + south, c, c + north]
}

/// What the slope of the parent tells of the first two differences. `wide` holds the
/// cells of the parent under the tile, and nothing around, so that a tile only needs its
/// parent.
fn foretell(wide: &[i32], i: usize, j: usize) -> [i32; 2] {
    let slope = |k: usize, c: usize, step: usize| match k {
        0 => (wide[c + step] - wide[c] + 1) >> 1,
        k if k == HALF - 1 => (wide[c] - wide[c - step] + 1) >> 1,
        _ => (wide[c + step] - wide[c - step] + 2) >> 2,
    };
    let c = i * HALF + j;
    [slope(j, c, 1), slope(i, c, HALF)]
}

/// Numbers of few bits, close together.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    room: u64,
    count: u32,
}

impl Bits {
    fn push(&mut self, value: u32, bits: u32) {
        self.room |= (value as u64) << self.count;
        self.count += bits;
        while self.count >= 8 {
            self.bytes.push(self.room as u8);
            self.room >>= 8;
            self.count -= 8;
        }
    }

    fn end(mut self) -> Vec<u8> {
        if self.count > 0 {
            self.bytes.push(self.room as u8);
        }
        self.bytes
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    room: u64,
    count: u32,
}

impl Reader<'_> {
    fn take(&mut self, bits: u32) -> u32 {
        while self.count < bits {
            let (first, rest) = self
                .bytes
                .split_first()
                .map_or((0, &[][..]), |v| (*v.0, v.1));
            self.bytes = rest;
            self.room |= (first as u64) << self.count;
            self.count += 8;
        }
        let value = self.room & ((1 << bits) - 1);
        self.room >>= bits;
        self.count -= bits;
        value as u32
    }
}

/// Length that tells a block of zeros, and the longest one.
const ZEROS: u32 = 15;
/// Ones that announce a number written in full.
const LONG: u32 = 20;

/// Write a square of numbers, `n` on a side. In each block, the low bits of a number
/// are written as they are, and the rest as that many ones.
fn pack(numbers: &[i32], n: usize, out: &mut Bits) {
    for (y, x) in (0..n)
        .step_by(BLOCK)
        .flat_map(|y| (0..n).step_by(BLOCK).map(move |x| (y, x)))
    {
        // Small numbers of both signs become small numbers without one.
        let block: [u32; BLOCK * BLOCK] = std::array::from_fn(|k| {
            let v = numbers[(y + k / BLOCK) * n + x + k % BLOCK];
            ((v << 1) ^ (v >> 31)) as u32
        });
        if block == [0; BLOCK * BLOCK] {
            out.push(ZEROS, 4);
            continue;
        }
        let cost = |low: u32| -> u32 {
            let one = |v: &u32| match v >> low {
                high if high < LONG => high + 1 + low,
                _ => LONG + 32,
            };
            block.iter().map(one).sum()
        };
        let low = (0..ZEROS)
            .min_by_key(|&low| cost(low))
            .expect("some length");
        out.push(low, 4);
        for v in block {
            if v >> low < LONG {
                out.push((1 << (v >> low)) - 1, (v >> low) + 1);
                out.push(v & ((1 << low) - 1), low);
            } else {
                out.push((1 << LONG) - 1, LONG);
                out.push(v, 32);
            }
        }
    }
}

fn unpack(n: usize, from: &mut Reader) -> Vec<i32> {
    let mut out = vec![0; n * n];
    for (y, x) in (0..n)
        .step_by(BLOCK)
        .flat_map(|y| (0..n).step_by(BLOCK).map(move |x| (y, x)))
    {
        let low = from.take(4);
        if low == ZEROS {
            continue;
        }
        for k in 0..BLOCK * BLOCK {
            let mut high = 0;
            while high < LONG && from.take(1) == 1 {
                high += 1;
            }
            let v = if high == LONG {
                from.take(32)
            } else {
                high << low | from.take(low)
            };
            out[(y + k / BLOCK) * n + x + k % BLOCK] = (v >> 1) as i32 ^ -((v & 1) as i32);
        }
    }
    out
}

/// What the store holds of a tile under its parent, and the largest number there.
fn shrink(cells: impl Fn(usize, usize) -> [i32; 3], wide: &[i32], rough: u32) -> (Vec<u8>, i32) {
    let mut planes = [(); 3].map(|_| vec![0; HALF * HALF]);
    let mut most = 0;
    for (i, j) in (0..HALF).flat_map(|i| (0..HALF).map(move |j| (i, j))) {
        let [east, up] = foretell(wide, i, j);
        let [a, b, c] = cells(i, j);
        for (plane, v) in planes.iter_mut().zip([a - east, b - up, c]) {
            plane[i * HALF + j] = (v + (1 << rough >> 1)) >> rough;
            most = most.max(v.abs());
        }
    }
    let mut out = Bits::default();
    out.push(rough, 4);
    planes.iter().for_each(|plane| pack(plane, HALF, &mut out));
    (out.end(), most)
}

/// The tile under the quarter `(x, y)` of `parent`. None: the store left it out.
pub fn under(parent: &[i32], (x, y): (usize, usize), bytes: Option<&[u8]>) -> Tile {
    let wide: Vec<i32> = (0..HALF * HALF)
        .map(|c| parent[(y * HALF + c / HALF) * SIDE + x * HALF + c % HALF])
        .collect();
    let planes = bytes.map(|bytes| {
        let mut from = Reader {
            bytes,
            room: 0,
            count: 0,
        };
        let rough = from.take(4);
        [(); 3].map(|_| {
            let mut plane = unpack(HALF, &mut from);
            plane.iter_mut().for_each(|v| *v <<= rough);
            plane
        })
    });
    let mut out = vec![0; SIDE * SIDE];
    for (i, j) in (0..HALF).flat_map(|i| (0..HALF).map(move |j| (i, j))) {
        let c = i * HALF + j;
        let [east, up] = foretell(&wide, i, j);
        let [a, b, twist] = planes
            .as_ref()
            .map_or([0; 3], |p| [p[0][c], p[1][c], p[2][c]]);
        let [a, b, c, d] = part(wide[c], [east + a, up + b, twist]);
        let at = 2 * i * SIDE + 2 * j;
        (out[at], out[at + 1], out[at + SIDE], out[at + SIDE + 1]) = (a, b, c, d);
    }
    out
}

/// Tiles written and left out, and bytes, for each level from 0 up.
#[derive(Clone, Copy, Default)]
pub struct Count {
    pub kept: usize,
    pub left_out: usize,
    pub bytes: usize,
}

impl Store {
    /// The store in the folder `path`, made if it is not there.
    pub fn open(path: &Path) -> fjall::Result<Self> {
        let db = Database::builder(path).open()?;
        // The tiles are packed already.
        let heights = db.keyspace("heights", || {
            KeyspaceCreateOptions::default().data_block_compression_policy(
                fjall::config::CompressionPolicy::all(fjall::CompressionType::None),
            )
        })?;
        Ok(Store { db, heights })
    }

    /// Write all levels of a chunk of the map, from its heights in metres on cells of
    /// `level`. Returns what each level took.
    pub fn add(
        &self,
        (east, north): (usize, usize),
        level: u32,
        heights: &[f32],
    ) -> fjall::Result<Vec<Count>> {
        let mut n = SIDE << (TOP - level);
        assert_eq!(heights.len(), n * n);
        let mut z: Tile = heights
            .par_iter()
            .map(|v| (v / STEP).round() as i32)
            .collect();
        let mut counts = vec![Count::default(); TOP as usize + 1];
        // Tiles of the level below that are kept: their parents must be too.
        let mut held = vec![false; 4 * (n / SIDE).pow(2)];
        let mut batch = self.db.batch();
        let finest = level;
        for level in level..TOP {
            let rough = if level == finest { ROUGH } else { 0 };
            let m = n / 2;
            let joined: Vec<_> = (0..m * m)
                .into_par_iter()
                .map(|c| {
                    let at = c / m * 2 * n + c % m * 2;
                    join([z[at], z[at + 1], z[at + n], z[at + n + 1]])
                })
                .collect();
            let side = n / SIDE;
            let tiles: Vec<_> = (0..side * side)
                .into_par_iter()
                .map(|k| {
                    let (y, x) = (k / side, k % side);
                    let at = |i: usize, j: usize| (y * HALF + i) * m + x * HALF + j;
                    let wide: Vec<i32> = (0..HALF * HALF)
                        .map(|c| joined[at(c / HALF, c % HALF)].0)
                        .collect();
                    let (bytes, most) = shrink(|i, j| joined[at(i, j)].1, &wide, rough);
                    let kept = |k: usize| held[(2 * y + k / 2) * 2 * side + 2 * x + k % 2];
                    (most > LOSS || (0..4).any(kept)).then_some(bytes)
                })
                .collect();
            held = tiles.iter().map(|t| t.is_some()).collect();
            let count = &mut counts[level as usize];
            for (k, bytes) in tiles.into_iter().enumerate() {
                let Some(bytes) = bytes else {
                    count.left_out += 1;
                    continue;
                };
                count.kept += 1;
                count.bytes += bytes.len();
                let (x, y) = (east * side + k % side, north * side + k / side);
                batch.insert(&self.heights, key(level, x, y), bytes);
            }
            z = joined.into_par_iter().map(|v| v.0).collect();
            n = m;
        }
        // The widest tile has no parent. Each cell is told from the one before it.
        let mut out = Bits::default();
        let steps: Vec<i32> = (0..SIDE * SIDE).map(|c| z[c] - before(&z, c)).collect();
        pack(&steps, SIDE, &mut out);
        let bytes = out.end();
        counts[TOP as usize] = Count {
            kept: 1,
            left_out: 0,
            bytes: bytes.len(),
        };
        batch.insert(&self.heights, key(TOP, east, north), bytes);
        batch.commit()?;
        Ok(counts)
    }

    /// Have all of it on the disk for good.
    pub fn finish(&self) -> fjall::Result<()> {
        self.db.persist(PersistMode::SyncAll)
    }

    /// The widest tile of a chunk, or none outside the map.
    pub fn top(&self, x: usize, y: usize) -> fjall::Result<Option<Tile>> {
        let Some(bytes) = self.heights.get(key(TOP, x, y))? else {
            return Ok(None);
        };
        let mut from = Reader {
            bytes: &bytes,
            room: 0,
            count: 0,
        };
        let mut z = unpack(SIDE, &mut from);
        for c in 0..z.len() {
            z[c] += before(&z, c);
        }
        Ok(Some(z))
    }

    /// A tile of `level`, from its parent.
    pub fn child(&self, level: u32, x: usize, y: usize, parent: &[i32]) -> fjall::Result<Tile> {
        let bytes = self.heights.get(key(level, x, y))?;
        Ok(under(parent, (x % 2, y % 2), bytes.as_deref()))
    }

    /// A tile alone. Reads all those above it, which the game has already.
    pub fn tile(&self, level: u32, x: usize, y: usize) -> fjall::Result<Option<Tile>> {
        if level == TOP {
            return self.top(x, y);
        }
        match self.tile(level + 1, x / 2, y / 2)? {
            Some(parent) => self.child(level, x, y, &parent).map(Some),
            None => Ok(None),
        }
    }
}

/// The cell that tells the most of the next one: west of it, or south in a new row.
fn before(z: &[i32], c: usize) -> i32 {
    match (c / SIDE, c % SIDE) {
        (0, 0) => 0,
        (_, 0) => z[c - SIDE],
        _ => z[c - 1],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise::Noise;

    #[test]
    fn four_cells_come_back_from_their_mean() {
        for k in 0..2000i32 {
            let cells = [k * 37 % 101 - 50, k * 53 % 211, k * 17 % 7 - 90, k % 13];
            let (mean, rest) = join(cells);
            assert_eq!(part(mean, rest), cells);
            let sum = cells.iter().sum::<i32>() as f64;
            assert!((mean as f64 - sum / 4.0).abs() <= 1.0);
        }
    }

    #[test]
    fn numbers_of_any_size_come_back() {
        let numbers: Vec<i32> = (0..256)
            .map(|k| match k % 64 {
                _ if k < 64 => 0,
                0 => i32::MIN,
                1 => i32::MAX,
                k => (k - 30) * 5,
            })
            .collect();
        let mut out = Bits::default();
        pack(&numbers, 16, &mut out);
        let bytes = out.end();
        let mut from = Reader {
            bytes: &bytes,
            room: 0,
            count: 0,
        };
        assert_eq!(unpack(16, &mut from), numbers);
    }

    #[test]
    fn a_chunk_comes_back_and_its_plains_are_left_out() {
        let folder = std::env::temp_dir().join(format!("tiles-{}", std::process::id()));
        let level = TOP - 3;
        let n = SIDE << 3;
        let hills = Noise::new(5, 1, 30.0);
        // Hills in the west, a gentle slope in the east.
        let z: Vec<f32> = (0..n * n)
            .map(|c| {
                let (x, y) = ((c % n) as f64, (c / n) as f64);
                let hill = if x < 250.0 {
                    200.0 * hills.at(x, y)
                } else {
                    0.0
                };
                (300.0 + 0.5 * y + hill) as f32
            })
            .collect();
        let store = Store::open(&folder).unwrap();
        let counts = store.add((2, 1), level, &z).unwrap();
        assert!(counts[level as usize].left_out >= 24);
        let mut whole = vec![0.0; n * n];
        for (y, x) in (0..8).flat_map(|y| (0..8).map(move |x| (y, x))) {
            let tile = store.tile(level, 16 + x, 8 + y).unwrap().unwrap();
            for (c, v) in tile.iter().enumerate() {
                whole[(y * SIDE + c / SIDE) * n + x * SIDE + c % SIDE] = *v as f32 * STEP;
            }
        }
        for (c, (a, b)) in z.iter().zip(&whole).enumerate() {
            let most = if c % n < 250 { 3.5 * STEP } else { 0.6 };
            assert!((a - b).abs() <= most + 1e-3, "{c}: {a} {b}");
        }
        // A cell of a wider level is the mean of those under it.
        let wide = store.tile(level + 1, 8, 4).unwrap().unwrap();
        let mean = [0, 1, n, n + 1].map(|k| z[k]).iter().sum::<f32>() / 4.0;
        assert!((wide[0] as f32 * STEP - mean).abs() < 0.2);
        assert!(store.tile(level, 0, 0).unwrap().is_none());
        drop(store);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
