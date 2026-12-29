//! A world at every level of the game, in a store on disk (fjall). A tile is 64 by 64
//! cells of one layer, and lies over four tiles of the level below.
//!
//! Heights, soil, ice and bare rock are means: each cell is the mean of the four under it, so no
//! level can disagree with another. A tile only holds what its parent does not tell: three
//! numbers for four cells, less what the slope of the parent foretells.
//!
//! Water, biomes and rocks are sorts, that have no mean: a cell is what most of the four
//! under it are.
//!
//! A tile that would add nearly nothing is left out with all those under it: plains and
//! sea floors stop at wide cells.

use crate::about::About;
use crate::bits::{Bits, Reader};
use crate::streams::{self, Fall, Spot};
use fjall::{Database, Keyspace, KeyspaceCreateOptions, PersistMode};
use rayon::prelude::*;
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::Mutex;

/// Cells on a side of a tile.
pub const SIDE: usize = 64;
/// Level of the cells of the widest tiles. One covers a chunk of the map.
pub const TOP: u32 = 17;
/// Level of the cells of the atlas.
pub const ATLAS: u32 = 15;
/// Heights, ice and the surface of the water are whole numbers of this many metres.
pub const STEP: f32 = 1.0 / 16.0;
/// What a cell of `Water` holds on dry land.
pub const DRY: i32 = i32::MIN;
/// What a cell of `Bare` holds where all is rock.
pub const ALL_BARE: i32 = 255;
/// What a cell of `Mud` holds in the muddiest water.
pub const ALL_MUD: i32 = 255;

/// Side in metres of a cell of `level`: 2^level cm.
pub fn side(level: u32) -> f64 {
    (1u64 << level) as f64 / 100.0
}

/// Cells of the parent under a tile, on a side.
const HALF: usize = SIDE / 2;
/// Cells on a side of the blocks that share one length of code.
const BLOCK: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layer {
    /// Ground without ice and water, in steps of `STEP`.
    Height,
    /// Depth of loose ground, as `from_soil` tells.
    Soil,
    /// Depth of ice on the ground, in steps of `STEP`.
    Ice,
    /// Surface of the lakes and the sea, in steps of `STEP`, or `DRY`.
    Water,
    /// Number in the biomes of `About`.
    Biome,
    /// Number of a kind of rock.
    Rock,
    /// Share of the ground that is bare rock, as it is too steep for anything else: none at
    /// 0, all at `ALL_BARE`. The finest cells are of 82 m: tiles under them repeat them.
    Bare,
    /// How muddy the water is, from 0 (clear) to `ALL_MUD`: of the lakes, the sea and the
    /// rivers. The finest cells are those of the atlas.
    Mud,
}

enum Kind {
    /// Largest number that a tile may lose. A tile with none under it is kept in numbers
    /// of 2^rough: means stay exact, and none adds to its fault.
    Mean {
        loss: i32,
        rough: u32,
    },
    Sort,
}

impl Layer {
    pub const ALL: [Layer; 8] = [
        Layer::Height,
        Layer::Soil,
        Layer::Ice,
        Layer::Water,
        Layer::Biome,
        Layer::Rock,
        Layer::Bare,
        Layer::Mud,
    ];

    pub fn name(self) -> &'static str {
        let names = [
            "heights", "soil", "ice", "water", "biomes", "rocks", "bare", "mud",
        ];
        names[self as usize]
    }

    fn kind(self) -> Kind {
        match self {
            // At most 22 cm off.
            Layer::Height => Kind::Mean { loss: 3, rough: 2 },
            Layer::Soil => Kind::Mean { loss: 1, rough: 1 },
            // Ice only shows its surface.
            Layer::Ice => Kind::Mean { loss: 8, rough: 4 },
            // The game frays the borders of rock, which hides much.
            Layer::Bare => Kind::Mean { loss: 12, rough: 4 },
            Layer::Mud => Kind::Mean { loss: 3, rough: 1 },
            _ => Kind::Sort,
        }
    }
}

/// Soil as a whole number: steps of 4 cm where it is thin, and of a tenth of its depth
/// where nobody sees the bottom.
pub fn to_soil(depth: f32) -> i32 {
    (12.0 * (2.0 * depth).ln_1p()).round() as i32
}

pub fn from_soil(v: i32) -> f32 {
    (v as f32 / 12.0).exp_m1() / 2.0
}

/// Heights in metres as whole numbers.
pub fn to_steps(v: f32) -> i32 {
    (v / STEP).round() as i32
}

/// Values row by row from the south-west.
pub type Tile = Vec<i32>;

/// Tiles written and left out, and bytes.
#[derive(Clone, Copy, Default)]
pub struct Count {
    pub kept: usize,
    pub left_out: usize,
    pub bytes: usize,
}

pub struct Store {
    db: Database,
    layers: Vec<Keyspace>,
    rivers: Keyspace,
    falls: Keyspace,
    about: Keyspace,
    /// What was written, for each layer and level. The rivers come last.
    pub counts: Mutex<Vec<[Count; TOP as usize + 1]>>,
}

/// Square cells of one layer that have the same level.
pub struct Region {
    /// First cell to the east and the north, a multiple of `SIDE`.
    pub first: (usize, usize),
    pub level: u32,
    /// Cells on a side, a multiple of `SIDE`.
    pub n: usize,
    pub values: Tile,
    /// Tiles of the level below that are kept: those over them must be too.
    held: Vec<bool>,
}

impl Region {
    pub fn new(first: (usize, usize), level: u32, n: usize, values: Tile) -> Self {
        assert!(
            values.len() == n * n && [first.0, first.1, n].iter().all(|v| v.is_multiple_of(SIDE))
        );
        Region {
            first,
            level,
            n,
            values,
            held: vec![false; 4 * (n / SIDE).pow(2)],
        }
    }
}

/// One layer over the whole map on the cells of the atlas, where the regions of finer
/// cells come together.
pub struct Wide {
    layer: Layer,
    cols: usize,
    pub values: Tile,
    held: Vec<bool>,
}

impl Wide {
    /// `cols` cells to a row, a multiple of `SIDE`.
    pub fn new(layer: Layer, cols: usize, values: Tile) -> Self {
        let held = vec![false; 4 * values.len() / (SIDE * SIDE)];
        Wide {
            layer,
            cols,
            values,
            held,
        }
    }

    fn put(&mut self, region: &Region) {
        assert_eq!(region.level, ATLAS);
        let (east, north) = region.first;
        for (i, row) in region.values.chunks(region.n).enumerate() {
            self.values[(north + i) * self.cols + east..][..region.n].copy_from_slice(row);
        }
        let side = region.n / HALF;
        for (i, row) in region.held.chunks(side).enumerate() {
            let first = (north / HALF + i) * (self.cols / HALF) + east / HALF;
            self.held[first..][..side].copy_from_slice(row);
        }
    }

    /// The part under one of the widest tiles.
    fn chunk(&self, (east, north): (usize, usize)) -> Region {
        let n = SIDE << (TOP - ATLAS);
        Region {
            first: (east * n, north * n),
            level: ATLAS,
            n,
            values: square(&self.values, self.cols, n, (east, north)),
            held: square(&self.held, self.cols / HALF, n / HALF, (east, north)),
        }
    }
}

/// The square of `n` by `n` that lies `east` and `north` squares from the first.
fn square<T: Copy>(v: &[T], cols: usize, n: usize, (east, north): (usize, usize)) -> Vec<T> {
    let rows = (0..n).flat_map(|i| &v[(north * n + i) * cols + east * n..][..n]);
    rows.copied().collect()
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

/// The sort that most of four cells are, or the first of those that are as many.
fn most([a, b, c, d]: [i32; 4]) -> i32 {
    if a == b || a == c || a == d {
        a
    } else if b == c || b == d {
        b
    } else if c == d {
        c
    } else {
        a
    }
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

/// Cells of a square of `n` by `n`, block after block.
fn blocks(n: usize) -> impl Iterator<Item = [usize; BLOCK * BLOCK]> {
    let corners = (0..n)
        .step_by(BLOCK)
        .flat_map(move |y| (0..n).step_by(BLOCK).map(move |x| y * n + x));
    corners.map(move |first| std::array::from_fn(|k| first + k / BLOCK * n + k % BLOCK))
}

fn pack(numbers: &[i32], n: usize, out: &mut Bits) {
    blocks(n).for_each(|cells| out.numbers(&cells.map(|c| numbers[c])));
}

fn unpack(n: usize, from: &mut Reader) -> Vec<i32> {
    let mut out = vec![0; n * n];
    for cells in blocks(n) {
        let mut block = [0; BLOCK * BLOCK];
        from.numbers(&mut block);
        cells.iter().zip(block).for_each(|(c, v)| out[*c] = v);
    }
    out
}

/// What a tile of means adds to its parent. None: less than `loss`, and none is held
/// under it.
fn shrink_mean(
    cells: impl Fn(usize) -> [i32; 3],
    wide: &[i32],
    held: bool,
    (loss, rough): (i32, u32),
) -> Option<Vec<u8>> {
    let rough = if held { 0 } else { rough };
    let mut planes = [(); 3].map(|_| vec![0; HALF * HALF]);
    let mut most = 0;
    for c in 0..HALF * HALF {
        let [east, up] = foretell(wide, c / HALF, c % HALF);
        let [a, b, twist] = cells(c);
        for (plane, v) in planes.iter_mut().zip([a - east, b - up, twist]) {
            plane[c] = (v + (1 << rough >> 1)) >> rough;
            most = most.max(v.abs());
        }
    }
    if most <= loss && !held {
        return None;
    }
    let mut out = Bits::default();
    out.push(rough, 4);
    planes.iter().for_each(|plane| pack(plane, HALF, &mut out));
    Some(out.end())
}

fn grow_mean(wide: &[i32], bytes: Option<&[u8]>) -> Tile {
    let planes = bytes.map(|bytes| {
        let mut from = Reader::new(bytes);
        let rough = from.take(4);
        [(); 3].map(|_| {
            let mut plane = unpack(HALF, &mut from);
            plane.iter_mut().for_each(|v| *v <<= rough);
            plane
        })
    });
    let mut out = vec![0; SIDE * SIDE];
    for c in 0..HALF * HALF {
        let [east, up] = foretell(wide, c / HALF, c % HALF);
        let [a, b, twist] = planes
            .as_ref()
            .map_or([0; 3], |p| [p[0][c], p[1][c], p[2][c]]);
        let four = part(wide[c], [east + a, up + b, twist]);
        for (at, v) in split(c).into_iter().zip(four) {
            out[at] = v;
        }
    }
    out
}

/// The four cells of a tile under one of the parent.
fn split(c: usize) -> [usize; 4] {
    let at = 2 * (c / HALF) * SIDE + 2 * (c % HALF);
    [at, at + 1, at + SIDE, at + SIDE + 1]
}

/// The sort that the cells before tell of the next one: borders mostly run on.
fn guess(tile: &[i32], c: usize) -> i32 {
    match (c / SIDE, c % SIDE) {
        (0, 0) => tile[0],
        (0, _) => tile[c - 1],
        (_, 0) => tile[c - SIDE],
        _ => {
            let (west, south, corner) = (tile[c - 1], tile[c - SIDE], tile[c - SIDE - 1]);
            if west == corner { south } else { west }
        }
    }
}

/// A tile of sorts: which ones it has, how far each good guess runs, and what comes
/// instead.
pub(crate) fn shrink_sort(tile: &[i32]) -> Vec<u8> {
    let mut sorts = tile.to_vec();
    sorts.sort_unstable();
    sorts.dedup();
    let mut out = Bits::default();
    out.push(sorts.len() as u32 - 1, 12);
    // From the second on, how far each is from the one before.
    let steps = |k: usize| {
        if k == 0 {
            sorts[0]
        } else {
            sorts[k].wrapping_sub(sorts[k - 1])
        }
    };
    out.numbers(&[steps(0)]);
    out.numbers(&(1..sorts.len()).map(steps).collect::<Vec<_>>());
    if sorts.len() == 1 {
        return out.end();
    }
    let at = |v: i32| sorts.binary_search(&v).expect("listed") as u32;
    let bits = (sorts.len() - 1).ilog2() + 1;
    out.push(at(tile[0]), bits);
    let wrong: Vec<usize> = (1..tile.len())
        .filter(|&c| tile[c] != guess(tile, c))
        .collect();
    out.push(wrong.len() as u32, 12);
    let ends = std::iter::once(&0).chain(&wrong);
    let runs: Vec<i32> = ends.zip(&wrong).map(|(a, b)| (b - a) as i32 - 1).collect();
    runs.chunks(32).for_each(|runs| out.numbers(runs));
    wrong.iter().for_each(|&c| out.push(at(tile[c]), bits));
    out.end()
}

pub(crate) fn grow_sort(bytes: &[u8]) -> Tile {
    let mut from = Reader::new(bytes);
    let count = from.take(12) as usize + 1;
    let mut sorts = vec![0; count];
    from.numbers(&mut sorts[..1]);
    from.numbers(&mut sorts[1..]);
    for k in 1..count {
        sorts[k] = sorts[k].wrapping_add(sorts[k - 1]);
    }
    let mut tile = vec![sorts[0]; SIDE * SIDE];
    if count == 1 {
        return tile;
    }
    let bits = (count - 1).ilog2() + 1;
    tile[0] = sorts[from.take(bits) as usize];
    let mut runs = vec![0; from.take(12) as usize];
    runs.chunks_mut(32).for_each(|runs| from.numbers(runs));
    let mut c = 1;
    for run in runs {
        for _ in 0..run {
            tile[c] = guess(&tile, c);
            c += 1;
        }
        tile[c] = sorts[from.take(bits) as usize];
        c += 1;
    }
    for c in c..tile.len() {
        tile[c] = guess(&tile, c);
    }
    tile
}

/// A tile of the widest level has no parent. Each cell of means is told from the one
/// before it.
fn before(z: &[i32], c: usize) -> i32 {
    match (c / SIDE, c % SIDE) {
        (0, 0) => 0,
        (_, 0) => z[c - SIDE],
        _ => z[c - 1],
    }
}

impl Store {
    /// The store in the folder `path`, made if it is not there.
    pub fn open(path: &Path) -> fjall::Result<Self> {
        let db = Database::builder(path).open()?;
        let keyspace = |name: &str| {
            // The tiles are packed already.
            db.keyspace(name, || {
                KeyspaceCreateOptions::default().data_block_compression_policy(
                    fjall::config::CompressionPolicy::all(fjall::CompressionType::None),
                )
            })
        };
        let layers = Layer::ALL.map(|layer| keyspace(layer.name()));
        Ok(Store {
            layers: layers.into_iter().collect::<fjall::Result<_>>()?,
            // (Older worlds have curves in "rivers".)
            rivers: keyspace("streams")?,
            falls: keyspace("falls")?,
            about: keyspace("about")?,
            counts: Mutex::new(vec![Default::default(); Layer::ALL.len() + 1]),
            db,
        })
    }

    /// Write the tiles of a region, and of the levels above it up to `end`. Returns what
    /// it makes there, not written yet.
    fn climb(&self, layer: Layer, mut region: Region, end: u32) -> fjall::Result<Region> {
        let mut batch = self.db.batch();
        while region.level < end {
            let Region {
                first,
                level,
                n,
                values: z,
                held,
            } = region;
            let (half, side) = (n / 2, n / SIDE);
            let four = |c: usize| {
                let at = c / half * 2 * n + c % half * 2;
                [z[at], z[at + 1], z[at + n], z[at + n + 1]]
            };
            let is_held = |k: usize| {
                let (y, x) = (k / side, k % side);
                (0..4).any(|q| held[(2 * y + q / 2) * 2 * side + 2 * x + q % 2])
            };
            let cells = |k: usize, c: usize| {
                (k / side * HALF + c / HALF) * half + k % side * HALF + c % HALF
            };
            let tiles = (0..side * side).into_par_iter();
            let (above, tiles): (Tile, Vec<Option<Vec<u8>>>) = match layer.kind() {
                Kind::Mean { loss, rough } => {
                    let joined: Vec<_> = (0..half * half)
                        .into_par_iter()
                        .map(|c| join(four(c)))
                        .collect();
                    let tiles = tiles.map(|k| {
                        let wide: Vec<i32> =
                            (0..HALF * HALF).map(|c| joined[cells(k, c)].0).collect();
                        let rest = |c: usize| joined[cells(k, c)].1;
                        shrink_mean(rest, &wide, is_held(k), (loss, rough))
                    });
                    let tiles = tiles.collect();
                    (joined.into_par_iter().map(|v| v.0).collect(), tiles)
                }
                Kind::Sort => {
                    let above: Tile = (0..half * half)
                        .into_par_iter()
                        .map(|c| most(four(c)))
                        .collect();
                    let tiles = tiles.map(|k| {
                        let first = k / side * SIDE * n + k % side * SIDE;
                        let rows = (0..SIDE).flat_map(|i| &z[first + i * n..][..SIDE]);
                        let tile: Tile = rows.copied().collect();
                        let told =
                            |c: usize| split(c).iter().all(|&at| tile[at] == above[cells(k, c)]);
                        (is_held(k) || !(0..HALF * HALF).all(told)).then(|| shrink_sort(&tile))
                    });
                    let tiles = tiles.collect();
                    (above, tiles)
                }
            };
            let held = tiles.iter().map(|t| t.is_some()).collect();
            {
                let mut counts = self.counts.lock().expect("no other thread failed");
                let count = &mut counts[layer as usize][level as usize];
                for (k, bytes) in tiles.into_iter().enumerate() {
                    let Some(bytes) = bytes else {
                        count.left_out += 1;
                        continue;
                    };
                    count.kept += 1;
                    count.bytes += bytes.len();
                    let (x, y) = (first.0 / SIDE + k % side, first.1 / SIDE + k / side);
                    batch.insert(&self.layers[layer as usize], key(level, x, y), bytes);
                }
            }
            region = Region {
                first: (first.0 / 2, first.1 / 2),
                level: level + 1,
                n: half,
                values: above,
                held,
            };
        }
        batch.commit()?;
        Ok(region)
    }

    /// Write the tiles of a region that are finer than the atlas, and put the rest in
    /// `wide`.
    pub fn add(&self, region: Region, wide: &mut Wide) -> fjall::Result<()> {
        wide.put(&self.climb(wide.layer, region, ATLAS)?);
        Ok(())
    }

    /// Write the tiles of a layer from the cells of the atlas up.
    pub fn close(&self, wide: &Wide) -> fjall::Result<()> {
        let n = SIDE << (TOP - ATLAS);
        let (cols, rows) = (wide.cols / n, wide.values.len() / wide.cols / n);
        for (x, y) in (0..cols * rows).map(|k| (k % cols, k / cols)) {
            let top = self.climb(wide.layer, wide.chunk((x, y)), TOP)?.values;
            let bytes = match wide.layer.kind() {
                Kind::Mean { .. } => {
                    let mut out = Bits::default();
                    let steps: Vec<i32> =
                        (0..top.len()).map(|c| top[c] - before(&top, c)).collect();
                    pack(&steps, SIDE, &mut out);
                    out.end()
                }
                Kind::Sort => shrink_sort(&top),
            };
            self.count(wide.layer as usize, TOP, bytes.len());
            self.layers[wide.layer as usize].insert(key(TOP, x, y), bytes)?;
        }
        Ok(())
    }

    fn count(&self, layer: usize, level: u32, bytes: usize) {
        let mut counts = self.counts.lock().expect("no other thread failed");
        let count = &mut counts[layer][level as usize];
        (count.kept, count.bytes) = (count.kept + 1, count.bytes + bytes);
    }

    /// Write the pieces of rivers that a tile of one of the levels `streams::KEPT` needs.
    pub fn add_streams(&self, (level, x, y): (u32, usize, usize), lines: &[Vec<Spot>]) -> fjall::Result<()> {
        let bytes = streams::pack(lines);
        self.count(Layer::ALL.len(), level, bytes.len());
        self.rivers.insert(key(level, x, y), bytes)
    }

    /// Those of a tile (`streams::holds` tells which): `streams::cells` makes cells of them. Empty: no river comes near.
    pub fn streams(&self, (level, x, y): (u32, usize, usize)) -> fjall::Result<Vec<Vec<Spot>>> {
        Ok(self.rivers.get(key(level, x, y))?.map_or(Vec::new(), |bytes| streams::unpack(&bytes)))
    }

    /// The falls of a tile of level `streams::FALLS`.
    pub fn add_falls(&self, (x, y): (usize, usize), falls: &[Fall]) -> fjall::Result<()> {
        self.falls.insert(key(streams::FALLS, x, y), streams::pack_falls(falls))
    }

    pub fn falls(&self, (x, y): (usize, usize)) -> fjall::Result<Vec<Fall>> {
        Ok(self.falls.get(key(streams::FALLS, x, y))?.map_or(Vec::new(), |bytes| streams::unpack_falls(&bytes)))
    }

    /// Write the sheet that tells what world this is.
    pub fn describe(&self, about: &About) -> fjall::Result<()> {
        self.about.insert("about", about.to_string())
    }

    /// The sheet, or why this is not a world that can be read.
    pub fn about(&self) -> Result<About, String> {
        let bytes = self.about.get("about").map_err(|e| e.to_string())?;
        let bytes = bytes.ok_or("the world has no sheet that describes it")?;
        std::str::from_utf8(&bytes)
            .map_err(|e| e.to_string())?
            .parse()
    }

    /// Have all of it on the disk for good, and once only: the journal holds a second copy
    /// of each tile until its keyspace is written out.
    pub fn finish(&self) -> fjall::Result<()> {
        for keyspace in self.layers.iter().chain([&self.rivers, &self.falls, &self.about]) {
            keyspace.rotate_memtable_and_wait()?;
        }
        self.db.persist(PersistMode::SyncAll)
    }

    /// The widest tile of a chunk, or none outside the map.
    pub fn top(&self, layer: Layer, x: usize, y: usize) -> fjall::Result<Option<Tile>> {
        let Some(bytes) = self.layers[layer as usize].get(key(TOP, x, y))? else {
            return Ok(None);
        };
        if let Kind::Sort = layer.kind() {
            return Ok(Some(grow_sort(&bytes)));
        }
        let mut z = unpack(SIDE, &mut Reader::new(&bytes));
        for c in 0..z.len() {
            z[c] += before(&z, c);
        }
        Ok(Some(z))
    }

    /// A tile of `level`, from its parent.
    pub fn child(
        &self,
        layer: Layer,
        (level, x, y): (u32, usize, usize),
        parent: &[i32],
    ) -> fjall::Result<Tile> {
        let bytes = self.layers[layer as usize].get(key(level, x, y))?;
        let first = y % 2 * HALF * SIDE + x % 2 * HALF;
        let wide = |c: usize| parent[first + c / HALF * SIDE + c % HALF];
        Ok(match (layer.kind(), bytes) {
            (Kind::Mean { .. }, bytes) => {
                let wide: Vec<i32> = (0..HALF * HALF).map(wide).collect();
                grow_mean(&wide, bytes.as_deref())
            }
            (Kind::Sort, Some(bytes)) => grow_sort(&bytes),
            (Kind::Sort, None) => {
                let at = |c: usize| c / SIDE / 2 * HALF + c % SIDE / 2;
                (0..SIDE * SIDE).map(|c| wide(at(c))).collect()
            }
        })
    }

    /// All tiles of an area, row after row from the south-west: none outside the map. Each
    /// tile above them is read once, whatever number of them it holds.
    pub fn area(
        &self,
        layer: Layer,
        level: u32,
        [columns, rows]: [RangeInclusive<i64>; 2],
    ) -> fjall::Result<Vec<Option<Tile>>> {
        let places = || {
            rows.clone()
                .flat_map(|y| columns.clone().map(move |x| (x, y)))
        };
        if level == TOP {
            // (The place of no tile lies outside the map.)
            let place = |v: i64| usize::try_from(v).unwrap_or(u32::MAX as usize);
            return places()
                .map(|(x, y)| self.top(layer, place(x), place(y)))
                .collect();
        }
        let half = |r: &RangeInclusive<i64>| r.start().div_euclid(2)..=r.end().div_euclid(2);
        let (east, north) = (half(&columns), half(&rows));
        let (west, south, wide) = (*east.start(), *north.start(), east.clone().count());
        let above = self.area(layer, level + 1, [east, north])?;
        let child = |(x, y): (i64, i64)| {
            let k = (y.div_euclid(2) - south) as usize * wide + (x.div_euclid(2) - west) as usize;
            let parent = above[k].as_ref();
            // (Only the places of the map have a parent.)
            parent
                .map(|parent| self.child(layer, (level, x as usize, y as usize), parent))
                .transpose()
        };
        places().map(child).collect()
    }

    /// A tile alone. Reads all those above it, which the game has already.
    pub fn tile(
        &self,
        layer: Layer,
        level: u32,
        x: usize,
        y: usize,
    ) -> fjall::Result<Option<Tile>> {
        if level == TOP {
            return self.top(layer, x, y);
        }
        match self.tile(layer, level + 1, x / 2, y / 2)? {
            Some(parent) => self.child(layer, (level, x, y), &parent).map(Some),
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_cells_come_back_from_their_mean() {
        for k in 0..2000i32 {
            let cells = [k * 37 % 101 - 50, k * 53 % 211, k * 17 % 7 - 90, k % 13];
            let (mean, rest) = join(cells);
            assert_eq!(part(mean, rest), cells);
            let sum = cells.iter().sum::<i32>() as f64;
            assert!((mean as f64 - sum / 4.0).abs() <= 1.0);
        }
        assert_eq!(
            [[1, 2, 2, 3], [4, 5, 6, 7], [1, 2, 3, 3]].map(most),
            [2, 4, 3]
        );
    }

    #[test]
    fn soil_is_told_finely_where_it_is_thin() {
        for depth in [0.0, 0.05, 0.3, 2.0, 40.0, 580.0f32] {
            let back = from_soil(to_soil(depth));
            assert!(
                (back - depth).abs() <= 0.022 + 0.05 * depth,
                "{depth} {back}"
            );
        }
    }

    #[test]
    fn tiles_of_sorts_come_back() {
        let round = |c: usize| (c % SIDE).pow(2) + (c / SIDE).pow(2);
        let tiles: [Tile; 5] = [
            vec![DRY; SIDE * SIDE],
            (0..SIDE * SIDE)
                .map(|c| if round(c) < 900 { 12 } else { DRY })
                .collect(),
            (0..SIDE * SIDE).map(|c| (round(c) / 700) as i32).collect(),
            // All different, then without any rule.
            (0..(SIDE * SIDE) as i32).collect(),
            (0..SIDE * SIDE).map(|c| (c * c % 7) as i32 - 3).collect(),
        ];
        for tile in tiles {
            assert_eq!(grow_sort(&shrink_sort(&tile)), tile);
        }
    }

    #[test]
    fn a_chunk_comes_back_and_its_plains_are_left_out() {
        let folder = std::env::temp_dir().join(format!("tiles-{}", std::process::id()));
        // One chunk of 256 cells of the atlas, in four regions of finer cells.
        let (level, wide, n) = (ATLAS - 1, 256, 512);
        let hills = |x: f64, y: f64| (x / 11.0).sin() * (y / 17.0 + x / 40.0).cos();
        // Hills in the west, a gentle slope in the east.
        let height = |c: usize| {
            let (x, y) = ((c % n) as f64, (c / n) as f64);
            let hill = if x < 250.0 { 200.0 * hills(x, y) } else { 0.0 };
            (300.0 + 0.5 * y + hill) as f32
        };
        let z: Vec<f32> = (0..n * n).map(height).collect();
        let water: Tile = z
            .iter()
            .map(|z| if *z < 330.0 { 5280 } else { DRY })
            .collect();
        let store = Store::open(&folder).unwrap();
        let layers = [
            (Layer::Height, z.iter().copied().map(to_steps).collect()),
            (Layer::Water, water),
        ];
        for (layer, values) in &layers {
            let mut all = Wide::new(*layer, wide, vec![0; wide * wide]);
            for (x, y) in [(0, 0), (256, 0), (0, 256), (256, 256)] {
                let rows = (0..256).flat_map(|i| &values[(y + i) * n + x..][..256]);
                let region = Region::new((x, y), level, 256, rows.copied().collect());
                store.add(region, &mut all).unwrap();
            }
            store.close(&all).unwrap();
            let mut back = vec![0; n * n];
            for (y, x) in (0..8).flat_map(|y| (0..8).map(move |x| (y, x))) {
                let tile = store.tile(*layer, level, x, y).unwrap().unwrap();
                for (c, v) in tile.iter().enumerate() {
                    back[(y * SIDE + c / SIDE) * n + x * SIDE + c % SIDE] = *v;
                }
            }
            if *layer == Layer::Water {
                assert_eq!(&back, values);
                continue;
            }
            for (c, (a, b)) in values.iter().zip(&back).enumerate() {
                assert!(
                    (a - b).abs() <= if c % n < 250 { 3 } else { 9 },
                    "{c}: {a} {b}"
                );
            }
            let tile = store.tile(*layer, ATLAS, 0, 0).unwrap().unwrap();
            let mean = [0, 1, n, n + 1].map(|k| values[k]).iter().sum::<i32>() / 4;
            assert!((tile[0] - mean).abs() < 3);
        }
        assert!(store.counts.lock().unwrap()[0][level as usize].left_out >= 24);
        assert!(store.tile(Layer::Height, level, 8, 0).unwrap().is_none());
        let area = store.area(Layer::Height, level, [-1..=8, 2..=3]).unwrap();
        for (k, tile) in area.into_iter().enumerate() {
            let (x, y) = (k as i64 % 10 - 1, 2 + k / 10);
            let alone = (0..8)
                .contains(&x)
                .then(|| store.tile(Layer::Height, level, x as usize, y));
            assert_eq!(tile, alone.and_then(|t| t.unwrap()));
        }
        drop(store);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
