//! What settled on each cell, epoch after epoch, from the oldest bed to the
//! youngest. Thicknesses in metres of solid rock.

use crate::grid::{Grid, each};
use crate::rock;
use rayon::prelude::*;

/// Loose sediment turns to rock when it is this old and this deep.
const AGE: u16 = 4;
const BURIAL: f64 = 6.0;
const THIN: f64 = 1e-9;

/// Where a bed comes from. Volcanic sources come first.
pub const ARC: u8 = 0;
pub const HOT: u8 = 1;
pub const ASH: u8 = 2;
pub const SHORE: u8 = 3;
pub const OFFSHORE: u8 = 4;
pub const LAKE: u8 = 5;
pub const LAND: u8 = 6;
const ROCK: [u8; 7] = [
    rock::ANDESITE,
    rock::BASALT,
    rock::TUFF,
    rock::SANDSTONE,
    rock::MUDSTONE,
    rock::MUDSTONE,
    rock::SANDSTONE,
];

#[derive(Clone)]
struct Bed {
    epoch: u16,
    source: u8,
    loose: f64,
    solid: f64,
    /// Tilt of the ground when it settled.
    birth: [f32; 3],
}

/// The solid rock at the top of a cell.
#[derive(Clone, Copy, Default)]
pub struct Top {
    pub rock: Option<u8>,
    /// Unbroken volcanic rock at the surface, and the part from a hot spot.
    pub cap: f64,
    pub hot: f64,
}

pub struct Beds {
    cells: Vec<Vec<Bed>>,
    pub top: Vec<Top>,
    /// Tilt to the east and north since the start, and permanent shear.
    tilt: Vec<[f64; 3]>,
}

/// Solid beds of the whole map, by epoch then by cell.
#[derive(Default)]
pub struct Export {
    pub cell: Vec<u32>,
    pub epoch: Vec<u32>,
    pub source: Vec<u8>,
    pub height: Vec<f32>,
    pub motion: Vec<i8>,
}

impl Beds {
    pub fn new(cells: usize) -> Self {
        Beds {
            cells: vec![Vec::new(); cells],
            top: vec![Top::default(); cells],
            tilt: vec![[0.0; 3]; cells],
        }
    }

    /// Follow the ground as it rises by `dz`, `sheared` of it for good. Uniform
    /// uplift tilts nothing.
    pub fn tilt(&mut self, grid: &Grid, dz: &[f64], sheared: Option<&[f64]>) {
        let rows = self.tilt.par_chunks_mut(grid.cols).enumerate();
        rows.for_each(|(i, row)| {
            for (j, t) in row.iter_mut().enumerate() {
                let (north, east) = grid.slopes(dz, i, j);
                t[0] += east;
                t[1] += north;
                if let Some(sheared) = sheared {
                    let (north, east) = grid.slopes(sheared, i, j);
                    t[2] += north.hypot(east);
                }
            }
        });
    }

    /// Bury the loose ground under fresh lava.
    pub fn erupt(&mut self, epoch: u16, stock: &mut [f64], lava: &[f64], hot: &[bool]) {
        let tilt = &self.tilt;
        self.cells
            .par_iter_mut()
            .zip(&mut self.top)
            .zip(stock)
            .enumerate()
            .for_each(|(c, ((beds, top), stock))| {
                if lava[c] <= THIN {
                    return;
                }
                harden(beds, stock, 0.0, |_| true);
                let source = match lava[c] {
                    v if v < 12.0 => ASH,
                    _ if hot[c] => HOT,
                    _ => ARC,
                };
                let birth = tilt[c].map(|v| v as f32);
                beds.push(Bed {
                    epoch,
                    source,
                    loose: 0.0,
                    solid: lava[c],
                    birth,
                });
                *top = surface(beds);
            });
    }

    /// Record one epoch: `cut` metres of rock are gone, `kept` of the old loose
    /// ground is still there, and the rest of `stock` has just settled.
    pub fn settle(
        &mut self,
        epoch: u16,
        stock: &mut [f64],
        kept: &[f64],
        cut: &[f64],
        source: &[u8],
    ) {
        let tilt = &self.tilt;
        self.cells
            .par_iter_mut()
            .zip(&mut self.top)
            .zip(stock)
            .enumerate()
            .for_each(|(c, ((beds, top), stock))| {
                let mut cut = cut[c].max(0.0);
                for b in beds.iter_mut().rev() {
                    let loss = b.solid.min(cut);
                    b.solid -= loss;
                    cut -= loss;
                }
                // Keep the oldest part of what is left. Fresh sediment cannot
                // restore the age of what was washed away.
                let kept = kept[c].min(*stock);
                let mut keep = kept.max(0.0);
                for b in beds.iter_mut() {
                    b.loose = b.loose.min(keep);
                    keep -= b.loose;
                }
                beds.retain(|b| b.loose > THIN || b.solid > THIN);
                let fresh = *stock - kept + keep;
                if fresh > THIN {
                    let birth = tilt[c].map(|v| v as f32);
                    beds.push(Bed {
                        epoch,
                        source: source[c],
                        loose: fresh,
                        solid: 0.0,
                        birth,
                    });
                }
                harden(beds, stock, BURIAL, |b| epoch - b.epoch >= AGE);
                *top = surface(beds);
            });
    }

    /// Solid beds inside the map. Loose ones are part of the sediment layer.
    pub fn export(&self, grid: &Grid) -> Export {
        let wide = grid.cols - 2 * grid.pad;
        let cells: Vec<usize> = grid.core().collect();
        let high = cells.len() / wide;
        let mut order: Vec<(u32, u32, u32)> = Vec::new();
        for (id, &c) in cells.iter().enumerate() {
            for (k, b) in self.cells[c]
                .iter()
                .enumerate()
                .filter(|(_, b)| b.solid > THIN)
            {
                // Each eruption comes before the sediment of its epoch.
                let event = 2 * b.epoch as u32 + (b.source >= SHORE) as u32;
                order.push((event, id as u32, k as u32));
            }
        }
        order.par_sort_unstable();
        let mut out = Export::default();
        for (_, id, k) in order {
            let c = cells[id as usize];
            let bed = &self.cells[c][k as usize];
            let (i, j) = (id as usize / wide, id as usize % wide);
            // Beds at the frame lack the neighbours that would complete them.
            let frame = i == 0 || j == 0 || i == high - 1 || j == wide - 1;
            let motion = if frame {
                [0; 3]
            } else {
                moved(self.tilt[c], bed.birth)
            };
            out.cell.push(id);
            out.epoch.push(bed.epoch as u32);
            out.source.push(bed.source);
            out.height.push(bed.solid as f32);
            out.motion.extend(motion);
        }
        out
    }

    /// Solid rock laid down on a cell since the start.
    pub fn thickness(&self, c: usize) -> f64 {
        self.cells[c].iter().map(|b| b.solid).sum()
    }

    /// Volcanic rock on top of each cell, in quarter metres, negative over a hot
    /// spot.
    pub fn caps(&self) -> Vec<i16> {
        each(self.top.len(), |c| {
            let Top { cap, hot, .. } = self.top[c];
            let quarters = (cap * 4.0).round_ties_even();
            assert!(
                quarters <= i16::MAX as f64,
                "volcano too thick for the atlas"
            );
            if hot > cap * 0.5 {
                -quarters as i16
            } else {
                quarters as i16
            }
        })
    }
}

/// Turn what lies deeper than `free` metres to rock, from the bottom up.
fn harden(beds: &mut [Bed], stock: &mut f64, free: f64, ready: impl Fn(&Bed) -> bool) {
    let mut room = (*stock - free).max(0.0);
    for b in beds.iter_mut().take_while(|b| ready(b)) {
        let amount = room.min(b.loose);
        b.loose -= amount;
        b.solid += amount;
        room -= amount;
        *stock -= amount;
    }
    *stock = stock.max(0.0);
}

fn surface(beds: &[Bed]) -> Top {
    let mut top = Top::default();
    for b in beds.iter().filter(|b| b.solid > THIN) {
        top.rock = Some(ROCK[b.source as usize]);
        if b.source < SHORE {
            top.cap += b.solid;
            top.hot += if b.source == HOT { b.solid } else { 0.0 };
        } else {
            (top.cap, top.hot) = (0.0, 0.0);
        }
    }
    top
}

/// Tilt and shear of a bed since its birth, each squeezed into a byte.
fn moved(now: [f64; 3], birth: [f32; 3]) -> [i8; 3] {
    let [x, y, sheared] = [0, 1, 2].map(|k| now[k] - birth[k] as f64);
    let tilt = x.hypot(y);
    let scale = 127.0 * (tilt / 0.04).tanh() / tilt.max(1e-15);
    [x * scale, y * scale, 127.0 * (sheared / 0.02).tanh()].map(|v| v.round_ties_even() as i8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sediment_hardens_when_buried_and_wears_from_the_top() {
        let mut beds = Beds::new(1);
        let mut stock = vec![0.0];
        for epoch in 1..=8 {
            let kept = stock.clone();
            stock[0] += 5.0;
            beds.settle(epoch, &mut stock, &kept, &[0.0], &[LAKE]);
        }
        // Forty metres settled. The youngest beds and the top stay loose.
        let solid: f64 = beds.cells[0].iter().map(|b| b.solid).sum();
        assert!((solid + stock[0] - 40.0).abs() < 1e-9 && solid > 15.0 && stock[0] >= BURIAL);
        assert_eq!(beds.top[0].rock, Some(rock::MUDSTONE));

        beds.erupt(9, &mut stock, &[30.0], &[true]);
        assert_eq!(stock[0], 0.0);
        assert_eq!(
            (beds.top[0].rock, beds.top[0].cap),
            (Some(rock::BASALT), 30.0)
        );
        beds.settle(9, &mut stock, &[0.0], &[32.0], &[LAND]);
        assert_eq!(beds.top[0].rock, Some(rock::MUDSTONE));
        let left: f64 = beds.cells[0].iter().map(|b| b.solid).sum();
        assert!((left - 38.0).abs() < 1e-9);
    }
}
