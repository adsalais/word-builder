//! Walls of rock with rubble at their foot, set on the finest cells once erosion is over,
//! as it would melt them. The heights of a slope are shared out anew: a part of it becomes
//! sheer, and what is above and below leans less.
//!
//! Walls have two causes. In cold country, old glaciers dug valleys with a flat floor and
//! upright sides: such walls stand at one height above the river. Where the rock lies in
//! beds, the hard ones stand out: such walls go round the mountains at one height above the
//! sea. No rock is as hard everywhere: it is made of blocks, and the cracks between them wear
//! first. Metres.

use crate::grid::{Grid, each, ramp};
use crate::noise::Noise;
use crate::{biomes, rock};
use rayon::prelude::*;

/// How far a noise is from 0, as a rule.
const SPREAD: f64 = 0.41;
/// Square metres that a valley drains at the least, for its river to tell the height of its floor.
pub const VALLEY: f64 = 6.0e6;
/// Way over which the crests above a valley are looked for.
const AROUND: f64 = 2600.0;
/// Relief where walls begin, and where they are whole.
const RELIEF: [f64; 2] = [220.0, 600.0];
/// Slopes of the atlas where walls begin, and where they are whole.
const SLOPES: [f64; 2] = [0.16, 0.42];
/// The same in deserts, where the edges of low plateaus stand upright too: no soil creeps over them.
const DRY_RELIEF: [f64; 2] = [70.0, 190.0];
const DRY_SLOPES: [f64; 2] = [0.05, 0.17];
/// How much the share of slopes with walls differs from one country to the next, and how wide
/// these are.
const DIFFERS: f64 = 0.16;
const COUNTRY: f64 = 70_000.0;
/// Walls are more common high up: heights where that begins and ends, and what they add to the
/// share at the most. Low down it is as much less, by the second number.
const HIGH: [f64; 2] = [600.0, 3800.0];
const HIGHER: [f64; 2] = [0.3, 0.15];
/// Mean temperature of the crests where old glaciers left walls, and where these are whole.
const COLD: [f64; 2] = [7.0, 0.0];
/// Mean temperature where frost begins to split the rock, and where it does so most.
const FROST: [f64; 2] = [5.0, -5.0];
/// How far it breaks crests into teeth, as a part of what blocks stand out.
const TEETH: f64 = 0.55;
/// How much faster water and stones wear a crack than the rock beside it, and how much more
/// where water freezes in it.
const FASTER: f64 = 1.3;
const FROZEN: f64 = 1.4;
/// Height of the shoulder over a valley: its part of the relief, and its least and most.
const SHOULDER: [f64; 2] = [0.32, 0.72];
const SHOULDERS: [f64; 2] = [170.0, 640.0];
/// Part of the ribs and gullies that a wall keeps of the slope it was.
const RIBS: f32 = 0.35;
/// What becomes of the heights below the shoulder, 1 there: the floor, the rubble, the wall, the
/// shoulder, and back to what it was.
const TROUGH: [[f64; 2]; 6] = [
    [0.0, 0.0],
    [0.24, 0.04],
    [0.58, 0.33],
    [0.68, 0.98],
    [1.05, 1.12],
    [1.9, 1.9],
];
/// The same for the edge of a table of the desert, where 1 is its top: a short apron, and a wall
/// of two thirds of the height.
const TABLE: [[f64; 2]; 7] = [
    [0.0, 0.0],
    [0.35, 0.08],
    [0.6, 0.2],
    [0.68, 0.9],
    [0.85, 0.97],
    [1.0, 1.0],
    [1.5, 1.5],
];
/// Relief under which the blocks of rock of a wall stand out less, as they are as wide as it is high.
const WHOLE: f64 = 600.0;
/// Thickness of a bed, and the height of a wall in it at the most, as a part of that.
const BEDS: [(f64, f64); 2] = [(340.0, 0.58), (105.0, 0.5)];
/// Part of a bed that its wall takes before it is raised.
const SHEER: f64 = 0.09;
/// Width of the blocks of rock. How far they stand out or back, and how deep the cracks
/// between them are, for that width.
const BLOCKS: [f64; 3] = [760.0, 330.0, 150.0];
const OUT: f64 = 0.085;
const CRACK: f64 = 0.2;
/// Half the width of a crack.
const OPEN: f64 = 62.0;
/// Slope from which stones fall, and the one they come to rest on.
const FALLS: f32 = 1.25;
const RESTS: f32 = 0.64;
/// Depth of what has fallen from a wall, and steps on its way down.
const FALLEN: f32 = 5.0;
const STEPS: usize = 36;

/// What walls depend on around a cell of the atlas.
#[derive(Clone, Copy, Default)]
pub struct Site {
    /// Height of the river below, and from there to the crests.
    pub floor: f32,
    pub relief: f32,
    /// How much of a wall old ice left there, and hard beds, from 0 to 1.
    pub ice: f32,
    pub beds: f32,
    /// How hard frost splits the rock, from 0 to 1.
    pub frost: f32,
    /// Which part of the slopes that could have walls has them.
    pub share: f32,
    /// How much of a desert it is, from 0 to 1.
    pub dry: f32,
}

/// Heights of the atlas, water included, its rocks and its biomes.
pub struct Atlas<'a> {
    pub top: &'a [f32],
    pub kinds: &'a [u8],
    pub biomes: &'a [u8],
}

pub struct Cliffs {
    seed: u64,
    grid: Grid,
    sites: Vec<Site>,
    shoulders: Noise,
    /// Where slopes have walls and where they were spared.
    spared: [Noise; 2],
    country: Noise,
    /// How the beds lie, and where each of them is hard.
    lie: [Noise; 2],
    hard: Noise,
    /// Moves the cracks, or they would be straight.
    bend: [Noise; 2],
}

/// How much of a wall the beds of a rock make.
fn beds(kind: u8) -> f64 {
    match kind {
        rock::LIMESTONE | rock::DOLOMITE | rock::CLIFF => 1.0,
        rock::SANDSTONE | rock::QUARTZITE | rock::CONGLOMERATE | rock::MARBLE => 0.9,
        rock::BASALT | rock::ANDESITE | rock::RHYOLITE => 0.8,
        rock::SCHIST | rock::SLATE | rock::GNEISS => 0.45,
        rock::GRANITE | rock::CHALK => 0.35,
        _ => 0.1,
    }
}

/// Which part of the slopes that could have walls has them. Bare rock breaks and falls, where
/// soil and roots cover it slopes wear evenly.
fn share(biome: u8) -> f64 {
    match biome {
        biomes::HOT_DESERT | biomes::COLD_DESERT | biomes::FOG_DESERT | biomes::SALT_FLAT => 0.9,
        biomes::SEMI_DESERT => 0.8,
        biomes::DRY_SCRUB | biomes::LAVA_FIELD => 0.65,
        biomes::MEDITERRANEAN | biomes::STEPPE => 0.45,
        biomes::SAVANNA | biomes::ALPINE | biomes::ICE | biomes::GLACIER | biomes::TUNDRA => 0.4,
        biomes::RAINFOREST | biomes::CLOUD_FOREST | biomes::GIANT_FOREST => 0.25,
        biomes::SAND_SEA | biomes::WHITE_DUNES | biomes::BADLANDS => 0.1,
        _ => 0.3,
    }
}

/// How much like a desert a country with such a share is.
fn dry(share: f64) -> f64 {
    ramp((share - 0.6) / 0.2)
}

/// How well a rock stands as the side of an old trough.
fn stands(kind: u8) -> f64 {
    ramp(rock::KINDS[kind as usize].strength / 0.45)
}

impl Cliffs {
    /// `next` is the way of the water, `valley` whether a river there tells the floor, `slope` and
    /// `warmth` the slope and how warm it would be at the sea, for each cell of the atlas.
    pub fn new(
        seed: u64,
        grid: Grid,
        Atlas { top, kinds, biomes }: Atlas,
        next: impl Fn(usize) -> Option<usize> + Sync,
        valley: impl Fn(usize) -> bool + Sync,
        slope: impl Fn(usize) -> f64 + Sync,
        warmth: impl Fn(usize) -> f64 + Sync,
    ) -> Self {
        let n = top.len();
        let floor = floors(
            top,
            &each(n, |c| {
                if valley(c) {
                    c as u32
                } else {
                    next(c).unwrap_or(c) as u32
                }
            }),
        );
        let floor = soften(&grid, floor, 2);
        let reach = (AROUND / grid.h).round() as isize;
        // The highest or the lowest place around.
        let most = |sign: f32| {
            let mut most = each(n, |c| sign * top[c]);
            for side in [(0, 1), (1, 0)] {
                let from = most;
                most = grid.each(|i, j| {
                    (-reach..=reach)
                        .filter_map(|k| grid.near(i, j, (side.0 * k, side.1 * k)))
                        .fold(f32::MIN, |best, c| best.max(from[c]))
                });
            }
            soften(&grid, most, 4)
        };
        let crest = most(1.0);
        // (In deserts, where few rivers tell it.)
        let foot = most(-1.0);
        let steep = soften(&grid, each(n, |c| slope(c) as f32), 2);
        let share = soften(&grid, each(n, |c| share(biomes[c]) as f32), 5);
        let high = soften(&grid, top.to_vec(), 3);
        let sites = each(n, |c| {
            let share = share[c] as f64;
            let dry = dry(share);
            let limits =
                |wet: [f64; 2], arid: [f64; 2]| [0, 1].map(|k| wet[k] + (arid[k] - wet[k]) * dry);
            let (reliefs, slopes) = (limits(RELIEF, DRY_RELIEF), limits(SLOPES, DRY_SLOPES));
            let floor = floor[c] + dry as f32 * (-foot[c] - floor[c]);
            let relief = (crest[c] - floor).max(0.0) as f64;
            let part = ramp((relief - reliefs[0]) / (reliefs[1] - reliefs[0]))
                * ramp((steep[c] as f64 - slopes[0]) / (slopes[1] - slopes[0]));
            let cold = warmth(c) - 0.0065 * crest[c] as f64;
            Site {
                floor,
                relief: relief as f32,
                ice: (part * ramp((cold - COLD[0]) / (COLD[1] - COLD[0])) * stands(kinds[c]))
                    as f32,
                beds: (part * beds(kinds[c])) as f32,
                frost: (ramp(
                    (warmth(c) - 0.0065 * top[c] as f64 - FROST[0]) / (FROST[1] - FROST[0]),
                ) * rock::KINDS[kinds[c] as usize].frost) as f32,
                share: {
                    let high = ramp((high[c] as f64 - HIGH[0]) / (HIGH[1] - HIGH[0]));
                    // (Deserts have theirs at any height.)
                    let more = (HIGHER[0] + HIGHER[1]) * high - HIGHER[1];
                    (share + (1.0 - dry) * more) as f32
                },
                dry: dry as f32,
            }
        });
        Cliffs {
            seed,
            grid,
            sites,
            shoulders: Noise::new(seed, 600, 5200.0),
            spared: [(606, 4300.0), (607, 1500.0)].map(|(key, w)| Noise::new(seed, key, w)),
            country: Noise::new(seed, 608, COUNTRY),
            lie: [(601, 9000.0), (602, 2700.0)].map(|(key, w)| Noise::new(seed, key, w)),
            hard: Noise::new(seed, 603, 2300.0),
            bend: [604, 605].map(|key| Noise::new(seed, key, 240.0)),
        }
    }

    fn site(&self, x: f64, y: f64) -> Site {
        let at = (x / self.grid.h, y / self.grid.h);
        let read = |c: usize| {
            let Site {
                floor,
                relief,
                ice,
                beds,
                frost,
                share,
                dry,
            } = self.sites[c];
            [floor, relief, ice, beds, frost, share, dry].map(f64::from)
        };
        let [floor, relief, ice, beds, frost, share, dry] =
            self.grid.between(read, at).map(|v| v as f32);
        Site {
            floor,
            relief,
            ice,
            beds,
            frost,
            share,
            dry,
        }
    }

    /// Whether slopes have walls there, from 0 to 1, so that this `share` of them does.
    fn chosen(&self, x: f64, y: f64, share: f64) -> f64 {
        // (Less where it is close to all or none.)
        let share = share.clamp(0.0, 1.0);
        let differs = DIFFERS * 4.0 * share * (1.0 - share);
        let share = share + differs * self.country.at(x, y) / SPREAD;
        let [wide, narrow] = &self.spared;
        let luck = (0.85 * wide.at(x, y) + 0.53 * narrow.at(x, y)) / SPREAD;
        // (Which part of all places has less than that: close to that of a bell curve.)
        let rank = 1.0 / (1.0 + (-1.7 * luck).exp());
        ramp((share - rank) / 0.12 + 0.5)
    }

    /// How fast the rock wears there, 1 for most: blocks of it are harder than others, and the
    /// cracks between them go first, most of all where frost opens them.
    pub fn wear(&self, x: f64, y: f64) -> f64 {
        let [mut stand, mut open] = [0.0, 0.0f64];
        self.each_block(x, y, |_, s, o| {
            stand += s;
            open = open.max(o);
        });
        let frost = self.site(x, y).frost as f64;
        (1.0 - 0.85 * stand).clamp(0.35, 1.8)
            * (1.0 + open * (FASTER + FROZEN * frost))
            * (1.0 + 0.4 * frost)
    }

    /// What walls add at a place where the slopes, without their small relief, are `z` high.
    /// `slope` is how steep they are.
    fn at(&self, (x, y): (f64, f64), z: f64, slope: f64) -> f64 {
        let site = self.site(x, y);
        // 1 on slopes of mountains and 0 on level ground.
        let steep = ramp((slope - 0.2) / 0.4);
        let above = z - site.floor as f64;
        if above <= 0.0 || (site.ice <= 0.0 && site.beds <= 0.0 && site.frost <= 0.0) {
            return 0.0;
        }
        let chosen = self.chosen(x, y, site.share as f64);
        let (ice, beds) = (site.ice as f64 * chosen, site.beds as f64 * chosen);
        let dry = site.dry as f64;
        // (Frost splits what stands upright more than what is smooth.)
        let whole = 1.0 - dry * (1.0 - ramp(site.relief as f64 / WHOLE));
        let uneven = self.blocks(x, y) * whole * (0.35 + 0.65 * chosen);
        let luck = 0.5 + 0.9 * self.shoulders.at(x, y);
        let part = SHOULDER[0] + (SHOULDER[1] - SHOULDER[0]) * luck.clamp(0.0, 1.0);
        let shoulder = (part * site.relief as f64).clamp(SHOULDERS[0], SHOULDERS[1]);
        let u = above / shoulder;
        // (Cracks do not dig into the floor.)
        let v = (u + uneven / shoulder * ramp(u / 0.4)).max(0.0);
        let trough = ice * shoulder * (bent(&TROUGH, v) - v);
        // Rubble hides the beds at the foot, and few show in the wall itself.
        let shown = 1.0 - ice * (1.0 - 0.8 * ramp((u - 0.75) / 0.4));
        let beds = beds * shown * ramp((above - 15.0) / 60.0);
        // Frost breaks high slopes and crests into teeth.
        let table = {
            let high = site.relief.max(1.0) as f64;
            let u = (above + uneven * ramp(above / high / 0.4)).max(0.0) / high;
            // (Not on level ground, whose heights around tell nothing of it.)
            dry * beds * high * ramp((slope - 0.05) / 0.12) * (bent(&TABLE, u) - u)
        };
        let beds = beds * (1.0 - 0.6 * dry);
        let mut more =
            trough + table + TEETH * site.frost as f64 * steep * uneven * ramp(above / 200.0);
        if beds > 0.0 {
            let lie =
                0.03 * x - 0.02 * y + 260.0 * self.lie[0].at(x, y) + 70.0 * self.lie[1].at(x, y);
            let least = 0.35 - 0.3 * dry;
            for (k, (thick, wall)) in BEDS.into_iter().enumerate() {
                let t = (z + more + lie + uneven) / thick;
                let bed = t.floor();
                let own = bed + 100.0 * k as f64;
                let (far, middle) = luck2(self.seed ^ 0xBED5, own as i64, k as i64);
                let there = self.hard.at(x + 7919.0 * own, y - 3571.0 * own);
                let hard = ramp((there + far - least) / 0.55);
                // (No bed shows where the land is not as high as it is thick.)
                let beds = beds * ramp(site.relief as f64 / thick);
                more += beds * hard * wall * thick * step(t - bed, 0.35 + 0.35 * middle);
            }
        }
        more
    }

    /// How far the rock stands out, or back where it is weaker, in metres of height.
    pub fn blocks(&self, x: f64, y: f64) -> f64 {
        let mut sum = 0.0;
        self.each_block(x, y, |wide, stand, open| {
            sum += wide * (2.0 * OUT * stand - CRACK * open)
        });
        sum
    }

    /// For each size of blocks: their width, how far the one there stands out, from -0.5 to 0.5, and
    /// how much of a crack it is, from 0 to 1.
    fn each_block(&self, x: f64, y: f64, mut tell: impl FnMut(f64, f64, f64)) {
        let [u, v] = [0, 1].map(|k| 55.0 * self.bend[k].at(x, y));
        let (x, y) = (x + u, y + v);
        for wide in BLOCKS {
            let seed = self.seed ^ wide as u64;
            let (p, q) = (x / wide, y / wide);
            let (i, j) = (p.floor(), q.floor());
            let mut near = [(f64::MAX, 0.0, 0.0, 0.0); 2];
            for (a, b) in (-1..=1).flat_map(|a| (-1..=1).map(move |b| (a, b))) {
                let (i, j) = (i as i64 + a, j as i64 + b);
                let (s, t) = luck2(seed, i, j);
                let (s, t) = (i as f64 + s, j as f64 + t);
                let far = (p - s).powi(2) + (q - t).powi(2);
                let one = (far, s, t, luck2(seed ^ 0xB10C, i, j).0);
                if far < near[0].0 {
                    near = [one, near[0]];
                } else if far < near[1].0 {
                    near[1] = one;
                }
            }
            let [a, b] = near;
            // Way to the crack between both, in metres.
            let edge = wide * (b.0 - a.0) / (2.0 * (a.1 - b.1).hypot(a.2 - b.2).max(1e-6));
            // Some cracks are wide open, most are closed. The same from both sides.
            let weak = ((a.3 + b.3) * 7.31).fract();
            let open = ramp((weak - 0.45) / 0.5) * (1.0 - ramp(edge / OPEN));
            let own = 0.5 + 0.5 * ramp(edge / 40.0);
            let stand = own * a.3 + (1.0 - own) * b.3 - 0.5;
            tell(wide, stand, open);
        }
    }

    /// Set the walls into `n` by `n` cells `h` wide from a corner, and let stones fall from them.
    /// `held` cells keep their height.
    pub fn set(
        &self,
        corner: [f64; 2],
        (n, h): (usize, f64),
        z: &mut [f32],
        soil: &mut [f32],
        held: &[bool],
    ) {
        let place = |c: usize| {
            let at = |k: usize, from: f64| from + (k as f64 + 0.5) * h;
            (at(c % n, corner[0]), at(c / n, corner[1]))
        };
        let grid = Grid {
            rows: n,
            cols: n,
            h,
            pad: 0,
        };
        // (Most of the world has no walls: nothing to look for.)
        let cells = |from: f64, all: usize| {
            let at = |v: f64| ((v / self.grid.h).max(0.0) as usize).min(all - 1);
            at(from - self.grid.h)..at(from + (n + 1) as f64 * h) + 1
        };
        let columns = cells(corner[0], self.grid.cols);
        let any = cells(corner[1], self.grid.rows).any(|i| {
            let row = &self.sites[i * self.grid.cols..][columns.clone()];
            row.iter()
                .any(|s| s.ice > 0.0 || s.beds > 0.0 || s.frost > 0.0)
        });
        if !any {
            return;
        }
        // (Wide enough for the ribs of the slopes to vanish: walls hung in folds like a curtain.)
        let reach = (125.0 / h).round().max(1.0) as usize;
        let smooth = soften(&grid, z.to_vec(), reach);
        let more = each(n * n, |c| {
            if held[c] {
                0.0
            } else {
                let (i, j) = (c / n, c % n);
                let [low, high] =
                    [i.saturating_sub(2), (i + 2).min(n - 1)].map(|i| smooth[i * n + j]);
                let [west, east] =
                    [j.saturating_sub(2), (j + 2).min(n - 1)].map(|j| smooth[i * n + j]);
                let slope = (high - low).hypot(east - west) as f64 / (4.0 * h);
                self.at(place(c), smooth[c] as f64, slope) as f32
            }
        });
        if more.iter().all(|v| *v == 0.0) {
            return;
        }
        // The ribs of the old slope would hang on a wall like the folds of a curtain.
        let new = each(n * n, |c| {
            if more[c] == 0.0 {
                return z[c];
            }
            let (i, j) = (c / n, c % n);
            let high = |i: usize, j: usize| smooth[i * n + j] + more[i * n + j];
            let north = high((i + 1).min(n - 1), j) - high(i.saturating_sub(1), j);
            let east = high(i, (j + 1).min(n - 1)) - high(i, j.saturating_sub(1));
            let wall = ramp((north.hypot(east) as f64 / (2.0 * h) - 0.9) / 1.4) as f32;
            smooth[c] + more[c] + (z[c] - smooth[c]) * (1.0 - (1.0 - RIBS) * wall)
        });
        z.copy_from_slice(&new);
        self.fall(&grid, z, soil, held, &more);
    }

    /// Rubble: stones fall from the walls, gather in the cracks and come to rest in cones below.
    fn fall(&self, grid: &Grid, z: &mut [f32], soil: &mut [f32], held: &[bool], more: &[f32]) {
        let n = grid.cols;
        let steps = grid.steps();
        let inner = |c: usize| c >= n && c < n * (n - 1) && (1..n - 1).contains(&(c % n));
        let far: [f32; 8] = std::array::from_fn(|k| grid.reach(k) as f32);
        // The steepest way down, and how steep.
        let down = |z: &[f32], c: usize| {
            let mut best = (0f32, 0usize);
            for k in 0..8 {
                let s = (z[c] - z[c.wrapping_add_signed(steps[k])]) / far[k];
                if s > best.0 {
                    best = (s, k);
                }
            }
            best
        };
        let mut loose = {
            let z = &*z;
            each(n * n, |c| {
                if held[c] || more[c] == 0.0 || !inner(c) {
                    return 0f32;
                }
                let steep = down(z, c).0;
                FALLEN * ((steep - FALLS) / 0.8).clamp(0.0, 1.5)
            })
        };
        // The rock itself has lost it.
        z.par_iter_mut().zip(&loose).for_each(|(z, l)| *z -= l);
        let bare = each(n * n, |c| inner(c) && more[c] != 0.0 && down(z, c).0 > 0.9);
        let mut moving: Vec<u32> = (0..(n * n) as u32)
            .filter(|&c| loose[c as usize] > 0.0)
            .collect();
        let mut listed: Vec<bool> = loose.iter().map(|l| *l > 0.0).collect();
        for _ in 0..STEPS {
            // (In the order of `moving`, whichever thread finds them: sums depend on it.)
            let find = moving.par_iter().with_min_len(2048).filter_map(|&c| {
                let c = c as usize;
                if held[c] || !inner(c) {
                    return None;
                }
                let high = |c: usize| z[c] + loose[c];
                let own = high(c);
                let (steep, k) = (0..8).fold((0f32, 0), |best, k| {
                    let s = (own - high(c.wrapping_add_signed(steps[k]))) / far[k];
                    if s > best.0 { (s, k) } else { best }
                });
                let much = loose[c].min(0.5 * (steep - RESTS) * far[k]);
                (much > 0.01).then(|| (c, c.wrapping_add_signed(steps[k]), much))
            });
            let goes: Vec<(usize, usize, f32)> = find.collect();
            if goes.is_empty() {
                break;
            }
            for &(from, to, much) in &goes {
                loose[from] -= much;
                // (Rivers and lakes take what reaches them.)
                if !held[to] {
                    if !listed[to] {
                        listed[to] = true;
                        moving.push(to as u32);
                    }
                    loose[to] += much;
                }
            }
        }
        let all = z.par_iter_mut().zip(soil.par_iter_mut());
        all.zip(loose.par_iter().zip(&bare))
            .for_each(|((z, soil), (loose, bare))| {
                if *bare {
                    *soil = 0.0;
                }
                *z += loose;
                *soil += loose;
            });
    }
}

/// What a height `u` becomes, by these heights and what they become, and `u` itself beyond.
fn bent(knots: &[[f64; 2]], u: f64) -> f64 {
    for pair in knots.windows(2) {
        let [[a, low], [b, high]] = [pair[0], pair[1]];
        if u < b {
            return low + (high - low) * (u - a) / (b - a);
        }
    }
    u
}

/// A wall of height 1 around `middle` in a bed that goes from 0 to 1: what it adds is 0 at both ends.
fn step(t: f64, middle: f64) -> f64 {
    let (from, to) = (middle - SHEER / 2.0, middle + SHEER / 2.0);
    if t < from {
        -0.5 * t / from
    } else if t < to {
        (t - middle) / SHEER
    } else {
        0.5 * (1.0 - t) / (1.0 - to)
    }
}

/// Two numbers from 0 to 1 for a cell of a lattice.
fn luck2(seed: u64, i: i64, j: i64) -> (f64, f64) {
    crate::ribs::luck(seed, i, j)
}

/// Height of the cell where each way ends. `next` is the cell itself there.
fn floors(top: &[f32], next: &[u32]) -> Vec<f32> {
    const OPEN: u32 = u32::MAX;
    let mut end = vec![OPEN; top.len()];
    let mut way = Vec::new();
    for c in 0..top.len() {
        let mut at = c;
        way.clear();
        // (Level ground may lead around in a circle: `way` is never longer than this.)
        while end[at] == OPEN && next[at] as usize != at && way.len() < 20_000 {
            way.push(at);
            at = next[at] as usize;
        }
        let last = if end[at] == OPEN { at as u32 } else { end[at] };
        end[at] = last;
        way.iter().for_each(|&c| end[c] = last);
    }
    each(top.len(), |c| top[end[c] as usize])
}

/// Means over some cells around, twice. Fewer near the rim, so that they stay in the middle.
fn soften(grid: &Grid, mut v: Vec<f32>, reach: usize) -> Vec<f32> {
    let (rows, cols) = (grid.rows, grid.cols);
    let near = |k: usize, all: usize| reach.min(k).min(all - 1 - k);
    let mut out = vec![0f32; v.len()];
    for _ in 0..2 {
        out.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
            let from = &v[i * cols..][..cols];
            for (j, out) in row.iter_mut().enumerate() {
                let reach = near(j, cols);
                let all = &from[j - reach..=j + reach];
                *out = all.iter().sum::<f32>() / all.len() as f32;
            }
        });
        // (Whole rows at once: cell by cell, each came from another part of the memory.)
        v.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
            let reach = near(i, rows);
            row.fill(0.0);
            for k in i - reach..=i + reach {
                let from = &out[k * cols..][..cols];
                row.iter_mut().zip(from).for_each(|(v, f)| *v += f);
            }
            let share = 1.0 / (2 * reach + 1) as f32;
            row.iter_mut().for_each(|v| *v *= share);
        });
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heights_keep_their_order_and_meet_the_land_above_and_below() {
        assert_eq!((bent(&TROUGH, 0.0), bent(&TROUGH, 2.5)), (0.0, 2.5));
        assert_eq!((step(0.0, 0.5), step(1.0, 0.5)), (0.0, 0.0));
        for k in 0..2500 {
            let (a, b) = (k as f64 / 1000.0, (k + 1) as f64 / 1000.0);
            assert!(bent(&TROUGH, b) > bent(&TROUGH, a), "at {a}");
            assert!(bent(&TABLE, b) > bent(&TABLE, a), "at {a}");
            if b < 1.0 {
                for (_, wall) in BEDS {
                    let high = |t: f64| t + wall * step(t, 0.4);
                    assert!(high(b) > high(a), "a bed leans back at {a}");
                }
            }
        }
    }

    /// A long valley between two ranges of limestone, `cold` or not, with its water in the middle.
    fn valley(warmth: f64) -> (Grid, Vec<f32>, Cliffs) {
        let grid = Grid {
            rows: 64,
            cols: 64,
            h: 327.68,
            pad: 0,
        };
        let away = |c: usize| (c % 64).abs_diff(32);
        let top: Vec<f32> = (0..64 * 64)
            .map(|c| 300.0 + 190.0 * away(c).min(12) as f32)
            .collect();
        let next = |c: usize| match (c % 64).cmp(&32) {
            std::cmp::Ordering::Less => Some(c + 1),
            std::cmp::Ordering::Greater => Some(c - 1),
            std::cmp::Ordering::Equal => None,
        };
        let atlas = Atlas {
            top: &top,
            kinds: &vec![rock::LIMESTONE; 64 * 64],
            biomes: &vec![biomes::ALPINE; 64 * 64],
        };
        let slope = |c: usize| if away(c) < 12 { 0.58 } else { 0.0 };
        let cliffs = Cliffs::new(7, grid, atlas, next, |c| away(c) == 0, slope, |_| warmth);
        (grid, top, cliffs)
    }

    /// The valley from a cell of the atlas on, `n` cells of 41 m on a side.
    fn part(
        (grid, top, cliffs): &(Grid, Vec<f32>, Cliffs),
        first: usize,
        n: usize,
    ) -> [Vec<f32>; 2] {
        let h = grid.h / 8.0;
        let mut z: Vec<f32> = (0..n * n)
            .map(|c| {
                let at = |k: usize| first as f64 + (k as f64 + 0.5) / 8.0;
                grid.between(|c| [top[c] as f64], (at(c % n), at(c / n)))[0] as f32
            })
            .collect();
        let mut soil = vec![1.0; n * n];
        let corner = [first as f64 * grid.h; 2];
        cliffs.set(corner, (n, h), &mut z, &mut soil, &vec![false; n * n]);
        [z, soil]
    }

    #[test]
    fn cold_valleys_get_walls_with_rubble_below() {
        let [z, soil] = part(&valley(-2.0), 8, 48 * 8);
        let n = 48 * 8;
        let steep = |c: usize| (z[c + 1] - z[c]).abs() / 40.96;
        let inner = (0..n * n)
            .filter(|c| (80..n - 80).contains(&(c / n)) && (80..n - 80).contains(&(c % n)));
        let walls = inner.clone().filter(|&c| steep(c) > 2.0).count();
        assert!(walls > n, "{walls} cells of wall");
        assert!(inner.clone().all(|c| z[c].is_finite() && z[c] > 0.0));
        assert!(inner.clone().any(|c| soil[c] > 10.0), "no rubble");
        // (Downhill: behind it stands the wall.)
        let down = |c: usize| {
            let low = [c - 1, c + 1, c - n, c + n].map(|k| z[k]);
            (z[c] - low.into_iter().fold(f32::MAX, f32::min)) / 40.96
        };
        let deep: Vec<f32> = inner.filter(|&c| soil[c] > 10.0).map(down).collect();
        let mean = deep.iter().sum::<f32>() / deep.len() as f32;
        assert!(mean < 0.8, "rubble falls by {mean} for each metre");
    }

    /// Two parts of the world that are made apart hold the same walls where both see far enough.
    #[test]
    fn parts_agree_on_their_walls() {
        let valley = valley(-2.0);
        let (n, m) = (48 * 8, 40 * 8);
        let ([a, _], [b, _]) = (part(&valley, 8, n), part(&valley, 12, m));
        for (i, j) in (80..m - 80).flat_map(|i| (80..m - 80).map(move |j| (i, j))) {
            let apart = (a[(i + 32) * n + j + 32] - b[i * m + j]).abs();
            assert!(apart < 0.05, "{apart} m at {i}, {j}");
        }
    }

    #[test]
    fn as_many_slopes_have_walls_as_asked() {
        let (_, _, cliffs) = valley(-2.0);
        for share in [0.25, 0.5, 0.9] {
            // (Over the whole map: countries differ.)
            let places =
                (0..90_000).map(|k| ((k % 300) as f64 * 2500.0, (k / 300) as f64 * 4100.0));
            let mean = places.map(|(x, y)| cliffs.chosen(x, y, share)).sum::<f64>() / 90_000.0;
            assert!((mean - share).abs() < 0.06, "{mean} rather than {share}");
        }
    }
}
