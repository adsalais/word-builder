//! Three wonders that are hollows of the ground: the crater of a giant volcano, the
//! ring lake of an old meteor, and a river that spreads and dies in a dry trough.
//!
//! They are made when the epochs are over, before the last waters run. The rain then
//! fills them on both maps, as it fills any other hollow. Metres.

use crate::craters::{CONE, Crater, DEPTH, RIM, TALL};
use crate::fourier::blur;
use crate::geology::{SHIELD, VOLCANIC};
use crate::grid::{Grid, each, ramp};
use crate::life::Life;
use crate::niches::wetness;
use crate::noise::Noise;
use crate::random::Random;
use crate::relief::{Lens, Relief};
use crate::rivers::Flow;
use crate::rock::{ANDESITE, BASALT, TUFF};
use crate::towers::highest;
use crate::wonders::{CRATER, INLAND_DELTA, RING_LAKE, Verdict};
use crate::world::YEAR;
use std::f64::consts::PI;

/// Edge of the ring lake, the middle of its ring, and half the width of it.
const OUTER: f64 = 14000.0;
const MIDDLE: f64 = 12000.0;
const HALF: f64 = 1350.0;
/// Depth of the ring, and way over which its banks go back to the country.
const RING: f64 = 150.0;
const SHORE: f64 = 4200.0;
/// Longest valley that the lake drowns.
const ARM: f64 = 13000.0;

/// Half the angle at which the river spreads, and way over which the ground around
/// the trough goes back to its own height.
const SPREAD: f64 = 0.84;
const BANKS: f64 = 8000.0;

#[derive(Clone)]
enum Shape {
    /// `country` is the height of the land around.
    Crater { country: f64, crater: Crater },
    /// `level` is the height of the lowest way out. The lake fills the lower ends of the
    /// valleys around it, and one that leads into the island.
    Ring {
        level: f64,
        peak: [f64; 2],
        arms: Vec<Arm>,
    },
    /// `turn` is where the river flows, from the east to the north.
    Fan { level: f64, turn: f64 },
}

/// A valley under the ring lake, from its mouth up, and half the width of the mouth.
#[derive(Clone)]
struct Arm {
    path: Vec<[f64; 2]>,
    half: f64,
}

impl Arm {
    /// Way from its shore, positive in the water. No narrower than `least`.
    fn within(&self, x: f64, y: f64, least: f64) -> f64 {
        let count = (self.path.len() - 1) as f64;
        let part = |(k, ends): (usize, &[[f64; 2]])| {
            let ([ax, ay], [bx, by]) = (ends[0], ends[1]);
            let (dx, dy) = (bx - ax, by - ay);
            let t = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy).max(1.0);
            let t = t.clamp(0.0, 1.0);
            let half = self.half * (1.0 - 0.68 * (k as f64 + t) / count);
            half.max(least) - (x - ax - t * dx).hypot(y - ay - t * dy)
        };
        let parts = self.path.windows(2).enumerate().map(part);
        parts.fold(f64::NEG_INFINITY, f64::max)
    }
}

/// What a hollow makes of a place.
#[derive(Clone, Copy, Default)]
pub struct Made {
    pub height: f64,
    /// Share of the place that belongs to the wonder.
    pub part: f64,
    /// Depth of the soil, where the old one is gone.
    pub soil: Option<f64>,
}

#[derive(Clone)]
pub struct Hollow {
    /// As in the layer `wonders`.
    pub kind: u8,
    /// Centre, or the place where the river starts to spread.
    pub at: [f64; 2],
    pub radius: f64,
    /// In square kilometres.
    pub area: f64,
    shape: Shape,
    bend: [Noise; 3],
    /// Bays and islands of the ring lake, along the way that the ice went.
    streaks: [Noise; 3],
}

#[derive(Clone, Default)]
pub struct Hollows {
    pub list: Vec<Hollow>,
    /// Where each stands, or what no place could give it.
    pub verdicts: Vec<Verdict>,
    /// Smooth height of the country before.
    base: Vec<f64>,
    /// Change of height, share of each cell in a wonder, and its soil. Empty in a
    /// world without any.
    pub change: Vec<f64>,
    pub part: Vec<f64>,
    pub soil: Vec<Option<f64>>,
}

/// What decides the places.
pub struct Scene<'a> {
    pub seed: u64,
    pub grid: &'a Grid,
    pub z: &'a [f64],
    pub flow: &'a Flow,
    pub lat: &'a [f64],
    /// Mean temperature at the ground, and rain in metres a year.
    pub temp: &'a [f64],
    pub rain: &'a [f64],
    /// What open water loses, in metres a year.
    pub loss: &'a [f64],
    pub kind: &'a [u8],
    /// Depth of the ice today.
    pub ice: &'a [f64],
    /// Tablelands and fjords.
    pub taken: &'a [bool],
}

impl Hollow {
    /// Way from the edge of the fan, positive inside, and way from its start as a
    /// share of its length.
    fn within(&self, x: f64, y: f64, turn: f64) -> (f64, f64) {
        let (dx, dy) = (x - self.at[0], y - self.at[1]);
        let far = dx.hypot(dy);
        let angle = (dy.atan2(dx) - turn + 3.0 * PI).rem_euclid(2.0 * PI) - PI;
        let open = SPREAD - angle.abs();
        let side = if open > -PI / 2.0 {
            far * open.sin()
        } else {
            -far
        };
        let bend = 2300.0 * self.bend[0].at(x, y) + 900.0 * self.bend[1].at(x, y);
        // Narrow where the river comes in.
        let bend = bend * ramp(far / 9000.0);
        (
            (1300.0 + side).min(self.radius - far) + bend,
            far / self.radius,
        )
    }

    /// Way from the shore of the ring lake, positive in the water, and whether the place is
    /// on the side of the island. No valley is narrower than `least` on each side.
    fn water(&self, x: f64, y: f64, arms: &[Arm], least: f64) -> (f64, bool) {
        let (dx, dy) = (x - self.at[0], y - self.at[1]);
        let far = dx.hypot(dy);
        if far > OUTER + ARM + SHORE {
            return (f64::NEG_INFINITY, false);
        }
        let [wide, small] = [0, 1].map(|k| self.bend[k].at(x, y));
        let far = far * (1.0 + 0.05 * wide + 0.02 * small);
        // Wider on one side than on the other.
        let side = self.bend[2].at(self.at[0] + 1.2 * dx, self.at[1] + 1.2 * dy);
        let half = (HALF * (1.0 + 0.8 * side)).max(850.0).max(least);
        let ring = half - (far - MIDDLE).abs();
        let bent = [x + 500.0 * small, y + 500.0 * wide];
        let arm = arms.iter().map(|a| a.within(bent[0], bent[1], least));
        let arm = arm.fold(f64::NEG_INFINITY, f64::max);
        // The ice came from the north, and left long capes and bays.
        let [long, short] = [0, 1].map(|k| self.streaks[k].at(x, 0.32 * y));
        let ragged = if ring > arm { 1.0 } else { 0.3 };
        let ragged = ragged * (900.0 * long + 500.0 * short);
        // Nothing closes the ring, nor the mouth of a valley.
        let open = (ring - 450.0).max(arm - 150.0);
        ((ring.max(arm) + ragged).max(open), far < MIDDLE)
    }

    /// Whether the ring lake covers most of a cell of side `h`.
    fn drowns(&self, x: f64, y: f64, h: f64) -> bool {
        let Shape::Ring { arms, .. } = &self.shape else {
            return false;
        };
        self.water(x, y, arms, 0.55 * h).0 > -0.5 * h
    }

    /// `z` is the height of a place before, `base` that of the country around it, and `h`
    /// the side of a cell.
    fn make(&self, x: f64, y: f64, z: f64, base: f64, h: f64) -> Option<Made> {
        let far = (x - self.at[0]).hypot(y - self.at[1]);
        let [wide, small, high] = [0, 1, 2].map(|k| self.bend[k].at(x, y));
        match self.shape {
            Shape::Crater {
                country,
                ref crater,
            } => {
                if far > crater.reach() {
                    return None;
                }
                let far = crater.far(x, y);
                let height = country + crater.height(x, y);
                if far > 1.0 {
                    // The lava has buried the small relief close to the rim.
                    let near = crater.near(far);
                    let top = country + (height - country) / near.max(1e-6);
                    return (near > 0.0).then_some(Made {
                        height: z + near * (top - z),
                        part: near,
                        soil: None,
                    });
                }
                let flat = ramp((height - country - TALL + DEPTH - 75.0) / 40.0);
                Some(Made {
                    height,
                    part: 1.0,
                    soil: Some(14.0 * (1.0 - flat)),
                })
            }
            Shape::Ring {
                level,
                peak,
                ref arms,
            } => {
                let (inside, island) = self.water(x, y, arms, 0.55 * h);
                if inside > 0.0 {
                    let isle = self.streaks[2].at(x, 0.45 * y);
                    let deep = 12.0 + (RING + 35.0 * high) * ramp(inside / 1300.0);
                    let isle = ramp((isle - 0.36) / 0.12)
                        * ramp((1400.0 - inside) / 500.0)
                        // Water runs along both shores, or an island would close the ring.
                        * ramp((inside - f64::max(350.0, 1.1 * h)) / 250.0)
                        * ramp((900.0 - (far - MIDDLE).abs()) / 300.0);
                    return Some(Made {
                        height: level + 4.0 - deep + isle * (deep + 16.0),
                        part: 1.0,
                        soil: Some(6.0),
                    });
                }
                let shore = -inside;
                if island {
                    // The ground sprang back in the middle, higher on one side.
                    let way = (x - peak[0]).hypot(y - peak[1]) / 3600.0;
                    let hill = 45.0 + 0.6 * (z - base) + 45.0 * wide + 25.0 * small;
                    let hill = hill.max(14.0) + 290.0 * (-way * way).exp();
                    return Some(Made {
                        height: level + 4.0 + ramp((shore + 250.0) / 2600.0) * hill,
                        part: 1.0,
                        soil: Some(2.0),
                    });
                }
                if shore > SHORE {
                    return None;
                }
                // The ice has worn the banks back. Nothing lower lets the water out.
                let most = level + 6.0 + 0.2 * shore;
                let keep = 0.3 + 0.7 * ramp(shore / SHORE);
                let height = if z > most {
                    most + keep * (z - most)
                } else {
                    z
                };
                let height = height.max(level + 3.0 * ramp((1800.0 - shore) / 600.0));
                let near = shore < 1800.0 || height < z;
                (near && height != z).then_some(Made {
                    height,
                    part: 0.0,
                    soil: None,
                })
            }
            Shape::Fan { level, turn } => {
                if far > self.radius + 2.0 * BANKS {
                    return None;
                }
                let (inside, along) = self.within(x, y, turn);
                if inside > 0.0 {
                    // Deepest where the river comes in, so that the far end dries first.
                    let deep = 0.35 + 1.5 * (1.0 - along).max(0.0);
                    return Some(Made {
                        height: level - deep * ramp(inside / 1200.0),
                        part: ramp(inside / 1500.0),
                        soil: Some(40.0),
                    });
                }
                let away = ramp((-inside - 500.0) / BANKS);
                let bank = level + 0.8 - 0.001 * inside;
                (away < 1.0).then_some(Made {
                    height: bank + away * (z - bank),
                    part: 0.0,
                    soil: None,
                })
            }
        }
    }

    /// Rock of a place `z` metres high that belongs to the wonder.
    fn rock(&self, z: f64) -> Option<u8> {
        let Shape::Crater { country, .. } = self.shape else {
            return None;
        };
        let floor = country + TALL - DEPTH;
        // Flows of lava, with ash between them.
        Some(match (z - floor).rem_euclid(170.0) {
            v if v < 90.0 => BASALT,
            v if v < 125.0 => TUFF,
            _ => ANDESITE,
        })
    }
}

/// Smooth fields that the places are judged by.
struct Fields<'a> {
    scene: &'a Scene<'a>,
    base: Vec<f64>,
    rough: Vec<f64>,
    land: Vec<f64>,
    busy: Vec<f64>,
    lava: Vec<f64>,
    shield: Vec<f64>,
    river: Vec<f64>,
    lakes: Vec<f64>,
    /// Way to the sea in metres.
    coast: Vec<f64>,
}

type Fits = Vec<(&'static str, f64)>;

fn score(fits: &Fits) -> f64 {
    fits.iter().map(|v| v.1).product()
}

impl<'a> Fields<'a> {
    fn new(scene: &'a Scene) -> Self {
        let Scene { grid, z, flow, .. } = *scene;
        let n = grid.cells();
        let sea = &flow.routes.sea;
        let wide = |f: &(dyn Fn(usize) -> f64 + Sync), scale: f64| {
            blur(&each(n, f), grid.cols, scale / grid.h)
        };
        let is = |v: bool| if v { 1.0 } else { 0.0 };
        let base = wide(&|c| z[c].max(0.0), 7000.0);
        let river = each(n, |c| if sea[c] { 0.0 } else { flow.q[c] / YEAR });
        Fields {
            rough: wide(&|c| (z[c].max(0.0) - base[c]).powi(2), 7000.0),
            land: wide(&|c| is(!sea[c]), 9000.0),
            busy: wide(&|c| is(scene.taken[c] || scene.ice[c] > 1.0), 9000.0),
            lava: wide(&|c| is(!sea[c] && scene.kind[c] == VOLCANIC), 7000.0),
            shield: wide(&|c| is(!sea[c] && scene.kind[c] == SHIELD), 9000.0),
            river: highest(&river, grid.cols, (13000.0 / grid.h) as usize),
            lakes: wide(&|c| is(flow.routes.lake[c]), 10000.0),
            coast: grid.way_to(|c| sea[c]),
            base,
            scene,
        }
    }

    fn even(&self, c: usize, most: f64) -> f64 {
        1.0 / (1.0 + self.rough[c].max(0.0) / (most * most))
    }

    fn wet(&self, c: usize) -> f64 {
        wetness(self.scene.rain[c], self.scene.temp[c])
    }

    fn crater(&self, c: usize) -> Fits {
        let temp = self.scene.temp[c];
        let wet = self.wet(c);
        vec![
            ("volcanic country", ramp(self.lava[c] / 0.55)),
            ("warmth", ramp((temp - 13.0) / 4.0)),
            (
                "half dry air",
                ramp((wet - 0.34) / 0.14) * ramp((0.84 - wet) / 0.2),
            ),
            ("height", ramp((self.base[c] - 150.0) / 250.0)),
            ("even ground", self.even(c, 130.0)),
            ("no other lake", ramp(1.0 - self.lakes[c] / 0.12)),
            ("no large river", ramp((60.0 - self.river[c]) / 45.0)),
            ("inland", ramp((self.land[c] - 0.93) / 0.06)),
            ("room", ramp(1.0 - 5.0 * self.busy[c])),
        ]
    }

    fn ring(&self, c: usize) -> Fits {
        let lat = self.scene.lat[c];
        vec![
            ("old shield", ramp(self.shield[c] / 0.7)),
            (
                "old ice",
                ramp((lat - 46.0) / 6.0) * ramp((66.5 - lat) / 3.0),
            ),
            ("rain", ramp((self.wet(c) - 0.5) / 0.3)),
            ("height", ramp((self.base[c] - 40.0) / 120.0)),
            ("even ground", self.even(c, 110.0)),
            ("no large river", ramp((400.0 - self.river[c]) / 250.0)),
            ("no other lake", ramp(1.0 - self.lakes[c] / 0.07)),
            ("inland", ramp((self.land[c] - 0.95) / 0.05)),
            ("room", ramp(1.0 - 5.0 * self.busy[c])),
        ]
    }

    /// Water that comes into a circle, over what open water would lose in the part of
    /// it beyond `inner`. The rivers around count when they are `let_in`.
    fn fed(&self, c: usize, outer: f64, inner: f64, let_in: bool) -> f64 {
        let Scene {
            grid, flow, loss, ..
        } = *self.scene;
        let (x, y) = grid.place(c);
        let inside = |k: usize| {
            let (a, b) = grid.place(k);
            (a - x).hypot(b - y) < outer
        };
        let (mut comes, mut goes) = (0.0, 0.0);
        for (k, way) in self.around([x, y], outer + 2.0 * grid.h) {
            if way < outer {
                if way > inner {
                    goes += loss[k] * grid.h * grid.h;
                }
                // What falls and runs off inside.
                let above: f64 = grid
                    .sides(k)
                    .filter(|&(_, a)| flow.next(a) == Some(k))
                    .map(|(_, a)| flow.q[a])
                    .sum();
                comes += (flow.q[k] - above).max(0.0);
            } else if let_in && flow.next(k).is_some_and(inside) {
                comes += flow.q[k];
            }
        }
        comes / f64::max(goes, 1.0)
    }

    /// Best cell by `score`, with some luck among those that suit.
    fn best(
        &self,
        key: u64,
        free: impl Fn(usize) -> bool,
        fits: impl Fn(usize) -> Fits,
    ) -> Option<usize> {
        let grid = self.scene.grid;
        let luck = Noise::new(self.scene.seed, key, 80000.0);
        grid.core()
            .filter(|&c| !self.scene.flow.routes.sea[c] && free(c))
            .filter(|&c| score(&fits(c)) > 0.05)
            .map(|c| {
                let (x, y) = grid.place(c);
                (score(&fits(c)) * (1.0 + 0.35 * luck.at(x, y)), c)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|v| v.1)
    }

    /// Cells up to `reach` metres from a place, with the way to them.
    fn around(&self, [x, y]: [f64; 2], reach: f64) -> impl Iterator<Item = (usize, f64)> {
        let grid = *self.scene.grid;
        let wide = (reach / grid.h) as isize + 1;
        let index = |v: f64| (v / grid.h + grid.pad as f64) as usize;
        let (i, j) = (index(y), index(x));
        (-wide..=wide)
            .flat_map(move |a| (-wide..=wide).map(move |b| (a, b)))
            .filter_map(move |side| grid.near(i, j, side))
            .map(move |c| {
                let (a, b) = grid.place(c);
                (c, (a - x).hypot(b - y))
            })
            .filter(move |v| v.1 < reach)
    }

    /// The valleys that the ring lake drowns: from its shore up the lowest ways, apart from
    /// each other, and one into the island.
    fn arms(&self, [x, y]: [f64; 2], level: f64) -> Vec<Arm> {
        const COUNT: usize = 8;
        const TRIES: usize = 48;
        /// Least angle between two of them, and length of a step.
        const APART: f64 = 0.5;
        const STEP: f64 = 700.0;
        let Scene { seed, grid, z, .. } = *self.scene;
        let height = |[x, y]: [f64; 2]| {
            let at = [x, y].map(|v| v / grid.h + grid.pad as f64);
            grid.between(|k| [z[k]], (at[0], at[1]))[0]
        };
        let toward =
            |[x, y]: [f64; 2], way: f64, turn: f64| [x + way * turn.cos(), y + way * turn.sin()];
        let mut random = Random::new(&[seed, 355]);
        let mut found = Vec::new();
        for k in 0..TRIES {
            let out = 2.0 * PI * (k as f64 + random.unit()) / TRIES as f64;
            let long = random.uniform(0.35, 1.0) * ARM;
            let mut path = vec![toward([x, y], MIDDLE, out)];
            let (mut at, mut turn) = (toward([x, y], MIDDLE + HALF, out), out);
            let mut sum = 0.0;
            while (path.len() as f64) * STEP < long {
                // The land must hold the water, beside the valley too.
                let around = (0..8).map(|k| toward(at, 2200.0, k as f64 * PI / 4.0));
                if path.len() > 1 && around.map(height).fold(f64::INFINITY, f64::min) < level + 6.0
                {
                    break;
                }
                path.push(at);
                sum += (height(at) - level).max(0.0);
                let ways = (-2..=2).map(|k| {
                    let next = turn + 0.28 * k as f64;
                    let off = (next - out).sin().abs() + ((next - out).cos() < 0.3) as u8 as f64;
                    (height(toward(at, 2.0 * STEP, next)) + 60.0 * off, next)
                });
                turn = ways.min_by(|a, b| a.0.total_cmp(&b.0)).expect("five").1;
                at = toward(at, STEP, turn);
            }
            if path.len() > 4 {
                // Long ones in low ground first.
                let rank = sum / path.len() as f64 - 12.0 * path.len() as f64;
                let half = random.uniform(420.0, 720.0);
                found.push((rank, out, Arm { path, half }));
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut kept: Vec<(f64, Arm)> = Vec::new();
        for (_, out, arm) in found {
            let clear = |v: &(f64, Arm)| (v.0 - out).cos() < APART.cos();
            if kept.len() < COUNT && kept.iter().all(clear) {
                kept.push((out, arm));
            }
        }
        let mut arms: Vec<Arm> = kept.into_iter().map(|v| v.1).collect();
        let (first, side) = (random.uniform(0.0, 2.0 * PI), random.uniform(-1.0, 1.0));
        let bay = [
            (1.0, 0.0),
            (0.82, 0.03),
            (0.66, 0.15),
            (0.55, 0.42),
            (0.52, 0.8),
        ];
        let bay =
            bay.map(|(far, turn)| toward([x, y], far * MIDDLE, first + f64::copysign(turn, side)));
        arms.push(Arm {
            path: bay.into(),
            half: 900.0,
        });
        arms
    }

    /// The river that would spread best, with its fan.
    fn fan(&self, free: impl Fn(usize) -> bool) -> Option<(Fits, Hollow)> {
        let Scene {
            seed,
            grid,
            z,
            flow,
            temp,
            loss,
            taken,
            ..
        } = *self.scene;
        /// Smallest and largest length of the fan.
        const SHORT: f64 = 17000.0;
        const LONG: f64 = 38000.0;
        let routes = &flow.routes;
        let (bend, streaks) = (bends(seed, INLAND_DELTA), streaks(seed));
        let luck = Noise::new(seed, 342, 60000.0);
        let judge = |c: usize| {
            let (x, y) = grid.place(c);
            let water = flow.q[c];
            // As long as the air and the ground take all of the water.
            let area = 0.85 * water / loss[c].max(0.1);
            let wish = (area / SPREAD).sqrt();
            let radius = wish.clamp(SHORT, LONG);
            // Where the river goes from here.
            let mut to = c;
            for _ in 0..(1.3 * radius / grid.h) as usize {
                match flow.next(to) {
                    Some(k) if !routes.sea[k] => to = k,
                    _ => break,
                }
                let (a, b) = grid.place(to);
                if (a - x).hypot(b - y) > 0.8 * radius {
                    break;
                }
            }
            let (a, b) = grid.place(to);
            if (a - x).hypot(b - y) < 0.3 * radius {
                return None;
            }
            let turn = (b - y).atan2(a - x);
            let mut hollow = Hollow {
                kind: INLAND_DELTA,
                at: [x, y],
                radius,
                area: 0.0,
                shape: Shape::Fan { level: 0.0, turn },
                bend: bend.clone(),
                streaks: streaks.clone(),
            };
            let inside: Vec<usize> = self
                .around([x, y], radius)
                .filter(|v| {
                    let (a, b) = grid.place(v.0);
                    hollow.within(a, b, turn).0 > 0.0
                })
                .map(|v| v.0)
                .collect();
            let count = inside.len().max(1) as f64;
            let mean = |f: &dyn Fn(usize) -> f64| inside.iter().map(|&c| f(c)).sum::<f64>() / count;
            let middle = mean(&|c| z[c].max(0.0));
            // Above the tide. The river comes down to it, never up.
            let level = (z[c] - 1.0).min(middle + 12.0).max(3.0);
            let off = mean(&|c| (z[c] - level).powi(2)).sqrt();
            let bad = mean(&|c| (routes.sea[c] || taken[c] || routes.depth[c] > 25.0) as u8 as f64);
            let wet = mean(&|c| self.wet(c));
            let coast = mean(&|c| self.coast[c]);
            hollow.shape = Shape::Fan { level, turn };
            hollow.area = count * grid.h * grid.h / 1e6;
            let fits = vec![
                ("river", ramp((wish / SHORT - 0.55) / 0.45)),
                (
                    "desert around",
                    ramp((0.42 - wet) / 0.16) * ramp((wet - 0.02) / 0.05),
                ),
                ("warmth", ramp((temp[c] - 9.0) / 5.0)),
                ("flat ground", 1.0 / (1.0 + (off / 65.0).powi(2))),
                ("far from the sea", ramp((coast - 45000.0) / 55000.0)),
                ("height", ramp((middle - 5.0) / 12.0)),
                ("room", ramp(1.0 - 6.0 * bad)),
            ];
            Some((fits, hollow))
        };
        grid.core()
            .filter(|&c| !routes.sea[c] && !routes.lake[c] && free(c))
            .filter(|&c| flow.q[c] > 9.0 * YEAR && self.wet(c) < 0.8 && temp[c] > 9.0)
            .filter_map(judge)
            .max_by(|a, b| {
                let rank =
                    |v: &(Fits, Hollow)| score(&v.0) * (1.0 + 0.25 * luck.at(v.1.at[0], v.1.at[1]));
                rank(a).total_cmp(&rank(b))
            })
    }
}

fn bends(seed: u64, kind: u8) -> [Noise; 3] {
    [(343, 9000.0), (344, 2800.0), (345, 14000.0)]
        .map(|(key, w)| Noise::new(seed ^ (kind as u64) << 8, key, w))
}

fn streaks(seed: u64) -> [Noise; 3] {
    [(347, 1900.0), (348, 800.0), (349, 1500.0)].map(|(key, w)| Noise::new(seed, key, w))
}

impl Hollows {
    pub fn new(scene: &Scene) -> Self {
        /// Least score of a place. A wonder that fits nowhere is left out.
        const LEAST: f64 = 0.3;
        let Scene { seed, grid, z, .. } = *scene;
        let fields = Fields::new(scene);
        let mut out = Hollows::default();
        let clear = |list: &[Hollow], c: usize| {
            let (x, y) = grid.place(c);
            let far = |h: &Hollow| (h.at[0] - x).hypot(h.at[1] - y) > h.radius + 70000.0;
            list.iter().all(far)
        };
        let note = |out: &mut Hollows, kind: u8, fits: Fits, hollow: Option<Hollow>| {
            let hollow = hollow.filter(|_| score(&fits) > LEAST);
            out.verdicts.push(Verdict {
                kind,
                at: hollow.as_ref().map(|h| h.at),
                fits,
            });
            out.list.extend(hollow);
        };
        let round = |kind: u8, c: usize| {
            let (x, y) = grid.place(c);
            let at = [x, y];
            let turn = Noise::new(seed ^ kind as u64, 346, 1000.0).at(x, y) * 3.0 * PI;
            let aside = |way: f64| [x + way * turn.cos(), y + way * turn.sin()];
            let (radius, shape) = if let Some(crater) = Crater::new(seed, kind, at) {
                let ring = fields
                    .around(at, 1.5 * RIM)
                    .filter(|v| v.1 > 0.6 * RIM)
                    .map(|v| fields.base[v.0]);
                let (sum, count) = ring.fold((0.0, 0.0), |s, v| (s.0 + v, s.1 + 1.0));
                let country = sum / f64::max(count, 1.0);
                (RIM, Shape::Crater { country, crater })
            } else {
                // Every way out stands higher than the lake, but the lowest.
                let banks = fields.around(at, 1.15 * OUTER);
                let level = banks
                    .filter(|v| v.1 > 0.95 * OUTER)
                    .map(|v| z[v.0] + scene.flow.routes.depth[v.0])
                    .fold(f64::INFINITY, f64::min);
                let peak = aside(0.24 * MIDDLE);
                let arms = fields.arms(at, level);
                (OUTER, Shape::Ring { level, peak, arms })
            };
            Hollow {
                kind,
                at,
                radius,
                area: PI * radius * radius / 1e6,
                shape,
                bend: bends(seed, kind),
                streaks: streaks(seed),
            }
        };
        let ring = |c: usize| {
            let mut fits = fields.ring(c);
            // Costly, so only where the rest is right.
            let water = if score(&fits) > 0.05 {
                ramp((fields.fed(c, OUTER, MIDDLE - 2.0 * HALF, true) - 0.9) / 0.8)
            } else {
                0.0
            };
            fits.push(("water", water));
            fits
        };
        if let Some(c) = fields.best(340, |c| c % 3 == 0, ring) {
            note(&mut out, RING_LAKE, ring(c), Some(round(RING_LAKE, c)));
        }
        let crater = |c: usize| {
            let mut fits = fields.crater(c);
            let share = if score(&fits) > 0.05 {
                fields.fed(c, RIM, 0.0, false)
            } else {
                0.0
            };
            // The lake covers this share of the floor. The rest is for the grass.
            let small = ramp((share - 0.01) / 0.03) * ramp((0.17 - share) / 0.09);
            fits.push(("small lake", small));
            fits
        };
        let free = |c: usize| c % 3 == 0 && clear(&out.list, c);
        if let Some(c) = fields.best(341, free, crater) {
            note(&mut out, CRATER, crater(c), Some(round(CRATER, c)));
        }
        match fields.fan(|c| clear(&out.list, c)) {
            Some((fits, hollow)) => note(&mut out, INLAND_DELTA, fits, Some(hollow)),
            None => note(&mut out, INLAND_DELTA, Vec::new(), None),
        }
        if out.list.is_empty() {
            return out;
        }
        out.base = fields.base;
        let made = each(grid.cells(), |c| {
            let (x, y) = grid.place(c);
            out.at([x, y], z[c], out.base[c], grid.h).unwrap_or(Made {
                height: z[c],
                ..Made::default()
            })
        });
        out.change = each(made.len(), |c| made[c].height - z[c]);
        out.part = made.iter().map(|m| m.part).collect();
        out.soil = made.iter().map(|m| m.soil).collect();
        out
    }

    /// What the fine relief and its biomes need to know.
    pub fn outline(&self) -> Self {
        Hollows {
            list: self.list.clone(),
            verdicts: self.verdicts.clone(),
            part: self.part.clone(),
            ..Hollows::default()
        }
    }

    fn at(&self, [x, y]: [f64; 2], z: f64, base: f64, h: f64) -> Option<Made> {
        self.list.iter().find_map(|v| v.make(x, y, z, base, h))
    }

    /// Height of a cell of the fine relief, `h` metres wide, from `z` without the wonders.
    /// `at` is the place in cells of the simulation that it reads, and `own` its own in
    /// metres, where the finest cells look for the craters.
    pub fn fine(&self, from: &Grid, at: (f64, f64), own: (f64, f64), h: f64, z: f64) -> f64 {
        let [x, y] = [at.0, at.1].map(|v| (v - from.pad as f64) * from.h);
        let near = |v: &&Hollow| {
            (v.at[0] - x).hypot(v.at[1] - y) < 2.0 * v.radius + f64::max(2.0 * CONE, ARM)
        };
        let Some(hollow) = self.list.iter().find(near) else {
            return z;
        };
        let (x, y) = if hollow.kind == CRATER { own } else { (x, y) };
        let [base] = from.between(|k| [self.base[k]], at);
        hollow.make(x, y, z, base, h).map_or(z, |m| m.height)
    }

    /// Whether the ring lake covers a cell of the simulation, or one beside it.
    pub fn drowns(&self, grid: &Grid, c: usize) -> bool {
        let (x, y) = grid.place(c);
        self.list.iter().any(|v| v.drowns(x, y, grid.h))
    }

    /// Whether a cell of the simulation belongs to one of the wonders.
    pub fn holds(&self, c: usize) -> bool {
        self.part.get(c).is_some_and(|v| *v > 0.0)
    }

    /// Whether a place in metres lies on the floor of the giant crater, where ash
    /// feeds the grass. A crust of `salt` only holds close to the lake.
    pub fn grassy(&self, x: f64, y: f64, salt: bool) -> bool {
        self.list.iter().any(|h| {
            let Shape::Crater { crater, .. } = &h.shape else {
                return false;
            };
            let lake = crater.lake;
            let crust = (lake[0] - x).hypot(lake[1] - y) < 3100.0 + 500.0 * h.bend[1].at(x, y);
            (h.at[0] - x).hypot(h.at[1] - y) < 0.95 * RIM && !(salt && crust)
        })
    }

    /// Whether a place in metres belongs to the ring lake or to its banks, which no
    /// glacier has cut since.
    pub fn banks(&self, (x, y): (f64, f64)) -> bool {
        let near = |h: &Hollow| (h.at[0] - x).hypot(h.at[1] - y) < OUTER + ARM;
        self.list.iter().any(|h| h.kind == RING_LAKE && near(h))
    }

    /// Whether a cell of the fine relief lies on the banks or the island of the ring lake, or
    /// on the cone of the giant crater, where no other water stands. `place` is where it reads the simulation.
    pub(crate) fn dry(&self, [x, y]: [f64; 2]) -> bool {
        self.list.iter().any(|v| match &v.shape {
            Shape::Ring { arms, .. } => {
                let (inside, _) = v.water(x, y, arms, 0.0);
                (-SHORE..=0.0).contains(&inside)
            }
            Shape::Crater { crater, .. } => (0.97..1.7).contains(&crater.far(x, y)),
            _ => false,
        })
    }

    /// What erosion must not wear, as cells of the fine relief with their height: the young
    /// walls of the giant crater, the shores of the ring lake, and the hard sill that holds
    /// it, which the rivers would cut to empty the lake. `place` is where a cell reads the
    /// simulation.
    pub(crate) fn renew(
        &self,
        grid: &Grid,
        place: impl Fn(usize) -> [f64; 2] + Sync,
        z: &[f64],
    ) -> Vec<(u32, f64)> {
        let mut out = Vec::new();
        for hollow in &self.list {
            let new = |c: usize| {
                let (x, y) = grid.place(c);
                let far = (x - hollow.at[0]).hypot(y - hollow.at[1]);
                match &hollow.shape {
                    Shape::Crater { country, crater } if far < 1.6 * RIM => {
                        let fresh = crater.fresh(x, y);
                        let new = country + crater.mean(grid.h, x, y);
                        (fresh > 0.0).then_some(z[c] + fresh * (new - z[c]))
                    }
                    Shape::Ring { level, arms, .. } if far < OUTER + ARM + SHORE => {
                        let [x, y] = place(c);
                        let (inside, island) = hollow.water(x, y, arms, 0.0);
                        if inside > 0.0 {
                            hollow.make(x, y, z[c], z[c], 0.0).map(|m| m.height)
                        } else {
                            (inside > -1400.0 && !island && z[c] < level + 3.0)
                                .then_some(level + 3.0)
                        }
                    }
                    _ => None,
                }
            };
            let all = each(z.len(), new).into_iter().enumerate();
            out.extend(all.filter_map(|(c, new)| Some((c as u32, new?))));
        }
        out
    }

    /// Whether the cell lies where the river spreads.
    pub fn spreads(&self, grid: &Grid, c: usize) -> bool {
        let (x, y) = grid.place(c);
        self.holds(c)
            && self.list.iter().any(|h| {
                h.kind == INLAND_DELTA && (h.at[0] - x).hypot(h.at[1] - y) < 1.2 * h.radius
            })
    }

    /// Rock at a place in cells of the simulation, `z` metres above the sea.
    pub fn rock(&self, from: &Grid, k: usize, at: (f64, f64), z: f64) -> Option<u8> {
        if self.part.get(k).is_none_or(|v| *v < 0.08) {
            return None;
        }
        let [x, y] = [at.0, at.1].map(|v| (v - from.pad as f64) * from.h);
        let near = |h: &&Hollow| (h.at[0] - x).hypot(h.at[1] - y) < 2.5 * h.radius;
        self.list.iter().find(near)?.rock(z)
    }
}

/// Ground where the river spreads.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Marsh {
    #[default]
    None,
    /// Dry all year, between the channels.
    Island,
    /// Under water for some months.
    Flooded,
    /// Reeds along the channels, always wet.
    Reeds,
}

/// Lays the channels, reeds and islands of the inland delta on the fine relief.
/// `Relief::water` is that of the height of the flood.
pub fn raise(life: &Life, relief: &mut Relief) {
    let kind = |h: &&Hollow| h.kind == INLAND_DELTA;
    let Some(hollow) = life.hollows.list.iter().find(kind) else {
        return;
    };
    let Shape::Fan { turn, .. } = hollow.shape else {
        return;
    };
    let grid = relief.grid;
    let lens = Lens::new(&life.grid, grid, life.seed);
    let place = |c: usize| lens.metres(c);
    let index = |v: f64, n: usize| ((v / grid.h + grid.pad as f64).max(0.0) as usize).min(n - 1);
    let wide = 1.15 * hollow.radius;
    let rows = index(hollow.at[1] - wide, grid.rows)..index(hollow.at[1] + wide, grid.rows);
    let cols = index(hollow.at[0] - wide, grid.cols)..index(hollow.at[0] + wide, grid.cols);
    let box_ = rows.flat_map(|i| cols.clone().map(move |j| i * grid.cols + j));
    let inside: Vec<(usize, f64, f64)> = box_
        .filter(|&c| !relief.sea[c])
        .filter_map(|c| {
            let [x, y] = place(c);
            let (edge, along) = hollow.within(x, y, turn);
            (edge > 0.0).then_some((c, edge, along))
        })
        .collect();
    // The surface of the flood.
    let mut levels: Vec<f64> = inside
        .iter()
        .filter(|v| relief.water[v.0] > 0.0)
        .map(|v| relief.z[v.0] + relief.water[v.0])
        .collect();
    if levels.is_empty() {
        return;
    }
    let middle = levels.len() / 2;
    let level = *levels.select_nth_unstable_by(middle, f64::total_cmp).1;
    // The river, where it comes in.
    let way = |c: usize| {
        let [x, y] = place(c);
        (x - hollow.at[0]).hypot(y - hollow.at[1])
    };
    let start = inside.iter().map(|v| v.0).filter(|&c| way(c) < 6000.0);
    let start = start.max_by(|&a, &b| relief.flow[a].total_cmp(&relief.flow[b]));
    let Some(start) = start else { return };
    let water = relief.flow[start];

    let noise = |key: u64, w: f64| Noise::new(life.seed, key, w);
    let mut stream = vec![0f64; grid.cells()];
    for (at, flow) in channels(life.seed, hollow, turn, water) {
        let c = lens.back(at[0], at[1]);
        stream[c] = stream[c].max(flow);
    }
    // From the river to the first of them.
    let first: [f64; 2] = grid.place(lens.back(hollow.at[0], hollow.at[1])).into();
    let (x, y) = grid.place(start);
    let steps = ((first[0] - x).hypot(first[1] - y) / grid.h * 2.0) as usize + 1;
    for k in 0..=steps {
        let t = k as f64 / steps as f64;
        let c = index(y + t * (first[1] - y), grid.rows) * grid.cols
            + index(x + t * (first[0] - x), grid.cols);
        stream[c] = stream[c].max(water);
    }
    // Reeds grow along the channels, further from the large ones.
    let mut reeds = vec![false; grid.cells()];
    for &(c, _, along) in inside.iter().filter(|v| stream[v.0] > 0.0) {
        let reach = (900.0 * (1.0 - along) + 200.0 * (stream[c] / water).sqrt()).max(200.0);
        let wide = (reach / grid.h).round() as isize;
        for side in (-wide..=wide).flat_map(|a| (-wide..=wide).map(move |b| (a, b))) {
            if side.0 * side.0 + side.1 * side.1 <= wide * wide
                && let Some(k) = grid.near(c / grid.cols, c % grid.cols, side)
            {
                reeds[k] = true;
            }
        }
    }
    // Islands are long, and lie along the way of the water.
    let isles = [noise(350, 1700.0), noise(351, 800.0)];
    relief.marsh = vec![Marsh::None; grid.cells()];
    for (c, edge, along) in inside {
        let [x, y] = place(c);
        let (dx, dy) = (x - hollow.at[0], y - hollow.at[1]);
        let far = dx.hypot(dy);
        let angle = (dy.atan2(dx) - turn).sin().asin();
        let (u, v) = (0.42 * far, angle * far.max(6000.0));
        let isle = isles[0].at(u, v) + 0.55 * isles[1].at(u, v);
        // The far end is dry in most years.
        let dry = isle + 0.75 * ramp((along - 0.6) / 0.45) + 0.5 * ramp(1.0 - edge / 1100.0);
        relief.flow[c] = 0.0;
        if stream[c] > 0.0 {
            relief.flow[c] = stream[c];
            relief.z[c] = level - 0.45;
            relief.marsh[c] = Marsh::Reeds;
        } else if reeds[c] && isle < 0.75 {
            relief.z[c] = level - 0.4;
            relief.marsh[c] = Marsh::Reeds;
        } else if dry > 0.42 {
            relief.z[c] = level + (0.3 + 1.6 * (dry - 0.42)).min(1.6);
            relief.marsh[c] = Marsh::Island;
        } else {
            relief.z[c] = level - (0.05 + 0.3 * (0.42 - dry)).min(0.35);
            relief.marsh[c] = Marsh::Flooded;
        }
        relief.water[c] = (level - relief.z[c]).max(0.0);
    }
}

/// Places along the channels, close to each other, and the water that is left there
/// in m3/s. They part again and again, and lose their water to the reeds.
fn channels(seed: u64, hollow: &Hollow, turn: f64, water: f64) -> Vec<([f64; 2], f64)> {
    /// Where channels part, as a share of the length, and by how much of the angle.
    const FORKS: [(f64, f64); 4] = [(0.03, 0.42), (0.17, 0.27), (0.34, 0.17), (0.52, 0.1)];
    /// Smallest share of a branch, and least water that makes one, in m3/s.
    const LEAST: f64 = 0.36;
    const STREAM: f64 = 1.2;
    /// Way between the places.
    const STEP: f64 = 70.0;
    let random = |keys: [u64; 3]| Random::new(&[seed, keys[0], keys[1], keys[2]]);
    let left = |along: f64, end: f64| (1.0 - along / end).max(0.0).powf(0.6);
    let mut out = Vec::new();
    for channel in 0..16u64 {
        // Side, angle and share of each branch on the way. Two channels are one until
        // they part, so they draw the same numbers.
        let mut share = 1.0;
        let mut branches = Vec::new();
        for (fork, &(at, apart)) in FORKS.iter().enumerate() {
            if water * share * LEAST * left(at, 0.9) < STREAM {
                break;
            }
            let id = channel >> (3 - fork);
            let part = random([354, fork as u64, id >> 1]).uniform(LEAST, 1.0 - LEAST);
            let (side, part) = if id & 1 == 0 {
                (-1.0, part)
            } else {
                (1.0, 1.0 - part)
            };
            share *= part;
            let apart = apart * random([353, fork as u64, id]).uniform(0.65, 1.2);
            branches.push((at, side * SPREAD * apart, part));
        }
        let last = channel >> (4 - branches.len());
        let end = random([352, branches.len() as u64, last]).uniform(0.72, 1.0);
        for k in 1..(end * hollow.radius / STEP) as usize {
            let far = k as f64 * STEP;
            let along = far / hollow.radius;
            let (mut angle, mut share) = (0.0, 1.0);
            for &(at, apart, part) in branches.iter().filter(|b| along >= b.0) {
                angle += apart * ramp((along - at) / 0.38);
                share *= part;
            }
            let bend = &hollow.bend[1];
            let (x, y) = (far, angle * hollow.radius);
            let wander = 700.0 * bend.at(x, y) + 420.0 * bend.at(2.3 * x, 2.3 * y + 9e4);
            let angle = turn + angle + wander * ramp(far / 4000.0) / far;
            let flow = water * share * left(along, 1.0);
            if flow < 1.0 {
                break;
            }
            let at = [
                hollow.at[0] + far * angle.cos(),
                hollow.at[1] + far * angle.sin(),
            ];
            out.push((at, flow));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: Grid = Grid {
        rows: 110,
        cols: 110,
        h: 1000.0,
        pad: 0,
    };

    /// A gentle slope to the south, with the sea at the edge and a river in the middle.
    fn slope(high: f64, steep: f64) -> Vec<f64> {
        GRID.each(|i, j| {
            if GRID.is_edge(i, j) {
                return -50.0;
            }
            let side = (j as f64 - 55.0).abs();
            high + steep * i as f64 + 0.2 * side
        })
    }

    fn made(z: &[f64], kind: u8, lat: f64, temp: f64, rain: f64) -> Hollows {
        let n = GRID.cells();
        let runoff = vec![if temp > 15.0 { 0.25 } else { 0.5 }; n];
        let flow = Flow::balanced(&GRID, z, &runoff, |_| 1.0);
        Hollows::new(&Scene {
            seed: 5,
            grid: &GRID,
            z,
            flow: &flow,
            lat: &vec![lat; n],
            temp: &vec![temp; n],
            rain: &vec![rain; n],
            loss: &vec![if temp > 15.0 { 2.0 } else { 0.1 }; n],
            kind: &vec![kind; n],
            ice: &vec![0.0; n],
            taken: &vec![false; n],
        })
    }

    fn after(z: &[f64], hollows: &Hollows) -> Vec<f64> {
        each(z.len(), |c| z[c] + hollows.change[c])
    }

    #[test]
    fn the_ring_lake_closes_around_its_island() {
        let z = slope(200.0, 0.6);
        let hollows = made(&z, SHIELD, 57.0, 1.0, 0.8);
        let ring = hollows.list.iter().find(|h| h.kind == RING_LAKE).unwrap();
        let z = after(&z, &hollows);
        let flow = Flow::balanced(&GRID, &z, &vec![0.5; z.len()], |_| 0.1);
        // Water all around, and land in the middle.
        for k in 0..36 {
            let angle = k as f64 * PI / 18.0;
            // Its shores wind.
            let depth = |far: f64| {
                let x = ring.at[0] + far * angle.cos();
                let y = ring.at[1] + far * angle.sin();
                flow.routes.depth[(y / GRID.h) as usize * GRID.cols + (x / GRID.h) as usize]
            };
            let most = (-4..=4).map(|step| depth(MIDDLE + 500.0 * step as f64));
            let most = most.fold(0.0, f64::max);
            assert!(most > 8.0, "{most} m at {k}");
        }
        let middle = (ring.at[1] / GRID.h) as usize * GRID.cols + (ring.at[0] / GRID.h) as usize;
        assert!(!flow.routes.lake[middle]);
        // Too warm for old ice.
        let warm = made(&slope(200.0, 0.6), SHIELD, 30.0, 14.0, 0.8);
        assert!(warm.list.iter().all(|h| h.kind != RING_LAKE));
    }

    #[test]
    fn the_rim_of_the_crater_has_no_gap() {
        let z = slope(600.0, 0.6);
        let hollows = made(&z, VOLCANIC, 10.0, 22.0, 0.75);
        let crater = hollows.list.iter().find(|h| h.kind == CRATER).unwrap();
        let z = after(&z, &hollows);
        let middle =
            (crater.at[1] / GRID.h) as usize * GRID.cols + (crater.at[0] / GRID.h) as usize;
        // Filled to the brim, the crater would hold a lake as deep as its walls.
        let depth = crate::rivers::Routes::new(&GRID, &z).depth[middle];
        assert!((330.0..640.0).contains(&depth), "{depth}");
        let old = made(&slope(600.0, 0.6), SHIELD, 10.0, 22.0, 0.75);
        assert!(old.list.iter().all(|h| h.kind != CRATER));
    }

    #[test]
    fn channels_part_without_making_water() {
        let hollow = Hollow {
            kind: INLAND_DELTA,
            at: [50000.0, 50000.0],
            radius: 25000.0,
            area: 0.0,
            shape: Shape::Fan {
                level: 100.0,
                turn: 1.0,
            },
            bend: bends(3, INLAND_DELTA),
            streaks: streaks(3),
        };
        let all = channels(3, &hollow, 1.0, 30.0);
        let far = |at: &[f64; 2]| (at[0] - 50000.0).hypot(at[1] - 50000.0);
        for way in [3000.0, 9000.0, 16000.0] {
            // Channels that have not parted yet lie on the same places.
            let mut here: Vec<_> = all
                .iter()
                .filter(|v| (far(&v.0) - way).abs() < 35.0)
                .collect();
            here.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
            here.dedup_by(|a, b| a.0 == b.0);
            let sum: f64 = here.iter().map(|v| v.1).sum();
            assert!(sum > 2.0 && sum < 30.0, "{sum} m3/s at {way}");
        }
        let count = all
            .iter()
            .filter(|v| (far(&v.0) - 16000.0).abs() < 35.0)
            .count();
        assert!(count >= 4);
    }
}
