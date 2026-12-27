//! Three wonders that are hollows of the ground: the crater of a giant volcano, the
//! ring lake of an old meteor, and a river that spreads and dies in a dry trough.
//!
//! They are made when the epochs are over, before the last waters run. The rain then
//! fills them on both maps, as it fills any other hollow. Metres.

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

/// Radius of the crater at its rim, way down from the rim to the floor, and way over
/// which the cone falls outside.
const RIM: f64 = 10500.0;
const WALL: f64 = 1900.0;
const CONE: f64 = 13000.0;
/// Height of the rim over the country, and depth of the floor under the rim.
const TALL: f64 = 340.0;
const DEPTH: f64 = 610.0;

/// Outer and inner edge of the ring lake, and its depth.
const OUTER: f64 = 14000.0;
const INNER: f64 = 9200.0;
const RING: f64 = 150.0;

/// Half the angle at which the river spreads, and way over which the ground around
/// the trough goes back to its own height.
const SPREAD: f64 = 0.84;
const BANKS: f64 = 8000.0;

#[derive(Clone)]
enum Shape {
    /// `floor` is its height, `lake` the place of the deepest part.
    Crater { floor: f64, lake: [f64; 2] },
    /// `level` is the height of the lowest way out.
    Ring { level: f64, peak: [f64; 2] },
    /// `turn` is where the river flows, from the east to the north.
    Fan { level: f64, turn: f64 },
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

    /// Way from the middle of the ring lake, bent as its shores are.
    fn way(&self, x: f64, y: f64) -> f64 {
        let far = (x - self.at[0]).hypot(y - self.at[1]);
        far * (1.0 + 0.07 * self.bend[0].at(x, y) + 0.035 * self.bend[1].at(x, y))
    }

    /// `z` is the height of a place before, `base` that of the country around it.
    fn make(&self, x: f64, y: f64, z: f64, base: f64) -> Option<Made> {
        let far = (x - self.at[0]).hypot(y - self.at[1]);
        let [wide, small, high] = [0, 1, 2].map(|k| self.bend[k].at(x, y));
        match self.shape {
            Shape::Crater { floor, lake } => {
                if far > 1.4 * (RIM + CONE) {
                    return None;
                }
                let far = far * (1.0 + 0.11 * wide + 0.045 * small);
                let top = 0.5 * (base + floor + DEPTH - TALL) + TALL * (1.0 + 0.3 * high);
                if far > RIM {
                    let near = (1.0 - (far - RIM) / CONE).max(0.0).powf(1.9);
                    // The lava has buried the small relief close to the rim.
                    let height = z + near * (top - z).max(0.0);
                    return (near > 0.0).then_some(Made {
                        height,
                        part: near,
                        soil: None,
                    });
                }
                let way = (x - lake[0]).hypot(y - lake[1]);
                // The floor falls gently to a small lake.
                let bowl = 7.0 * ramp((2500.0 - way) / 1500.0);
                let ground = floor + 38.0 * ramp(way / (1.5 * RIM)) + 3.0 * small - bowl;
                let down = ((RIM - far) / WALL).min(1.0);
                // Steepest under the rim, with rubble at the foot.
                let down = 1.0 - (1.0 - down).powf(1.8);
                Some(Made {
                    height: top + down * (ground - top),
                    part: 1.0,
                    soil: Some(14.0 * ramp((down - 0.9) / 0.1)),
                })
            }
            Shape::Ring { level, peak } => {
                if far > 1.5 * OUTER {
                    return None;
                }
                let far = self.way(x, y);
                if far > OUTER {
                    // The ice has worn the banks back.
                    let most = level + 6.0 + 0.16 * (far - OUTER);
                    return (z > most).then_some(Made {
                        height: most + 0.35 * (z - most) * ramp((far - OUTER) / 4000.0),
                        part: 0.0,
                        soil: None,
                    });
                }
                if far > INNER {
                    let across = (far - INNER) / (OUTER - INNER);
                    let deep = (4.0 * across * (1.0 - across)).powf(0.7);
                    return Some(Made {
                        height: level + 4.0 - (RING + 35.0 * high) * deep,
                        part: 1.0,
                        soil: Some(6.0),
                    });
                }
                // The ground sprang back in the middle, higher on one side.
                let way = (x - peak[0]).hypot(y - peak[1]) / 3600.0;
                let shore = ramp((INNER - far) / 2600.0);
                let hill = 50.0 + 0.5 * (z - base) + 55.0 * wide + 25.0 * small;
                let hill = hill.max(18.0) + 270.0 * (-way * way).exp();
                Some(Made {
                    height: level + 4.0 + shore * hill,
                    part: 1.0,
                    soil: Some(2.0),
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
        let Shape::Crater { floor, .. } = self.shape else {
            return None;
        };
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
            ("even ground", self.even(c, 170.0)),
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
        let bend = bends(seed, INLAND_DELTA);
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
            hollow.shape = Shape::Fan { level, turn };
            hollow.area = count * grid.h * grid.h / 1e6;
            let fits = vec![
                ("river", ramp((wish / SHORT - 0.55) / 0.45)),
                (
                    "dry air",
                    ramp((0.47 - wet) / 0.2) * ramp((wet - 0.06) / 0.08),
                ),
                ("warmth", ramp((temp[c] - 13.0) / 5.0)),
                ("flat ground", 1.0 / (1.0 + (off / 65.0).powi(2))),
                ("inland", ramp((self.land[c] - 0.7) / 0.2)),
                ("height", ramp((middle - 5.0) / 12.0)),
                ("room", ramp(1.0 - 6.0 * bad)),
            ];
            Some((fits, hollow))
        };
        grid.core()
            .filter(|&c| !routes.sea[c] && !routes.lake[c] && free(c))
            .filter(|&c| flow.q[c] > 9.0 * YEAR && self.wet(c) < 0.8 && temp[c] > 10.0)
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
            let (radius, shape) = if kind == CRATER {
                let ring = fields.around(at, RIM).map(|v| fields.base[v.0]);
                let (sum, count) = ring.fold((0.0, 0.0), |s, v| (s.0 + v, s.1 + 1.0));
                let floor = sum / f64::max(count, 1.0) + TALL - DEPTH;
                let lake = aside(0.4 * RIM);
                (RIM, Shape::Crater { floor, lake })
            } else {
                // Every way out stands higher than the lake, but the lowest.
                let banks = fields.around(at, 1.2 * OUTER);
                let level = banks
                    .filter(|v| v.1 > OUTER)
                    .map(|v| z[v.0] + scene.flow.routes.depth[v.0])
                    .fold(f64::INFINITY, f64::min);
                let peak = aside(0.28 * INNER);
                (OUTER, Shape::Ring { level, peak })
            };
            Hollow {
                kind,
                at,
                radius,
                area: PI * radius * radius / 1e6,
                shape,
                bend: bends(seed, kind),
            }
        };
        let ring = |c: usize| {
            let mut fits = fields.ring(c);
            // Costly, so only where the rest is right.
            let water = if score(&fits) > 0.05 {
                ramp((fields.fed(c, OUTER, INNER, true) - 0.9) / 0.8)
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
            let small = ramp((share - 0.01) / 0.03) * ramp((0.24 - share) / 0.1);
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
            out.at(x, y, z[c], out.base[c]).unwrap_or(Made {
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

    fn at(&self, x: f64, y: f64, z: f64, base: f64) -> Option<Made> {
        self.list.iter().find_map(|h| h.make(x, y, z, base))
    }

    /// Height of a place of the fine relief, from `z` without the wonders. `at` is
    /// the place in cells of the simulation.
    pub fn fine(&self, from: &Grid, at: (f64, f64), z: f64) -> f64 {
        let [x, y] = [at.0, at.1].map(|v| (v - from.pad as f64) * from.h);
        let near = |h: &Hollow| (h.at[0] - x).hypot(h.at[1] - y) < 2.0 * h.radius + 2.0 * CONE;
        if !self.list.iter().any(near) {
            return z;
        }
        let [base] = from.between(|k| [self.base[k]], at);
        self.at(x, y, z, base).map_or(z, |m| m.height)
    }

    /// Whether a cell of the simulation belongs to one of the wonders.
    pub fn holds(&self, c: usize) -> bool {
        self.part.get(c).is_some_and(|v| *v > 0.0)
    }

    /// Whether a place in metres lies on the floor of the giant crater, where ash
    /// feeds the grass. A crust of `salt` only holds close to the lake.
    pub fn grassy(&self, x: f64, y: f64, salt: bool) -> bool {
        self.list.iter().any(|h| {
            let Shape::Crater { lake, .. } = h.shape else {
                return false;
            };
            let crust = (lake[0] - x).hypot(lake[1] - y) < 3100.0 + 500.0 * h.bend[1].at(x, y);
            (h.at[0] - x).hypot(h.at[1] - y) < 0.95 * RIM && !(salt && crust)
        })
    }

    /// Whether a place in metres belongs to the ring lake or to its banks, which no
    /// glacier has cut since.
    pub fn banks(&self, (x, y): (f64, f64)) -> bool {
        let near = |h: &Hollow| (h.at[0] - x).hypot(h.at[1] - y) < 1.35 * OUTER;
        self.list.iter().any(|h| h.kind == RING_LAKE && near(h))
    }

    /// The hard sill that holds the ring lake: cells of the fine relief lower than
    /// its surface, on the banks. The rivers would cut it and empty the lake.
    pub(crate) fn sill(
        &self,
        grid: &Grid,
        place: impl Fn(usize) -> [f64; 2] + Sync,
        z: &[f64],
    ) -> Vec<(u32, f64)> {
        let mut out = Vec::new();
        for hollow in &self.list {
            let Shape::Ring { level, .. } = hollow.shape else {
                continue;
            };
            let low = (0..z.len()).filter(|&c| {
                let (x, y) = grid.place(c);
                let near = (x - hollow.at[0]).hypot(y - hollow.at[1]) < 1.4 * OUTER;
                near && z[c] < level && {
                    let [x, y] = place(c);
                    (OUTER..OUTER + 1100.0).contains(&hollow.way(x, y))
                }
            });
            out.extend(low.map(|c| (c as u32, level)));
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
            loss: &vec![if temp > 15.0 { 1.3 } else { 0.1 }; n],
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
            let far = 0.5 * (INNER + OUTER);
            let (x, y) = (
                ring.at[0] + far * angle.cos(),
                ring.at[1] + far * angle.sin(),
            );
            let c = (y / GRID.h) as usize * GRID.cols + (x / GRID.h) as usize;
            assert!(flow.routes.depth[c] > 20.0, "dry at {k}");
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
