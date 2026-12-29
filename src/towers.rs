//! Towers of rock, six wonders that are steps of one story. Rain and rivers
//! open the cracks of a thick and level rock, and its walls move back.
//!
//! In sandstone, large tables stand first, then crowds of pillars. Limestone
//! dissolves into hills that touch, then into lone towers on a plain, and the
//! sea may drown that plain. Under milder skies, conglomerate wears into a few
//! huge drums, and waves cut a plateau into cliffs and stacks. Lengths
//! in metres.

use crate::fourier::blur;
use crate::grid::{Grid, each, ramp};
use crate::noise::Noise;

use crate::relief::Lens;
use crate::rock::{CHALK, CLIFF, CONGLOMERATE, DOLOMITE, LIMESTONE, SANDSTONE};
use crate::tables::{self, PILLAR_STYLE, Site, TEPUI_STYLE, Table};
use crate::wonders::{DROWNED_TOWERS, DRUMS, PILLARS, RIVER_TOWERS, SEA_STACKS, TEPUIS, Verdict};
use crate::world::YEAR;
use crate::zones;
use rayon::prelude::*;

pub struct Group {
    /// Rock of its hills.
    rock: u8,
    /// As in the layer `wonders`.
    pub kind: u8,
    pub at: [f64; 2],
    pub radius: f64,
    /// In square kilometres.
    pub area: f64,
}

impl Group {
    /// How the cliffs of sandstone go back. Limestone has none.
    fn style(&self) -> Option<u8> {
        match self.kind {
            TEPUIS => Some(TEPUI_STYLE),
            PILLARS => Some(PILLAR_STYLE),
            _ => None,
        }
    }
}

#[derive(Default)]
pub struct Towers {
    pub list: Vec<Group>,
    /// Where each group stands, or what no place could give it.
    pub verdicts: Vec<Verdict>,
    /// Group of each cell, from 1. 0 elsewhere.
    pub which: Vec<u8>,
    /// 1 inside a group, falling to 0 at its border.
    pub part: Vec<f64>,
    /// Smooth height of the ground, and share of land around.
    pub base: Vec<f64>,
    pub land: Vec<f64>,
    /// How far rain has dissolved the bare limestone, from 0 to 1.
    pub karst: Vec<f64>,
    /// Height of the common hills that it leaves.
    pub hills: Vec<f64>,
}

/// What decides the places.
pub struct Country<'a> {
    pub seed: u64,
    pub grid: &'a Grid,
    pub z: &'a [f64],
    pub sea: &'a [bool],
    /// Water of the rivers in a year.
    pub q: &'a [f64],
    /// Mean temperature at the ground, and rain in metres a year.
    pub temp: &'a [f64],
    pub rain: &'a [f64],
    pub rock: &'a [u8],
    pub sediment: &'a [f64],
    /// Lakes, sand seas, tablelands and other wonders.
    pub taken: &'a [bool],
}

/// Rain of the land, carried over the sea beside it.
pub fn coastal_rain(grid: &Grid, sea: &[bool], rain: &[f64]) -> Vec<f64> {
    let wide =
        |f: &(dyn Fn(usize) -> f64 + Sync)| blur(&each(sea.len(), f), grid.cols, 10000.0 / grid.h);
    let land = wide(&|c| if sea[c] { 0.0 } else { 1.0 });
    let fell = wide(&|c| if sea[c] { 0.0 } else { rain[c] });
    each(sea.len(), |c| {
        if sea[c] {
            fell[c].max(0.0) / land[c].max(0.02)
        } else {
            rain[c]
        }
    })
}

/// Radius of each kind of group, the hardest to place first.
pub(crate) const RADII: [(u8, f64); 6] = [
    (DROWNED_TOWERS, 19000.0),
    (RIVER_TOWERS, 17000.0),
    (TEPUIS, 29000.0),
    (PILLARS, 13000.0),
    (SEA_STACKS, 20000.0),
    (DRUMS, 11000.0),
];

/// What frays the border of a group.
pub(crate) fn edges(seed: u64) -> [Noise; 2] {
    [(231, 14000.0), (232, 5000.0)].map(|(key, w)| Noise::new(seed, key, w))
}

/// How far a place is inside a group, `far` of its radii from the middle: 0.6 is well inside.
pub(crate) fn edge(edges: &[Noise; 2], far: f64, x: f64, y: f64) -> f64 {
    1.0 - far + 0.4 * edges[0].at(x, y) + 0.2 * edges[1].at(x, y)
}

impl Towers {
    pub fn new(country: &Country) -> Self {
        /// Least score of a place. A wonder that fits nowhere is left out.
        const LEAST: f64 = 0.5;
        let Country {
            seed,
            grid,
            z,
            sea,
            q,
            temp,
            rain,
            rock,
            sediment,
            taken,
        } = *country;
        let n = grid.cells();
        let wide =
            |f: &(dyn Fn(usize) -> f64 + Sync)| blur(&each(n, f), grid.cols, 8000.0 / grid.h);
        let share = |f: &(dyn Fn(usize) -> bool + Sync)| wide(&|c| if f(c) { 1.0 } else { 0.0 });
        let base = wide(&|c| z[c].max(0.0));
        let rough = wide(&|c| (z[c].max(0.0) - base[c]).powi(2));
        let land = share(&|c| !sea[c]);
        let busy = share(&|c| taken[c]);
        let shallow = share(&|c| sea[c] && z[c] > -60.0);
        let river = share(&|c| !sea[c] && (15.0..700.0).contains(&(q[c] / YEAR)));
        let rain = coastal_rain(grid, sea, rain);
        let luck = grid.noise(seed, 230, 70000.0);
        // Rain dissolves the rock where the air leaves enough of it.
        let damp = each(n, |c| {
            rain[c] / zones::evaporation(rain[c], temp[c]).0.max(0.05)
        });
        // A wonder grows out of the country around it: its rock is there already, and
        // its tops are what is left of the higher land nearby.
        let kin = |rocks: [u8; 2]| {
            let some = share(&|c| !sea[c] && rocks.contains(&rock[c]));
            each(n, |c| some[c] / land[c].max(0.1))
        };
        let lime = kin([LIMESTONE, DOLOMITE]);
        let sand = kin([SANDSTONE, CLIFF]);
        let crest = highest(&base, grid.cols, (25000.0 / grid.h) as usize);
        let fits = |kind: u8, c: usize| -> [(&'static str, f64); 7] {
            let warm = |least: f64| ramp((temp[c] - least) / 4.0);
            let mild = |mid: f64, wide: f64| zones::bump(temp[c], mid, wide);
            let damp = ramp((damp[c] - 0.45) / 0.35);
            let wet = ramp((rain[c] - 1.3) / 0.5);
            let even = |most: f64| 1.0 / (1.0 + rough[c].max(0.0) / (most * most));
            let inland = ramp((land[c] - 0.85) / 0.12);
            let high = |low: f64, top: f64| {
                ramp((base[c] - 0.5 * low) / (0.5 * low))
                    * ramp((1.5 * top - base[c]) / (0.5 * top))
            };
            // Higher land in sight, as a share of the height of the wonder.
            let above = |height: f64| ramp((crest[c] - base[c]) / height / 0.7);
            let of = |v: &[f64], enough: f64| ramp(v[c] / enough);
            let room = ramp(1.0 - 4.0 * busy[c]);
            let (climate, rock, height, even, place, above) = match kind {
                TEPUIS => (
                    wet * warm(12.0),
                    of(&sand, 0.2),
                    high(200.0, 700.0),
                    even(160.0),
                    inland,
                    above(850.0),
                ),
                PILLARS => (
                    damp * mild(14.0, 5.0),
                    of(&sand, 0.25),
                    high(200.0, 900.0),
                    even(190.0),
                    inland,
                    above(360.0),
                ),
                DRUMS => (
                    damp * mild(13.0, 4.5),
                    of(&sand, 0.35),
                    high(60.0, 350.0),
                    even(110.0),
                    inland,
                    above(300.0),
                ),
                RIVER_TOWERS => {
                    let river = ramp(river[c] / 0.05);
                    (
                        damp * warm(15.0),
                        of(&lime, 0.25),
                        high(15.0, 150.0),
                        even(70.0),
                        inland * river,
                        above(200.0),
                    )
                }
                DROWNED_TOWERS => {
                    let bay = ramp(shallow[c] / 0.3) * ramp((land[c] - 0.15) / 0.2);
                    (
                        damp * warm(15.0),
                        of(&lime, 0.25),
                        1.0,
                        even(80.0),
                        bay,
                        above(150.0),
                    )
                }
                _ => {
                    let coast = zones::bump(land[c], 0.5, 0.15);
                    let both = lime[c].max(sand[c]);
                    // As far north as the sea stays open.
                    (
                        damp * mild(7.0, 3.5),
                        ramp(both / 0.5),
                        1.0,
                        even(110.0),
                        coast,
                        above(130.0),
                    )
                }
            };
            [
                ("climate", climate),
                ("rock", rock),
                ("height", height),
                ("even ground", even),
                ("place", place),
                ("higher land nearby", above),
                ("room", room),
            ]
        };
        let score = |kind: u8, c: usize| fits(kind, c).iter().map(|v| v.1).product::<f64>();
        let mut list: Vec<Group> = Vec::new();
        let mut verdicts = Vec::new();
        // The hardest to place come first.
        for (kind, radius) in RADII {
            let far = |c: &usize| {
                let (x, y) = grid.place(*c);
                list.iter()
                    .all(|g| (g.at[0] - x).hypot(g.at[1] - y) > g.radius + radius + 25000.0)
            };
            // Among good places, luck decides. It never prefers one that does not fit.
            let best = grid
                .core()
                .filter(far)
                .map(|c| (score(kind, c), c))
                .max_by(|a, b| {
                    let luck = |v: &(f64, usize)| v.0 * (1.0 + 0.3 * luck[v.1]);
                    let fit = |v: &(f64, usize)| v.0 > LEAST;
                    fit(a).cmp(&fit(b)).then(luck(a).total_cmp(&luck(b)))
                });
            let Some((score, c)) = best else { continue };
            let (x, y) = grid.place(c);
            let fit = score > LEAST;
            verdicts.push(Verdict {
                kind,
                at: fit.then_some([x, y]),
                fits: fits(kind, c).to_vec(),
            });
            if fit {
                list.push(Group {
                    kind,
                    at: [x, y],
                    radius,
                    area: 0.0,
                    rock: match kind {
                        DRUMS => CONGLOMERATE,
                        SEA_STACKS if lime[c] > sand[c] => CHALK,
                        SEA_STACKS => CLIFF,
                        _ => LIMESTONE,
                    },
                });
            }
        }
        let edges = edges(seed);
        let near = each(n, |c| {
            let (x, y) = grid.place(c);
            for (k, group) in list.iter().enumerate() {
                let far = (group.at[0] - x).hypot(group.at[1] - y) / group.radius;
                if far > 1.7 || taken[c] {
                    continue;
                }
                let edge = edge(&edges, far, x, y);
                let ground = match group.kind {
                    DROWNED_TOWERS | SEA_STACKS => ramp((z[c] + 90.0) / 30.0),
                    _ => ramp(z[c] / 4.0),
                };
                // The rock thins out slowly towards the border.
                let part = ramp(edge / 0.6) * ground;
                if part > 0.0 {
                    return (k as u8 + 1, part);
                }
            }
            (0, 0.0)
        });
        for (k, group) in list.iter_mut().enumerate() {
            let cells = near.iter().filter(|v| v.0 as usize == k + 1).count();
            group.area = cells as f64 * grid.h * grid.h / 1e6;
        }
        let bare = each(n, |c| {
            let lime = [LIMESTONE, DOLOMITE].contains(&rock[c]);
            if lime && sediment[c] < 10.0 { 1.0 } else { 0.0 }
        });
        let bare = blur(&bare, grid.cols, 1500.0 / grid.h);
        // Low hills lead to the towers of limestone.
        let halo = |c: usize| {
            let (x, y) = grid.place(c);
            let near = |g: &Group| {
                let far = (g.at[0] - x).hypot(g.at[1] - y) / g.radius;
                0.8 * ramp((1.9 - far + 0.4 * edges[0].at(x, y)) / 0.7)
            };
            let lime = list
                .iter()
                .filter(|g| g.rock == LIMESTONE && g.style().is_none());
            lime.map(near).fold(0.0, f64::max) * ramp(z[c] / 10.0)
        };
        let karst = each(n, |c| {
            if sea[c] || taken[c] || near[c].0 > 0 {
                return 0.0;
            }
            let open = ramp((bare[c] - 0.15) / 0.5).max(halo(c));
            open * ramp((rain[c] - 0.5) / 0.5) * ramp(temp[c] / 5.0)
        });
        // Warm rain leaves high cones. Elsewhere the ground is only bumpy.
        let hills = each(n, |c| {
            let warm = ramp((temp[c] - 11.0) / 8.0) * ramp((rain[c] - 0.8) / 0.6);
            karst[c] * (25.0 + 95.0 * warm)
        });
        Towers {
            karst,
            hills,
            verdicts,
            land: blur(
                &each(n, |c| if sea[c] { 0.0 } else { 1.0 }),
                grid.cols,
                3500.0 / grid.h,
            ),
            list,
            which: near.iter().map(|v| v.0).collect(),
            part: near.iter().map(|v| v.1).collect(),
            base,
        }
    }

    fn group(&self, c: usize) -> Option<&Group> {
        self.list.get((self.which[c] as usize).checked_sub(1)?)
    }

    fn top(&self, c: usize, style: u8) -> f64 {
        self.base[c] + tables::above(style)
    }

    /// Rock of the towers at a place `at` of the simulation, `z` metres above the
    /// sea. None under them.
    pub(crate) fn rock(&self, from: &Grid, k: usize, at: (f64, f64), z: f64) -> Option<u8> {
        let group = self.group(k)?;
        let [part, base] = from.between(|k| [self.part[k], self.base[k]], at);
        if part < 0.05 {
            return None;
        }
        match group.style() {
            None => Some(group.rock),
            Some(style) => {
                let depth = base + tables::above(style) - z;
                (depth < tables::above(style)).then(|| tables::rock(style, depth))
            }
        }
    }

    /// New height of the fine ground, where the towers change it.
    pub(crate) fn raise(
        &self,
        seed: u64,
        from: &Grid,
        lens: &Lens,
        grid: &Grid,
        z: &[f64],
        area: &[f32],
    ) -> Vec<(u32, f64)> {
        let part = |k: usize, c: usize| {
            let at = lens.at(c);
            if self.which[lens.cell(at)] as usize != k + 1 {
                return 0.0;
            }
            from.between(|k| [self.part[k]], at)[0]
        };
        let mut all = Vec::new();
        for (k, group) in self.list.iter().enumerate() {
            if let Some(style) = group.style() {
                let site = Site {
                    seed,
                    grid,
                    top: &|c| from.between(|k| [self.top(k, style)], lens.at(c))[0],
                    part: &|c| if z[c] > 0.0 { part(k, c) } else { 0.0 },
                    z,
                    area,
                };
                let mut carved = site.carve(&Table {
                    at: group.at,
                    radius: group.radius,
                    style,
                });
                if group.kind == PILLARS {
                    // Crowds of pillars stand where the plateau is gone.
                    let hills = Hills::new(seed ^ PILLARS as u64, &PILLAR);
                    let update = |(c, height): &mut (u32, f64)| {
                        let c = *c as usize;
                        let part = part(k, c);
                        let room = part.min(1.0) * banks(grid, area, c, 12e6);
                        if room > 0.0 && z[c] > 0.0 {
                            let more =
                                room * PILLAR.high * hills.mean(grid.h, grid.place(c), 0.4, part);
                            *height = height.max(z[c] + more);
                        }
                    };
                    carved.par_iter_mut().for_each(update);
                }
                all.extend(carved);
                continue;
            }
            if group.kind == SEA_STACKS {
                let land = |c: usize| from.between(|k| [self.land[k]], lens.at(c))[0];
                all.extend(cliffs(seed, grid, z, area, &|c| part(k, c), &land));
                continue;
            }
            let look = if group.kind == DRUMS { &DRUM } else { &TOWER };
            let hills = Hills::new(seed ^ group.kind as u64, look);
            let drowned = group.kind == DROWNED_TOWERS;
            let raised = each(grid.cells(), |c| {
                let part = part(k, c);
                if part == 0.0 {
                    return None;
                }
                let banks = banks(grid, area, c, 40e6);
                // The oldest towers stand alone, far out in the bay.
                let ashore = if drowned {
                    ramp((z[c] + 20.0) / 40.0)
                } else {
                    0.3
                };
                let more = banks * look.high * hills.mean(grid.h, grid.place(c), ashore, part);
                let next = if z[c] < 0.0 {
                    // They stand on their own foot, not on the floor of the sea.
                    z[c].max(z[c].max(-15.0) + more)
                } else {
                    z[c] + more
                };
                (more > 1.0).then_some((c as u32, next))
            });
            all.extend(raised.into_iter().flatten());
        }
        let hills = Hills::new(seed, &TOWER);
        let raised = each(grid.cells(), |c| {
            let at = lens.at(c);
            if self.hills[lens.cell(at)] == 0.0 || z[c] <= 0.0 {
                return None;
            }
            let high = from.between(|k| [self.hills[k]], at)[0] * banks(grid, area, c, 40e6);
            let (x, y) = grid.place(c);
            let more = high * hills.mean(grid.h, (x, y), 0.9, 1.0);
            (more > 1.0).then_some((c as u32, z[c] + more))
        });
        all.extend(raised.into_iter().flatten());
        all
    }
}

/// Highest value within `wide` cells, in a square.
pub fn highest(v: &[f64], cols: usize, wide: usize) -> Vec<f64> {
    let rows = v.len() / cols;
    let row = each(v.len(), |c| {
        let (i, j) = (c / cols, c % cols);
        let span = j.saturating_sub(wide)..(j + wide + 1).min(cols);
        span.map(|j| v[i * cols + j]).fold(f64::MIN, f64::max)
    });
    each(v.len(), |c| {
        let (i, j) = (c / cols, c % cols);
        let span = i.saturating_sub(wide)..(i + wide + 1).min(rows);
        span.map(|i| row[i * cols + j]).fold(f64::MIN, f64::max)
    })
}

/// Room beside the rivers that drain `river` square metres, from 0 to 1. They
/// keep a plain between the towers.
fn banks(grid: &Grid, area: &[f32], c: usize, river: f32) -> f64 {
    const PLAIN: f64 = 450.0;
    let wide = (PLAIN / grid.h).ceil() as isize;
    let near = (-wide..=wide)
        .flat_map(|y| (-wide..=wide).map(move |x| (y, x)))
        .filter(|&side| {
            grid.near(c / grid.cols, c % grid.cols, side)
                .is_some_and(|k| area[k] > river)
        })
        .map(|(y, x)| grid.h * (y as f64).hypot(x as f64))
        .fold(PLAIN + grid.h, f64::min);
    ramp(near / (PLAIN + grid.h))
}

/// A plateau that the waves cut back: a wall along the shore, and stacks
/// in front of it.
fn cliffs(
    seed: u64,
    grid: &Grid,
    z: &[f64],
    area: &[f32],
    part: &(dyn Fn(usize) -> f64 + Sync),
    land: &(dyn Fn(usize) -> f64 + Sync),
) -> Vec<(u32, f64)> {
    /// Height of the wall, and way out to the last stacks.
    const HIGH: f64 = 150.0;
    const FAR: f64 = 2200.0;
    let capes = Noise::new(seed, 237, 2600.0);
    let long = Noise::new(seed, 238, 9000.0);
    let stacks = Hills::new(seed ^ SEA_STACKS as u64, &STACK);
    let wide = (FAR / grid.h) as isize;
    let new = each(grid.cells(), |c| {
        let part = part(c);
        if part == 0.0 {
            return None;
        }
        let (x, y) = grid.place(c);
        let high = HIGH * (1.0 + 0.45 * long.at(x, y));
        if z[c] > 0.0 {
            // The plateau leans inland.
            let top = high * (1.0 - ramp((land(c) - 0.68) / 0.3));
            let more = part * banks(grid, area, c, 12e6) * (top - 0.6 * z[c]).max(0.0);
            return (more > 1.0).then_some((c as u32, z[c] + more));
        }
        let shore = (-wide..=wide)
            .flat_map(|y| (-wide..=wide).map(move |x| (y, x)))
            .filter(|&side| {
                grid.near(c / grid.cols, c % grid.cols, side)
                    .is_some_and(|k| z[k] > 0.0)
            })
            .map(|(y, x)| grid.h * (y as f64).hypot(x as f64))
            .fold(f64::INFINITY, f64::min);
        // Capes stand where the waves have not cut yet.
        let cape = 1500.0 * capes.at(x, y) * part;
        let next = if shore < cape {
            0.9 * high
        } else if shore < FAR {
            let less = 1.0 - 0.4 * shore / FAR;
            less * high * (STACK.high / HIGH) * stacks.mean(grid.h, (x, y), 0.0, part) - 6.0
        } else {
            return None;
        };
        (next > z[c].max(-5.0)).then_some((c as u32, next))
    });
    new.into_iter().flatten().collect()
}

/// Shape of a kind of hills.
pub(crate) struct Look {
    /// Height of the highest.
    pub(crate) high: f64,
    /// Space between two hills.
    apart: f64,
    /// Radius of the smallest and of the largest.
    wide: (f64, f64),
    /// Share of the radius that the wall takes, and how far the top falls towards it.
    wall: f64,
    round: f64,
    /// Share of them that still stands where they are rare, and how much they
    /// gather.
    left: f64,
    gather: f64,
}

pub(crate) const TOWER: Look = Look {
    high: 370.0,
    apart: 880.0,
    wide: (170.0, 360.0),
    wall: 0.4,
    round: 0.6,
    left: 0.45,
    gather: 1.3,
};

/// Huge and smooth, in a few tight families.
pub(crate) const DRUM: Look = Look {
    high: 420.0,
    apart: 1050.0,
    wide: (270.0, 520.0),
    wall: 0.3,
    round: 0.35,
    left: 0.12,
    gather: 2.6,
};

/// Thin and tall, in crowds.
pub(crate) const PILLAR: Look = Look {
    high: 430.0,
    apart: 520.0,
    wide: (120.0, 230.0),
    wall: 0.2,
    round: 0.15,
    left: 0.35,
    gather: 1.6,
};

/// Thin, and alone in the sea.
pub(crate) const STACK: Look = Look {
    high: 190.0,
    apart: 650.0,
    wide: (85.0, 170.0),
    wall: 0.2,
    round: 0.12,
    left: 0.4,
    gather: 0.6,
};

/// The smaller ones among those, that only the finest cells can hold.
pub(crate) const SMALL_TOWER: Look = Look {
    high: 210.0,
    apart: 430.0,
    wide: (75.0, 150.0),
    ..TOWER
};
pub(crate) const SMALL_DRUM: Look = Look {
    high: 260.0,
    apart: 560.0,
    wide: (90.0, 200.0),
    left: 0.1,
    ..DRUM
};
pub(crate) const SMALL_PILLAR: Look = Look {
    high: 330.0,
    apart: 270.0,
    wide: (45.0, 105.0),
    wall: 0.35,
    left: 0.15,
    gather: 2.4,
    ..PILLAR
};
pub(crate) const SMALL_STACK: Look = Look {
    high: 95.0,
    apart: 330.0,
    wide: (45.0, 85.0),
    wall: 0.3,
    left: 0.25,
    ..STACK
};

/// Hills of limestone, from clusters that touch to towers that stand alone.
pub(crate) struct Hills {
    look: &'static Look,
    seed: u64,
    crowd: Noise,
    tall: Noise,
    rim: Noise,
}

impl Hills {
    pub(crate) fn new(seed: u64, look: &'static Look) -> Self {
        Hills {
            look,
            seed,
            crowd: Noise::new(seed, 233, 6500.0),
            tall: Noise::new(seed, 234, 4200.0),
            rim: Noise::new(seed, 235, look.apart.min(880.0) * 0.375),
        }
    }

    /// Four numbers from 0 to 1 for one hill.
    fn draw(&self, i: i64, j: i64) -> [f64; 4] {
        let mut state = self.seed ^ (i as u64) << 32 ^ (j as u64 & 0xffff_ffff);
        std::array::from_fn(|_| {
            // The generator splitmix64.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut v = state;
            v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((v ^ (v >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        })
    }

    /// Mean height over a cell of side `h`.
    pub(crate) fn mean(&self, h: f64, (x, y): (f64, f64), young: f64, part: f64) -> f64 {
        let times = (h / 50.0).round() as usize;
        let step = |k: usize| h * ((k as f64 + 0.5) / times as f64 - 0.5);
        let sum: f64 = (0..times * times)
            .map(|k| self.at(x + step(k % times), y + step(k / times), young, part))
            .sum();
        sum / (times * times) as f64
    }

    /// Height from 0 to about 1. `young` hills still touch. Towards the border of a
    /// group, where `part` falls to 0, they are fewer and lower.
    pub(crate) fn at(&self, x: f64, y: f64, young: f64, part: f64) -> f64 {
        let Look {
            apart,
            wide,
            wall,
            round,
            left,
            gather,
            ..
        } = *self.look;

        let crowd = ramp(0.15 + 0.75 * young + gather * self.crowd.at(x, y));
        let tall = (1.0 + 0.7 * self.tall.at(x, y)).clamp(0.55, 1.3);
        let rim = 1.0 + 0.32 * self.rim.at(x, y);
        let (i, j) = ((y / apart).floor() as i64, (x / apart).floor() as i64);
        let (mut top, mut foot) = (0f64, 0f64);
        for (i, j) in (i - 1..=i + 1).flat_map(|i| (j - 1..=j + 1).map(move |j| (i, j))) {
            let [east, north, size, high] = self.draw(i, j);
            // Many towers of the old plain are gone.
            let stay = (left + (1.0 - left) * crowd) * part.sqrt() - (size * 7.0).fract();
            if stay <= 0.0 {
                continue;
            }
            let far = (x - (j as f64 + 0.15 + 0.7 * east) * apart)
                .hypot(y - (i as f64 + 0.15 + 0.7 * north) * apart);
            let wide = (wide.0 + (wide.1 - wide.0) * size) * ramp(0.5 + stay / 0.2);
            let t = far * rim / wide;
            // Round on top, with walls that fall straight to the plain.
            let shape = ramp((1.12 - t) / wall) * (1.0 - round * t.min(1.0).powi(2));
            top = top.max((0.38 + 0.62 * high) * shape);
            foot = foot.max(ramp((2.3 - t) / 1.6));
        }
        // Saddles join the hills of a cluster.
        (0.45 + 0.55 * part) * tall * top.max(0.3 * crowd * part * foot + 0.75 * crowd * top)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rock;

    #[test]
    fn young_hills_crowd_and_the_border_thins_out() {
        for look in [&TOWER, &DRUM, &PILLAR, &STACK] {
            let hills = Hills::new(5, look);
            let share = |young: f64, part: f64| {
                let at = |k: usize| (40.0 * (k % 400) as f64, 40.0 * (k / 400) as f64);
                let high = |k: &usize| {
                    let (x, y) = at(*k);
                    hills.at(x, y, young, part) > 0.25
                };
                (0..160_000).filter(high).count() as f64 / 160_000.0
            };
            let (old, young) = (share(0.0, 1.0), share(1.0, 1.0));
            assert!(old > 0.01 && young > 1.3 * old, "{old} {young}");
            assert!(share(1.0, 0.2) < 0.6 * young);
            assert_eq!(share(1.0, 0.0), 0.0);
        }
    }

    /// Groups on a warm and rainy plain of one rock, at the foot of high land, with
    /// a river.
    fn country(kind: u8) -> Towers {
        let grid = Grid {
            rows: 160,
            cols: 160,
            h: 1000.0,
            pad: 0,
        };
        let n = grid.cells();
        let z = grid.each(|_, j| {
            if j < 110 {
                60.0
            } else {
                60.0 + 12.0 * (j - 110) as f64
            }
        });
        let q = grid.each(|_, j| if j == 97 { 100.0 * YEAR } else { 0.0 });
        Towers::new(&Country {
            seed: 3,
            grid: &grid,
            z: &z,
            sea: &vec![false; n],
            q: &q,
            temp: &vec![24.0; n],
            rain: &vec![1.6; n],
            rock: &vec![kind; n],
            sediment: &vec![0.0; n],
            taken: &vec![false; n],
        })
    }

    #[test]
    fn a_wonder_needs_its_own_rock() {
        let limestone = country(LIMESTONE);
        assert!(limestone.list.iter().any(|g| g.kind == RIVER_TOWERS));
        let granite = country(rock::GRANITE);
        assert!(granite.list.is_empty());
        for towers in [limestone, granite] {
            let placed = towers.verdicts.iter().filter(|v| v.at.is_some());
            assert_eq!(placed.count(), towers.list.len());
            assert_eq!(towers.verdicts.len(), 6);
        }
    }

    #[test]
    fn waves_leave_a_wall_and_stacks() {
        let grid = Grid {
            rows: 120,
            cols: 120,
            h: 250.0,
            pad: 0,
        };
        let z = grid.each(|_, j| if j < 60 { 20.0 } else { -20.0 });
        let area = vec![0.0; grid.cells()];
        let land = |c: usize| (0.5 + (60.0 - (c % 120) as f64) / 40.0).clamp(0.0, 1.0);
        let new = cliffs(4, &grid, &z, &area, &|_| 1.0, &land);
        let mut after = z.clone();
        for (c, height) in new {
            after[c as usize] = height;
        }
        let mean = |j: usize| (0..120).map(|i| after[120 * i + j]).sum::<f64>() / 120.0;
        assert!(
            mean(59) > 90.0 && mean(20) < 30.0,
            "{} {}",
            mean(59),
            mean(20)
        );
        let stacks = (0..grid.cells()).filter(|c| c % 120 > 61 && after[*c] > 20.0);
        assert!(stacks.count() > 20);
        assert!((0..120).all(|i| after[120 * i + 75] == -20.0));
    }
}
