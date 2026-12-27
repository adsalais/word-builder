//! Cold coasts: highlands beside the sea, the troughs that old glaciers dug
//! through them, and the glaciers that remain. Metres.

use crate::continent::Continent;
use crate::fourier::blur;
use crate::grid::{Grid, each, ramp};
use crate::ice::balance;
use crate::random::Random;
use crate::rivers::Flow;

/// Highland coasts in one world, at most.
const MOST: usize = 4;
/// Uplift of a highland per epoch. Fjords need high walls.
pub const RISE: f64 = 22.0;
/// Smallest valley that held a glacier able to dig, in m2 drained.
const VALLEY: f64 = 45e6;

/// A straight piece of a trough or of a glacier.
#[derive(Clone, Copy)]
pub struct Piece {
    /// Cell of the simulation where it starts.
    pub cell: usize,
    pub from: Point,
    pub to: Point,
}

#[derive(Clone, Copy)]
pub struct Point {
    pub x: f64,
    pub y: f64,
    /// Height of the floor.
    pub floor: f64,
    /// Half the width.
    pub half: f64,
    /// Thickness of the ice in the middle.
    pub ice: f64,
}

impl Piece {
    fn at(&self, t: f64) -> Point {
        let (a, b) = (&self.from, &self.to);
        let mix = |a: f64, b: f64| a + (b - a) * t;
        Point {
            x: mix(a.x, b.x),
            y: mix(a.y, b.y),
            floor: mix(a.floor, b.floor),
            half: mix(a.half, b.half),
            ice: mix(a.ice, b.ice),
        }
    }

    /// Visit the cells up to `reach` from this piece, with the nearest point of
    /// its axis and the way to it. `place` tells where a cell lies, at most
    /// `shift` from its place on the grid.
    fn visit(
        &self,
        grid: &Grid,
        reach: f64,
        shift: f64,
        place: &dyn Fn(usize) -> (f64, f64),
        mut f: impl FnMut(usize, Point, f64),
    ) {
        let (a, b) = (&self.from, &self.to);
        let span = |a: f64, b: f64, n: usize| {
            let index = |v: f64| (v / grid.h + grid.pad as f64).clamp(0.0, n as f64 - 1.0) as usize;
            index(a.min(b) - reach - shift)..=index(a.max(b) + reach + shift)
        };
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let long = (dx * dx + dy * dy).max(1e-9);
        for i in span(a.y, b.y, grid.rows) {
            for j in span(a.x, b.x, grid.cols) {
                let c = i * grid.cols + j;
                let (x, y) = place(c);
                let t = (((x - a.x) * dx + (y - a.y) * dy) / long).clamp(0.0, 1.0);
                let p = self.at(t);
                let far = (p.x - x).hypot(p.y - y);
                if far < reach {
                    f(c, p, far);
                }
            }
        }
    }
}

/// The highlands of a world.
pub struct Fjords {
    /// Centre, in metres from the south-west corner, and radius.
    pub list: Vec<[f64; 3]>,
    /// 1 where the ground rises most, 0 away from the highlands.
    pub swell: Vec<f64>,
}

impl Fjords {
    pub fn new(seed: u64, grid: &Grid, continent: &Continent, lat: &[f64]) -> Self {
        let n = grid.cells();
        let height = &continent.height;
        let land = each(n, |c| if height[c] > 0.0 { 1.0 } else { 0.0 });
        let near = blur(&land, grid.cols, 5000.0 / grid.h);
        let wide = blur(&land, grid.cols, 28000.0 / grid.h);
        let high = blur(
            &each(n, |c| height[c].max(0.0)),
            grid.cols,
            20000.0 / grid.h,
        );
        let luck = grid.noise(seed, 210, 50000.0);
        let mut random = Random::new(&[seed, 211]);
        let mut list: Vec<[f64; 3]> = Vec::new();
        while list.len() < MOST {
            // The first lies far enough north to keep its glaciers.
            let (south, north) = if list.is_empty() {
                (64.0, 68.0)
            } else {
                (57.0, 67.0)
            };
            let radius = random.uniform(48000.0, 80000.0);
            // Land and sea in equal parts, and high ground close by.
            let score = |c: usize| {
                let shore = (1.0 - (wide[c] - 0.6).abs() / 0.3).max(0.0);
                let cold = ramp((lat[c] - south) / 2.0) * ramp((north + 2.0 - lat[c]) / 2.0);
                shore * cold * (0.4 + ramp(high[c] / 500.0)) * (1.0 + 0.4 * luck[c])
            };
            let free = |c: &usize| {
                let (x, y) = grid.place(*c);
                land[*c] > 0.0
                    && list
                        .iter()
                        .all(|t| (t[0] - x).hypot(t[1] - y) > 0.8 * (t[2] + radius))
            };
            let best = grid
                .core()
                .filter(free)
                .map(|c| (score(c), c))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, c)) = best.filter(|b| b.0 > 0.1) else {
                break;
            };
            let (x, y) = grid.place(c);
            list.push([x, y, radius]);
        }
        let edge = grid.noise(seed, 212, 24000.0);
        let swell = each(n, |c| {
            let (x, y) = grid.place(c);
            let inside = list
                .iter()
                .map(|t| 1.0 - (t[0] - x).hypot(t[1] - y) / t[2])
                .fold(f64::NEG_INFINITY, f64::max);
            // The highland falls to the sea over a few kilometres.
            let shore = ramp((near[c] - 0.3) / 0.35);
            smooth(ramp((inside + 0.2 * edge[c]) / 0.45)) * shore
        });
        Fjords { list, swell }
    }
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What the troughs need to know of the land.
pub struct Land<'a> {
    pub grid: &'a Grid,
    /// Ground above the sea.
    pub z: &'a [f64],
    pub flow: &'a Flow,
    pub lat: &'a [f64],
    /// Thickest ice of the glaciations.
    pub peak: &'a [f64],
    /// Depth of the ice sheets today.
    pub sheet: &'a [f64],
}

impl Land<'_> {
    /// The axes of the valleys of the cells in `inside`, straightened as ice does.
    fn axes(&self, inside: &[bool]) -> Vec<(f64, f64)> {
        let (grid, flow) = (self.grid, self.flow);
        let n = self.z.len();
        let mut above = vec![usize::MAX; n];
        let cells: Vec<usize> = (0..n).filter(|&c| inside[c]).collect();
        for &c in &cells {
            if let Some(to) = flow.next(c) {
                let best = above[to];
                if best == usize::MAX || flow.area[best] < flow.area[c] {
                    above[to] = c;
                }
            }
        }
        let mut at: Vec<(f64, f64)> = (0..n).map(|c| grid.place(c)).collect();
        for _ in 0..grid.steps_along(5) {
            let before = at.clone();
            for &c in &cells {
                let (Some(to), from) = (flow.next(c), above[c]) else {
                    continue;
                };
                if from == usize::MAX {
                    continue;
                }
                let mean = |f: fn(&(f64, f64)) -> f64| {
                    0.5 * f(&before[c]) + 0.25 * (f(&before[to]) + f(&before[from]))
                };
                at[c] = (mean(|p| p.0), mean(|p| p.1));
            }
        }
        at
    }

    /// Troughs that the glaciers of the past dug along the rivers of cold coasts.
    pub fn troughs(&self) -> Vec<Piece> {
        let Land {
            grid,
            z,
            flow,
            lat,
            peak,
            ..
        } = *self;
        let n = z.len();
        let sea = &flow.routes.sea;
        // A glacier from thick ice and high ground digs far below them.
        let mut high = blur(&each(n, |c| z[c].max(0.0)), grid.cols, 9000.0 / grid.h);
        let mut thick = peak.to_vec();
        let kept = (-grid.h / 50000.0).exp();
        for &c in &flow.order {
            let c = c as usize;
            if let Some(to) = flow.next(c).filter(|_| flow.area[c] >= VALLEY) {
                high[to] = high[to].max(kept * high[c]);
                thick[to] = thick[to].max(kept * thick[c]);
            }
        }

        let size = |c: usize| flow.area[c] / 100e6;
        // Way inland, 0 at the mouth and 1 at the head of the fjord. Side valleys
        // drain less, so they end sooner.
        let mut way = vec![f64::INFINITY; n];
        let cold = |c: usize| {
            ramp((lat[c] - 54.0) / 4.0) * ramp((high[c] - 130.0) / 300.0) * ramp(thick[c] / 60.0)
        };
        for &c in flow.order.iter().rev() {
            let c = c as usize;
            if sea[c] || flow.area[c] < VALLEY {
                continue;
            }
            let Some(to) = flow.next(c) else { continue };
            let start = if sea[to] { 0.0 } else { way[to] };
            let long = 13000.0 * size(c).powf(0.42) * cold(c);
            if start < 2.5 && long > 2000.0 {
                way[c] = start + grid.h * 1.2 / long;
            }
        }
        let inside = each(n, |c| way[c] < 2.5);
        let at = self.axes(&inside);
        let point = |c: usize| {
            let t = if sea[c] { 0.0 } else { way[c].min(2.5) };
            // Shallow at the mouth, deepest inland, then up to the head.
            let shape = (0.35 + 1.9 * t).min(1.0) * (1.0 - smooth((t - 0.6) / 0.4));
            let deep = (130.0 * size(c).powf(0.33)).clamp(90.0, 520.0);
            let floor = if t < 1.0 {
                -deep * shape - 3.0
            } else {
                3.0 + (z[c] - 3.0).max(0.0) * smooth((t - 1.0) / 0.7)
            };
            Point {
                x: at[c].0,
                y: at[c].1,
                floor,
                half: (620.0 * size(c).powf(0.26)).clamp(500.0, 2100.0),
                ice: 0.0,
            }
        };
        (0..n)
            .filter(|&c| inside[c])
            .filter_map(|c| {
                let to = flow.next(c)?;
                let from = point(c);
                let mut to = point(to);
                // The sea has no valley of its own.
                to.half = to.half.max(from.half).min(1.3 * from.half);
                Some(Piece { cell: c, from, to })
            })
            .collect()
    }

    /// Glaciers of today: the snow that lasts flows down the valleys until it has
    /// melted, or breaks off in the sea. `snow` is in metres of water a year and
    /// `temp` as `balance` wants it.
    pub fn glaciers(&self, snow: &[f64], temp: &[f64], troughs: &[Piece]) -> Vec<Piece> {
        /// Least ice that makes a glacier, in m3 of water a year.
        const LEAST: f64 = 4e6;
        /// Way beyond the ice sheet over which the walls of a valley, warmer and
        /// warmer, double the melting.
        const LONE: f64 = 5000.0;
        let Land { grid, z, flow, .. } = *self;
        let n = z.len();
        let sea = &flow.routes.sea;
        let half = |q: f64| 330.0 * (q / 1e7).powf(0.33);
        let mut ice = vec![0.0; n];
        // Way of the ice since it left the sheet, times its volume.
        let mut way = vec![0.0; n];
        for &c in &flow.order {
            let c = c as usize;
            if sea[c] {
                continue;
            }
            let (fallen, melt) = balance(snow[c], temp[c], z[c]);
            let gain = fallen - melt;
            let far = if self.sheet[c] > 20.0 || ice[c] <= 0.0 {
                0.0
            } else {
                way[c] / ice[c] + grid.h
            };
            // A tongue melts over its own width, and faster far from the sheet.
            let wide = if gain > 0.0 {
                grid.h
            } else {
                2.0 * half(ice[c]) * (1.0 + (far / LONE).powi(3))
            };
            ice[c] = (ice[c] + gain * wide * grid.h).max(0.0);
            if let Some(to) = flow.next(c) {
                ice[to] += ice[c];
                way[to] += ice[c] * far;
            }
        }
        // A trough holds its glacier from wall to wall.
        let mut wide = vec![0f64; n];
        for p in troughs {
            wide[p.cell] = p.from.half;
        }
        let inside = each(n, |c| !sea[c] && ice[c] > LEAST);
        let at = self.axes(&inside);
        // The front that stands in the sea is a cliff. The ice thickens behind it.
        let mut most = vec![f64::INFINITY; n];
        for &c in flow.order.iter().rev() {
            let c = c as usize;
            if let Some(to) = flow.next(c).filter(|_| inside[c]) {
                most[c] = if sea[to] {
                    65.0
                } else {
                    most[to] + 0.03 * grid.h
                };
            }
        }
        let point = |c: usize, q: f64| {
            let to = flow.next(c).unwrap_or(c);
            let slope = ((z[c] - z[to]) / grid.h).clamp(0.01, 0.4);
            let thick = 75.0 * (q / 1e7).powf(0.28) * (0.06 / slope).powf(0.3);
            Point {
                x: at[c].0,
                y: at[c].1,
                floor: z[c],
                half: half(q).max(1.25 * wide[c]).max(260.0),
                ice: thick.min(320.0).min(most[c]),
            }
        };
        (0..n)
            .filter(|&c| inside[c])
            .filter_map(|c| {
                let to = flow.next(c)?;
                let from = point(c, ice[c]);
                let to = if inside[to] {
                    point(to, ice[to])
                } else {
                    // The tongue thins out before the next cell, or ends in the sea.
                    let end = if sea[to] { 0.6 } else { 0.8 };
                    let (x, y) = grid.place(to);
                    Point {
                        x: from.x + end * (x - from.x),
                        y: from.y + end * (y - from.y),
                        ice: if sea[to] { from.ice } else { 0.0 },
                        ..from
                    }
                };
                Some(Piece { cell: c, from, to })
            })
            .collect()
    }
}

/// Lower the ground to the troughs. Returns what they took.
pub fn carve(
    grid: &Grid,
    z: &mut [f64],
    troughs: &[Piece],
    shift: f64,
    place: &dyn Fn(usize) -> (f64, f64),
) -> Vec<f64> {
    /// Slope of the walls.
    const WALL: f64 = 1.1;
    let before = z.to_vec();
    for piece in troughs {
        let widest = piece.from.half.max(piece.to.half);
        piece.visit(grid, widest + 1600.0, shift, place, |c, p, far| {
            // Wide enough to let the sea through the cells of this grid.
            let half = p.half.max(0.75 * grid.h);
            let t = far / half;
            let height = p.floor + 30.0 * t.min(1.0).powi(4) + WALL * (far - half).max(0.0);
            z[c] = z[c].min(height);
        });
    }
    each(z.len(), |c| before[c] - z[c])
}

/// Depth of the glaciers over the ground `z`.
pub fn cover(
    grid: &Grid,
    z: &[f64],
    sea: &[bool],
    glaciers: &[Piece],
    shift: f64,
    place: &dyn Fn(usize) -> (f64, f64),
) -> Vec<f64> {
    let mut ice = vec![0f64; z.len()];
    for piece in glaciers {
        let widest = piece.from.half.max(piece.to.half).max(0.6 * grid.h);
        piece.visit(grid, widest, shift, place, |c, p, far| {
            let half = p.half.max(0.6 * grid.h);
            let top = p.floor + p.ice * (1.0 - (far / half).powi(2)).max(0.0).sqrt();
            if !sea[c] {
                ice[c] = ice[c].max(top - z[c]);
            }
        });
    }
    ice
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flood::ocean;

    /// A highland cut by one valley, with the sea in the west.
    fn highland() -> (Grid, Vec<f64>) {
        let grid = Grid {
            rows: 60,
            cols: 100,
            h: 1000.0,
            pad: 0,
        };
        let z = grid.each(|i, j| {
            let (x, y) = (j as f64 - 20.0, (i as f64 - 30.0).abs());
            if x <= 0.0 || grid.is_edge(i, j) {
                -60.0
            } else {
                12.0 * x + (90.0 * y).min(700.0)
            }
        });
        (grid, z)
    }

    fn with<T>(grid: &Grid, z: &[f64], lat: f64, f: impl Fn(&Land) -> T) -> T {
        let n = z.len();
        let flow = Flow::balanced(grid, z, &vec![0.8; n], |_| 0.0);
        f(&Land {
            grid,
            z,
            flow: &flow,
            lat: &vec![lat; n],
            peak: &vec![300.0; n],
            sheet: &vec![0.0; n],
        })
    }

    #[test]
    fn the_sea_enters_the_valleys_of_cold_coasts() {
        let (grid, mut z) = highland();
        assert!(with(&grid, &z, 40.0, |land| land.troughs()).is_empty());
        let troughs = with(&grid, &z, 64.0, |land| land.troughs());
        let sea = |z: &[f64]| ocean(&grid, z);
        let before = sea(&z);
        let cut = carve(&grid, &mut z, &troughs, 0.0, &|c| grid.place(c));
        let fjord: Vec<usize> = (0..z.len()).filter(|&c| sea(&z)[c] && !before[c]).collect();
        // Long, narrow and deep, and joined to the sea.
        let far = fjord.iter().map(|c| c % grid.cols).max().unwrap();
        assert!(far > 28 && far < 80);
        assert!(fjord.len() < 6 * (far - 20) + 200);
        assert!(fjord.iter().any(|&c| z[c] < -90.0));
        assert!(cut.iter().all(|&v| v >= 0.0));
        // The river still finds the sea.
        let dry = |c: usize| !sea(&z)[c];
        assert!(dry(30 * grid.cols + 95));
    }

    #[test]
    fn glaciers_flow_to_the_fjord_where_it_is_cold_enough() {
        let (grid, mut z) = highland();
        let troughs = with(&grid, &z, 66.0, |land| land.troughs());
        carve(&grid, &mut z, &troughs, 0.0, &|c| grid.place(c));
        let snow = vec![1.0; z.len()];
        let ice = |temp: f64| {
            let glaciers = with(&grid, &z, 66.0, |land| {
                land.glaciers(&snow, &vec![temp; z.len()], &troughs)
            });
            let sea = ocean(&grid, &z);
            let ice = cover(&grid, &z, &sea, &glaciers, 0.0, &|c| grid.place(c));
            assert!((0..z.len()).all(|c| ice[c] >= 0.0 && (ice[c] == 0.0 || !sea[c])));
            let front = |c: usize| ice[c] > 20.0 && grid.sides(c).any(|(_, k)| sea[k]);
            (ice.iter().sum::<f64>(), (0..z.len()).any(front))
        };
        assert_eq!(ice(25.0), (0.0, false));
        let (cold, colder) = (ice(5.0), ice(2.0));
        assert!(cold.0 > 0.0 && colder.0 > cold.0 && colder.1);
    }
}
