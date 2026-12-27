//! Rivers as curves. The game draws their water along them, in the beds that the finer
//! relief holds.

use crate::bits::{Bits, Reader};
use crate::local::{Land, RIVER};

/// Points are told in this many parts of a cell of the atlas, 1.28 m.
const PARTS: f64 = 256.0;
/// Heights are told in this many parts of a metre.
const FINE: f32 = 16.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    /// East and north, in metres from the south-west corner of the tile.
    pub at: [f64; 2],
    /// Surface of the water above the sea, in metres.
    pub level: f32,
    /// In m3/s.
    pub flow: f32,
}

/// Points of one river down to the place where it joins a larger one, or leaves the
/// tile. The first one of the next tile is there too.
pub type Course = Vec<Point>;

/// The bend that a river makes in one cell of the atlas.
pub struct Curve {
    start: (f64, f64),
    lean: (f64, f64),
    end: (f64, f64),
    pub high: f32,
    pub low: f32,
    pub flow: f32,
}

impl Curve {
    /// Length on the map, from end to end.
    pub fn length(&self) -> f64 {
        (self.start.0 - self.end.0).hypot(self.start.1 - self.end.1)
    }
}

impl Land {
    /// From cell `a` through `b` to `d`. It joins the middles of the steps, and leans on
    /// the cell between.
    pub(crate) fn curve(&self, a: usize, b: usize, d: usize) -> Curve {
        let middle = |a: (f64, f64), b: (f64, f64)| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
        let mean = |a: usize, b: usize| (self.top[a] + self.top[b]) / 2.0;
        let [pa, pb, pd] = [a, b, d].map(|c| self.grid.place(c));
        Curve {
            start: middle(pa, pb),
            lean: pb,
            end: middle(pb, pd),
            high: mean(a, b),
            low: mean(b, d).min(mean(a, b)),
            flow: self.flow[b],
        }
    }

    /// Place on a curve, from 0 to 1. Rivers wind more than the cells of the atlas tell.
    pub(crate) fn along(&self, curve: &Curve, t: f64) -> (f64, f64) {
        let Curve {
            start, lean, end, ..
        } = curve;
        let mix = |a: f64, b: f64, c: f64| {
            (1.0 - t) * (1.0 - t) * a + 2.0 * t * (1.0 - t) * b + t * t * c
        };
        let (x, y) = (mix(start.0, lean.0, end.0), mix(start.1, lean.1, end.1));
        let [u, v] = [0, 1].map(|k| 90.0 * self.bends[k].at(x, y));
        (x + u, y + v)
    }

    /// Cells of rivers and lakes that run into the river in cell `b`.
    pub(crate) fn feeders(&self, b: usize) -> impl Iterator<Item = usize> {
        let from = self.grid.sides(b).map(|v| v.1);
        from.filter(move |&a| (self.wet[a] || self.flow[a] >= RIVER) && self.next(a) == Some(b))
    }

    /// Rivers of at least `least` m3/s in `side` by `side` cells of the atlas, from the
    /// cell (east, north). Each of these cells gives `parts` points.
    pub fn courses(
        &self,
        (east, north): (usize, usize),
        side: usize,
        least: f32,
        parts: usize,
    ) -> Vec<Course> {
        let cols = self.grid.cols;
        let inside = |c: usize| {
            (north..north + side).contains(&(c / cols)) && (east..east + side).contains(&(c % cols))
        };
        let river = |c: usize| !self.wet[c] && self.flow[c] >= least.max(RIVER);
        // The largest feeder is the same river, the others join it.
        let main = |b: usize| {
            let better =
                |a: &usize, b: &usize| self.flow[*a].total_cmp(&self.flow[*b]).then(b.cmp(a));
            self.feeders(b).max_by(better)
        };
        let corner = [east, north].map(|k| k as f64 * self.grid.h);
        let trace = |curves: &[(usize, usize)]| -> Course {
            let mut out = Vec::new();
            for (k, &(a, b)) in curves.iter().enumerate() {
                let curve = self.curve(a, b, self.next(b).unwrap_or(b));
                let last = (k == curves.len() - 1) as usize;
                out.extend((0..parts + last).map(|k| {
                    let t = k as f64 / parts as f64;
                    let (x, y) = self.along(&curve, t);
                    Point {
                        at: [x - corner[0], y - corner[1]],
                        level: curve.high + (curve.low - curve.high) * t as f32,
                        flow: curve.flow,
                    }
                }));
            }
            out
        };
        let mut out = Vec::new();
        let cells =
            (north..north + side).flat_map(|i| (east..east + side).map(move |j| i * cols + j));
        for b in cells.filter(|&c| river(c)) {
            let first = main(b);
            // Those that come from another tile or a lake and end here.
            let others = self.feeders(b).filter(|&a| Some(a) != first);
            let short = others.filter(|&a| self.wet[a] || river(a) && !inside(a));
            out.extend(short.map(|a| trace(&[(a, b)])));
            if first.is_some_and(|a| river(a) && inside(a)) {
                continue;
            }
            let mut curves = vec![(first.unwrap_or(b), b)];
            let mut here = b;
            while let Some(next) = self.next(here).filter(|&d| river(d) && inside(d)) {
                curves.push((here, next));
                if main(next) != Some(here) || curves.len() > side * side {
                    break;
                }
                here = next;
            }
            out.push(trace(&curves));
        }
        out
    }
}

/// Write the rivers of a tile, that have `parts` points in each cell. `unit` is the side
/// of a cell of the atlas in metres.
pub fn pack(courses: &[Course], parts: usize, unit: f64) -> Vec<u8> {
    let mut out = Bits::default();
    out.push(parts as u32, 4);
    out.push(courses.len() as u32, 24);
    for course in courses {
        let cells = (course.len() - 1) / parts;
        out.numbers(&[cells as i32]);
        for axis in 0..2 {
            let at = course
                .iter()
                .map(|p| (p.at[axis] / unit * PARTS).round() as i32);
            out.numbers(&bends(at.collect()));
        }
        let level = |k: usize| (course[k].level * FINE).round() as i32;
        out.numbers(&steps((0..=cells).map(|k| level(k * parts)).collect()));
        // Steps of 9%.
        let flow = |k: usize| (8.0 * (course[k].flow / RIVER).log2()).round() as i32;
        out.numbers(&steps((0..cells).map(|k| flow(k * parts)).collect()));
    }
    out.end()
}

pub fn unpack(bytes: &[u8], unit: f64) -> Vec<Course> {
    let mut from = Reader::new(bytes);
    let parts = from.take(4) as usize;
    let count = from.take(24);
    let mut read = |n: usize| {
        let mut out = vec![0; n];
        from.numbers(&mut out);
        out
    };
    (0..count)
        .map(|_| {
            let cells = read(1)[0] as usize;
            let [x, y] = [(); 2].map(|_| sum(sum(read(cells * parts + 1))));
            let (levels, flows) = (sum(read(cells + 1)), sum(read(cells)));
            (0..x.len())
                .map(|k| {
                    let (cell, part) = (k / parts, k % parts);
                    let next = levels[(cell + 1).min(cells)];
                    let fall = (next - levels[cell]) as f32 * part as f32 / parts as f32;
                    Point {
                        at: [x[k], y[k]].map(|v| v as f64 / PARTS * unit),
                        level: (levels[cell] as f32 + fall) / FINE,
                        flow: RIVER * (flows[cell.min(cells - 1)] as f32 / 8.0).exp2(),
                    }
                })
                .collect()
        })
        .collect()
}

/// Each number less the one before.
fn steps(mut v: Vec<i32>) -> Vec<i32> {
    for k in (1..v.len()).rev() {
        v[k] -= v[k - 1];
    }
    v
}

/// How much each step differs from the one before.
fn bends(v: Vec<i32>) -> Vec<i32> {
    steps(steps(v))
}

fn sum(mut v: Vec<i32>) -> Vec<i32> {
    for k in 1..v.len() {
        v[k] += v[k - 1];
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_river_runs_through_the_tiles_without_a_break() {
        let land = crate::local::tests::land(128, 128);
        let unit = land.grid.h;
        let tiles = [0, 64].map(|east| land.courses((east, 64), 64, 0.0, 4));
        // The other one runs to the eastern sea, from the same watershed.
        assert_eq!(tiles.each_ref().map(Vec::len), [1, 2]);
        // It runs west: the end in the eastern tile is the start in the western one.
        let (first, next) = (&tiles[1][0], &tiles[0][0]);
        let (a, b) = (first.last().unwrap(), next[0]);
        assert!((a.at[0] + 64.0 * unit - b.at[0]).abs() < 1e-6);
        assert!((a.at[1] - b.at[1]).abs() < 1e-6 && a.level == b.level);
        for course in tiles.iter().flatten() {
            assert!(course.windows(2).all(|p| p[0].level >= p[1].level));
            let far = |p: &[Point]| (p[0].at[0] - p[1].at[0]).hypot(p[0].at[1] - p[1].at[1]);
            assert!(course.windows(2).all(|p| far(p) < 250.0));
        }
        for tile in &tiles {
            let back = unpack(&pack(tile, 4, unit), unit);
            for (a, b) in tile[0].iter().zip(&back[0]) {
                assert!((a.at[0] - b.at[0]).abs() < 0.7 && (a.at[1] - b.at[1]).abs() < 0.7);
                assert!((a.level - b.level).abs() < 0.1 && (a.flow / b.flow - 1.0).abs() < 0.05);
            }
            assert_eq!(tile[0].len(), back[0].len());
        }
    }

    #[test]
    fn no_river_makes_an_empty_tile() {
        assert!(unpack(&pack(&[], 4, 300.0), 300.0).is_empty());
    }
}
