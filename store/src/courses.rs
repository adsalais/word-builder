//! Rivers as curves, and how they are written in few bytes.

use crate::bits::{Bits, Reader};

/// Points are told in this many parts of a cell of the atlas, 1.28 m.
const PARTS: f64 = 256.0;
/// Heights are told in this many parts of a metre.
const FINE: f32 = 16.0;
/// Least flow of a river that the atlas owns, in m3/s.
pub const RIVER: f32 = 0.05;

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
    fn no_river_makes_an_empty_tile() {
        assert!(unpack(&pack(&[], 4, 300.0), 300.0).is_empty());
    }
}
