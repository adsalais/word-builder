//! Rivers as curves through the cells of the atlas: the erosion of the finer cells carves
//! along them, and `streams.rs` starts from them.

use crate::local::{Land, RIVER};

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
}
