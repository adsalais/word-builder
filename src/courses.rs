//! Rivers as curves through the cells of the atlas: the erosion of the finer cells carves
//! along them, and `streams.rs` starts from them.

use crate::local::{Land, RIVER};
use std::collections::{HashMap, HashSet};

/// From which flow on a river (m3/s) is so wide that a dip of one cell in its bed is no lake: 45 m.
const WIDE: f32 = 30.0;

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

    /// Dips in the bed of a large river, a cell wide, are no lakes: they cut it into pieces, that each began and ended in a pond.
    /// They become river, that goes on to where the water leaves them.
    pub(crate) fn drain(&mut self) {
        let mut seen = vec![false; self.wet.len()];
        for first in 0..self.wet.len() {
            if seen[first] || !self.wet[first] || self.sea[first] {
                continue;
            }
            seen[first] = true;
            let mut lake = vec![first];
            let mut k = 0;
            while k < lake.len() {
                for (_, n) in self.grid.sides(lake[k]) {
                    if !seen[n] && self.wet[n] && !self.sea[n] {
                        seen[n] = true;
                        lake.push(n);
                    }
                }
                k += 1;
            }
            let most = lake.iter().map(|&c| self.flow[c]).fold(0.0, f32::max);
            let bed = lake.iter().filter(|&&c| self.flow[c] >= 0.5 * most).count();
            // (Nor is a small lake that is mostly bed: mud fills it.)
            let least = if lake.len() <= 40 { 0.25 } else { 0.6 };
            if most < WIDE || (bed as f32) < least * lake.len() as f32 {
                continue;
            }
            let inside: HashSet<usize> = lake.iter().copied().collect();
            let beside = |c: usize| self.grid.sides(c).map(|v| v.1).filter(|n| !inside.contains(n));
            // The way out: along the level bed, through other dips too, until it is lower. (What `next` tells there may lead back.)
            let top = lake.iter().map(|&c| self.top[c]).fold(f32::MIN, f32::max);
            let mut open = lake.clone();
            let mut before: HashMap<usize, usize> = HashMap::new();
            let mut k = 0;
            let low = loop {
                let Some(&c) = open.get(k).filter(|_| open.len() < 4000) else { break None };
                k += 1;
                if !inside.contains(&c) && (self.sea[c] || self.top[c] < top - 0.2) {
                    break Some(c);
                }
                for (_, n) in self.grid.sides(c) {
                    let bed = self.sea[n] || self.flow[n] >= 0.5 * most;
                    if bed && self.top[n] <= top + 0.05 && !inside.contains(&n) && !before.contains_key(&n) {
                        before.insert(n, c);
                        open.push(n);
                    }
                }
            };
            let Some(low) = low else { continue };
            let (mut out, mut last) = (low, before[&low]);
            while !inside.contains(&last) {
                self.turns.insert(last, out);
                if std::mem::take(&mut self.wet[last]) {
                    self.flow[last] = most;
                }
                (out, last) = (last, before[&last]);
            }
            // Each of its cells goes the shortest way there, with all that comes in on the way.
            let mut order = vec![last];
            let mut to = HashMap::from([(last, out)]);
            let mut k = 0;
            while k < order.len() {
                for (_, n) in self.grid.sides(order[k]) {
                    if inside.contains(&n) && !to.contains_key(&n) {
                        to.insert(n, order[k]);
                        order.push(n);
                    }
                }
                k += 1;
            }
            let mut flow: HashMap<usize, f32> = lake.iter().map(|&c| {
                let come = beside(c).filter(|&n| n != out && self.flow[n] >= RIVER && self.next(n) == Some(c));
                (c, come.map(|n| self.flow[n]).sum())
            }).collect();
            for c in order.iter().rev() {
                let (own, next) = (flow[c], to[c]);
                if let Some(more) = flow.get_mut(&next) {
                    *more += own;
                }
            }
            for c in order {
                self.wet[c] = false;
                self.flow[c] = flow[&c].min(most);
                self.turns.insert(c, to[&c]);
            }
        }
    }

    /// Cells of rivers and lakes that run into the river in cell `b`.
    pub(crate) fn feeders(&self, b: usize) -> impl Iterator<Item = usize> {
        let from = self.grid.sides(b).map(|v| v.1);
        from.filter(move |&a| (self.wet[a] || self.flow[a] >= RIVER) && self.next(a) == Some(b))
    }
}
