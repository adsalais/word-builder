//! Plates, which of them carry continents, and what happens where they meet.

use crate::grid::Grid;
use crate::random::Random;
use rayon::prelude::*;
use std::f64::consts::PI;

pub const PLATES: usize = 30;
/// Plates move this many times before the world starts.
const MOVES: usize = 8;
/// Half width of the strip where two plates work on each other.
const BELT: f64 = 3000.0;

type Point = [f64; 2];

/// Number of large landmasses, one to three, fixed by the seed.
pub fn landmasses(seed: u64) -> usize {
    1 + Random::new(&[seed, 170]).choice(&[0.3, 0.4, 0.3])
}

/// The nearest plate boundary, seen from one cell.
#[derive(Clone, Copy, Default)]
pub struct Boundary {
    pub owner: u8,
    pub overriding: u8,
    pub descending: u8,
    /// Across the boundary, and the signed distance to it.
    pub normal: (f64, f64),
    pub offset: f64,
    pub convergence: f64,
    /// Volcanoes stand here when positive or marked.
    pub arc: bool,
    pub score: f64,
    /// How much nearer the owner is than the next plate.
    pub interior: f64,
}

pub struct Plates {
    /// Height of the crust before any collision.
    pub crust: Vec<f64>,
    pub uplift: Vec<f64>,
    pub boundary: Vec<Boundary>,
    pub motion: Vec<Point>,
}

fn distance(a: Point, b: Point) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// First index holding the largest value.
fn largest(v: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, v) in v.into_iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0
}

/// Group plates into landmasses kept apart by oceanic plates. A few lone plates
/// become islands or fragments. Returns the plates with continental crust.
fn continents(seed: u64, plates: &[Point], size: Point, masses: usize) -> Vec<bool> {
    const SIDE: usize = 64;
    let mut random = Random::new(&[seed, 171]);
    let n = plates.len();
    let mut area = vec![0.0; n];
    let mut touch = vec![vec![false; n]; n];
    let mut owner = vec![0; SIDE * SIDE];
    for i in 0..SIDE {
        for j in 0..SIDE {
            let at = |k: usize, side: f64| (k as f64 + 0.5) / SIDE as f64 * side;
            let spot = [at(j, size[0]), at(i, size[1])];
            let k = largest(plates.iter().map(|&p| -distance(spot, p)));
            owner[i * SIDE + j] = k;
            area[k] += 1.0 / (SIDE * SIDE) as f64;
            let before = [
                (i > 0).then(|| k_at(&owner, i - 1, j)),
                (j > 0).then(|| k_at(&owner, i, j - 1)),
            ];
            for other in before.into_iter().flatten().filter(|&o| o != k) {
                touch[k][other] = true;
                touch[other][k] = true;
            }
        }
    }
    fn k_at(owner: &[usize], i: usize, j: usize) -> usize {
        owner[i * SIDE + j]
    }
    // Plates centred near the frame stay under the sea when others can serve.
    let rim: Vec<f64> = plates
        .iter()
        .map(|p| {
            let edge = p[0].min(p[1]).min(size[0] - p[0]).min(size[1] - p[1]);
            (edge / 110000.0).clamp(0.15, 1.0)
        })
        .collect();
    let mut group: Vec<Option<usize>> = vec![None; n];
    // Nuclei far apart, so that the masses can grow between them.
    group[random.choice(&rim.iter().map(|r| r.powi(3)).collect::<Vec<_>>())] = Some(0);
    for k in 1..masses {
        let gap = |p: Point| {
            let taken = (0..n).filter(|&o| group[o].is_some());
            taken
                .map(|o| distance(p, plates[o]))
                .fold(f64::INFINITY, f64::min)
        };
        let next = largest((0..n).map(|i| gap(plates[i]) * rim[i]));
        group[next] = Some(k);
    }
    let share: Vec<f64> = (0..masses).map(|_| random.uniform(0.6, 1.4)).collect();
    let whole: f64 = share.iter().sum();
    let covered = |group: &[Option<usize>], f: &dyn Fn(usize) -> bool| -> f64 {
        (0..n)
            .filter(|&i| group[i].is_some_and(f))
            .map(|i| area[i])
            .sum()
    };
    while covered(&group, &|_| true) < 0.52 {
        let mut order: Vec<(f64, usize)> = (0..masses)
            .map(|k| (covered(&group, &|g| g == k) / (share[k] / whole), k))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let grown = order.iter().find_map(|&(_, k)| {
            let score: Vec<f64> = (0..n)
                .map(|i| {
                    let luck = random.uniform(0.5, 1.0);
                    let meets = |f: &dyn Fn(usize) -> bool| {
                        (0..n).any(|o| touch[i][o] && group[o].is_some_and(f))
                    };
                    if group[i].is_some() || !meets(&|g| g == k) {
                        return -1.0;
                    }
                    // A bridge to another mass is a last resort.
                    rim[i] * luck * if meets(&|g| g != k) { 0.2 } else { 1.0 }
                })
                .collect();
            let best = largest(score.iter().copied());
            let last = k == order[masses - 1].1;
            (score[best] > 0.12 || last && score[best] > 0.0).then_some((best, k))
        });
        match grown {
            Some((plate, k)) => group[plate] = Some(k),
            None => break,
        }
    }
    group.iter().map(|g| g.is_some()).collect()
}

/// Weighted mean with the neighbours, 1-2-1 along each axis.
fn smooth(grid: &Grid, z: &[f64]) -> Vec<f64> {
    let n = grid.cols;
    let rows = grid.each(|i, j| {
        let at = |i: usize| z[i * n + j];
        (at(i.saturating_sub(1)) + 2.0 * at(i) + at((i + 1).min(grid.rows - 1))) / 4.0
    });
    grid.each(|i, j| {
        let at = |j: usize| rows[i * n + j];
        (at(j.saturating_sub(1)) + 2.0 * at(j) + at((j + 1).min(n - 1))) / 4.0
    })
}

struct Plate {
    at: Point,
    motion: Point,
    land: bool,
    age: f64,
    stand: f64,
}

/// Move the plates and add up what they do at their boundaries. `place` bends
/// the coordinates, or every boundary would be a straight line.
pub fn collide(seed: u64, grid: &Grid, place: &[Point], size: Point) -> Plates {
    let mut random = Random::new(&[seed]);
    let far = [size[0] - 1000.0, size[1] - 1000.0];
    let mut points: Vec<Point> = Vec::new();
    for _ in 0..PLATES {
        // Few candidates leave plates of very uneven size.
        let candidates: [Point; 3] =
            std::array::from_fn(|_| far.map(|side| random.uniform(1000.0, side)));
        let gap = |c: Point| {
            points
                .iter()
                .map(|&p| distance(c, p))
                .fold(f64::INFINITY, f64::min)
        };
        let best = if points.is_empty() {
            0
        } else {
            largest(candidates.map(gap))
        };
        points.push(candidates[best]);
    }
    // Draws of an older rule for the land. They keep the seeds as they were.
    (0..PLATES).for_each(|_| _ = random.unit());
    let land = continents(seed, &points, size, landmasses(seed));
    let age: Vec<f64> = (0..PLATES).map(|_| random.unit()).collect();
    let mut heights = Random::new(&[seed, 172]);
    let mut plates: Vec<Plate> = (0..PLATES)
        .map(|k| {
            let angle = random.uniform(0.0, 2.0 * PI);
            Plate {
                at: points[k],
                motion: [angle.cos(), angle.sin()],
                land: land[k],
                age: age[k],
                // Old low shields, plains and high plateaus side by side.
                stand: 150.0 + 650.0 * heights.unit().powf(1.3),
            }
        })
        .collect();

    let nearest = |plates: &[Plate], c: usize| {
        let mut best = [(f64::INFINITY, 0); 2];
        for (k, p) in plates.iter().enumerate() {
            let d = distance(place[c], p.at);
            if d < best[0].0 {
                best = [(d, k), best[0]];
            } else if d < best[1].0 {
                best[1] = (d, k);
            }
        }
        best
    };
    let crust = grid.each(|i, j| {
        let p = &plates[nearest(&plates, i * grid.cols + j)[0].1];
        if p.land {
            p.stand
        } else {
            -720.0 - 300.0 * p.age
        }
    });
    let crust = smooth(grid, &smooth(grid, &crust));

    let mut uplift = vec![0.0; grid.cells()];
    let mut boundary = vec![Boundary::default(); grid.cells()];
    for _ in 0..MOVES {
        for p in &mut plates {
            for (axis, &far) in far.iter().enumerate() {
                p.at[axis] += 250.0 * p.motion[axis];
                if p.at[axis] < 1000.0 {
                    p.motion[axis] *= -1.0;
                    p.at[axis] = 2000.0 - p.at[axis];
                } else if p.at[axis] > far {
                    p.motion[axis] *= -1.0;
                    p.at[axis] = 2.0 * far - p.at[axis];
                }
            }
        }
        let mut shift = vec![0.0; grid.cells()];
        shift
            .par_iter_mut()
            .zip(&mut boundary)
            .enumerate()
            .for_each(|(c, (shift, side))| {
                (*shift, *side) = meet(&plates, place[c], nearest(&plates, c));
            });
        crate::grid::add(&mut uplift, &smooth(grid, &shift));
    }
    Plates {
        crust,
        uplift,
        boundary,
        motion: plates.iter().map(|p| p.motion).collect(),
    }
}

/// Uplift at one place during one move, and the boundary that causes it.
fn meet(plates: &[Plate], at: Point, near: [(f64, usize); 2]) -> (f64, Boundary) {
    let [(closest, first), (next, second)] = near;
    let (i, j) = (first.min(second), first.max(second));
    let (a, b) = (&plates[i], &plates[j]);
    let gap = distance(a.at, b.at);
    let normal = [0, 1].map(|k| (b.at[k] - a.at[k]) / gap);
    let d: f64 = (0..2)
        .map(|k| (at[k] - (a.at[k] + b.at[k]) / 2.0) * normal[k])
        .sum();
    let speed = [0, 1].map(|k| (a.motion[k] - b.motion[k]) / 2.0);
    let c = speed[0] * normal[0] + speed[1] * normal[1];
    let shear = (speed[0] * normal[1] - speed[1] * normal[0]).abs();
    let belt = |offset: f64| (1.0 - (d - offset).abs() / BELT).max(0.0).powi(2);
    let middle = belt(0.0);
    let both = a.land && b.land;
    let first_rides = a.land || !b.land && a.age < b.age;
    let side = if first_rides { -BELT } else { BELT };
    let arc = !both && c > 0.0 && (d - side).abs() <= 500.0 && d * side > 0.0;
    let closing = if both {
        150.0 * middle
    } else {
        -90.0 * middle + 100.0 * belt(side)
    };
    let opening = if plates[first].land {
        -65.0 * middle + 20.0 * (belt(-2000.0) + belt(2000.0))
    } else {
        40.0 * middle
    };
    let shift = c.max(0.0) * (closing + 15.0 * middle * (2.0 * PI * d / 4000.0).sin())
        + (-c).max(0.0) * opening
        + if d >= 0.0 { 15.0 } else { -15.0 } * middle * shear;
    let boundary = Boundary {
        owner: first as u8,
        overriding: if first_rides { i } else { j } as u8,
        descending: if first_rides { j } else { i } as u8,
        normal: (normal[0], normal[1]),
        offset: d,
        convergence: c,
        arc,
        score: if arc { c * belt(side) } else { 0.0 },
        interior: next - closest,
    };
    (shift, boundary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_draw_one_two_or_three_landmasses() {
        let mut count = [0i32; 4];
        for seed in 0..1000 {
            count[landmasses(seed)] += 1;
        }
        assert_eq!(count[0], 0);
        for (k, expected) in [(1, 300), (2, 400), (3, 300)] {
            assert!((count[k] - expected).abs() < 50, "{count:?}");
        }
    }
}
