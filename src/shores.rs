//! What lakes do to the land around them: damp air, and deltas at the mouth of
//! their rivers. Metres.

use crate::flood::basins;
use crate::grid::{AROUND, Grid, each};
use crate::rivers::{Flow, luck};
use crate::world::YEAR;
use crate::zones;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Water less deep than this is a wet meadow, not a lake.
const SHALLOW: f64 = 0.3;

/// Cells of each lake, and the lake of each cell from 1, 0 elsewhere.
fn lakes(grid: &Grid, flow: &Flow) -> (Vec<Vec<usize>>, Vec<u32>) {
    let routes = &flow.routes;
    let open = each(flow.q.len(), |c| {
        routes.lake[c] && routes.depth[c] > SHALLOW
    });
    let all = basins(grid, &open);
    let mut which = vec![0; open.len()];
    for (k, lake) in all.iter().enumerate() {
        lake.iter().for_each(|&c| which[c] = k as u32 + 1);
    }
    (all, which)
}

/// The air around the lakes.
pub struct Air {
    /// 1 on the water, falling to 0 away from it. Large lakes reach further.
    pub near: Vec<f64>,
    /// How much the lake steadies the seasons, less than the sea does.
    pub calm: Vec<f64>,
    /// Rain that the lake adds, in metres a year.
    pub rain: Vec<f64>,
}

/// Spreads the air of some places over the land. `from` numbers those places from
/// 1, and becomes the place whose air reaches each cell. Returns how far it has
/// come, over the `reach` of the place, up to `end`.
fn drift(
    grid: &Grid,
    z: &[f64],
    lat: &[f64],
    sea: &[bool],
    from: &mut [u32],
    reach: impl Fn(u32) -> f64,
    end: f32,
) -> Vec<f32> {
    /// Height that counts for as much as a kilometre on the flat.
    const CLIMB: f64 = 40.0;
    let mut far = vec![f32::INFINITY; z.len()];
    let mut heap = BinaryHeap::new();
    for c in (0..z.len()).filter(|&c| from[c] > 0) {
        far[c] = 0.0;
        if grid.sides(c).any(|(_, k)| from[k] == 0) {
            heap.push(Reverse((0u32, c as u32)));
        }
    }
    while let Some(Reverse((bits, c))) = heap.pop() {
        let (now, c) = (f32::from_bits(bits), c as usize);
        if now > far[c] {
            continue;
        }
        let [east, north, west, south] = zones::winds(lat[c]);
        for (k, to) in grid.sides(c) {
            let (y, x) = AROUND[k];
            let step = grid.reach(k);
            // The air goes further down the wind, and hardly climbs.
            let along = ((east - west) * x as f64 + (north - south) * y as f64) * grid.h / step;
            let climb = (z[to] - z[c].max(0.0)).max(0.0) * 1000.0 / CLIMB;
            let way = step * (1.0 - 0.8 * along) + climb;
            let then = now + (way / reach(from[c])) as f32;
            if then < far[to] && then < end && !sea[to] {
                far[to] = then;
                from[to] = from[c];
                heap.push(Reverse((then.to_bits(), to as u32)));
            }
        }
    }
    far
}

/// How much the sea steadies the seasons: 1 on the shore, falling to 0 inland and
/// behind the mountains.
pub fn maritime(grid: &Grid, z: &[f64], sea: &[bool], lat: &[f64]) -> Vec<f64> {
    /// Way over which it falls by a factor of 2.7, on the flat and without wind.
    const REACH: f64 = 45000.0;
    let mut from = each(z.len(), |c| sea[c] as u32);
    let far = drift(grid, z, lat, sea, &mut from, |_| REACH, 6.0);
    each(z.len(), |c| (-far[c] as f64).exp())
}

/// How much the rivers that reach the sea freshen the coast: 1 at a mouth, falling
/// to 0 along the shore and inland, further from a large river.
pub fn outlets(grid: &Grid, z: &[f64], flow: &Flow, lat: &[f64]) -> Vec<f64> {
    /// Least river that counts, in m3/s.
    const LEAST: f64 = 2.0;
    let sea = &flow.routes.sea;
    let strength = |c: usize| flow.q[c] / YEAR;
    let mouths: Vec<usize> = (0..z.len())
        .filter(|&c| !sea[c] && strength(c) > LEAST && flow.next(c).is_some_and(|k| sea[k]))
        .collect();
    let mut from = vec![0; z.len()];
    for (k, &c) in mouths.iter().enumerate() {
        from[c] = k as u32 + 1;
    }
    let reach = |k: u32| 1000.0 * (6.0 + 2.5 * strength(mouths[k as usize - 1]).sqrt()).min(40.0);
    let far = drift(grid, z, lat, sea, &mut from, reach, 5.0);
    each(z.len(), |c| (-far[c] as f64).exp())
}

/// Mist from the sea and water from the rivers feed a thin strip of the desert
/// coasts, just enough for a few bushes. `fresh` comes from `outlets`: far from
/// any river, the desert reaches the sea. `patch` is a noise that frays the strip.
pub fn mist(
    rain: &mut [Vec<f64>; 2],
    maritime: &[f64],
    fresh: &[f64],
    patch: &[f64],
    temp: &[f64],
) {
    /// Rain over evaporation that it brings the land to.
    const DAMP: f64 = 0.33;
    let [summer, winter] = rain;
    for c in 0..temp.len() {
        let near = maritime[c] - 1.09 + 0.4 * fresh[c] + 0.2 * patch[c];
        let mist = (near / 0.1).clamp(0.0, 1.0);
        let total = ((summer[c] + winter[c]) / 2.0).max(1e-3);
        let lack = DAMP * zones::evaporation(total, temp[c]).0 / total - 1.0;
        // The seasons keep their contrast.
        let gain = 1.0 + mist * lack.max(0.0);
        summer[c] *= gain;
        winter[c] *= gain;
    }
}

/// `temp` is the mean at the ground. The water of a `marsh` changes nothing.
pub fn air(grid: &Grid, z: &[f64], flow: &Flow, lat: &[f64], temp: &[f64], marsh: &[bool]) -> Air {
    /// Part of what the air could drink that falls again on the shore of a
    /// large lake.
    const SHARE: f64 = 0.32;
    /// Hold of a large lake on the seasons, 1 for the sea.
    const CALM: f64 = 0.5;
    /// Where the influence ends, in reaches of the lake.
    const END: f32 = 1.8;
    let n = z.len();
    let (all, mut from) = lakes(grid, flow);
    (0..n).filter(|&c| marsh[c]).for_each(|c| from[c] = 0);
    let area = |k: u32| all[k as usize - 1].len() as f64 * grid.h * grid.h / 1e6;
    let reach = |k: u32| 1000.0 * (2.0 + 1.1 * area(k).sqrt());
    let far = drift(grid, z, lat, &flow.routes.sea, &mut from, reach, END);
    let near = each(n, |c| {
        let t = far[c] as f64;
        if t.is_finite() { (-2.5 * t).exp() } else { 0.0 }
    });
    // Small lakes change little beyond their shore.
    let weight = each(n, |c| {
        if near[c] == 0.0 {
            return 0.0;
        }
        near[c] * (area(from[c]) / 200.0).sqrt().clamp(0.1, 1.0)
    });
    Air {
        rain: each(n, |c| {
            SHARE * weight[c] * zones::evaporation(0.0, temp[c]).0
        }),
        calm: each(n, |c| CALM * weight[c]),
        near,
    }
}

/// Where rivers enter a lake: their last cell on land, and the first in the water.
fn mouths(flow: &Flow, which: &[u32]) -> Vec<(usize, usize)> {
    /// Least river that counts, in m3/s.
    const LEAST: f64 = 1.0;
    (0..which.len())
        .filter(|&c| which[c] == 0 && !flow.routes.sea[c] && flow.q[c] > LEAST * YEAR)
        .filter_map(|c| Some((c, flow.next(c)?)))
        .filter(|&(_, to)| which[to] > 0)
        .collect()
}

/// Land that rivers build where they reach a lake: cells and their new height.
/// The bed of the river crosses it.
pub fn deltas(grid: &Grid, z: &[f64], flow: &Flow) -> Vec<(usize, f64)> {
    /// Land built by a river of 1 m3/s, in m2.
    const LAND: f64 = 1.8e6;
    /// Most that the rivers take from a lake.
    const MOST: f64 = 0.12;
    /// Height of the new land over the water.
    const BANK: f64 = 1.3;
    /// Deep water takes longer to fill.
    const DEEP: f64 = 12.0;
    let cell = grid.h * grid.h;
    let (all, which) = lakes(grid, flow);
    let mut mouths = mouths(flow, &which);
    mouths.sort_by(|a, b| flow.q[b.0].total_cmp(&flow.q[a.0]).then(a.cmp(b)));
    let mut left: Vec<usize> = all
        .iter()
        .map(|l| (MOST * l.len() as f64) as usize)
        .collect();
    let mut taken = HashSet::new();
    let mut out = Vec::new();
    for (river, mouth) in mouths {
        let lake = which[mouth];
        let left = &mut left[lake as usize - 1];
        let wish = (LAND * (flow.q[river] / YEAR).powf(0.6) / cell)
            .round()
            .max(1.0);
        let size = (wish as usize).min(*left);
        if size == 0 || taken.contains(&mouth) {
            continue;
        }
        // The nearest and shallowest water fills first, with some luck.
        let mut cost = HashMap::from([(mouth, (0.0, usize::MAX))]);
        let mut heap = BinaryHeap::from([Reverse((0u64, mouth))]);
        let mut land = Vec::new();
        while let Some(Reverse((bits, c))) = heap.pop() {
            let now = f64::from_bits(bits);
            if now > cost[&c].0 || taken.contains(&c) {
                continue;
            }
            taken.insert(c);
            land.push(c);
            if land.len() == size {
                break;
            }
            for (k, to) in grid.sides(c) {
                if which[to] != lake || taken.contains(&to) {
                    continue;
                }
                let deep = 1.0 + flow.routes.depth[to] / DEEP;
                let then = now + grid.reach(k) * deep * (0.6 + 1.6 * luck(c, k));
                if cost.get(&to).is_none_or(|v| then < v.0) {
                    cost.insert(to, (then, c));
                    heap.push(Reverse((then.to_bits(), to)));
                }
            }
        }
        *left -= land.len();
        let surface = z[mouth] + flow.routes.depth[mouth];
        // The bed runs from the mouth to the last land built.
        let mut bed = Vec::new();
        let mut at = *land.last().unwrap();
        while at != usize::MAX {
            bed.push(at);
            at = cost[&at].1;
        }
        let steps = bed.len() as f64;
        let fall = (z[river] - surface).clamp(0.05, 0.8 * BANK);
        let bank = |c: usize| surface + BANK * (0.75 + 0.5 * luck(c, 0));
        for &c in &land {
            let height = match bed.iter().position(|&b| b == c) {
                Some(k) => surface + fall * (k as f64 + 0.5) / steps,
                None => bank(c),
            };
            out.push((c, height));
        }
    }
    out
}

/// Low ground around the deltas and the mouths, which stays under water for part of the year.
pub fn swamps(grid: &Grid, z: &[f64], flow: &Flow, built: &[(usize, f64)]) -> Vec<bool> {
    /// Height over the water that floods reach, and how far from the delta.
    const FLOOD: f64 = 4.0;
    const WIDE: f64 = 1900.0;
    let mut swamp = vec![false; z.len()];
    let wide = (WIDE / grid.h).ceil() as isize;
    let (_, which) = lakes(grid, flow);
    let ends = mouths(flow, &which)
        .into_iter()
        .map(|(_, to)| (to, z[to] + flow.routes.depth[to]));
    for (c, height) in built.iter().copied().chain(ends) {
        for (y, x) in (-wide..=wide).flat_map(|y| (-wide..=wide).map(move |x| (y, x))) {
            if grid.h * (y as f64).hypot(x as f64) > WIDE {
                continue;
            }
            if let Some(k) = grid.near(c / grid.cols, c % grid.cols, (y, x)) {
                let water = flow.routes.sea[k] || flow.routes.depth[k] > SHALLOW;
                swamp[k] |= !water && z[k] < height + FLOOD;
            }
        }
    }
    swamp
}

/// Channels that the tide keeps open between the sea and the lagoons behind a low
/// bar, as cells with their new height. A lake there would be salt, and the fine
/// relief would open it.
pub fn inlets(grid: &Grid, z: &[f64], flow: &Flow) -> Vec<(usize, f64)> {
    /// Highest surface of a lagoon and top of its bar, and longest channel.
    const SURFACE: f64 = 2.0;
    const BAR: f64 = 4.0;
    const LONG: f64 = 12000.0;
    /// Height of the floor of the channel.
    const FLOOR: f64 = -1.0;
    let routes = &flow.routes;
    let mut out = Vec::new();
    for lagoon in basins(grid, &routes.lake) {
        let level = |c: usize| z[c] + routes.depth[c];
        let low = lagoon.iter().any(|&c| z[c] < 0.0);
        if !low || lagoon.iter().any(|&c| level(c) > SURFACE) {
            continue;
        }
        let largest = lagoon
            .iter()
            .max_by(|&&a, &&b| flow.q[a].total_cmp(&flow.q[b]));
        let mut at = *largest.unwrap();
        let mut way = Vec::new();
        // The bar, once out of the lagoon.
        let most = lagoon.len() + (LONG / grid.h) as usize;
        for _ in 0..most {
            if z[at] > FLOOR {
                way.push((at, FLOOR));
            }
            match flow.next(at) {
                Some(next) if routes.sea[next] => {
                    out.append(&mut way);
                    break;
                }
                Some(next) if z[next] < BAR => at = next,
                _ => break,
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A valley that falls to the sea in the west, with a lake across it.
    fn valley() -> (Grid, Vec<f64>, Flow) {
        let grid = Grid {
            rows: 60,
            cols: 120,
            h: 1000.0,
            pad: 0,
        };
        let z = grid.each(|i, j| {
            let (x, y) = (j as f64, i as f64 - 30.0);
            let bowl = 25.0 * (1.0 - (x - 50.0).hypot(y) / 12.0).max(0.0);
            if j < 5 || grid.is_edge(i, j) {
                -50.0
            } else {
                20.0 + x + 0.5 * y.abs() - bowl
            }
        });
        let flow = flow(&grid, &z);
        (grid, z, flow)
    }

    fn flow(grid: &Grid, z: &[f64]) -> Flow {
        Flow::balanced(grid, z, &vec![0.3; z.len()], |_| 0.0)
    }

    #[test]
    fn mist_only_feeds_the_dry_coast_near_a_river() {
        let mut rain = [vec![0.1; 4], vec![0.3; 4]];
        rain[0][3] = 2.0;
        rain[1][3] = 2.0;
        let before = rain.clone();
        // A mouth, a coast without a river, the inland, and a wet mouth.
        mist(
            &mut rain,
            &[1.0, 1.0, 0.3, 1.0],
            &[1.0, 0.0, 1.0, 1.0],
            &[0.0; 4],
            &[25.0; 4],
        );
        assert!(rain[0][0] > 1.5 * before[0][0]);
        assert!((rain[1][0] / rain[0][0] - 3.0).abs() < 1e-9);
        for c in 1..4 {
            assert_eq!((rain[0][c], rain[1][c]), (before[0][c], before[1][c]));
        }
    }

    #[test]
    fn the_tide_opens_a_low_lagoon_but_not_a_lake() {
        let (grid, z, lake) = valley();
        assert!(inlets(&grid, &z, &lake).is_empty());
        // The same bowl at the level of the sea, behind a low bar.
        let low = each(z.len(), |c| match c % grid.cols {
            _ if z[c] < 0.0 => z[c],
            30..45 if (25..35).contains(&(c / grid.cols)) => -2.0,
            5..30 => 1.0 + 0.002 * (c % grid.cols) as f64,
            _ => z[c] + 5.0,
        });
        let before = flow(&grid, &low);
        let c = 30 * grid.cols + 38;
        assert!(before.routes.lake[c] && !before.routes.sea[c]);
        let mut open = low.clone();
        for (c, height) in inlets(&grid, &low, &before) {
            assert!(height < low[c]);
            open[c] = height;
        }
        assert!(flow(&grid, &open).routes.sea[c]);
    }

    #[test]
    fn a_river_builds_land_in_a_lake_and_still_crosses_it() {
        let (grid, mut z, before) = valley();
        let water = |f: &Flow| f.routes.depth.iter().filter(|&&d| d > SHALLOW).count();
        let built = deltas(&grid, &z, &before);
        assert!(!built.is_empty());
        for &(c, height) in &built {
            let surface = z[c] + before.routes.depth[c];
            assert!(before.routes.lake[c] && height > surface && height < surface + 2.0);
            z[c] = height;
        }
        let after = flow(&grid, &z);
        assert!(water(&after) < water(&before));
        assert!(water(&after) as f64 > 0.85 * water(&before) as f64);
        let mouth = |f: &Flow| f.q.iter().fold(0.0, |a: f64, &b| a.max(b));
        assert!((mouth(&after) / mouth(&before) - 1.0).abs() < 0.02);
        let swamp = swamps(&grid, &z, &after, &built);
        assert!(built.iter().any(|&(c, _)| swamp[c]));
        assert!((0..z.len()).all(|c| !swamp[c] || after.routes.depth[c] <= SHALLOW));
    }

    #[test]
    fn a_lake_dampens_the_air_around_it() {
        let (grid, z, flow) = valley();
        let same = |v: f64| vec![v; z.len()];
        let air = air(
            &grid,
            &z,
            &flow,
            &same(25.0),
            &same(25.0),
            &vec![false; z.len()],
        );
        let row = |j: usize| 30 * grid.cols + j;
        let shore = (50..119)
            .find(|&j| flow.routes.depth[row(j)] <= SHALLOW)
            .unwrap();
        assert_eq!(air.near[row(50)], 1.0);
        assert!(air.near[row(shore)] > air.near[row(shore + 5)]);
        assert!(air.near[row(shore + 5)] > 0.0 && air.near[row(118)] == 0.0);
        assert!(air.rain[row(shore)] > 0.02 && air.rain[row(shore)] < 0.7);
    }
}
