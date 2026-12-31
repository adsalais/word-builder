//! The ice on the finished ground. The atlas tells how deep it is on cells of 328 m. Laid on the ground of 41 m as deep all over, it showed each
//! bump and gully under it, and looked like snow over rocks. But ice is level where the ground is not: so what is kept is how high its surface
//! stands, even from cell to cell. Valleys fill up to it, and what is higher stands out as rock.

use crate::grid::{Grid, each};
use crate::local::Land;
use crate::noise::Noise;
use crate::streams::{NOWHERE, SNOUT, Ways};

/// How often its surface is evened out.
const EVENED: usize = 3;
/// How much under the ground its surface goes on where it has ended (m), one cell further and beyond.
const ENDS: [f32; 2] = [5.0, 40.0];
/// How high its surface may stand over the land that it ends on, for the root of how far off that is (m): ice flows until it lies so. A steeper rim was a
/// blue wall all round.
const RISES: f32 = 3.6;
/// But this much of it always stays (m), or thin glaciers in steep valleys are gone.
const STAYS: f32 = 60.0;
/// How steep its surface may be: no ice clings to a cliff.
const CLINGS: f32 = 0.7;
/// Cells of the atlas from its rim on that have to keep to that.
const RIM: isize = 9;
/// Less than this is none (m).
const LEAST: f32 = 1.5;

/// How far a lake before a glacier goes, for the root of the ice above it (cells for each km), and at the most.
const LAKE: [f64; 2] = [0.45, 7.0];
/// How much lower and higher the ground that it takes may be than where the ice ends (m): on a steep slope there is none.
const LEVEL: [f32; 2] = [14.0, 45.0];
/// Its cells at the least, or there is no lake.
const CELLS: usize = 3;

/// The lakes that glaciers end in: old ice has dug a hollow there. Gives the ground, the depth of the water, and which cells are such lakes. They lie lower than all land
/// round them, so nothing has to dam them, and `Ways` lets a river out of each.
pub(crate) fn thaw(land: &Land, ice: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
    let grid = &land.grid;
    let cells = ice.len();
    let mut z: Vec<f32> = (0..cells).map(|c| land.ground(c).0).collect();
    let mut water: Vec<f32> = (0..cells).map(|c| if land.wet[c] && !land.sea[c] { land.top[c] - z[c] } else { 0.0 }).collect();
    let mut thawed = vec![false; cells];
    let ways = Ways::new(land, ice, &[]);
    let dry = |c: usize| !land.wet[c] && ice[c] <= 0.0;
    // Where ice ends on land, the largest glaciers first.
    let mut ends: Vec<(usize, f32)> = (0..cells).filter(|&c| ice[c] > 0.0 && ways.melts[c] >= SNOUT && ways.next[c] != NOWHERE).map(|c| (ways.next[c] as usize, ways.melts[c])).filter(|v| dry(v.0)).collect();
    ends.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    for (end, melts) in ends {
        let far = (LAKE[0] * (melts as f64).sqrt() + 1.2).min(LAKE[1]);
        let place = |c: usize| [(c % grid.cols) as f64, (c / grid.cols) as f64];
        let own = place(end);
        // (Its shores are not a circle.)
        let within = |c: usize| {
            let [x, y] = place(c);
            (x - own[0]).hypot(y - own[1]) <= far * (0.75 + 0.25 * ((c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 60) as f64 / 15.0)
        };
        // (Not beside another lake, whose water stands at another height.)
        let fits = |c: usize| dry(c) && !thawed[c] && grid.sides(c).all(|(_, n)| !land.wet[n] && !thawed[n]) && (-LEVEL[0]..LEVEL[1]).contains(&(land.top[c] - land.top[end]));
        if !fits(end) {
            continue;
        }
        let mut lake = vec![end];
        let mut k = 0;
        while k < lake.len() {
            for (_, n) in grid.sides(lake[k]) {
                if !lake.contains(&n) && within(n) && fits(n) {
                    lake.push(n);
                }
            }
            k += 1;
        }
        if lake.len() < CELLS {
            continue;
        }
        let round = lake.iter().flat_map(|&c| grid.sides(c)).map(|v| v.1).filter(|n| !lake.contains(n));
        let level = round.map(|n| land.top[n]).chain(lake.iter().map(|&c| land.top[c])).fold(f32::MAX, f32::min) - 1.0;
        for &c in &lake {
            // (Shallow by its shores, deep in the middle and where the ice stands.)
            let shores = grid.sides(c).filter(|(_, n)| !lake.contains(n) && ice[*n] <= 0.0).count() as f32;
            let deep = 30.0 - 3.0 * shores;
            (z[c], water[c], thawed[c]) = (level - deep, deep, true);
        }
    }
    (z, water, thawed)
}

pub struct Sheet {
    grid: Grid,
    /// How high the surface would stand on each cell of the atlas (m).
    top: Vec<f32>,
    /// Where there is ice (1), and where it stands in water as a cliff.
    there: Vec<bool>,
    cliff: Vec<bool>,
    ragged: [Noise; 2],
}

impl Sheet {
    pub fn new(land: &Land, ice: &[f32]) -> Sheet {
        let grid = land.grid;
        let there: Vec<bool> = ice.iter().map(|&v| v > 0.0).collect();
        let ground = |c: usize| land.ground(c).0;
        let mut top: Vec<f32> = each(ice.len(), |c| ground(c) + ice[c]);
        let even = |top: Vec<f32>| {
            (0..EVENED).fold(top, |top, _| each(ice.len(), |c| {
                if !there[c] {
                    return top[c];
                }
                let (mut sum, mut all) = (4.0 * top[c], 4.0);
                for (k, n) in grid.sides(c).filter(|&(_, n)| there[n]) {
                    let weight = if grid.reach(k) > grid.h { 1.0 } else { 2.0 };
                    (sum, all) = (sum + weight * top[n], all + weight);
                }
                sum / all
            }))
        };
        top = even(top);
        let wet = |c: usize| land.water(c).is_some();
        let edge: Vec<bool> = each(ice.len(), |c| !there[c] && !wet(c) && grid.sides(c).any(|(_, n)| there[n]));
        let top: Vec<f32> = each(ice.len(), |c| {
            if !there[c] {
                return top[c];
            }
            let (i, j) = ((c / grid.cols) as isize, (c % grid.cols) as isize);
            let mut most = top[c];
            for a in (i - RIM).max(0)..=(i + RIM).min(grid.rows as isize - 1) {
                for b in (j - RIM).max(0)..=(j + RIM).min(grid.cols as isize - 1) {
                    let n = a as usize * grid.cols + b as usize;
                    if edge[n] {
                        let far = (((a - i).pow(2) + (b - j).pow(2)) as f32).sqrt() * grid.h as f32;
                        // (Less and less of a limit toward the end of that: cut off there, it left steps along squares of 6 km.)
                        let left = 1.0 - (far / (RIM as f32 * grid.h as f32)).powi(2);
                        if left > 0.0 {
                            most = most.min(ground(n) + RISES * far.sqrt() / left);
                        }
                    }
                }
            }
            most.max(top[c].min(ground(c) + STAYS))
        });
        let top = (0..6).fold(even(top), |top, _| each(ice.len(), |c| {
            if !there[c] {
                return top[c];
            }
            grid.sides(c).filter(|&(_, n)| there[n]).map(|(k, n)| top[n] + CLINGS * grid.reach(k) as f32).fold(top[c], f32::min)
        }));
        // (Round again where one limit gave way to another.)
        let top = even(even(top));
        // Past its edge: against a slope it goes on level into it, down a valley it ends on the ground, in a lake or the sea it breaks off.
        let beside = |c: usize| {
            let (sum, count) = grid.sides(c).filter(|&(_, n)| there[n]).fold((0.0, 0.0), |(s, k), (_, n)| (s + top[n], k + 1.0));
            (count > 0.0).then_some(sum / count)
        };
        let past = each(ice.len(), |c| match beside(c) {
            _ if there[c] => top[c],
            Some(level) if wet(c) => level,
            Some(level) => level.min(ground(c) - ENDS[0]),
            None => ground(c) - ENDS[1],
        });
        let cliff = each(ice.len(), |c| !there[c] && wet(c));
        Sheet { grid, top: past, there, cliff, ragged: [Noise::new(42, 61, 260.0), Noise::new(42, 62, 90.0)] }
    }

    /// How high the surface stands at a place, in cells of the atlas. (Straight from cell to cell, it had creases along them.)
    fn level(&self, place: (f64, f64)) -> f32 {
        let of = |v: f64, n: usize| {
            let v = v.clamp(1.0, n as f64 - 1.001);
            let f = (v - v.floor()) as f32;
            (v as usize, [0.5 * (1.0 - f) * (1.0 - f), 0.5 + f * (1.0 - f), 0.5 * f * f])
        };
        let ((j, across), (i, up)) = (of(place.0, self.grid.cols - 1), of(place.1, self.grid.rows - 1));
        (0..9).map(|k| across[k % 3] * up[k / 3] * self.top[(i + k / 3 - 1) * self.grid.cols + j + k % 3 - 1]).sum()
    }

    /// How deep the ice lies (m) on `n` by `n` cells, `times` to one of the atlas, from the cell `from` of that on. `z`: their ground.
    pub fn depths(&self, from: (usize, usize), n: usize, times: usize, z: &[f32]) -> Vec<f32> {
        let at = |k: usize, from: usize| (k as f64 + 0.5) / times as f64 + from as f64;
        each(n * n, |c| {
            let place = (at(c % n, from.0), at(c / n, from.1));
            let own = place.1 as usize * self.grid.cols + place.0 as usize;
            if !self.there[own] && self.grid.sides(own).all(|(_, k)| !self.there[k]) {
                return 0.0;
            }
            let [there, cliff] = self.grid.between(|k| [self.there[k] as u8 as f64, self.cliff[k] as u8 as f64], place);
            let top = self.level(place);
            let (x, y) = (place.0 * self.grid.h, place.1 * self.grid.h);
            let ragged = 0.22 * self.ragged[0].at(x, y) + 0.12 * self.ragged[1].at(x, y);
            if there <= 0.0 || cliff > 0.02 && there + ragged < 0.5 {
                return 0.0;
            }
            let deep = top - z[c];
            if deep < LEAST { 0.0 } else { deep }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ice_lies_evener_than_its_ground_and_ends_low() {
        let land = crate::local::tests::land(128, 128);
        let cols = land.grid.cols;
        // A square of ice, 200 m deep, in the north of the land.
        let inside = |c: usize| (80..104).contains(&(c / cols)) && (50..74).contains(&(c % cols));
        let ice: Vec<f32> = (0..128 * 128).map(|c| if inside(c) { 200.0 } else { 0.0 }).collect();
        let sheet = Sheet::new(&land, &ice);
        let (n, times) = (256, 8);
        let from = (46, 76);
        // Its ground has bumps of 8 m that the atlas does not know.
        let bump = |c: usize| if (c % n / 3 + c / n / 3) % 2 == 0 { 8.0 } else { 0.0 };
        let z: Vec<f32> = (0..n * n).map(|c| {
            let place = ((c % n) as f64 / times as f64 + from.0 as f64, (c / n) as f64 / times as f64 + from.1 as f64);
            land.grid.between(|k| [land.ground(k).0 as f64, 0.0, 0.0], place)[0] as f32 + bump(c)
        }).collect();
        let deep = sheet.depths(from, n, times, &z);
        assert!(deep.iter().all(|&d| d == 0.0 || d >= LEAST));
        // (In its middle the bumps are all in the depth, none in the surface.)
        let c = 128 * n + 128;
        assert!(deep[c] > 100.0);
        let top = |c: usize| z[c] + deep[c];
        assert!((0..12).all(|k| (top(c + k + 1) - top(c + k)).abs() < 5.0));
        // No wall round it: near the rim it is far thinner than the atlas says.
        let rim = |k: usize| 128 * n + (50 - from.0) * times + k;
        assert!((0..8).all(|k| deep[rim(k)] < 110.0), "{:?}", (0..8).map(|k| deep[rim(k)]).collect::<Vec<_>>());
        // And far from it there is none.
        assert!(deep[..n].iter().all(|&d| d == 0.0));
    }
    #[test]
    fn a_glacier_on_low_ground_ends_in_a_lake_with_a_river() {
        let land = crate::local::tests::land(128, 128);
        let cols = land.grid.cols;
        let ice: Vec<f32> = (0..128 * 128).map(|c| if (75..95).contains(&(c / cols)) && (40..80).contains(&(c % cols)) { 150.0 } else { 0.0 }).collect();
        let (z, water, thawed) = thaw(&land, &ice);
        let lakes: Vec<usize> = (0..thawed.len()).filter(|&c| thawed[c]).collect();
        assert!(lakes.len() >= CELLS, "{} cells", lakes.len());
        for &c in &lakes {
            assert!(ice[c] == 0.0 && water[c] > 0.5);
            // (Nothing beside it is lower than its water.)
            assert!(land.grid.sides(c).all(|(_, n)| thawed[n] || z[n] >= z[c] + water[c]));
        }
        assert!((0..z.len()).filter(|&c| !thawed[c]).all(|c| z[c] == land.ground(c).0));
        // Some river comes out of it.
        let land = land.with_lakes(z, water, thawed);
        let ways = Ways::new(&land, &ice, &[]);
        assert!((0..ice.len()).any(|c| ways.river(c) && land.grid.sides(c).any(|(_, n)| land.thawed[n] && ways.next[n] == c as u32)));
    }
}
