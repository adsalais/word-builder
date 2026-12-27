//! Where two chunks that were carved apart are joined. Both carved the strip where they
//! meet, and agree on nearly all of it: the join winds through the places where they do.
//! Nothing is blended, so each cell keeps the shape that the erosion gave it.

use rayon::prelude::*;

/// Best way along a strip of `long` rows of `wide` cells: in each row, the first cell
/// that comes from the second chunk, 1 to `wide - 1`. `apart` tells how far the chunks
/// are from each other on a cell.
pub fn way(wide: usize, long: usize, apart: impl Fn(usize, usize) -> f32 + Sync) -> Vec<usize> {
    // Squares: one high step is worse than many low ones. All else equal, the middle.
    let cost: Vec<f32> = (0..wide * long)
        .into_par_iter()
        .map(|c| {
            let (i, j) = (c / wide, c % wide);
            if j == 0 {
                return f32::INFINITY;
            }
            let [here, before] = [j, j - 1].map(|j| apart(i, j).powi(2));
            here + before + 1e-7 * (j as f32 - wide as f32 / 2.0).abs()
        })
        .collect();
    let mut sum = cost[..wide].to_vec();
    let mut from = vec![0i8; wide * long];
    for i in 1..long {
        let last = sum.clone();
        for j in 1..wide {
            // Straight on first, or the way would wander where nothing tells.
            let step = [0i8, -1, 1]
                .into_iter()
                .filter(|s| (1..wide).contains(&j.wrapping_add_signed(*s as isize)))
                .min_by(|a, b| {
                    let at = |s: i8| last[j.wrapping_add_signed(s as isize)];
                    at(*a).total_cmp(&at(*b))
                })
                .expect("straight on");
            from[i * wide + j] = step;
            sum[j] = cost[i * wide + j] + last[j.wrapping_add_signed(step as isize)];
        }
    }
    let end = (1..wide).min_by(|a, b| sum[*a].total_cmp(&sum[*b]));
    let mut j = end.expect("a strip of two cells or more");
    let mut out = vec![j; long];
    for i in (1..long).rev() {
        j = j.wrapping_add_signed(from[i * wide + j] as isize);
        out[i - 1] = j;
    }
    out
}

/// One layer of a row of chunks.
struct Sheet<T> {
    cells: Vec<T>,
    /// What the last chunk carved east of itself, on the strip that the next one shares.
    beyond: Vec<T>,
}

impl<T: Copy + Default + Send + Sync> Sheet<T> {
    fn new(cells: usize) -> Self {
        Sheet {
            cells: vec![T::default(); cells],
            beyond: Vec::new(),
        }
    }
}

/// A row of chunks of the map, from west to east, with the margin south and north of it.
pub struct Row {
    /// Cells on a side of a chunk, and of the margin around.
    side: usize,
    around: usize,
    cols: usize,
    /// Heights in metres: they tell where to join.
    z: Sheet<f32>,
    /// As `world_store::tiles::to_soil` tells it, which fits in 8 bits. Two rows at 41 m are large.
    soil: Sheet<u8>,
    /// Chunks that are there.
    pub here: Vec<bool>,
}

impl Row {
    pub fn new(chunks: usize, side: usize, around: usize) -> Self {
        let cols = chunks * side;
        let cells = cols * (side + 2 * around);
        Row {
            side,
            around,
            cols,
            z: Sheet::new(cells),
            soil: Sheet::new(cells),
            here: vec![false; chunks],
        }
    }

    /// Cells on each side of a border where the join may go. Those near the rim of a
    /// chunk saw less of what is around them.
    fn half(&self) -> usize {
        self.around / 2
    }

    /// Put in the chunk `east`, carved with its margin. Adds the steps that the join
    /// makes in the ground to `steps`.
    pub fn add(&mut self, east: usize, z: &[f32], soil: &[u8], steps: &mut Vec<f32>) {
        let (n, half) = (self.side + 2 * self.around, self.half());
        let (cols, around, first) = (self.cols, self.around, east * self.side);
        let mut way_in = vec![half; n];
        if half > 0 && east > 0 && self.here[east - 1] {
            // The first half of the strip is in the row, the other beyond the last chunk.
            let old = |i: usize, j: usize| match j.checked_sub(half) {
                None => self.z.cells[i * cols + first + j - half],
                Some(j) => self.z.beyond[i * half + j],
            };
            let new = |i: usize, j: usize| z[i * n + around - half + j];
            way_in = way(2 * half, n, |i, j| (old(i, j) - new(i, j)).abs());
            steps.extend((0..n).map(|i| (old(i, way_in[i]) - new(i, way_in[i])).abs()));
        }
        self.put(|row| &mut row.z, east, z, &way_in);
        self.put(|row| &mut row.soil, east, soil, &way_in);
        self.here[east] = true;
    }

    /// Put in one layer of a chunk, from the cell that `way` gives for each row.
    fn put<T: Copy + Send + Sync>(
        &mut self,
        sheet: impl Fn(&mut Row) -> &mut Sheet<T>,
        east: usize,
        from: &[T],
        way: &[usize],
    ) {
        let (n, half) = (self.side + 2 * self.around, self.half());
        let (cols, around, side) = (self.cols, self.around, self.side);
        assert_eq!(from.len(), n * n);
        let Sheet { cells, beyond } = sheet(self);
        for (i, (row, &cut)) in cells.chunks_mut(cols).zip(way).enumerate() {
            let own = &from[i * n + around..][..side];
            row[east * side..][..side].copy_from_slice(own);
            for j in half..cut {
                row[east * side + j - half] = beyond[i * half + j - half];
            }
            for j in cut..half {
                row[east * side + j - half] = from[i * n + around + j - half];
            }
        }
        let rows = (0..n).flat_map(|i| &from[i * n + around + side..][..half]);
        *beyond = rows.copied().collect();
    }

    /// Join the row north of this one.
    pub fn join(&mut self, north: &mut Row, steps: &mut Vec<f32>) {
        let (half, side, cols) = (self.half(), self.side, self.cols);
        let mut first = 0;
        while half > 0 && first < self.here.len() {
            let both = |k: usize| self.here[k] && north.here[k];
            let end = (first..self.here.len()).find(|&k| !both(k));
            let end = end.unwrap_or(self.here.len());
            if end > first {
                // Rows of the strip, from the same place in both.
                let (south_at, north_at) = (self.around + side - half, self.around - half);
                let at = |i: usize, j: usize| i * cols + first * side + j;
                let (a, b) = (&self.z.cells, &north.z.cells);
                let apart =
                    |j: usize, i: usize| (a[at(south_at + i, j)] - b[at(north_at + i, j)]).abs();
                let way = way(2 * half, (end - first) * side, apart);
                steps.extend(way.iter().enumerate().map(|(j, &i)| apart(j, i)));
                for (j, &cut) in way.iter().enumerate() {
                    for i in 0..2 * half {
                        let (s, n) = (at(south_at + i, j), at(north_at + i, j));
                        if i < cut {
                            north.z.cells[n] = self.z.cells[s];
                            north.soil.cells[n] = self.soil.cells[s];
                        } else {
                            self.z.cells[s] = north.z.cells[n];
                            self.soil.cells[s] = north.soil.cells[n];
                        }
                    }
                }
            }
            first = end + 1;
        }
    }

    /// Heights of a chunk without the margin, and its soil.
    pub fn chunk(&self, east: usize) -> (Vec<f32>, Vec<u8>) {
        (
            self.inner(&self.z.cells, east),
            self.inner(&self.soil.cells, east),
        )
    }

    fn inner<T: Copy>(&self, cells: &[T], east: usize) -> Vec<T> {
        let first = |i: usize| (i + self.around) * self.cols + east * self.side;
        let rows = (0..self.side).flat_map(|i| &cells[first(i)..][..self.side]);
        rows.copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_way_goes_round_what_differs() {
        // A bump that only one chunk has covers the middle of the strip.
        let apart = |i: usize, j: usize| {
            if (15..25).contains(&i) && (2..12).contains(&j) {
                5.0
            } else {
                0.0
            }
        };
        let way = way(16, 40, apart);
        assert_eq!((way[0], way[39]), (8, 8));
        assert!((0..40).all(|i| apart(i, way[i]) == 0.0 && apart(i, way[i] - 1) == 0.0));
        assert!(way.windows(2).all(|w| w[0].abs_diff(w[1]) <= 1));
    }

    #[test]
    fn chunks_join_without_a_step() {
        let (side, around) = (40, 16);
        let n = side + 2 * around;
        // The same ground everywhere, but each chunk has a tower of its own on a border.
        let ground = |x: isize, y: isize| (3 * x + 2 * y) as f32;
        let chunk = |east: usize, north: usize, tower: (isize, isize)| -> Vec<f32> {
            (0..n * n)
                .map(|c| {
                    let x = (c % n + east * side) as isize - around as isize;
                    let y = (c / n + north * side) as isize - around as isize;
                    let near = (x - tower.0).abs() < 3 && (y - tower.1).abs() < 3;
                    ground(x, y) + if near { 90.0 } else { 0.0 }
                })
                .collect()
        };
        // Tells for each cell which height it came with.
        let soil = |z: &f32| (*z as i32).rem_euclid(251) as u8;
        let mut steps = Vec::new();
        let mut rows = [0, 1].map(|north| {
            let mut row = Row::new(2, side, around);
            for (east, tower) in [(41, 20), (20, 41)].into_iter().enumerate() {
                let z = chunk(east, north, tower);
                let soil: Vec<u8> = z.iter().map(soil).collect();
                row.add(east, &z, &soil, &mut steps);
            }
            row
        });
        let [south, north] = &mut rows;
        south.join(north, &mut steps);
        assert!(steps.iter().all(|v| *v == 0.0) && steps.len() == 2 * n + 2 * side);
        // A tower is there whole, or not at all.
        for (north, row) in rows.iter().enumerate() {
            for east in 0..2 {
                let (z, back) = row.chunk(east);
                // The soil is joined in the same place.
                assert!(z.iter().map(soil).eq(back));
                for (c, v) in z.iter().enumerate() {
                    let (x, y) = (c % side + east * side, c / side + north * side);
                    let extra = v - ground(x as isize, y as isize);
                    assert!(extra == 0.0 || extra == 90.0);
                }
            }
        }
    }
}
