//! Two-dimensional transforms of real grids, and the blur made with them.

use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner, num_complex::Complex64};
use std::f64::consts::PI;
use std::sync::Arc;

pub struct Fourier {
    pub rows: usize,
    pub cols: usize,
    along: Arc<dyn RealToComplex<f64>>,
    back_along: Arc<dyn ComplexToReal<f64>>,
    across: Arc<dyn Fft<f64>>,
    back_across: Arc<dyn Fft<f64>>,
}

/// Half spectrum, one line per east frequency: `[east * rows + north]`.
pub type Spectrum = Vec<Complex64>;

impl Fourier {
    pub fn new(rows: usize, cols: usize) -> Self {
        let (mut real, mut complex) = (RealFftPlanner::new(), FftPlanner::new());
        Fourier {
            rows,
            cols,
            along: real.plan_fft_forward(cols),
            back_along: real.plan_fft_inverse(cols),
            across: complex.plan_fft_forward(rows),
            back_across: complex.plan_fft_inverse(rows),
        }
    }

    /// Weights of a filter, from cycles per cell to the east and to the north.
    pub fn filter(&self, f: impl Fn(f64, f64) -> f64 + Sync) -> Vec<f64> {
        let rows = self.rows;
        let mut out = vec![0.0; (self.cols / 2 + 1) * rows];
        out.par_chunks_mut(rows).enumerate().for_each(|(k, line)| {
            for (l, v) in line.iter_mut().enumerate() {
                let north = if 2 * l < rows {
                    l as f64
                } else {
                    l as f64 - rows as f64
                };
                *v = f(k as f64 / self.cols as f64, north / rows as f64);
            }
        });
        out
    }

    pub fn forward(&self, z: &[f64]) -> Spectrum {
        assert_eq!(z.len(), self.rows * self.cols);
        let half = self.cols / 2 + 1;
        let mut lines = vec![Complex64::default(); self.rows * half];
        lines
            .par_chunks_mut(half)
            .zip(z.par_chunks(self.cols))
            .for_each(|(out, row)| {
                self.along.process(&mut row.to_vec(), out).unwrap();
            });
        let mut out = transpose(&lines, self.rows, half);
        out.par_chunks_mut(self.rows)
            .for_each(|line| self.across.process(line));
        out
    }

    pub fn inverse(&self, mut spectrum: Spectrum) -> Vec<f64> {
        let half = self.cols / 2 + 1;
        spectrum
            .par_chunks_mut(self.rows)
            .for_each(|line| self.back_across.process(line));
        let mut lines = transpose(&spectrum, half, self.rows);
        let scale = 1.0 / (self.rows * self.cols) as f64;
        let mut out = vec![0.0; self.rows * self.cols];
        out.par_chunks_mut(self.cols)
            .zip(lines.par_chunks_mut(half))
            .for_each(|(row, line)| {
                // A real signal has no imaginary part there. Rounding leaves some.
                line[0].im = 0.0;
                if self.cols % 2 == 0 {
                    line[half - 1].im = 0.0;
                }
                self.back_along.process(line, row).unwrap();
                row.iter_mut().for_each(|v| *v *= scale);
            });
        out
    }

    pub fn apply(&self, z: &[f64], filter: &[f64]) -> Vec<f64> {
        self.shaped(&self.forward(z), filter)
    }

    /// The field of a spectrum once filtered.
    pub fn shaped(&self, spectrum: &Spectrum, filter: &[f64]) -> Vec<f64> {
        let pairs = spectrum.par_iter().zip(filter).with_min_len(4096);
        self.inverse(pairs.map(|(v, f)| v * f).collect())
    }
}

fn transpose(a: &[Complex64], rows: usize, cols: usize) -> Vec<Complex64> {
    const BLOCK: usize = 16;
    let mut out = vec![Complex64::default(); a.len()];
    out.par_chunks_mut(rows * BLOCK)
        .enumerate()
        .for_each(|(b, part)| {
            for i0 in (0..rows).step_by(BLOCK) {
                for (k, line) in part.chunks_mut(rows).enumerate() {
                    for i in i0..(i0 + BLOCK).min(rows) {
                        line[i] = a[i * cols + b * BLOCK + k];
                    }
                }
            }
        });
    out
}

/// Gaussian blur. `scale` is the standard deviation in cells.
pub fn blur(z: &[f64], cols: usize, scale: f64) -> Vec<f64> {
    let rows = z.len() / cols;
    // Mirrored margins, or opposite coasts would reach each other.
    let pad = 4.max((3.0 * scale) as usize);
    let mirror = |i: usize, n: usize| {
        let i = i as isize - pad as isize;
        let last = n as isize - 1;
        (last - (last - i.abs()).abs()) as usize
    };
    let (wide, high) = (cols + 2 * pad, rows + 2 * pad);
    let mut padded = Vec::with_capacity(wide * high);
    for i in 0..high {
        let row = mirror(i, rows) * cols;
        padded.extend((0..wide).map(|j| z[row + mirror(j, cols)]));
    }
    let fourier = Fourier::new(high, wide);
    let strength = -2.0 * PI * PI * scale * scale;
    let smooth = fourier.apply(
        &padded,
        &fourier.filter(|x, y| (strength * (x * x + y * y)).exp()),
    );
    let mut out = Vec::with_capacity(z.len());
    for i in 0..rows {
        out.extend_from_slice(&smooth[(i + pad) * wide + pad..][..cols]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_what_went_in() {
        for (rows, cols) in [(12, 9), (15, 16)] {
            let z: Vec<f64> = (0..rows * cols).map(|i| ((i * 37) % 101) as f64).collect();
            let f = Fourier::new(rows, cols);
            for (a, b) in f.inverse(f.forward(&z)).iter().zip(&z) {
                assert!((a - b).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn blur_keeps_a_flat_grid_and_spreads_a_peak() {
        assert!(
            blur(&[3.0; 600], 20, 2.5)
                .iter()
                .all(|v| (v - 3.0).abs() < 1e-10)
        );
        let mut z = vec![0.0; 900];
        z[15 * 30 + 15] = 1.0;
        let out = blur(&z, 30, 2.0);
        assert!((out.iter().sum::<f64>() - 1.0).abs() < 1e-3);
        assert!((out[15 * 30 + 15] - 1.0 / (2.0 * PI * 4.0)).abs() < 1e-4);
    }
}
