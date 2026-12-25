//! The random numbers of numpy (SeedSequence and PCG64), bit for bit.
//!
//! The same seed then draws the same numbers as in the Python prototype, so
//! that a process can be compared between the two.

const MULTIPLIER: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

pub struct Random {
    state: u128,
    increment: u128,
}

impl Random {
    /// `default_rng([a, b, ...])`.
    pub fn new(keys: &[u64]) -> Self {
        let words = seed_words(keys);
        let pair = |i: usize| ((words[i] as u128) << 64) | words[i + 1] as u128;
        let mut out = Random {
            state: 0,
            increment: (pair(2) << 1) | 1,
        };
        out.step();
        out.state = out.state.wrapping_add(pair(0));
        out.step();
        out
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(self.increment);
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        self.step();
        let mixed = (self.state >> 64) as u64 ^ self.state as u64;
        let bits = mixed.rotate_right((self.state >> 122) as u32);
        (bits >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    /// Index drawn with the given weights.
    pub fn choice(&mut self, weights: &[f64]) -> usize {
        let mut sums = Vec::with_capacity(weights.len());
        let mut total = 0.0;
        for w in weights {
            total += w;
            sums.push(total);
        }
        let u = self.unit();
        sums.iter()
            .position(|v| v / total > u)
            .unwrap_or(weights.len() - 1)
    }
}

fn seed_words(keys: &[u64]) -> [u64; 4] {
    let mut entropy = Vec::new();
    for &k in keys {
        entropy.push(k as u32);
        if k >> 32 != 0 {
            entropy.push((k >> 32) as u32);
        }
    }
    let mut constant = 0x43b0_d7e5u32;
    let mut hash = |v: u32| {
        let mut v = v ^ constant;
        constant = constant.wrapping_mul(0x931e_8875);
        v = v.wrapping_mul(constant);
        v ^ (v >> 16)
    };
    let mix = |x: u32, y: u32| {
        let v = x
            .wrapping_mul(0xca01_f9dd)
            .wrapping_sub(y.wrapping_mul(0x4973_f715));
        v ^ (v >> 16)
    };
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hash(entropy.get(i).copied().unwrap_or(0));
    }
    for from in 0..4 {
        for to in 0..4 {
            if from != to {
                pool[to] = mix(pool[to], hash(pool[from]));
            }
        }
    }
    for &word in entropy.iter().skip(4) {
        for p in &mut pool {
            *p = mix(*p, hash(word));
        }
    }
    let mut constant = 0x8b51_f9ddu32;
    let mut half = [0u32; 8];
    for (i, out) in half.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ constant;
        constant = constant.wrapping_mul(0x58f3_8ded);
        v = v.wrapping_mul(constant);
        *out = v ^ (v >> 16);
    }
    std::array::from_fn(|i| half[2 * i] as u64 | (half[2 * i + 1] as u64) << 32)
}

/// Uniform number in [0, 1) named by a place, the same in every tile.
pub fn draw(seed: u64, name: &str, x: i64, y: i64) -> f64 {
    use sha2::{Digest, Sha256};
    let hash = Sha256::digest(format!("{seed}/{name}/{x}/{y}"));
    u32::from_be_bytes([hash[0], hash[1], hash[2], hash[3]]) as f64 / (1u64 << 32) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    // Values printed by numpy 1.26.4.
    #[test]
    fn same_numbers_as_numpy() {
        let mut r = Random::new(&[42, 998, 7]);
        let bits = |v: f64, exponent: i32| (v * 2f64.powi(52 - exponent)) as u64;
        assert_eq!(bits(r.unit(), -2), 0x16c662ff536cc8);
        assert_eq!(bits(r.unit(), -1), 0x15a62d9949d1d5);
        assert_eq!(bits(r.unit(), -8), 0x133a49fdcb3100);
        assert_eq!(bits(r.uniform(2.0, 5.0), 1), 0x14fc605709de0b);
        assert_eq!(bits(Random::new(&[42]).unit(), -1), 0x18c43f79a2db24);
        // A seed over 32 bits spans two words.
        assert_eq!(
            bits(Random::new(&[(1 << 40) + 5, 170]).unit(), -2),
            0x1ee320feacdf3a
        );
    }
}
