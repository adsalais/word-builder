//! Whole numbers written in few bits, as most of them are small.

#[derive(Default)]
pub struct Bits {
    bytes: Vec<u8>,
    room: u64,
    count: u32,
}

/// Length that tells that all numbers are zero, and the one before the longest.
const ZEROS: u32 = 15;
/// Ones that announce a number written in full.
const LONG: u32 = 20;

impl Bits {
    /// The lowest `bits` of a value that has no others.
    pub fn push(&mut self, value: u32, bits: u32) {
        self.room |= (value as u64) << self.count;
        self.count += bits;
        while self.count >= 8 {
            self.bytes.push(self.room as u8);
            self.room >>= 8;
            self.count -= 8;
        }
    }

    /// Numbers that are about as large as each other. Their low bits are written as they
    /// are, and the rest as that many ones.
    pub fn numbers(&mut self, numbers: &[i32]) {
        // Small numbers of both signs become small numbers without one.
        let fold = |v: &i32| ((v << 1) ^ (v >> 31)) as u32;
        if numbers.iter().all(|v| *v == 0) {
            return self.push(ZEROS, 4);
        }
        let cost = |low: u32| -> u32 {
            let one = |v| match fold(v) >> low {
                high if high < LONG => high + 1 + low,
                _ => LONG + 32,
            };
            numbers.iter().map(one).sum()
        };
        let low = (0..ZEROS)
            .min_by_key(|&low| cost(low))
            .expect("some length");
        self.push(low, 4);
        for v in numbers.iter().map(fold) {
            if v >> low < LONG {
                self.push((1 << (v >> low)) - 1, (v >> low) + 1);
                self.push(v & ((1 << low) - 1), low);
            } else {
                self.push((1 << LONG) - 1, LONG);
                self.push(v, 32);
            }
        }
    }

    pub fn end(mut self) -> Vec<u8> {
        if self.count > 0 {
            self.bytes.push(self.room as u8);
        }
        self.bytes
    }
}

pub struct Reader<'a> {
    bytes: &'a [u8],
    room: u64,
    count: u32,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Reader {
            bytes,
            room: 0,
            count: 0,
        }
    }

    /// Zeros once all is read.
    pub fn take(&mut self, bits: u32) -> u32 {
        while self.count < bits {
            let first = self.bytes.split_first();
            let (first, rest) = first.map_or((0, &[][..]), |v| (*v.0, v.1));
            self.bytes = rest;
            self.room |= (first as u64) << self.count;
            self.count += 8;
        }
        let value = self.room & ((1 << bits) - 1);
        self.room >>= bits;
        self.count -= bits;
        value as u32
    }

    pub fn numbers(&mut self, out: &mut [i32]) {
        let low = self.take(4);
        if low == ZEROS {
            return out.fill(0);
        }
        for out in out {
            let mut high = 0;
            while high < LONG && self.take(1) == 1 {
                high += 1;
            }
            let v = if high == LONG {
                self.take(32)
            } else {
                high << low | self.take(low)
            };
            *out = (v >> 1) as i32 ^ -((v & 1) as i32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_of_any_size_come_back() {
        let lists = [
            vec![0; 7],
            vec![i32::MIN, i32::MAX, 0, -1, 1],
            (0..64).map(|k| (k - 30) * 5).collect(),
            Vec::new(),
            vec![100_000; 3],
        ];
        let mut out = Bits::default();
        for list in &lists {
            out.numbers(list);
            out.push(5, 3);
        }
        let bytes = out.end();
        let mut from = Reader::new(&bytes);
        for list in &lists {
            let mut back = vec![9; list.len()];
            from.numbers(&mut back);
            assert_eq!(&back, list);
            assert_eq!(from.take(3), 5);
        }
    }
}
