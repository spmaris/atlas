//! `numpy.random.default_rng(seed).integers(0, high, dtype=int64)` for bounds
//! above 2^32: SeedSequence, PCG64 (XSL-RR) and the multiply-shift bounded
//! draw. The Engram hash multipliers come from this generator and are not in
//! the checkpoint.

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_LEFT: u32 = 0xca01_f9dd;
const MIX_RIGHT: u32 = 0x4973_f715;
const POOL: usize = 4;
const PCG_MULTIPLIER: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

struct HashMix {
    constant: u32,
    multiplier: u32,
}

impl HashMix {
    fn mix(&mut self, value: u32) -> u32 {
        let value = value ^ self.constant;
        self.constant = self.constant.wrapping_mul(self.multiplier);
        let value = value.wrapping_mul(self.constant);
        value ^ (value >> 16)
    }
}

/// Eight 32-bit state words of a `SeedSequence` with a seed below 2^64.
fn seed_words(seed: u64) -> [u32; 8] {
    // Missing entropy words count as zero, so two words cover every seed.
    let entropy = [seed as u32, (seed >> 32) as u32, 0, 0];
    let mut hash = HashMix {
        constant: INIT_A,
        multiplier: MULT_A,
    };
    let mut pool = entropy.map(|word| hash.mix(word));
    for from in 0..POOL {
        for to in 0..POOL {
            if from != to {
                let mixed = hash.mix(pool[from]);
                let value = MIX_LEFT
                    .wrapping_mul(pool[to])
                    .wrapping_sub(MIX_RIGHT.wrapping_mul(mixed));
                pool[to] = value ^ (value >> 16);
            }
        }
    }
    let mut hash = HashMix {
        constant: INIT_B,
        multiplier: MULT_B,
    };
    let mut words = [0_u32; 8];
    for (index, word) in words.iter_mut().enumerate() {
        *word = hash.mix(pool[index % POOL]);
    }
    words
}

pub struct NumpyPcg64 {
    state: u128,
    increment: u128,
}

impl NumpyPcg64 {
    pub fn new(seed: u64) -> Self {
        let words = seed_words(seed);
        let long =
            |index: usize| u128::from(words[2 * index]) | (u128::from(words[2 * index + 1]) << 32);
        let start = (long(0) << 64) | long(1);
        let sequence = (long(2) << 64) | long(3);
        let mut rng = Self {
            state: 0,
            increment: (sequence << 1) | 1,
        };
        rng.advance();
        rng.state = rng.state.wrapping_add(start);
        rng.advance();
        rng
    }

    fn advance(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_MULTIPLIER)
            .wrapping_add(self.increment);
    }

    fn next_u64(&mut self) -> u64 {
        self.advance();
        let folded = (self.state >> 64) as u64 ^ self.state as u64;
        folded.rotate_right((self.state >> 122) as u32)
    }

    /// A draw from `0..high`. Only for `high > 2^32`: NumPy uses a different
    /// stream of 32-bit draws below that.
    pub fn below(&mut self, high: u64) -> u64 {
        let mut product = u128::from(self.next_u64()) * u128::from(high);
        if (product as u64) < high {
            let threshold = high.wrapping_neg() % high;
            while (product as u64) < threshold {
                product = u128::from(self.next_u64()) * u128::from(high);
            }
        }
        (product >> 64) as u64
    }
}
