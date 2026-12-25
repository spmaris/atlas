//! The 64-bit integers of `numpy.random.default_rng(seed)`. The reference draws
//! its Engram hash multipliers from that generator and the checkpoint does not
//! store them, so the same stream has to be produced here: a seed sequence
//! expands the seed to 256 bits, which start a PCG64 generator.

const POOL_WORDS: usize = 4;
const PCG64_MULTIPLIER: u128 = 47_026_247_687_942_121_848_144_207_491_837_523_525;

/// The running hash of NumPy's seed sequence.
struct SeedHash {
    state: u32,
    step: u32,
}

impl SeedHash {
    fn absorb(&mut self, word: u32) -> u32 {
        let mixed = word ^ self.state;
        self.state = self.state.wrapping_mul(self.step);
        fold(mixed.wrapping_mul(self.state))
    }
}

const fn fold(word: u32) -> u32 {
    word ^ (word >> 16)
}

/// Expands `seed` to the generator's initial state and stream number.
fn expand_seed(seed: u64) -> (u128, u128) {
    let mut entropy = SeedHash {
        state: 0x43b0_d7e5,
        step: 0x931e_8875,
    };
    let mut pool = [0_u32; POOL_WORDS];
    // A seed below 2^64 has two words; the rest of the pool absorbs zeros.
    for (word, slot) in [seed as u32, (seed >> 32) as u32, 0, 0]
        .into_iter()
        .zip(&mut pool)
    {
        *slot = entropy.absorb(word);
    }
    for source in 0..POOL_WORDS {
        for target in (0..POOL_WORDS).filter(|target| *target != source) {
            let absorbed = entropy.absorb(pool[source]);
            let left = pool[target].wrapping_mul(0xca01_f9dd);
            pool[target] = fold(left.wrapping_sub(absorbed.wrapping_mul(0x4973_f715)));
        }
    }
    let mut output = SeedHash {
        state: 0x8b51_f9dd,
        step: 0x58f3_8ded,
    };
    // Eight output words cycle over the pool. Each pair is one 64-bit word, low
    // half first; each pair of those is one 128-bit number, high half first.
    let mut quarter = |first: usize| {
        let low = u128::from(output.absorb(pool[first % POOL_WORDS]));
        let high = u128::from(output.absorb(pool[(first + 1) % POOL_WORDS]));
        (high << 32) | low
    };
    let state = (quarter(0) << 64) | quarter(2);
    let stream = (quarter(4) << 64) | quarter(6);
    (state, stream)
}

/// PCG64 with the XSL-RR output, NumPy's default bit generator.
pub(crate) struct NumpyGenerator {
    state: u128,
    increment: u128,
}

impl NumpyGenerator {
    pub(crate) fn new(seed: u64) -> Self {
        let (initial, stream) = expand_seed(seed);
        let increment = (stream << 1) | 1;
        let mut generator = Self {
            state: increment.wrapping_add(initial),
            increment,
        };
        generator.step();
        generator
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG64_MULTIPLIER)
            .wrapping_add(self.increment);
    }

    fn next_word(&mut self) -> u64 {
        self.step();
        let [high, low] = [(self.state >> 64) as u64, self.state as u64];
        (high ^ low).rotate_right((high >> 58) as u32)
    }

    /// `integers(0, bound)` as 64-bit integers. NumPy draws 32-bit words for
    /// bounds up to 2^32, which this does not reproduce: `None` there.
    pub(crate) fn below(&mut self, bound: u64) -> Option<u64> {
        if bound <= 1 << 32 {
            return None;
        }
        // Lemire's method: the high half of the product is uniform once low
        // halves under 2^64 mod bound are drawn again.
        let rejected = bound.wrapping_neg() % bound;
        loop {
            let product = u128::from(self.next_word()) * u128::from(bound);
            if product as u64 >= rejected {
                return Some((product >> 64) as u64);
            }
        }
    }
}
