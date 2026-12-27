//! Several conversations taking turns on one runtime with parking, shared by the
//! CPU and ROCm tests: each turn equals the same turn of that conversation alone
//! on a runtime of its own with reuse, which nothing interrupts.

use atlas_backend::ModelBackend;
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{GenerationOutcome, GenerationRequest, Runtime};
use atlas_testkit::ok;

pub const CAPACITY: u64 = 64;

/// How a conversation's next prompt follows from its last turn; the number is
/// how many new tokens it adds.
#[derive(Clone, Copy, Debug)]
pub enum Turn {
    /// The last prompt and the whole reply: goes on at the end.
    Extend(usize),
    /// The last prompt and another reply: goes on at the mark.
    Reword(usize),
}

/// One conversation and its undisturbed twin.
pub struct Conversation<B: ModelBackend> {
    alone: Runtime<B>,
    pub prompt: Vec<u64>,
    reply: Vec<u64>,
    seed: u64,
    vocabulary: u64,
    new_tokens: u64,
}

pub fn request(prompt: &[u64], new_tokens: u64) -> GenerationRequest {
    GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        prompt.iter().map(|id| TokenId::new(*id)).collect(),
        new_tokens,
    )
    .with_logits_digests(true)
}

impl<B: ModelBackend> Conversation<B> {
    /// Conversations of different `seed`s differ from the first token on.
    pub fn new(
        alone: Runtime<B>,
        seed: u64,
        first: usize,
        vocabulary: u64,
        new_tokens: u64,
    ) -> Self {
        let mut one = Self {
            alone,
            prompt: vec![seed],
            reply: Vec::new(),
            seed,
            vocabulary,
            new_tokens,
        };
        one.add(first - 1);
        one
    }

    fn add(&mut self, count: usize) {
        for _ in 0..count {
            let at = self.prompt.len() as u64;
            self.prompt
                .push((self.seed * 7 + at * 5 + 3) % self.vocabulary);
        }
    }

    pub fn follow(&mut self, turn: Turn) {
        let (reply, extra) = match turn {
            Turn::Extend(extra) => (self.reply.clone(), extra),
            Turn::Reword(extra) => (vec![(self.reply[0] + 1) % self.vocabulary], extra),
        };
        self.prompt.extend(reply);
        self.add(extra);
    }

    /// Runs the current prompt on `shared` and alone; both must agree in tokens
    /// and in every logit. Returns the prompt tokens each of them reused.
    pub fn check(&mut self, shared: &mut Runtime<B>) -> (u64, u64) {
        let got = ok(shared.generate(request(&self.prompt, self.new_tokens)));
        let alone = ok(self.alone.generate(request(&self.prompt, self.new_tokens)));
        assert_same(&got, &alone);
        self.reply = got.tokens().iter().map(|token| token.value()).collect();
        (got.reused_prompt_tokens(), alone.reused_prompt_tokens())
    }
}

pub fn assert_same(got: &GenerationOutcome, want: &GenerationOutcome) {
    assert_eq!(got.tokens(), want.tokens());
    assert_eq!(got.steps().len(), want.steps().len());
    for (index, (a, b)) in got.steps().iter().zip(want.steps()).enumerate() {
        assert!(a.logits_digest().is_some());
        assert_eq!(a.logits_digest(), b.logits_digest(), "step {index} logits");
    }
}

/// Conversations of the lengths `first` take the turns `order` names, all on one
/// runtime that parks without a limit in reach. Every turn must equal the lone one
/// and reuse as much. Unused rows are filled with NaN after every turn.
pub fn check_turns<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    first: &[usize],
    order: &[(usize, Turn)],
    vocabulary: u64,
) {
    let mut shared = make()
        .with_sequence_reuse(CAPACITY)
        .with_conversation_parking(Some(1 << 40));
    let mut all: Vec<Conversation<B>> = (0_u64..)
        .zip(first)
        .map(|(seed, first)| {
            let alone = make().with_sequence_reuse(CAPACITY);
            Conversation::new(alone, seed + 1, *first, vocabulary, 4)
        })
        .collect();
    let mut begun = vec![false; all.len()];
    for (at, &(which, turn)) in order.iter().enumerate() {
        if std::mem::replace(&mut begun[which], true) {
            all[which].follow(turn);
        }
        let (reused, alone) = all[which].check(&mut shared);
        assert_eq!(reused, alone, "turn {at}: tokens reused");
        ok(shared.poison_spare_rows());
    }
}

/// Orders of three conversations' turns that end in every kind of return.
pub fn standard_orders() -> Vec<Vec<(usize, Turn)>> {
    let (extend, reword) = (Turn::Extend(2), Turn::Reword(3));
    vec![
        vec![
            (0, extend),
            (1, extend),
            (0, extend),
            (2, extend),
            (1, extend),
        ],
        vec![
            (0, extend),
            (1, extend),
            (0, reword),
            (2, extend),
            (1, reword),
        ],
        vec![
            (0, extend),
            (1, extend),
            (0, extend),
            (1, reword),
            (0, reword),
            (0, extend),
            (1, extend),
            (2, extend),
            (0, extend),
        ],
    ]
}

/// First prompt lengths under and over the tiny model's indexer budget, at every
/// place in a group of the indexer.
pub const FIRST_LENGTHS: [[usize; 3]; 4] = [[6, 5, 1], [30, 7, 33], [31, 37, 6], [33, 36, 32]];
