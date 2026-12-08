// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Injected deterministic environment (invariant I6, architecture §3.7).
//!
//! Kernel and system code must observe time, randomness and ordering *only*
//! through [`Env`] — never ambient host clocks (`std::time`) or OS entropy.
//! Given the same `(seed, commit)` pair and the same sequence of operations,
//! [`DeterministicEnv`] reproduces every timestamp, pseudo-random byte and
//! sequence number byte-for-byte.
//!
//! [`Env::ticks`] and [`Env::seed`] match `kernel/sched/src/env.rs::SchedEnv`
//! verbatim so scheduler and runtime consumers share one vocabulary.

use sol_abi::{ARGUMENT_INVALID_FIELD, SolError};

/// The sole source of monotonic time, pseudo-randomness and ordering for
/// Soliton components (invariant I6).
///
/// Read-only clock/seed observers take `&self` to align directly with
/// `kernel/sched/src/env.rs::SchedEnv`; state-advancing operations take
/// `&mut self` so draw and ordering sequences cannot be interleaved
/// nondeterministically across threads.
pub trait Env {
    /// Monotonic tick counter — the only clock with ordering authority
    /// (architecture §3.7). Never moves backwards within a run.
    fn ticks(&self) -> u64;

    /// The run's seed (matches `kernel/sched/src/env.rs::SchedEnv::seed`).
    fn seed(&self) -> u64;

    /// Monotonic time in nanoseconds, derived monotonically from [`Env::ticks`].
    fn now_ns(&self) -> u64;

    /// Advance the monotonic clock by `delta` ticks (saturating on overflow so
    /// time never wraps backwards) and return the new tick count.
    fn advance(&mut self, delta: u64) -> u64;

    /// Draw the next deterministic 64-bit pseudo-random word.
    fn next_u64(&mut self) -> u64;

    /// Fill `dst` with deterministic pseudo-random bytes derived from
    /// [`Env::next_u64`] in little-endian 8-byte chunks.
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        let (chunks, rem) = dst.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }
        if !rem.is_empty() {
            let word = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&word[..rem.len()]);
        }
    }

    /// Return the next strictly monotonic ordering sequence number (`0, 1, 2, …`).
    fn next_seq(&mut self) -> u64;
}

/// One SplitMix64 mixing step (Steele, Lea, Flood 2014).
const fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Advance a SplitMix64 state and emit one mixed word.
const fn splitmix64_step(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    splitmix64_mix(*state)
}

/// Mix `(seed, commit)` into a single 64-bit digest so changing either the
/// numeric seed or any byte/length of the commit string avalanches into a
/// completely distinct PRNG stream.
fn derive_seed(seed: u64, commit: &str) -> u64 {
    // Domain separator ("SOLENV01").
    let mut acc = splitmix64_mix(seed ^ 0x534F_4C45_4E56_3031);
    acc = splitmix64_mix(acc.wrapping_add(commit.len() as u64));

    let (chunks, rem) = commit.as_bytes().as_chunks::<8>();
    for chunk in chunks {
        acc = splitmix64_mix(acc.wrapping_add(u64::from_le_bytes(*chunk)));
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        acc = splitmix64_mix(acc.wrapping_add(u64::from_le_bytes(tail)));
    }
    acc
}

/// Expand a 64-bit derived seed into a nonzero xoshiro256** state.
const fn init_xoshiro256(derived: u64) -> [u64; 4] {
    let mut sm = derived;
    let mut s = [
        splitmix64_step(&mut sm),
        splitmix64_step(&mut sm),
        splitmix64_step(&mut sm),
        splitmix64_step(&mut sm),
    ];
    // xoshiro256** must never start in the all-zero absorbing state.
    if (s[0] | s[1] | s[2] | s[3]) == 0 {
        s[0] = 1;
    }
    s
}

/// Deterministic [`Env`] implementation keyed by `(seed, commit)` (I6).
///
/// Uses pure integer `SplitMix64` seeding + `xoshiro256**` PRNG, a saturating
/// monotonic tick clock (`1` ns/tick by default), and a monotonic sequence
/// counter. Touches no ambient host clock and no OS entropy source.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeterministicEnv {
    seed: u64,
    commit: String,
    derived_seed: u64,
    ticks: u64,
    ns_per_tick: u64,
    seq: u64,
    rng_state: [u64; 4],
}

impl DeterministicEnv {
    /// Create a deterministic environment seeded by `(seed, commit)` with a
    /// 1 ns/tick clock starting at tick `0` and sequence `0`.
    #[must_use]
    pub fn new(seed: u64, commit: impl Into<String>) -> Self {
        let commit = commit.into();
        let derived_seed = derive_seed(seed, &commit);
        Self {
            seed,
            commit,
            derived_seed,
            ticks: 0,
            ns_per_tick: 1,
            seq: 0,
            rng_state: init_xoshiro256(derived_seed),
        }
    }

    /// Create a deterministic environment with an explicit `ns_per_tick >= 1`
    /// conversion factor.
    ///
    /// # Errors
    ///
    /// Returns `ARGUMENT_INVALID_FIELD` (`detail = 0`) if `ns_per_tick == 0`.
    pub fn with_tick_ns(
        seed: u64,
        commit: impl Into<String>,
        ns_per_tick: u64,
    ) -> Result<Self, SolError> {
        if ns_per_tick == 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        let mut env = Self::new(seed, commit);
        env.ns_per_tick = ns_per_tick;
        Ok(env)
    }

    /// The commit identifier recorded with this run (I6).
    #[must_use]
    pub fn commit(&self) -> &str {
        &self.commit
    }

    /// Nanoseconds represented by one tick.
    #[must_use]
    pub const fn ns_per_tick(&self) -> u64 {
        self.ns_per_tick
    }

    /// The 64-bit mixed seed digest derived from `(seed, commit)`.
    #[must_use]
    pub const fn derived_seed(&self) -> u64 {
        self.derived_seed
    }
}

impl Env for DeterministicEnv {
    fn ticks(&self) -> u64 {
        self.ticks
    }

    fn seed(&self) -> u64 {
        self.seed
    }

    fn now_ns(&self) -> u64 {
        self.ticks.saturating_mul(self.ns_per_tick)
    }

    fn advance(&mut self, delta: u64) -> u64 {
        self.ticks = self.ticks.saturating_add(delta);
        self.ticks
    }

    fn next_u64(&mut self) -> u64 {
        let s = &mut self.rng_state;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;

        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);

        result
    }

    fn next_seq(&mut self) -> u64 {
        let current = self.seq;
        self.seq = self.seq.saturating_add(1);
        current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Record a canonical byte trace of every `Env` observation across a fixed
    /// workload so reproduction and divergence are verified byte-for-byte.
    fn run_workload<E: Env>(env: &mut E) -> Vec<u8> {
        let mut trace = Vec::new();
        trace.extend_from_slice(&env.seed().to_le_bytes());
        trace.extend_from_slice(&env.ticks().to_le_bytes());
        trace.extend_from_slice(&env.now_ns().to_le_bytes());

        for step in 0..8u64 {
            let after = env.advance(17 * (step + 1));
            trace.extend_from_slice(&after.to_le_bytes());
            trace.extend_from_slice(&env.ticks().to_le_bytes());
            trace.extend_from_slice(&env.now_ns().to_le_bytes());
            trace.extend_from_slice(&env.next_seq().to_le_bytes());
            trace.extend_from_slice(&env.next_u64().to_le_bytes());

            // Exercise unaligned, empty, exact-word, and multi-word byte fills.
            for len in [0usize, 1, 7, 8, 9, 31] {
                let mut buf = vec![0u8; len];
                env.fill_bytes(&mut buf);
                trace.extend_from_slice(&buf);
            }
        }
        trace
    }

    #[test]
    fn identical_seed_and_commit_reproduce_byte_for_byte() {
        let mut a = DeterministicEnv::new(0xDEAD_BEEF_CAFE_BABE, "126716f");
        let mut b = DeterministicEnv::new(0xDEAD_BEEF_CAFE_BABE, "126716f");

        assert_eq!(a.seed(), 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(a.commit(), "126716f");
        assert_eq!(a.derived_seed(), b.derived_seed());

        let trace_a = run_workload(&mut a);
        let trace_b = run_workload(&mut b);
        assert_eq!(
            trace_a, trace_b,
            "(seed, commit) must reproduce identically"
        );
        assert_eq!(a, b, "post-run states must stay identical");
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = DeterministicEnv::new(0, "126716f");
        let mut b = DeterministicEnv::new(1, "126716f");
        let mut c = DeterministicEnv::new(u64::MAX, "126716f");

        assert_ne!(a.derived_seed(), b.derived_seed());
        assert_ne!(b.derived_seed(), c.derived_seed());

        let trace_a = run_workload(&mut a);
        let trace_b = run_workload(&mut b);
        let trace_c = run_workload(&mut c);

        assert_ne!(trace_a, trace_b);
        assert_ne!(trace_b, trace_c);
        assert_ne!(trace_a, trace_c);

        // First PRNG draws themselves must diverge, not only the seed header.
        let mut r1 = DeterministicEnv::new(42, "abc1234");
        let mut r2 = DeterministicEnv::new(43, "abc1234");
        let mut bytes1 = [0u8; 32];
        let mut bytes2 = [0u8; 32];
        r1.fill_bytes(&mut bytes1);
        r2.fill_bytes(&mut bytes2);
        assert_ne!(bytes1, bytes2);
    }

    #[test]
    fn different_commits_diverge_even_with_same_seed() {
        let commits = ["", "a", "ab", "ba", "126716f", "126716e", "126716f0"];
        let mut streams = Vec::with_capacity(commits.len());
        for commit in commits {
            let mut env = DeterministicEnv::new(7, commit);
            let mut buf = [0u8; 32];
            env.fill_bytes(&mut buf);
            streams.push((commit, buf));
        }
        for i in 0..streams.len() {
            for j in (i + 1)..streams.len() {
                assert_ne!(
                    streams[i].1, streams[j].1,
                    "commits {:?} and {:?} must produce distinct streams",
                    streams[i].0, streams[j].0
                );
            }
        }
    }

    #[test]
    fn monotonic_clock_and_sequence_never_regress() {
        let mut env = DeterministicEnv::with_tick_ns(99, "head", 1_000).expect("valid tick scale");
        assert_eq!(env.ns_per_tick(), 1_000);
        assert_eq!(env.ticks(), 0);
        assert_eq!(env.now_ns(), 0);

        assert_eq!(env.advance(5), 5);
        assert_eq!(env.ticks(), 5);
        assert_eq!(env.now_ns(), 5_000);

        // Advancing by zero keeps the clock steady.
        assert_eq!(env.advance(0), 5);
        assert_eq!(env.now_ns(), 5_000);

        // Overflow saturates instead of wrapping backwards.
        assert_eq!(env.advance(u64::MAX), u64::MAX);
        assert_eq!(env.ticks(), u64::MAX);
        assert_eq!(env.now_ns(), u64::MAX);

        // Sequence counter advances strictly 0, 1, 2, ...
        assert_eq!(env.next_seq(), 0);
        assert_eq!(env.next_seq(), 1);
        assert_eq!(env.next_seq(), 2);

        // Zero tick scale is refused.
        let err = DeterministicEnv::with_tick_ns(99, "head", 0).expect_err("0 ns/tick invalid");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(0));
    }

    #[test]
    fn env_trait_object_and_sched_env_alignment() {
        // Verify `&dyn Env` works cleanly and matches `SchedEnv` method shapes
        // (`ticks(&self) -> u64`, `seed(&self) -> u64`).
        fn read_sched_view(env: &dyn Env) -> (u64, u64) {
            (env.ticks(), env.seed())
        }

        let mut env = DeterministicEnv::new(0xFEED, "commit-1");
        assert_eq!(read_sched_view(&env), (0, 0xFEED));
        env.advance(42);
        assert_eq!(read_sched_view(&env), (42, 0xFEED));
        assert_eq!(env.now_ns(), 42);
    }
}
