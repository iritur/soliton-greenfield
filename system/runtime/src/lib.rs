// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The user-space half of the kernel interface.
//!
//! Owns: generation-carrying raw and typed handles, the host-testable kernel
//! transport (`Backend` / `HostBackend`), safe `&[AtomicU8]` SPSC rings over
//! `sol_abi::wire`, and `Env` — the only way a component observes time,
//! randomness or ordering (invariant I6).
//!
//! Must not: contain policy, know that components exist (that is
//! `sol-component`), use `unsafe`, or read ambient host time or randomness.

pub mod env;
pub mod handle;
pub mod ring;

pub use env::{DeterministicEnv, Env};
pub use handle::{AnyHandle, Channel, Event, Handle, HandleKind, Port, RawHandle, VmObject};
pub use ring::{Ring, RingConsumer, RingProducer, RingStorage};
