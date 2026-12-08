// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The component SDK.
//!
//! Owns: the compiled manifest record loader ([`manifest`]), the lifecycle
//! calls a component makes ([`place`]: publish an endpoint on its place,
//! declare quiescence, retire), the typed state tree ([`state`]), version
//! negotiation ([`version`]), and the bootstrap protocol that hands a new
//! component its handles ([`bootstrap`]).
//!
//! Must not: start or stop anything — that is `soliton-boot` — or hold state on
//! a component's behalf. A place survives its occupant; restart is a new spawn.
//!
//! Time, randomness and ordering are observed only through the injected
//! `sol_runtime::Env` (invariant I6); the host backend supplies real kernel
//! objects for tests and tools, and the same calls run over the kernel
//! transport unchanged.
//!
//! The [`hello`] module and its `soliton-hello` binary are **temporary M1.5
//! staging** (see that module's note) and leave this crate when the hello
//! component gets a crate of its own.
//! Status: M1.5 (`docs/plan/21-roadmap.md`).

pub mod bootstrap;
pub mod hello;
pub mod manifest;
pub mod place;
pub mod state;
pub mod version;

pub use bootstrap::Handles;
pub use manifest::ManifestBuf;
pub use place::{Component, Endpoint, FIRST_EPOCH, Place, PlaceState};
pub use state::{FieldType, SchemaField, StateSchema, StateTree, StateValue};
pub use version::VersionRange;
