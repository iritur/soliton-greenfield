// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The bootstrap protocol that hands a new component its handles.
//!
//! A new spawn receives exactly one handle table ([`Handles`]), built over the
//! injected backend and `Env`:
//!
//! - a **control channel** end (the supervisor's half is the supervisor's to
//!   mint; a bootstrap without one closes its half, so control traffic fails
//!   closed instead of succeeding into nothing),
//! - a **self-signalling event**,
//! - **one grant per manifest `needs` ordinal**, supplied by the caller in
//!   `needs` order — no ambient authority: a component holds what its manifest
//!   declares plus what was granted since (invariant I2).
//!
//! Grant mismatches fail closed before any handle is minted, so a refused
//! bootstrap leaves the backend's table untouched. The execution of the
//! bootstrap lives in [`Component::bootstrap`] (`crate::place::Component`);
//! this module states the contract and re-exports the table it produces.
//!
//! The contract a supervisor fulfils when spawning a component:
//!
//! 1. `grants.len() > needs.len()` → `ARGUMENT_INVALID_FIELD` with the first
//!    out-of-range grant ordinal (`needs.len()`).
//! 2. `grants.len() < needs.len()` → `AUTHORITY_MISSING_CAPABILITY` with the
//!    first unsatisfied need ordinal.
//! 3. Otherwise the occupant receives its control channel end, its event, and
//!    the grants — under the place's fresh epoch (first spawn `1`, restart
//!    `epoch + 1`).
//!
//! Nothing here starts or stops anything: the supervisor calls
//! [`Component::bootstrap`] on its own schedule and reaps occupants before
//! re-spawning a place.
//!
//! [`Component::bootstrap`]: crate::place::Component::bootstrap

pub use crate::place::Handles;
