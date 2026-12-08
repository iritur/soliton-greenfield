// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Peer version negotiation (architecture §4.4, F A19).
//!
//! Peers negotiate a floor, a ceiling and features; nobody demands equality.
//! Two ranges agree on their overlap; disjoint ranges refuse with
//! `PEER_VERSION_UNSUPPORTED`, whose detail names the highest protocol version
//! the refusing side speaks — from the caller's side of a negotiation that is
//! the peer's ceiling (the caller never has to guess what the peer could have
//! spoken).

use sol_abi::{ARGUMENT_INVALID_FIELD, PEER_VERSION_UNSUPPORTED, SolError};

/// An inclusive protocol-version range `[floor, ceiling]` a peer speaks.
///
/// Version `0` is reserved and never speakable, mirroring the reserved code
/// `0` discipline elsewhere in the ABI.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VersionRange {
    floor: u32,
    ceiling: u32,
}

impl VersionRange {
    /// The widest speakable range: every version from `1` up.
    pub const MAX: Self = Self {
        floor: 1,
        ceiling: u32::MAX,
    };

    /// Declare the range `[floor, ceiling]` (both inclusive).
    ///
    /// # Errors
    ///
    /// `ARGUMENT_INVALID_FIELD` (`detail = 0`) for a reserved version `0` and
    /// (`detail = 1`) when `ceiling < floor` — an empty range is a declaration
    /// error, not a negotiation outcome.
    pub const fn new(floor: u32, ceiling: u32) -> Result<Self, SolError> {
        if floor == 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        if ceiling < floor {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(1));
        }
        Ok(Self { floor, ceiling })
    }

    /// Lowest version this side speaks.
    #[must_use]
    pub const fn floor(self) -> u32 {
        self.floor
    }

    /// Highest version this side speaks.
    #[must_use]
    pub const fn ceiling(self) -> u32 {
        self.ceiling
    }

    /// `true` when `version` falls inside this range.
    #[must_use]
    pub const fn contains(self, version: u32) -> bool {
        version >= self.floor && version <= self.ceiling
    }

    /// Negotiate the overlap of two speakable ranges.
    ///
    /// The agreed range spans `max(floor)` ..= `min(ceiling)`; a protocol
    /// version in the agreed range is one both sides speak, which is all a
    /// peer pair ever needs — equality is never demanded (F A19).
    ///
    /// # Errors
    ///
    /// `PEER_VERSION_UNSUPPORTED` with `detail = peer.ceiling` — the highest
    /// protocol version the refusing (peer) side speaks — when the ranges are
    /// disjoint.
    pub const fn negotiate(self, peer: Self) -> Result<Self, SolError> {
        let floor = if self.floor > peer.floor {
            self.floor
        } else {
            peer.floor
        };
        let ceiling = if self.ceiling < peer.ceiling {
            self.ceiling
        } else {
            peer.ceiling
        };
        if floor > ceiling {
            return Err(PEER_VERSION_UNSUPPORTED.with_detail(peer.ceiling));
        }
        Ok(Self { floor, ceiling })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_declares_and_validates() {
        let r = VersionRange::new(1, 4).expect("valid range");
        assert_eq!(r.floor(), 1);
        assert_eq!(r.ceiling(), 4);
        assert!(r.contains(1));
        assert!(r.contains(4));
        assert!(!r.contains(0));
        assert!(!r.contains(5));

        // Version 0 is reserved and never speakable.
        assert_eq!(
            VersionRange::new(0, 4),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );
        assert_eq!(
            VersionRange::new(0, 0),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );
        // An empty range is a declaration error.
        assert_eq!(
            VersionRange::new(3, 2),
            Err(ARGUMENT_INVALID_FIELD.with_detail(1))
        );

        // MAX speaks everything from 1 up.
        assert!(VersionRange::MAX.contains(1));
        assert!(VersionRange::MAX.contains(u32::MAX));
    }

    #[test]
    fn negotiate_agrees_on_the_overlap() {
        let a = VersionRange::new(1, 5).expect("valid");
        let b = VersionRange::new(3, 8).expect("valid");
        let agreed = a.negotiate(b).expect("ranges overlap");
        assert_eq!(agreed.floor(), 3);
        assert_eq!(agreed.ceiling(), 5);

        // One range nested inside the other agrees on the inner range.
        let outer = VersionRange::new(1, 10).expect("valid");
        let inner = VersionRange::new(4, 6).expect("valid");
        assert_eq!(
            outer.negotiate(inner).expect("nested"),
            VersionRange::new(4, 6).expect("valid")
        );

        // Identical ranges agree on themselves — without demanding equality
        // anywhere else in the protocol.
        let same = VersionRange::new(2, 2).expect("valid");
        assert_eq!(same.negotiate(same).expect("identical"), same);
    }

    #[test]
    fn negotiate_refuses_disjoint_ranges_with_the_peer_ceiling() {
        // Mapped to ADR-026 `PEER_VERSION_UNSUPPORTED` (kernel/abi/errors.toml):
        // detail = highest protocol version the refusing side speaks.
        let ours = VersionRange::new(1, 2).expect("valid");
        let theirs = VersionRange::new(3, 4).expect("valid");
        assert_eq!(
            ours.negotiate(theirs),
            Err(PEER_VERSION_UNSUPPORTED.with_detail(4))
        );
        // The refusal is symmetric in code; the detail always names the
        // argument side's ceiling.
        assert_eq!(
            theirs.negotiate(ours),
            Err(PEER_VERSION_UNSUPPORTED.with_detail(2))
        );

        // Touching ranges negotiate; separated by one version they do not.
        let low = VersionRange::new(1, 2).expect("valid");
        let touching = VersionRange::new(2, 3).expect("valid");
        assert!(low.negotiate(touching).is_ok());
        let adjacent = VersionRange::new(3, 3).expect("valid");
        assert!(low.negotiate(adjacent).is_err());
    }

    #[test]
    fn const_context_negotiation_fails_closed() {
        // Range construction and negotiation are const-evaluable so manifest
        // tables and static peer pins can fail closed at compile time.
        const AGREED: Result<VersionRange, SolError> = match VersionRange::new(1, 5) {
            Ok(a) => match VersionRange::new(2, 3) {
                Ok(b) => a.negotiate(b),
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        };
        match AGREED {
            Ok(r) => {
                assert_eq!(r.floor(), 2);
                assert_eq!(r.ceiling(), 3);
            }
            Err(_) => panic!("overlapping ranges must agree"),
        }
        const REFUSED: Result<VersionRange, SolError> = match VersionRange::new(1, 1) {
            Ok(a) => match VersionRange::new(9, 9) {
                Ok(b) => a.negotiate(b),
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        };
        assert!(REFUSED.is_err());
    }
}
