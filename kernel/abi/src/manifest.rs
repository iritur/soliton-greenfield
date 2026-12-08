// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Compiled component manifest wire format, zero-copy view, and BLAKE3-256.
//!
//! A component's `manifest.toml` is compiled offline into a fixed-header,
//! canonical length-prefixed binary record (`docs/plan/17-architecture.md` §4.1).
//! Nothing above the manifest compiler ever parses TOML; the kernel and every
//! runtime component validate and read the exact same wire layout defined here.
//!
//! Layout:
//! - Fixed 72-byte `#[repr(C)]` little-endian [`CompiledManifestHeader`] with
//!   explicit zero-initialized padding (`_pad: [u8; 4]`) and a 32-byte
//!   BLAKE3-256 `identity_hash`.
//! - Canonical payload of `payload_len` bytes containing length-prefixed UTF-8
//!   strings and string tables in fixed order:
//!   1. `name`: `u16` byte length + UTF-8 identifier (non-empty, no control,
//!      whitespace, path separators, or `..`)
//!   2. `program`: `u16` byte length + UTF-8 ADR-021 binary name (`soliton-*`,
//!      ASCII `[A-Za-z0-9._-]` suffix, no `..`, no leading/trailing `.`)
//!   3. `provides`: `u16` count (<= [`MAX_TABLE_ENTRIES`]) + `count` × unique
//!      length-prefixed UTF-8 identifiers
//!   4. `needs`: `u16` count (<= [`MAX_TABLE_ENTRIES`]) + `count` × unique
//!      length-prefixed UTF-8 identifiers
//!   5. `bind`: `u16` count (<= [`MAX_TABLE_ENTRIES`]) + `count` × unique
//!      length-prefixed UTF-8 identifiers (must be empty when
//!      `isolation == IsolationProfile::Sandboxed`)
//!   6. `state_schema`: `u16` byte length + UTF-8 identifier (empty is
//!      rejected with [`ADMISSION_NO_STATE_TREE`]; malformed values such as
//!      whitespace-only or NUL/control strings are rejected with
//!      [`ARGUMENT_INVALID_FIELD`])
//!
//! `identity_hash` is the BLAKE3-256 digest of the canonical 72-byte header
//! with `identity_hash` zeroed, concatenated with the `payload_len` payload
//! bytes. A component's full identity is
//! `component_identity(manifest_hash, image_bytes) = BLAKE3-256(manifest_hash || image_bytes)`.

use crate::error::SolError;
use crate::error_gen::{ADMISSION_NO_STATE_TREE, ARGUMENT_INVALID_FIELD};

/// Compiled manifest magic (`"SOLM"`).
pub const MANIFEST_MAGIC: [u8; 4] = *b"SOLM";

/// Current compiled manifest wire format version.
pub const MANIFEST_VERSION: u16 = 1;

/// Exact encoded byte size of [`CompiledManifestHeader`].
pub const HEADER_SIZE: usize = 72;

/// Upper bound on entries in any single manifest string table (`provides`,
/// `needs`, `bind`).
///
/// Caps worst-case O(n^2) zero-allocation duplicate detection at decode time so
/// untrusted manifests cannot trigger quadratic CPU exhaustion; raise or switch
/// to canonically sorted tables if a single driver legitimately exceeds 1,024
/// device bindings.
pub const MAX_TABLE_ENTRIES: u16 = 1024;

/// Component isolation profile declared in the manifest (ADR-002).
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IsolationProfile {
    /// Kernel frame (allow-listed `unsafe` crates).
    Frame = 0,
    /// Shared address space within a fused domain.
    Fused = 1,
    /// Own address space and IOMMU domain.
    Isolated = 2,
    /// Own address space, no IOMMU domain, WebAssembly sandbox.
    Sandboxed = 3,
}

impl IsolationProfile {
    /// Decode a wire `u8` discriminant into an [`IsolationProfile`].
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Frame),
            1 => Some(Self::Fused),
            2 => Some(Self::Isolated),
            3 => Some(Self::Sandboxed),
            _ => None,
        }
    }

    /// Encode this isolation profile as its wire `u8` discriminant.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Component restart policy declared in the manifest (§4.3).
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RestartPolicy {
    /// Never restart; retire the place on exit or fault.
    Never = 0,
    /// Restart only when the occupant faults.
    OnFault = 1,
    /// Always restart within the declared restart budget.
    Always = 2,
}

impl RestartPolicy {
    /// Decode a wire `u8` discriminant into a [`RestartPolicy`].
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Never),
            1 => Some(Self::OnFault),
            2 => Some(Self::Always),
            _ => None,
        }
    }

    /// Encode this restart policy as its wire `u8` discriminant.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Fixed-size `#[repr(C)]` little-endian compiled manifest header.
///
/// Every byte is accounted for; `_pad` is explicit zero-initialized padding so
/// no uninitialized interior bytes can ever leak onto the wire.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CompiledManifestHeader {
    /// Magic bytes: must equal [`MANIFEST_MAGIC`] (`b"SOLM"`).
    pub magic: [u8; 4],
    /// Wire format version: must equal [`MANIFEST_VERSION`] (`1`).
    pub version: u16,
    /// Wire discriminant of [`IsolationProfile`].
    pub isolation: u8,
    /// Wire discriminant of [`RestartPolicy`].
    pub restart_policy: u8,
    /// Maximum restarts allowed within `budget_window_ms`.
    pub max_restarts: u32,
    /// Restart budget window in milliseconds.
    pub budget_window_ms: u32,
    /// Backoff delay between restarts in milliseconds.
    pub backoff_ms: u32,
    /// Explicit zero-initialized padding for 8-byte alignment of `memory_bytes`.
    pub _pad: [u8; 4],
    /// Memory quota in bytes.
    pub memory_bytes: u64,
    /// Thread count quota.
    pub threads: u32,
    /// Byte length of the canonical payload immediately following this header.
    pub payload_len: u32,
    /// BLAKE3-256 hash of the canonical header (with `identity_hash` zeroed)
    /// concatenated with the canonical payload bytes.
    pub identity_hash: [u8; 32],
}

// Pin exact ABI layout — zero implicit padding.
const _: () = assert!(core::mem::size_of::<CompiledManifestHeader>() == HEADER_SIZE);
const _: () = assert!(core::mem::align_of::<CompiledManifestHeader>() == 8);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, magic) == 0);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, version) == 4);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, isolation) == 6);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, restart_policy) == 7);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, max_restarts) == 8);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, budget_window_ms) == 12);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, backoff_ms) == 16);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, _pad) == 20);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, memory_bytes) == 24);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, threads) == 32);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, payload_len) == 36);
const _: () = assert!(core::mem::offset_of!(CompiledManifestHeader, identity_hash) == 40);

impl CompiledManifestHeader {
    /// Encode this header into its canonical 72-byte little-endian wire form.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut out = [0u8; HEADER_SIZE];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6] = self.isolation;
        out[7] = self.restart_policy;
        out[8..12].copy_from_slice(&self.max_restarts.to_le_bytes());
        out[12..16].copy_from_slice(&self.budget_window_ms.to_le_bytes());
        out[16..20].copy_from_slice(&self.backoff_ms.to_le_bytes());
        out[20..24].copy_from_slice(&self._pad);
        out[24..32].copy_from_slice(&self.memory_bytes.to_le_bytes());
        out[32..36].copy_from_slice(&self.threads.to_le_bytes());
        out[36..40].copy_from_slice(&self.payload_len.to_le_bytes());
        out[40..72].copy_from_slice(&self.identity_hash);
        out
    }

    /// Decode and validate a 72-byte little-endian wire header.
    ///
    /// Rejects invalid magic, unsupported version, out-of-range discriminants,
    /// and non-zero padding with [`ARGUMENT_INVALID_FIELD`] whose `detail`
    /// names the offending byte offset.
    pub fn from_le_bytes(bytes: &[u8; HEADER_SIZE]) -> Result<Self, SolError> {
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != MANIFEST_MAGIC {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != MANIFEST_VERSION {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(4));
        }
        let isolation = bytes[6];
        if IsolationProfile::from_u8(isolation).is_none() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(6));
        }
        let restart_policy = bytes[7];
        if RestartPolicy::from_u8(restart_policy).is_none() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(7));
        }
        let max_restarts = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let budget_window_ms = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let backoff_ms = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let pad = [bytes[20], bytes[21], bytes[22], bytes[23]];
        if pad != [0u8; 4] {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(20));
        }
        let memory_bytes = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let threads = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let payload_len = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        let mut identity_hash = [0u8; 32];
        identity_hash.copy_from_slice(&bytes[40..72]);

        Ok(Self {
            magic,
            version,
            isolation,
            restart_policy,
            max_restarts,
            budget_window_ms,
            backoff_ms,
            _pad: pad,
            memory_bytes,
            threads,
            payload_len,
            identity_hash,
        })
    }

    /// Return the validated [`IsolationProfile`], or `None` if the raw field is invalid.
    #[must_use]
    pub const fn isolation_profile(&self) -> Option<IsolationProfile> {
        IsolationProfile::from_u8(self.isolation)
    }

    /// Return the validated [`RestartPolicy`], or `None` if the raw field is invalid.
    #[must_use]
    pub const fn restart_policy_enum(&self) -> Option<RestartPolicy> {
        RestartPolicy::from_u8(self.restart_policy)
    }
}

/// Zero-copy borrowed table of length-prefixed UTF-8 strings.
///
/// Every entry is validated during [`CompiledManifest::decode`], so iteration
/// never allocates and never fails.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StringTable<'a> {
    count: u16,
    bytes: &'a [u8],
}

impl<'a> StringTable<'a> {
    /// Number of strings in this table.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count as usize
    }

    /// Returns `true` if the table contains no strings.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterate over the borrowed UTF-8 strings in canonical order.
    #[must_use]
    pub const fn iter(&self) -> StringTableIter<'a> {
        StringTableIter {
            remaining: self.count,
            bytes: self.bytes,
        }
    }

    /// Return the `index`-th string in the table, if in bounds.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&'a str> {
        self.iter().nth(index)
    }
}

/// Iterator over a validated [`StringTable`].
#[derive(Clone, Debug)]
pub struct StringTableIter<'a> {
    remaining: u16,
    bytes: &'a [u8],
}

impl<'a> Iterator for StringTableIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 || self.bytes.len() < 2 {
            return None;
        }
        let len = u16::from_le_bytes([self.bytes[0], self.bytes[1]]) as usize;
        let rest = &self.bytes[2..];
        if rest.len() < len {
            return None;
        }
        let s = core::str::from_utf8(&rest[..len]).ok()?;
        self.bytes = &rest[len..];
        self.remaining -= 1;
        Some(s)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.remaining as usize;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for StringTableIter<'_> {}

/// Zero-copy borrowed view of a validated compiled component manifest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CompiledManifest<'a> {
    header: CompiledManifestHeader,
    isolation: IsolationProfile,
    restart_policy: RestartPolicy,
    name: &'a str,
    program: &'a str,
    provides: StringTable<'a>,
    needs: StringTable<'a>,
    bind: StringTable<'a>,
    state_schema: &'a str,
}

impl<'a> CompiledManifest<'a> {
    /// Decode and fully validate a compiled manifest from a raw byte slice.
    ///
    /// Checks:
    /// 1. Fixed header length, magic, version, discriminants, zero padding, and
    ///    exact `payload_len` match.
    /// 2. BLAKE3-256 `identity_hash` over `(header with zeroed identity_hash || payload)`.
    /// 3. Canonical length-prefixed UTF-8 fields and tables with no trailing bytes.
    /// 4. Fail-closed identifier validation: no NUL/control/whitespace bytes,
    ///    path separators (`/` or `\`), or `..` traversal; ADR-021 `soliton-*`
    ///    program naming; unique string-table entries capped at
    ///    [`MAX_TABLE_ENTRIES`]; and empty `bind` for
    ///    [`IsolationProfile::Sandboxed`] (no IOMMU domain per ADR-002/ADR-009).
    /// 5. Non-empty `state_schema` (well-formed manifest with empty `state_schema`
    ///    returns [`ADMISSION_NO_STATE_TREE`]; malformed/whitespace-only
    ///    `state_schema` returns [`ARGUMENT_INVALID_FIELD`]).
    pub fn decode(bytes: &'a [u8]) -> Result<Self, SolError> {
        if bytes.len() < HEADER_SIZE {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        let mut header_buf = [0u8; HEADER_SIZE];
        header_buf.copy_from_slice(&bytes[..HEADER_SIZE]);
        let header = CompiledManifestHeader::from_le_bytes(&header_buf)?;

        let expected_len = HEADER_SIZE
            .checked_add(header.payload_len as usize)
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(36))?;
        if bytes.len() != expected_len {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(36));
        }

        let payload = &bytes[HEADER_SIZE..];
        let computed = manifest_identity_hash(&header, payload);
        if computed != header.identity_hash {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(40));
        }

        let isolation = IsolationProfile::from_u8(header.isolation)
            .ok_or(ARGUMENT_INVALID_FIELD.with_detail(6))?;
        let restart_policy = RestartPolicy::from_u8(header.restart_policy)
            .ok_or(ARGUMENT_INVALID_FIELD.with_detail(7))?;

        let mut cursor = PayloadCursor::new(payload);
        let name_offset = cursor.wire_offset();
        let name = cursor.read_str()?;
        if !is_valid_identifier(name) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(name_offset));
        }
        let program_offset = cursor.wire_offset();
        let program = cursor.read_str()?;
        if !is_valid_program(program) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(program_offset));
        }
        let provides = cursor.read_string_table()?;
        let needs = cursor.read_string_table()?;
        let bind_offset = cursor.wire_offset();
        let bind = cursor.read_string_table()?;
        let state_schema_offset = cursor.wire_offset();
        let state_schema = cursor.read_str()?;
        // Wire framing and structural checks run before ADMISSION checks
        // (errors.toml: ADMISSION applies only to well-formed requests).
        if !cursor.is_empty() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(cursor.wire_offset()));
        }
        // Sandboxed components have no IOMMU domain (ADR-002, ADR-009) and
        // therefore may not declare hardware device bindings.
        if isolation == IsolationProfile::Sandboxed && !bind.is_empty() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(bind_offset));
        }
        if !state_schema.is_empty() && !is_valid_identifier(state_schema) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(state_schema_offset));
        }
        if state_schema.is_empty() {
            return Err(ADMISSION_NO_STATE_TREE);
        }

        Ok(Self {
            header,
            isolation,
            restart_policy,
            name,
            program,
            provides,
            needs,
            bind,
            state_schema,
        })
    }

    /// Return the decoded [`CompiledManifestHeader`].
    #[must_use]
    pub const fn header(&self) -> &CompiledManifestHeader {
        &self.header
    }

    /// Return the validated [`IsolationProfile`].
    #[must_use]
    pub const fn isolation(&self) -> IsolationProfile {
        self.isolation
    }

    /// Return the validated [`RestartPolicy`].
    #[must_use]
    pub const fn restart_policy(&self) -> RestartPolicy {
        self.restart_policy
    }

    /// Component name.
    #[must_use]
    pub const fn name(&self) -> &'a str {
        self.name
    }

    /// Program binary name (`soliton-*`).
    #[must_use]
    pub const fn program(&self) -> &'a str {
        self.program
    }

    /// Endpoints provided by this component.
    #[must_use]
    pub const fn provides(&self) -> StringTable<'a> {
        self.provides
    }

    /// Capabilities or endpoints needed by this component.
    #[must_use]
    pub const fn needs(&self) -> StringTable<'a> {
        self.needs
    }

    /// Device bindings declared by this driver component.
    #[must_use]
    pub const fn bind(&self) -> StringTable<'a> {
        self.bind
    }

    /// Published state-tree schema identifier.
    #[must_use]
    pub const fn state_schema(&self) -> &'a str {
        self.state_schema
    }

    /// Pinned BLAKE3-256 manifest identity hash.
    #[must_use]
    pub const fn identity_hash(&self) -> &[u8; 32] {
        &self.header.identity_hash
    }
}

struct PayloadCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> PayloadCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    const fn is_empty(&self) -> bool {
        self.offset == self.bytes.len()
    }

    const fn wire_offset(&self) -> u32 {
        // Saturate rather than truncate so offsets past u32::MAX - HEADER_SIZE
        // never wrap back into the header offset range 0..HEADER_SIZE.
        let total = HEADER_SIZE.saturating_add(self.offset);
        if total > u32::MAX as usize {
            u32::MAX
        } else {
            #[allow(clippy::cast_possible_truncation)]
            {
                total as u32
            }
        }
    }

    fn read_u16(&mut self) -> Result<u16, SolError> {
        if self.bytes.len() - self.offset < 2 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(self.wire_offset()));
        }
        let val = u16::from_le_bytes([self.bytes[self.offset], self.bytes[self.offset + 1]]);
        self.offset += 2;
        Ok(val)
    }

    fn read_str(&mut self) -> Result<&'a str, SolError> {
        let start = self.wire_offset();
        let len = self.read_u16()? as usize;
        if self.bytes.len() - self.offset < len {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(start));
        }
        let slice = &self.bytes[self.offset..self.offset + len];
        let s =
            core::str::from_utf8(slice).map_err(|_| ARGUMENT_INVALID_FIELD.with_detail(start))?;
        self.offset += len;
        Ok(s)
    }

    fn read_string_table(&mut self) -> Result<StringTable<'a>, SolError> {
        let count_offset = self.wire_offset();
        let count = self.read_u16()?;
        if count > MAX_TABLE_ENTRIES {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(count_offset));
        }
        let table_start = self.offset;
        for _ in 0..count {
            let entry_offset = self.wire_offset();
            let entry_slice_start = self.offset;
            let entry = self.read_str()?;
            if !is_valid_identifier(entry) {
                return Err(ARGUMENT_INVALID_FIELD.with_detail(entry_offset));
            }
            if contains_raw_entry(
                &self.bytes[table_start..entry_slice_start],
                entry.as_bytes(),
            ) {
                return Err(ARGUMENT_INVALID_FIELD.with_detail(entry_offset));
            }
        }
        let table_bytes = &self.bytes[table_start..self.offset];
        Ok(StringTable {
            count,
            bytes: table_bytes,
        })
    }
}

/// Validate a canonical manifest identifier token (`name`, table entries,
/// `state_schema`): non-empty, no control or whitespace characters, no path
/// separators (`/` or `\`), and no path-traversal segments (`.` or `..`).
fn is_valid_identifier(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && !s.contains("..")
        && !s
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || matches!(c, '/' | '\\'))
}

/// Validate an ADR-021 component program binary name (`soliton-*`): non-empty
/// suffix of ASCII `[A-Za-z0-9._-]` (excluding NUL, control characters,
/// whitespace, and path separators), no `..` traversal sequence, and no
/// leading or trailing `.` on the suffix.
fn is_valid_program(s: &str) -> bool {
    let Some(suffix) = s.strip_prefix("soliton-") else {
        return false;
    };
    !suffix.is_empty()
        && !s.contains("..")
        && !suffix.starts_with('.')
        && !suffix.ends_with('.')
        && suffix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Check whether `needle` already appears in a length-prefixed prefix of a
/// validated string table without re-running UTF-8 validation.
fn contains_raw_entry(mut table_bytes: &[u8], needle: &[u8]) -> bool {
    while table_bytes.len() >= 2 {
        let len = u16::from_le_bytes([table_bytes[0], table_bytes[1]]) as usize;
        let rest = &table_bytes[2..];
        if rest.len() < len {
            return false;
        }
        if len == needle.len() && &rest[..len] == needle {
            return true;
        }
        table_bytes = &rest[len..];
    }
    false
}

/// Compute the canonical manifest `identity_hash`:
/// `BLAKE3-256(header_with_zeroed_identity_hash || payload)`.
#[must_use]
pub fn manifest_identity_hash(header: &CompiledManifestHeader, payload: &[u8]) -> [u8; 32] {
    let mut zeroed = *header;
    zeroed.identity_hash = [0u8; 32];
    let header_bytes = zeroed.to_le_bytes();
    let mut hasher = Blake3Hasher::new();
    hasher.update(&header_bytes);
    hasher.update(payload);
    hasher.finalize()
}

/// Compute a component's identity hash from its compiled manifest hash and
/// executable image bytes (`docs/plan/17-architecture.md` §4.1):
/// `BLAKE3-256(manifest_hash || image_bytes)`.
#[must_use]
pub fn component_identity(manifest_hash: &[u8; 32], image_bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Blake3Hasher::new();
    hasher.update(manifest_hash);
    hasher.update(image_bytes);
    hasher.finalize()
}

// ============================================================================
// Pure-Rust `no_std` BLAKE3-256 (zero dependencies, zero unsafe, zero alloc)
// ============================================================================

const BLAKE3_BLOCK_LEN: usize = 64;
const BLAKE3_CHUNK_LEN: usize = 1024;

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    // Mix the columns.
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    // Mix the diagonals.
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        permuted[i] = m[MSG_PERMUTATION[i]];
        i += 1;
    }
    *m = permuted;
}

#[allow(clippy::cast_possible_truncation)]
fn compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut block = *block_words;

    round(&mut state, &block); // round 1
    permute(&mut block);
    round(&mut state, &block); // round 2
    permute(&mut block);
    round(&mut state, &block); // round 3
    permute(&mut block);
    round(&mut state, &block); // round 4
    permute(&mut block);
    round(&mut state, &block); // round 5
    permute(&mut block);
    round(&mut state, &block); // round 6
    permute(&mut block);
    round(&mut state, &block); // round 7

    let mut i = 0;
    while i < 8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
        i += 1;
    }
    state
}

#[inline]
fn first_8_words(compression_output: [u32; 16]) -> [u32; 8] {
    [
        compression_output[0],
        compression_output[1],
        compression_output[2],
        compression_output[3],
        compression_output[4],
        compression_output[5],
        compression_output[6],
        compression_output[7],
    ]
}

#[inline]
fn words_from_le_bytes_64(bytes: &[u8; 64]) -> [u32; 16] {
    let mut words = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        let base = i * 4;
        words[i] = u32::from_le_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]);
        i += 1;
    }
    words
}

struct Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_output_32(&self) -> [u8; 32] {
        let words = compress(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        );
        let mut out = [0u8; 32];
        let mut i = 0;
        while i < 8 {
            let le = words[i].to_le_bytes();
            let base = i * 4;
            out[base] = le[0];
            out[base + 1] = le[1];
            out[base + 2] = le[2];
            out[base + 3] = le[3];
            i += 1;
        }
        out
    }
}

struct ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLAKE3_BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl ChunkState {
    const fn new(key_words: [u32; 8], chunk_counter: u64, flags: u32) -> Self {
        Self {
            chaining_value: key_words,
            chunk_counter,
            block: [0u8; BLAKE3_BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    const fn len(&self) -> usize {
        BLAKE3_BLOCK_LEN * (self.blocks_compressed as usize) + (self.block_len as usize)
    }

    const fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.block_len as usize == BLAKE3_BLOCK_LEN {
                let block_words = words_from_le_bytes_64(&self.block);
                self.chaining_value = first_8_words(compress(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLAKE3_BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; BLAKE3_BLOCK_LEN];
                self.block_len = 0;
            }

            let want = BLAKE3_BLOCK_LEN - self.block_len as usize;
            let take = want.min(input.len());
            self.block[self.block_len as usize..self.block_len as usize + take]
                .copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Output {
        let block_words = words_from_le_bytes_64(&self.block);
        Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: u32::from(self.block_len),
            flags: self.flags | self.start_flag() | CHUNK_END,
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn parent_output(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> Output {
    let mut block_words = [0u32; 16];
    let mut i = 0;
    while i < 8 {
        block_words[i] = left_child_cv[i];
        block_words[i + 8] = right_child_cv[i];
        i += 1;
    }
    Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0,
        block_len: BLAKE3_BLOCK_LEN as u32,
        flags: PARENT | flags,
    }
}

fn parent_cv(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> [u32; 8] {
    parent_output(left_child_cv, right_child_cv, key_words, flags).chaining_value()
}

/// Incremental pure-Rust `no_std` BLAKE3-256 hasher.
pub struct Blake3Hasher {
    chunk_state: ChunkState,
    key_words: [u32; 8],
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
    flags: u32,
}

impl Blake3Hasher {
    /// Construct a new BLAKE3-256 hasher in default hash mode.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            chunk_state: ChunkState::new(BLAKE3_IV, 0, 0),
            key_words: BLAKE3_IV,
            cv_stack: [[0u32; 8]; 54],
            cv_stack_len: 0,
            flags: 0,
        }
    }

    fn push_stack(&mut self, cv: [u32; 8]) {
        self.cv_stack[self.cv_stack_len as usize] = cv;
        self.cv_stack_len += 1;
    }

    fn pop_stack(&mut self) -> [u32; 8] {
        self.cv_stack_len -= 1;
        self.cv_stack[self.cv_stack_len as usize]
    }

    fn add_chunk_chaining_value(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            new_cv = parent_cv(self.pop_stack(), new_cv, self.key_words, self.flags);
            total_chunks >>= 1;
        }
        self.push_stack(new_cv);
    }

    /// Absorb `input` bytes into the hash state.
    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_state.len() == BLAKE3_CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            }

            let want = BLAKE3_CHUNK_LEN - self.chunk_state.len();
            let take = want.min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
    }

    /// Finalize and return the 32-byte BLAKE3-256 digest.
    #[must_use]
    pub fn finalize(&self) -> [u8; 32] {
        let mut output = self.chunk_state.output();
        let mut parent_nodes_remaining = self.cv_stack_len as usize;
        while parent_nodes_remaining > 0 {
            parent_nodes_remaining -= 1;
            output = parent_output(
                self.cv_stack[parent_nodes_remaining],
                output.chaining_value(),
                self.key_words,
                self.flags,
            );
        }
        output.root_output_32()
    }
}

impl Default for Blake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the 32-byte BLAKE3-256 digest of `input`.
#[must_use]
pub fn blake3_256(input: &[u8]) -> [u8; 32] {
    let mut hasher = Blake3Hasher::new();
    hasher.update(input);
    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    fn hex_decode_32(hex: &str) -> [u8; 32] {
        assert_eq!(hex.len(), 64);
        let bytes = hex.as_bytes();
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = (bytes[i * 2] as char).to_digit(16).unwrap() as u8;
            let lo = (bytes[i * 2 + 1] as char).to_digit(16).unwrap() as u8;
            out[i] = (hi << 4) | lo;
        }
        out
    }

    fn encode_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn encode_table(buf: &mut Vec<u8>, items: &[&str]) {
        buf.extend_from_slice(&(items.len() as u16).to_le_bytes());
        for item in items {
            encode_str(buf, item);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_manifest_bytes(
        isolation: IsolationProfile,
        restart_policy: RestartPolicy,
        max_restarts: u32,
        budget_window_ms: u32,
        backoff_ms: u32,
        memory_bytes: u64,
        threads: u32,
        name: &str,
        program: &str,
        provides: &[&str],
        needs: &[&str],
        bind: &[&str],
        state_schema: &str,
    ) -> Vec<u8> {
        let mut payload = Vec::new();
        encode_str(&mut payload, name);
        encode_str(&mut payload, program);
        encode_table(&mut payload, provides);
        encode_table(&mut payload, needs);
        encode_table(&mut payload, bind);
        encode_str(&mut payload, state_schema);

        let mut header = CompiledManifestHeader {
            magic: MANIFEST_MAGIC,
            version: MANIFEST_VERSION,
            isolation: isolation.as_u8(),
            restart_policy: restart_policy.as_u8(),
            max_restarts,
            budget_window_ms,
            backoff_ms,
            _pad: [0u8; 4],
            memory_bytes,
            threads,
            payload_len: payload.len() as u32,
            identity_hash: [0u8; 32],
        };
        header.identity_hash = manifest_identity_hash(&header, &payload);

        let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
        out.extend_from_slice(&header.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn blake3_vector_input(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn blake3_official_vectors_empty_and_abc() {
        assert_eq!(
            blake3_256(b""),
            hex_decode_32("af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262")
        );
        assert_eq!(
            blake3_256(b"abc"),
            hex_decode_32("6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85")
        );
    }

    #[test]
    fn blake3_official_block_and_chunk_boundaries() {
        // Official BLAKE3 test_vectors.json vectors (byte[i] = (i % 251) as u8)
        // at single-block (64B) and single-chunk (1024B) boundaries.
        let cases: &[(usize, &str)] = &[
            (
                1,
                "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
            ),
            (
                63,
                "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b",
            ),
            (
                64,
                "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
            ),
            (
                65,
                "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
            ),
            (
                1023,
                "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11",
            ),
            (
                1024,
                "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
            ),
        ];
        for &(len, expected_hex) in cases {
            let input = blake3_vector_input(len);
            assert_eq!(
                blake3_256(&input),
                hex_decode_32(expected_hex),
                "BLAKE3-256 mismatch at boundary length {len}"
            );
        }
    }

    #[test]
    fn blake3_official_multi_chunk_vector_1025_and_2048() {
        // Official BLAKE3 test_vectors.json inputs: byte[i] = (i % 251) as u8.
        // 1025 bytes = 1 full chunk (1024) + 1 byte in second chunk -> exercises parent node chaining.
        let input_1025 = blake3_vector_input(1025);
        assert_eq!(
            blake3_256(&input_1025),
            hex_decode_32("d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444")
        );

        // 2048 bytes = 2 full chunks -> exercises balanced binary tree parent chaining.
        let input_2048 = blake3_vector_input(2048);
        assert_eq!(
            blake3_256(&input_2048),
            hex_decode_32("e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a")
        );

        // Streaming update in arbitrary chunk sizes must produce identical digest.
        let mut h = Blake3Hasher::new();
        h.update(&input_2048[..13]);
        h.update(&input_2048[13..1025]);
        h.update(&input_2048[1025..]);
        assert_eq!(h.finalize(), blake3_256(&input_2048));
    }

    #[test]
    fn blake3_official_merkle_tree_reduction_vectors() {
        // Official BLAKE3 test_vectors.json inputs spanning >=3 chunks to
        // exercise `pop_stack`, `parent_cv`, multi-level `add_chunk_chaining_value`
        // merges (e.g., total_chunks = 2, 4, 8, 16, 64), and multi-node `finalize`.
        let cases: &[(usize, &str)] = &[
            (
                2049,
                "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030",
            ),
            (
                3072,
                "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2",
            ),
            (
                3073,
                "7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3",
            ),
            (
                4096,
                "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969",
            ),
            (
                4097,
                "9b4052b38f1c5fc8b1f9ff7ac7b27cd242487b3d890d15c96a1c25b8aa0fb995",
            ),
            (
                8192,
                "aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63",
            ),
            (
                16384,
                "f875d6646de28985646f34ee13be9a576fd515f76b5b0a26bb324735041ddde4",
            ),
            (
                31744,
                "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47",
            ),
            (
                102400,
                "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085",
            ),
        ];
        for &(len, expected_hex) in cases {
            let input = blake3_vector_input(len);
            assert_eq!(
                blake3_256(&input),
                hex_decode_32(expected_hex),
                "BLAKE3-256 mismatch at Merkle reduction length {len}"
            );
        }

        // Streaming across block, chunk, and multi-chunk Merkle boundaries must
        // match single-shot hashing, and finalize() must remain idempotent.
        let large = blake3_vector_input(102400);
        let expected =
            hex_decode_32("bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085");
        let mut h = Blake3Hasher::default();
        let mut pos = 0;
        for step in [1, 63, 64, 65, 1023, 1024, 1025, 2049, 4097, 8191, 16385] {
            h.update(&large[pos..pos + step]);
            pos += step;
        }
        h.update(&large[pos..]);
        assert_eq!(h.finalize(), expected);
        assert_eq!(h.finalize(), expected);
    }

    #[test]
    fn component_identity_binds_manifest_hash_and_image() {
        let mh = blake3_256(b"manifest-record");
        let id1 = component_identity(&mh, b"\x7fELF-image-v1");
        let id2 = component_identity(&mh, b"\x7fELF-image-v2");
        assert_ne!(id1, id2);

        let mut expected = Vec::new();
        expected.extend_from_slice(&mh);
        expected.extend_from_slice(b"\x7fELF-image-v1");
        assert_eq!(id1, blake3_256(&expected));
    }

    #[test]
    fn golden_manifest_wire_vector_round_trip() {
        // Committed golden manifest byte-vector for cross-language parity with
        // `tools/scripts/manifest_compile.py`.
        //
        // Component:
        //   name = "soliton-init"
        //   program = "soliton-init"
        //   isolation = Isolated (2)
        //   restart_policy = OnFault (1)
        //   max_restarts = 3, budget_window_ms = 60_000, backoff_ms = 100
        //   memory_bytes = 16_777_216 (16 MiB), threads = 4
        //   provides = ["init.lifecycle"]
        //   needs = ["kernel.console"]
        //   bind = []
        //   state_schema = "soliton.init.v1"
        const GOLDEN_PAYLOAD: &[u8] = &[
            // name = "soliton-init" (12)
            12, 0, b's', b'o', b'l', b'i', b't', b'o', b'n', b'-', b'i', b'n', b'i', b't',
            // program = "soliton-init" (12)
            12, 0, b's', b'o', b'l', b'i', b't', b'o', b'n', b'-', b'i', b'n', b'i', b't',
            // provides = ["init.lifecycle"] (count=1, len=14)
            1, 0, 14, 0, b'i', b'n', b'i', b't', b'.', b'l', b'i', b'f', b'e', b'c', b'y', b'c',
            b'l', b'e', // needs = ["kernel.console"] (count=1, len=14)
            1, 0, 14, 0, b'k', b'e', b'r', b'n', b'e', b'l', b'.', b'c', b'o', b'n', b's', b'o',
            b'l', b'e', // bind = [] (count=0)
            0, 0, // state_schema = "soliton.init.v1" (15)
            15, 0, b's', b'o', b'l', b'i', b't', b'o', b'n', b'.', b'i', b'n', b'i', b't', b'.',
            b'v', b'1',
        ];
        const GOLDEN_HEADER_ZEROED: [u8; HEADER_SIZE] = [
            b'S', b'O', b'L', b'M', // magic
            1, 0, // version = 1
            2, // isolation = Isolated
            1, // restart_policy = OnFault
            3, 0, 0, 0, // max_restarts = 3
            0x60, 0xEA, 0x00, 0x00, // budget_window_ms = 60_000
            100, 0, 0, 0, // backoff_ms = 100
            0, 0, 0, 0, // _pad = [0; 4]
            0x00, 0x00, 0x00, 0x01, 0, 0, 0, 0, // memory_bytes = 16 MiB
            4, 0, 0, 0, // threads = 4
            83, 0, 0, 0, // payload_len = 83
            // identity_hash (zeroed for hash input)
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0,
        ];

        assert_eq!(GOLDEN_PAYLOAD.len(), 83);
        let built = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::OnFault,
            3,
            60_000,
            100,
            16 * 1024 * 1024,
            4,
            "soliton-init",
            "soliton-init",
            &["init.lifecycle"],
            &["kernel.console"],
            &[],
            "soliton.init.v1",
        );
        assert_eq!(&built[..40], &GOLDEN_HEADER_ZEROED[..40]);
        assert_eq!(&built[HEADER_SIZE..], GOLDEN_PAYLOAD);

        // Verify the decoded zero-copy view matches every field.
        let m = CompiledManifest::decode(&built).expect("golden manifest must decode");
        assert_eq!(m.isolation(), IsolationProfile::Isolated);
        assert_eq!(m.restart_policy(), RestartPolicy::OnFault);
        assert_eq!(m.header().max_restarts, 3);
        assert_eq!(m.header().budget_window_ms, 60_000);
        assert_eq!(m.header().backoff_ms, 100);
        assert_eq!(m.header().memory_bytes, 16 * 1024 * 1024);
        assert_eq!(m.header().threads, 4);
        assert_eq!(m.name(), "soliton-init");
        assert_eq!(m.program(), "soliton-init");
        assert_eq!(m.provides().len(), 1);
        assert_eq!(m.provides().get(0), Some("init.lifecycle"));
        assert_eq!(m.needs().len(), 1);
        assert_eq!(m.needs().get(0), Some("kernel.console"));
        assert!(m.bind().is_empty());
        assert_eq!(m.state_schema(), "soliton.init.v1");

        // Pin the exact golden BLAKE3-256 identity hash over GOLDEN_HEADER_ZEROED || GOLDEN_PAYLOAD.
        let mut preimage = Vec::with_capacity(HEADER_SIZE + GOLDEN_PAYLOAD.len());
        preimage.extend_from_slice(&GOLDEN_HEADER_ZEROED);
        preimage.extend_from_slice(GOLDEN_PAYLOAD);
        assert_eq!(m.identity_hash(), &blake3_256(&preimage));
    }

    #[test]
    fn reject_corrupt_header_padding_discriminants_and_hash() {
        let valid = build_manifest_bytes(
            IsolationProfile::Fused,
            RestartPolicy::Always,
            5,
            10_000,
            50,
            4 * 1024 * 1024,
            2,
            "soliton-net",
            "soliton-net",
            &["net.stack"],
            &["nic.virtio"],
            &["pci:1af4:1000"],
            "soliton.net.v1",
        );

        // Truncated header
        assert_eq!(
            CompiledManifest::decode(&valid[..HEADER_SIZE - 1]).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(0)
        );

        // Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            CompiledManifest::decode(&bad_magic).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(0)
        );

        // Bad version
        let mut bad_ver = valid.clone();
        bad_ver[4] = 2;
        assert_eq!(
            CompiledManifest::decode(&bad_ver).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(4)
        );

        // Invalid IsolationProfile discriminant
        let mut bad_iso = valid.clone();
        bad_iso[6] = 4;
        assert_eq!(
            CompiledManifest::decode(&bad_iso).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(6)
        );

        // Invalid RestartPolicy discriminant
        let mut bad_restart = valid.clone();
        bad_restart[7] = 3;
        assert_eq!(
            CompiledManifest::decode(&bad_restart).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(7)
        );

        // Non-zero padding bytes
        let mut bad_pad = valid.clone();
        bad_pad[22] = 0xFF;
        assert_eq!(
            CompiledManifest::decode(&bad_pad).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(20)
        );

        // payload_len mismatch (extra trailing byte)
        let mut bad_len = valid.clone();
        bad_len.push(0);
        assert_eq!(
            CompiledManifest::decode(&bad_len).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(36)
        );

        // Hash mismatch (flip a bit in identity_hash)
        let mut bad_hash = valid.clone();
        bad_hash[40] ^= 0x01;
        assert_eq!(
            CompiledManifest::decode(&bad_hash).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(40)
        );

        // Hash mismatch (flip a bit in payload)
        let mut bad_payload = valid;
        let last = bad_payload.len() - 1;
        bad_payload[last] ^= 0x01;
        assert_eq!(
            CompiledManifest::decode(&bad_payload).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(40)
        );
    }

    fn wrap_raw_payload(isolation: IsolationProfile, payload: &[u8]) -> Vec<u8> {
        let mut header = CompiledManifestHeader {
            magic: MANIFEST_MAGIC,
            version: MANIFEST_VERSION,
            isolation: isolation.as_u8(),
            restart_policy: RestartPolicy::Never.as_u8(),
            max_restarts: 0,
            budget_window_ms: 0,
            backoff_ms: 0,
            _pad: [0u8; 4],
            memory_bytes: 1024 * 1024,
            threads: 1,
            payload_len: payload.len() as u32,
            identity_hash: [0u8; 32],
        };
        header.identity_hash = manifest_identity_hash(&header, payload);

        let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
        out.extend_from_slice(&header.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn reject_missing_state_schema_with_admission_no_state_tree() {
        let missing_schema = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            "soliton-broken",
            "soliton-broken",
            &[],
            &[],
            &[],
            "",
        );
        assert_eq!(
            CompiledManifest::decode(&missing_schema).unwrap_err(),
            ADMISSION_NO_STATE_TREE
        );
    }

    #[test]
    fn reject_empty_name_program_and_table_entries_with_exact_offsets() {
        // Empty `name` reports offset HEADER_SIZE (72).
        let empty_name = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            "",
            "soliton-ok",
            &[],
            &[],
            &[],
            "soliton.ok.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&empty_name).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(HEADER_SIZE as u32)
        );

        // Empty `program` must report the start of `program`, NOT `program_start + 2`.
        let name = "soliton-ok";
        let program_offset = (HEADER_SIZE + 2 + name.len()) as u32;
        let empty_program = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            name,
            "",
            &[],
            &[],
            &[],
            "soliton.ok.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&empty_program).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(program_offset)
        );

        // Empty entry in `provides` (second element) reports that entry's start offset.
        let prog = "soliton-ok";
        let provides_start = HEADER_SIZE + 2 + name.len() + 2 + prog.len();
        let second_entry_offset = (provides_start + 2 + 2 + "ep.a".len()) as u32;
        let empty_provides = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            name,
            prog,
            &["ep.a", ""],
            &[],
            &[],
            "soliton.ok.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&empty_provides).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(second_entry_offset)
        );

        // Empty entry in `needs` reports that entry's start offset.
        let needs_entry_offset = (provides_start + 2 + 2) as u32;
        let empty_needs = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            name,
            prog,
            &[],
            &[""],
            &[],
            "soliton.ok.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&empty_needs).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(needs_entry_offset)
        );

        // Empty entry in `bind` reports that entry's start offset.
        let bind_entry_offset = (provides_start + 2 + 2 + 2) as u32;
        let empty_bind = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            name,
            prog,
            &[],
            &[],
            &[""],
            "soliton.ok.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&empty_bind).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(bind_entry_offset)
        );
    }

    #[test]
    fn reject_truncated_payload_invalid_utf8_and_trailing_bytes_with_valid_hash() {
        // 1. Empty payload: read_u16 for `name` fails at HEADER_SIZE.
        let empty_payload = wrap_raw_payload(IsolationProfile::Isolated, &[]);
        assert_eq!(
            CompiledManifest::decode(&empty_payload).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(HEADER_SIZE as u32)
        );

        // 2. Single-byte truncated u16 length prefix fails at HEADER_SIZE.
        let one_byte = wrap_raw_payload(IsolationProfile::Isolated, &[0x05]);
        assert_eq!(
            CompiledManifest::decode(&one_byte).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(HEADER_SIZE as u32)
        );

        // 3. Declared string length exceeds remaining payload bytes.
        let trunc_str = wrap_raw_payload(IsolationProfile::Isolated, &[5, 0, b'a', b'b', b'c']);
        assert_eq!(
            CompiledManifest::decode(&trunc_str).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(HEADER_SIZE as u32)
        );

        // 4. Truncated table count (missing `provides` u16).
        let mut trunc_table_count = Vec::new();
        encode_str(&mut trunc_table_count, "soliton-a");
        encode_str(&mut trunc_table_count, "soliton-a");
        let provides_offset = (HEADER_SIZE + trunc_table_count.len()) as u32;
        trunc_table_count.push(0x01); // only 1 byte of u16 count
        let raw = wrap_raw_payload(IsolationProfile::Isolated, &trunc_table_count);
        assert_eq!(
            CompiledManifest::decode(&raw).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(provides_offset)
        );

        // 5. Truncated table entry body.
        let mut trunc_table_entry = Vec::new();
        encode_str(&mut trunc_table_entry, "soliton-a");
        encode_str(&mut trunc_table_entry, "soliton-a");
        trunc_table_entry.extend_from_slice(&1u16.to_le_bytes());
        let entry_offset = (HEADER_SIZE + trunc_table_entry.len()) as u32;
        trunc_table_entry.extend_from_slice(&4u16.to_le_bytes());
        trunc_table_entry.extend_from_slice(b"ab");
        let raw = wrap_raw_payload(IsolationProfile::Isolated, &trunc_table_entry);
        assert_eq!(
            CompiledManifest::decode(&raw).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(entry_offset)
        );

        // 6. Invalid UTF-8 in `name`.
        let mut bad_utf8_name = Vec::new();
        bad_utf8_name.extend_from_slice(&2u16.to_le_bytes());
        bad_utf8_name.extend_from_slice(&[0xFF, 0xFE]);
        let raw = wrap_raw_payload(IsolationProfile::Isolated, &bad_utf8_name);
        assert_eq!(
            CompiledManifest::decode(&raw).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(HEADER_SIZE as u32)
        );

        // 7. Invalid UTF-8 in `program`.
        let mut bad_utf8_program = Vec::new();
        encode_str(&mut bad_utf8_program, "soliton-a");
        let prog_offset = (HEADER_SIZE + bad_utf8_program.len()) as u32;
        bad_utf8_program.extend_from_slice(&2u16.to_le_bytes());
        bad_utf8_program.extend_from_slice(&[0x80, 0x81]);
        let raw = wrap_raw_payload(IsolationProfile::Isolated, &bad_utf8_program);
        assert_eq!(
            CompiledManifest::decode(&raw).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(prog_offset)
        );

        // 8. Invalid UTF-8 in `provides` table entry.
        let mut bad_utf8_table = Vec::new();
        encode_str(&mut bad_utf8_table, "soliton-a");
        encode_str(&mut bad_utf8_table, "soliton-a");
        bad_utf8_table.extend_from_slice(&1u16.to_le_bytes());
        let bad_entry_offset = (HEADER_SIZE + bad_utf8_table.len()) as u32;
        bad_utf8_table.extend_from_slice(&2u16.to_le_bytes());
        bad_utf8_table.extend_from_slice(&[0xC3, 0x28]);
        let raw = wrap_raw_payload(IsolationProfile::Isolated, &bad_utf8_table);
        assert_eq!(
            CompiledManifest::decode(&raw).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(bad_entry_offset)
        );

        // 9. Invalid UTF-8 in `state_schema`.
        let mut bad_utf8_schema = Vec::new();
        encode_str(&mut bad_utf8_schema, "soliton-a");
        encode_str(&mut bad_utf8_schema, "soliton-a");
        encode_table(&mut bad_utf8_schema, &[]);
        encode_table(&mut bad_utf8_schema, &[]);
        encode_table(&mut bad_utf8_schema, &[]);
        let schema_offset = (HEADER_SIZE + bad_utf8_schema.len()) as u32;
        bad_utf8_schema.extend_from_slice(&2u16.to_le_bytes());
        bad_utf8_schema.extend_from_slice(&[0xED, 0xA0]);
        let raw = wrap_raw_payload(IsolationProfile::Isolated, &bad_utf8_schema);
        assert_eq!(
            CompiledManifest::decode(&raw).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(schema_offset)
        );

        // 10. Trailing payload bytes after valid `state_schema` (with valid recomputed hash).
        let mut trailing_valid = Vec::new();
        encode_str(&mut trailing_valid, "soliton-a");
        encode_str(&mut trailing_valid, "soliton-a");
        encode_table(&mut trailing_valid, &[]);
        encode_table(&mut trailing_valid, &[]);
        encode_table(&mut trailing_valid, &[]);
        encode_str(&mut trailing_valid, "soliton.a.v1");
        let trailing_offset = (HEADER_SIZE + trailing_valid.len()) as u32;
        trailing_valid.push(0x42);
        let raw = wrap_raw_payload(IsolationProfile::Isolated, &trailing_valid);
        assert_eq!(
            CompiledManifest::decode(&raw).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(trailing_offset)
        );

        // 11. Trailing bytes combined with empty `state_schema` must fail framing
        // BEFORE admission checks (ARGUMENT_INVALID_FIELD, not ADMISSION_NO_STATE_TREE).
        let mut trailing_empty_schema = Vec::new();
        encode_str(&mut trailing_empty_schema, "soliton-a");
        encode_str(&mut trailing_empty_schema, "soliton-a");
        encode_table(&mut trailing_empty_schema, &[]);
        encode_table(&mut trailing_empty_schema, &[]);
        encode_table(&mut trailing_empty_schema, &[]);
        encode_str(&mut trailing_empty_schema, "");
        let trailing_empty_offset = (HEADER_SIZE + trailing_empty_schema.len()) as u32;
        trailing_empty_schema.extend_from_slice(&[0xDE, 0xAD]);
        let raw = wrap_raw_payload(IsolationProfile::Isolated, &trailing_empty_schema);
        assert_eq!(
            CompiledManifest::decode(&raw).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(trailing_empty_offset)
        );
    }

    #[test]
    fn payload_cursor_wire_offset_saturates_at_u32_max() {
        let exact_max = PayloadCursor {
            bytes: &[],
            offset: (u32::MAX as usize) - HEADER_SIZE,
        };
        assert_eq!(exact_max.wire_offset(), u32::MAX);

        let one_past_max = PayloadCursor {
            bytes: &[],
            offset: (u32::MAX as usize) - HEADER_SIZE + 1,
        };
        assert_eq!(one_past_max.wire_offset(), u32::MAX);

        let max_payload_offset = PayloadCursor {
            bytes: &[],
            offset: u32::MAX as usize,
        };
        assert_eq!(max_payload_offset.wire_offset(), u32::MAX);

        let extreme = PayloadCursor {
            bytes: &[],
            offset: usize::MAX,
        };
        assert_eq!(extreme.wire_offset(), u32::MAX);
    }

    #[test]
    fn reject_dangerous_identifier_bytes_and_non_soliton_programs() {
        // Dangerous `name` values: NUL, control, DEL, whitespace, path separators, traversal.
        for bad_name in [
            "soliton\0init",
            "soliton\ninit",
            "soliton\x7finit",
            "soliton init",
            "   ",
            "foo/bar",
            "foo\\bar",
            ".",
            "..",
            "foo..bar",
        ] {
            let raw = build_manifest_bytes(
                IsolationProfile::Isolated,
                RestartPolicy::Never,
                0,
                0,
                0,
                1024 * 1024,
                1,
                bad_name,
                "soliton-ok",
                &[],
                &[],
                &[],
                "soliton.ok.v1",
            );
            assert_eq!(
                CompiledManifest::decode(&raw).unwrap_err(),
                ARGUMENT_INVALID_FIELD.with_detail(HEADER_SIZE as u32),
                "expected name `{bad_name:?}` to be rejected"
            );
        }

        // Non-ADR-021 or dangerous `program` values.
        let name = "soliton-ok";
        let program_offset = (HEADER_SIZE + 2 + name.len()) as u32;
        for bad_program in [
            "init",
            "sol-init",
            "soliton-",
            "soliton-.",
            "soliton-..",
            "soliton-a..b",
            "soliton-a.",
            "soliton-.a",
            "soliton-a/b",
            "soliton-a\\b",
            "soliton-a\0b",
            "soliton-a\nb",
            "soliton-a b",
        ] {
            let raw = build_manifest_bytes(
                IsolationProfile::Isolated,
                RestartPolicy::Never,
                0,
                0,
                0,
                1024 * 1024,
                1,
                name,
                bad_program,
                &[],
                &[],
                &[],
                "soliton.ok.v1",
            );
            assert_eq!(
                CompiledManifest::decode(&raw).unwrap_err(),
                ARGUMENT_INVALID_FIELD.with_detail(program_offset),
                "expected program `{bad_program:?}` to be rejected"
            );
        }

        // Dangerous table entries in `provides`, `needs`, and `bind`.
        let prog = "soliton-ok";
        let provides_entry_offset = (HEADER_SIZE + 2 + name.len() + 2 + prog.len() + 2) as u32;
        let needs_entry_offset = provides_entry_offset + 2;
        let bind_entry_offset = needs_entry_offset + 2;
        for bad_entry in ["ep\0x", "ep\tx", "ep x", "ep/x", "ep\\x", "..", ".", "   "] {
            let bad_prov = build_manifest_bytes(
                IsolationProfile::Isolated,
                RestartPolicy::Never,
                0,
                0,
                0,
                1024 * 1024,
                1,
                name,
                prog,
                &[bad_entry],
                &[],
                &[],
                "soliton.ok.v1",
            );
            assert_eq!(
                CompiledManifest::decode(&bad_prov).unwrap_err(),
                ARGUMENT_INVALID_FIELD.with_detail(provides_entry_offset),
                "expected provides entry `{bad_entry:?}` to be rejected"
            );

            let bad_needs = build_manifest_bytes(
                IsolationProfile::Isolated,
                RestartPolicy::Never,
                0,
                0,
                0,
                1024 * 1024,
                1,
                name,
                prog,
                &[],
                &[bad_entry],
                &[],
                "soliton.ok.v1",
            );
            assert_eq!(
                CompiledManifest::decode(&bad_needs).unwrap_err(),
                ARGUMENT_INVALID_FIELD.with_detail(needs_entry_offset),
                "expected needs entry `{bad_entry:?}` to be rejected"
            );

            let bad_bind = build_manifest_bytes(
                IsolationProfile::Isolated,
                RestartPolicy::Never,
                0,
                0,
                0,
                1024 * 1024,
                1,
                name,
                prog,
                &[],
                &[],
                &[bad_entry],
                "soliton.ok.v1",
            );
            assert_eq!(
                CompiledManifest::decode(&bad_bind).unwrap_err(),
                ARGUMENT_INVALID_FIELD.with_detail(bind_entry_offset),
                "expected bind entry `{bad_entry:?}` to be rejected"
            );
        }

        // Whitespace-only, NUL/control-only, and malformed `state_schema` values
        // must fail closed rather than bypassing ADMISSION_NO_STATE_TREE.
        let schema_offset = (HEADER_SIZE + 2 + name.len() + 2 + prog.len() + 2 + 2 + 2) as u32;
        for bad_schema in [
            " ",
            "   ",
            "\t\r\n",
            "\u{00a0}",
            "\0",
            "\x1f",
            "soliton\0.v1",
            "soliton v1",
            "soliton/v1",
            "../v1",
            ".",
        ] {
            let raw = build_manifest_bytes(
                IsolationProfile::Isolated,
                RestartPolicy::Never,
                0,
                0,
                0,
                1024 * 1024,
                1,
                name,
                prog,
                &[],
                &[],
                &[],
                bad_schema,
            );
            assert_eq!(
                CompiledManifest::decode(&raw).unwrap_err(),
                ARGUMENT_INVALID_FIELD.with_detail(schema_offset),
                "expected state_schema `{bad_schema:?}` to be rejected"
            );
        }
    }

    #[test]
    fn reject_duplicate_and_oversized_string_tables() {
        let name = "soliton-ok";
        let prog = "soliton-ok";
        let provides_start = HEADER_SIZE + 2 + name.len() + 2 + prog.len();

        // Adjacent duplicate in `provides`.
        let dup_adj_offset = (provides_start + 2 + 2 + "ep.a".len()) as u32;
        let dup_prov_adj = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            name,
            prog,
            &["ep.a", "ep.a"],
            &[],
            &[],
            "soliton.ok.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&dup_prov_adj).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(dup_adj_offset)
        );

        // Non-adjacent duplicate in `provides`.
        let dup_nonadj_offset = (provides_start + 2 + 2 + "ep.a".len() + 2 + "ep.b".len()) as u32;
        let dup_prov_nonadj = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            name,
            prog,
            &["ep.a", "ep.b", "ep.a"],
            &[],
            &[],
            "soliton.ok.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&dup_prov_nonadj).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(dup_nonadj_offset)
        );

        // Duplicate in `needs`.
        let needs_start = provides_start + 2;
        let dup_needs_offset = (needs_start + 2 + 2 + "cap.x".len()) as u32;
        let dup_needs = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            name,
            prog,
            &[],
            &["cap.x", "cap.x"],
            &[],
            "soliton.ok.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&dup_needs).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(dup_needs_offset)
        );

        // Duplicate in `bind`.
        let bind_start = needs_start + 2;
        let dup_bind_offset = (bind_start + 2 + 2 + "pci:1af4:1000".len()) as u32;
        let dup_bind = build_manifest_bytes(
            IsolationProfile::Isolated,
            RestartPolicy::Never,
            0,
            0,
            0,
            1024 * 1024,
            1,
            name,
            prog,
            &[],
            &[],
            &["pci:1af4:1000", "pci:1af4:1000"],
            "soliton.ok.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&dup_bind).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(dup_bind_offset)
        );

        // Oversized table count (> MAX_TABLE_ENTRIES) rejected at table count offset.
        let mut oversized = Vec::new();
        encode_str(&mut oversized, name);
        encode_str(&mut oversized, prog);
        let count_offset = (HEADER_SIZE + oversized.len()) as u32;
        oversized.extend_from_slice(&(MAX_TABLE_ENTRIES + 1).to_le_bytes());
        let raw = wrap_raw_payload(IsolationProfile::Isolated, &oversized);
        assert_eq!(
            CompiledManifest::decode(&raw).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(count_offset)
        );
    }

    #[test]
    fn reject_sandboxed_manifest_with_device_bindings_and_accept_without() {
        let name = "app-demo";
        let prog = "soliton-app.wasm";
        let bind_offset = (HEADER_SIZE + 2 + name.len() + 2 + prog.len() + 2 + 2) as u32;

        // Sandboxed + non-empty `bind` violates no-IOMMU ADR-002/ADR-009.
        let bad_sandbox = build_manifest_bytes(
            IsolationProfile::Sandboxed,
            RestartPolicy::Never,
            0,
            0,
            0,
            8 * 1024 * 1024,
            1,
            name,
            prog,
            &[],
            &[],
            &["pci:1af4:1000"],
            "soliton.app.v1",
        );
        assert_eq!(
            CompiledManifest::decode(&bad_sandbox).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(bind_offset)
        );

        // Structural violation (Sandboxed + bind) takes precedence over ADMISSION_NO_STATE_TREE.
        let bad_sandbox_no_schema = build_manifest_bytes(
            IsolationProfile::Sandboxed,
            RestartPolicy::Never,
            0,
            0,
            0,
            8 * 1024 * 1024,
            1,
            name,
            prog,
            &[],
            &[],
            &["pci:1af4:1000"],
            "",
        );
        assert_eq!(
            CompiledManifest::decode(&bad_sandbox_no_schema).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(bind_offset)
        );

        // Sandboxed with empty `bind` decodes cleanly.
        let ok_sandbox = build_manifest_bytes(
            IsolationProfile::Sandboxed,
            RestartPolicy::Never,
            0,
            0,
            0,
            8 * 1024 * 1024,
            1,
            name,
            prog,
            &["app.ui"],
            &["display.surface"],
            &[],
            "soliton.app.v1",
        );
        let decoded = CompiledManifest::decode(&ok_sandbox).expect("valid sandboxed manifest");
        assert_eq!(decoded.isolation(), IsolationProfile::Sandboxed);
        assert_eq!(decoded.name(), name);
        assert_eq!(decoded.program(), prog);
        assert!(decoded.bind().is_empty());

        // Isolated and Fused profiles remain permitted to declare device bindings.
        for profile in [IsolationProfile::Isolated, IsolationProfile::Fused] {
            let ok_driver = build_manifest_bytes(
                profile,
                RestartPolicy::OnFault,
                3,
                60_000,
                50,
                16 * 1024 * 1024,
                2,
                "driver-virtio",
                "soliton-driver-virtio",
                &["block", "net"],
                &["pci-device", "iommu-domain"],
                &["pci:1af4:1000", "pci:1af4:1041"],
                "soliton.driver.virtio.v1",
            );
            let m = CompiledManifest::decode(&ok_driver).expect("driver manifest must decode");
            assert_eq!(m.isolation(), profile);
            assert_eq!(m.bind().len(), 2);
            assert_eq!(m.bind().get(1), Some("pci:1af4:1041"));
        }
    }
}
