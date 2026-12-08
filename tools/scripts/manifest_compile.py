#!/usr/bin/env -S python3 -I
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""Component manifest compiler: `manifest.toml` -> fixed-layout binary record.

The one tool that ever sees TOML (docs/plan/17-architecture.md §4.1, "nothing
above that tool ever sees TOML"). Emits the exact little-endian
`CompiledManifestHeader` + canonical payload wire format pinned by
`kernel/abi/src/manifest.rs` (wire version 1) and cross-checked byte-for-byte
against that module's committed golden vector.

Python 3 stdlib only (ADR-025): `tomllib` parses, `struct` packs, and BLAKE3-256
is a pure-Python port of the `no_std` implementation in `kernel/abi/src/manifest.rs`
(validated here against the official BLAKE3 test vectors). This lives in
`tools/scripts/` rather than `tools/xtask` because xtask is pinned at 3,100 LOC
(tools/toolchain-pins.toml [limits]) and dev scripting is Python-owned per ADR-025.

Usage:
  python3 -I tools/scripts/manifest_compile.py --compile <manifest.toml> --out <path>
  python3 -I tools/scripts/manifest_compile.py --check-all
  python3 -I tools/scripts/manifest_compile.py --selftest
"""

from __future__ import annotations

import argparse
import struct
import sys
import tempfile
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# --- Wire ABI (mirrors kernel/abi/src/manifest.rs; a divergence here is an ABI break) ---
MANIFEST_MAGIC = b"SOLM"
MANIFEST_VERSION = 1
HEADER_SIZE = 72
# Caps worst-case O(n^2) duplicate detection so untrusted manifests cannot buy
# quadratic CPU with a big table (kernel/abi/src/manifest.rs MAX_TABLE_ENTRIES).
MAX_TABLE_ENTRIES = 1024

# `#[repr(C)]` little-endian header: magic [u8;4], version u16, isolation u8,
# restart_policy u8, max_restarts u32, budget_window_ms u32, backoff_ms u32,
# explicit zero pad [u8;4], memory_bytes u64, threads u32, payload_len u32,
# identity_hash [u8;32]. Offsets 0/4/6/7/8/12/16/20/24/32/36/40 are pinned by
# const asserts in kernel/abi/src/manifest.rs:159-170.
_HEADER = struct.Struct("<4sHBBIII4xQII32s")

# 8-byte SolError wire encoding (kernel/abi/src/error.rs:34-53): u8 domain,
# u8 flags, u16 code, u32 detail. The compiler reports the same closed codes the
# kernel's admission path would, so a refused manifest names its future refusal.
_SOL_ERROR = struct.Struct("<BBHI")
DOMAIN_ADMISSION = 2
DOMAIN_ARGUMENT = 5
ERR_ADMISSION_NO_STATE_TREE = (DOMAIN_ADMISSION, 2)  # kernel/abi/src/error_gen.rs:55
ERR_ARGUMENT_INVALID_FIELD = (DOMAIN_ARGUMENT, 1)  # kernel/abi/src/error_gen.rs:87
_CODE_NAMES = {
    ERR_ADMISSION_NO_STATE_TREE: "ADMISSION_NO_STATE_TREE",
    ERR_ARGUMENT_INVALID_FIELD: "ARGUMENT_INVALID_FIELD",
}

ISOLATION_PROFILES = {"frame": 0, "fused": 1, "isolated": 2, "sandboxed": 3}
RESTART_POLICIES = {"never": 0, "on_fault": 1, "always": 2}
_U16_MAX = 0xFFFF
_U32_MAX = 0xFFFFFFFF
_U64_MAX = 0xFFFF_FFFF_FFFF_FFFF


class ManifestError(Exception):
    """A manifest the compiler refuses, carrying the closed SolError (domain, code)."""

    def __init__(self, code: tuple[int, int], message: str) -> None:
        super().__init__(message)
        self.code = code

    @property
    def code_name(self) -> str:
        return _CODE_NAMES[self.code]

    @property
    def wire_bytes(self) -> bytes:
        return _SOL_ERROR.pack(self.code[0], 0, self.code[1], 0)


# ============================================================================
# Pure-Python BLAKE3-256 — port of kernel/abi/src/manifest.rs:647-1019.
# Validated against official BLAKE3 test vectors in --selftest: the manifest
# identity hash is only as trustworthy as this port, so the vectors are a gate,
# not decoration.
# ============================================================================

_MASK = 0xFFFFFFFF
_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
_MSG_PERMUTATION = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_BLOCK_LEN = 64
_CHUNK_LEN = 1024
_CHUNK_START = 1 << 0
_CHUNK_END = 1 << 1
_PARENT = 1 << 2
_ROOT = 1 << 3


def _rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & _MASK


def _g(state: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = (state[a] + state[b] + mx) & _MASK
    state[d] = _rotr(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & _MASK
    state[b] = _rotr(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b] + my) & _MASK
    state[d] = _rotr(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & _MASK
    state[b] = _rotr(state[b] ^ state[c], 7)


def _round(state: list[int], m: list[int]) -> None:
    _g(state, 0, 4, 8, 12, m[0], m[1])
    _g(state, 1, 5, 9, 13, m[2], m[3])
    _g(state, 2, 6, 10, 14, m[4], m[5])
    _g(state, 3, 7, 11, 15, m[6], m[7])
    _g(state, 0, 5, 10, 15, m[8], m[9])
    _g(state, 1, 6, 11, 12, m[10], m[11])
    _g(state, 2, 7, 8, 13, m[12], m[13])
    _g(state, 3, 4, 9, 14, m[14], m[15])


def _compress(
    cv: list[int], block_words: list[int], counter: int, block_len: int, flags: int,
) -> list[int]:
    # 16-word state: chaining value, IV[0..4], counter lo/hi, block_len, flags
    # (kernel/abi/src/manifest.rs compress, lines 713-730).
    state = [
        *cv, *_IV[:4],
        counter & _MASK, (counter >> 32) & _MASK, block_len, flags,
    ]
    m = list(block_words)
    for i in range(7):
        _round(state, m)
        if i < 6:
            m[:] = [m[_MSG_PERMUTATION[j]] for j in range(16)]
    for i in range(8):
        state[i] ^= state[i + 8]
        state[i + 8] ^= cv[i]
    return state


def _words_from_le_bytes_64(block: bytes) -> list[int]:
    return list(struct.unpack("<16I", block))


def _parent_cv(left_cv: list[int], right_cv: list[int]) -> list[int]:
    return _compress(list(_IV), [*left_cv, *right_cv], 0, _BLOCK_LEN, _PARENT)[:8]


class _ChunkState:
    __slots__ = ("block", "block_len", "blocks_compressed", "counter", "cv")

    def __init__(self, counter: int) -> None:
        self.counter = counter
        self.cv = list(_IV)
        self.block = bytearray(_BLOCK_LEN)
        self.block_len = 0
        self.blocks_compressed = 0

    def total_len(self) -> int:
        return _BLOCK_LEN * self.blocks_compressed + self.block_len

    def start_flag(self) -> int:
        return _CHUNK_START if self.blocks_compressed == 0 else 0

    def update(self, data: bytes) -> None:
        pos = 0
        while pos < len(data):
            if self.block_len == _BLOCK_LEN:
                self.cv = _compress(
                    self.cv, _words_from_le_bytes_64(bytes(self.block)),
                    self.counter, _BLOCK_LEN, self.start_flag(),
                )[:8]
                self.blocks_compressed += 1
                self.block = bytearray(_BLOCK_LEN)
                self.block_len = 0
            take = min(_BLOCK_LEN - self.block_len, len(data) - pos)
            self.block[self.block_len:self.block_len + take] = data[pos:pos + take]
            self.block_len += take
            pos += take

    def output_cv(self) -> list[int]:
        return self._compress_output(0)[:8]

    def _compress_output(self, extra_flag: int) -> list[int]:
        return _compress(
            self.cv, _words_from_le_bytes_64(bytes(self.block)),
            self.counter, self.block_len, self.start_flag() | _CHUNK_END | extra_flag,
        )


class Blake3:
    """Incremental BLAKE3-256 hasher (default hash mode, no key)."""

    def __init__(self) -> None:
        self._cv_stack: list[list[int]] = []
        self._chunk = _ChunkState(0)

    def update(self, data: bytes) -> None:
        pos = 0
        while pos < len(data):
            if self._chunk.total_len() == _CHUNK_LEN:
                chunk_cv = self._chunk.output_cv()
                total_chunks = self._chunk.counter + 1
                new_cv, remaining = chunk_cv, total_chunks
                while remaining & 1 == 0:
                    new_cv = _parent_cv(self._cv_stack.pop(), new_cv)
                    remaining >>= 1
                self._cv_stack.append(new_cv)
                self._chunk = _ChunkState(total_chunks)
            take = min(_CHUNK_LEN - self._chunk.total_len(), len(data) - pos)
            self._chunk.update(data[pos:pos + take])
            pos += take

    def finalize(self) -> bytes:
        # Mirror Blake3Hasher::finalize (kernel/abi/src/manifest.rs:991-1004):
        # fold the live chunk output up the stack — each stacked cv becomes the
        # LEFT child of the accumulated right side — then run the FINAL node's
        # compress once more with ROOT to derive the 32-byte digest.
        chunk = self._chunk
        output = (
            chunk.cv,
            _words_from_le_bytes_64(bytes(chunk.block)),
            chunk.counter,
            chunk.block_len,
            chunk.start_flag() | _CHUNK_END,
        )
        for cv in reversed(self._cv_stack):
            right_cv = _compress(*output)[:8]
            output = (list(_IV), [*cv, *right_cv], 0, _BLOCK_LEN, _PARENT)
        words = _compress(output[0], output[1], output[2], output[3], output[4] | _ROOT)
        return struct.pack("<8I", *words[:8])


def blake3_256(data: bytes) -> bytes:
    """One-shot BLAKE3-256 digest of `data`."""
    hasher = Blake3()
    hasher.update(data)
    return hasher.finalize()


# ============================================================================
# Schema validation (closed TOML subset) — mirrors the fail-closed decode checks
# in kernel/abi/src/manifest.rs:360-431 so the compiler never emits a record the
# kernel would refuse.
# ============================================================================

def _is_control(ch: str) -> bool:
    # Rust `char::is_control()` == Unicode category Cc (C0, DEL, C1).
    return ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F


def is_valid_identifier(s: str) -> bool:
    # Mirrors is_valid_identifier (kernel/abi/src/manifest.rs:576-583): non-empty,
    # no control/whitespace, no path separators, no `..` traversal, never ".".
    # The compiler is intentionally at least as strict as the Rust decoder.
    return (
        bool(s)
        and s != "."
        and ".." not in s
        and not any(_is_control(c) or c.isspace() or c in "/\\" for c in s)
    )


def is_valid_program(s: str) -> bool:
    # Mirrors is_valid_program (kernel/abi/src/manifest.rs:589-600): ADR-021
    # `soliton-*` with an ASCII [A-Za-z0-9._-] suffix, no `..`, no edge dots.
    if not s.startswith("soliton-"):
        return False
    suffix = s[len("soliton-"):]
    if not suffix or ".." in s or suffix.startswith(".") or suffix.endswith("."):
        return False
    try:
        return all(
            0x30 <= b <= 0x39 or 0x41 <= b <= 0x5A or 0x61 <= b <= 0x7A or b in (0x2D, 0x5F, 0x2E)
            for b in suffix.encode("ascii")
        )
    except UnicodeEncodeError:
        return False


def _err(code: tuple[int, int], message: str) -> ManifestError:
    return ManifestError(code, message)


def _require_str(table: dict, key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"{where}.{key} must be a string, got {type(value).__name__}")
    return value


def _require_uint(table: dict, key: str, where: str, max_value: int, minimum: int = 0) -> int:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"{where}.{key} must be an integer, got {type(value).__name__}")
    if not minimum <= value <= max_value:
        raise _err(
            ERR_ARGUMENT_INVALID_FIELD,
            f"{where}.{key} = {value} outside [{minimum}, {max_value}]",
        )
    return value


def _require_str_list(table: dict, key: str, where: str) -> list[str]:
    value = table.get(key)
    if not isinstance(value, list) or any(not isinstance(e, str) for e in value):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"{where}.{key} must be a list of strings")
    return value


def _validate_str(s: str, what: str) -> bytes:
    """UTF-8 form must fit the u16 length prefix; returns the encoded bytes."""
    raw = s.encode("utf-8")
    if len(raw) > _U16_MAX:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"{what} exceeds u16 length prefix ({len(raw)} bytes)")
    return raw


def _validate_table(items: list[str], what: str) -> None:
    """Bounds, identifier, uniqueness and u16-length checks, shared by the
    parse path (so they run before the admission checks) and the encode path
    (build_payload re-runs them on the canonical values)."""
    if len(items) > MAX_TABLE_ENTRIES:
        raise _err(
            ERR_ARGUMENT_INVALID_FIELD,
            f"{what} has {len(items)} entries above MAX_TABLE_ENTRIES ({MAX_TABLE_ENTRIES})",
        )
    seen: set[str] = set()
    for item in items:
        if not is_valid_identifier(item):
            raise _err(ERR_ARGUMENT_INVALID_FIELD, f"{what} entry {item!r} is not a valid identifier")
        if item in seen:
            raise _err(ERR_ARGUMENT_INVALID_FIELD, f"{what} entry {item!r} is duplicated")
        _validate_str(item, f"{what} entry")
        seen.add(item)


def _encode_str(out: bytearray, s: str, what: str) -> None:
    raw = _validate_str(s, what)
    out += struct.pack("<H", len(raw))
    out += raw


def _encode_table(out: bytearray, items: list[str], what: str) -> None:
    _validate_table(items, what)
    out += struct.pack("<H", len(items))
    for item in items:
        _encode_str(out, item, f"{what} entry")


def _encode_pci_bindings(bind: dict) -> list[str]:
    # Closed device-binding schema: only a `pci` table, entries carrying a
    # `vendor` plus at most one of `device`/`class`, encoded as canonical hex
    # identifiers (same textual family as the golden vectors in
    # kernel/abi/src/manifest.rs, e.g. "pci:1af4:1000").
    entries = bind.get("pci")
    if entries is None:
        # An absent [bind] section is a declaration of zero bindings, not an
        # error ("a declaration most components leave empty is a section, not a
        # field" — the section may be omitted entirely; both compile to []).
        return []
    if not isinstance(entries, list) or any(not isinstance(e, dict) for e in entries):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "[bind].pci must be a list of tables")
    out: list[str] = []
    for entry in entries:
        unknown = set(entry) - {"vendor", "device", "class"}
        if unknown:
            raise _err(ERR_ARGUMENT_INVALID_FIELD, f"[bind].pci entry has unknown keys {sorted(unknown)}")
        if "vendor" not in entry:
            raise _err(ERR_ARGUMENT_INVALID_FIELD, "[bind].pci entry needs `vendor`")
        if "device" in entry and "class" in entry:
            raise _err(ERR_ARGUMENT_INVALID_FIELD, "[bind].pci entry declares both `device` and `class`")
        vendor = _require_uint(entry, "vendor", "[bind].pci", _U16_MAX)
        if "device" in entry:
            device = _require_uint(entry, "device", "[bind].pci", _U16_MAX)
            out.append(f"pci:{vendor:04x}:{device:04x}")
        elif "class" in entry:
            klass = _require_uint(entry, "class", "[bind].pci", _U16_MAX)
            # Fixed 4-digit hex like vendor/device: a u16 class is a 4-hex-digit
            # token (0x0108 -> "0108"); a variable-width :02x would emit the
            # non-canonical "108" and hash a different identity.
            out.append(f"pci:{vendor:04x}:class:{klass:04x}")
        else:
            out.append(f"pci:{vendor:04x}")
    return out


# ============================================================================
# Compile & the compile -> decompile == source fixpoint check (the same shape
# as xtask's manifest fixpoint, RFC 0030: one producer, one verifier).
# ============================================================================

def parse_manifest(doc: dict) -> dict:
    """Validate the closed manifest schema and return canonical field values."""
    unknown_top = set(doc) - {
        "component", "provides", "needs", "bind", "quota", "restart", "state_schema",
    }
    if unknown_top:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown manifest sections {sorted(unknown_top)}")

    component = doc.get("component")
    if not isinstance(component, dict):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "missing [component] section")
    unknown_component = set(component) - {"name", "version", "program", "isolation"}
    if unknown_component:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown [component] keys {sorted(unknown_component)}")

    name = _require_str(component, "name", "[component]")
    if not is_valid_identifier(name):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"[component].name {name!r} is not a valid identifier")
    _validate_str(name, "[component].name")
    program = _require_str(component, "program", "[component]")
    if not is_valid_program(program):
        raise _err(
            ERR_ARGUMENT_INVALID_FIELD,
            f"[component].program {program!r} violates ADR-021 naming (soliton-*)",
        )
    _validate_str(program, "[component].program")
    version = _require_str(component, "version", "[component]")
    parts = version.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"[component].version {version!r} is not semver X.Y.Z")
    # `version` never reaches the wire: the header's version field pins the wire
    # FORMAT (u16, = 1) and identity binds the record content, not the release
    # tag. Reversal condition: a release-indexed identity requirement in §4.1.
    isolation = _require_str(component, "isolation", "[component]")
    if isolation not in ISOLATION_PROFILES:
        raise _err(
            ERR_ARGUMENT_INVALID_FIELD,
            f"[component].isolation {isolation!r} not in {sorted(ISOLATION_PROFILES)} "
            "(declared, never inferred)",
        )

    provides = doc.get("provides")
    if not isinstance(provides, dict):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "missing [provides] section")
    if set(provides) - {"endpoints"}:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown [provides] keys {sorted(set(provides) - {'endpoints'})}")
    endpoints = _require_str_list(provides, "endpoints", "[provides]")
    _validate_table(endpoints, "[provides].endpoints")

    needs = doc.get("needs")
    if not isinstance(needs, dict):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "missing [needs] section")
    if set(needs) - {"resources"}:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown [needs] keys {sorted(set(needs) - {'resources'})}")
    resources = _require_str_list(needs, "resources", "[needs]")
    _validate_table(resources, "[needs].resources")

    bind = doc.get("bind", {})
    if not isinstance(bind, dict):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "[bind] must be a table")
    if set(bind) - {"pci"}:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown [bind] keys {sorted(set(bind) - {'pci'})}")
    bindings = _encode_pci_bindings(bind)
    _validate_table(bindings, "[bind] device bindings")
    if isolation == "sandboxed" and bindings:
        # Sandboxed has no IOMMU domain (ADR-002/ADR-009): device bindings cannot
        # be declared, matching the decode-time refusal.
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "isolation = \"sandboxed\" forbids [bind] device bindings")

    quota = doc.get("quota")
    if not isinstance(quota, dict):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "missing [quota] section")
    if set(quota) - {"memory_bytes", "threads"}:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown [quota] keys {sorted(set(quota) - {'memory_bytes', 'threads'})}")
    memory_bytes = _require_uint(quota, "memory_bytes", "[quota]", _U64_MAX, minimum=1)
    threads = _require_uint(quota, "threads", "[quota]", _U32_MAX, minimum=1)

    restart = doc.get("restart")
    if not isinstance(restart, dict):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "missing [restart] section")
    unknown_restart = set(restart) - {"policy", "max_restarts", "budget_window_ms", "backoff_ms"}
    if unknown_restart:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown [restart] keys {sorted(unknown_restart)}")
    policy = _require_str(restart, "policy", "[restart]")
    if policy not in RESTART_POLICIES:
        raise _err(
            ERR_ARGUMENT_INVALID_FIELD,
            f"[restart].policy {policy!r} not in {sorted(RESTART_POLICIES)} "
            "(docs/research/06-f-decisions.md: restart is a new spawn, never a resurrection)",
        )
    max_restarts = _require_uint(restart, "max_restarts", "[restart]", _U32_MAX)
    budget_window_ms = _require_uint(restart, "budget_window_ms", "[restart]", _U32_MAX)
    backoff_ms = _require_uint(restart, "backoff_ms", "[restart]", _U32_MAX)

    # state_schema is admission, not decoration: a missing declaration (or an
    # empty id) is refused with ADMISSION_NO_STATE_TREE exactly as the kernel
    # decoder refuses it. But ADMISSION applies only to well-formed requests
    # (errors.toml domain comment; kernel/abi/src/manifest.rs:403-418 checks
    # structure first), so malformed sections — a non-table section, unknown
    # keys, a non-string id — are ARGUMENT_INVALID_FIELD and precede the
    # admission refusal.
    if "state_schema" not in doc:
        raise _err(ERR_ADMISSION_NO_STATE_TREE, "manifest declares no [state_schema] (no published state tree)")
    state_schema = doc["state_schema"]
    if not isinstance(state_schema, dict):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"[state_schema] must be a table, got {type(state_schema).__name__}")
    if set(state_schema) - {"id"}:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown [state_schema] keys {sorted(set(state_schema) - {'id'})}")
    if "id" not in state_schema:
        raise _err(ERR_ADMISSION_NO_STATE_TREE, "[state_schema] declares no id (no published state tree)")
    schema_id = state_schema["id"]
    if not isinstance(schema_id, str):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"[state_schema].id must be a string, got {type(schema_id).__name__}")
    if not schema_id:
        raise _err(ERR_ADMISSION_NO_STATE_TREE, "[state_schema].id is empty (no published state tree)")
    if not is_valid_identifier(schema_id):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"[state_schema].id {schema_id!r} is not a valid identifier")
    _validate_str(schema_id, "[state_schema].id")

    return {
        "name": name,
        "program": program,
        "version": version,
        "isolation": isolation,
        "endpoints": endpoints,
        "resources": resources,
        "bindings": bindings,
        "memory_bytes": memory_bytes,
        "threads": threads,
        "restart_policy": policy,
        "max_restarts": max_restarts,
        "budget_window_ms": budget_window_ms,
        "backoff_ms": backoff_ms,
        "state_schema": schema_id,
    }


def build_payload(fields: dict) -> bytes:
    """Canonical payload: name, program, provides, needs, bind, state_schema in
    fixed order (kernel/abi/src/manifest.rs:13-29)."""
    out = bytearray()
    _encode_str(out, fields["name"], "name")
    _encode_str(out, fields["program"], "program")
    _encode_table(out, fields["endpoints"], "provides")
    _encode_table(out, fields["resources"], "needs")
    _encode_table(out, fields["bindings"], "bind")
    _encode_str(out, fields["state_schema"], "state_schema")
    return bytes(out)


def build_header(payload: bytes, fields: dict) -> bytes:
    if len(payload) > _U32_MAX:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"payload of {len(payload)} bytes exceeds u32 payload_len")
    zeroed = _HEADER.pack(
        MANIFEST_MAGIC, MANIFEST_VERSION,
        ISOLATION_PROFILES[fields["isolation"]], RESTART_POLICIES[fields["restart_policy"]],
        fields["max_restarts"], fields["budget_window_ms"], fields["backoff_ms"],
        fields["memory_bytes"], fields["threads"], len(payload), bytes(32),
    )
    # identity_hash = BLAKE3-256(header with identity_hash zeroed || payload)
    # (kernel/abi/src/manifest.rs manifest_identity_hash, lines 619-630).
    identity = blake3_256(zeroed + payload)
    return zeroed[:40] + identity


def compile_manifest(doc: dict) -> bytes:
    """Validate and compile a parsed TOML document into wire bytes."""
    fields = parse_manifest(doc)
    payload = build_payload(fields)
    return build_header(payload, fields) + payload


def decompile(blob: bytes) -> dict:
    """Decode wire bytes back to canonical fields (fixpoint verifier).

    Mirrors every check of CompiledManifest::decode (kernel/abi/src/manifest.rs)
    so the fixpoint in compile_file() cannot bless a record the kernel decoder
    would refuse, and a host tool calling decompile() directly cannot be fed a
    malformed wire blob without it naming the refusal."""
    if len(blob) < HEADER_SIZE:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"record shorter than the {HEADER_SIZE}-byte header")
    magic, version, isolation, restart_policy, max_restarts, budget_window_ms, backoff_ms, memory_bytes, threads, payload_len, identity = (
        _HEADER.unpack(blob[:HEADER_SIZE])
    )
    if magic != MANIFEST_MAGIC:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "bad magic")
    if version != MANIFEST_VERSION:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unsupported wire version {version}")
    if blob[20:24] != b"\x00\x00\x00\x00":
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "non-zero header padding")
    if len(blob) != HEADER_SIZE + payload_len:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"payload_len {payload_len} does not match record size {len(blob)}")
    payload = blob[HEADER_SIZE:]
    # identity_hash covers the header with identity_hash zeroed || payload.
    if blake3_256(blob[:40] + bytes(32) + payload) != identity:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, "identity_hash mismatch")
    if isolation not in ISOLATION_PROFILES.values():
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown isolation discriminant {isolation}")
    if restart_policy not in RESTART_POLICIES.values():
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"unknown restart_policy discriminant {restart_policy}")

    class Cursor:
        def __init__(self, data: bytes) -> None:
            self.data = data
            self.pos = 0

        def take_str(self) -> str:
            try:
                (length,) = struct.unpack_from("<H", self.data, self.pos)
            except struct.error as exc:
                raise _err(ERR_ARGUMENT_INVALID_FIELD, "truncated string length") from exc
            self.pos += 2
            raw = self.data[self.pos:self.pos + length]
            if len(raw) != length:
                raise _err(ERR_ARGUMENT_INVALID_FIELD, "truncated string field")
            self.pos += length
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise _err(ERR_ARGUMENT_INVALID_FIELD, "invalid UTF-8 in string field") from exc

        def take_table(self) -> list[str]:
            try:
                (count,) = struct.unpack_from("<H", self.data, self.pos)
            except struct.error as exc:
                raise _err(ERR_ARGUMENT_INVALID_FIELD, "truncated table count") from exc
            self.pos += 2
            if count > MAX_TABLE_ENTRIES:
                raise _err(
                    ERR_ARGUMENT_INVALID_FIELD,
                    f"table count {count} above MAX_TABLE_ENTRIES ({MAX_TABLE_ENTRIES})",
                )
            entries: list[str] = []
            seen: set[str] = set()
            for _ in range(count):
                entry = self.take_str()
                if not is_valid_identifier(entry):
                    raise _err(ERR_ARGUMENT_INVALID_FIELD, f"table entry {entry!r} is not a valid identifier")
                if entry in seen:
                    raise _err(ERR_ARGUMENT_INVALID_FIELD, f"table entry {entry!r} is duplicated")
                seen.add(entry)
                entries.append(entry)
            return entries

    cursor = Cursor(payload)
    # Field order and check order mirror kernel/abi/src/manifest.rs:386-418:
    # a record that fails any of these is malformed, and only a well-formed
    # record can earn the ADMISSION refusal below.
    name = cursor.take_str()
    if not is_valid_identifier(name):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"decoded name {name!r} is not a valid identifier")
    program = cursor.take_str()
    if not is_valid_program(program):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"decoded program {program!r} violates ADR-021 naming (soliton-*)")
    endpoints = cursor.take_table()
    resources = cursor.take_table()
    bindings = cursor.take_table()
    state_schema = cursor.take_str()
    # The final field must end the payload exactly: trailing bytes would
    # otherwise ride through under a valid identity_hash.
    if cursor.pos != len(payload):
        raise _err(
            ERR_ARGUMENT_INVALID_FIELD,
            f"{len(payload) - cursor.pos} trailing payload bytes after state_schema",
        )
    # Sandboxed components have no IOMMU domain (ADR-002, ADR-009).
    if isolation == ISOLATION_PROFILES["sandboxed"] and bindings:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, 'isolation = "sandboxed" forbids [bind] device bindings')
    if state_schema and not is_valid_identifier(state_schema):
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"decoded state_schema {state_schema!r} is not a valid identifier")
    if not state_schema:
        raise _err(ERR_ADMISSION_NO_STATE_TREE, "decoded manifest declares no state tree")
    return {
        "name": name,
        "program": program,
        "endpoints": endpoints,
        "resources": resources,
        "bindings": bindings,
        "state_schema": state_schema,
        "isolation": next(k for k, v in ISOLATION_PROFILES.items() if v == isolation),
        "restart_policy": next(k for k, v in RESTART_POLICIES.items() if v == restart_policy),
        "max_restarts": max_restarts,
        "budget_window_ms": budget_window_ms,
        "backoff_ms": backoff_ms,
        "memory_bytes": memory_bytes,
        "threads": threads,
    }


def compile_file(path: Path) -> bytes:
    """Parse, validate, compile, and fixpoint-verify one manifest file."""
    try:
        with path.open("rb") as handle:
            doc = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"TOML parse error: {exc}") from exc
    blob = compile_manifest(doc)
    round_trip = decompile(blob)
    fields = parse_manifest(doc)
    expected = {
        "name": fields["name"], "program": fields["program"],
        "endpoints": fields["endpoints"], "resources": fields["resources"],
        "bindings": fields["bindings"], "state_schema": fields["state_schema"],
        "isolation": fields["isolation"], "restart_policy": fields["restart_policy"],
        "max_restarts": fields["max_restarts"], "budget_window_ms": fields["budget_window_ms"],
        "backoff_ms": fields["backoff_ms"], "memory_bytes": fields["memory_bytes"],
        "threads": fields["threads"],
    }
    if round_trip != expected:
        raise _err(ERR_ARGUMENT_INVALID_FIELD, f"fixpoint check failed: {round_trip} != {expected}")
    return blob


# ============================================================================
# CLI commands
# ============================================================================

def discover_manifests(root: Path) -> list[Path]:
    """Every component manifest in the tree; build outputs and VCS never count."""
    found = [
        p for p in root.rglob("manifest.toml")
        if not any(part in {"target", "node_modules"} or part.startswith(".") for part in p.parts)
    ]
    return sorted(found)


def cmd_compile(manifest: Path, out: Path) -> int:
    blob = compile_file(manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    identity = blob[40:72].hex()
    print(f"compiled {manifest} -> {out} ({HEADER_SIZE}+{len(blob) - HEADER_SIZE} bytes)")
    print(f"identity {identity}")
    return 0


def cmd_check_all() -> int:
    manifests = discover_manifests(REPO_ROOT)
    if not manifests:
        print("manifest_compile --check-all: no component manifests found (fail-closed)", file=sys.stderr)
        return 1
    failed = False
    for path in manifests:
        try:
            blob = compile_file(path)
        except ManifestError as exc:
            failed = True
            print(f"FAIL {path}: [{exc.code_name}] {exc}", file=sys.stderr)
            continue
        print(f"OK   {path} identity {blob[40:72].hex()} payload_len={len(blob) - HEADER_SIZE}")
    if failed:
        print("manifest_compile --check-all: FAIL", file=sys.stderr)
        return 1
    print(f"manifest_compile --check-all: {len(manifests)} manifest(s) OK")
    return 0


# ============================================================================
# Selftest
# ============================================================================

def _vector_input(length: int) -> bytes:
    # Official BLAKE3 test_vectors.json input pattern (byte[i] = (i % 251) & 0xFF).
    return bytes(i % 251 for i in range(length))


def _selftest_blake3() -> None:
    vectors = [
        (b"", "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
        (b"abc", "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"),
    ]
    for length, expected in [
        (1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"),
        (63, "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b"),
        (64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"),
        (65, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"),
        (1023, "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11"),
        (1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"),
    ]:
        vectors.append((_vector_input(length), expected))
    # > 1,024-byte multi-chunk vectors: parent-node chaining and Merkle reduction.
    for length, expected in [
        (1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"),
        (2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"),
        (2049, "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"),
        (4096, "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969"),
        (8192, "aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63"),
        (16384, "f875d6646de28985646f34ee13be9a576fd515f76b5b0a26bb324735041ddde4"),
        (31744, "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47"),
    ]:
        vectors.append((_vector_input(length), expected))
    for data, expected_hex in vectors:
        got = blake3_256(data).hex()
        assert got == expected_hex, f"BLAKE3-256 mismatch for {len(data)}-byte input: {got}"

    # Streaming updates in arbitrary sizes must equal the one-shot digest, and
    # finalize must be idempotent (kernel/abi tests pin the same property).
    large = _vector_input(16384)
    expected = blake3_256(large)
    hasher = Blake3()
    pos = 0
    for step in (1, 63, 64, 65, 1023, 1024, 1025, 2049, 4097, 8191, 1):
        hasher.update(large[pos:pos + step])
        pos += step
    hasher.update(large[pos:])
    assert hasher.finalize() == expected, "streaming BLAKE3 diverged from one-shot"
    assert hasher.finalize() == expected, "finalize() is not idempotent"


# The Task 1 golden vector, byte-for-byte. Produced by compiling the committed
# golden component of kernel/abi/src/manifest.rs::golden_manifest_wire_vector_round_trip
# with the real sol-abi code (standalone harness over kernel/abi/src/{manifest,error*}.rs,
# decoded through CompiledManifest::decode there). This script must reproduce it
# exactly or the two compilers have diverged and one of them is lying.
GOLDEN_TOML = """\
[component]
name = "soliton-init"
version = "0.1.0"
program = "soliton-init"
isolation = "isolated"

[provides]
endpoints = ["init.lifecycle"]

[needs]
resources = ["kernel.console"]

[restart]
policy = "on_fault"
max_restarts = 3
budget_window_ms = 60000
backoff_ms = 100

[quota]
memory_bytes = 16_777_216
threads = 4

[state_schema]
id = "soliton.init.v1"
"""
GOLDEN_IDENTITY = "d28b77664e4795c32fadab95517eff5253fe700ac85cbe6837562c76b8bfd0e2"
GOLDEN_WIRE = (
    "534f4c4d010002010300000060ea0000640000000000000000000001000000000400000053000000"
    "d28b77664e4795c32fadab95517eff5253fe700ac85cbe6837562c76b8bfd0e2"
    "0c00736f6c69746f6e2d696e69740c00736f6c69746f6e2d696e697401000e00696e69742e6c6966"
    "656379636c6501000e006b65726e656c2e636f6e736f6c6500000f00736f6c69746f6e2e696e6974"
    "2e7631"
)


def _selftest_golden(work: Path) -> None:
    manifest = work / "golden.toml"
    manifest.write_text(GOLDEN_TOML, encoding="utf-8")
    out = work / "golden.solm"
    assert cmd_compile(manifest, out) == 0
    blob = out.read_bytes()
    assert blob.hex() == GOLDEN_WIRE, (
        "golden wire divergence:\n"
        f"  compiled {blob.hex()}\n"
        f"  expected {GOLDEN_WIRE}"
    )
    assert blob[40:72].hex() == GOLDEN_IDENTITY
    fields = decompile(blob)
    assert fields["name"] == "soliton-init"
    assert fields["program"] == "soliton-init"
    assert fields["state_schema"] == "soliton.init.v1"
    assert fields["endpoints"] == ["init.lifecycle"]
    assert fields["bindings"] == []

    # A u16 PCI class formats as fixed 4-digit hex even below 0x1000: the
    # NVMe base class 0x0108 hashes as "pci:1af4:class:0108", never "108".
    class_manifest = work / "class-bind.toml"
    class_manifest.write_text(
        GOLDEN_TOML + '\n[bind]\npci = [{ vendor = 0x1af4, class = 0x0108 }]\n', encoding="utf-8",
    )
    class_blob = compile_file(class_manifest)
    assert decompile(class_blob)["bindings"] == ["pci:1af4:class:0108"], (
        f"non-canonical class token: {decompile(class_blob)['bindings']}"
    )


def _selftest_negative_fixtures(work: Path) -> None:
    def expect_refusal(toml_text: str, code: tuple[int, int], label: str) -> None:
        path = work / f"neg-{label}.toml"
        path.write_text(toml_text, encoding="utf-8")
        try:
            compile_file(path)
        except ManifestError as exc:
            assert exc.code == code, f"{label}: expected {_CODE_NAMES[code]}, got [{exc.code_name}] {exc}"
            assert exc.wire_bytes == _SOL_ERROR.pack(code[0], 0, code[1], 0)
        else:
            raise AssertionError(f"{label}: manifest must be refused")

    header = (
        '[component]\nname = "c"\nversion = "0.1.0"\nprogram = "soliton-c"\nisolation = "{iso}"\n\n'
        "[provides]\nendpoints = []\n\n[needs]\nresources = []\n\n"
        "[restart]\npolicy = \"never\"\nmax_restarts = 0\nbudget_window_ms = 0\nbackoff_ms = 0\n\n"
        "[quota]\nmemory_bytes = 1_048_576\nthreads = 1\n\n{schema_tail}"
    )
    ok_schema = '[state_schema]\nid = "soliton.c.v1"\n'

    # Bad isolation value: declared, never inferred, closed enum.
    expect_refusal(header.format(iso="encapsulated", schema_tail=ok_schema),
                   ERR_ARGUMENT_INVALID_FIELD, "bad-isolation")
    # Non-ADR-021 program name.
    bad_program = header.format(iso="isolated", schema_tail=ok_schema).replace(
        'program = "soliton-c"', 'program = "init"'
    )
    expect_refusal(bad_program, ERR_ARGUMENT_INVALID_FIELD, "bad-program")
    # Missing [state_schema]: admission refuses a manifest with no state tree.
    expect_refusal(header.format(iso="isolated", schema_tail=""),
                   ERR_ADMISSION_NO_STATE_TREE, "missing-state-schema")
    # Empty [state_schema].id is the same refusal.
    expect_refusal(header.format(iso="isolated", schema_tail='[state_schema]\nid = ""\n'),
                   ERR_ADMISSION_NO_STATE_TREE, "empty-state-schema")
    # Whitespace-only id is malformed, not merely absent (mirrors the decoder).
    expect_refusal(header.format(iso="isolated", schema_tail='[state_schema]\nid = "  "\n'),
                   ERR_ARGUMENT_INVALID_FIELD, "ws-state-schema")
    # Sandboxed + device bindings (no IOMMU domain, ADR-002/ADR-009).
    sandbox_bind = header.format(iso="sandboxed", schema_tail=ok_schema) + '\n[bind]\npci = [{ vendor = 0x1af4 }]\n'
    expect_refusal(sandbox_bind, ERR_ARGUMENT_INVALID_FIELD, "sandboxed-bind")
    # Path traversal in an endpoint.
    traversal = header.format(iso="isolated", schema_tail=ok_schema).replace(
        "endpoints = []", 'endpoints = ["../escape"]'
    )
    expect_refusal(traversal, ERR_ARGUMENT_INVALID_FIELD, "traversal-endpoint")
    # Non-integer quota.
    bad_quota = header.format(iso="isolated", schema_tail=ok_schema).replace(
        "memory_bytes = 1_048_576", "memory_bytes = \"lots\""
    )
    expect_refusal(bad_quota, ERR_ARGUMENT_INVALID_FIELD, "bad-quota")

    # Error-domain precedence: structural ARGUMENT_INVALID_FIELD precedes
    # ADMISSION_NO_STATE_TREE — ADMISSION applies only to well-formed
    # requests (errors.toml; kernel/abi/src/manifest.rs:403-418), so a
    # manifest that is both malformed and admission-incomplete names its
    # malformation, not its admission failure.
    empty_schema = '[state_schema]\nid = ""\n'
    # Traversal endpoint above a missing [state_schema].
    expect_refusal(
        header.format(iso="isolated", schema_tail="").replace(
            "endpoints = []", 'endpoints = ["../escape"]'
        ),
        ERR_ARGUMENT_INVALID_FIELD, "precedence-traversal",
    )
    # Duplicate endpoint above an empty id.
    expect_refusal(
        header.format(iso="isolated", schema_tail=empty_schema).replace(
            "endpoints = []", 'endpoints = ["ep", "ep"]'
        ),
        ERR_ARGUMENT_INVALID_FIELD, "precedence-duplicate",
    )
    # A table above MAX_TABLE_ENTRIES above an empty id.
    many = ", ".join(f'"ep{i}"' for i in range(MAX_TABLE_ENTRIES + 1))
    expect_refusal(
        header.format(iso="isolated", schema_tail=empty_schema).replace(
            "endpoints = []", f"endpoints = [{many}]"
        ),
        ERR_ARGUMENT_INVALID_FIELD, "precedence-table-bounds",
    )
    # A non-table state_schema key is malformed, not merely absent.
    expect_refusal(
        "state_schema = 123\n\n" + header.format(iso="isolated", schema_tail=""),
        ERR_ARGUMENT_INVALID_FIELD, "precedence-schema-type",
    )
    # Unknown [state_schema] key with no id: the malformed key wins.
    expect_refusal(
        header.format(iso="isolated", schema_tail='[state_schema]\ntypo = "soliton.c.v1"\n'),
        ERR_ARGUMENT_INVALID_FIELD, "precedence-schema-key",
    )

    # The error constants must match kernel/abi/src/error_gen.rs byte-for-byte.
    assert ManifestError(ERR_ADMISSION_NO_STATE_TREE, "").wire_bytes == bytes.fromhex("0200020000000000")
    assert ManifestError(ERR_ARGUMENT_INVALID_FIELD, "").wire_bytes == bytes.fromhex("0500010000000000")


def _selftest_decode_fixtures() -> None:
    """Negative wire fixtures for decompile(): every check of the kernel
    decoder (kernel/abi/src/manifest.rs:386-418) must fire here too, so a
    malformed record cannot ride through under a valid identity_hash."""

    def raw_str(s: str) -> bytes:
        raw = s.encode("utf-8")
        return struct.pack("<H", len(raw)) + raw

    def raw_table(items: list[str]) -> bytes:
        return struct.pack("<H", len(items)) + b"".join(raw_str(item) for item in items)

    ok_fields = {
        "name": "c", "program": "soliton-c", "isolation": "isolated",
        "restart_policy": "never", "max_restarts": 0, "budget_window_ms": 0,
        "backoff_ms": 0, "memory_bytes": 1_048_576, "threads": 1,
    }

    def payload_of(
        name: str = "c", program: str = "soliton-c", endpoints: list[str] | None = None,
        resources: list[str] | None = None, bindings: list[str] | None = None,
        state_schema: str = "soliton.c.v1",
    ) -> bytes:
        return (
            raw_str(name) + raw_str(program)
            + raw_table(endpoints or []) + raw_table(resources or []) + raw_table(bindings or [])
            + raw_str(state_schema)
        )

    def expect_decode_refusal(payload: bytes, fields: dict, code: tuple[int, int], label: str) -> None:
        blob = build_header(payload, fields) + payload
        try:
            decompile(blob)
        except ManifestError as exc:
            assert exc.code == code, f"{label}: expected {_CODE_NAMES[code]}, got [{exc.code_name}] {exc}"
        else:
            raise AssertionError(f"{label}: malformed wire record must be refused")

    # Positive control: the well-formed twin of every fixture below decodes.
    ok = decompile(build_header(payload_of(), ok_fields) + payload_of())
    assert ok["name"] == "c" and ok["state_schema"] == "soliton.c.v1"

    # Trailing bytes after the final field, under a recomputed valid hash.
    trailing = payload_of() + b"\xde\xad\xbe\xef"
    expect_decode_refusal(trailing, ok_fields, ERR_ARGUMENT_INVALID_FIELD, "decode-trailing-bytes")

    # Path traversal / NUL in the decoded name.
    expect_decode_refusal(
        payload_of(name="../evil\x00"), ok_fields,
        ERR_ARGUMENT_INVALID_FIELD, "decode-bad-name",
    )

    # Non-ADR-021 program name.
    expect_decode_refusal(
        payload_of(program="not-soliton"), ok_fields,
        ERR_ARGUMENT_INVALID_FIELD, "decode-bad-program",
    )

    # Duplicate table entry.
    expect_decode_refusal(
        payload_of(endpoints=["ep", "ep"]), ok_fields,
        ERR_ARGUMENT_INVALID_FIELD, "decode-duplicate-endpoint",
    )

    # Table count above MAX_TABLE_ENTRIES.
    expect_decode_refusal(
        payload_of(endpoints=[f"ep{i}" for i in range(MAX_TABLE_ENTRIES + 1)]),
        ok_fields, ERR_ARGUMENT_INVALID_FIELD, "decode-table-bounds",
    )

    # Traversal entry inside a table.
    expect_decode_refusal(
        payload_of(endpoints=["../dup"]), ok_fields,
        ERR_ARGUMENT_INVALID_FIELD, "decode-bad-entry",
    )

    # Sandboxed with device bindings: structural refusal (no IOMMU domain).
    sandboxed = {**ok_fields, "isolation": "sandboxed"}
    expect_decode_refusal(
        payload_of(bindings=["pci:1af4:1000"]), sandboxed,
        ERR_ARGUMENT_INVALID_FIELD, "decode-sandboxed-bind",
    )

    # Structural violation precedes admission: sandboxed + bind + empty
    # state_schema is ARGUMENT_INVALID_FIELD, not ADMISSION_NO_STATE_TREE
    # (kernel/abi/src/manifest.rs:2084-2103 pins the same order).
    expect_decode_refusal(
        payload_of(bindings=["pci:1af4:1000"], state_schema=""), sandboxed,
        ERR_ARGUMENT_INVALID_FIELD, "decode-sandboxed-bind-before-admission",
    )

    # Whitespace-only state_schema is malformed, not merely absent.
    expect_decode_refusal(
        payload_of(state_schema="  "), ok_fields,
        ERR_ARGUMENT_INVALID_FIELD, "decode-ws-state-schema",
    )

    # Empty state_schema on an otherwise well-formed record: the admission refusal.
    expect_decode_refusal(
        payload_of(state_schema=""), ok_fields,
        ERR_ADMISSION_NO_STATE_TREE, "decode-empty-state-schema",
    )


def _selftest_discovery(work: Path) -> None:
    # Discovery finds real manifests, skips target/ and hidden trees, and
    # check-all's fail-closed rule (zero manifests = failure) holds.
    nested = work / "system" / "drivers" / "demo"
    nested.mkdir(parents=True)
    (nested / "manifest.toml").write_text(GOLDEN_TOML, encoding="utf-8")
    skipped = work / "target" / "scratch"
    skipped.mkdir(parents=True)
    (skipped / "manifest.toml").write_text("garbage", encoding="utf-8")
    found = discover_manifests(work)
    assert found == [nested / "manifest.toml"], f"discovery picked up wrong files: {found}"


def cmd_selftest() -> int:
    _selftest_blake3()
    with tempfile.TemporaryDirectory(prefix="soliton-manifest-selftest-") as tmp:
        work = Path(tmp)
        _selftest_golden(work)
        _selftest_negative_fixtures(work)
        _selftest_decode_fixtures()
        _selftest_discovery(work / "disc")
    # The repo's own component manifest must compile (schema-drift canary).
    virtio = REPO_ROOT / "system" / "drivers" / "virtio" / "manifest.toml"
    blob = compile_file(virtio)
    fields = decompile(blob)
    assert fields["program"] == "soliton-driver-virtio"
    assert fields["state_schema"]
    print("manifest_compile selftest: OK (BLAKE3 vectors, golden wire parity, negative fixtures, decode fixtures, discovery, virtio canary)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile component manifest.toml into the sol-abi wire format.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compile", type=Path, metavar="MANIFEST", help="compile one manifest.toml")
    mode.add_argument("--check-all", action="store_true", help="compile-validate every manifest in the workspace")
    mode.add_argument("--selftest", action="store_true", help="BLAKE3 vectors, golden parity, negative fixtures")
    parser.add_argument("--out", type=Path, metavar="PATH", help="output path for --compile (required with it)")
    args = parser.parse_args(argv)

    try:
        if args.compile is not None:
            if args.out is None:
                parser.error("--compile requires --out")
            return cmd_compile(args.compile, args.out)
        if args.check_all:
            return cmd_check_all()
        return cmd_selftest()
    except ManifestError as exc:
        print(f"manifest_compile: error: [{exc.code_name}] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
