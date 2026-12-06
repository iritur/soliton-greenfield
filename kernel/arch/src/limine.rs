// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Pure-Rust Limine boot protocol definitions (base revision 3, compatible with
//! Limine 12.11.1, ADR-017).
//!
//! Zero external crates: every request/response layout is explicit `#[repr(C)]`
//! and wrapped in [`SyncCell`] so bootloader-mutated slots never require bare
//! mutable statics (`tools/xtask/src/lint.rs`).

use core::cell::UnsafeCell;
use core::ptr;

/// Common two-word prefix shared by every Limine request ID.
pub const LIMINE_COMMON_MAGIC: [u64; 2] = [0xc7b1_dd30_df4c_8b88, 0x0a82_e883_a194_f07b];

/// Start marker delimiting the `.limine_requests` scan window.
pub const LIMINE_REQUESTS_START_MAGIC: [u64; 4] = [
    0xf6b8_f4b3_9de7_d1ae,
    0xfab9_1a69_40fc_b9cf,
    0x785c_6ed0_15d3_e316,
    0x181e_920a_7852_b9d9,
];

/// End marker delimiting the `.limine_requests` scan window.
pub const LIMINE_REQUESTS_END_MAGIC: [u64; 2] = [0xadc0_e053_1bb1_0d03, 0x9572_709f_3176_4c62];

/// Magic prefix of the Limine base-revision tag.
pub const LIMINE_BASE_REVISION_MAGIC: [u64; 2] = [0xf956_2b2d_5c95_a6c8, 0x6a7b_3849_4453_6bdc];

/// Requested Limine base revision (supported by Limine 12.11.1).
pub const LIMINE_BASE_REVISION_TARGET: u64 = 3;

/// Limine framebuffer request ID.
pub const LIMINE_FRAMEBUFFER_REQUEST_ID: [u64; 4] = [
    LIMINE_COMMON_MAGIC[0],
    LIMINE_COMMON_MAGIC[1],
    0x9d58_27dc_d881_dd75,
    0xa314_8604_f6fa_b11b,
];

/// Limine higher-half direct map (HHDM) request ID — grants a fixed virtual
/// offset that maps *all* physical memory, which is how the LAPIC MMIO page
/// (physical `0xfee0_0000`) is reached before real paging exists.
pub const LIMINE_HHDM_REQUEST_ID: [u64; 4] = [
    LIMINE_COMMON_MAGIC[0],
    LIMINE_COMMON_MAGIC[1],
    0x48dc_f1cb_8ad2_b852,
    0x6398_4e95_9a98_244b,
];

/// Limine memory-map request ID.
pub const LIMINE_MEMMAP_REQUEST_ID: [u64; 4] = [
    LIMINE_COMMON_MAGIC[0],
    LIMINE_COMMON_MAGIC[1],
    0x67cf_3d9d_378a_806f,
    0xe304_acdf_c50c_3c62,
];

/// Limine memory-map entry type: memory the kernel may freely use.
pub const MEMMAP_USABLE: u64 = 0;
/// Limine memory-map entry type: bootloader-owned until boot info parsing ends.
pub const MEMMAP_BOOTLOADER_RECLAIMABLE: u64 = 5;
/// Limine memory-map entry type: the kernel image and modules.
pub const MEMMAP_EXECUTABLE_AND_MODULES: u64 = 6;

/// Limine executable-file request ID — answers with the loaded kernel
/// file, whose `address` field is the physical base of the image.
pub const LIMINE_EXECUTABLE_FILE_REQUEST_ID: [u64; 4] = [
    LIMINE_COMMON_MAGIC[0],
    LIMINE_COMMON_MAGIC[1],
    0xad97_e90e_83f1_ed67,
    0x31eb_5d1c_5ff2_3b69,
];

/// Limine MP (multiprocessor) request ID. Its mere presence makes Limine
/// bootstrap the secondary processors; each parked AP then jumps to
/// `MpInfo::goto_address` once the kernel publishes it.
pub const LIMINE_MP_REQUEST_ID: [u64; 4] = [
    LIMINE_COMMON_MAGIC[0],
    LIMINE_COMMON_MAGIC[1],
    0x95a6_7b81_9a1b_857e,
    0xa0b6_1b72_3b6a_73e0,
];

/// Limine MP response flag: the bootloader enabled x2APIC mode. The kernel
/// speaks xAPIC MMIO only, so a set bit is a boot refusal, not a fallback.
pub const LIMINE_MP_RESPONSE_X86_64_X2APIC: u32 = 1 << 0;

/// Limine `memory_model` tag indicating direct linear RGB pixels.
pub const LIMINE_FRAMEBUFFER_RGB: u8 = 1;

/// Transparent `Sync` wrapper around [`UnsafeCell`] for bootloader-populated
/// Limine request records.
///
/// Using `SyncCell` keeps all Limine request statics immutable in Rust while
/// preserving interior mutability for the bootloader's pre-entry writes.
#[repr(transparent)]
pub struct SyncCell<T>(UnsafeCell<T>);

// SAFETY: Limine populates `SyncCell`-wrapped request structs strictly before
// jumping to `_start` on the bootstrap processor; after entry the kernel reads
// them via volatile loads only and never mutates them concurrently.
unsafe impl<T> Sync for SyncCell<T> {}

impl<T> SyncCell<T> {
    /// Wraps `value` in a `SyncCell`.
    pub const fn new(value: T) -> Self {
        Self(UnsafeCell::new(value))
    }

    /// Returns a const raw pointer to the inner value without creating a shared
    /// reference to bootloader-mutated bytes.
    pub const fn as_ptr(&self) -> *const T {
        self.0.get().cast_const()
    }

    /// Returns a mutable raw pointer to the inner value (used in host unit tests
    /// to simulate Limine writing response slots).
    pub const fn as_mut_ptr(&self) -> *mut T {
        self.0.get()
    }
}

/// Limine base-revision tag (`LIMINE_BASE_REVISION(N)`).
///
/// Limine overwrites `revision` with `0` when the requested revision is
/// supported.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseRevision {
    pub magic: [u64; 2],
    pub revision: u64,
}

impl BaseRevision {
    /// Constructs a base-revision tag requesting `revision`.
    pub const fn new(revision: u64) -> Self {
        Self {
            magic: LIMINE_BASE_REVISION_MAGIC,
            revision,
        }
    }
}

impl SyncCell<BaseRevision> {
    /// Reads the revision slot via a volatile load and returns `true` when
    /// Limine confirmed support by setting it to `0`.
    pub fn is_supported(&self) -> bool {
        let base_ptr = self.as_ptr();
        // SAFETY: `base_ptr` comes from `&self`, so projecting to `revision`
        // stays within the same valid, aligned `BaseRevision` allocation.
        let rev_ptr = unsafe { &raw const (*base_ptr).revision };
        // SAFETY: `rev_ptr` is derived from `&self`, so it is valid and properly
        // aligned for a volatile `u64` read that observes Limine's pre-boot write.
        unsafe { ptr::read_volatile(rev_ptr) == 0 }
    }
}

/// Limine higher-half direct map response (`struct limine_hhdm_response`).
#[repr(C)]
pub struct HhdmResponse {
    pub revision: u64,
    /// Virtual offset to add to any physical address for kernel-mode access.
    pub offset: u64,
}

/// Limine HHDM request (`struct limine_hhdm_request`).
#[repr(C)]
pub struct HhdmRequest {
    pub id: [u64; 4],
    pub revision: u64,
    pub response: *const HhdmResponse,
}

impl HhdmRequest {
    /// Constructs a revision-0 HHDM request with a null response slot.
    pub const fn new() -> Self {
        Self {
            id: LIMINE_HHDM_REQUEST_ID,
            revision: 0,
            response: ptr::null(),
        }
    }
}

impl Default for HhdmRequest {
    fn default() -> Self {
        Self::new()
    }
}

impl SyncCell<HhdmRequest> {
    /// Volatile-loads the bootloader-populated HHDM offset.
    ///
    /// Returns `None` when Limine left the response pointer null (protocol
    /// violation — base revision 3 always answers the HHDM request).
    pub fn offset(&self) -> Option<u64> {
        let req_ptr = self.as_ptr();
        // SAFETY: `req_ptr` comes from `&self`, so projecting to `response`
        // stays within the same valid, aligned `HhdmRequest` allocation.
        let resp_field = unsafe { &raw const (*req_ptr).response };
        // SAFETY: aligned pointer-sized volatile read of the response slot.
        let resp_ptr = unsafe { ptr::read_volatile(resp_field) };
        if resp_ptr.is_null() {
            return None;
        }
        // SAFETY: non-null response points to a Limine-populated, aligned
        // `HhdmResponse` that stays alive for the kernel's lifetime.
        let offset_ptr = unsafe { &raw const (*resp_ptr).offset };
        // SAFETY: aligned volatile read of the offset field.
        Some(unsafe { ptr::read_volatile(offset_ptr) })
    }
}

/// One Limine memory-map entry (`struct limine_memmap_entry`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemmapEntry {
    /// Physical base address of the region.
    pub base: u64,
    /// Length of the region in bytes.
    pub length: u64,
    /// Region type — [`MEMMAP_USABLE`] is the only type a frame pool may take.
    pub entry_type: u64,
}

/// Limine memory-map response (`struct limine_memmap_response`).
///
/// `entries` points at an array of entry POINTERS (the Limine response
/// convention), not at a flat entry array.
#[repr(C)]
pub struct MemmapResponse {
    pub revision: u64,
    pub entry_count: u64,
    pub entries: *const *const MemmapEntry,
}

/// Limine memory-map request (`struct limine_memmap_request`).
#[repr(C)]
pub struct MemmapRequest {
    pub id: [u64; 4],
    pub revision: u64,
    pub response: *const MemmapResponse,
}

impl MemmapRequest {
    /// Constructs a revision-0 memory-map request with a null response slot.
    pub const fn new() -> Self {
        Self {
            id: LIMINE_MEMMAP_REQUEST_ID,
            revision: 0,
            response: ptr::null(),
        }
    }
}

impl Default for MemmapRequest {
    fn default() -> Self {
        Self::new()
    }
}

/// Upper bound on memory-map entries copied out of the bootloader's table.
/// OVMF's firmware map plus Limine's own reservations stay far below this;
/// a table that exceeds the bound is refused rather than truncated.
pub const MAX_MEMMAP_ENTRIES: usize = 64;

/// A kernel-owned copy of the bootloader's usable memory-map entries.
///
/// The copy exists so frame allocation never re-reads Limine-owned bytes:
/// the map is read exactly once, here, and the kernel owns its snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemmapSnapshot {
    pub entries: [MemmapEntry; MAX_MEMMAP_ENTRIES],
    pub len: usize,
}

impl MemmapSnapshot {
    /// An empty snapshot.
    pub const fn empty() -> Self {
        Self {
            entries: [MemmapEntry {
                base: 0,
                length: 0,
                entry_type: 0,
            }; MAX_MEMMAP_ENTRIES],
            len: 0,
        }
    }
}

/// Why the memory map could not be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemmapError {
    /// Limine left the response pointer null.
    NoResponse,
    /// The bootloader's table does not fit [`MAX_MEMMAP_ENTRIES`].
    TooManyEntries,
    /// The response named a null entries array.
    NullEntries,
}

/// Reads the bootloader's memory map into a kernel-owned snapshot, keeping
/// only [`MEMMAP_USABLE`] regions.
///
/// Errors name the protocol failure — the caller must not guess at memory
/// it was not told about.
pub fn usable_memmap(req: &SyncCell<MemmapRequest>) -> Result<MemmapSnapshot, MemmapError> {
    let req_ptr = req.as_ptr();
    // SAFETY: `req_ptr` comes from `&req`, so projecting to `response` stays
    // within the same valid, aligned `MemmapRequest` allocation.
    let resp_field = unsafe { &raw const (*req_ptr).response };
    // SAFETY: aligned pointer-sized volatile read of the response slot.
    let resp_ptr = unsafe { ptr::read_volatile(resp_field) };
    if resp_ptr.is_null() {
        return Err(MemmapError::NoResponse);
    }
    // SAFETY: the non-null response points at a Limine-populated, aligned
    // response that stays alive for the kernel's lifetime.
    let count_ptr = unsafe { &raw const (*resp_ptr).entry_count };
    // SAFETY: field projection within the same Limine-owned response.
    let entries_ptr = unsafe { &raw const (*resp_ptr).entries };
    // SAFETY: aligned volatile read of the response's entry count.
    let count = unsafe { ptr::read_volatile(count_ptr) };
    // SAFETY: aligned volatile read of the response's entries pointer.
    let entry_table = unsafe { ptr::read_volatile(entries_ptr) };
    if count > MAX_MEMMAP_ENTRIES as u64 {
        return Err(MemmapError::TooManyEntries);
    }
    if entry_table.is_null() {
        return Err(MemmapError::NullEntries);
    }

    let mut snapshot = MemmapSnapshot::empty();
    for i in 0..count as usize {
        // SAFETY: `i < count` bounds the Limine-populated entry-pointer
        // array.
        let slot = unsafe { entry_table.add(i) };
        // SAFETY: `slot` points at one pointer of the response's table.
        let entry_ptr = unsafe { ptr::read_volatile(slot) };
        if entry_ptr.is_null() {
            return Err(MemmapError::NullEntries);
        }
        // SAFETY: the entry pointer names one Limine-populated entry.
        let entry = unsafe { ptr::read_volatile(entry_ptr) };
        if entry.entry_type == MEMMAP_USABLE {
            let slot = snapshot.len;
            snapshot.entries[slot] = entry;
            snapshot.len += 1;
        }
    }
    Ok(snapshot)
}

/// Limine framebuffer request (`struct limine_framebuffer_request`).
#[repr(C)]
pub struct FramebufferRequest {
    pub id: [u64; 4],
    pub revision: u64,
    pub response: *const FramebufferResponse,
}

impl FramebufferRequest {
    /// Constructs a revision-0 framebuffer request with a null response slot.
    pub const fn new() -> Self {
        Self {
            id: LIMINE_FRAMEBUFFER_REQUEST_ID,
            revision: 0,
            response: ptr::null(),
        }
    }
}

impl Default for FramebufferRequest {
    fn default() -> Self {
        Self::new()
    }
}

impl SyncCell<FramebufferRequest> {
    /// Performs a volatile load of the bootloader-populated response pointer.
    pub fn response_ptr(&self) -> *const FramebufferResponse {
        let req_ptr = self.as_ptr();
        // SAFETY: `req_ptr` comes from `&self`, so projecting to `response`
        // stays within the same valid, aligned `FramebufferRequest` allocation.
        let resp_field = unsafe { &raw const (*req_ptr).response };
        // SAFETY: `resp_field` is derived from `&self`, so it is valid and
        // aligned for a volatile pointer read that defeats constant folding.
        unsafe { ptr::read_volatile(resp_field) }
    }

    /// Returns a reference to the Limine [`FramebufferResponse`] if populated.
    ///
    /// # Safety
    /// If non-null, the response pointer written by the bootloader (or test
    /// harness) must point to a valid, properly aligned `FramebufferResponse`
    /// that stays alive and immutable for at least the lifetime of `&self`.
    pub unsafe fn response(&self) -> Option<&FramebufferResponse> {
        let resp_ptr = self.response_ptr();
        if resp_ptr.is_null() {
            return None;
        }
        // SAFETY: Checked non-null above; caller guarantees Limine populated a
        // valid, aligned, immutable `FramebufferResponse`.
        Some(unsafe { &*resp_ptr })
    }
}

/// Limine framebuffer response (`struct limine_framebuffer_response`).
#[repr(C)]
pub struct FramebufferResponse {
    pub revision: u64,
    pub framebuffer_count: u64,
    pub framebuffers: *const *const Framebuffer,
}

impl FramebufferResponse {
    /// Returns the primary framebuffer descriptor, if at least one exists.
    ///
    /// # Safety
    /// When `framebuffer_count > 0`, `framebuffers` must point to an array of
    /// valid `*const Framebuffer` pointers whose first entry, if non-null,
    /// points to a valid, aligned `Framebuffer` that outlives `&self`.
    pub unsafe fn first_framebuffer(&self) -> Option<&Framebuffer> {
        let count_ptr = ptr::addr_of!(self.framebuffer_count);
        // SAFETY: `count_ptr` points to a valid field of `&self`.
        let count = unsafe { ptr::read_volatile(count_ptr) };
        if count == 0 {
            return None;
        }

        let list_field = ptr::addr_of!(self.framebuffers);
        // SAFETY: `list_field` points to a valid field of `&self`.
        let list_ptr = unsafe { ptr::read_volatile(list_field) };
        if list_ptr.is_null() {
            return None;
        }

        // SAFETY: `count > 0` and `list_ptr` is non-null; caller guarantees
        // entry 0 is a valid `*const Framebuffer` slot.
        let fb_ptr = unsafe { ptr::read_volatile(list_ptr) };
        if fb_ptr.is_null() {
            return None;
        }

        // SAFETY: Checked non-null above; caller guarantees `fb_ptr` points to
        // a valid, aligned `Framebuffer` descriptor.
        Some(unsafe { &*fb_ptr })
    }
}

/// Limine GOP linear framebuffer descriptor (`struct limine_framebuffer`,
/// revision 0 layout — 64 bytes).
#[repr(C)]
pub struct Framebuffer {
    pub address: *mut u8,
    pub width: u64,
    pub height: u64,
    pub pitch: u64,
    pub bpp: u16,
    pub memory_model: u8,
    pub red_mask_size: u8,
    pub red_mask_shift: u8,
    pub green_mask_size: u8,
    pub green_mask_shift: u8,
    pub blue_mask_size: u8,
    pub blue_mask_shift: u8,
    pub unused: [u8; 7],
    pub edid_size: u64,
    pub edid: *const u8,
}

impl Framebuffer {
    /// Returns `true` when the framebuffer uses Limine's direct RGB memory model.
    pub const fn is_rgb(&self) -> bool {
        self.memory_model == LIMINE_FRAMEBUFFER_RGB
    }

    /// Computes total byte size (`height * pitch`) bounded to `isize::MAX` so
    /// the result satisfies Rust slice and pointer-offset invariants.
    pub fn byte_len(&self) -> Option<usize> {
        let height = usize::try_from(self.height).ok()?;
        let pitch = usize::try_from(self.pitch).ok()?;
        let len = height.checked_mul(pitch)?;
        (len <= isize::MAX as usize).then_some(len)
    }

    /// Validates that the framebuffer base address and byte length satisfy
    /// Rust slice/pointer-offset preconditions: non-null, non-empty,
    /// `byte_len <= isize::MAX`, and `address + byte_len` does not wrap the
    /// address space.
    pub fn validated_buffer_bounds(&self) -> Option<(*mut u8, usize)> {
        if self.address.is_null() {
            return None;
        }
        let byte_len = self.byte_len()?;
        if byte_len == 0 {
            return None;
        }
        self.address.addr().checked_add(byte_len)?;
        Some((self.address, byte_len))
    }
}

// Bare-metal Limine markers and requests placed in explicit `.limine_requests*`
// sections so `linker-x86_64.ld` keeps them in strict order inside the RW PHDR.

#[cfg(target_os = "none")]
#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".limine_requests_start")]
pub static LIMINE_REQUESTS_START_MARKER: SyncCell<[u64; 4]> =
    SyncCell::new(LIMINE_REQUESTS_START_MAGIC);

#[cfg(target_os = "none")]
#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".limine_requests")]
pub static LIMINE_BASE_REVISION: SyncCell<BaseRevision> =
    SyncCell::new(BaseRevision::new(LIMINE_BASE_REVISION_TARGET));

#[cfg(target_os = "none")]
#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".limine_requests")]
pub static LIMINE_FRAMEBUFFER_REQUEST: SyncCell<FramebufferRequest> =
    SyncCell::new(FramebufferRequest::new());

#[cfg(target_os = "none")]
#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".limine_requests")]
pub static LIMINE_HHDM_REQUEST: SyncCell<HhdmRequest> = SyncCell::new(HhdmRequest::new());

#[cfg(target_os = "none")]
#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".limine_requests")]
pub static LIMINE_MEMMAP_REQUEST: SyncCell<MemmapRequest> = SyncCell::new(MemmapRequest::new());

/// Limine executable-file request (`struct limine_executable_file_request`).
#[repr(C)]
pub struct ExecutableFileRequest {
    pub id: [u64; 4],
    pub revision: u64,
    pub response: *const ExecutableFileResponse,
}

impl ExecutableFileRequest {
    /// Constructs a revision-0 request with a null response slot.
    pub const fn new() -> Self {
        Self {
            id: LIMINE_EXECUTABLE_FILE_REQUEST_ID,
            revision: 0,
            response: ptr::null(),
        }
    }
}

impl Default for ExecutableFileRequest {
    fn default() -> Self {
        Self::new()
    }
}

/// Limine executable-file response (`struct limine_executable_file_response`).
#[repr(C)]
pub struct ExecutableFileResponse {
    pub revision: u64,
    pub file: *const LimineFile,
}

/// Limine file descriptor (`struct limine_file`), narrowed to the fields
/// the kernel reads.
#[repr(C)]
pub struct LimineFile {
    pub revision: u64,
    /// Physical address of the file's load base (for the kernel: where
    /// `0xffffffff80000000` landed in physical memory).
    pub address: u64,
    pub size: u64,
    pub path: *const u8,
    pub string: *const u8,
    pub media_type: u32,
    pub unused: u32,
    pub tftp_ipv4: [u8; 4],
    pub tftp_port: u32,
    pub partition_index: u32,
    pub mbr_disk_id: u32,
}

#[cfg(target_os = "none")]
#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".limine_requests")]
pub static LIMINE_EXECUTABLE_FILE_REQUEST: SyncCell<ExecutableFileRequest> =
    SyncCell::new(ExecutableFileRequest::new());

impl SyncCell<ExecutableFileRequest> {
    /// Volatile-loads the physical base the kernel image was loaded at.
    pub fn kernel_physical_base(&self) -> Option<u64> {
        let req_ptr = self.as_ptr();
        // SAFETY: field projection within the request allocation.
        let resp_field = unsafe { &raw const (*req_ptr).response };
        // SAFETY: aligned pointer-sized volatile read.
        let resp_ptr = unsafe { ptr::read_volatile(resp_field) };
        if resp_ptr.is_null() {
            return None;
        }
        // SAFETY: Limine-populated response alive for the kernel lifetime.
        let file_field = unsafe { &raw const (*resp_ptr).file };
        // SAFETY: aligned volatile read.
        let file_ptr = unsafe { ptr::read_volatile(file_field) };
        if file_ptr.is_null() {
            return None;
        }
        // SAFETY: field projection within the Limine file descriptor.
        let addr_field = unsafe { &raw const (*file_ptr).address };
        // SAFETY: aligned volatile read.
        let address = unsafe { ptr::read_volatile(addr_field) };
        if address == 0 {
            return None;
        }
        Some(address)
    }
}

#[cfg(target_os = "none")]
#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".limine_requests_end")]
pub static LIMINE_REQUESTS_END_MARKER: SyncCell<[u64; 2]> =
    SyncCell::new(LIMINE_REQUESTS_END_MAGIC);

/// One MP-table CPU entry (`struct limine_mp_info`), x86-64 layout.
///
/// Limine owns the slot for the BSP CPU; AP slots are parked until the
/// kernel publishes `goto_address`. The kernel writes only
/// `extra_argument` (kernel-chosen slot index) and `goto_address`.
#[repr(C)]
pub struct MpInfo {
    /// ACPI Processor UID from the MADT.
    pub processor_id: u32,
    /// Local APIC ID from the MADT — the IPI destination address.
    pub lapic_id: u32,
    /// Bootloader-reserved (holds the parked AP's bootloader stack).
    pub reserved: u64,
    /// The entry the parked AP jumps to once published atomically.
    pub goto_address: *const (),
    /// Kernel-use slot: the smp module's per-CPU bank index.
    pub extra_argument: u64,
}

/// Limine MP response (`struct limine_mp_response`), x86-64 layout.
#[repr(C)]
pub struct MpResponse {
    pub revision: u64,
    /// [`LIMINE_MP_RESPONSE_X86_64_X2APIC`] when the bootloader enabled x2APIC.
    pub flags: u32,
    /// The bootstrap processor's Local APIC ID.
    pub bsp_lapic_id: u32,
    /// CPU count including the bootstrap processor.
    pub cpu_count: u64,
    /// Pointer to `cpu_count` pointers to [`MpInfo`].
    pub cpus: *const *const MpInfo,
}

/// Limine MP request (`struct limine_mp_request`). Present in the request
/// section = Limine bootstraps the secondary processors before handoff.
#[repr(C)]
pub struct MpRequest {
    pub id: [u64; 4],
    pub revision: u64,
    pub response: *const MpResponse,
    /// Bit 0 requests x2APIC; the kernel leaves it clear (xAPIC MMIO only).
    pub flags: u64,
}

impl MpRequest {
    /// Constructs a revision-0 xAPIC request with a null response slot.
    pub const fn new() -> Self {
        Self {
            id: LIMINE_MP_REQUEST_ID,
            revision: 0,
            response: ptr::null(),
            flags: 0,
        }
    }
}

impl Default for MpRequest {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "none")]
#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".limine_requests")]
pub static LIMINE_MP_REQUEST: SyncCell<MpRequest> = SyncCell::new(MpRequest::new());

impl SyncCell<MpRequest> {
    /// Volatile-loads the MP response pointer, `None` when the bootloader
    /// did not answer (the protocol promises a response even for one CPU
    /// when the request is present — a null slot is a protocol violation).
    pub fn response(&self) -> Option<*const MpResponse> {
        let req_ptr = self.as_ptr();
        // SAFETY: field projection within the request allocation.
        let resp_field = unsafe { &raw const (*req_ptr).response };
        // SAFETY: aligned pointer-sized volatile read.
        let resp_ptr = unsafe { ptr::read_volatile(resp_field) };
        if resp_ptr.is_null() {
            None
        } else {
            Some(resp_ptr)
        }
    }
}

/// Verifies the start and end markers via volatile loads, also anchoring them
/// into the linked kernel image so archive stripping cannot discard them.
#[cfg(target_os = "none")]
pub fn markers_intact() -> bool {
    // SAFETY: `LIMINE_REQUESTS_START_MARKER` is a valid, aligned static array.
    let start = unsafe { ptr::read_volatile(LIMINE_REQUESTS_START_MARKER.as_ptr()) };
    // SAFETY: `LIMINE_REQUESTS_END_MARKER` is a valid, aligned static array.
    let end = unsafe { ptr::read_volatile(LIMINE_REQUESTS_END_MARKER.as_ptr()) };
    // Word by word against indexed constants, never `end == LIMINE_REQUESTS_END_MAGIC`: array
    // equality borrows the constant, and an unoptimised build keeps a second copy of the marker
    // in `.rodata`. Limine takes that stray copy for the *first* end marker, finds it ahead of
    // the start marker, leaves the protocol unprocessed — and the kernel below then reports
    // "base revision 3 unsupported" for a bootloader that supports it.
    start[0] == LIMINE_REQUESTS_START_MAGIC[0]
        && start[1] == LIMINE_REQUESTS_START_MAGIC[1]
        && start[2] == LIMINE_REQUESTS_START_MAGIC[2]
        && start[3] == LIMINE_REQUESTS_START_MAGIC[3]
        && end[0] == LIMINE_REQUESTS_END_MAGIC[0]
        && end[1] == LIMINE_REQUESTS_END_MAGIC[1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn limine_magic_constants_match_protocol_v3() {
        assert_eq!(
            LIMINE_COMMON_MAGIC,
            [0xc7b1_dd30_df4c_8b88, 0x0a82_e883_a194_f07b]
        );
        assert_eq!(
            LIMINE_REQUESTS_START_MAGIC,
            [
                0xf6b8_f4b3_9de7_d1ae,
                0xfab9_1a69_40fc_b9cf,
                0x785c_6ed0_15d3_e316,
                0x181e_920a_7852_b9d9,
            ]
        );
        assert_eq!(
            LIMINE_REQUESTS_END_MAGIC,
            [0xadc0_e053_1bb1_0d03, 0x9572_709f_3176_4c62]
        );
        assert_eq!(
            LIMINE_BASE_REVISION_MAGIC,
            [0xf956_2b2d_5c95_a6c8, 0x6a7b_3849_4453_6bdc]
        );
        assert_eq!(LIMINE_BASE_REVISION_TARGET, 3);
        assert_eq!(LIMINE_FRAMEBUFFER_REQUEST_ID[0], LIMINE_COMMON_MAGIC[0]);
        assert_eq!(LIMINE_FRAMEBUFFER_REQUEST_ID[1], LIMINE_COMMON_MAGIC[1]);
        assert_eq!(LIMINE_FRAMEBUFFER_REQUEST_ID[2], 0x9d58_27dc_d881_dd75);
        assert_eq!(LIMINE_FRAMEBUFFER_REQUEST_ID[3], 0xa314_8604_f6fa_b11b);
    }

    #[test]
    fn limine_struct_layouts_match_c_abi() {
        assert_eq!(size_of::<BaseRevision>(), 24);
        assert_eq!(align_of::<BaseRevision>(), 8);
        assert_eq!(offset_of!(BaseRevision, magic), 0);
        assert_eq!(offset_of!(BaseRevision, revision), 16);
        assert_eq!(size_of::<FramebufferRequest>(), 48);
        assert_eq!(offset_of!(FramebufferRequest, id), 0);
        assert_eq!(offset_of!(FramebufferRequest, revision), 32);
        assert_eq!(offset_of!(FramebufferRequest, response), 40);

        assert_eq!(size_of::<FramebufferResponse>(), 24);
        assert_eq!(offset_of!(FramebufferResponse, revision), 0);
        assert_eq!(offset_of!(FramebufferResponse, framebuffer_count), 8);
        assert_eq!(offset_of!(FramebufferResponse, framebuffers), 16);

        assert_eq!(size_of::<Framebuffer>(), 64);
        assert_eq!(offset_of!(Framebuffer, address), 0);
        assert_eq!(offset_of!(Framebuffer, width), 8);
        assert_eq!(offset_of!(Framebuffer, height), 16);
        assert_eq!(offset_of!(Framebuffer, pitch), 24);
        assert_eq!(offset_of!(Framebuffer, bpp), 32);
        assert_eq!(offset_of!(Framebuffer, memory_model), 34);
        assert_eq!(offset_of!(Framebuffer, red_mask_size), 35);
        assert_eq!(offset_of!(Framebuffer, red_mask_shift), 36);
        assert_eq!(offset_of!(Framebuffer, green_mask_size), 37);
        assert_eq!(offset_of!(Framebuffer, green_mask_shift), 38);
        assert_eq!(offset_of!(Framebuffer, blue_mask_size), 39);
        assert_eq!(offset_of!(Framebuffer, blue_mask_shift), 40);
        assert_eq!(offset_of!(Framebuffer, edid_size), 48);
        assert_eq!(offset_of!(Framebuffer, edid), 56);
    }

    #[test]
    fn hhdm_request_layout_and_response_read() {
        assert_eq!(
            LIMINE_HHDM_REQUEST_ID,
            [
                LIMINE_COMMON_MAGIC[0],
                LIMINE_COMMON_MAGIC[1],
                0x48dc_f1cb_8ad2_b852,
                0x6398_4e95_9a98_244b,
            ]
        );
        assert_eq!(size_of::<HhdmRequest>(), 48);
        assert_eq!(offset_of!(HhdmRequest, id), 0);
        assert_eq!(offset_of!(HhdmRequest, revision), 32);
        assert_eq!(offset_of!(HhdmRequest, response), 40);
        assert_eq!(size_of::<HhdmResponse>(), 16);
        assert_eq!(offset_of!(HhdmResponse, revision), 0);
        assert_eq!(offset_of!(HhdmResponse, offset), 8);

        // Unpopulated request reads as None.
        let req = SyncCell::new(HhdmRequest::new());
        assert!(req.offset().is_none());

        // Simulate Limine populating the response slot.
        let resp = HhdmResponse {
            revision: 0,
            offset: 0xffff_8000_0000_0000,
        };
        let req_mut = req.as_mut_ptr();
        // SAFETY: `req` is local to this test, so field projection stays in bounds.
        let resp_slot = unsafe { &raw mut (*req_mut).response };
        // SAFETY: aligned volatile write of a pointer-sized slot owned by this test.
        unsafe {
            ptr::write_volatile(resp_slot, ptr::from_ref(&resp));
        }
        assert_eq!(req.offset(), Some(0xffff_8000_0000_0000));
    }

    #[test]
    fn memmap_request_keeps_only_usable_regions_and_refuses_overflow() {
        assert_eq!(
            LIMINE_MEMMAP_REQUEST_ID,
            [
                LIMINE_COMMON_MAGIC[0],
                LIMINE_COMMON_MAGIC[1],
                0x67cf_3d9d_378a_806f,
                0xe304_acdf_c50c_3c62,
            ]
        );
        assert_eq!(size_of::<MemmapEntry>(), 24);
        assert_eq!(size_of::<MemmapRequest>(), 48);
        assert_eq!(offset_of!(MemmapRequest, response), 40);

        // Unpopulated request reads as NoResponse.
        let req = SyncCell::new(MemmapRequest::new());
        assert_eq!(usable_memmap(&req), Err(MemmapError::NoResponse));

        // Simulate Limine populating a mixed table: usable, reserved,
        // bootloader-reclaimable, kernel. Only the usable one is copied.
        let table = [
            MemmapEntry {
                base: 0x1000,
                length: 0x10_0000,
                entry_type: MEMMAP_USABLE,
            },
            MemmapEntry {
                base: 0,
                length: 0x1000,
                entry_type: 2, // reserved
            },
            MemmapEntry {
                base: 0x2000_0000,
                length: 0x400_0000,
                entry_type: MEMMAP_BOOTLOADER_RECLAIMABLE,
            },
            MemmapEntry {
                base: 0xffff_ffff_8000_0000,
                length: 0x10_0000,
                entry_type: MEMMAP_EXECUTABLE_AND_MODULES,
            },
        ];
        // The response convention: an array of entry POINTERS.
        let ptrs: [*const MemmapEntry; 4] =
            core::array::from_fn(|i| core::ptr::from_ref(&table[i]));
        let resp = MemmapResponse {
            revision: 0,
            entry_count: table.len() as u64,
            entries: ptrs.as_ptr(),
        };
        let req_mut = req.as_mut_ptr();
        // SAFETY: `req` is local to this test, so field projection stays in bounds.
        let resp_slot = unsafe { &raw mut (*req_mut).response };
        // SAFETY: aligned volatile write of a pointer-sized slot owned by this test.
        unsafe {
            ptr::write_volatile(resp_slot, ptr::from_ref(&resp));
        }

        let snapshot = usable_memmap(&req).expect("a populated table");
        assert_eq!(snapshot.len, 1);
        assert_eq!(snapshot.entries[0].base, 0x1000);
        assert_eq!(snapshot.entries[0].length, 0x10_0000);

        // An overflowing table is refused, not truncated.
        let big = [MemmapEntry {
            base: 0,
            length: 0x1000,
            entry_type: MEMMAP_USABLE,
        }; MAX_MEMMAP_ENTRIES + 1];
        let big_ptrs: [*const MemmapEntry; MAX_MEMMAP_ENTRIES + 1] =
            core::array::from_fn(|i| core::ptr::from_ref(&big[i]));
        let big_resp = MemmapResponse {
            revision: 0,
            entry_count: big.len() as u64,
            entries: big_ptrs.as_ptr(),
        };
        let req2 = SyncCell::new(MemmapRequest::new());
        let slot2 = req2.as_mut_ptr();
        // SAFETY: `req2` is local to this test.
        let resp2_slot = unsafe { &raw mut (*slot2).response };
        // SAFETY: aligned volatile write of a slot owned by this test.
        unsafe {
            ptr::write_volatile(resp2_slot, ptr::from_ref(&big_resp));
        }
        assert_eq!(usable_memmap(&req2), Err(MemmapError::TooManyEntries));
    }

    #[test]
    fn base_revision_detects_bootloader_acknowledgement() {
        let cell = SyncCell::new(BaseRevision::new(LIMINE_BASE_REVISION_TARGET));
        assert!(!cell.is_supported());

        // Simulate Limine zeroing the revision field on acknowledgement.
        let base_mut = cell.as_mut_ptr();
        // SAFETY: `base_mut` comes from local `cell`, so field projection stays in bounds.
        let rev_ptr = unsafe { &raw mut (*base_mut).revision };
        // SAFETY: `cell` is owned exclusively by this test and `rev_ptr` is aligned.
        unsafe { ptr::write_volatile(rev_ptr, 0) };
        assert!(cell.is_supported());
    }

    #[test]
    fn framebuffer_request_reads_populated_response_and_first_descriptor() {
        let req = SyncCell::new(FramebufferRequest::new());
        assert!(req.response_ptr().is_null());
        // SAFETY: `response` is null, so `response()` returns `None` without deref.
        assert!(unsafe { req.response() }.is_none());

        let mut pixel_mem = [0u8; 64];
        let fb = Framebuffer {
            address: pixel_mem.as_mut_ptr(),
            width: 4,
            height: 4,
            pitch: 16,
            bpp: 32,
            memory_model: LIMINE_FRAMEBUFFER_RGB,
            red_mask_size: 8,
            red_mask_shift: 16,
            green_mask_size: 8,
            green_mask_shift: 8,
            blue_mask_size: 8,
            blue_mask_shift: 0,
            unused: [0; 7],
            edid_size: 0,
            edid: ptr::null(),
        };
        let fb_ptrs = [ptr::from_ref(&fb)];
        let resp = FramebufferResponse {
            revision: 0,
            framebuffer_count: 1,
            framebuffers: fb_ptrs.as_ptr(),
        };

        let req_mut = req.as_mut_ptr();
        // SAFETY: `req_mut` comes from local `req`, so field projection stays in bounds.
        let resp_slot = unsafe { &raw mut (*req_mut).response };
        // SAFETY: `req` is local to this test and `resp` outlives the read below.
        unsafe { ptr::write_volatile(resp_slot, ptr::from_ref(&resp)) };

        // SAFETY: `resp` lives on the stack for the duration of this test.
        let got_resp = unsafe { req.response() }.expect("response should be populated");
        assert_eq!(got_resp.framebuffer_count, 1);

        // SAFETY: `fb_ptrs` and `fb` live on the stack for the duration of this test.
        let got_fb = unsafe { got_resp.first_framebuffer() }.expect("primary framebuffer");
        assert_eq!(got_fb.width, 4);
        assert_eq!(got_fb.height, 4);
        assert_eq!(got_fb.pitch, 16);
        assert_eq!(got_fb.bpp, 32);
        assert!(got_fb.is_rgb());
        assert_eq!(got_fb.byte_len(), Some(64));
    }

    fn make_test_fb(address: *mut u8, width: u64, height: u64, pitch: u64) -> Framebuffer {
        Framebuffer {
            address,
            width,
            height,
            pitch,
            bpp: 32,
            memory_model: LIMINE_FRAMEBUFFER_RGB,
            red_mask_size: 8,
            red_mask_shift: 16,
            green_mask_size: 8,
            green_mask_shift: 8,
            blue_mask_size: 8,
            blue_mask_shift: 0,
            unused: [0; 7],
            edid_size: 0,
            edid: ptr::null(),
        }
    }

    #[test]
    fn framebuffer_byte_len_rejects_overflow_and_over_isize_max() {
        let overflow_fb = make_test_fb(ptr::null_mut(), 1, u64::MAX, 4);
        assert_eq!(overflow_fb.byte_len(), None);

        let over_isize_max = make_test_fb(ptr::null_mut(), 1, (isize::MAX as u64) + 1, 1);
        assert_eq!(over_isize_max.byte_len(), None);

        let product_over_isize_max =
            make_test_fb(ptr::null_mut(), 1, 2, (isize::MAX as u64 / 2) + 1);
        assert_eq!(product_over_isize_max.byte_len(), None);

        let exact_isize_max = make_test_fb(ptr::null_mut(), 1, isize::MAX as u64, 1);
        assert_eq!(exact_isize_max.byte_len(), Some(isize::MAX as usize));
    }

    #[test]
    fn framebuffer_validated_buffer_bounds_checks_null_zero_isize_and_wraparound() {
        let null_fb = make_test_fb(ptr::null_mut(), 4, 4, 16);
        assert_eq!(null_fb.validated_buffer_bounds(), None);

        let hhdm_addr = ptr::without_provenance_mut::<u8>(0xffff_8000_0000_0000);
        let empty_fb = make_test_fb(hhdm_addr, 4, 0, 16);
        assert_eq!(empty_fb.validated_buffer_bounds(), None);

        let over_isize_fb = make_test_fb(hhdm_addr, 1, (isize::MAX as u64) + 1, 1);
        assert_eq!(over_isize_fb.validated_buffer_bounds(), None);

        let wrapping_addr = ptr::without_provenance_mut::<u8>(usize::MAX - 15);
        let wrapping_fb = make_test_fb(wrapping_addr, 4, 1, 16);
        assert_eq!(wrapping_fb.validated_buffer_bounds(), None);

        let upper_edge_addr = ptr::without_provenance_mut::<u8>(usize::MAX - 16);
        let upper_edge_fb = make_test_fb(upper_edge_addr, 4, 1, 16);
        assert_eq!(
            upper_edge_fb.validated_buffer_bounds(),
            Some((upper_edge_addr, 16))
        );

        let valid_fb = make_test_fb(hhdm_addr, 4, 4, 16);
        assert_eq!(valid_fb.validated_buffer_bounds(), Some((hhdm_addr, 64)));
    }
}
