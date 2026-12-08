/* SPDX-License-Identifier: Apache-2.0 OR MIT */
/* Higher-half x86-64 ELF64 linker script for Limine 12.11.1 (ADR-017).
 *
 * Separates R (.rodata), RX (.text), and RW (.limine_requests/.data/.bss) onto
 * distinct 4 KiB pages with explicit PT_LOAD PHDRs so Limine maps W^X cleanly
 * and mutates Limine request responses in place.
 */

OUTPUT_FORMAT(elf64-x86-64)
ENTRY(_start)

PHDRS
{
    rodata PT_LOAD FLAGS(4); /* R  */
    text   PT_LOAD FLAGS(5); /* RX */
    data   PT_LOAD FLAGS(6); /* RW */
}

SECTIONS
{
    . = 0xffffffff80000000;

    /* The kernel's virtual span: physical span = Limine's load base plus
     * the offset of any address inside these bounds. The frame pool
     * excludes the whole span — a boot allocation that hands out the
     * kernel's own .bss frames corrupts the kernel silently (this is not
     * theoretical; the guest wave's first program page landed there). */
    __image_start = .;

    .rodata : {
        *(.rodata .rodata.*)
    } :rodata

    . = ALIGN(0x1000);

    .text : {
        *(.text .text.*)
        /* The guest-wave payloads live in their own sections so the copy
         * into the user code page is bound to exactly these bytes (the
         * interpreter for the escapes, the measurement loop for the
         * bench, the ping-pong loop for IPC). */
        KEEP(*(.guest.payload))
        KEEP(*(.guest.bench_payload))
        KEEP(*(.guest.pingpong_payload))
    } :text

    . = ALIGN(0x1000);

    /* Limine scans between the start and end markers inside the writable RW
     * segment and writes response pointers and base-revision status in place. */
    .limine_requests : {
        KEEP(*(.limine_requests_start))
        KEEP(*(.limine_requests))
        KEEP(*(.limine_requests_end))
    } :data

    .data : {
        *(.data .data.*)
        /* Keep any linker-synthesized GOT before NOBITS (.bss/.guest_trampoline):
         * an orphan PROGBITS section after NOBITS forces the RW PT_LOAD's file
         * size to cover the entire zeroed .bss + trampoline span on disk. */
        *(.got .got.*)
    } :data

    .bss : {
        *(.bss .bss.*)
        *(COMMON)
    } :data

    /* The guest wave's trampoline stack: placed AFTER every other static
     * so the stack's downward growth can never run through kernel data.
     * (As plain .bss it was placed early and the later statics sat inside
     * its span — the first boot probe wrote straight through them.) */
    .guest_trampoline (NOLOAD) : {
        . = ALIGN(0x1000);
        KEEP(*(.guest_trampoline))
        . = ALIGN(0x1000);
    } :data

    __image_end = .;

    /DISCARD/ : {
        *(.eh_frame*)
        *(.note .note.*)
        *(.comment)
    }
}
