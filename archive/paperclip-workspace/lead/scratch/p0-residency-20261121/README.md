# P0 residency scratch target — verified toolchain recipe

Owner of this directory: `tensor64-lead` (integration/acceptance). Author of the layout
source that replaces `main.c`: Co-design C lane. This is a scratch target, **not** a git
worktree and not the canonical checkout; the lane sends a unified diff, I apply it here.

## Toolchain (present, verified by building a ROM)

```
N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
PATH=$N64_INST/bin:$PATH
```

- `mips64-elf-gcc (GCC) 16.2.0`, target `-march=vr4300 -mtune=vr4300 -mabi=o64`
- libdragon installed in the prefix: `mips64-elf/lib/libdragon.a`, `libdragonsys.a`,
  `mips64-elf/lib/n64.ld`, headers in `mips64-elf/include/`, `n64tool` and `mkdfs` in `bin/`
- second copy at `~/.local/share/n64-toolchain` (same layout); prefer the NVM prefix so the
  build is host-independent
- no `N64_INST` is set in this seat's environment by default — set it explicitly

## Build (verified 2026-11-21)

```
cd /Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/lead/scratch/p0-residency-20261121
N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain PATH=$N64_INST/bin:$PATH make
```

Output (this directory): `build/p0smoke.elf` 518,216 B, `p0smoke.z64` 131,072 B,
`build/p0smoke.map` 721,081 B. `mips64-elf-size` reports text 114,988 / data 3,000 / bss 1,960.

Gotcha that cost a link failure: `n64.mk`'s `%.z64: $(BUILD_DIR)/%.elf` only carries the ELF
prerequisite, so the ELF rule must list the objects
(`$(BUILD_DIR)/p0smoke.elf: $(BUILD_DIR)/main.o`). With no object prerequisite the link fails
with `undefined reference to 'main'`.

## How P0 is read (no console, no SC64, no GPU)

`__heap_top` / `__heap_end` / `__heap_total_size` are **runtime** symbols in `.sbss`
(libdragon's allocator initialises them at boot), so they cannot be read statically. The static
quantity that P0 needs is:

```
available = 0x80800000 - __bss_end        # RDRAM top for an 8 MiB Expansion Pak
required  = static arrays placed by the layout (stage slots, state, KV, scales, pinned codes)
            + assumed runtime scratch + guard
assert required <= available
```

For the smoke ROM `__bss_end = 0x8001d710`, i.e. **8,268,016 B (7.885 MiB)** available — a
~120 KB ROM leaves ~7.9 MB. That is the number the Co-design C static budget must be compared
against, not the 1.4 MB "runtime_code_heap_stack" block, which is an assumption in their model.

Everything P0 needs is in the `.map` and `mips64-elf-nm`/`size` output; the ROM never has to
run, which is why P0 needs no admission beyond this host.

## P0 result (measured, 2026-11-21): linked-ROM static fit

`p0_static_fit.py` takes the Co-design C lane's `P0_RDRAM_STATIC.json`, emits each
scenario's static component sizes as 64-byte-aligned `.bss` arrays, links a real
libdragon ROM and reads `__bss_end`:

```
python3 p0_static_fit.py /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-slm-codesign-20261120/kernel-sim-v2/P0_RDRAM_STATIC.json
```

Output `P0_HOST_ROM_FIT.json`. `free_after_link = 0x80800000 - __bss_end`; the lane's
`runtime_code_heap_stack` block is *not* placed, so `free_after_link` is exactly the room
left for it (plus any app code beyond the ~118 KB libdragon baseline in the image).

| scenario | scratch assumed | free after link | margin | raw verdict | margin if stack is extra (−66,560 B) |
|---|---|---|---|---|---|
| 0 | 1,400,000 | 1,517,056 | +117,056 | PASS | +50,496 PASS |
| 1 | 1,400,000 | 1,451,520 | +51,520 | PASS | −15,040 FAIL |
| 2 | 1,800,000 | 1,811,968 | +11,968 | PASS | −54,592 FAIL |
| 3 | 1,800,000 | 1,746,432 | −53,568 | **FAIL** | −120,128 FAIL |
| 4 | 2,200,000 | 2,208,256 | +8,256 | PASS | −58,304 FAIL |
| 5 | 2,200,000 | 2,142,720 | −57,280 | **FAIL** | −123,840 FAIL |
| 6 | 2,500,000 | 2,503,168 | +3,168 | PASS | −63,392 FAIL |

Reading: the head configuration (scenario 0, the 489/653 ms case) is the only one that
survives a linked ROM even when the 64 KiB+1 KiB `n64.ld` stack reservation is charged on
top of the lane's assumed block. Scenarios 3 and 5 are physically impossible as written
(their own assumed runtime block exceeds the free RDRAM after linking). The other
"PASS" rows are 3–12 KB, i.e. no margin at all.

Reproduction of the lane's RSP objects from their own sources is byte-identical under both
toolchain prefixes (`/Users/tech/.local/share/n64-toolchain`, the NVM prefix), so the
assembled sizes (.text 976/1024/1168, .data 2784/2784/2912, bss 0) are real section data,
not a claim. They remain relocatable ELF32 objects: no ROM link, no RSP execution, no
numerical parity, no console.
