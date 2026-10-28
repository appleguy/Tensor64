# RDRAM RAS probe

The write-enabled image is compile-restricted to the first Pak RAS rung:
1/7/10/4 → 1/2/10/4, changing only the sense field through selector 4.
Selectors 4 and 6 are treated as one Pak timing domain. Selector 0 remains the
recovery island at boot timing.

Build the committed candidate from the repository root:

    go run scripts/build_rdram_ras_timing_write.go

The builder writes the ROM, ELF, map, linked-symbol manifest, build log,
receipt, and exact runner command under
/Volumes/NVM/Tensor64-Private/working/rdram_timing_sprint/. It is host-only;
it never opens an SC64 session. The receipt rejects dirty or uncommitted build
sources, binds the image and runner hashes, and checks linked code, stack and
buffers against the chip-0 island.

The lead dispatches the physical run using the generated run_command.txt.
The runner validates the dedicated receipt and canonical T64RAS,DONE
identity before live.guard() and sc64_session(). It does not require Tick
preregistration. The strict capture verifier runs after acquisition and stores
its result beside the raw capture. ROMs and captures remain outside Git.

Each measurement emits raw CP0 Count windows and summaries for uncached row
hit/miss, cached fills, PI DMA, SP DMA and concurrent PI+SP DMA. The full
conditions include AA/55, address and inverse-address, seeded PRNG,
walking-one/zero, zero and one patterns, followed by 1/10/60-second
refresh-only checks. A failed candidate
is preserved and is not automatically retried.
