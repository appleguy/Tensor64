# RDRAM RAS probe

The write-enabled image is compile-restricted to the final planned Pak RAS rung.
It stages the previously passing settings in order, 1/7/10/4 → 1/2/10/4 →
1/2/2/4, then changes only explicit restore, 1/2/2/4 → 1/2/2/2, through
selector 4. Selectors 4 and 6 are treated as one Pak timing domain. Selector 0
remains the recovery island at boot timing. The guest restores boot timing and
checks both Pak selectors before it reports completion.

Build the committed candidate from the repository root:

    go run scripts/build_rdram_ras_timing_write.go

The builder writes the ROM, ELF, map, linked-symbol manifest, build log,
receipt, and exact runner command under
/Volumes/NVM/Tensor64-Private/working/rdram_timing_sprint/. It is host-only;
it never opens an SC64 session. The receipt rejects dirty or uncommitted build
sources, binds the image and runner hashes, and checks linked code, stack and
buffers against the chip-0 island.

The lead dispatches the physical run using the generated run_command.txt. The
runner validates the dedicated receipt and canonical T64RAS,DONE identity
before live.guard() and sc64_session(). Before starting the byte-mode listener,
it creates usb_raw.bin exclusively and fsyncs a runner UUID marker. Child bytes
are preserved unchanged there; usb_log.txt is a separate timestamped display
log. Once DONE bytes reach the host queue, they wake the consumer without an
extra polling interval. After DONE, the runner waits for the guest's explicit
AUX_IDLE marker, bounded at three seconds if that marker is missing, and drains
bytes already queued without another silence delay. This bounds the host's
post-DONE suffix wait; USB transport latency itself has no fixed bound here.
run_meta records host terminal, capture, readback, verification and teardown
timestamps. The strict verifier binds the raw capture hash, size and UUID to
run_meta, then checks the guest records directly from the raw bytes. ROMs and
captures remain outside Git.

Each measurement emits raw CP0 Count windows and summaries for uncached row
hit/miss, cached fills, PI DMA, SP DMA and concurrent PI+SP DMA. The full
full conditions include AA/55, address and inverse-address, seeded PRNG,
walking-one/zero, zero and one patterns, seven timing windows, PI/SP DMA and
concurrent-transfer checks. Boot controls and the two physically passed Pak
stages still run those full correctness and timing checks, but skip repeated
1/10/60-second retention dwell. Only the new candidate gets all three dwell
checks on both coupled Pak selectors: the current nine-condition ladder drops
from 639 to 142 seconds of deliberate dwell, saving 497 seconds. A failed
candidate is preserved and is not automatically retried.
