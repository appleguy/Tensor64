# Offline guest probe: partial, not a ROM result

This is a default-off staging prototype. It is **not yet wired into
`build_g3_stream_decoder_v1.py` or lever9's wrapper**; no new default-off or
opt-in ROM was built, and no guest was run. The existing <=750 ms target is
unverified. No physical measurements were made. The previous Ares RSP-only
results in RESULT.md are separate and do not validate this guest probe.

`stage_guest.py` applies a fail-closed transformation to an already fully
staged disposable G3 decoder directory beneath lever10. It adds the existing
integer overlay with a third, no-DMA command; registers the overlay after
`rspq_init`; and shadows 512-element `e2e_core.c` quantization sums. The CPU
sums remain authoritative and group mismatches are counted. No source outside
the staging tree is modified. This is instrumentation, not a performance
optimization: CPU sums are still calculated, and each shadow call drains the
RSP queue. The expert unpack command is linked but is not invoked.

Each call records VR4300 Count ticks around `rspq_write` plus `rspq_flush`,
and separately around `rspq_wait`. A same-overlay no-DMA command with the same
argument count follows each call, with separate submit/wait counters. It is a
fixed-order control: queue state, cache operations, scheduling and overlay
switching are not matched. Timings include software overhead and can overlap
RSP execution; they are not exclusive DMA or overlay-switch service times.
The reported 2 transfers and 1,056 payload bytes per call are **source-derived
counts**, not hardware counters; queue and overlay-loading transfers are not
included. Counters cover all matching calls from initialization, including
prefill, not isolated per-token or steady-state measurements. They are emitted
once after the sustained token loop. No explicit overlay-switch timing or
count is implemented.

Buffer path: CPU copies activations to an aligned 1,024-byte input, writes back
its cache, writeback-invalidates the aligned 32-byte output, submits the command,
waits for queue completion, invalidates output and compares eight sums. This
protocol is compiled only; no guest execution or physical coherence evidence
has verified it. The extra no-DMA overlay command changes the overlay image;
original Ares entrypoint/hash pins in RESULT.md do not apply to this image.

Validation performed on this checkout:

- `python3 -m unittest -v codesign.binding_chain_750.lever10.test_guest_stage`:
  3 passed, including staging on a preserved G3 source-layout reference,
  repeated-application rejection, output-path restriction, and symlink refusal.
  The report hook is placed before the unbraced token-report loop; no full
  guest compilation has yet validated the transformed main source.
- The N64 cross compiler compiled `guest_probe.c` to a MIPS object, and linked
  the staged `rsp_l10_guest.S` with libdragon `rsp.ld`. These checks do not
  link a guest ROM or prove integration correctness.
- No emulator was run: a full guest execution path with no GPU has not been
  established. No SC64, device, server, GPU, flash, production runtime or
  unrelated source was touched.

Remaining work: connect staging at the correct point in the G3 builder; build
and compare default-off A/A and opt-in ROMs with pinned inputs; prove image and
RDRAM fit; execute deterministic guest parity under an explicitly no-GPU
emulator path; measure overlay switches and characterize DMA with suitable
controls; integrate and test expert unpack if useful. Physical latency,
correctness and the <=750 ms goal require separately authorized physical
validation. No ABBA is recommended on this evidence.
