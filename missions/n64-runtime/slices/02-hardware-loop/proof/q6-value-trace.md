# Q6 value-level trace

**State: host-built diagnostic only. No physical console run has been performed.**

The trace-only overlay keeps the normal 28-byte `Multipos_Group` command ABI intact and adds a separate 32-byte trace command. After each K-group command, the trace command synchronously copies the full 0xDA0-byte saved DMEM state to a distinct RDRAM snapshot. This includes loaded activations, packed weights, scale/sum metadata, the dot accumulator, and the accumulated low/high output planes.

The diagnostic ROM runs fixture 0 for M=1 and M=2, schedules A and S, an isolated group-0 command, then complete groups 0–7 sequences repeated twice. It reports group hashes, mismatch counts, the first differing candidate/oracle row and partial, selected values decoded from the actual DMEM snapshot, and complete row arrays for the isolated command and final sequence output. Its synchronous snapshot DMA changes inter-group pacing, so this ROM is for correctness diagnosis and carries no timing claim.

The production candidate has not yet been explained by host evidence. The pinned ROM is intended to discriminate whether divergence starts in the first group or later accumulation and whether repeated M=2 divergence begins at the same group. The source-level host test validates the snapshot decoder and command-size offsets; it does not establish physical RSP behavior. Preserve the existing failed captures unchanged.

`make -B -C /Volumes/NVM/AI_Agent_Runtime/tmp/t64-q6-value-trace-build -f /Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/rsp_multipos_i4_probe/Makefile.q6.trace candidate-check` passes the host snapshot/ABI checks, RSP build, ROM link, and `t64_stack_entry` startup checks. The diagnostic ROM is stored with its host-only build receipt under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-value-trace-hostonly-v1/`.

Physical acquisition remains lead-routed through `t64-n64-runner`; the legacy `run_console.py --execute` path is disabled. Do not score this diagnostic as a Tick or performance result, and do not automatically retry a capture.
