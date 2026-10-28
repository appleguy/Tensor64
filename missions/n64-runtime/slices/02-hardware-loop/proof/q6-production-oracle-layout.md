# Q6 production-oracle mismatch: source and host evidence

## Observed physical diagnostic

The preserved Q6 startup capture reached `pre_mailbox`, `post_mailbox`, `post_rspq_overlays`, and `START`, then emitted:

```text
T64MPQ,FAIL,reason=oracle_production_mismatch,position=0,row=0,production=-1065056339,oracle=49284
T64MPQ,DONE,ok=0,samples=0,mailbox=1
```

The raw artifact is `/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-32x512-startup-discriminator-phys-v1/usb_raw.bin`, 675 bytes, SHA-256 `01587aea144e884803ac034e29978531a0ac9ca064d02bfa6402b8a85f63154e`. The run receipt records `runner_session_id=91c9b24f-d70a-4884-94ae-530d7ad6d304` and `capture_marker_uuid=3f1bf759-defb-4e44-ad3f-854747243342`; the marker in the raw bytes also uses the latter. This receipt cannot be treated as a strict session-bound capture.

## Source trace and diagnosis

- `benchmarks/n64/kernels/t64_kernels.h` documents command 1 output as low/high 16-bit halves grouped by eight rows.
- `benchmarks/n64/sol5_stream_ffn/main.c` and `benchmarks/n64/sol5_pipeline_v1/main.c` invalidate the raw result after `rspq_wait()` and use `unpack_dots`, combining each group's low and high halves row by row.
- Before the correction, `main_q6.c::verify_oracle_and_serial_production` directed command 1 into `int32_t production[][]` and compared the resulting words directly. The command ABI, queue completion fence, and cache invalidation match the established callers; the Q6 reader omitted their layout decode.
- Fixture 0 gives oracle rows 0 and 1 as 49284 (`0x0000C084`) and 34733 (`0x000087AD`). The raw planar group's first four bytes therefore represent `0xC08487AD` as one big-endian row-major word, signed `-1065056339`, exactly the captured mismatch.

## Correction and verification

Q6 now DMA's each serial production result into a separate raw output buffer, waits for the RSPQ queue, invalidates the buffer, decodes every eight-row group, then compares the decoded values with the independent int64 oracle. `test_q6_contract.c` serializes fixture-0 oracle output into the production layout, checks the captured incorrect word, and checks every decoded row. `test_q6_boot_stages.py` verifies the production path uses the separate raw buffer and decodes only after the completion and invalidation steps.

`runner_capture_binding.py` now provides the pre-listener sequence: a validated `runner_session_id` is written into the raw marker, flushed and fsynced, persisted as both `runner_session_id` and `capture_marker_uuid`, then the listener starts. `test_runner_capture_binding.py` uses a fake stream to verify the call order and rejects mismatched IDs; offline binding also rejects a differing marker UUID when present in run metadata.

The full `make -f Makefile.q6 candidate-check` passed on the host. Corrected ROM SHA-256 is `baca2a8a2f0df4ec7efedb157cc5e269b46bc62e3c5c41572ea403b952042799`. No emulator run or corrected physical run has been performed. This evidence establishes the host decoding and runner identity behavior only; the next physical discriminator is one lead-owned, marker-bound capture to confirm the first serial production comparison passes.
