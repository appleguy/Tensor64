# Independent review: corrected RAS META framing and ROM receipt

Qitem: `qitem-20261028191052-0d1d4948e51af143`

Reviewed by: `t64.reviewer@t64`

Selected path: project `tensor64` → mission `n64-runtime` → active slice `02-hardware-loop`; no component or wave map is selected. The active slice permits Tick to be optional and does not make it a prerequisite for acquisition.

## Verdict

The producer-side framing repair in `f225a1572fd4eaf892ab41eb4aecc83e7258f61f` is supported by source review: the full META is formatted and validated before output, count/CRC use the exact formatted bytes, and the candidate retains its full integrity, retention, restoration, and paired timing checks. **The reviewed receipt is not ready for physical confirmation.** Its recorded ROM, capture, and command paths are on `/Volumes/Vault`, which the pinned runner rejects; the byte-identical copy under `/Volumes/NVM/Tensor64-Private` still embeds those Vault paths.

## Finding

### HIGH — The supplied receipt cannot pass the pinned runner's private-path preflight

The receipt at `/Volumes/Vault/Agentic/Tensor64/working/rdram_timing_sprint/pak_explicit_restore_4_to_2_candidate_dwell_meta_v1/build_receipt.json` records `rom`, `capture_output`, and `console_command` under `/Volumes/Vault/Agentic/Tensor64/working/...`. The matching NVM copy has the same receipt SHA-256 (`af8fe9ff03486336de9dc8e4c9dcb505347d4c03cc7e8c4272757f5f07e594a8`), so its embedded paths are unchanged.

At `scripts/run_rdram_probe_physical.py:74`, the pinned private root is `/Volumes/NVM/Tensor64-Private`. The RAS receipt validator requires the receipt, requested ROM, and output path to resolve beneath that root (`:327-329`), then requires the receipt's resolved `rom` path to equal the requested ROM path (`:330-341`). Thus the exact Vault command fails the private-root check. Using the NVM copies for the command still fails the receipt/ROM equality check because the copied receipt names the Vault ROM. These checks occur before `live.guard()` (`:1553-1555`), so this receipt cannot start a physical session and cannot produce its requested capture. Regenerate the receipt and command with canonical NVM paths before dispatch.

The slice progress entry says the “real receipt preflight passed” and was intercepted at `live.guard()` (`missions/n64-runtime/slices/02-hardware-loop/PROGRESS.md:37`). That claim cannot be reconciled with the inspected receipt bytes and pinned runner logic. It may describe a different path or invocation; do not treat it as proof that this exact receipt passed preflight.

## Repairs verified

- `benchmarks/n64/rdram_ras_probe/record_format.h:10-56` uses target `BUFSIZ`, rejects formatting errors, truncation, missing final newline, and embedded newlines, and exposes the actual formatted length only on success. Preprocessing `<stdio.h>` with the installed MIPS compiler expands target `BUFSIZ` to 1024. The receipt's ROM SHA-256 is `68c806071e34d6df6042a338b7a69735d04cf825aa5469e34fb613d531915efc`; that hash matches both the Vault and NVM ROM copies. The ROM contains the `f225a1572f` build identifier.
- Ordinary `debugf` calls use `vfprintf` in the pinned libdragon source (`/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/preview-39d0d6096130/src/debug.c:364-382`); its 256-byte buffer is only used in the kernel exception path. The SC64 USB writer transfers long writes in repeated 512-byte chunks and submits the full requested size (`src/usb.c:22-23,1465-1528`). The META is emitted in normal `main()` context (`main.c:1025-1031`), so neither limit truncates this record. The host build report records the formatted META as 610 bytes.
- `main.c:271-286` emits only a validated line, then updates CRC over its exact formatted bytes and increments the count. Normal `DONE` is emitted afterward outside that count (`:1150-1156`). The host verifier reconstructs newline-terminated records and checks DONE status, line count, and CRC; it rejects `ERROR` and failed DONE (`scripts/run_rdram_probe_physical.py:985-1037`). On a formatting error, `fail_and_idle()` attempts RAS restoration, emits `ERROR` plus failed `DONE`, and waits for host reboot (`main.c:347-356`). The host verifier will reject that run. The emergency path does not itself prove restoration succeeded; successful-run restoration is separately recorded and checked.
- The boot controls and two staging settings still use full integrity and seven timing repetitions while omitting long dwell. Both candidate selector 4 and paired selector 6 use the full check plus 1/10/60-second retention dwell (`main.c:948-969`, `:724-782`, `:427-475`). The run restores boot timing, verifies both coupled readbacks and integrity, records `RESTORE`, then takes the end control (`:971-992`). The verifier requires the expected write sequence, retention flags, zero error counts, seven-sample raw windows, timing summaries, restoration, and final register state (`scripts/run_rdram_probe_physical.py:1160-1208,1244-1291`).
- Receipt source commit matches the reviewed commit. Its recorded builder and runner SHA-256 values match the working source files (`e61ab33b85cc3b6a53b20279f95041846ed87d822ec89d778776f396b850688b` and `a715df5dbda6a5eb6a1b95fd9b766bfe13ac72e41c262891d2fe895baddb7245`). `physical_run_performed` is false.

## Limits

This was focused source and receipt review only. No tests were rerun, no console or SC64 lock was used, and no physical result is established. Subject to regenerating the receipt under the canonical NVM private root, the source repair is ready for the single bounded confirmation requested by the lead.

Signed: `t64.reviewer@t64`
