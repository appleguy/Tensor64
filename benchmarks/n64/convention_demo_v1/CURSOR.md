# T-35 resume cursor

Disposition: **BLOCKED**. This is a partial implementation, not a completed
convention-ROM acceptance or physical handoff. Only this directory was changed.
No GPU, WRX80, SC64 or console was accessed. No external network was used.

## Completed

- Controller shell, text renderer integration, title/intro/replay/menu/live/
  return states, idle transitions, caps/EOS/cancel and Count-rate display.
- T-34's 24 public menu questions and scripted copy; no held-out panel reads.
- Replay source manifest with verified historical physical L110 160-token
  capture, tokenizer/export bindings, token identity and CRC identity.
- Console ByteLevel BPE; all 24 menu questions and five ASCII edge cases match
  the independent tokenizer. Non-English UTF-8 byte fallback round-trips.
- Optional bounded keyboard-frame parser/design; keyboard off/degraded mode.
- G1 generation object, both RSP objects, weights and adapter/core source
  identity verified against the pinned historical 256-context build.
- Menu row packaging: 4,915 unchanged Engram rows, 432,784 package bytes.
- ASAN/UBSAN state/relay tests pass, including host simulated-clock 30 minutes.
  This is not the required Ares soak.
- Earlier unbound Ares shell reached all six states with actual controller
  inputs (22,009 guest ms, constant accounted RDRAM 350,400 bytes). Its renderer
  color packing was subsequently corrected. Final-candidate menu/live-entry
  screenshots were inspected and are readable.

## Failures and retry stop

The first live binding reused the old five-prompt sparse Engram map. Ares
committed 64 tokens, but BM-001 differed from the full-table CPU reference.
That run's 7,644,256-byte accounted RDRAM is not acceptance of the final ROM.

The corrected package uses the unchanged CPU core to discover all row addresses
needed by the 24 menu prompts and their capped greedy continuations. It copies
unchanged trained row bytes into the original G1 map format. Two Ares attempts
with this package reset during the first live prefill, committing zero tokens.
The second attempt added CPU-exception observation; no CPU exception was
captured before reset. The root cause is not established. Assertion, abort,
RSP and wrapper/cache paths remain candidates, not diagnoses.

Both owned failed processes were terminated after the reset was observed. No
background tests remain. Live attempts stopped at the task's two-identical-
failure limit. Do not replay them automatically on continuation.

## Resume action

Capture the assertion/abort/RSP location before another live parity attempt.
For example, enable the existing emulated debug log or instrument the shell's
crash/abort observation hook; preserve the G1 objects and weights. The Ares
harness now fails fast on CPU exceptions or guest-clock reset. Its latest
reset-observation addition is source-only and was not rerun after the stop.

Then resolve the adapter/media binding fault and run BM-001 first. Only after
its CPU/Ares IDs match should BM-009 and BM-024 run. Complete the final-ROM
memory measurement, all-state screenshots and 1,800,000-ms Ares attract soak.
Do not substitute the host simulated-clock soak. Record the exact final ROM
hash and acceptance in `PHYSICAL_MANIFEST.json` before handoff to SCO-292.

The full trained Engram table is ~71 MB; the sparse package is menu-specific.
Arbitrary keyboard input requires broader media coverage or a deliberate
bounded rejection path. Keyboard remains off in this slice. T-68's replacement
replay can be adopted by changing `replay_manifest.json`, without shell edits.

## Evidence map

All artifacts below are durable under `/Volumes/NVM/Tensor64-Private/working/`.
Do not remove failed runs or overwrite them with passing receipts.

| Group | Path suffix | Purpose |
| --- | --- | --- |
| Final blocked candidate | `t35-convention-shell-v2/live/convention_demo.z64` | 8,821,392-byte ROM; exact hash in manifest |
| G1 identity | `t35-convention-shell-v2/g1-identity.json` | Byte comparisons and source hashes |
| Host checks | `t35-convention-shell-v2/host-test.txt`, `tokenizer-proof.json` | Sanitizers, state/relay and tokenizer results |
| Replay | `t35-convention-shell-v2/assets/assets-proof.json` | Physical replay bindings and identity |
| Complete menu row pack | `t35-convention-shell-v2/menu_rows.bin`, `row-package.txt` | Binary table and all-24 CPU packaging log |
| First reset | `t35-convention-shell-v2/live-bm1/ares.stdout` | Menu→live entry→reset, zero commits |
| Second reset | `t35-convention-shell-v2/fault-bm1/ares.stdout`, `ares.stderr` | Same reset, CPU-exception observation enabled |
| Screens | `t35-convention-shell-v2/live-bm1/state-*.ppm` | Guest framebuffers, states 0–4; menu/live PNGs also saved |
| Earlier unbound shell | `t35-convention-shell-v1/ares-smoke.stdout`, `state-*.ppm` | All six states; not final-live acceptance |
| Rejected live tokens | `t35-convention-shell-v1/live-bm1/` | Incorrect sparse-map Ares IDs and host reference |
| Build provenance | `t35-convention-shell-v2/*build.stdout`, `*build.stderr`, `ares-compile.json` | Native build commands/outputs |
| Wall time | `t35-convention-shell-v2/wall-time.json` | Actual run-start to receipt elapsed time |
| Harness provenance | `t35-convention-shell-v2/run-provenance.json` | Managed NVM log/session locators |

The prior owner asks and exact transcript remain in Paperclip's NVM run logs.
The current run directory is
`/Volumes/NVM/Paperclip/instances/main/runs/T-35-1106-Codex-Sol-XHigh-qnucJV`.

Ranked next reads: this cursor (~6 KB), `PHYSICAL_MANIFEST.json` (~8 KB), the
reset logs (range-read `STATE` lines first; cache warnings are verbose),
`backend_l110.c` (~4 KB), `pack_rows.c` (~4 KB), then the original G1 adapter's
initialization/cache/crash paths. ROMs, weights, object files and row packs are
binary evidence; do not load them as text.
