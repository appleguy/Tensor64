---
slice: OPR.99.0.2.2
candidate_sha: a178571126b5fadd016e4f5641d37bccbf75fdd8
artifact_type: adjudication
verdict: NOT-CLEAR
money_evidence: Both Q6 captures stop before guest START; launch order differs
  from successful RAS while mailbox setup remains untested.
self_check: I inspected the Q6 and RAS run receipts, ROM/header/ELF facts, Q6
  runner, and pre-START guest path; they support the differential and stated
  uncertainty.
---

# Q6 second no-START differential

Evidence class: host-side comparison of two actual physical-session receipts. No console, SC64, or capture was touched during this analysis. Neither Q6 attempt produced timing evidence.

## Compared sessions

- Failed Q6 with stack bootstrap: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-32x512-stack-bootstrap-phys-v1/`
- Successful RAS candidate: `/Volumes/NVM/Tensor64-Private/working/rdram_timing_sprint/captures/pak_explicit_restore_4_to_2_candidate_dwell_meta_v1/`
- Original Q6 failure, preserved: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-32x512-wNptmYGW/`

## Findings

| Boundary | Q6 second attempt | Successful RAS session | Assessment |
|---|---|---|---|
| ROM transfer | 229,376 bytes; SHA-256 `f4ee1852482469cf40d8719056aba766f99cf47171cca00b087aebcb55d9d525`; upload returned 0 and full readback matched | 409,600 bytes; SHA-256 `68c806071e34d6df6042a338b7a69735d04cf825aa5469e34fb613d531915efc`; upload and full readback passed | Transfer corruption is not indicated in either run. |
| N64 header | Magic `80371240`, entry `80000400`, CRC1/CRC2 zero; game code bytes `NZL` | Same magic, entry and zero CRCs; game code bytes `N\0\0` | The only observed header difference is game-code metadata. |
| Boot code / CIC | IPL3 bytes `[0x40,0x1000)` SHA-256 `093581bf974de53755a97c65ad366a5bab48e9f02b80320ba5ba99b785c3d8b7`; pre-upload SC64 info says CIC seed Auto | Same IPL3 byte-range hash; RAS run did not preserve an SC64 `info` response or explicit CIC-seed field | No boot-code or CRC difference is shown; exact RAS CIC setting was not recorded. |
| Stack and ELF entry | ELF entry `0x80000400` = `t64_stack_entry`; `_start` at `0x80000410`; stack set to `0x801F0000` | Same entry, symbols, and stack bootstrap | The previous missing-stack defect is corrected in the second Q6 ROM. |
| Save type | `--save-type sram`; deployer reports SRAM 256k | `--save-type sram`; deployer reports SRAM 256k | No save-type discrepancy is shown. |
| Upload and reboot | `upload --save-type sram --no-shadow`, then ROM readback, then passive debug listener, then a separate `session.reboot()`; its AUX echo was not observed | `upload --reboot --save-type sram --no-shadow`, then marker/listener; readback was deferred until after capture | The launch sequence differs. The Q6 one-off runner is preserved as `runner.py` in its artifact (SHA-256 `e7d300b349971d66511c07ba3f7675a428b48224920bc61b039090c57228a8fc`); the RAS runner is the committed `scripts/run_rdram_probe_physical.py`. |
| Capture result | Listener opened at `19:41:35.664Z`; separate AUX reboot was sent at `19:41:36.004Z`; capture ended after 20 seconds with only UUID marker plus `[Debug]: Started`, no Q6 START, no AUX_IDLE, mailbox `not-read` | Listener opened at `19:29:23.224718Z`; 24,387 raw bytes, terminal DONE, AUX_IDLE seen, strict verifier passed | The generic `Started` line does not identify which ROM emitted it. RAS does not record an equivalent separate AUX-ack field. |

## Guest-side boundary before Q6 START

After `debug_init_usblog()` and the second no-op `sc64aux_init(NULL)`, `main_q6.c` calls `t64q6mb_begin_run()` before emitting `T64MPQ,START`. That function reads both SRAM and cartridge SDRAM, derives a new token, writes both incomplete records, and reads both back. Its PI operations use `dma_wait()` without a timeout. There are no Q6-specific progress lines between generic debug startup and the START record.

The RAS main path does not run this mailbox sequence: it initializes crash recovery, starts USB logging, checks its runtime island, initializes AUX, blanks VI, waits, and emits its own START. Thus the successful RAS boot does not establish that the Q6 mailbox path completes.

## Diagnosis and next action

The stack bootstrap is present and matches the successful RAS image, so it was not sufficient to explain the second failure. The strongest remaining host-side delta is Q6's separate reboot after listener startup versus RAS's `upload --reboot` path. The false Q6 AUX-ack is not proof that the ROM never booted: `SC64Session.reboot()` reports success only when it sees the expected AUX echo within its timeout, while the RAS receipt records the upload command result rather than an equivalent echo result. The generic debug line is also ambiguous, and Q6's blocking mailbox initialization remains a competing guest-side failure point.

One discriminating next action, owned by the lead/runner: have the Q6 runner use the proven RAS launch ordering (`upload --reboot --save-type sram --no-shadow`, then create/flush the marker and open the passive listener, without a second AUX reboot). Add Q6-specific progress records immediately before and after `t64q6mb_begin_run()` and after `rspq_init()`. A single lead-routed run can then distinguish failure to enter Q6 main from a hang in mailbox or RSPQ setup. No third run was started by this analysis, and no RESET is indicated by these host-side facts.
