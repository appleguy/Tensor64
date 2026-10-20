# Luna task: crash recovery must cover RSP crashes and abort() (2026-10-19 17:5x PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Timebox ~60 min. Build and host tests only: no console,
cart, USB or serial access (I run the physical acceptance test under the SC64 lock).

## Problem (MEASURED-PHYS 2026-10-19)
`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md` promises that a crashing benchmark ROM never wedges the console:
`benchmarks/n64/crash_recovery.c` (`t64_crash_recovery_install()`) logs, polls AUX for 8 s and calls `sc64aux_reboot()`. That
covers CPU exceptions only. ROM 1a v2b hit a libdragon RSP crash (`rspq_syncpoint_wait` timeout). libdragon's `__rsp_crash`
(`/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/trunk-e356bf3f56f7/src/rsp.c:210-454`, read-only) disables
interrupts, calls the current ucode's `crash_handler` (rspq's own handler prints the RSPQ dump), renders the crash console and
calls `abort()`. Nothing polled AUX, the host AUX reboot got no acknowledgement and the owner had to press Reset. Asserts and
other `abort()` paths likely wedge the same way.

## Do
1. Check upstream first: does this libdragon revision (and current upstream libdragon) offer a supported hook for RSP crash /
   abort / assert (e.g. a weak symbol, `rsp_ucode_t.crash_handler`, an inspector hook, `__assert_func`)? Record what you found,
   with file:line, in the receipt (also rejected options).
2. Implement the smallest robust coverage in `crash_recovery.c/.h` so that after an RSP crash, a failed assert or `abort()`, the
   guest emits `T64BENCH,CRASH,kind=rsp|assert|abort,...` over USB (after libdragon's own dump where possible), enters the same
   bounded AUX poll window and then calls `sc64aux_reboot()`. Keep `t64_crash_recovery_install()` the only call a ROM needs, if
   possible; if a per-ROM call is unavoidable, state it and update the protocol doc. Interrupts are disabled in `__rsp_crash`:
   make sure the poll and USB paths work with interrupts off.
3. Add a tiny physical acceptance ROM or a mode in the existing crash test (`scripts/test_crash_recovery_physical.py`, look for its
   ROM) that deliberately triggers an RSP crash (e.g. an overlay command that never completes, so `rspq_wait` times out) and one
   `assert(0)`, and a runner that expects the CRASH line then the AUX-acknowledged reboot. Build it natively
   (`N64_INST=/Users/tech/.local/share/n64-toolchain`, read-only; outputs on NVM, not home). Host tests pass.
4. Do not change other ROMs' sources; they pick up the fix on rebuild. Note in the receipt which existing ROMs link
   crash_recovery.o.
5. Receipt `docs/research_notes/2026-10-19_rsp_crash_recovery_receipt_v1.md`: findings, design, ROM sha256, the exact physical test
   command.

## Rules
Commit with `git commit -m "..." -- <your paths>` (the checkout's index is shared with other workers; never a plain `git commit`).
`scripts/check_upstream_main_only.sh` first; if origin moved, `git fetch` and rebase only when your tree is clean. Push. Then write
result.json with commits, ROM path + sha256 and a <=1000-char summary.
