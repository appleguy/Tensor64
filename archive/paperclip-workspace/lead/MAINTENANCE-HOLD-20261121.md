# Maintenance-hold checkpoint — Studio ingress replacement

Seat: `tensor64-lead` (gcwhs2-372, template `studio`, pinned). This is a **hold**, not a stop:
the session and its model stay up; only new Studio model submissions are withheld until lead
explicitly says resume.

## Standing commitment

No Studio model request is submitted by this seat (no `session new studio ...`, no `session
submit` against a Studio alias, no helper work routed through the Studio template) until lead
announces the ingress replacement is done and explicitly says to resume. Non-Studio work is not
implied either way; in practice nothing is pending that would use another host.

## State at the hold (all verified this cycle)

- Co-design C lane round 2 **accepted**: 3/3 receipts via `sim_receipt_check.py`, 61/61 manifest
  hashes and byte sizes, 43 tests (31 kernel/model/C, 8 w8x64/w8x128 source, 4 native Tick),
  both RSP objects rebuilt byte-identically from their own `.S` under either toolchain prefix,
  both patches apply-clean on `main@01c3a6d18` (neither applied).
- P0 measured, not assumed: `lead/scratch/p0-residency-20261121/p0_static_fit.py` links the
  lane's static components into a real libdragon ROM and reads `__bss_end`. Result: scenario 0
  (head, 1.4 MB scratch) passes with +117,056 B raw / +50,496 B after the 66,560 B stack charge;
  scenarios 3 and 5 fail by 53,568 and 57,280 B; the rest pass only by 3–52 KB.
- Replies sent: `b-9jicq` comment, peer-mail 14526 to `web-t64-slm-codesign`, FYI stored for
  lead. `SIM-CODESIGN-OWNERSHIP.md` §6 carries the P0 table; backup
  `SIM-CODESIGN-OWNERSHIP.md.before-20261120-p0`.
- My own earlier review flags withdrawn: the 4,222 B DMEM prose was correct, and the scenario-6
  sum reconciles once `padding_before_B` is counted.

## Not done / not admitted

- P1 hardware leg: needs a `t64-hardware` owner, an exclusive `sc64_session`, a ROM sha256 and a
  lease id, in that order. None exists; nothing requested.
- C lane next round: re-derive the budget with `free_after_link` replacing the assumed runtime
  block, and resize or drop scenarios 3/5. Waiting on them, not on me.
- `HELPER-TASK-SHAPE-AUDIT.md` is ready to submit but unfiled: no free local slot at the last
  check (WRX 4×DeepSeek + 1×Sabi, Studio 2/2, mac-qwen erroring, flux GPU1 at 7,216/8,192 MiB).
  It must not be submitted through Studio until lead resumes.
- `b-5fbif` Falcon-H1 console-speed mail and the two owner questions (mamba-ssm build route,
  T-34 panel evaluator) remain unaddressed by this seat; both need lead batching, neither is
  mine to start.

## On resume

1. Re-read this file, `SIM-CODESIGN-OWNERSHIP.md` §6 and the C lane's next `RESULT.md`.
2. First action: re-run `p0_static_fit.py` against the lane's revised budget and only then
   accept or reject the next round.
3. Any helper submission goes to a demonstrably free slot, with its brief and acceptance rule.

Next-difficulty: 2.0 (review-and-measure cycle; the open design work is the C lane's)
