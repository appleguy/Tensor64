# Qwen SC64 tight-loop session archive

> **Historical record, not an active execution cursor.** Snapshot from the Qwen linked-worktree session ending 2026-10-07 (`0cf30e9`). Branch/HEAD, device-power status, staged artifact state, and next-action statements below are historical. Authoritative live plan: [CODESIGN_EXECUTION_CURSOR.md](CODESIGN_EXECUTION_CURSOR.md). Physical capture paths below refer to untracked files in the Mac Pro Qwen worktree, not repository-tracked artifacts. Cherry-picked work on `main` has different commit hashes.

**Created:** 2026-10-07 · **Session:** direct supervisor execution (not Qwen) · **Lane:** H — Hardware & Execution
Recovery mechanism for context compaction / mobile disconnect. Keep concise and current.

## Repository state

- Branch: `agent/qwen38-mac-edit`
- HEAD at cursor write: `58ee165` (accepted-U05-A docs checkpoint) + this cursor commit
- Canonical `origin/main` seen by guard: `a872162d883b21e8352cbeae1ba372da9e60ef0c`
- Guard: PASS in isolated mode (`T64_ALLOW_ISOLATED_WORKTREE=1 T64_EXPECTED_BRANCH=agent/qwen38-mac-edit` prefix every repo-touching command; env does not persist between shell tool calls)
- Guard ordering: isolated mode requires a clean tracked tree (both `git diff` and `git diff --cached` quiet), so it is a unit-start gate; it cannot pass between an edit and its commit. Run guard → work → commit → guard.
- Tracked dirty state: clean (at commit time)
- Unpushed local commits awaiting Scott review: `1594a37` calibration harness · `e83c16d` diagnostic checkpoint · `f7afb6e` provenance fix · `58ee165` accepted U05-A docs · this cursor
- Shared `pre-push` hook installed at canonical `.git/hooks/pre-push`: blocks `refs/heads/agent/qwen*` (push and delete) unless `T64_ALLOW_AGENT_PUSH=1`; falls through to `git lfs pre-push`. Tested 2026-10-07.

## Current hypothesis

**RESOLVED AND PHYSICALLY PROVEN.** The U05 physical wedge was the RSPQ first-argument ABI mistake (fixes `43c6723` / `9605e68`, regression coverage `codesign/tests/test_rsp_compute_probe.py`). On 2026-10-07 the fixed diagnostic ran to completion on physical hardware: 15/15 rows, every row `verify_match=1`, `work_boundary=rsp_vector_dot_compute_only`, association verified. First attempt (10:27) classified `capture-association-failed` on stale SRAM because the deployer's AUX-mediated reboot could not restart the wedged old ROM; Scott power-cycled (the canonical precondition of `run_u05_rsp_compute_after_reset.py`), after which the upload/boot sequence succeeded.

## Latest validated increment (2026-10-07)

- **First successful physical U05 diagnostic:** capture `benchmarks/n64/results/physical-sc64/20261007-104424--0700-u05-loop-c7a04ea-20261007-104400` → `complete-diagnostic`, `validated-complete` (extractor: `T64HW02 complete bytes=7532 crc32=035e0996`), `rom_association_verified=true`, `rom_build_id=t64rom1:c7a04ea66cfa9f9bab3769f0`, 15 rows, PI profile actual 5/7/15/1 applied, `STATUS,cost_primitives,passed`, `calibration_eligible=false` (diagnostics on, by law).
- **First accepted physical U05 calibration-grade capture:** `20261007-110341--0700-u05-calib-e83c16d-20261007-110309` → `complete-calibration`, `calibration_eligible=true`, all nine §16 checks true (see "Exact next two increments"). Ares gate for the calibration ROM: `prephysical-calib-e83c16d`, `DONE,seq=2`, T64HW02 validated, 12 s.
- **Current-HEAD calibration re-run:** `20261007-205711--0700-u05-calib-58ee165-20261007-205640` → `complete-calibration`, `calibration_eligible=true`, all nine §16 checks true, `validated-complete`, ROM association verified. ROM `t64rom1:58ee1656672044fcc373a2d3`, ROM sha `de75bbb021a45c3d403de9880805feede55560ec73b1470eb4a9504875572b64`, ELF sha `4b881e0038f9899a4fc3cd8a347b29e6edecff45f82dce54caeff4453bf03bcb`. Hardware medians: 2048→1014, 4096→1645, 8192→2901, 16384→5447, 49152→15614 ticks at 46.875 MHz; corroborates the accepted e83c16d capture and diagnostics-off compute-only timing.
- Focused tests: guard 7/7 · `test_u05_hardware_loop.py` **9/9** (3 legacy + 6 calibration acceptance) · `test_rsp_compute_probe.py` 3/3.
- Harness extended: `u05_hardware_loop.py` now has `--calibration` on prepare/classify/run — separate artifact dir `dist/cost-primitives-rev4/rsp_compute`, diagnostics-off manifest (`calibration_eligible=true`, autorun 1500 ms), quiet window ≥10 s, label prefix `u05-calib-`, and full mission-§16 acceptance checks (15 rows, boundary, `verify_match=1`, diagnostics off in telemetry+flags, hardware/PI profile, capture provenance via capture-time tracked-only `git-status.txt`, staged ROM/ELF hash integrity). `verify_manifest(mode)` enforces per-mode flags.
- Commits this session: `1594a37` calibration harness + tests · `e83c16d` cursor checkpoint (diagnostic) · `f7afb6e` provenance tracked-only fix.

## Latest Ares result

- Diagnostic ROM gate at `c7a04ea`: `prephysical-c7a04ea` → `T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=3` (control-flow truth only, never timing evidence)
- Current-HEAD calibration ROM gate: `u05-head-calib-20261007` → `T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=2`, T64HW02 validated (control-flow truth only, never timing evidence).

## Staged calibration ROM (used for the current-HEAD physical run)

- Kind: `tensor64_cost_primitives_rev4_physical_build` (schema 17, rev 4, scope `rsp_compute`)
- `source_commit`: `58ee1656672044fcc373a2d3c82f96488fca1de0` (== HEAD at prepare time; still current HEAD at this cursor write)
- `rom_build_id`: `t64rom1:58ee1656672044fcc373a2d3`
- ROM SHA-256: `de75bbb021a45c3d403de9880805feede55560ec73b1470eb4a9504875572b64`
- ELF SHA-256: `4b881e0038f9899a4fc3cd8a347b29e6edecff45f82dce54caeff4453bf03bcb`
- `u05_rsp_diagnostics=false`, `calibration_eligible=true`, `tracked_source_dirty=false`, autorun 1500 ms
- Binding rule: any commit after `prepare` changes HEAD and invalidates the manifest → re-run `prepare` before any physical `run`. The accepted older diagnostic/calibration captures retain their own archived build IDs and remain valid historical evidence.

## Physical evidence

- **Latest physical capture:** `benchmarks/n64/results/physical-sc64/20261007-205711--0700-u05-calib-58ee165-20261007-205640` — `complete-calibration` / calibration-eligible / validated-complete / association verified / 15 rows / all `verify_match=1`. This is current-HEAD calibration-grade evidence.
- **Previous diagnostic capture:** `benchmarks/n64/results/physical-sc64/20261007-104424--0700-u05-loop-c7a04ea-20261007-104400` — `complete-diagnostic` / validated-complete / association verified / 15 rows / all `verify_match=1`. Preserved with provenance; timing inside it is diagnostic, never calibration.
- Earlier attempt `20261007-102710--0700-u05-loop-c7a04ea-…` — `capture-association-failed` (stale SRAM from pre-fix ROM; deployer AUX reboot could not restart a wedged guest). Preserved as evidence of the failure mode.
- Prior state: `20261006-210955…6b88059-after-power-cycle` validated-partial, `stage=benchmark_case(30)` — root cause since fixed.
- Recovery narrative: SC64 USB stayed alive; AUX dead (wedged pre-fix ROM or no guest) → ladder B/C; Scott power-cycled (no physical RESET access); post-cycle upload+reboot worked (guest boots fresh from `Bootloader -> ROM`).

## Console / SC64 state

- N64: **ON** (current-HEAD calibration ROM uploaded, rebooted, completed, and captured successfully at 20:57 PDT). Guest = calibration ROM with diagnostics OFF; AUX healthy at last run.
- SC64: USB `ftdi://s:0x0403:0x6014:SC64A9NQ69`, firmware v2.20.2, boot mode `Bootloader -> ROM`, save SRAM 256k, ROM write disabled.
- No manual action currently owed.

## Blockers

- Hardware: none for U05-A calibration. The current-HEAD calibration run completed cleanly.
- Host fit: compliant co-design Python stack is still missing (`protobuf==7.36.2`, `onnx==1.23.1`, `numpy==2.5.3`, `jsonschema==4.26.0`), so the canonical P2 fit cannot be rerun in this environment right now.
- U08/P3: guest CPU↔PI contention emission and extraction are still missing.

## Exact next two increments

1. Treat `20261007-205711--0700-u05-calib-58ee165-20261007-205640` as the current-HEAD accepted calibration capture; retain `20261007-110341--...e83c16d...` as historical corroborating accepted evidence. Timing medians match closely enough to show the docs-only HEAD movement did not alter U05 compute timing, with cold-start first-sample overhead remaining visible (2048 sample 0: 1129 lower ticks vs samples 1–2: 1014/1011).
2. If host fitting is needed, set up/install the pinned co-design Python environment, then normalize both accepted captures under the canonical profile and fit `RSP_GEMV_CHUNK` compute-only; do not use any diagnostic-row timing as calibration. If a new physical iteration is desired next, U08 requires guest CPU_PI_CONTENTION support before console time.
3. Console state: N64 ON, SC64 USB alive, no manual action owed.

## Standing laws

- Recovery ladder: A USB+AUX alive → remote relaunch · B USB alive/AUX dead → one physical RESET, no power cycle · C AUX dead after RESET → power cycle · D still dead → stop, investigate. SC64 cart reset ≠ N64 CPU reset; never report it as one. Scott has no RESET access; wifi-plug power cycle is the physical intervention.
- Diagnostics on ⇒ timing never calibration. Calibration-grade requires diagnostics OFF, `calibration_eligible=true`, exactly 15 rows, boundary `rsp_vector_dot_compute_only`, strict complete capture, quiet host window, provenance `git_head==source_commit` + clean tree at capture.
- Never push, merge, rebase, or touch the canonical checkout. Never bulk-add captures. Never fabricate measurements.
