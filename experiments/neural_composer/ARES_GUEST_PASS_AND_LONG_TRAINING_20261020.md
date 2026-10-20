# Neural Composer: verified Ares INT8 GEMV, 128-song long training, audio handoff

Date: 2026-10-20. **Starting Tensor64 commit:** \`a8ced85e35e04188e4ef0f5ec694c0f7a4146c6b\`.

Evidence: **ARES-GUEST-NUMERICAL** for the 8×64 primitive; **HOST-TEST** for verifier and ROM builds; **HOST-CPU-TRAIN** for music results. **No composer physical N64 audio/timing evidence.**

## Resolved RSPQ defect

Libdragon's \`rspq_write\` packs the first 24-bit argument in the command word. The previous composer \`RSPQ_DefineCommand\` descriptor erroneously used 16 bytes for three arguments and 8 bytes for one, advancing the queue past its next syncpoint. Those were corrected to 12/4 bytes in \`rsp_gemv_i8.S\` by \`a8ced85\`. The previous pre-fix Ares control proved the custom command executed a DMEM entry-marker write while the following fence was skipped. That pre-fix diagnostic was source- and emulator-derived evidence, not physical timing.

## Resolved Ares save evidence: two identical, independently verified guest runs

The old Ares harness used \`SIGTERM\` and intermittently lost the SRAM file. \`run_guest_ares.py\` now first sends \`osascript tell application id "dev.ares.ares" to quit\` to invoke the emulator's unload/save lifecycle. Both successful runs reported AppleScript error -128 ("User canceled") while the Ares process exited **0** and persisted the complete SRAM. The AppleScript error remains part of original evidence: no successful reply is invented.

- Independent run names: \`graceful_v2\` and \`graceful_v2_repeat\`, in the private guest workspace.
- **ROM SHA-256:** \`6c6a68f878bf8250ed0701cbf934bf7987071655a40adf9aab8e7be27c1e4240\` (both).
- **SRAM SHA-256:** \`edf5fbea7c54b9cb517034efde815f0fa723d11328ee3a311af390526f85d17a\` (both, deterministic vectors).
- Each save: exactly **32,768 bytes**, magic \`T64RSPT2\`, completed **16 of 16** input cases, shape **8 outputs × 64 inputs**, reported 0 guest errors.
- **All 128/128 signed32 outputs match independent Python reference**, with zero mismatches, including +127×+127 and -128×-128 extremes and diverse signed patterns. The verifier recomputes inputs and dot products, not merely the guest's count.
- The first saved \`graceful_v2/result.json\` originally reported 112 mismatches because the **host oracle** had interpreted \`((unsigned_byte & 255) - 128)\` as two's-complement casting of the uncentered byte. The guest outputs were unchanged; the oracle was corrected, confirmed by values pinned in new tests (trial 2, lane 0 = -28704; trial 2, lane 7 = 14400). **Original files and original erroneous result.json are preserved**, with independent additive proof.
- Strict \`guest_verify.py\` checks full T64RSPT2 payload checksum, exact geometry, trial count, every signed32 output, guest mismatch count, and persisted SRAM length. A tampered output with a recomputed checksum still fails; legacy T64RSPT1 marks \`independently_checked=false\`.

**Private raw and additive receipt:** \`/Volumes/NVM/Tensor64-Private/working/neural_composer_guest_20261020/\` including \`independent_postfix_verification_v1.json\` and original Ares ROMs, logs, result JSON, and SRAM images. The original record is never overwritten.

**Acceptance statement:** Ares **functional numerical correctness is passed for the isolated 8×64 RSP INT8 GEMV primitive only**. This is not an actual N64 hardware-performance result, not a full 95K GRU run, not a CPU/RSP coexistence measurement, and not evidence of audio underrun freedom.

## Matched 128-song GRU training, three seeds

Rights-uncleared official NES-MDB T64S derived corpus, personal research only; no raw songs, training files, checkpoints or model-generated audio committed. All six runs use identical first 128 eligible long training songs and 16 eligible long validation songs, matched window/content hashes, seeds 1996/2003/2010, CPU-only 95,124-parameter 2-layer GRU64, batch 4, sequence 48, with optimizer budgets 192 or 768.

| Held-out NLL (nats/target), lower better | 128 songs, 192 steps mean ± SD | 128 songs, 768 steps mean ± SD |
|---|---:|---:|
| 2 seconds | 1.39658 ± 0.00178 | **1.36786 ± 0.01365** |
| 8 bars (16 s) | 1.74849 ± 0.00786 | **1.69463 ± 0.01811** |
| 16 bars (32 s) | 1.45415 ± 0.01440 | **1.40362 ± 0.02476** |
| 8-bar changed-note pitch NLL | 3.08043 mean | **3.02788 mean** |

Three-seed, deterministic data subsets and limited length-qualified evaluation. The teacher-forced NLL improvement supports additional training with more diverse data, **not** claims of listenable phrase structure or subjective musical superiority.

Private receipts:
\`/Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/multiseed_20261020/results.json\` and \`multiseed_768_20261020/results.json\`. The repeated baseline cohorts are selected with identical train-ID/window hashes.

## Paired, blinded 8-/16-bar private listening

\`long_form_pilot.py\` now accepts \`--train-songs\`, \`--steps\`, and \`--seed\`, and generates three anonymized A/B/C model arms. One 128-song/768-update seed 2003 pilot produced six private 32-kHz stereo WAVs: for each arm, **512,000 frames (8 bars / 16 s)** and **1,024,000 frames (16 bars / 32 s)**, all checked against their manifest hashes. Fixed-seed Markov-2, hold/change counts and event-GRU64 arms are blinded in \`private_manifest.json\`. Ratings sheet asks for melody, voice independence, harmonic coherence, rhythm, structure and anomalies. **No human ratings yet.**

Private output:
\`/Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/long_form_128s_768/\`.

## Physical-console owner and ordered acceptance

Another Tensor64 hardware lane owned the physical console during this turn, including a live Neural Dream Sculpture SC64 session late in the increment. An unlocked mutex alone is not authorization to preempt a scheduled owner. No SummerCart64 access, power switching, ROM upload, or physical audio capture was attempted.

When Lane H explicitly releases the shared console:
1. Recheck the queue and \`sc64_session\` lock; use shared crash recovery, bounded hold and AUX reset policy. Start S0/RSP0 **audio only**, using current ROM SHA and external stereo capture. Independently measure playback discontinuities and true AI underruns; service-deadline log counters alone are insufficient.
2. If S0 passes, execute S4/S8/S16/S24 CPU INT8 coexistence controls in order, with independent audio recordings and single-variable timing.
3. With the **passed Ares numeric gate** established, progress to S0/RSP1 microprobe only after audio-only acceptance and owner admission. Stop on crash, AUX failure, or audio discontinuities. It does **not** establish numerical correctness of the full trained GRU.
4. Continue real listening ratings, controlled diversity and multi-seed evaluation. Preserve evidence classes and copyrighted derivatives privately.

No unrelated agent, tape, inference, or GPU training service was modified.


## Host ROM preflight

After the RSPQ fix, fresh native cross-compiler builds passed for
`neural_composer_audio_s{0,4,8,16,24}_rsp0.z64` and
`neural_composer_audio_s0_rsp1.z64`. All are 229,376-byte ROM images;
the exact per-ROM hashes, timestamps and test identity are privately
stored in `postfix_rom_manifest.json`. Native C parser, GRU-shape
checksum and INT8 GEMV packing tests passed. **Build success is not
physical console execution, audio playback or verified timing.**
