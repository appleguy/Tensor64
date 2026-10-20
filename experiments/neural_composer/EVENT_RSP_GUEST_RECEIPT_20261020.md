# Neural Composer: neural-event and RSP guest checkpoint (2026-10-20)

**Owner lane:** M for model evaluation; H hardware explicitly reserved by W7
and never accessed. **Source starting point:** 8c6d665. Evidence classes:
HOST_TRAIN, HOST_TEST, HOST_BUILD, ARES_GUEST_PARTIAL; no MEASURED-PHYS.

## Event-conditioned model, matched heldout

Official NES-MDB archive SHA-256:
\`37610e2ca5fe70359c85170cf1f4982596783bb304c59d9c439f68c24ff4ee93\`
from prior 5,273/5,278 private ingestion. Derived music and checkpoints
remain in private
\`/Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/\`.
No soundtrack bytes or derivatives added to Git. Original compositions
are research-only-unverified. Matched cohort: first 32 eligible training
songs, first 16 eligible validation songs; 48 × 48-step windows with
seed 1997, 9,024 scored notes, 1,774 changed-note targets. Train seed
1996; 192 updates; CPU-only PyTorch; 2 GRU layers, 16-D pitch
embedding/voice, 4-D run-length embedding/voice, per-voice change and
pitch heads. Change/hold is Bernoulli; pitch conditional on change is
categorical with the previous pitch excluded. Cross-entropy is
\`BCE(change) + changed * CE(new_pitch)\`. No GPU jobs touched.

| Model | Parameters | NLL nats/target | PPL | Top-1 | Changed-pitch conditional NLL |
|---|---:|---:|---:|---:|---:|
| Markov2 | sparse | 1.72345 | 5.60383 | .74368 | N/A |
| Hold/change counts | sparse | 1.34890 | 3.85319 | .82347 | 4.19948 |
| Event GRU 64 | **95,124** | **1.22154** | **3.39240** | .80098 | **3.53317** |
| Event GRU 128 | 254,868 | 1.26176 | 3.53161 | .80253 | 3.66570 |

Important: per-note loss can be dominated by copy-forward holds;
the separate changed-pitch NLL is a better indicator of note choice,
though it is not yet a musicality or long-form benchmark. The neural
GRU's higher NLL performance has not demonstrated better listening
preference or phrase development.

CPU results:
\`/Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/event_neural_v1/results.json\`.

## Private audition pack

The \`listen_pilot.py\` script created deterministic A/B/C 8-second
continuations (192 frames each) and a private, hidden-key rating sheet
under
\`/Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/listening_20261020/\`.
The three arms are Markov2, hold/change counts, and the 95K event GRU.
The source has no subjective listening results yet; fixed-seed
automated diagnostics include note-change fraction, distinct pitch
count and exact adjacent two-bar repetition at 120 BPM. Do not redistribute
these music-derived recordings under current rights provenance.

## RSP microcode

An 8×64 INT8 GEMV logical contract is implemented with sign-extended
INT16 SP DMA staging and RSP VMUDH/VMADH + VSAR accumulation. It has
an independent 128-case host oracle (1,024 expected output values),
RSP microcode assembly/link success, and a fail-closed ROM-side
preflight before any enabled music/audio variant.

The guest-specific \`guest_numeric_main.c\` ROM stages 16 deterministic
input patterns and writes its independently checked result to
NZL-mapped 32-KiB SRAM. The Python verifier checks exact SRAM length,
magic, stage, trial count, geometry, FNV-derived signature and zero
mismatches. All results are kept private.

**Ares emulation is currently INCOMPLETE, not PASS:**

- First captured Ares run of the initial guest ROM produced erased
  32-KiB SRAM. No guest signal.
- Instrumented test with intermediate SRAM checkpoints did persist a
  file whose 8-byte magic was \`T64RSPST\` and stage was **5**, meaning
  the guest completed RSPQ overlay registration but did not complete
  the first \`nc_rsp_i8_run\` call before emulator shutdown.
  Possible issues: RSP command, syncpoint/fence, emulator guest behavior;
  stage 5 alone does not distinguish them.
- Additional Ares runs lacked persisted .ram after SIGTERM; macOS
  accessibility prevented automated screenshots and a clean GUI close.
  A return-only RSP microcode diagnostic was built but produced no
  persistent SRAM verdict. It is **inconclusive**, not a pass or fail.
- Exact ROM and local Ares logs/SRAM under
  \`/Volumes/NVM/Tensor64-Private/working/neural_composer_guest_20261020/\`.
  The independent guest verifier rejects incomplete/erased data.

**Safety gate:** no RSP-enabled ROM on physical N64 until successful
guest-side numeric proof, including zero mismatches across all 16
patterns. Do not confuse host test cases or assembler success with
guest execution. The separate S0 audio-only (RSP0) ROM must run under
exclusive SC64 ownership and independent audio capture before declaring
audio soundness.

## Next hardware slot, only when Lane H owner releases

1. Verify no W7/other H agent ownership and re-check SC64 lock; use
   \`sc64_session\` with bounded hold/reboot and the ROM's early crash
   recovery. Never launch uncoordinated parallel port activity.
2. Run the S0 RSP0 deterministic audio-only ROM for a short startup
   session, then bounded playback, capturing independent stereo output
   and buffer-service logs; check waveform discontinuities, not only
   \`late_service\` counters.
3. After zero verified underruns, test S4/S8/S16/S24 **CPU** INT8
   coexistence variants in increasing intensity, preserving baseline
   and exact ROM hashes. Terminate after first abnormal audio condition.
4. Only after Ares guest checks are fixed, run isolated RSP GEMV
   numerical confirmation with SRAM verifier; only then profile
   audio/RSP queue-sharing and progressively increase tile rate.
5. Train neural event variants at matched longer budgets, add
   melody coherence/music phrase metrics, and obtain blind ratings
   across private A/B/C audio, with disclosure of data rights.

All physical measurements, failures, and private assets must retain
their original evidence class and hashes.
