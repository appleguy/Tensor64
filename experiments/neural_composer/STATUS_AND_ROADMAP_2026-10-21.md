# Tensor64 Neural Composer: consolidated status and development roadmap

**As of:** 2026-10-21 | **Lane for this update:** X (documentation and handoff)
**Source baseline:** `1dd2f35` (last Neural Composer implementation commit inspected)
**Project location:** `experiments/neural_composer/`

> **Current verdict:** A functioning, reproducible *host-side symbolic music research
> pipeline*, an assembled **native libdragon audio ROM**, and an independently
> Ares-verified **8×64 signed-INT8 RSP GEMV primitive**. Music-model results are
> promising but remain teacher-forced. **No Neural Composer ROM has yet been
> validated on the physical N64**, and the trained music GRU is not running there.
> Ares, host CPU tests, and ROM compilation are separate evidence classes.

## 1. Executive snapshot

| Workstream | Evidence and current outcome | Next gate |
| --- | --- | --- |
| NES-MDB ingestion and rights | Official MIDI archive inspected: **5,273/5,278** usable tracks; five explicit rejects, per-file hashes and original split labels retained privately. Copyright clearance **not** established. | Rights-clean training/distribution path and dataset-quality audit |
| Symbolic score and host playback | Deterministic four-voice **T64S v1** (24 Hz, 0=rest), MIDI adapter, score validation, host 32-kHz stereo WAV renderer, round-trip C/Python tests. | Duration/expression extensions and more musically expressive sound engine |
| Count baselines | Markov-2 and hold/change timing-plus-pitch models implemented, with matched held-out evaluation and deterministic continuation. | Fair held-out phrase/music evaluations, not only frame-level NLL |
| Neural music model | **95,124-parameter, 2-layer GRU64** with separate Bernoulli change and conditional pitch heads, run-length features, seeded CPU-only training, checkpoints and sampling. Larger 128-song, three-seed pilot improves validation. | Longer/diverse training, multi-seed listening, export and fixed-point quantization |
| Native N64 audio | Six 229,376-byte libdragon ROM variants built: S0/S4/S8/S16/S24 CPU shape probes at RSP0, plus S0/RSP1 overlay. Four procedural voices and T64S sequencer; crash recovery wired. | **Physical S0/RSP0 audio capture and underrun test** |
| RSP neural primitive | Real RSP vector-code **8×64 signed-INT8 GEMV**, sign-extended INT16 DMA staging. Fixed 12-byte RSPQ descriptor. **16/16 Ares guest cases, all 128 signed32 outputs exact**, repeated in two runs. | Physical timing and audio/RSP queue coexistence, then full trained-GRU numerical contract |
| Physical-console evidence | **None for Neural Composer.** Shared Lane H owner and SC64 session policy respected. | Explicit H release, exclusive `sc64_session`, raw audio and console evidence |

## 2. Delivered software and data provenance

- `dataset.py`, `midi.py`, `score.py`: bounded MIDI-to-T64S adapter,
  four named tracks (P1/P2/TR/NO), exact compact score validation and
  research-only provenance manifest. Score wire layout: five-byte magic
  ASCII `T64S` followed by version byte `0x01`, then a little-endian
  step count and four note bytes per 24-Hz step.
  Conversions lose subframe onset, velocity/expression and polyphonic overlap;
  this is a research representation, **not a lossless NES performance archive**.
- Official NES-MDB MIDI archive SHA-256:
  `37610e2ca5fe70359c85170cf1f4982596783bb304c59d9c439f68c24ff4ee93`.
  **5,273 admitted, 5 rejected** (four unusable voice-note sets, one exceeding
  duration safety cap). Source, derived T64S, rejection details and individual
  hashes are under the Mac Pro private research workspace, not Git.
  Existing official train/valid/test splits are preserved; the adapter does
  not independently establish compositional or tune-family independence.
- `baseline.py`, `event_baseline.py`, `model.py`,
  `neural_events.py`: count and neural research candidates. The event GRU
  explicitly models `P(change)` and `P(new_pitch | change)`, excluding the
  current pitch from the changed-note vocabulary.
- `cohort.py`, `multi_seed_pilot.py`, `long_form_pilot.py`,
  `phrase_metrics.py`, `listen_pilot.py`: fixed-seed validation, distinct
  training budgets, 8-/16-bar long-form windows, descriptive structure
  metrics, and anonymous A/B/C private listening packs. CPU experiments
  used an isolated PyTorch environment, no GPU queue admission.
- `audio.py`: deterministic reference WAV synthesis, not a faithful NES
  APU or calibrated physical N64 audio model.
- The NES-MDB repository's software license does **not** grant rights to
  redistribute music, derived scores, audio, or trained weights. All
  soundtrack-derived artifacts stay in `/Volumes/NVM/Tensor64-Private/`.
  Public demos need an independently rights-cleared corpus or
  purpose-created procedural/owned music.

## 3. Music quality: comparable results and limitations

### Early small-cohort result (do not mix with later long-song cohort)

A matched 32-song, 48-window evaluation on **9,024 scored note targets**
gave Markov-2 **1.72345** NLL, hold/change-count model **1.34890** NLL,
and 95K event GRU64 **1.22154** NLL after 192 CPU updates.
Only **1,774/9,024 (~19.7%)** targets were actual note changes; the
GRU's conditional changed-note pitch NLL was **3.53317**, versus
**4.19948** for the count model. Note-state persistence means the
frame-level accuracy/NLL can reward holding notes without building
interesting musical phrases.

### Latest fixed long-song cohort: 128 songs, three seeds

The later trial holds **16 long-song-eligible validation tracks** and
the same 2-second, 8-bar and 16-bar windows fixed across all neural
arms. The 128-song training subset and the 32-song comparison are
nested, and seeds **1996, 2003, 2010** are run independently.

| Held-out NLL (nats/target; lower is better) | 32 songs / 192 updates | 128 songs / 192 updates | 128 songs / 768 updates |
| --- | ---: | ---: | ---: |
| 2-second windows | 1.45093 | 1.39658 | **1.36786** |
| 8-bar windows (16 s) | 1.93247 | 1.74849 | **1.69463** |
| 16-bar windows (32 s) | 1.53675 | 1.45415 | **1.40362** |

These are **means across three seeds** and teacher-forced prediction,
not independently generated 16-bar musicality. On 8-bar windows,
mean conditional changed-note pitch NLL improved from **3.08043**
(128 songs, 192 updates) to **3.02788** (128 songs, 768 updates).
Moving to 128 songs improved *all three seeds* on all three window
types. The prior 32-song experiment had worse loss after more updates,
so data diversity appears important; this is not a fully controlled
scaling study.

**Listening package:** three anonymized arms (Markov-2, hold/change,
95K GRU), each with a private **8-bar/16-second** and
**16-bar/32-second** WAV at 32 kHz stereo: six files with validated
SHA-256 hashes and blinded rating guidance. No human scores yet.
Descriptive phrase metrics track event density, register jumps,
pitch-class entropy and onset recurrence. Those metrics do *not*
establish section coherence or listener preference.

## 4. Native N64 implementation and evidence boundaries

- `n64/main.c`, `t64s.[ch]`, `make_demo.py`: four synthetic oscillator
  voices (pulse/square/triangle/pseudonoise) using libdragon RSP mixer,
  note-on/off and pitch controls. The current ROM processes musical
  steps at **output-buffer boundaries**, not sample-accurate event
  times, and has no full trained music model.
- `n64/gru_shape.[ch]`: deterministic **237,568-weight synthetic CPU
  INT8 GRU-shaped** GEMV workload, optionally scheduled at
  4/8/16/24 steps/s *after* output-buffer submission. Its gating is
  simplified, and this is **not** the 95K trained neural model.
- `n64/rsp_gemv_i8.S`, `rsp_i8.[ch]`, `rsp_i8_ref.c`: RSP vector
  GEMV for an 8×64 signed-INT8 tile, with INT8 values sign-extended to
  INT16 DMA staging and exact signed32 accumulation/output.
  An earlier RSPQ descriptor bug (16 bytes for three parameters)
  skipped the following syncpoint. Correct encoding is **12 bytes**;
  one-argument diagnostics use **4 bytes**.
- Two Ares v148 guest executions (`graceful_v2` and
  `graceful_v2_repeat`) each persisted a **32,768-byte T64RSPT2
  SRAM receipt**, with **16/16 trials and 128/128 exact outputs** under
  an independent Python oracle. ROM SHA-256:
  `6c6a68f878bf8250ed0701cbf934bf7987071655a40adf9aab8e7be27c1e4240`.
  SRAM SHA-256:
  `edf5fbea7c54b9cb517034efde815f0fa723d11328ee3a311af390526f85d17a`.
  An initial host-oracle signed-byte interpretation bug was corrected;
  original failing report is retained without rewriting evidence.
- As of the last implementation turn, **16/16 Python tests in both
  standard and PyTorch environments**, native C tests and six standalone
  native ROM builds passed. The ROMs were **built but not executed on
  the real N64**. The private ROM manifest pins each hash.
- **Do not infer** physical MMAC/s, mixer safety, sample continuity,
  underrun rate, RSPQ overlap, or full 95K-GRU feasibility from Ares,
  previous Tensor64 GEMV benchmarks, or successful compilation.

## 5. Recommended next development steps, in dependency order

### P0. Real-console audio-only acceptance (first next action)

**Owner:** Lane H by explicit agreement; the shared SC64 lock being
unheld is not in itself an ownership handoff. Confirm live program
priority and obtain a released console slot. Run under
`scripts/sc64_lock.py` / `sc64_session`, with first-line
`t64_crash_recovery_install()`, bounded execution and automatic
park/recovery.

1. Rebuild and hash **S0/RSP0**; run a short boot and note-sequence check.
2. Capture **independent stereo audio output** and timestamped
   console logs/ROM identity; compare event timing, sound, noise
   and wrap behavior against host synthesis without expecting
   bit-identical waveforms.
3. Run a bounded sustained playback test (target **10 minutes**).
   Define underruns from independent AI/sample evidence, not just
   service-time counters; require **zero observed audio discontinuities
   attributable to the player** for acceptance.
4. Retain raw, hashed captures in private storage and release/park
   the console immediately after collecting the needed information.

**Blocked until:** explicit Lane H release and a real audio capture
path. No physical audio acceptance has occurred yet.

### P1. Audio + compute coexistence, with audio taking priority

Only after S0 qualifies, test separate ROMs with **S4, S8, S16, S24**
synthetic **CPU** INT8 steps/s, one variable per run, same playback and
capture method; stop escalation at the first dropout or crash.
Record max CPU service latency, RSP mixer wait, elapsed wall time,
buffer depth and independently detected underruns. Then try
**S0/RSP1** as a distinct probe for actual custom RSPQ GEMV
coexistence. Ares guest numerical correctness now clears the
functional precondition for that narrow primitive, **not** the
physical queue/timing gate. The current synth has only four voices:
expanding to 8/16/24 real audio voices is a **separate implementation**
before benchmarking those voice counts.

### P2. Connect the trained model to the N64, numerically first

Choose one frozen 95K checkpoint from a rights-reviewed training
corpus; export a small, versioned, hash-pinned integer format with
explicit voice-order, embedding, GRU gate order, bias, saturation,
rescaling, hidden-state and sigmoid/tanh contracts. Build a host
fixed-point oracle, then a target-side layer-by-layer numerical
check before attempting free-running composition. Separate the
known-good 8×64 RSP GEMV from remaining embedding, recurrent gates,
normalization/soft nonlinearities and output-head work. Quantify
resident-RDRAM footprint and scheduler cost on **measured physical
hardware**, including audio priority. Prefer a bounded event queue
with a two-bar-or-greater lookahead and deterministic fallback notes
rather than risking audible stalls.

### P3. Make compositions substantially more musical

Keep hold/change factorization, but test a compact **hierarchical
bar/phrase planner** (motif bank, chord or scale hints, section
boundaries, intentional repetition and transformation) before growing
model parameters. Evaluate pitch accuracy **conditioned on changes**,
change-timing calibration, rhythmic diversity, multi-voice agreement,
long-horizon motif reuse and novelty-vs-coherence on held-out
compositions. Train multiple seeds with progressively larger,
quality-filtered *rights-reviewed* data subsets and pre-registered
budgets. Blind-rate paired 8-/16-bar continuations for memorable
melody, rhythmic shape, harmony, variation and retro-game appeal.
Do not use validation NLL as a substitute for human listening.

### P4. Strengthen sound design and interaction

After stable, gapless four-voice playback, add envelopes, deliberate
note retriggers, better NES-like duty/noise behavior, percussion maps
and optional sampled instruments. Then support controller-input
constraints (mood, style, tempo, instrument/motif changes) without
blocking audio; the model composes ahead, while the mixer plays from
a deterministic bounded queue. Optional pairing with Neural Dream
Sculpture should occur only after both lanes have validated isolated
audio/video performance and hardware ownership.

### P5. Rights-clear release path and packaging

Keep the NES-MDB-derived experiment private until work-level rights
are checked. For a distributable ROM/demo, retrain on owned,
explicitly licensed or algorithmically generated compositions,
track licenses and per-work attribution, and separately verify
instrument sample rights. Preserve reproducible training metadata,
model/checkpoint hashes, licensing manifests, emulator numeric
receipts and **physical audio** captures. Never publish the research
archive or user-private musical derivatives by default.

## 6. Decision gates: what counts as "done"

| Milestone | Pass criterion | Current status |
| --- | --- | --- |
| G0: dataset-to-score provenance | Bounded conversion, split preservation, SHA receipts, exclusions | **Passed for research**, not release rights |
| G1: host music pilot | Repeatable baselines, neural training, held-out losses, 8/16-bar private samples | **Passed as research**; human musicality unrated |
| G2: narrow INT8 RSP correctness | 16 guest cases, all 128 signed32 outputs independently exact | **Passed in Ares**, not physical timing |
| G3: physical audio | Deterministic note sequence, 10-min no-dropout capture, independent WAV/AI evidence | **Not run** |
| G4: physical coexistence | S4/S8/S16/S24 & RSP1 after G3; zero observed player underruns | **Not run** |
| G5: trained 95K fixed-point N64 | Verified full neural path and audio-priority realtime budget | **Not implemented** |
| G6: music and distribution | Blind preference, long-form coherence, rights-cleared content | **Not demonstrated** |

## 7. Where to continue and how to verify

**Authoritative prior receipts** (historical sequence; later evidence
supersedes earlier blockers):

- [Initial host/dataset/native pilot](RESEARCH_RECEIPT_20261020.md)
- [Event-model and early guest status](EVENT_RSP_GUEST_RECEIPT_20261020.md)
- [RSP queue isolation and long-form cohort](RSP_LONG_FORM_RECEIPT_20261020.md)
- [Command-size fix / 32-vs-128-song multi-seed](RSPQ_FIX_AND_MULTISEED_20261020.md)
- [Ares pass and 128-song longer-training receipt](ARES_GUEST_PASS_AND_LONG_TRAINING_20261020.md)

**Private provenance directories** (local Mac Pro; keep out of Git):

- `/Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/`:
  official archive, derived scores, manifests, CPU models/results,
  blind 8-/16-bar listening pack.
- `/Volumes/NVM/Tensor64-Private/working/neural_composer_guest_20261020/`:
  Ares ROMs, untouched 32 KiB SRAM captures, emulator logs, independent
  verification receipts and ROM build manifest.

From the canonical Tensor64 checkout, a cheap host recheck is:

```sh
bash scripts/check_upstream_main_only.sh
python3 -m unittest discover -s experiments/neural_composer/tests -q
make -C experiments/neural_composer/n64 test NC_RSP_ENABLE=0 T64_SHAPE_STEPS_PER_SECOND=0
python3 -m experiments.neural_composer.n64.guest_verify \
  /Volumes/NVM/Tensor64-Private/working/neural_composer_guest_20261020/graceful_v2/test.ram
```

**Suggested next handoff:** "Respect the current Lane H console queue.
With explicit release, perform the S0/RSP0 physical audio acceptance
using `sc64_session`, independently captured audio, hash-pinned ROM
and raw telemetry, then park/release the console. If that passes,
perform the ascending S4/S8/S16/S24 CPU coexistence controls.
Keep the independently Ares-verified GEMV in its proper evidence class.
In parallel, evaluate the six private 8-/16-bar listening clips
blindly and prepare a rights-cleared, fixed-point GRU export spec.
Commit only isolated, verified Neural Composer changes."
