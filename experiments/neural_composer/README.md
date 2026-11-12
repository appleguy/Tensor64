# Tensor64 Neural Composer

**Current consolidated status (2026-10-26):**
[STATUS_AND_ROADMAP_2026-10-21.md](STATUS_AND_ROADMAP_2026-10-21.md).

We have a provenance-aware NES-MDB research adapter, deterministic four-voice
symbolic scores and host synthesis, a 95K event-conditioned music GRU,
buildable libdragon audio/probe ROMs, and an **Ares-verified 8×64 RSP INT8
GEMV primitive (16/16 trials, 128/128 outputs exact)**. A frozen fixed-point
export now matches the host reference within the stated held-out tolerance,
and an Ares guest composes one full GRU step with exact hidden states and
logits. **Physical timing, sustained audio, and audio/compute coexistence
remain unmeasured.** Music-derived assets are private, with redistribution
rights not established.

The dated receipts below are historical experiment snapshots. For the latest
status and ordered development plan, use the consolidated report above.

For product and interaction exploration, see
[PRODUCT_DIRECTIONS.md](PRODUCT_DIRECTIONS.md) and the local playable
[Eight-note Jam prototype](ux_demo/README.md). The browser prototype accepts an
eight-note motif and runs a small private GRU locally to make three chip-synth
continuations.

## Why this format?

NES-MDB (Donahue, Mao & McAuley, ISMIR 2018) publishes 5,278 songs in
composer-disjoint train/valid/test splits as MIDI and as 24 Hz score data.
This pilot reads ONLY its local \`train/*.mid\`, \`valid/*.mid\`, and
\`test/*.mid\` sources. It maps named P1/P2/TR/NO tracks into a bounded,
monophonic, four-voice grid. At every 1/24-second step, each voice has one
7-bit MIDI pitch (0=rest). The NO code is symbolic; its pitch is not interpreted
as frequency by the synth. Overlapping same-voice notes pick the most recently
started note; velocity, CC11 and CC12 timbre, and subframe onset times are lost.

T64S v1: bytes \`54 36 34 53 01\`, then little-endian uint32 step count,
then 4 x uint8 note codes per step in P1/P2/TR/NO order. Hard length and
duration bounds, no pickle, no shell commands, and no dataset downloads.

**Rights:** the repository's MIT *software* license is not a license to
the underlying Nintendo game compositions. Ingestion defaults to
\`research-only-unverified\`; even a \`reviewed-cleared\` manifest is a
caller attestation requiring a provenance locator, NOT an automated legal
determination. Never commit MIDI, derived notes, song manifests, WAVs, or
trained checkpoints. For redistribution, re-evaluate each musical work and
retrain on an independently cleared corpus. Preserve original official splits;
this adapter does not independently prove composer disjointness.

## Quick commands (from Tensor64 root)

\`\`\`sh
python3 -m unittest discover -s experiments/neural_composer/tests -v
python3 -m experiments.neural_composer.cli ingest \
  --source-root /path/to/nesmdb_midi --out /private/nespilot/data \
  --dataset-revision YOUR_SOURCE_REVISION
python3 -m experiments.neural_composer.cli baseline \
  --manifest /private/nespilot/data/manifest.json \
  --out-model /private/nespilot/markov2.json
python3 -m experiments.neural_composer.cli evaluate \
  --manifest /private/nespilot/data/manifest.json \
  --model /private/nespilot/markov2.json --split valid
python3 -m experiments.neural_composer.cli generate \
  --model /private/nespilot/markov2.json \
  --context /private/nespilot/data/scores/SEED_FILE.t64s \
  --out-score /private/nespilot/continuation.t64s --steps 384
python3 -m experiments.neural_composer.cli render \
  --score /private/nespilot/continuation.t64s \
  --wav /private/nespilot/continuation.wav --seconds 16
\`\`\`

Optional **CPU-only** PyTorch GRU (no GPU reservation or package installation):

\`\`\`sh
python3 -m experiments.neural_composer.cli train \
  --manifest /private/nespilot/data/manifest.json \
  --out-model /private/nespilot/gru.pt --hidden 128 --embed 16 \
  --steps 20 --batch-size 4 --sequence 48 --max-songs 64
python3 -m experiments.neural_composer.cli evaluate \
  --manifest /private/nespilot/data/manifest.json \
  --model /private/nespilot/gru.pt --split valid
\`\`\`

The trainer samples fixed-length teacher-forced windows from the training split,
uses seeded RNG, AdamW and clipping, then evaluates on fixed-seed sampled windows
from validation. No train/validation mixing, no checkpoint loading from
untrusted sources. This is a **smoke and ablation harness**, not a claim of
competitive trained musical quality. Model sizes, export and long-form
generation must be evaluated empirically.

The host WAV synthesizer is a deterministic reference with pulse/triangle/noise,
32 kHz stereo 16-bit PCM, not a VGMPlay/NES-APU or physical N64 audio emulator.
It intentionally has no SoundFont, external executable, network, or license
dependency.

## Next physical ROM acceptance gate

1. Coordinate with Lane H and acquire \`sc64_session\` before physical tests;
   install \`t64_crash_recovery_install()\` as ROM's first executable action.
2. Build audio-only libdragon ROM; play deterministic four-voice event buffer
   through \`mixer_ch_play\`, \`mixer_ch_set_freq\`, \`mixer_ch_set_vol\`.
   Verify audio buffer continuity with 0, 8, 16 and 24 active mix voices.
3. Add resident-INT8 GRU **synthetic shape probe**; profile 0/4/8/16/24
   model steps/sec crossed with voice counts; measure worst-case mixer wait,
   RSP queue time, uninterrupted playback and frame budget. Use existing
   checked PI config but avoid SD reads in audio critical sections.
4. Only after audio-only and candidate-shape gates pass, implement INT8
   quantization, a trusted fixed-point gate/tanh/sigmoid numerical contract,
   and actual trained-GRU inference with host/n64 output comparison.
5. Audio always preempts inference: precompute >=2 bars, bound RSP occupancy,
   and fall back to deterministic motif playback on generator underrun.
   Save physical ROM/SRAM/raw timing and audio capture provenance privately.

Do not claim ~121 MMAC/s from an existing large GEMV benchmark transfers to a
tiny GRU's arithmetic/tensor shape or to simultaneous mixer service. Ares
functional behavior is not physical audio/inference timing.

Sources: [NES-MDB](https://github.com/chrisdonahue/nesmdb),
[libdragon mixer](https://libdragon.dev/ref/group__mixer.html),
Tensor64 \`AGENTS.md\`, \`docs/PORTFOLIO_LANES.md\` and the private
N64 reference skills.


## 2026-10-20 native audio and matched research update

See [host feasibility receipt](RESEARCH_RECEIPT_20261020.md) for source
archive hash, 5,273/5,278 real MIDI ingestion, private asset paths, exact
matched CPU results, 5 ROM SHA-256 digests, build tests, and remaining
physical acceptance gates. The [N64 prototype](n64/README.md) builds
`neural_composer_audio_s0.z64` (audio only), plus 4/8/16/24 Hz
**CPU** INT8-shape coexistence variants. No console timing or true RSP
INT8 neural inference is claimed.

Run the same small rights-aware CPU comparison without GPU reservations:

```sh
/Volumes/NVM/Tensor64-Private/working/neural_composer_cpu_venv/bin/python   -m experiments.neural_composer.cohort   --manifest /Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/derived/manifest.json   --out /Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/cohort64   --train-songs 32 --valid-songs 16 --steps 64
```


## 2026-10-20 neural-event and guest-verification follow-up

See [event/RSP guest evidence](EVENT_RSP_GUEST_RECEIPT_20261020.md).
A small conditional change/pitch GRU improves matched NES-MDB
heldout NLL to 1.2215 nats (95,124 parameters, CPU-only); both event
and pitch losses are reported separately. The private
`listen_pilot.py` script generates A/B/C blinded audio continuations
without distributing any rights-uncleared source bytes.

The RSP GEMV has a guest ROM and strict `guest_verify.py` SRAM
verifier. Ares yielded a **partial checkpoint at stage 5** but no
complete numerical result, so RSP-enabled ROM deployment remains
blocked. No measured physical audio or timing result exists.


## Follow-up: extended 8/16-bar models and RSP dispatch controls

See [RSP/long-form receipt](RSP_LONG_FORM_RECEIPT_20261020.md).
`long_form_pilot.py` compares fixed 2-second, 8-bar, and 16-bar
held-out windows using songs eligible for long-form scoring. The 95K
event GRU is better than count baselines, but 768 training updates were
worse than 192 across this cohort, so no convergence is claimed.
`phrase_metrics.py` saves descriptive, non-preference measurements;
32-second A/B/C WAVs and all soundtrack-derived artifacts remain private.

Ares no-command queue synchronization completed 16 trials (all 128
reference GEMV outputs mismatched as deliberately expected), while
three submitted custom overlay variants persisted checkpoint stage 6.
None supplied a verified numerical GEMV result; physical deployment
is still blocked.


## 2026-10-20 RSPQ descriptor fix and multi-seed music pilot

The [latest RSPQ/data-diversity receipt](RSPQ_FIX_AND_MULTISEED_20261020.md)
explains the corrected packed-command descriptor (3 arguments = 12 bytes),
the independent T64RSPT2 128-output host verifier, and results of six
matched 95K event-GRU CPU trials on 32- versus 128-song corpora. The source
bug is fixed and native builds pass, but **there is no persisted, accepted
16-case guest numeric result yet**. The RSP1 ROM still must **not** be
deployed physically. Data, checkpoints, and WAVs remain private.

## Latest 2026-10-20 acceptance update

Read [the Ares guest-pass and long-training receipt](ARES_GUEST_PASS_AND_LONG_TRAINING_20261020.md)
for the independently verified **16/16 signed-INT8 RSP GEMV cases
(128/128 exact signed32 outputs, two Ares guest captures)** and the
matched 128-song, three-seed 192-vs-768-step event-GRU results.
The earlier incomplete guest-verification notes are superseded by this
new **Ares functional** result, but **physical audio and coexistence
measurement remain unperformed**. Audio-only and CPU coexistence ROMs
are rebuilt and hash-registered privately. Six paired 8-/16-bar blinded
WAVs are private research artifacts; human ratings are outstanding.


## 2026-10-26 fixed-point GRU progress

The fixed-point export contract and integer host reference are in
[FIXED_POINT_EXPORT_CONTRACT.md](FIXED_POINT_EXPORT_CONTRACT.md). The target
guest composes both GRU layers, embeddings, and output heads through the
existing 8x64 signed-INT8 RSP GEMV, then checks exact hidden-state and Q12-logit
outputs in Ares. `fixedpoint.py` writes model exports only under
`/Volumes/NVM/Tensor64-Private`; generated weights, validation inputs, SRAM,
and exact private metrics stay there. This is host numerical and Ares
functional evidence, not physical timing, audio coexistence, or a rights
clearance.

The physical S0/RSP0 procedure is
[AUDIO_ACCEPTANCE_PROCEDURE.md](AUDIO_ACCEPTANCE_PROCEDURE.md). It remains
blocked until an independent stereo audio capture input is available and Lane H
releases the console. The score generated by `n64/make_demo.py` is the
procedural option proposed for any public audio-only demonstration; the trained
NES-MDB-derived checkpoint remains private and `research-only-unverified`.

For a reproducible private recheck, run the exporter against the private
checkpoint and manifest:

```sh
T64_REPO="$PWD"
python3 -m experiments.neural_composer.fixedpoint \
  --checkpoint /Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/listening_20261020/event_gru64_private.pt \
  --manifest /Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/listening_20261020/private_manifest.json \
  --out /Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/export_v1
```

The exporter refuses a non-private output directory. Prepare four held-out
guest vectors, then build with the private directory as the working directory
so generated binaries stay outside the repository:

```sh
python3 -m experiments.neural_composer.prepare_gru_guest \
  --model-export /Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/export_v1/model.t64ncf \
  --manifest /Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/listening_20261020/private_manifest.json \
  --out /Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/export_v1 \
  --count 4
cd /Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/ares_run
make -f "$T64_REPO/experiments/neural_composer/n64/guest_gru.mk" \
  NC_MODEL_C=/Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/export_v1/model_export.c \
  NC_VECTORS_C=/Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/export_v1/guest_vectors.c \
  BUILD_DIR=build/guest_gru64
cd "$T64_REPO"
```

The bounded Ares runner writes private ROM/SRAM evidence and verifies against
the export and vectors:

```sh
python3 -m experiments.neural_composer.n64.run_guest_ares \
  /Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/ares_run/neural_composer_gru64.z64 \
  /Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/ares_run \
  --seconds 18 \
  --model-export /Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/export_v1/model.t64ncf \
  --vectors /Volumes/NVM/Tensor64-Private/working/neural_composer_fixedpoint_20261025/export_v1/guest_vectors.json
```

Guest C arrays, vectors, ROM, SRAM and evaluation receipts also remain in
private storage; the build recipe and numerical contract are documented in
[n64/guest_gru.mk](n64/guest_gru.mk) and
[FIXED_POINT_EXPORT_CONTRACT.md](FIXED_POINT_EXPORT_CONTRACT.md).

## Rights-clean phrase planner prototype

`phrase_planner.py` builds a deterministic 16-bar C-major score from a small
motif bank, two-bar variations, a four-chord progression, and an exact opening
theme reprise. It uses only symbolic note codes and oscillator/noise voices;
no soundtrack examples or external samples are involved. Structural tests
confirm the reprise and variation. It has not been blindly auditioned and does
not replace the existing S0 audio fixture.

Generate a T64S audition score in scratch with:

```sh
python3 -m experiments.neural_composer.phrase_planner \
  --seed 0 --bars 16 \
  --out /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/neural-composer/phrase_demo.t64s
```

Build a ROM that plays that planner score (the default `SCORE=demo` build is
unchanged):

```sh
make -C experiments/neural_composer/n64 SCORE=planner SEED=7 BARS=16 native
```

A private blind A/B listening pack comparing this planner with the existing
S0 procedural score is at
`/Volumes/NVM/Tensor64-Private/working/neural_composer_phrase_planner_20261026/participant_pack/`.
Its host-rendered clips are verified 32-second stereo PCM; no listener ratings
have been collected. The mapping and descriptive report stay separately in
the private evidence directory, and the metrics make no subjective ranking.
