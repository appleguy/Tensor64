# Neural Composer host feasibility receipt (2026-10-20)

**Scope:** bounded, isolated host research and ROM compilation, not a
physical-console run. Parent commit: \`5ede285\`. Run only under Lane M/X
source-file scope, without touching the occupied Lane H console or GPUs.

## Data and licensing

- Official upstream: NES-MDB by Donahue et al. (ISMIR 2018).
- Download URL: https://drive.google.com/file/d/1w2uo1Cmio4gz6nGUhZOtzF54kPkoKyo7/view
- Official archive SHA-256:
  \`37610e2ca5fe70359c85170cf1f4982596783bb304c59d9c439f68c24ff4ee93\`
- Gzip archive: 12,922,275 bytes; safe tar inventory: 5,278 .mid
  regular files, four directories, zero symlinks/hardlinks/path escapes.
- \`decode_midi\` and the local provenance adapter accepted **5,273**;
  rejected **5**: four lacking named/usable four-voice MIDI note data and
  one exceeding the 600-second admission cap. Every rejection is in the
  private manifest, with names/hashes recorded privately.
- Raw MIDI, derived T64S, per-song manifest, model weights and generated
  audio are private at
  \`/Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/\`.
  Neither software's MIT license nor public availability grants rights
  to copyrighted NES game compositions. This corpus is
  **research-only-unverified** and must not be redistributed.

## Matched 64-step CPU pilot

Both GRUs and the second-order Markov baseline trained on the same first
32 admissible \`train\` songs, evaluated on the same 48 frozen 48-step
windows sampled from the first 16 admissible \`valid\` songs.
The same **9,024 target note codes** were scored; two initial rows per
evaluation clip were used as context. Seed 1996. GRU-64/128 have two
recurrent layers, four voices, 16-dim per-voice embeddings, cross-entropy,
batch 4, 48 steps per window, 64 optimizer updates. CPU-only torch 2.14.1.
Model sizes are from actual PyTorch \`numel()\`.

| Model | Parameters | Validation NLL (nats/note) | PPL | Top-1 |
| --- | ---: | ---: | ---: | ---: |
| Markov-2 | Sparse counts | **1.72345** | **5.60383** | **0.74368** |
| GRU-64 | 91,392 | 3.38040 | 29.38258 | 0.34342 |
| GRU-128 | 247,808 | 3.38685 | 29.57264 | 0.34342 |

**Interpretation:** only an undertrained smoke comparison, not a
musical-quality benchmark. Markov's strong result probably reflects
persistent per-frame note states. The neural models need event/change
prediction, more training, gate-quality control, and listening tests.
No claims of convergence or N64 neural performance.

Reproduce from private assets:

\`\`\`sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64"
nice -n 12 /Volumes/NVM/Tensor64-Private/working/neural_composer_cpu_venv/bin/python \
  -m experiments.neural_composer.cohort \
  --manifest /Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/derived/manifest.json \
  --out /Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/cohort64 \
  --train-songs 32 --valid-songs 16 --steps 64
\`\`\`

## Native ROM source/build evidence

- Native libdragon toolchain installed at
  \`/Users/tech/.local/share/n64-toolchain\`.
- Audio-only procedural four-voice player and T64S reader, using
  libdragon \`mixer_poll\` / RSP audio overlay.
- Fixed candidate-shaped INT8 **CPU** test workload: two layers of
  128-wide, three-gate input/recurrent GEMV plus 512×128 output head;
  **237,568 synthetic INT8 weights**, deterministic checksum \`3191cc61\`.
  This does not compute trained GRU outputs; an actual RSP INT8 kernel
  and numerical equivalence tests remain missing.
- Five standalone native build configurations, output ROMs stored
  locally but ignored by Git: \`neural_composer_audio_s{0,4,8,16,24}.z64\`.
  Each ROM is 229,376 bytes. Checksums:
  - 0 Hz: \`a620f0606be1aef1506905fbc691551df4d942f25d7bd3b4a1453f741a5b4229\`
  - 4 Hz: \`db98309fc06e5942ee9d7a29e2822d094a39f6c6d94cf0e1562ced32b50e3a01\`
  - 8 Hz: \`b06559706f4a2438bfbb6275eb1495dc500ebdfd01e528b3a8fcb1f019d34086\`
  - 16 Hz: \`b8e819dfffae695067222ffee9401a0439ce775407665e2d636a0ec5db7e0ef1\`
  - 24 Hz: \`e70cdb3a74fef02471631eb40bffadb0d3c82ee934cfc823ea97d68c58b49ef4\`

**Verification:** libdragon cross-compiler/linker generated all ROMs.
Host \`test_t64s\` and \`test_gru_shape\` both passed.
The Markov model also generated a 16-second, 32 kHz stereo host WAV:
512,000 stereo frames, SHA-256
`daef6b2464f2c77f29851e668b191ae9bedc0738c9fd6c931cbc981c9204a2a0`.
The WAV is private research output and not a physical audio recording.

No Ares test, physical N64 run, real DAC capture, audio-underrun
measurement, or trained N64 forward pass has occurred.

## Next Lane H experiment, when explicitly coordinated

1. Recheck \`AGENTS.md\`, H owner's live queue, upstream/main guard,
   ROM hashes and SC64 lock; no collision with W7 or other H tasks.
2. Audio-only S0 first, 10-minute bounded SC64 session with crash
   recovery, external stereo capture and raw event-log provenance.
   Verify pitch/event ordering, replay repeatability, max audio-mixer
   service time and actual waveform discontinuities. Service deadline
   misses are **not** independently measured DAC underruns.
3. Then S4/S8/S16/S24 CPU-INT8 coexistence probes. Inspect high-priority
   \`rspq\` mixer wait and CPU pressure. Fail closed on crashes or lock
   incompatibility. Do not label these RSP INT8 inference.
4. Build a dedicated candidate-shaped RSP INT8 GEMV microcode
   (tile/caching/quantization contract frozen and host-verified first).
   Re-run matrix after independent correctness checks; inspect
   RSP audio mixing priority and queue overlap with true neural RSP use.
5. Before music-generation claims, train until held-out NLL and
   human listening measures justify replacing Markov. Introduce
   delta/event targets to overcome 24-Hz note-state persistence.

Do not change active physical-console queue, GPU jobs, other agents' dirty
files or unrelated inference services.


## Follow-up: 2026-10-20 native RSP and event-target study

- New RSPQ custom assembly: 8×64 signed INT8 GEMV, host-expanded signed
  INT16 staging. RSP uses VMUDH/VMADH accumulation and VSAR signed32
  output. There is a host-side 128-vector numerical/packing oracle,
  native assembler+linker build, and a ROM-side preflight equivalence gate.
  **Not yet independently demonstrated by N64/Ares guest output.**
- The event-factorized, trained-count model separates HOLD probability
  from changed-note choice. Same 32 training songs, identical 48 windows
  from 16 valid songs, same 9,024 targets as Markov2:
  - Markov2: NLL **1.723449516**, top-1 **0.743683511**.
  - Event hold/change: NLL **1.348900684**, top-1 **0.823470745**.
  - Changed notes **1,774 / 9,024 = 19.66%**; pitch NLL conditional
    on a change **4.199478258 nats**, change-decision NLL contribution
    **0.523338358 nats per target**.
- This shows factorization helps frame-level note likelihood. It does not
  prove better melodies; a stronger test would model/rate transitions,
  section coherence, and paired blind listening preferences.
- All ML/corpus work remains privately retained research-only; no GPU
  use, no shared console run, and no physical timing evidence.
