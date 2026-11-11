# Tensor64 Neural Life alpha (2026-10-21)

**V29 CPU neural layout (2026-10-24, MEASURED-PHYS):** [Exact-order group-of-four INT8 neural kernel and physical ABBA results](V29_NEURAL_LAYOUT_PHYSICAL_2026-10-24.md). Built on V28 exact sparse afterglow, on the original N64 at 512×240 biology into 512×480i: **14.668 -> 15.054 partial display iterations/s (+2.63%)**, 1.505 full generations/s. Select `LIFE_NEURAL_LAYOUT=2` for the faster exact-integer accumulator path; preserve `=0` for rollback and reject `=1` weight-major due to measured regression. 28 host tests passed including 50,000 exact native Q7 vector outputs under strict FP compilation; the physical checked ROM passed two full RSP generations. No independent 32×32 macro bitwise checksum or optical TV evidence yet.


**V28 CPU breakthrough (2026-10-24, MEASURED-PHYS):** [Exact sparse density/active afterglow, +81.5% original-N64 throughput and CPU/RSP offload priorities](V28_SPARSE_MOTE_PHYSICAL_2026-10-24.md). Matched 512x240 biology into **512x480i**: **8.0833 → 14.6722 display iterations/s**, full generations **0.8083 → 1.4672/s**, no approximation or update-frequency reduction. V28 optional `LIFE_MOTE_SPARSE_CLEAR=1 LIFE_MOTE_ACTIVE_LIST=1` uses +~617KB RDRAM but was byte-exact across 640 native macro updates and physically verified RSP two complete generations. Optical TV visibility remains unconfirmed. The current dominant CPU kernel is 32x32 neural/chemical math, ~3.12M CPU Count ticks per macro update.


**New V26 morphology + higher intrinsic resolution (2026-10-24, physical numerical validation):** [Full V26 source/physical results and hardware-utilization review](V26_MORPHOGENESIS_512BIO_PHYSICAL_2026-10-24.md). A 512x240 independently simulated life field (122,880 biological cells) is two-tap downsampled into the reliable, single-framebuffer **256x240 progressive VI**. This runs **8.186 display iterations/s, 0.819 complete life generations/s** physically, versus the identical-screen V25 cached reference **16.981 and 1.698**. RSP exact CPU oracle **2x240 tiles and 245,760 checked cells PASS**. Coherent morphological seeding presets 1 and 2 are opt-in, not learned or owner visually approved; the random historical seed remains default 0. TMEM/RDP is not currently used by the CPU-rendered visualizer; RSP queue and CPU pack/scatter overlap already exist. See the report for why paper-quality NCAs require training the local pattern decoder, not only larger cells.


**Current independent optimization, V25 (2026-10-24, MEASURED-PHYS):** [V25 exact row-cache / afterglow study and Tick recommendation](V25_LIGHT_CACHE_TICK_REVIEW_2026-10-24.md). On the original N64, matching 256x240 progressive workloads, **CPU texture generation drops 12.535% and end-to-end display iterations increase 3.292% (16.45 -> 16.99/s)** in a strict ABBA hardware comparison. All 25 host tests pass and 2 complete 61,440-cell RSP generations match the CPU oracle. Set `LIFE_LIGHT_ROW_CACHE=1`, `LIFE_RIDGE_GLOW=0` for the preferred faster build; `LIFE_RIDGE_GLOW=1` is a visually unapproved intrinsic filament-highlight experiment. The physical session was parked and released. Previous owner-accepted **visible-on-TV** baseline remains V16 until a newer build is explicitly judged on-screen. Tick is useful for a *separately calibrated* future CPU/RSP/RDP event schedule, **not** as its existing language-model token simulator.


**Owner direction and acceptance history (read first):** [Neural Life owner guidance, quotations, version-feedback ledger, hardware/visual constraints, and next steps](OWNER_DIRECTION_AND_FEEDBACK.md). For future agents, [local AGENTS.md](AGENTS.md) summarizes the required guidance and supplements the root policies. **Latest owner-accepted visible build is v16; v17 remains software/emulator-qualified only.**

**Historical v13 visual breakthrough:** [v13 64×48 organic microdomains](MICRODOMAINS_V13_PHYSICAL_2026-10-21.md) achieved **8.431 FPS**, +87% over the previous visible single-buffer CPU implementation. The owner **confirmed the video is visible** after a physical console reset and reported a substantially more compelling ecosystem. It removes both diagnostic bars, animates a separate cyclic cellular tissue and 768 motes, and retains a single **256×240 RGB5551 framebuffer (120 KiB), zero depth**. Exact physically executed ROM SHA: `86b8ad83f4375a00c753d430db37fcd1d1e955e60b23615f0b4e8b238c8394c7`. The faster [v14 independent micro/macro cadence](CADENCE_V14_PHYSICAL_2026-10-21.md) measures **10.029 FPS** (+19% against v13) on original hardware, but its visual quality has not been independently accepted by the owner. Build variants from the linked reports; the source Makefile defaults remain a conservative CPU-video baseline.

**V18 RSP integration (numerically verified and physically timed, not promoted):** [Working 64×8-cell RSP microcode, CPU/RSP tile scheduling and exact guest oracle](RSP_V18_RESULTS_2026-10-21.md). The RSP performs actual 16-phase eight-neighbor update and excitation recurrence via SP DMA; **16/16 standalone tile cases PASSED on physical N64** and two complete 30-tile fine-world Ares generations compared byte-exact to CPU outputs. A matched physical 40-second five-band V18 test found **21.61 FPS RSP versus 23.18 FPS CPU**: the scalar RSP backend is **6.8% slower**, despite CPU packing the next tile while RSP computes. The next optimization is vector execution and amortized DMA/queue overhead, not promotion. Owner-visible quality of V18 is still unconfirmed. Owner-approved TV-visible baseline remains **V16**; V17 remains a CPU-only high-resolution fallback. All borrowed physical console sessions were explicitly released, SHA-checked, parked, and relinquished.

**New experimental v17 (software/emulator only):** [Intrinsic 128×120 tissue and banded cache-efficient video](INTRINSIC_V17_SOFTWARE_2026-10-21.md). Independent cellular state rises from 3,072 to **15,360 cells (5×)**, with persistent excitable afterglow, deterministic two-band or four-band updates, paired CPU framebuffer stores and *dirty-band-only cache writeback*. The stable fixed-cell `V17` tag remains. 15 scoped tests and Ares smokes pass; **no physical N64 visibility, FPS or RSP offload has been proven for this build**. The RSP is explicitly inactive pending a true byte-exact microcode kernel and measured win. V16 is the owner-approved visual baseline, not automatically superseded by the v17 experiment.

**Latest owner-approved ROM: v16.** After observing v15, the owner reported unstable/flickering version text and artificial edge filaments. The [v16 fixed-cell revision](CELLS_V16_PHYSICAL_2026-10-21.md) displays a steady **`V16`** identifier through a few immutable 64x48 texture cells and removes the discontinuous 1-pixel edge effects. The owner **confirmed both fixes on their actual N64 TV** and liked the overall result. It measured **9.346 FPS**, +5.6% over v15, on one 120 KiB cached CPU framebuffer with zero depth. New runs should use `LIFE_VERSION_TAG=N LIFE_VERSION_CELLS=1` to show their own build ID. v13 and v15 remain preserved for aesthetic comparisons.

**Video visibility diagnosis:** older RDPQ Neural Life and Neural Dream builds displayed black 240p on the owner's TV despite positive USB/RDP framebuffer evidence. An unchanged historical video-enabled SOL5 ML benchmark became visible after a physical N64 reset. The exact post-reset v11 CPU art and v13 were subsequently visible too; the earlier state is not proven to be caused by the RDRAM timing experiments. See [A/B control](VIDEO_AB_CONTROL_2026-10-21.md) and [initial CPU scanout repair](VIDEO_VISIBILITY_2026-10-21.md).

**Memory coexistence:** One 120 KiB display buffer, no depth or secondary video framebuffer. The 32×32 8-channel NCA ping-pong state and 64×48 microdomain phase buffers are **simulation**, not display framebuffers. The decoder's three weight-DMA slots are unaffected. LM-plus-graphics physical coexistence is still unmeasured; see [memory map review](MEMORY_COEXISTENCE_2026-10-21.md).

**Historical RDP-only evidence:** The original 2D/2.5D RDPQ lane achieved 35.90 FPS in a 4,560-frame run with independent [late RDP framebuffer samples](gallery/n64_rdp_after_2min_v7.png) and [early/late comparison](gallery/n64_rdp_early_vs_late.png). These images and performance readings **did not verify TV-visible output**. See [long-run receipt](LONG_VIEWING_RESULTS.md) and [v3/v4 qualification](PHYSICAL_RESULTS.md). The older alpha notes below describe the historical renderer, not current visible operation.

Independent, native-N64-buildable living-chemistry visualizer. **This is a first
development increment, not an aesthetically finished or hardware-validated
artwork.** No Neural Dream Sculpture files, jobs, shared toolchains, GPU
training, SC64 hardware operations, or Neural Composer code were changed.

## What runs now

- \`life.py\`: deterministic 32×32 × 8-channel NCA, Gray-Scott teacher, and
  palette/displacement renderer; local one-step training and host movies.
- \`weights.h\` and \`weights.npz\`: same CPU-trained model with
  18 inputs → 40 ReLU hidden units → 8 state deltas, **1,040 signed INT8
  weights + 48 float biases**. Nearest-neighbor 4-point Laplacians; F/K
  conditioning; clamped cell state; 8 host updates per second.
- Three parameterized ecologies: **coral**, **bloom**, **aurora**. Their
  numerical differentiations come from conditioned teacher dynamics, not
  independently discovered evolutionary species.
- Three model arms: **pure learned NCA**, **teacher procedural control**, and
  **hybrid**. Hybrid is explicitly **2% neural/98% teacher** for coral and
  aurora; **12% neural/88% teacher** for bloom, not neural-only intelligence.
- \`baselines.py\`: independent cyclic CA and swirling particle field using
  the **same host renderer**. \`fusion.py\`: chemotactic particles coupled
  bidirectionally to the host hybrid NCA. The fusion is host-only.
- \`main.c\` + Makefile: standalone libdragon ROM, drawing a 32×32 CI8
  chemical texture through 24 animated radial RDPQ wedges, bilinear sampling,
  and per-frame TLUT colors. Reuses *techniques*, not source edits, from
  Neural Dream Sculpture's qualified 2D path.
- Native controls: D-pad moves intervention point; A nutrients, B damage,
  Z heat, R changes family, START resets. One neural + procedural simulation
  tick each six submitted frames, palette/camera updated every frame.

## Reproduce on the Mac Pro (CPU only)

\`\`\`sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_life"
export OPENBLAS_NUM_THREADS=1
../../.venv/bin/python life.py train --steps 1300
../../.venv/bin/python -m unittest -v test_life test_visuals
../../.venv/bin/python life.py evaluate
for mode in coral bloom aurora; do
  ../../.venv/bin/python life.py preview --mode "$mode" --hybrid --seconds 12
  ../../.venv/bin/python fusion.py --mode "$mode"
done
../../.venv/bin/python baselines.py cyclic
../../.venv/bin/python baselines.py particles
../../.venv/bin/python analyze_art.py
../../.venv/bin/python make_manifest.py
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make -j3
shasum -a 256 neural_life_v1.z64
\`\`\`

The source does not access the console. Its generated clips, stills,
full \`artifacts/evaluation.json\`, \`artifacts/visual_metrics.json\` and
\`artifacts/manifest.json\` stay in ignored local \`artifacts/\`. The model
checkpoint and native-generated weight header are tracked.

## Evidence and findings

**HOST-TRAINED:** Training on 22,000 synthetic local teacher examples;
2,576 held-out examples, 1,300 CPU Adam steps. Held-out Q8 one-step MSE
\`0.0000121186\` versus zero-update MSE \`0.002844185\`
(relative \`0.004261\`); float MSE \`0.0000077520\`.
Input Q7/int8 native-front-end parity against Q8 host forward was checked
numerically on seed initial states, but N64 C execution has not been run.
One-step fidelity is *not* a long-run stability guarantee.

**HOST-LONG-HORIZON:** At 8 updates/s, evaluate 240/960/4800 steps,
equivalent to 30 s, 2 min, and 10 min. The learned-only model's
2-minute spatial standard deviation is near zero for all three families;
this is a failed long-run candidate. The stabilized hybrid remains
structured after ten minutes (std of active chemical \`v\`: coral
\`0.1217\`, bloom \`0.1282\`, aurora \`0.1110\` in the scored run).
The procedural teacher remains comparably structured. At two minutes a
bounded damage intervention is applied in each arm; subsequent long-run
results are therefore recovery/continued-evolution observations rather
than undisturbed stationarity.

**HOST-ART:** Reproducible 12-second, 12-FPS video sequences with 8-Hz
simulation from a 160-step warm start, three each for teacher, NCA,
hybrid and fusion; plus cyclic/particle baseline. Host-made MP4 videos
are **not captures from N64, Ares, or physical HDMI**.
These visual comparisons are artistic assessments, not blinded ratings:
particle-only and chemotactic fusion yield much finer filaments and
movement than 32×32 chemistry-only. Current strongest subjective
directions are aurora fusion and bloom fusion; they are still visually
busy, with limited silhouette hierarchy and no established 10-minute
animation-quality proof. Pure learned NCA's short clips are misleading
because its field later collapses.

Objective host-video proxies sampled 2 frames/s and downscaled 128²
(\`analyze_art.py\`): aurora fusion temporal RGB L1 \`0.1289\`,
edge L1 \`0.0564\`, 62/64 occupied RGB bins; aurora hybrid
\`0.0411\`, \`0.0185\`, 58/64 bins; particle-only
\`0.1364\`, \`0.0588\`, 60/64 bins. High entropy/edge motion
does **not** prove beauty or biological emergence.

**HOST-COMPILED-N64:** The first independent ROM built successfully
against the pinned installed libdragon/GCC toolchain with no changes
to Dream. \`neural_life_v1.z64\` SHA-256:
\`56e9b1565aa2212ba3cd338e9e5cafc1f0e51fa65653b0ed3cff4b73e8bc7e45\`.
Eight unit tests pass, including deterministic rollout, differentiated
families, intervention, native-weight numeric smoke, CA/particle/fusion.
**No N64/emulator run, physical FPS, memory-access trace, HDMI capture or
RSP timing from this new ROM is claimed.** The first ROM includes no
particle fusion.

**Borrowed performance authority, NOT Neural Life benchmarks:**
Neural Dream Sculpture's **physical N64 USB-marker** v4 observations were
about 59.83 FPS for 2D-only, 39.87 FPS for 576-triangle NCA-period-6,
33.82 FPS for full 576-triangle mode and 50.52 FPS with 192 triangles.
They are short observations, not VI-measured FPS or a timing guarantee
for this larger 1,040-weight model. Source:
\`docs/research_notes/2026-10-20_neural_dream_v5_physical_cadence_style_tiny3d.md\`.

## Ownership and integration boundary

Primary development is isolated under \`experiments/neural_life/\`. The
native code does not link Dream, overwrite its headers or ROMs, touch its
Makefile, or use its console reservation. The SC64 device was actively
owned by SOL11 during this implementation, so **no physical upload was
attempted**. An unheld flock inode alone is never release.

Host-facing representation: \`World.state\` and \`Fusion.state\` are
\`float32[32,32,8]\`, with channels (u,v,glow,scar,nutrient,temperature,
memory,age), periodic boundaries and deterministic seeds. Fusion's
rendered state is a derived compositor output; original chemical state
is \`Fusion.chem.state\`. Future Dream integration should consume either
the derived **CI8 texture+RGBA16 TLUT** or a read-only world-state
snapshot behind a producer/consumer buffer swap; never call the model
from within Dream's existing RDPQ frame submission path or mutate
Dream's rendering files without explicit coordination.

No audio-reactivity, composer integration, cloud inference or paid
services. Future music communication, if approved, must be a separate
event/signal API, not a dependency of simulation.

## Next independent development increments

1. **Stabilize learning genuinely.** Train from on-policy recurrent
   states and multi-horizon loss; evaluate unassisted 10-minute contrast
   and repair before claiming trained NCA emergent life. Compare multiple
   seeds and matched compute against strong Gray-Scott controls.
2. **Port the particle+chemistry fusion.** Begin with 128–512 motes,
   quantized advection, cheap feedback texture, and 2D-only RDPQ.
   Preserve the 32×32 chemical texture/TLUT contract and benchmark CPU
   inference, texture update, and command submission independently.
3. **Use coordinated physical release.** Obtain explicit Lane H release
   and SC64 reservation, rerun upstream guard, acquire \`sc64_session\`,
   run a bounded ROM under crash recovery, verify ROM SHA plus original
   raw USB logs and frame counters, park on exit, release the console.
   The current independent ROM is a **candidate to test**, not a passed
   physical demonstration.
4. **Get actual video.** If HDMI capture becomes available, compare
   matched 30-second footage, not just CPU timestamps or host-produced
   2D renders. Add multi-seed blind pairwise artistic rankings and 2/10
   minute long-form captured motion.
5. Only request shared Dream integration after its owner agrees on
   texture buffer lifetime and ownership. No N64 music work now.
