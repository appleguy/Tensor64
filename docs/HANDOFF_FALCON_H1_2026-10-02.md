# Handoff: Falcon-H1-Tiny-90M-Instruct on N64 (cloud session, 2026-10-02)

> Historical cloud-session snapshot. Branch, checkout, and integration instructions below are obsolete; the only current checkout is /Volumes/NVM/AI Coding Projects/Tensor64 on main. See docs/REPOSITORY_WORKFLOW.md.


Repo `appleguy/tensor64`, branch `smol-e2e-decoder` (pushed; do not merge to main without the user).
Read first: `docs/CLOUD_HANDOFF_2026-10-02.md` ("Goal update" section = current goal),
`docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md` (living co-design notes; keep terse).

## Safeguards (from the user, still apply)
No training/distillation. Keep Ares guest counters, host time and physical-console numbers separate
(guest ticks = COP0 count at 46.875 MHz, which is correct, not half speed; the emulator itself runs
~0.65x real time on the cloud VM). No per-layer accuracy/precision tracing or MLX-vs-N64 diagnosis unless the
user asks; basic sanity (finite, valid ids, coherent text) only. Notify the user before proposing a higher
reasoning level or Astra. Commits/pushes to the branch are OK (a stop hook asks for them); no PRs unless asked.
Vocabulary-head reduction changes model behavior: ask first. PI-timing changes are an unvalidated emulator-only
experiment. The user wants terse updates; ask before long tool chains if unsure (they rejected one chained command).

## Current goal
Run `tiiuae/Falcon-H1-Tiny-90M-Instruct` (rev `e6389502a0b12cd8da894b395ba5bf7436873b16`) end to end in Ares,
record a baseline (generated text, guest s/token, prefill, RDRAM, weight movement), then profile and optimize the
largest bottleneck. SmolLM2-135M is finished and archived (results in `benchmarks/n64/results/cloud-ares-smollm2-g64-100tok-gravity.md`).

## State
DONE (all committed):
- SmolLM2 end-to-end decoder (`benchmarks/n64/smol_decoder.c`), 33.4 -> 14.6 guest s/token (PI-bound), 100-token Ares run archived.
- Vectorized RSP kernel `rsp/rsp_gemv_i4v.S` (rows in lanes, vector nibble unpack, segmented MACs, DMEM double buffering;
  VMUDL clobbers the whole accumulator so unpack precedes each uninterrupted VMADH chain). `rsp/gemv_i4.c` has `gemv_i4v_*`.
- Double-buffered slab streaming (`sd_slab_acquire`, cyclic tensor order), 64-bit tick counter, group-major CPU epilogue,
  SRAM save-file log channel, `SMOL_PI_PWD/RLS` experiment knobs, `SMOL_PROMPT_TRUNC` fast benchmark mode.
- Falcon exporter `experiments/open_checkpoints/export_falcon_h1_g64.py` (pack T64FHM01, 52.1 MB) and
  `reference_greedy_generate.py` (MLX greedy reference, `--eos 11 228`).
- Falcon native decoder `benchmarks/n64/falcon_decoder.c/.h` + `host_smol/main_falcon.c`: RUNS NATIVELY with coherent text
  (build below). Mamba2 step (`sd_mamba_step`) with bf16 SSM state, GQA attention, tensor order per layer
  in_proj,q,k,v,o,out_proj,gate,up,down. Natively: prompt 0 matches MLX closely; "What is gravity?" and the haiku diverge
  after ~7-15 tokens (MLX: "Gravity is a fundamental force of nature that causes..."; native: "...of nature, discovered by Sir
  Humphrelle..."). Divergence cause is NOT investigated (candidates: bf16 SSM state, int16 activation quantization).
  The user said no deep diagnosis; an optional one-line experiment was pending: compile with fp32 state
  (`-DT64_FALCON_STATE_F32`, native only; needs the small sd_state_t patch described in "Next steps" 1) to see if it
  matches MLX better. User rejected that tool call mid-way (unrelated to its content); ask or skip.

NOT DONE:
- Falcon ROM build (Makefile has no `MODEL_FALCON_DECODER` option yet; bench.c has no branch yet) and the first Ares run.
- RDRAM budget for Falcon is unmeasured: state bf16 2.36 MB + conv 0.26 MB + KV (ctx 160) 1.97 MB + slabs 2x0.49 MB + buffers.
  fp32 state (4.7 MB) would not fit in 8 MiB.

## Next steps
1. (optional) fp32-state native comparison; otherwise move on.
2. Add `MODEL_FALCON_DECODER=1` to `benchmarks/n64/Makefile` (copy the SMOL_DECODER blocks: variable, requirement for
   MODEL_WEIGHTS_FILE, `-DT64_MODEL_FALCON_DECODER`, `falcon_decoder.o` in OBJS, ROM title) and a branch in `bench.c`
   calling `benchmark_falcon_decoder()`; include `falcon_decoder.h`. Both decoders define static `sd_*` symbols, so link
   only one per ROM (guard with the Makefile flag). Smol-only macros T64_SMOL_* are reused by falcon_decoder.c.
3. Build ROM with the Falcon pack, run `tools/run_ares.sh` with `SMOL_PROMPT_TRUNC=1`-style fast mode first
   (set `SMOL_MAX_NEW=2 SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=1`), check SRAM log: INIT heap_used, prefill/step ticks, tokens.
4. Full run (default prompt 1, MAX_NEW 100) in the background (~30+ min wall), then record results in
   `benchmarks/n64/results/` and update the co-design notes (measured bytes/token, Mamba cost, state size).
5. Profile: expect PI streaming ~50 MB/token (~9.7 s at 5.2 MB/s) as the floor; then CPU Mamba scan/epilogue, then
   batching prompt positions per weight DMA, cheaper epilogue, RSP for scan.
6. Archive/update `docs/CLOUD_HANDOFF_2026-10-02.md` goal text with results; commit and push.

## Environment recreation (cloud VM is ephemeral; check what still exists first)
- Toolchain: libdragon pinned `e356bf3` at `/home/user/dragonminded/libdragon`, installed to `/opt/n64`
  (`N64_INST=/opt/n64 PATH=/opt/n64/bin:$PATH`). Source clone via `add_repo`/proxy git; build ~1 hour with JOBS=4
  (`tools/build-toolchain.sh`, then `make && make install && make tools && make tools-install`). Run long builds with
  run_in_background; processes die between idle turns otherwise.
- Ares v148 source `/home/user/ares-emulator/ares`; build: `cmake -S . -B /home/user/ares-build -G Ninja
  -DCMAKE_BUILD_TYPE=Release -DARES_ENABLE_LIBRASHADER=OFF -DARES_CORES=n64` then `ninja -j2 desktop-ui`
  (apt deps: xvfb libgtk-3-dev libsdl2-dev libgl1-mesa-dev libvulkan-dev mesa-vulkan-drivers libasound2-dev libpulse-dev
  libudev-dev libopenal-dev libxrandr-dev libxv-dev libgtksourceview-3.0-dev libao-dev imagemagick). Binary:
  `/home/user/ares-build/rundir/bin/ares`. Needs `Xvfb :99`, `--setting Audio/Driver=None` (else a PulseAudio dialog blocks).
- Python venv `/home/user/venv` (system numpy is broken): `pip install mlx mlx-cpu mlx-lm transformers huggingface_hub numpy`.
- Runner: `benchmarks/n64/tools/run_ares.sh <rom.z64> <name> [timeout_s]` patches ROM header ID bytes 0x3b-0x3d to `NZL`
  (so Ares maps 32 KB SRAM), runs Ares, waits for `SMOL_RUN_DONE|SMOL_ERROR` in the `.ram` save file, prints the log
  (`strings` of the save file). Falcon decoder logs the same `T64BENCH,SMOL_*` lines.
- Make dir names must not contain `-` (link error with BUILD_DIR=...e-1). `make BUILD_DIR=/home/user/data/build_x ...`.
- Data (rebuildable): HF snapshot `/home/user/data/falcon-h1-tiny-90m-instruct`; MLX g64 checkpoint
  `/home/user/data/falcon-h1-tiny-90m-g64` (`mlx_lm convert --hf-path ... -q --q-bits 4 --q-group-size 64 --dtype bfloat16`);
  pack `/home/user/data/falcon/falcon-h1-tiny-90m-g64.t64f` (sha256 4f52583b2d99187e1b6d5e0f7645a469d99e1230efd41927f0afbef256f00237
  from `export_falcon_h1_g64.py --model-dir ... --hf-dir ... --output ...`); MLX reference
  `/home/user/data/falcon/mlx-greedy-reference.json`. SmolLM2 pack/checkpoint under `eval_outputs/open_checkpoints/` (gitignored).
  The cloud MLX quantization is NOT bit-identical to the Mac's pinned SmolLM2 checkpoint (CPU vs Metal rounding).
- Native build (no N64 toolchain needed):
  `cc -O2 -DT64_NATIVE_FALCON -DT64_SMOL_PROMPT=<0..3> -DT64_SMOL_MAX_NEW=24 -I. falcon_decoder.c host_smol/main_falcon.c -lm`
  from `benchmarks/n64`, run with `T64_PACK=<pack>`.
- Mac (Desktop Commander, deviceId 3ba7417a-46df-423e-b34d-8bf3a5f308ca) holds the user's original tree; it is not needed now.
  A leftover Ares process (PID 57906) from an earlier Mac run may exist; leave it unless the user asks.

## Key measurements (Ares guest time; SmolLM2, default PI timing)
Baseline 33.4 s/token -> vectorized RSP 19.2 -> + prefetch overlap 14.6 s (PI-bound, 75.6 MB/token ~5.2 MB/s).
PI timing experiment (unvalidated on hardware): PWD=8 -> 8.7 s, PWD=3 -> 5.9 s. RSP GEMV 16.5 -> 1.6 s/token; epilogue 2.7 -> 1.7 s;
prefill ~109 s for 34 tokens (RSP re-reads each slab per position; batching positions per DMA is the next prefill win).
Candidates (derived): Falcon-H1-Tiny-90M ~50 MB/token (~9.7 s), LFM2.5-230M ~130 MB, Qwen3.5-0.8B ~450 MB (254M-param head).
