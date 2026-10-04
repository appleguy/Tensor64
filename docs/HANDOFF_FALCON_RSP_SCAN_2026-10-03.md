# Handoff: Falcon-H1-Tiny-90M on N64 — "where it goes next" (2026-10-03)

> Historical prompt. Its cloud branch, stop-hook, and separate-checkout rules are obsolete. Current policy: one checkout at /Volumes/NVM/AI Coding Projects/Tensor64, main only; see docs/REPOSITORY_WORKFLOW.md.


Repo: GitHub `appleguy/Tensor64` (the handoff docs spell it `tensor64`; same repo). Cloud work branch:
`claude/exciting-goodall-pnep0d` (tracks/was reset onto `smol-e2e-decoder`; do not merge to main, no PRs unless
the user asks). The user's canonical checkout is on their Mac Pro, `Scotts-Mac-Pro.local`, workspace
`/Volumes/NVM/AI Coding Projects/Tensor64` (Desktop Commander deviceId `3ba7417a-46df-423e-b34d-8bf3a5f308ca`),
`main` at `b6df320` with an uncommitted tree: never reset/clean/overwrite it; the cloud branch is the integration
point, and nothing needs the Mac now. Read first, in order: `docs/HANDOFF_FALCON_H1_2026-10-02.md` (safeguards,
environment), `docs/CLOUD_HANDOFF_2026-10-02.md` ("Goal update"), `docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md`
(sections 7-8 = optimization plan and measurements; keep updating, keep terse).

## Safeguards (still apply)
No training/distillation. Keep Ares guest ticks (46.875 MHz COP0 count), host wall time and real-console numbers
separate; Ares is ~0.65x real time on the VM and its PI model may not match hardware/EverDrive. No per-layer
accuracy tracing or MLX-vs-N64 diagnosis unless the user asks: only basic sanity (finite, valid ids, coherent
text; for numerics changes, compare the greedy text of the same prompt before/after at output level only).
Behavior-changing items need the user's approval first (see "Parked"). Terse updates. Commit + push to the work
branch after each milestone (a stop hook enforces it); never push elsewhere.

## Environment (cloud VM is ephemeral; it has rebooted twice while idle between turns)
Disk survived both reboots (processes did not): a reboot kills background jobs (use `setsid nohup`), and a fresh
container loses everything outside git. `toolchain-cache/restore.sh` restores in seconds: stripped libdragon
toolchain -> `/opt/n64`, Ares rundir -> `/home/user/ares-build/rundir`, Falcon pack ->
`/home/user/data/falcon/falcon-h1-tiny-90m-g64.t64f` (sha256 `4f52583b...f00237`). Need apt: xvfb + Ares runtime libs
(see handoff 10-02), and `zstd`. A heartbeat logger (`/home/user/hb.sh` -> `hb.log`, boot id + uptime) records resets.
Build (N64): `export N64_INST=/opt/n64 PATH=/opt/n64/bin:$PATH; cd benchmarks/n64; make BUILD_DIR=/home/user/data/build_x
MODEL_FALCON_DECODER=1 FALCON_PIN_SLABS=5 MODEL_WEIGHTS_FILE=<pack> SMOL_MAX_NEW=2 SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=1`
(no `-` in BUILD_DIR; extra defines via `FALCON_EXTRA=-D...`; ring off with `-DT64_FALCON_RING=0`). Run:
`tools/run_ares.sh <rom.z64> <name> [timeout]` (~35 s for the 2-token fast mode; do NOT run two at once with the
old script; it now kills only its own ROM's Ares; never `pkill -f` a pattern in your own command line).
Native C harness (no toolchain, coherent-text check): from `benchmarks/n64`,
`cc -O2 -DT64_NATIVE_FALCON -DT64_SMOL_PROMPT=1 -DT64_SMOL_MAX_NEW=24 -I. falcon_decoder.c host_smol/main_falcon.c -lm`
then `T64_PACK=<pack> ./a.out` (venv at `/home/user/venv` with mlx-lm is only needed to regenerate the pack).

## State (all pushed)
Falcon decode in Ares, 1-token prompt, default PI timing, guest s/token: baseline 10.14 -> +pin 5 head slabs 9.87
-> +PI-interrupt ring streamer 9.51 (49.8 MB/token at 5.23 MB/s; raw PI measured 5.19 MB/s at any DMA size).
int8 KV cache in (per position per kv head scale). Output tokens unchanged by each step. RDRAM: 7.98 MB of 8 MiB
used (0.4 MB spare). Baseline unpinned 14-token-prompt run (killed at token 91 by a VM reboot): prefill 2.11e9
ticks = 45.0 s (3.2 s/token; RSP 12.4, epilogue 13.6, attn+Mamba 14.9, quant/norm 2.2, DMA wait 1.4);
decode 10.3 s (early) -> 11.0 s at ctx ~100 (attention/KV grows ~0.1 s per 10 tokens). A clean 100-token run of the
current build (pin 5 + ring, `SMOL_MAX_NEW=100 SMOL_PROMPT_TRUNC=64`, ~30 min wall, `setsid`) is still owed; record it in
`benchmarks/n64/results/` and the notes.

Decode is PI-bound at the byte floor; compute (~3.5 s/token) is hidden under PI. Compute dominates prefill and would
dominate decode if bytes/token drop. That is why "where it goes next" targets compute.

## Task: cut CPU/RSP compute (prefill now; decode after bytes shrink)
Per-position cost split (decode step, ctx~2): DMA-wait 6.6 s (PI), RSP 1.07, epilogue 1.16, attn+Mamba+rope+KV 0.96
(profile counter `attn`, includes `sd_mamba_step`), quant 0.07, norm/act 0.08.
1. **RSP fixed-point Mamba2 scan (biggest, riskiest).** `sd_mamba_step` (falcon_decoder.c) does ~1.2 M state updates
   per token (24 layers x 24 heads x 32 p x 64 n) at ~75 cycles each on the VR4300 (slow FP; state is bf16 in RDRAM,
   2.36 MB). Per row: `sv[n] = st[n]*dA + dtx*B[n]`, `y = sum_n sv[n]*C[n]`. Plan: int16 state in rows-of-64 (8 vregs),
   per-row scale tracked on the CPU by a recurrence bound `m' = dA*m + |dtx|*max|B|` (conservative, no per-step
   max reduction), VMULF (st * r, r = dA*m/m' Q15) + VMACF (B_q15 * c, c = dtx/m'), clamp-store, then 8 VMACF with C
   and a horizontal lane sum (vaddc/shuffle .q/.h/.e) for y; CPU applies m'/32767, D*x skip and silu(z) gate. Estimate
   ~30 RSP instr/row => ~0.4 ms/layer vs ~40 ms/layer now. Steps: (a) write a C reference of exactly this fixed-point
   math in `falcon_decoder.c` behind a flag, run the native harness, require greedy text to stay coherent/close
   (output level only; if it degrades, try int16 state with per-row scale re-derived by max once per N steps, or keep
   bf16 state and move only the C-dot to the RSP); (b) port to an RSP overlay (see `rsp/rsp_gemv_i4v.S` for the
   rspq overlay/DMA pattern; DMEM is 4 KB so tile ~8 rows at a time, double-buffer state DMA in/out); (c) bit-exact
   check RSP vs C reference in a small Ares test; (d) measure `attn_ticks` and prefill ticks.
2. **Epilogue batching across positions (prefill).** `sd_gemv_slab` re-reads group metadata and re-derives scale/bias
   floats for each position; do one metadata pass for 2-4 positions (dots buffer per position ~54 KB, RDRAM tight).
3. **Multi-activation RSP GEMV (prefill).** Unpack each weight word once and run it against several activation
   vectors (single 48-bit accumulator => separate MAC passes; unpacked rows staged in DMEM). RSP share is only ~1.07 s
   of ~3.5 s per position, so this is the smallest of the three. VMUDL clobbers the whole accumulator, so unpack
   precedes each uninterrupted VMADH chain (see header comment in `rsp_gemv_i4v.S`).
4. **Frees RDRAM** (to pin more head slabs, 0.2 s/token per MB): chunk prefill into 4-position batches (buffers are
   sized for max_prompt=19, ~0.5 MB).
Measure after each change (fast 2-token mode for decode; a 14-token prompt, `SMOL_PROMPT=1` without TRUNC, for
prefill). Keep old paths behind macros for A/B (`FALCON_EXTRA`).

## Parked (needs explicit user approval; behavior-changing). Keep documenting, do not implement
Vocab-head reduction/shortlist (head = 18% of bytes, tied with embeddings); g128 groups (-5%); 3-bit tensors
(out_proj code entropy 3.40 bits is the best candidate); 8-bit group scale/bias (metadata = 11% of bytes);
contextual FFN group skipping (gate first, read only high-energy up/down groups; ROM is random access); PI timing
(below); lossless entropy coding was evaluated and rejected (3.65 bits/code vs 4, needs variable-length decode).
Speculative decoding with exact verification was analyzed: needs a ~2.6 MB Mamba-state snapshot for rollback, which
does not fit the RDRAM left after pinning.

## What "PI timing" means
The PI (Peripheral Interface) is the DMA bus to the cartridge. Its ROM-domain timing registers (domain 1:
`PI_BSD_DOM1_LAT/PWD/PGS/RLS` at 0xA4600014/18/1C/20) set the cycle counts per 16-bit read; libdragon/IPL3 copy
conservative values from the ROM header, giving ~5.2 MB/s. Lowering PWD/RLS (code knobs `SMOL_PI_PWD/RLS`, wired as
`-DT64_SMOL_PI_PWD/RLS` in the Makefile) makes the emulated bus faster (SmolLM2: PWD=8 -> 8.7 s, PWD=3 -> 5.9 s/token)
but real flashcarts/cartridges may not meet those timings, so it is unvalidated on hardware (EverDrive X7 / SC64 have
their own limits) and is an emulator-only experiment until the user validates on their console.
