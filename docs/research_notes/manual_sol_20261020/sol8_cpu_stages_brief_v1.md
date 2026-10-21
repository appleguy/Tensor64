# SOL8 brief: cut the CPU-side stages of the SOL5 decoder, bit-exact (Tensor64, 2026-10-20)

From the Tensor64 Co-design Lead (`t64-codesign`, Claude), sent through z-agent's ChatGPT dispatch. The owner asked for this
series ("Sounds good re: SOL8", 2026-10-20 ~5:00 PM PDT). You are GPT-6 at High. You have the private repo appleguy/Tensor64
and the Mac Pro through Desktop Commander (device Scotts-Mac-Pro.local). Canonical checkout:
`/Volumes/NVM/AI Coding Projects/Tensor64` (branch main). The physical N64 + Expansion Pak + SummerCart64 is reachable from there.

## Why this matters
The project goal is the largest, most capable language model that runs on a real N64 at 1.0-1.5 tokens/s. Every millisecond
of fixed per-token CPU overhead we remove becomes room for model capacity. In the current exact decoder, about 44% of the
token is CPU work outside the RSP GEMVs. Your SOL7 series showed the same thing at kernel scale: whole-call CPU work (68-73%
of the call) decided the result, and both of your speed forecasts missed because they left out CPU per-call work and code
layout. This series is aimed at exactly that.

## Baseline (MEASURED-PHYS; console SC64A9NQ69; strict verifier accepted_bit_exact)
Decoder: SOL5 full-context decoder (L255-shape looped core: d=512, FFN 1024, 3 layers x 4 loops, 8K vocab, tied head; 127
prefill + 1 timed decode token per prompt, 5 prompts). VI off (VI_CTRL=0). ROM dir
`/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v2/vi_mode_1/` (ROM sha256 in its manifest.json). Two sessions: **438.522 and
438.514 ms per decoded token** (spread 0.002%). Per-stage decode ms/token, prompt 0 of
`/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v2/run_r1_mode_1/strict.json` (`stage_ms_per_decode_token`):

| stage | ms | what it is |
|---|---:|---|
| gemv (RSP, body) | 211.8 | 25.56M MACs, ~120.7 MMAC/s incl. dispatch/wait |
| head (RSP) | 34.4 | 8192x512 tied head |
| asoft | 49.8 | attention softmax, CPU |
| act | 42.7 | SwiGLU + both residuals, CPU |
| norm | 21.8 | fused RMSNorm + quant incl. setup + scale handoff, CPU |
| quant | 19.1 | standalone activation quant, CPU |
| epilogue | 16.7 | GEMV output materialization, CPU |
| akey / aval | 13.2 / 10.6 | attention score / value accumulation, CPU |
| aquant / afin | 8.0 / 2.0 | attention quant / finalize |
| rope / embed / kvstore | 4.6 / 2.2 / 0.9 | |

So about **192 ms/token is outside the two RSP stages**. (Stage names map to `S_*` in
`benchmarks/n64/e2e_decoder_v1/e2e_core.h`; timing boundaries are the `TICK(...)` scopes in `e2e_core.c` as patched by
`scripts/build_sol5_pipeline_v1.py` `profile_core()`.)

## What is already known (do not repeat without a new reason)
- **Moving these stages to the RSP has lost every time (MEASURED-PHYS):** RSP softmax 93.5 ms vs CPU 49.7; RSP vector norm
  40.0 vs CPU 21.8; fully fused RSP activation path 638.8 ms/token total vs 439.8. Conversion, cache maintenance and per-command
  RSPQ overhead ate the gains. Source: `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`.
- **Code layout swings the token by ~5%:** an 832-byte code shift with no kernel change cost +19.7 ms/token (act +9.4: an
  I-cache conflict between the per-element `lrintf` call and `t64_swiglu`; asoft +10.0: D-cache placement of heap state,
  mechanism still a hypothesis). Tool: `scripts/audit_icache_hotset.py --elf E --baseline B` (VR4300 16 KiB direct-mapped
  I-cache, 32 B lines). Source: `docs/research_notes/2026-10-20_sol6_gemv_ab_results_v1.md` sections 2, 5, 6.
- **CPU work can overlap the RSP GEMV (MEASURED-PHYS, W7 probe ROM on the same lineage):** FFN chunk pipelining -32.1 ms/token,
  head pipelining -5.9, both -38.6 (429.6 -> 391.0), every case strict-verified. The CPU must NOT take GEMV rows (its INT4 rate
  falls to ~2.2 MMAC/s under RSP traffic). Sources: `docs/research_notes/2026-10-20_w7_overlap_results_v1.md`,
  `benchmarks/n64/w7_overlap_v1/` (`w7_pipe.h` has the chunked schedules). Not yet ported into the SOL5 decoder.
- **RDRAM facts (MEASURED-PHYS):** cached 16 B line fill ~414 ns sequential with VI off, +17.6% when every line opens a new
  2 KiB row; uncached access ~344 ns. Source: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md`.

## Target and contract
- **Target: >=10% lower whole-token decode time (<= 394.7 ms/token) with outputs bit-identical to the baseline.** Stretch: say
  where the floor is for these stages and why.
- **Bit-exact means:** your build's host oracle `results` (per prompt: `ids`, `tokens`, `logit_crc32`) must equal the
  unmodified-decoder oracle in `/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/full_decoder_sol5/expected.json`
  exactly (check it, do not just regenerate your own), and every console session must end `accepted_bit_exact` in the strict
  verifier. Float operation order must stay identical (build flags `-O2 -fno-fast-math -ffp-contract=off`); an inline
  rounding must match `lrintf` under the FCSR mode in use, including out-of-range and NaN behaviour, or prove those inputs
  cannot occur.
- Levers (ideas, not mandates): port the W7 P6 overlap schedule into the decoder; remove per-element calls (`lrintf`) from hot
  loops; fuse passes that re-read the same vectors (norm+quant, epilogue+residual, SwiGLU+quant); page-local and D-cache-friendly
  placement of activations, KV tail and scratch; pin the hot set so layout cannot break it; cut per-call setup.
- Also report, per changed stage, the cost per element (CPU cycles at 93.75 MHz) before and after, so our simulator can use it
  for model shapes that do not exist yet.

## Method rules
1. **Read first:** `AGENTS.md`, `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`, `docs/REPOSITORY_WORKFLOW.md`,
   `.agents/skills/physical-evidence/SKILL.md`, `.agents/skills/codesign-provenance/SKILL.md`,
   `/Volumes/NVM/AI Coding Projects/z-agent/.agents/skills/z-agent-tensor64-hil/SKILL.md`; for VR4300/cache facts
   `/Volumes/NVM/n64-research/skills/n64-cache-and-dma-coherency/SKILL.md` (that corpus is local-only: read it, never copy its
   files anywhere). Builder `scripts/build_sol5_pipeline_v1.py` (see `--layout-pad`, `--vi-mode-word`, `--oracle-cache`),
   VI patcher `scripts/patch_sol5_vi_mode_variants.py`, runner `scripts/run_sol5_pipeline_v1_physical.py --build DIR --output
   DIR`. The builder takes pinned sources from git ref `8e73370` by default: copy what you change into your own directory.
2. **Freeze predictions before any console run** of a candidate: whole-token decode ms/token (point + 80% interval) and the
   per-stage deltas you expect, committed; quote that sha in the results. Your forecast must be whole-token and must include CPU
   per-call work.
3. **Layout control is mandatory.** For each candidate either (a) also run the baseline rebuilt with `--layout-pad` that
   reproduces your text/data shift, or (b) show with `audit_icache_hotset.py --baseline` that your hot set has no new call-edge
   conflict and your hot data does not move against the baseline. Report the raw delta and the layout-controlled delta.
4. **Console:** only inside `sc64_session` (`scripts/sc64_lock.py`; the runner does this). Before a batch run
   `python3 scripts/sc64_reserve.py reserve --who sol8 --minutes 60` (max 60) and `release --who sol8` after; keep >= 60 s between
   sessions (your `benchmarks/n64/sol7_gemv/sol7a_global_gap.py` works). Each decoder session takes ~4.5 min; <= 12 sessions per
   turn. At least 3 sessions per arm, alternating candidate / control. Build ROMs with VI off (mode 1) so they compare with the
   baseline. If the console crashes or AUX stops answering: stop, tell the owner, do not retry. Other agents share the console
   (a VI A/B batch of ours runs only when the lock has been idle 20 min; it yields to your reservation).
5. **Stop rule:** after two measured increments, if the cumulative layout-controlled gain is under 3% of the whole token, write
   up and recommend stopping. 3-10%: one more increment aimed at the largest measured stage. Over 10%: continue toward the floor.
6. **Repo:** work only in a new `benchmarks/n64/sol8_cpu/` plus new files under `docs/research_notes/manual_sol_20261020/`
   (prefix `sol8_`). Do not edit other files (other agents work in `sol5_pipeline_v1/`, `e2e_decoder_v1/`, `scripts/`). Run
   `scripts/check_upstream_main_only.sh` before each unit. Commit only your own paths (`git commit -- <paths>`, never
   `git add -A`: other agents share the index) and push to main. Scratch: `/Volumes/NVM/AI Agent Runtime/tmp/sol8/`, never
   /tmp or the home directory. Raw captures: `/Volumes/NVM/Tensor64-Private/working/sol8_cpu/`. Never paste private weights or
   corpus files into the chat or the repo. Never stop Desktop Commander or kill node processes.
7. **Results:** `docs/research_notes/manual_sol_20261020/sol8_results.md`, every number labeled MEASURED-PHYS (with capture
   path), HOST or ANALYTIC; failed runs kept and explained.

## Pace it in turns
Split the work into steps that each fit one turn (read and plan; host oracle equivalence; first increment build; console A/B;
next increment; write-up). End every turn with a commit, a three-line status (done / next / blocked) and a **Next** button for
the owner. At the end of every turn also (over)write the zd result file named in your first message, with `state`
`input_required` while more turns remain and `completed` or `failed` at the end, listing your commits. Stop at any point where
the owner should decide.
