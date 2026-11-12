Done: Turn 2 independently ran the **linked opt-in 256-position RSP ValueDot** headlessly under pinned Ares, with emulated SP DMA and all real SFT-A T75 head inputs: **128/128 token replays, 20,480/20,480 head intermediates, 1,310,720/1,310,720 int32 channel outputs, 128/128 final full-logit CRCs**. Hardware ABBA parity gate is now **OPEN for the authorized console/Sabi seat**, but no physical timing or utilization has been measured. Softmax/fused-head remain blocked by negative speculative timing, unverified overlay parity, and numeric-contract uncertainty.

## Changed and provenance

- Opt-in `--g3-rsp-vector-vsum` in **lever3-local** `build_optin.py`, never production builder or canonical source. Fail-closed source-anchor transforms in `stage_vsum.py` apply to staged `rsp_attention_kv_sched.S` and `attention_pipeline.h` only, with manifest hash in `rom-on/vsum-staging.json`. Opt-in flags `--g3-rsp-softmax` and `--g3-rsp-fused-head` are recognized but **rejected**. No-change wrapper runs original builder; default-off ROM has been byte-compared against the direct build at identical output root and revision.
- Original per head: **two** 128-position ValueDot RSP commands; CPU invalidates two 256-B raw buffers, unpacks both 64-element signed 32-bit vectors, checks/sums in int64. Opt-in: **one** 256-position ValueDot command, existing 16 ordered 1,024-B SP input bank chunks and identical per-feature signed byte × nonnegative Q15 contributions, **one** output DMA; CPU invalidates/unpacks **one** result. The RSP holds all 256 Q15 wcodes in a widened 512-B KA scratch. KA [0,512), KW0 [512,1536), KW1 [1536,2560), KO [2560,3072), saved 3072 B; with overlay metadata the linker reports 3632 B data. The exact signed total is bounded by 256×128×32767=**1,073,709,056**, less than INT32_MAX. RSP's 32-bit accumulation is therefore lossless for this contract. The K producer, FP32 softmax/`e_expf`/`lrintf`, sampling and model weights are unchanged.
- ValueDot count per token: **320 → 160** (20 layer visits × 8 heads), KeyDot stays **320**, total K+V **640 → 480**; no changed PI model-bank bytes; two 256-B output DMAs become one 256-B output DMA per head. CPU second buffer invalidation, second unpack, checked add disappear; final V wait and all eight K waits per layer visit remain. This is **not** full K→softmax→V fusion.
- Explicit code commit: `86d4f996` (initial stager, C oracle and 4 unittest checks); final commit below adds the wrapper root guard, Tick, runbook, quality audit, ABBA gate and this report. All tracked writes are only under `codesign/binding_chain_750/lever3/`. No console/SC64, flash, trained SD bank writes, WRX80 or model servers touched.

## Exact verification and numeric results

| Item | Outcome | Boundary |
| --- | --- | --- |
| Native C two-half versus full-context sum | **128/128** synthetic full-head cases including all-zero, max-negative and randomized, 64 dimensions; fingerprint `2b365288` | **C vs C**, not RSP |
| Source ABI/anchor/softmax tests | **4/4** pass, fail closed on drift, FP32 softmax region byte-identical | Source-level only |
| Guarded trained SFT-A **host CPU reference** replay | **128/128 full token/logit lines exact** on both arms versus unchanged `expected-t75.txt`; on/off host output identical | CPU reference does **not** execute changed guest RSP |
| ROM builder | Both guarded physical-format G5L2 builds pass, **66,715,648 B** each | Not physical execution |
| Default-off ROM identity | Direct builder vs wrapper without flag at same root: `cmp` pass; SHA `9e17ef60fc56fe6ed68ca59971ca4611522d61c835d5faf1828f3fb6a09081d5` | Byte identity proven |
| Opt-in ROM | SHA `45a6fffc94e526fb1ad3fa78ba125b73a2450aeaf29c72ed183cdc0cd2d524c5` | Headless *linked ValueDot* RSP-vs-C **20,480/20,480 heads exact** (emulated SP DMA), physical untested |
| RSP `.elf` text/data | off **2,336/3,376 B**, on **2,336/3,632 B** | IMEM4,096 and DMEM4,096 limits pass; on data headroom **464 B** |
| Physical reference from prior paired console captures | **783.774520 ms/token**; target 750, remaining **33.774520 ms** | No new physical measurements |
| Stage-acc (128-token instrumented) | Total **806.341083**, RSP outstanding **498.240497**, CPU-only **308.100586** ms/token; V unpack/sum **7.402350 CPU-only** | Instrumented ~22.6 ms slower than physical; outstanding ≠ RSP busy |
| Tick conditional VSum | **780.960405 → 780.170453 ms/token**, delta **−0.789952 ms/token**; physical-anchored *scenario* **782.984568 ms/token** | **NOT** measured/certified; 61,824 service events diagnostic-zeroed, RSP/SP DMA service incompletely priced |
| CPU removed in stage-price model | **5.266347 ms/token** removed if exposed, but modeled critical-path saving **0.789952 ms/token** | Cannot count nominal CPU savings as wall time |

From `TICK.json`, *diagnostic model occupancy only*: CPU 4.724%→4.054%, RSP 45.229%→45.274%, PI 90.683%→90.775%; SP-DMA displays 0% **because it is UNPRICED, not idle**. The separate lever4 synthetic RSP-dominant scenario assumes ~74.53% RSP utilization; **neither** is a physical exclusive utilization measurement. Baseline's ~716–717 ms PI busy window is occupancy, not a subtractable serial floor. No pairwise hardware speedup or confident ±ms interval exists yet. Without observed exposed dispatch and SP-DMA service, the **sign** of actual change is uncertain.

## Ordered ladder and stopping decision

| Rank by prospective *exposed* CPU savings | Measured CPU-only from stage-acc, ms/token | Numeric/ABI obstacle and decision |
| --- | ---: | --- |
| 1. Expert FFN backend | **52.712** | `g3_ffn_expert_cached`: validates cached qscale/act/group sums, invalidates two 640-row RSP GEMV outputs, unpacks signed int32, FP32 dequantizes each by `q.scale/64`, then FP32 `t64_swiglu` into shared `ff`. **Can** move unpack plus a fixed-point SiLU×up to an RSP standalone overlay after defining fixed gain/rounding and a matched forward training path; **cannot** preserve current exact FP32 without software float on RSP. Best candidate for the 33.8-ms gap **if** CPU-only time is truly exposed and new RSP work fits idle windows. Not implemented. |
| 2. RMS norm + activation quant | **35.388 + 39.934** | `sqrtf`, gamma FP32, dynamic absmax and rounded signed Q13 activations. A fixed-point RSP norm-and-quant fusion requires 512-element vector and gamma streaming, reduction and division/rsqrt, new quality gate; **not byte-exact**. IMEM/DMEM/PI and serial wait unpriced; not implemented. |
| 3. Other activation quant `AQUANT` plus `quant_expert_in` | **13.792 + 11.980** | Same dynamic scale/reduction and groups; prospective single RSP quant preamble only if it avoids a new SP/CPU sync. Not implemented. |
| 4. ROPE and ACT | **9.068 + 8.939** | ROPE sin/cos FP32 and activation Swiglu exp; fixed-point phases would change logits. No exact guest numeric contract. Not implemented. |
| 5. **V half unpack/sum** | **7.402** | Existing RSP already performs integer vector sums; **implemented** exact 256-token RSP continuation with zero new MACs, 256 B more DMEM and fewer CPU waits/outputs, but only −0.790 ms modeled critical path. |
| 6. FP32 attention softmax/wcodes | **138.371 elapsed, 0 CPU-only** | Already fully overlapped with outstanding RSP in stage-acc. Migrating CPU arithmetic to RSP may **increase** serial span. **Stop here** until path gain is proven. |
| 7. Fully fused K→softmax→V head | Removes K→CPU→V handoffs in principle, not 160 proven waits | Depends on positive softmax price and RSP-vs-C exactness. **No-go** in current prototype. |

A separate existing research implementation at `codesign/rsp_resident_attention_750/` (read-only) supplies fixed-point C oracle `g3_fixed_attention.h`, RSP source prototypes and a held-out quality trace. Its **standalone** softmax/fused RSP overlay compiles at **3,440 B IMEM text / 3,962 B DMEM data**, but lacks actual RSP-vs-C 128/128 parity. It is not composable with VSum by simple concatenation: VSum's 3,632-B DMEM leaves **464 B**, below the 514-B 257×uint16 exp LUT alone. The separate Tick sensitivity has **75.0528 ms/token lower bound for new RSP softmax body**, nominal **805.305 ms/token** for standalone and **804.411 ms/token** for fused head, above 783.775 physical. Despite a speculative optimistic fused bound 751.242 ms, neither an immediate improvement nor 750 ms is supported. Thus **do not ship rung (b)/(c) ROMs**.

## Model-quality audit for a possible future fixed-point softmax

The existing fixed-contract held-out sample (`QUALITY_SUMMARY.json`, source `codesign/rsp_resident_attention_750/heldout-quality.json`) is only **4 windows, 118 labels**: FP32 cross-entropy **2.47007079**, fixed **2.47065735** (Δ**+0.00058656**); perplexity **11.82328→11.83022**; per-head max attention probability deviation **0.02249–0.03390**, global max **0.03389809**, global mean **0.00017303** (2,672,000 weights). Crucial correction: a direct comparison of *previously generated autoregressive T75 trajectories* yields **7/128 equal chosen-token positions**, **0/128 identical full-logit CRC lines**, not 128/128 token identity. Divergent autoregressive histories invalidate a naive per-step greedy comparison: **teacher-forced greedy agreement remains unmeasured**. Small held-out CE does not certify production model quality, and RSP implementation is not C-replay proven. **No fine-tune is needed for the exact VSum.** For any promoted *lossy* fixed softmax, first run a substantially larger held-out CE/PPL, same-context teacher-forced top-1 (greedy) agreement, per-head weight error, and only then decide whether a short targeted fine-tune is needed. A fine-tune that changes numerics should reproduce the new integer **forward pass** during training, with a straight-through gradient if necessary.

Exact operation to emulate for that potential PyTorch training forward (see `g3_fixed_attention.h` for the canonical C order): per token/head, retain raw integer `dot[t]`. Compute `gain_q15[t]=round_half_away(float64(qscale)*float64(kscale[t])*2**27)` in [0,32767], `dhi[t]=(dot[t]+1024)>>11` signed arithmetic, `score_q8[t]=16*((dhi[t]*gain_q15[t]*2+32768)>>16)`; `delta_q8[t]=max(score_q8)-score_q8[t]`. Define the 257-entry Q15 LUT as `round_half_away(32767*exp(-i/16))`; for `delta<4096`, `exp_q15=((lut[delta>>4]*(16-(delta&15))+lut[(delta>>4)+1]*(delta&15)+8)>>4)`, else 0. `vs_q16[t]=round_half_away(float64(vscale[t])*65536)` with bounds [1,65535]; `p[t]=exp_q15[t]*vs_q16[t]`, `sumexp=sum(exp_q15)`, `maxp=max(p)`. Find smallest nonnegative shift `s` such that `(maxp+(s?1<<(s-1):0))>>s <=32767` (the reference uses an iterative downshift, then one final overflow test). `wcode[t]=min(32767,(p[t]+(s?1<<(s-1):0))>>s)` for active positions, padded positions zero; `outscale=float32((2**s)/(65536.0*sumexp))`. Perform integer V accumulation with signed V8 and `wcode`, then scale by `outscale`. Preserve the C contract's loop boundaries, nonnegative gain validation and half-away rounding, and use `torch.int64` intermediates to avoid overflow. Run the C forward as an independent parity target, not an automatic proof of the RSP overlay.

## Turn 2: real T75 headless Ares proof and throughput evidence

`run_ares_vsum.py` stages an isolated host replay under `lever3/shadow/` with a CPU C **checked two-half signed-int32 V oracle**. It extracts the exact `.text`/DMEM from the already-pinned `rom-on` overlay ELF (ValueDot_Run offset `0x6dc`), runs it through the pinned native Ares IPU/VU interpreter, and models only SP-DMA transport of the real 16,384-B V bank, 512-B wcodes and 256-B output. The interpreter executes the **actual linked production ValueDot instructions**, not a hand-written reimplementation of the MACs. It returns the production mid/high output format, independently reconstructs all 64 int32 channels, checks CPU two-half and full sums, and runs the original trained-bank autoregressive T75 sampler unmodified.

**PASS `ARES_EXACT.json`**: opt-in ROM SHA `45a6fffc94e526fb1ad3fa78ba125b73a2450aeaf29c72ed183cdc0cd2d524c5`; **128/128 T75, 20,480 heads, 1,310,720 individual int32 channel comparisons, 128/128 final CRC lines**, 183,029,760 executed Ares RSP instructions, 368,640 emulated SP-DMA transfers, output FNV `bc6f058f`; independent Ares randomized/edge tests and prior source/C tests together **5/5 pass**. The source, linked ELF sections, pinned Ares bridge build and SHA bindings live in `ARES_EXACT.json`, `ares-build-receipt.json` and `ROM_LOCK.json`. Plan-only `run_abba_physical.py` passed. **ABBA gate OPEN**, hardware not touched. Ares emulates the RSP kernel and DMA transport, **not** the complete N64 ROM, SC64, PI arbitration, physical SP DMA timing, cache coherency or physical memory guards. These are ABBA acceptance checks, not Ares-validated claims.

## Turn 2: Tick-only critical-path prices before any new kernels

`tick_offload.py` replays the full expanded G3 graph and assigns the **measured stage-acc CPU-only durations** to 20 visits of expert FFN (`eg/eu.unpack` and `swiglu_expert` as three equal-price events per visit) or 40 `norm_q/norm_ffn` nodes, **one rung at a time**. It moves just those events from CPU onto the RSP resource, retaining all other graph dependencies, and sweeps *hypothetical* RSP service time as a multiple of the CPU stage duration. Graph calibration uses `b-7bk-stage-acc2-run1/stage_acc.json` (806 ms instrumented), with **61,984 unknown service events diagnostic-zeroed**, so these are sensitivity deltas, not certified physical performance predictions. The 514 Ares cycles per 2,048 GEMV MAC measured for RSP INT4 do **not** price `sqrtf`, quant reductions or `expf` in an as-yet unwritten RSP kernel. There is **no measured RSP speed for either requested rung**; claiming a single real-world saving would be unjustified.

| Proposed CPU work moved to RSP | Observed CPU-only time | Tick wall saving if RSP work takes **0×** CPU time (impossible upper bound) | At **0.5×** CPU time (optimistic 2× throughput) | At **1×** CPU time | At **1.5×** CPU time (same-op clock-ratio proxy) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expert FFN backend | **52.712 ms** | **+7.907 ms** | **+3.953 ms** | **0.000 ms** | **−3.953 ms** |
| RMS norm + activation quant | **75.322 ms** | **+11.298 ms** | **+5.649 ms** | **0.000 ms** | **−5.649 ms** |

*Plus is time saved; negative means regression.* The 1.5× duration is **only** the 93.75-MHz CPU versus 62.5-MHz RSP clock ratio assuming identical serial cycle counts, **not** a measured runtime conversion. RSP vectorization could change instruction count in either direction, and new SP DMAs and kernel prologue/fences are unpriced. The best-case **zero-cost** upper bound for either single offload is below the **33.775-ms** target gap. The apparent ~15% critical-path exposure parallels VSum's 0.790/5.266 factor, but is a modeled resource/scheduling effect, **not** a universal physical CPU-overlap ratio. No new norm, quant or expert FFN kernel was built.

## Turn 2: how many held-out windows justify fixed-point softmax?

The encouraging `+0.00058656` delta cross-entropy is from just **4 windows / 118 supervised labels**, with no per-window paired variance, so **no finite sample size can yet be certified**. Start with at least **1,000 independent, deduplicated, stratified held-out windows** as a *variance-estimation pilot*, and report paired per-window ΔNLL weighted by eligible labels with confidence intervals clustered by document/conversation. For a **95% interval half-width of ±0.0003 CE**, the normal-approximation planning formula is `N ≥ (1.96 × paired-window_sd / 0.0003)^2`: if the per-window paired standard deviation is `0.005`, **1,068 windows**; if `0.010`, **4,269 windows**; if `0.020`, **17,074 windows**. These are illustrative conditional calculations, **not** estimated variance or a universal threshold. The current held-out file contains only **3,496 source lines** (potential windows, fewer after validity filters), so its size alone may not support confirmation of a +0.0006 shift. Expand genuinely independent holdout data rather than reusing overlapping windows or counting per-head attention weights as independent samples. In parallel measure teacher-forced same-history greedy top-1 agreement and per-head weight-error tail percentiles. Fine-tuning the new numeric forward pass is an option only if larger independent quality gates demonstrate a material regression; exact VSum needs no fine-tune.

### Turn 2 verification, without any N64/SC64 hardware

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 -m unittest -v codesign.binding_chain_750.lever3.test_ares_vsum codesign.binding_chain_750.lever3.test_vsum
python3 codesign/binding_chain_750/lever3/build_ares_vsum.py
python3 codesign/binding_chain_750/lever3/run_ares_vsum.py
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3 -m codesign.binding_chain_750.lever3.tick_offload
python3 -c 'from codesign.binding_chain_750.lever3.run_abba_physical import parity_gate; print(parity_gate()["exact"])'
python3 codesign/binding_chain_750/lever3/run_abba_physical.py --output-root "/Volumes/NVM/Tensor64-Private/working/b-7bk-lever3-plan-$(date +%Y%m%d%H%M%S)"
```

## Reproduce (Mac Pro; host-only, **no console**)

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 -m unittest -v codesign.binding_chain_750.lever3.test_vsum
python3 benchmarks/n64/g3_champ16k_runtime_v1/test_sustained_staging.py
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3 -m codesign.binding_chain_750.lever3.tick_vsum
cc -O2 -std=c11 -Wall -Wextra -Werror codesign/binding_chain_750/lever3/vsum_c_reference.c -o /Volumes/NVM/AI_Agent_Runtime/tmp/g3-vsum-c && /Volumes/NVM/AI_Agent_Runtime/tmp/g3-vsum-c
cmp codesign/binding_chain_750/lever3/host-{off,on}-t75.txt
cmp codesign/binding_chain_750/lever3/host-on-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
cmp codesign/binding_chain_750/lever3/rom-off-original.z64 codesign/binding_chain_750/lever3/rom-off/g5l2/x5v6_g5l2.z64
/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-size codesign/binding_chain_750/lever3/rom-on/g5l2/build/obj/rsp_attention_kv.elf
python3 codesign/binding_chain_750/lever3/run_abba_physical.py --output-root "/Volumes/NVM/Tensor64-Private/working/b-7bk-lever3-plan-$(date +%Y%m%d%H%M%S)"
git diff --check
```

The full **regenerating build** commands are the standard G3 builder used twice with identical trained export/checkpoint/architecture, `--ctx 256 --g3-sustained --g3-physical --g3-t75 --g3-sd-extents .../bank_extents.json --prompts .../chat_prompt.json --allow-dirty --text-pad 4096 --moe-gap 4:1786048 --output-root .../lever3/rom-{off,on}`; B invokes `python3 codesign/binding_chain_750/lever3/build_optin.py --g3-rsp-vector-vsum` and A invokes it without flag or the unmodified `scripts/build_g3_stream_decoder_v1.py`. Existing build artifacts are pinned in `ROM_LOCK.json` and must not be overwritten without archiving. The trained-bank host replay uses `T64_G3_ASSETS=<arm>/g5l2/build/obj/fsroot <arm>/g5l2/build/host_engram_replay_f704_g5r2 oracle/weights_full.bin oracle/prompts.bin engram_kv_fused.bin engram_norms.bin <bank>/sol11_bank.bin oracle/moe_experts.bin`; CPU path only.

**Single next step (turn 2):** authorized hardware/Sabi seat runs the pinned `A1 → B1 → B2 → A2` **physical ABBA** from `lever3/RUNBOOK.md`, measuring **physical** 128/128 full T75 CRCs, 255/255 guards, exclusive RSP/SP-DMA/PI occupancy, RDRAM high-water and reproducible ms/token; the headless 128/128 RSP-versus-C parity gate is now OPEN. Do **not** enable the flag by default or claim 750 ms from conditional Tick.
