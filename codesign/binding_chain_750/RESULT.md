# G3 serial binding chain and first opt-in lever (b-7bk)

## Five-line completion receipt

Changed: Opt-in `--g3-attention-fused-halves` combines each pair of 128-position RSP KeyDot/ValueDot commands into a full-256 command, preserving two exact subpasses and CPU FP32 ordering; **default remains off**.
Checks: Trained-bank host T75 **128/128 ID/full-logit CRC exact**, byte-for-byte reference match; 4/4 focused tests, sustained staging, RSP N64 compile, and I-cache alias check pass; physical variant parity **not yet measured**.
Measured: Four physical baseline/resident captures average **783.774520 / 782.906092 ms/token**; PI occupied **91.399% / 86.845%** of those windows; PI-window reduction **36.45 ms** gave only **0.868428 ms** wall benefit; physical RSP/SP-DMA busy fractions remain unavailable.
ROM: `codesign/binding_chain_750/build-physical-v2/g5l2/x5v6_g5l2.z64`; SHA-256 `1aa26f3b07a6688405dcac151b78776e3c8332300a29896dc48724363dea3ff7`, **66,715,648 B**, do not flash in this lane.
Next: Hardware seat to interleave new ROM and baseline `e79a90fa` on the same physical N64/bank, require **128/128 T75 CRCs, 255/255 guards, RDRAM fit, PI/RSP/SP-DMA counters**, and at least two A/B pairs before enabling the flag.

## Inputs, identity, limitations

- Repo `/Volumes/NVM/AI_Coding_Projects/Tensor64`; prior physical source `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/resab-{R1,B1,R2,B2}/{result.json,capture/telemetry.sav,guest_usb.log}`; order **R1 B1 R2 B2**, where R is resident-prefix `2ca41645`, B is baseline `e79a90fa`.
- All **four independent physical receipts** say passed=true, 128 tokens, 255 heap/stack guard checks; IDs and CRC pairs were compared across all 128×4 result rows and agree exactly.
- Those physical measurements are **not measurements of the new fused ROM**. Ares cannot exercise the physical SC64 SD bank under the generic runner; no SC64 console, cartridge, bank or model server was touched.
- Captures provide per-token counters and aggregated busy bins, **not a complete causally ordered per-command timeline**. The serial path below is reconstructed from source dependencies and supported by coarse physical buckets; timestamps for individual RSP/SP DMA events are not available.
- Tick: `codesign/binding_chain_750/tick-baseline/report.json` from the prescribed G3 spec: **159,983 events, 69,775 priced, 22,062 unpriced**, priced-only replay **794.083285 ms/token**, priced-domain validation against held-out **783.779 ms = 1.315% error**; `graph_complete=false`, `certified=false`. A good priced-domain match **does not certify** the full-chain schedule. In particular the 7,680 `rsp_attention_chunk`, 6,721 `sp_input_dma_activation`, and 3,908 `sp_output_dma` events cannot be presumed zero duration.

## Physical measurements and why resident PI saving did not shorten the token

The per-token means below were recomputed from all 128 `total_ticks` fields per receipt using 46,875,000 ticks/s; sampler is already included in total. Stage columns are guest counter partitions rather than exclusive CPU/RSP timings.

| Physical run | Mean total ms/token | Model-stage ms | Other ms | Engram ms | SD job ms | RDRAM high-water B | Guards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| R1, resident | 782.903416 | 155.201264 | 614.861438 | 6.120894 | 6.719819 | 8,273,224 | 255/255 |
| B1, baseline | 783.777074 | 155.660384 | 615.256820 | 6.061295 | 6.798574 | 7,579,584 | 255/255 |
| R2, resident | 782.908768 | 155.187737 | 614.882960 | 6.116664 | 6.721406 | 8,273,224 | 255/255 |
| B2, baseline | 783.771965 | 155.658762 | 615.262209 | 6.060752 | 6.790242 | 7,579,584 | 255/255 |
| Mean B vs R | **783.774520 vs 782.906092** | | | | | | |

Physical `G3_PROFILE_IO` / busy-bin evidence supplied with the console session (separate counter windows and rounded buckets, not interchangeable with the exact per-token fields):

| Disjoint PI / instrumented-RSPQ-wait bin | Baseline ms/token | Resident ms/token | Resident minus baseline | Interpretation |
| --- | ---: | ---: | ---: | --- |
| PI asserted, no instrumented wait | 482.00 | 451.70 | **−30.30** | PI work no longer spans as much elapsed time |
| PI asserted, instrumented wait | 233.60 | 228.00 | **−5.60** | The overlap of RSPQ waiting with PI decreased |
| No PI, instrumented wait | 20.79 | 27.35 | **+6.56** | PI-off queue/RSP waiting is longer |
| Neither PI nor instrumented wait | 47.35 | 75.86 | **+28.51** | PI-off CPU/other work or uninstrumented stalls lengthened |
| Aggregate PI-window | **716.36** | **679.91** | **−36.45** | Baseline PI window 91.399% of total; resident 86.845% |
| CPU PI wait counter (different scope) | 15.70 | 14.02 | **−1.68** | Cannot equate to all RSP wait or SP DMA time |
| Profiled bank bytes/token | 13,765,338 | 13,077,378 | **−687,960** | Different from the nominal 693,248 B prefetch omission |
| RDRAM sampled headroom to active 8,357,228 limit | 777,644 B | **84,004 B** | | Not a static fit guarantee |

The reduced PI occupancy is almost exactly replaced by **+6.56 ms PI-off instrumented wait** and **+28.51 ms PI-off neither-wait-nor-PI**, preserving the total. **Causality beyond these broad bins cannot be separated**: the latter includes useful CPU execution and uninstrumented waits, and the former is a wait state not an RSP busy cycle count. Treating PI duration as independent time that can simply be subtracted was the invalid 747.68 ms prediction.

## Source-derived serial chain for one token (20 recurrent layer visits)

| Ordered producer to consumer | Hard dependency, with existing concurrency | Physical / Tick evidence and unresolved measurement |
| --- | --- | --- |
| **PI group/elected expert DMA → ring ready → layer operands** | `x5v6_chain` prefetches shared/expert records into its three-slot RDRAM ring. A layer cannot use the record until the appropriate PI completion and ring lifetime fence. Some PI is already overlapped with prior CPU/RSP work; region splitting already exists. | 13,765,338 B/token and 716.36 ms PI window at baseline; 13,077,378 B and 679.91 ms resident. These are *window occupancy*, not independent serial latency. |
| **CPU norm/quant → RSP GEMV/SP input DMA → output tile fence** | Current `g3_tile_epilogue` issues Batch GEMV; RSP waits for activation and per-bank SP DMA and computes exact INT4 tiles; CPU consumes tiles only after RSP publishes a completion fence and output DMA. Q/K/V/O, FFN gate/up/down, routed expert, and final head all create dependencies. | Tick models 6,721 activation SP DMA events unpriced, numerous output DMA events; physically not continuously timestamped. `model_stage_ticks` ~155.66 ms is a guest partition that does **not** measure all these operations exclusively. |
| **RSP KeyDot half0 + half1 → raw key output DMA → CPU invalidate/unpack** | Per attention head the current `g3_key_submit` queues **two** 128-position RSP commands. Each uses 16 × 512 B K-bank DMAs, plus query input and output DMA. CPU `G3_ATTN_SP_WAIT(key[h])` cannot read key logits until both halves complete. Two heads are queued ahead of CPU work. | 20 visits × 8 heads × 2 key commands = **320 key submissions/token**. Exact RSP service time unknown. |
| **Key logits → CPU scalar max/exp/sum/scale/quant → value activation** | A head's ordered `e_expf` softmax and `lrintf` wcodes depend on its key output, while later head keys can execute on RSP. The first value command for that head cannot issue until wcodes are finalized and written back. **Cannot reorder the FP32 reductions without CRC risk.** | No exclusive per-head CPU timeline; potentially exposed in PI-off neither-wait bucket. |
| **CPU wcodes → RSP ValueDot half0 + half1 → SP output DMA → CPU unpack, checked add** | Per head the current pipeline queues **two** 128-position value commands, each processing 8 × 1024 B V-bank DMAs, then CPU waits for all values, invalidates the two separate output buffers, unpacks and checks 64-bit sum bounds. | Another **320 value submissions/token**. Attention key+value total = **640 commands**, **7,680 SP bank chunks** (5,120 key + 2,560 value) before the new fusion. |
| **Attention result → O GEMV → shared FFN/selected expert → down GEMV → next layer** | Attention output feeds O projection and FFN activation; independent shared/expert GEMVs are already overlapped by `g3_ffn_overlap`. Next layer can only consume completed residual; no way to use the next layer's dependent activation sooner without changing numerical semantics. | Last full ready/fence is a per-pass serial barrier. CPU/RSP/SP DMA work can fill gaps the PI window used to cover. |
| **All layers → head/sampler/Engram bookkeeping → next token** | Autoregressive token identity/CRC must complete before next token's dependent work, despite lookahead routing. T75 sampling stays unchanged. | Captures report 128 exact T75 and ~6.06 ms Engram plus ~6.8 ms SD job per token as counter partitions. |

This is a **dependency graph**, not a claim of physically measured stage-by-stage critical-path lengths. Real RSP execution, SP DMA issue/completion and CPU running/wait transitions remain required for a truly measured longest-path decomposition.

## Levers, costs and epistemic limits

**Target** from baseline: 783.774520−750 = **33.774520 ms/token**. Every candidate must ultimately show a **physical controlled A/B** gain ≥33.775 ms. Ranges below are *illustrative timing models / upper exposure*, not measured predictions. They cannot be added because they address overlapping resources. `+0 B` means no *additional* RDRAM scratch by design; physical high-water still requires console guard proof.

| Rank | Lever and scheduling edge removed | Hypothetical end-to-end saving, condition | Added RDRAM | Exactness / timing risk | Status |
| --- | --- | --- | ---: | --- | --- |
| **1** | **Fuse two 128-position K or V RSP submissions per head**; one overlay enter/exit and one K query DMA eliminated for every key pair; keep original compute order and two raw DMA outputs | **3.2 / 16.0 / 35.2 ms** if 10 / 50 / 110 µs of truly exposed time is saved per *one of 320* removed submissions. Reaching 750 takes **105.55 µs per removed submission**. No current measured price establishes this. | **0 B**; K SP input traffic −20,480 B/token; RSP IMEM text 2,472 B (within 4 KiB) | Moderate: altered RSP queue/DMEM ownership, DMA ordering and I-cache/layout; exact integer body retained, guest CRC still untested | **Implemented, default-off; ROM built, host exact** |
| 2 | Double K-bank DMA granularity from 512 B to 1024 B using existing 1 KiB bank slots while retaining all 16 compute chunks; removes up to **2,560 SP DMA issues/token** | At 13.19 µs *exposed issue cost* per removed DMA, **33.77 ms**; actual SP DMA burst speed/contended time unknown | **0 B** RDRAM, existing 2×1 KiB DMEM banks; may require bank/loop refactor | Moderate-to-high: RSP bank lifetime and exact subchunk order, SP DMA occupancy | Research candidate only |
| 3 | Cache or batch repeated GEMV activation input, reducing `sp_input_dma_activation` and other repeated small SP DMA events | **5.02 µs/event × 6,721 = 33.74 ms** only if every event is avoidable and exposed, an **unjustified upper-scenario**; realistic fraction unknown | ~0 RDRAM if in DMEM; DMEM budget/eviction requires proof | High: currently deployed cached Batch mode, risk of double-counting already eliminated transfers and aliasing input | Not implemented |
| 4 | Increase key-head CPU/RSP lookahead, overlap CPU softmax with additional independent head K/V work or re-order tail work | **0–~35 ms** optimistic exposure, limited by 47.35 ms baseline PI-off neither-wait and existing two-head pipeline; not a physical prediction | 0 B with current separate buffers if proven; possible extra ~1–2 KiB head scratch otherwise | Moderate-to-high: head output reuse, W-code buffer ownership, stale caches, RSP queue saturation | Not implemented |
| 5 | Shift some CPU scalar work onto RSP (or independent RSP work onto CPU), preserving exact reduction order | **0–34+ ms unknown** pending exclusive timing and an implementation; CPU FP32 softmax is immediately dependent on K dots | Unknown / possible scratch per head; DMEM/IMEM budget critical | **Very high**: IEEE-754, rounding, `e_expf`, bitwise logits CRC. Requires full proof, not chosen | Not implemented |
| 6 | More aggressive shared/expert PI/FFN re-ordering in the three-slot ring | No credible ≥34 ms gain inferred from the resident-prefix test, despite 36.45 ms less PI; occupancy movement already hid this entire improvement | 0 B if pure schedule, >0 B if extra ring slots, tight budget | Potential ring ownership/data race; risky to assume independent PI | Deprioritized by physical negative result |

The chosen first lever is **small, source-bound, and testable**; no assertion that it already meets 750 ms or is the fastest theoretical algorithm. Its immediate A/B isolates a missing RSPQ/overlay-startup service price. If it gains too little, K-bank SP DMA issue count is the more structurally promising next architecture lever, but the single near-term action is the physical A/B.

## Implementation: precise ABI and safety

- The sole new build flag, `--g3-attention-fused-halves`, is parsed by `scripts/build_g3_stream_decoder_v1.py`, omitted by default, and rejected unless **guarded, sustained, physical** with scheduled attention and the existing attention pipeline. No `--g3-resident-prefix` in this ROM, so the control is the original `e79a90fa`, not the high-water resident-prefix variant.
- `stage_attention_fusion.py` rewrites only checked, exact source anchors in **staged build copies** of `rsp_attention_kv_sched.S` and `attention_pipeline.h`. It fails closed on drift. RSP command 0 accepts count=256 instead of 128 and executes the same two 128-position K subpasses, writing their two original raw slices via `DMAOut` each. Command 1 accepts the second output physical address in `a3`, executes two 128-position V subpasses with separate KO zeroing, preserving both original raw outputs and the original checked CPU 64-bit sum. **RSP chunk arithmetic, CPU `e_expf` and `lrintf`, and quantization ordering are unchanged.**
- K command count: 320→160; V command count: 320→160; combined **640→320 per token** (20 layer visits, eight heads). RSP **7,680 compute chunks and their bank DMAs are not removed**, nor are the two half-result output DMAs or the per-head CPU wait barriers. The saving is primarily RSP command/RSPQ setup and one redundant 128-B key-query DMA per fused pair, **not** 36 ms of PI traffic. This is why the measured outcome must be checked.
- No new CPU RDRAM arrays or additional ring slot. Build manifest explicitly binds `attention_fused_halves=true`, hashes the staged source, confirms three ring slots and current active 8,357,228-B limit; static estimate **6,820,256 B** is not a guarded peak and physical RDRAM high-water cannot be inferred from this estimate.
- The RSP overlay assembled with text **2,472 B** and saved state **3,376 B**, under separate 4 KiB RSP memory budgets. ROM passed the generated I-cache alias check (`any_overlap=false`).
- No physical execution of this candidate has occurred. Host T75 exactness does **not** exercise the new RSP assembly. Only the A/B console can establish RSP numeric correctness, guards, utilization and ms/token.

## Verification commands (Mac Pro; do not run the physical console here)

From the repo root:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 -m unittest -v codesign.binding_chain_750.test_attention_fusion
python3 benchmarks/n64/g3_champ16k_runtime_v1/test_sustained_staging.py
cmp codesign/binding_chain_750/host-t75.txt \
  /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
wc -l codesign/binding_chain_750/host-t75.txt
shasum -a 256 codesign/binding_chain_750/{host-t75.txt,build-physical-v2/g5l2/x5v6_g5l2.z64}
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3 \
  -m codesign.tick_e2e.tick --spec codesign/tick_e2e/g3_reference_arch.json \
  --out codesign/binding_chain_750/tick-baseline --certify
git diff --check
```

The **build/rebuild** command executed (no flash, SD upload or model server):

```sh
python3 scripts/build_g3_stream_decoder_v1.py \
  --trained-export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --trained-checkpoint /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/final-e1.pt \
  --g3-architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --ctx 256 --g3-sustained --g3-physical --g3-t75 \
  --g3-sd-extents /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/bank_extents.json \
  --prompts /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/chat_prompt.json \
  --allow-dirty --text-pad 4096 --moe-gap 4:1786048 \
  --g3-attention-fused-halves \
  --output-root /Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/build-physical-v2
```

Re-run the **host CPU reference replay** (not the RSP guest path):

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/build-physical-v2/g5l2
T64_G3_ASSETS="$PWD/build/obj/fsroot" \
  ./build/host_engram_replay_f704_g5r2 \
  oracle/weights_full.bin oracle/prompts.bin engram_kv_fused.bin engram_norms.bin \
  /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin oracle/moe_experts.bin \
  > /Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/host-t75.txt
```

Verified host output: **128 lines**, SHA-256 `b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd`, `cmp` exit 0. Source tests **4/4 passed**, sustained staging **PASS**, ROM build exit 0, no I-cache aliases. The initial failed relative-path build emitted only a Makefile lookup error; the absolute output-root build succeeded.

**Single next step:** independent hardware owner runs at least two interleaved A/B pairs of ROM `1aa26f3b` against `e79a90fa` on the unchanged physical SD bank, capturing exact T75 IDs/CRCs, guards, high-water, per-resource event timing and ms/token. Do **not** enable by default until exactness and a reproducible net win are measured.
