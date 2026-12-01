# SCO-194: text diffusion accounting for the Arch A student

**Decision: retain only a conditional, small one-step investigation. Do not schedule the former broad screen from this audit.** With the explicit assumptions below, eight tokens in one denoising pass plus one clean-state pass can beat plain next-token generation at the stock cartridge rate. The margin disappears if the same student's drafting improves its baseline by about 19% at stock, or about 1% at the geometry-production rate. The fast cartridge rung fails this operating point in the equivalent-tile calculation. These are analytical decision thresholds, not model quality, speed or fit results.

**ANALYTIC / HOST evidence inspection / UNCLEAN. No independent review exists for this audit.** No model was loaded; no inference, GPU, training, teacher scoring, console, lock, model/data downloads, spend or host changes occurred. Only the specified predictor-fitter Python interpreter ran, using its standard library. All files authored here are in `sco193/`, as requested by SCO-194 despite the different directory number. Canonical source was read only. Coverage is non-exhaustive.

Autoregressive (AR) generation commits tokens in order. Block diffusion repeatedly fills a block of masked positions. A mixture of experts (MoE) chooses a small expert network for each position; an expert union is the set of different banks needed by a block. Engram is the student's hashed two- and three-token lookup memory. The Parallel Interface (PI) moves cartridge bytes into main memory (RDRAM). The Reality Signal Processor (RSP) computes tiles in its 4 KiB data memory (DMEM). Multi-token prediction (MTP) proposes future tokens for AR verification. A logical pass below runs the entire model depth, including both loops; it is not one DMA or one unique weight read.

## Evidence and exact lineage

The [SCO-143 report](/SCO/issues/SCO-143#document-report), revision `68ae70ad-3343-4d23-877c-d5f22fc087ea`, and its [CEO review](/SCO/issues/SCO-143#document-ceo-review) accept analysis only. Their screen was unscheduled. This audit does not change that disposition. Saved API records, revisions, current source hashes and locators are in `evidence/` and `source_manifest.json`.

The exact candidate is `experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json`, SHA-256 `e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92`: width 512; vocabulary 16,384; five groups, two distinct blocks/group, two loops/group; ten top-1 experts/block; shared feed-forward width 704; expert width 640; eight query/two key-value heads of width 64; rank-128 untied output head; Engram-v2 four heads/order, orders two and three. Its maximum sequence length is 512. This audit prices the required **256 total positions**, completed prefix plus current block, and gives the 512-context memory delta separately.

The [SCO-133 exporter report](/SCO/issues/SCO-133#document-report) is retained HOST evidence, not a checkpoint. It identifies 103 packed blobs, 932,064,256 packed elements, and 491,693,408 bytes; another 36 tensors/74,240 parameters are unexported. The complete source model has 932,138,496 parameters: 126,820,864 outside the tables and 805,317,632 table parameters. Thus the earlier approximate 90M description cannot be used for this artifact. `use_engram=false` disables the legacy module; the non-null `engram_v2` still instantiates Engram. Prime-rounded table row counts are four each of 1,179,649 and 1,966,123.

Source-derived corrections matter here. `t64cs_hybrid.py:570–657` executes **20 logical blocks**, while sharing ten blocks' weights. `kv_share_loops=true` reuses first-loop K/V within a group. Its `attention` function currently requests causal attention, so a block-causal diffusion mask and clean-cache interface are proposed changes, not existing functionality. `moe_lookahead.py:1–24,74–81` shows that `prev_token_early` routes from the previous position's first resident-pass state. This is expert-route prefetch, **not output-token drafting**. The `moe_prev_passes=3` setting belongs to the other previous-final-state routing mode and does not triple this candidate's forward. No output MTP head is specified by this config.

The sibling [SCO-177](/SCO/issues/SCO-177) has public synthetic joint-acceptance fixtures on disk, but no published report or trained-student acceptance result at inspection. Its `README.md` explicitly says this. Its source-geometry fixture uses ten banks and the same nominal payload sizes, but omits the actual two-loop graph and attention numerics. For its mixed-prefix, eight-proposal fixture, ideal regrouping charges 5,997,882.182 bytes/output while its two-row/one-bank finite schedule charges 22,746,053.818 against serial 14,799,120: ideal reuse can reverse when buffers are bounded. These are **HOST constructed counts / SIM declared bytes**, not estimates of student acceptance. Its width is maximum proposals, with one extra paid verifier input; our `m` is total verifier rows. Neither favorable acceptance nor union averages may be multiplied across different traces.

The 1.276 target tokens/verify step in `2026-10-27_spec_decode_acceptance_replay_host_v1.md` is HOST Dory 1.0 4B prompt-lookup replay, 2,048 target tokens/1,605 steps; 465 accepted drafts and 1,583 fallback/bonus tokens. It is neither student MTP acceptance nor console speed and is **not an input to our calculator**.

## Backing stores and tier placement

All arithmetic in this section is **ANALYTIC**, except the explicitly retained HOST blob lengths. INT4 means four-bit weights with FP16 scales: a divisible matrix with `p` coefficients costs `p/2 + 2p/512` bytes. Q6 below names the fixed-point compute contract; it does **not** mean six-bit stored weights.

| Object | Backing payload bytes | Proposed live placement and limits |
|---|---:|---|
| Ten attention/shared-FFN blocks | 8,751,360 | Cartridge; two 875,136-byte RDRAM slabs retain one group's blocks across its loops |
| Hundred expert banks | 49,536,000 | Cartridge; 495,360 bytes/bank; one slab in the conservative traffic scenario |
| Input embedding, row ABI | 4,456,448 | Cartridge; one 272-byte row/position; exporter tiled form instead costs 4,227,072 |
| Rank-128 head | 1,089,792 | Cartridge; streamed 8,256-byte staging chunks in this proposed ledger |
| Engram projections | 264,192 | Resident RDRAM; backing retained on cartridge |
| Unexported tensors, assumed FP16 | 148,480 | Resident RDRAM assumption; serializer is missing |
| **Conditional cartridge payload** | **64,246,272** | Before code, headers, holes and alignment; not an image |
| Engram tables, retained packed row bytes | 427,824,992 | MicroSD backing, not PI-addressable cartridge RAM |
| Sector-safe table layout plus prefix | 433,698,816 | 429,504,512 bytes at 15 rows/512-byte sector plus 4,194,304-byte prefix; proposed layout only |

The pinned SC64 memory map at upstream `a1e7996d2cbece686820a5c785029c68514f17b0`, `docs/01_memory_map.md:39–65`, documents 64 MiB cartridge SDRAM, overlapping save area and an 8 KiB bridge buffer. A 512 MB research aspiration is not 512 MB directly readable through PI. With the 128 KiB save reservation, the 64,246,272-byte payload leaves 2,731,520 bytes **before** runtime ROM code and holes. A conditional 1 MiB USB-log hole leaves 1,682,944 bytes before those terms; this subtraction is not a placement proof. Existing expert corruption at the USB window is recorded in the SC64 skill's `references/cart_sdram_map.md`. Require exact address intervals, not just a total. MicroSD table capacity says nothing about cartridge-image loadability.

On each pass, Engram performs eight logical rows/position: 272 useful bytes but up to 4,096 sector bytes with the proposed sector-safe layout and no hits. The bridge-to-RDRAM charge is conservatively 4,096 bytes/position, distinct from both SD service and weight PI. Filtering eight 34-byte rows in the cart could reduce bridge PI to 272 bytes/position only with an implemented path; none is assumed. SD latency is unresolved; its sector bytes are **not** divided by the weight PI rate to invent SD time. Projections remain resident, but their arithmetic is charged.

For masked blocks, hashes must use the actual noisy state, not clean answers. An input-only mask needs its own symbol and embedding; it must not accidentally alias Engram's existing boundary sentinel (`vocab_size`). Token edits can change both two- and three-gram rows. No within-block reuse, sector hit rate, or cross-denoise route reuse is assumed. One pass's changed routes do not authorize prefetching the next pass's unknown routes. With bidirectional current-block attention, the early resident state can depend on every noisy token in that block: the AR route's one-token prefetch lead cannot simply be copied into diffusion. The first resident block must release the actual routes before those experts can load. Test all-masked and partly filled states separately; route collapse on identical masks is not evidence of useful reuse on generated text.

## Traffic per block: union is not load count

Let `U` be mean unique expert IDs per physical bank in one pass. Across ten independent banks, union bytes are `10 × 495,360 × U`. Ten banks with the same numeric ID still have different weights. For top-1 independent uniform routes, **assumed** `U=10[1−0.9^b]`; the two controls are all-same `U=1` and all-distinct `U=b`. No routing distribution is measured for Arch A.

Let `c` count core reloads and `e` expert-loop reads. Proposed group-local retention gives `c=1`. Fully retaining both banks' whole unions through both loops gives `e=1`; it is an optimistic lower-bound scenario. A single expert slab gives the conservative executable-order assumption `e=2`: after layer 0 and layer 1 in loop one, layer 0's expert was evicted. A two-slab policy can retain two banks when `U=1`, but **cannot** silently retain arbitrary block unions. A schedule with more reloads substitutes its actual load count. Failing to retain the core pair gives `c=2` and another 8,751,360 bytes/pass.

Per full pass at block width `b`:

`W_weight = c·8,751,360 + e·4,953,600·U + 1,089,792`.

`W_PI = W_weight + 272b input + 4,096b Engram bridge`.

SD requests separately charge `4,096b` and contain `272b` useful table rows. Boot/preload and framing/setup costs are additional. Resident head subtracts 1,089,792 from repeated PI but adds its full resident allocation; this also benefits the AR comparator. Streaming Engram projections adds 264,192/pass and removes that proposed resident charge. No free residency advantage is granted only to diffusion.

There are `p=s+j` complete passes/block: `s` denoising evaluations and `j` clean-state evaluations. Our default is **j=1**, since the final denoiser's hidden states used noisy inputs before the output tokens were chosen. Completed-prefix K/V must correspond to the chosen clean tokens. A verified exact cache design can reduce this cost; `j=0` is reported only as an optimistic sensitivity. A specialized clean pass may omit head or trailing operations; replace its separate measured costs rather than calling it free. Current code implements neither diffusion cache variant. Each full pass here includes the head on all positions; skipping settled logits is a separate optimization and never removes contextual trunk work automatically.

The generated component table below gives **all 12 requested (b,s)** at uniform routes, `c=1,e=2`, **before** a clean pass. Add one copy of the per-pass row for `j=1`. `accounting.json` and `break_even.csv` give every component for both j values, all-same/uniform/distinct routes and e=1/2, at all three rungs. Fractional union bytes are expectations under the assumed distribution; a real trace has integral loads and bytes.

<!-- TRAFFIC_TABLE -->

| b | s | Trunk B/block | Experts B/block | Head B/block | Input B/block | Useful SD B | SD sector B | SD bridge PI B |
|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 8,751,360 | 18,823,680.000 | 1,089,792 | 544 | 544 | 8,192 | 8,192 |
| 2 | 2 | 17,502,720 | 37,647,360.000 | 2,179,584 | 1,088 | 1,088 | 16,384 | 16,384 |
| 2 | 4 | 35,005,440 | 75,294,720.000 | 4,359,168 | 2,176 | 2,176 | 32,768 | 32,768 |
| 2 | 8 | 70,010,880 | 150,589,440.000 | 8,718,336 | 4,352 | 4,352 | 65,536 | 65,536 |
| 4 | 1 | 8,751,360 | 34,070,860.800 | 1,089,792 | 1,088 | 1,088 | 16,384 | 16,384 |
| 4 | 2 | 17,502,720 | 68,141,721.600 | 2,179,584 | 2,176 | 2,176 | 32,768 | 32,768 |
| 4 | 4 | 35,005,440 | 136,283,443.200 | 4,359,168 | 4,352 | 4,352 | 65,536 | 65,536 |
| 4 | 8 | 70,010,880 | 272,566,886.400 | 8,718,336 | 8,704 | 8,704 | 131,072 | 131,072 |
| 8 | 1 | 8,751,360 | 56,424,752.571 | 1,089,792 | 2,176 | 2,176 | 32,768 | 32,768 |
| 8 | 2 | 17,502,720 | 112,849,505.142 | 2,179,584 | 4,352 | 4,352 | 65,536 | 65,536 |
| 8 | 4 | 35,005,440 | 225,699,010.284 | 4,359,168 | 8,704 | 8,704 | 131,072 | 131,072 |
| 8 | 8 | 70,010,880 | 451,398,020.567 | 8,718,336 | 17,408 | 17,408 | 262,144 | 262,144 |

<!-- END_TRAFFIC_TABLE -->

## RDRAM and DMEM accounting

These are **ANALYTIC named reservations**, not a whole-program peak or fit result. At 256 total positions the loop-shared ten-layer INT8 K/V plus four FP32 scales costs `256×10×272 = 696,320` bytes. The mutable block's `2,720b` bytes are already part of this total. A separate clean-build shadow, if retained simultaneously, adds another `2,720b`. Context 512 adds 696,320 bytes. Shared KV here is an architecture choice verified in source, not an assertion that arbitrary recurrent depths have identical states.

A conservative scratch reservation per block position is 17,248 bytes: five FP16 width-512 vectors (hidden/residual/norm/query/early-route); FP16 current-layer K/V (512 bytes); shared gate/up/product (4,224); expert gate/up/product (3,840); Engram memory/key/value (3,072); rank-hidden (256); online attention statistics (96); streamed 32-logit FP32 chunk (128). These terms are reserved simultaneously for this ledger; an implementation may demonstrate disjoint lifetimes and shrink them. This is a proposed kernel schedule, not source-model PyTorch process memory.

Additional state: route IDs plus gates `60b`; input/candidate IDs and confidence `8b`; Engram row addresses `32b`; two bitsets `2 ceil(b/8)`; pass schedule/control `8(s+j)+64`; and assumed FP16 input-mask plus denoise-step embeddings `1,024(s+1)` bytes. The existing model's depth-step embeddings are already in the 148,480-byte unexported allowance; the denoise-step table is additional. A scalar/time-independent sampler could avoid that additional learned table after specifying its numerical contract. Increasing s does not allocate s copies of activations: buffers are reused after each pass finishes.

The fixed named RDRAM reservation is 3,363,664 bytes: two core slabs, one expert slab, 8,256-byte head chunk, 264,192-byte Engram projections, the full KV allocation, 148,480-byte unexported FP16 assumption, one 512-byte SD slab and one 272-byte input slab. This assumes one synchronous PI staging consumer and time-multiplexed compute; double buffering or asynchronous retention must be added. It does not promise overlap.

<!-- MEMORY_TABLE -->

| b | s | Activation B | Extra mask/step/route B | Clean KV shadow B | Named total B | Strict room before omissions B | DMEM allocated B |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 34,496 | 2,330 | 5,440 | 3,405,930 | 4,191,550 | 4096 |
| 2 | 2 | 34,496 | 3,362 | 5,440 | 3,406,962 | 4,190,518 | 4096 |
| 2 | 4 | 34,496 | 5,426 | 5,440 | 3,409,026 | 4,188,454 | 4096 |
| 2 | 8 | 34,496 | 9,554 | 5,440 | 3,413,154 | 4,184,326 | 4096 |
| 4 | 1 | 68,992 | 2,530 | 10,880 | 3,446,066 | 4,151,414 | 4096 |
| 4 | 2 | 68,992 | 3,562 | 10,880 | 3,447,098 | 4,150,382 | 4096 |
| 4 | 4 | 68,992 | 5,626 | 10,880 | 3,449,162 | 4,148,318 | 4096 |
| 4 | 8 | 68,992 | 9,754 | 10,880 | 3,453,290 | 4,144,190 | 4096 |
| 8 | 1 | 137,984 | 2,930 | 21,760 | 3,526,338 | 4,071,142 | 4096 |
| 8 | 2 | 137,984 | 3,962 | 21,760 | 3,527,370 | 4,070,110 | 4096 |
| 8 | 4 | 137,984 | 6,026 | 21,760 | 3,529,434 | 4,068,046 | 4096 |
| 8 | 8 | 137,984 | 10,154 | 21,760 | 3,533,562 | 4,063,918 | 4096 |

<!-- END_MEMORY_TABLE -->

The room column is available for **all unpriced terms together**: linked text/rodata/data/BSS outside the named weights; heap/stack and allocator alignment; RSP queue code/data and command buffers in RDRAM; quantization/activation scales, transpose/packing storage, attention score tiles, tokenizer, display, telemetry, canaries, output retention, DMA descriptors and fences. No complete Arch A loader/asset ABI or linked map exists in SCO-133. Its closest context-256 A2 proxy is 7,966,616 bytes, already 369,136 above the 7,597,480-byte strict policy budget before omissions. This new lean partial ledger neither replaces nor adds to that aggregate anchor. They are different schedules; treating their difference as a measured saving would be wrong. Physical capacity is 8,388,608 bytes; strict budget and the 8,357,228-byte exploratory stretch are policy figures, not capacities. This task adopts no stretch run.

Holding both banks' full union per group costs `2×495,360×U` instead of one 495,360-byte expert slab. Uniform b=8 requires 5,642,475.262 expected expert bytes in that group, versus 495,360 in our ledger. Adding this difference to the b8/s1/j1 named reservation already exceeds physical 8 MiB before runtime omissions. Do not use e=1's bandwidth savings with e=2's small memory charge. Exact finite staging must emit actual reload counts; SCO-177's reversal above is the available counterexample.

The existing Q6 RSP overlay reserves **all 4,096 DMEM bytes**, independent of b: queue prefix 544; saved state 3,488; constants 64. At max b=8 its state holds a 1,024-byte activation slice (8×64 INT16), 1,024 weight bytes (32×64 INT4), 320 metadata bytes, a 32-byte dot scratch, two 512-byte output planes and 64 bytes padding/gap. Useful payload plus prefix/constants is `1,792+288b` (2,368/2,944/4,096 for b2/4/8); the actual reserved overlay still occupies 4,096. `rsp_multipos_q6.S:5–32` and its linked `MP_STATE=0x220` bind those offsets. DMEM is distinct from the separate instruction memory. Masks, schedules, full attention scores and full vocabulary logits stay in RDRAM/CPU state or are streamed; adding them inside this overlay would overflow its existing reservation. The SGI guide's printed pp. 23–31, 96–97 document the memory/DMA interface, not our proposed algorithm's fit or timing. Cache writeback/invalidation and completion fences must follow the pinned runtime; none were executed here.

## RSP term, PI rungs and break-even commits

**PHYS diagnostic input, retained:** first-boot Q6 schedule A pooled Count medians for a 32×512 tile are 12,474 / 20,859.5 / 38,007.5 / 72,560 at m=1/2/4/8. ROM SHA-256 `f901620c754bfc8bdd55a29bc746e0eae6c45c43aef50dbdd9bb4ae5598a8cdc`, source activation-address fix `74b0fd3a`, raw capture hashes `b2a0ce64…6c200` and second boot `bbd67dd7…ea51`; full hashes are preserved in the copied diagnostic summary and source manifest. Both boots' correctness checks passed in the source report; timing remains **diagnostic, uncalibrated, not registerable**, with no independent timing review. We neither rescored private raw bytes nor reran the hardware. Second-boot medians differ; they are not merged to create replication. No empty-command N subtraction or old standalone INT4 freeze rescaling is used. The canonical timing audit explicitly calls the older freeze `INELIGIBLE_EXPERIMENT_MISMATCH`.

Nominal Count frequency is **46.875 MHz, uncalibrated**. Matrix work/position is 55,822,336 coefficient MACs: Q/O 10,485,760; K/V 1,310,720; shared FFN 21,626,880; selected experts 19,660,800; output head 2,162,688; Engram projections 524,288; routers 51,200. The 20-depth attention score/value products add 5,242,880 MACs/position at total context 256; they are explicitly **not priced by the Q6 GEMV kernel**. Softmax, activations, norms, hashing/routing, sampling, cache work, SD service, API setup and dependencies are also unpriced. Do not mistake the 55.82M subtotal for the whole model cost.

The **ANALYTIC equivalent-tile term** is `C_b=(55,822,336/16,384)×ticks_b/46,875,000`. It gives C1=0.906677 nominal seconds, with ratios C2/C1=1.6723, C4/C1=3.0473, C8/C1=5.8169. These are transfer-inclusive diagnostic-kernel equivalents extrapolated across different matrix shapes, not calibrated RSP busy times or whole-token predictions. The diagnostic timer includes command submission, group DMAs and output drain; therefore we do not also add a separate SP-DMA charge to this term. Its source prose inconsistently says transfers are excluded; source timer/command boundaries establish that group DMA/output drain are included.

**PHYS reported/rounded PI inputs:** stock 5.27 decimal MB/s at boot tuple 64/18/7/3 (`2026-10-29_rdram_stock_baseline_v1.md`, 256 KiB, nominal 5.267); geometry-production approximately 14.8 MB/s at 5/5/15/1 (`2026-10-29_rdram_geometry_expansion_v1.md`, selector-one PI-only 14.790); fast 19.46 MB/s at 5/4/15/0 (`2026-10-24_fast_pi_headroom_v1.md`, large-transfer measured setting, opt-in). These distinct transfer geometries and clocks were not reproduced. Small input/SD/head chunks need their own service/setup curve, and the fast bulk rate is optimistic under contention. No settings were changed by this audit.

For each scenario, define `P_b=W_PI(b)/rate` and `T_b=max(P_b,C_b)`. This is a two-resource **analytical floor model**, not Tick or an end-to-end forecast. Ratios of floors are not bounds on ratios of real elapsed times: unknown asymmetric costs can change the ordering. `accounting.json` also includes `P_b+C_b` sensitivity; it is a serial-resource scenario, **not** an end-to-end upper bound. SD/CPU/attention service remains an explicit unknown in both.

Let `A_m` be actual committed outputs/AR verification round, including its paid correction/bonus row; `D_m` is all extra drafting work, including MTP heads and their traffic/state. The proper matched baseline is

`tau_AR = min(T_1, min_m [(T_verify,m + D_m)/A_m])`.

For diffusion let U be useful final commits/block (after EOS waste, retries, or task-quality rejection), and `g=U/(s+j)`. Required commits per full weight traversal are **`g_min=T_b/tau_AR`**, and required block commits are **`U_min=(s+j)T_b/tau_AR`**, for equal-cost full passes. More generally use `U_min=[sum T_denoise + T_clean + T_retries]/tau_AR`. Define `eta=T_1/tau_AR`, the same student's best AR drafting improvement. Then `g_min=eta·T_b/T_1` and `U_min=eta·(s+j)T_b/T_1`. This directly includes the unknown AR+MTP baseline rather than substituting Dory acceptance. Equality only matches the modeled resources; a useful advantage needs margin and quality equivalence.

There is no measured `A_m`, MTP serialization, drafter overhead or verified deployment for Arch A, so a single unconditional numeric AR+MTP threshold is **not identifiable**. The table gives the requested thresholds as coefficients of eta. The machine-readable rows also give eta=1.25 and 2 sensitivities and explicit assumed speculative controls with m=2/4/8, conditional acceptance p=0/.5/.8/1, and draft time 0/.02 seconds. These p/time values are **assumptions**, not estimates; MTP parameter/storage cost is unresolved. Zero extra draft cost is an optimistic baseline, not a deployment claim. In the IID sensitivity only, `A_m=sum_{i=0}^{m−1}p^i`. Use joint measured sums, not this expression, when available.

<!-- BREAK_EVEN_TABLE -->

| b | s | Max g j0 | Max g j1 | g_min stock | g_min geometry | g_min fast | U_min stock j1 | U_min geometry j1 | U_min fast j1 |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 2.000 | 1.000 | 1.452η | 1.452η | 1.494η | 2.903η | 2.903η | 2.987η |
| 2 | 2 | 1.000 | 0.667 | 1.452η | 1.452η | 1.494η | 4.355η | 4.355η | 4.481η |
| 2 | 4 | 0.500 | 0.400 | 1.452η | 1.452η | 1.494η | 7.258η | 7.258η | 7.469η |
| 2 | 8 | 0.250 | 0.222 | 1.452η | 1.452η | 1.494η | 13.065η | 13.065η | 13.443η |
| 4 | 1 | 4.000 | 2.000 | 2.224η | 2.224η | 2.722η | 4.448η | 4.448η | 5.443η |
| 4 | 2 | 2.000 | 1.333 | 2.224η | 2.224η | 2.722η | 6.672η | 6.672η | 8.165η |
| 4 | 4 | 1.000 | 0.800 | 2.224η | 2.224η | 2.722η | 11.120η | 11.120η | 13.608η |
| 4 | 8 | 0.500 | 0.444 | 2.224η | 2.224η | 2.722η | 20.016η | 20.016η | 24.495η |
| 8 | 1 | 8.000 | 4.000 | 3.357η | 3.952η | 5.196η | 6.713η | 7.903η | 10.392η |
| 8 | 2 | 4.000 | 2.667 | 3.357η | 3.952η | 5.196η | 10.070η | 11.855η | 15.588η |
| 8 | 4 | 2.000 | 1.600 | 3.357η | 3.952η | 5.196η | 16.783η | 19.758η | 25.979η |
| 8 | 8 | 1.000 | 0.889 | 3.357η | 3.952η | 5.196η | 30.209η | 35.565η | 46.763η |

<!-- END_BREAK_EVEN_TABLE -->

All table values are **ANALYTIC uniform-route, group-core retention, single-expert-slab assumptions**. For each row, multiply the last three values by the actual best-AR eta; U can never exceed b. Thus b8/s1/j1 needs 6.713 eta, 7.903 eta or 10.392 eta commits at stock/geometry/fast. Perfectly useful eight-token blocks permit eta at most **1.192 / 1.012 / 0.770** respectively. At eta=1.25 the three requirements become 8.391 / 9.879 / 12.990, all exceeding eight. With j=0, b8/s2 has the same two-pass requirements, but only if a valid clean-cache design avoids the extra forward. Short/EOS blocks reduce the margin. These are thresholds of the adopted model, not impossibility proofs for every possible diffusion implementation.

The all-same/distinct and e=1/2 rows in the CSV expose route concentration, ideal residency and reload sensitivity. The resident-head or different-core schedule must change both methods. For identical width, union, kernel and draft cost, a one-step diffusion draft with a clean pass competes against an AR verify round doing similar work plus a cheap draft: the latter can easily win once its actual acceptance is high enough. Faster cartridge reads reduce the advantage of weight sharing while leaving repeated position arithmetic. Counting b/s alone misses both effects.

## Which arms survive, and one cheap falsifier

**Decision under this accounting:** the original b8/b16 four- or eight-step priority is withdrawn for the real-student deployment screen. In our b≤8 uniform single-slab cases, s=4/8 lose to plain AR even at j=0; they do not merit training for a speed hypothesis. Drop b16 from this assignment's execution proposal: no requested b16 accounting, measured Q6 tile anchor or compatible overlay capacity exists. It is not proven universally impossible, but it must earn a separate accounting/runtime case. Drop dense-only students and warm-starts under owner direction.

Retain b8/s1 as a **conditional falsification arm**, plus b4/s1 only as a quality/control diagnostic if its measured route concentration or cheaper exact cache path clears its own cost gate. b2/s1 is a cheap sampler/dependency diagnostic, not a primary training branch. b8/s2 survives only as a post-training decode sensitivity if a correct j=0 or sufficiently cheaper clean-state implementation clears the full-cost threshold. No extra branch is trained for it. A future sampler with settled-head skipping or partial clean work must be repriced before this decision changes. The fast-rung result currently weakens the case for diffusion, rather than establishing a broad slow-machine advantage.

**Single cheap falsifying measurement, later separately scoped:** one bounded CPU joint replay on a hash-pinned compatible candidate and 128 fixed public, non-lockbox prompts, recording b8/s1's complete noisy→clean-cache transaction **and** the same student's best AR+draft/MTP transactions. Log actual commits, all expert-bank loads/loop reloads and route-ready points, input/Engram requests, final-cache correctness against uncached replay, and simultaneous live bytes. Convert the joint counts with the frozen formulas; compare total modeled resource cost per useful quality-matched commit. If diffusion is no better even with U=b, or cannot produce equivalent clean cache/state, reject that operating point. An AR eta above 1.192 already falsifies the favorable stock uniform/full-clean case; above 1.012 removes the geometry case. This measurement cannot be made from a random-init exporter, the Dory replay or synthetic fixture; the compatible trained diffusion/MTP checkpoint is currently missing. Do not read training or lockbox data to fill that gap. This is a proposed CPU inference scope, not performed or authorized by this audit.

## Revised preregistration: conditional proposal, at most eight 4090 GPU-hours

This audit supports retaining a research proposal, **not scheduling it**: complete live memory, actual masked-route behavior and target acceptance remain unresolved. The former approximately 25.5M surrogate had eight experts and a different physical-depth structure, so it is dropped as the topology-faithful surrogate. Proposed replacement: width 256, five groups × two physical blocks × two loops, ten top-1 experts/block, shared FFN 352, expert FFN 320, eight query/two K/V heads of width 32, vocabulary 16,384, rank-128 untied head, loop-shared KV, previous-token-early routing, Engram-v2 orders 2/3 with four heads/order of width 32 and 8,191 prime rows/table. Derived estimate **37,507,072 unique parameters including tables**, not exporter-verified; exact source/export count must precede execution. This preserves the real student's sparse topology and all three deployment tiers; it does not predict full Arch A quality or latency. If its measured costs eliminate every diffusion operating point, stop before diffusion training.

Every arm uses the same sparse MoE/Engram architecture and initialization lineage, including the AR base. Proposed arms: AR; same sparse AR plus a shared-vocabulary-projection two-/four-position MTP adapter (its exact parameter/state/traffic inventory must be frozen); b8 masked block diffusion; optional b4 quality control only after its cost gate. No dense fallback, larger teacher, teacher output generation, teacher scoring, paid compute or console stage is included. Hard sequence targets are existing permitted public text; no cross-tokenizer logit distillation is attempted.

| Proposed work | 4090 GPU-hour cap | Student-presented-token cap |
|---|---:|---:|
| Sparse exporter, mask/cache tests and short budget calibration | 0.5 | Included in base cap |
| Shared sparse AR base | 2.0 | 30M |
| AR+MTP branch from base | 0.75 | 10M |
| b8 diffusion branch from identical base | 1.5 | 10M |
| b4 conditional quality/control branch | 0.75 | 5M |
| Paired generation, task evaluation and quantized trace collection | 1.0 | Evaluation only |
| Second branch seed, winner and AR+MTP control | 1.0 | 5M each |
| Stop/serialization/measurement reserve | 0.5 | No extra training allocation |
| **Hard aggregate cap** | **8.0** | **≤65M training-presented tokens** |

These are resource ceilings, not attainable training-token forecasts. All GPU-present work, including calibration/evaluation and failures, counts. Hit either a time or token cap and stop; unused b4 budget is not silently reassigned. Both branch seeds share the base; they are not independent pretraining replications. A separately assigned execution owner must freeze exact code/config/tokenizer hashes, public dataset IDs/immutable revisions/license and role/group split manifests before any run. None is invented here; no corpus was loaded. No existing private teacher-scored or Stage A material becomes public by relabeling. GPU admission is neither requested nor obtained here; future execution needs the separately selected assignment, fresh resource admission and canonical lease coordination, respecting GPU2/GLM isolation. No Runpod spend is assigned. The earlier 18:00Z initiation cutoff is preserved; a later date needs a newly scoped window.

Freeze 256-total-position block masks, loss and evaluation before training: clean completed prefix; noisy current block; input-only mask; Engram hashes from noisy tokens; explicit denoise-step conditioning; no hidden clean-token route inputs. Base and branches use equal data order rules, global batch 8,192 tokens if memory permits with accumulation, per-branch schedules and a final 10% quantization-aware segment inside each cap. Diffusion objective is masked clean-token cross-entropy with stated masking-rate importance weighting; a clipped surrogate must be named as such. No rollout distillation or teacher evaluation is silently added. Test cached against uncached behavior before using any cache saving. Exact AR greedy verification or correct speculative sampling is the control; diffusion commits are not exact AR acceptances.

Development-only sweep: b8/s1 first; b4/s1 control if cost-eligible; s2 at b8 as the gated decode sensitivity above; confidence cutoffs .8/.9/.95 with forced-finalization and EOS rules frozen before held-out scoring. Count skipped/no-change forwards separately and every executed cache/retry/head/route pass. No model selection on the lockbox. Fixed public held-out prompts, at least 1,024 with disjoint development groups, span executable toy code, exact copying/retrieval, structured outputs and prose at approximately 32/128/240 context tokens; reserve block space inside total 256. Pin prompt generator/test hashes, paired seeds, lengths, and confidence intervals. If underpowered, label inconclusive.

Take-forward requires all: paired 95% interval lower bound on correctness/copy/structured differences ≥−2 percentage points against the best AR+MTP arm; no clear syntax/diversity collapse; traced external bytes/useful output ≤80% of that arm; actual full-pass throughput clears its own calculated g_min with ≥25% modeled total-resource margin including priced attention/CPU/SD terms; exact clean-state equivalence; a complete simultaneous memory/asset ledger within physical 8 MiB and explicit strict-policy disposition; second branch/control seed confirmation within the cap. Missing calibrated costs remain unknown, not passes. Raw GPU tokens/s is secondary and never an N64 speed claim. Failure/inconclusive at cap returns the lane to analysis. No present fit, model-quality or speed claim follows from this proposal.

The only external mechanisms reused are the block-causal/caching distinction from [BD3-LM, arXiv:2503.09573v2, §3 and Appendix C](https://arxiv.org/html/2503.09573v2), and shared-trunk multi-token heads from [Gloeckle et al., arXiv:2404.19737v1](https://arxiv.org/abs/2404.19737v1). Neither paper demonstrates this sparse recurrent student or its machine mapping. The SCO-143 literature remains non-exhaustive; different tokenizers, datasets, likelihood bounds, task correctness, precisions, pass counts and accelerator throughput are not comparable measurements. No literature benchmark score is substituted for student quality here.

## Residuals, reproduction and wiki handoff

**UNCLEAN residuals:** legacy leakage/overlap certification is absent; retained program residuals include 178 training/four validation hits unmapped, 297 training/two selection lexical exclusions without a clean-data claim, and unresolved semantic/near-duplicate/source-family/all-turn coverage. This audit consumed no corpus text. No lockbox role was accessed or scored. Missing items include all 36 tensor serializers, diffusion mask/hash/cache semantics, trained student/MTP artifact and tokenizer binding, public evaluation manifest, exact cartridge layout, runtime/map and live trace, masked expert unions and reloads, quantized confidence/quality, attention/CPU/SD service, true overlap, clock calibration and independent review. Literature and device coverage are non-exhaustive. Prior SCO-143 CEO review is not review of SCO-194.

Reproduce with `PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/venvs/t64-predictor-fitter-20261026/bin/python sco193/audit.py`, then the same interpreter on `sco193/package_report.py` and `sco193/verify.py`. Packaging refreshes evidence hashes against the available working bytes and is not an independent review; verification compares those pins. No model libraries are imported. Results: 432 scenario/rung rows; 72 explicit assumed AR controls; 24 memory rows; 22 focused verification checks passed. Checks cover source pin, stored/active coefficient counts, loop reload counterexample, DMEM maximum, pass/commit denominators and artifact consistency. Hashes are in `SHA256SUMS`; `source_manifest.json` separately hashes the exact inspected evidence. The committed files and downloadable report/bundle are the deliverables. Changes outside `sco193/` were preserved. Tensor64-specific arithmetic is retained here rather than modifying the shared local-only N64 corpus outside the task's one-writer scope.

**Plain-language wiki handoff:** Filling eight tokens together may save cartridge reads, but rebuilding their final attention state and fetching more expert banks can consume the saving. With explicitly assumed uniform routes and a one-bank buffer, the one-step eight-token case has little margin over the same student's own drafting, especially with faster cartridge reads. Four/eight-step diffusion and the former sixteen-token priority should leave the proposed speed screen. Keep only a conditional one-step test after real route, cache and memory accounting. Evidence: this report, `accounting.json`, `break_even.csv`, source hashes, [SCO-133](/SCO/issues/SCO-133#document-report), [SCO-143](/SCO/issues/SCO-143#document-report), [SCO-177](/SCO/issues/SCO-177). The Wiki Maintainer can file this under `/Volumes/NVM/Paperclip/knowledge/wiki/projects/tensor64/`; no wiki path was edited by this task.

Manual skill-loading receipt is in `skills_loaded.json`: all chosen SKILL.md files were readable. Loaded corpus navigation, platform overview, reference research/reference/retrieval, Tensor64 co-design/ML/training/evidence, memory-floorplan, PI, RDRAM/RI, cache coherency/cache management, RSP/SP DMA, cartridge Engram streaming, SummerCart64, physical-measurement and hardware-in-the-loop reference, plus canonical codesign-provenance/physical-evidence. The hardware-in-the-loop reference was loaded before reviewing diagnostic-console evidence; it supplied no console authority. Intentionally skipped console execution/build-loop, firmware/boot, graphics/audio, electrical Expansion Pak design, unrelated peripherals and Falcon bit-exact work because this is an analytical memory/traffic audit. No all-56 automatic skill-launch claim is made.
