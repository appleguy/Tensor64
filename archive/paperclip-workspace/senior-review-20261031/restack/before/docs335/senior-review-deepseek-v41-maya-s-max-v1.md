# Independent Tensor64 senior review: DeepSeek V4.1 Maya-S, Max

**Overall classification: ADVICE.** This is model-generated review, not new N64 physical measurements. PHYS/HOST/SIM describe observations *reported by the frozen packet*, ANALYTIC denotes calculations, and ADVICE denotes recommendations. Verify each underlying source before implementing.

**Provenance:** OpenCode resumed the existing 3090-origin session on RTX 4090. The 8,192-token first output segment hit a length cap; the final Max continuation finished with STOP. Those two text segments have been joined at D4, removing only the incomplete duplicated D4 prefix. No private reasoning blocks are included.

**Frozen source SHA-256:** \`4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6\`. **Frozen prompt SHA-256:** \`dde0ae24b1b836dde3a05937b0fbbe5dc2d0109322eb6c2e3f8db3573ae271fe\`.

---

# Tensor64 Independent Senior Review — ADVICE

**Reviewer artifact only.** This entire review is **ADVICE**; it is not hardware validation, a fit certificate, a training authorization, or a quality claim. Evidence below is derived from the pinned `EVIDENCE_PACKET_v1.md` (assignment-declared SHA-256 `4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6`; not recomputed here). Labels: **PHYS** = packet-reported console observation; **HOST** = packet-reported host/source/test evidence; **SIM** = simulator/emulation; **ANALYTIC** = arithmetic under stated assumptions; **ADVICE** = my recommendation. Packet reports are not upgraded to independent experiments.

## 1. Top five ranked critical-path decisions

**D1. Make per-committed-token PI byte volume the primary go/no-go, before further fit or training work. [ADVICE]**
- **Why first: [ANALYTIC]** The packet’s streamed-head scenario is **14,795,024 B/output at M=1** (packet § “Bounds that should drive decisions,” Sol_critical, SHA `043fae2e…`). At the fastest cited PI point, 19.46 MB/s, that is `14,795,024 / 19,460,000 = 0.760279 s` per output before useful compute; at 14.76 MB/s it is **1.002373 s**, leaving no budget; at the one measured isolated 64 KiB PI rung, **5.2693 MB/s**, it is **≈2.81 s/token**. The 14.8 MB scenario therefore either is not truly per-token or contradicts ≥1.0 committed token/s at recorded PI rates.
- **Smallest falsifiable experiment [ADVICE]:** On physical N64 + SC64, time contiguous PI reads of the exact candidate’s per-token streamed-head range, plus 1 MiB and 4 MiB rungs, into RDRAM with cache disabled; simultaneously instrument the exact candidate’s host-side byte counter for one committed token.
- **Expected directional signal [ANALYTIC/ADVICE]:** Viability requires measured effective PI service ≤0.75 s/token to leave ~0.25 s for compute at 1.0 token/s, i.e. ≥**19.73 MB/s** at 14,795,024 B/token; stretch 2.0 needs ≤0.5 s and ≥**29.59 MB/s**. A measured rate below ~15 MB/s or >12 MB/token is a stop signal.
- **Risk [ADVICE]:** The 64 KiB rung may underestimate large-block streaming; concurrent SP/CPU traffic may lower it. Conversely, the 14.8 MB figure may be a scenario total, not literally per token.
- **Hard stop [ADVICE]:** One ≤30-minute console session, ≤64 MiB cart reads, no training; stop on effective PI <15 MB/s or if the manifest confirms >12 MB streamed per committed token.
- **Owner/issue:** SCO-303 (memory-fit) with SCO-157 (critical path); console execution needs Tensor64 Lead/owner authorization.
- **Confidence:** High that PI bytes are binding; medium on extrapolating the isolated rate.

**D2. Freeze one exact deployment manifest and strict lifetime map for the champion shape before any timing or quality claim. [ADVICE]**
- **Why: [HOST]** No manifest was found binding the pinned champion (`d=512`, 16,384 vocab, rank-128 untied head, 5 groups × 2 physical layers, 2 loops, shared-loop KV, 10 top-1 experts/layer, expert width 640, shared FFN 704, Engram v2) to actual packed offsets, linker sections, and runtime lifetimes (packet § “Actual exporter missing,” manifest_gap, SHA `69993b14…`). The synthetic 4,901,520 B layout is explicitly not a fit proof (packet § “Synthetic MIPS layout,” linker_model, SHA `27fd9109…`).
- **Smallest falsifiable experiment [ADVICE]:** Build a source-pinned manifest with section addresses, file offsets, hashes, and read/write intervals for every live allocation, including code/data/bss/stack/heap, activations, tokenizer, Engram table, PI/SP buffers, rank head, KV, staged/undo, metadata, and SD state; fail closed at **7,597,480 B**.
- **Expected signal [ANALYTIC/ADVICE]:** Either a byte-exact map with positive margin or a named deficit. The current closest A2-anchored scenario is already **7,618,456 B**, **20,976 B over strict**, before new scratch/journal; a manifest that cannot retire that deficit is a no-go.
- **Risk [ADVICE]:** Manifest work can consume days and expose missing exporter features; that is preferable to timing an unbound image.
- **Hard stop [ADVICE]:** ≤3 host agent-days, no GPU/console; stop at the first unresolved live interval or total >7,597,480 B.
- **Owner/issue:** SCO-303 manifest adapter; SCO-133 exporter/map work.
- **Confidence:** High.

**D3. Make the Q6 production path registerable and stable at M≥2, then calibrate PI/SP/CPU overlap; do not treat the 256-sample pass as end-to-end acceptance. [ADVICE]**
- **Why: [PHYS]** The new Q6 runs report 256 samples total, zero error fields, oracle-equal hashes, identical cross-boot maps, and `DONE,ok=1,samples=128,mailbox=1` (packet § “New Q6 result, bounded precisely,” Sol_critical, SHA `043fae2e…`). **[HOST]** The saved parser is not the slice-02 receipt/Tick verifier and the receipt still says `NOT_REGISTERABLE`; the timer is a 32×512 tile, eight commands/sample, not a token time. **[PHYS/HOST]** Astra’s earlier gate reports production 32×512 A/S outputs wrong, hashes unstable at M≥2, and N correct (packet § “Astra xhigh overlap SCO-155,” Astra_overlap, SHA `faae3bcc…`); the new sampled result supersedes that for sampled correctness but does not establish production whole-model exactness.
- **Smallest falsifiable experiment [ADVICE]:** Rerun the exact production A/S outputs at M=1,2,4,8, compare every output hash against the committed oracle, repeat across two boots, and run a disjoint independent Count-tick calibration; then add PI and CPU ownership to the staged overlap harness.
- **Expected signal [ANALYTIC/ADVICE]:** Zero mismatches and worst calibrated residual <5% on the disjoint tick set; packet’s **32.4732% FAIL** is the current negative reference. M=1 A vs S is 12,474 vs 12,226 ticks (serial slightly faster); M=8 is 72,560 vs 83,519.5 (shared ~13% faster), so any shared-schedule benefit is batch-dependent, not established at the autoregressive M=1 point.
- **Risk [ADVICE]:** Sampled oracle equality can coexist with rare production divergence; timer windows exclude fixture/cache preparation and host upload/readback but include group work and final output-plane SP-DMA drains (`main_q6.c:239–245`).
- **Hard stop [ADVICE]:** ≤1 host week and ≤2 console sessions; stop on any M≥2 hash instability or calibrated residual >5%.
- **Owner/issue:** SCO-296 (simulator calibration), SCO-131 (Q6 root cause).
- **Confidence:** Medium.

**D4. Qualify teacher targets as full 16,384-way categorical distributions with exact EOS and source-family disjointness; reject first-byte cylinders unless a matched quality test proves them sufficient. [ADVICE]**
- **Why: [HOST]** The packet records only a four-prompt Qwen screen and a partial full-probability row; the full-logit target had numerical-tolerance and host-wide Maya GPU2 overlapping-admission problems, and the train-only shard remains unqualified (packet § “Invariants and grounded current status”; SCO-301 in progress, SCO-295 blocked). The freeze packet requires re-tokenizing from text with the Lightning-matched 16K tokenizer and explicitly says not to feed existing Q16 token-ID shards (packet § “16K champion freeze and fit,” champion_fit, SHA `7e1086dd…`).
- **Smallest falsifiable experiment [ADVICE]:** Build one source-family-disjoint shard; for each position aggregate all 248,320 teacher probabilities into the exact 16,384 student vocabulary, include EOS as a normal vocabulary event, and compare full-categorical KD against first-byte-cylinder and top-k baselines at matched compute and tokenizer.
- **Expected signal [ANALYTIC/ADVICE]:** Full categorical should improve held-out NLL/accuracy by a pre-registered margin—use ≥2% relative NLL as a provisional bar—and produce calibrated EOS probabilities. If it does not, the cylinder is an acceptable cheaper proxy; if it wins only on NLL but not usefulness/EOS, do not adopt it.
- **Risk [ADVICE]:** Softmax/log-sum-exp tolerance, many-to-one vocabulary aggregation, EOS masking, and source-family leakage can all create false gains.
- **Hard stop [ADVICE]:** One owner-admitted GPU job, ≤1 shard/≤20 GB tokenized, ≤8 GPU-hours; stop on tolerance >1e-5, any lockbox hit, or no pre-registered quality gain. Lockbox is never trained or scored.
- **Owner/issue:** SCO-301 with SCO-295.
- **Confidence:** Medium.

**D5. Decide whether full transactional journal/rollback can fit inside the 20,976 B deficit; if not, remove speculation/rollback from the critical path. [ADVICE]**
- **Why: [HOST]** N4 transacts only K/V rows; the ring tests are 3 passing tests plus 8 focused coordinator tests, but routes, gates, Engram history, logits, EOS, and draft state are not transacted (packet § “N4 joint K/V coordinator,” N4_state, SHA `e7f99f90…`). **[ANALYTIC]** Known staged 21,760 B + copied undo 21,760 B + metadata 8,192 B = **51,712 B**; the closest A2 scenario is already 20,976 B over strict. If those 51,712 B are not already inside A2, the conditional total is 7,670,168 B, **72,688 B over**.
- **Smallest falsifiable experiment [ADVICE]:** Extend the ring to every mutable field, run byte-exact commit/abort over synthetic transitions including rollover and partial prefixes, and measure worst-case resident bytes plus per-token journal writes.
- **Expected signal [ANALYTIC/ADVICE]:** If added state exceeds 20,976 B, speculation cannot meet strict policy without shrinking context, head, or KV; then drop it or move to a non-speculative path.
- **Risk [ADVICE]:** Full rollback may require copying large KV windows; do not assume 51,712 B is the ceiling.
- **Hard stop [ADVICE]:** ≤2 host agent-days; stop at the first non-transacted field or total >7,597,480 B.
- **Owner/issue:** N4/state_journal workstream with SCO-303 for fit.
- **Confidence:** Medium-high on the byte risk; medium on integration.

## 2. Objections to 16K MoE+Engram+rank128, and matched alternatives

**Objections.**
1. **Memory fails before unresolved allocations. [ANALYTIC]** Eight of eight scenario totals exceed 7,597,480 B; the closest is 7,618,456 B (+20,976), the 256-token single-bank case is 7,966,616 B (+369,136), and resident rankhead/double-expert 256 is 9,551,768 B (+1,954,288) (packet § “Bounds that should drive decisions”). Rank-128 reduces head bytes but does not rescue a 14.8 MB-per-token stream; Engram v2 table bytes and ten-expert routing are not fully charged.
2. **Shared-loop/speculation is a batch advantage, not a proven M=1 win. [PHYS]** Q6 medians: M=1 A 12,474 vs S 12,226 ticks (serial slightly faster); M=8 A 72,560 vs S 83,519.5 (shared ~13% faster). A/S growth is near-linear across M (roughly 1.67×, 1.82×, 1.91× for A; 1.83×, 1.91×, 1.95× for S), so batching does not yield proportional committed tokens. **[HOST]** The 1.276 target tokens/verify-step is a Dory-4B prompt-lookup replay, not student MTP acceptance and not console speed.
3. **Numerical and quality evidence is absent. [HOST]** The Q0.15 full-model check changes 3/1,110 route assignments with max dynamic-route logit difference 0.49472 versus ~0.01018 under fixed reference routes; existing parity is a fixed three-block dense path, not the champion graph. No trained 16K student with useful generation exists; one QAT step is not quality evidence. Leakage remains `UNCLEAN / owner-accepted residual risk`.
4. **Streaming economics dominate. [ANALYTIC]** At 14,795,024 B/output, measured isolated PI 5.2693 MB/s gives ≈2.81 s/token; 19.46 MB/s gives 0.760 s; 14.76 MB/s gives 1.002 s. No compute optimization can recover a 14.8 MB/token PI bill at the lower rates.

**Alternatives under matched bytes/MACs/quality. [ADVICE]**
- **Dense control:** tied-embedding dense decoder, fewer physical layers, no MoE/Engram, sized to the same 7,597,480 B envelope and matched active MACs/token. Expect fewer routing and journal fields and easier exact parity; risk is higher per-token MACs and lower capacity. **No fit or quality result exists; do not claim fit before D2.**
- **Shared-loop control:** fewer physical layers with more loops; saves resident weights but adds serial depth. Q6 M=1 A≈S means shared scheduling has no demonstrated single-token latency win; adopt only if it frees bytes without adding committed-token latency.
- **Streaming hybrid:** resident hot experts/head plus cold PI/Engram streaming; test hit rate, bytes/token, and effective PI rate. It is the only alternative that directly attacks D1, but it inherits the 14.8 MB scenario unless the manifest proves a smaller per-token set.

**Matched protocol [ADVICE]:** same 7,597,480 B policy, same active MACs/token, same tokenizer/training tokens, same source-disjoint test, and the same metric: **committed useful output tokens/s** excluding drafts, retries, padding, prompt tokens, duplicates, and host upload time. No matched run exists in the packet, so any ranking among these architectures is provisional.

## 3. Strict allocation and token-latency account

**Strict RDRAM ledger (charge every known item; leave unknowns explicit). [ANALYTIC unless labeled]**

| Item | Bytes / status |
|---|---:|
| Physical RDRAM | 8,388,608 |
| Strict policy | 7,597,480 |
| Stretch policy | 8,357,228 |
| A2 ctx128, streamed head, single bank | 7,618,456 (**+20,976 over strict**) |
| 256 streamlined single bank | 7,966,616 (**+369,136**) |
| 256 resident rankhead/double expert | 9,551,768 (**+1,954,288**) |
| Committed KV, ctx128, 20 rings × 128 rows × 136 B | 348,160 |
| INT8 KV at 256 positions | 655,360 (older fp16 fixture: 1,310,720; definitions differ) |
| Staged 8 rows/ring | 21,760 |
| Copied undo | 21,760 |
| Staged metadata | 8,192 |
| Known staged/undo/metadata subtotal | **51,712**; inclusion in A2 unresolved |
| Synthetic linker total | 4,901,520; 2,695,960 below strict, but **not fit** |
| Synthetic core stream + expert | 2,625,408 + 495,360 |
| Synthetic remaining placeholders | 1,380,880 for code/data/bss/stack/heap/framebuffer/tokenizer/activations/Engram/PI/head/SD (derived; clearly incomplete) |
| Stack/heap/data buffers | **absent/unknown**; must be charged from measured high-water |
| Full journal/rollback state | **absent**; only K/V ring tested, not routes/gates/Engram/logits/EOS |
| Cart synthetic extent incl 1 MiB USB hole | 65,294,848; +131,072 save = **65,425,920**, under 66,977,792 by 1,551,872; NOLOAD, no payload |
| SD placeholder | 433,698,816 vs 536,870,912; 103,172,096 headroom, no packed payload or latency |

**No invented fit [ADVICE]:** 7,618,456 B is already over strict, so every new scratch, journal, stack, or data buffer worsens a deficit. The synthetic 4,901,520 B number must not be presented as a deployment total; its 1,380,880 B placeholder remainder cannot cover real code, stack, activations, Engram, head, PI, and SD state credibly.

**Token latency. [ANALYTIC]**
- PI service for 14,795,024 B/output: 11.7 MB/s → 1.264532 s; 14.76 → 1.002373 s; 18.545 → 0.797790 s; 19.46 → 0.760279 s. At the measured isolated 5.2693 MB/s point → ≈2.81 s.
- CPU uncached reads at 9.98/19.18 MB/s would take 1.48/0.77 s for the same bytes; do not route per-token weights through CPU uncached memory.
- Isolated SP input at 306/375.8 MB/s would transfer 14.8 MB in ~48/39 ms, but DMEM capacity, output drains, and contention are unresolved; SP is not the proven bottleneck.
- Q6’s 32×512 tile at M=1 is 12,474 ticks ≈0.266 ms; a speculative 20 tiles/token (5 groups × 2 layers × 2 loops) is ~5.3 ms, negligible versus PI, but tiles/token is **not measured** and must not be treated as a token result.
- At 1.0 token/s, total per-token budget is 1.0 s; at 19.46 MB/s PI leaves 0.240 s for non-overlapped compute, ownership, and output. At 14.76 MB/s there is no margin. Stretch 2.0 requires ≥29.59 MB/s at this byte volume. No end-to-end total is certified.

## 4. Teacher 248,320→16K next-token distribution

**Valid full categorical targets. [ADVICE]** A target is valid only as a normalized 16,384-way distribution per position, with all 248,320 teacher probabilities aggregated through the exact tokenizer mapping. Taking the teacher argmax and mapping it to one student token is not equivalent; top-k truncation changes normalization and must be renormalized or treated as an approximation.
**First-byte cylinders. [ANALYTIC]** A first-byte target collapses tokens sharing a first byte—on average ~64 tokens per byte for a 16,384 vocabulary, non-uniform in practice—and cannot distinguish within-byte continuations, homophones, or EOS if EOS is merged. It may be a cheaper factorized target, but only a matched test can justify it.
**EOS semantics. [ADVICE]** Treat EOS as an ordinary 16,384-way event; mask all post-EOS positions; stop only on a committed EOS sample; report EOS calibration separately. Do not train a separate stop head unless an ablation beats the categorical EOS event.
**Quantization. [ADVICE]** Keep teacher probabilities/logits in float during KD; do not quantize the target before softmax/normalization; validate numerical tolerance; student int8 arithmetic is a separate deployment question. The packet’s full-logit tolerance problem is unresolved.
**Source-family leakage. [HOST]** 178 legacy train and 4 validation lockbox hits are unresolved; 297 train and 2 selection lexical candidates were excluded without independent disposition; semantic/near-duplicate and source-family scans are incomplete. Results remain `UNCLEAN`.
**Disjoint test quality. [ADVICE]** Split by source family, not randomly; report held-out NLL, top-1/top-k accuracy, EOS calibration, and a small human/usefulness panel. Never train or score lockbox. The current four-prompt screen and partial row cannot rank teacher quality.
**Stop bound for the D4 test [ADVICE]:** one qualified shard, ≤20 GB tokenized, ≤8 GPU-hours; stop on tolerance >1e-5, any lockbox hit, or failure to beat the cylinder by the pre-registered margin.

## 5. Sol/Astra: missed, contradicted, already done, and what changes the recommendation

**Already done or correctly established. [HOST/PHYS]** The Engram-v2 flag correction (`use_engram=false` is required for v2; it is not an Engram-v2 absence defect); the 256-sample Q6 oracle-equal diagnostic; the N4 K/V ring tests; the synthetic linker fail-closed layout; the conditional PI service screen; and rejection of the champion run manifest as a deployment map.
**Contradicted or overread. [ADVICE]** Astra’s “production Q6 A/S wrong” is superseded for sampled correctness by the new oracle-equal runs but remains unresolved for production acceptance—do not commission duplicate correctness captures from the stale next-action sentence. Sol’s resident-head/double-expert 256 scenario is 1,954,288 B over strict and cannot be a fit candidate. The 1.276 tokens/verify-step is not student acceptance. Shared scheduling is not an M=1 win.
**Missed. [ADVICE]** Neither prior review makes per-token PI bytes the first-class design constraint, nor requires a byte-exact manifest before timing, nor charges full journal/rollback/stack/data state, nor fully specifies EOS and source-family-disjoint categorical teacher targets.
**What new experiment changes the recommendation [ADVICE]:** a single read-only **Token Budget Probe**—exact manifest, per-committed-token PI bytes, measured effective PI bandwidth, Q6 tiles/token, and CPU/SP ownership overlap. If PI service >0.75 s/token or streamed bytes >12 MB/token, pivot to a resident dense/shared-loop control or a much smaller streamed set; if PI <0.5 s/token with compute <0.3 s, proceed to integration. A full-categorical teacher win would justify retaining the richer target; a loss would make cylinders acceptable and simplify the pipeline. Until that probe and the D2 manifest exist, the correct recommendation is: **no physical token-rate claim, no strict-fit claim, and no architecture freeze.**

**Overall confidence [ADVICE]:** high on the arithmetic and packet conflicts; medium on PI-rate extrapolation and Q6 integration; low on any quality ranking among the unqualified architectures.
