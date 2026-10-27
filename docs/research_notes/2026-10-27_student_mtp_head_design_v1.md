<!-- Luna Max desk study output (native-multi-position-study@t64), copied UNMODIFIED below this banner 2026-10-27; ANALYTIC / HOST proposals until the reviewer lane and t64-codesign verify. -->

# RESULT3 — student MTP head for the 16K rank-128 CDB3 candidate

**State:** analytical design only. No student training, teacher forward, acceptance replay, console run, or timing estimate was performed. Head and memory values below are **ANALYTIC** unless explicitly labeled **SIM-TICK / EXTRAPOLATED**. The architecture and freeze packet are still drafts; the packet says its data/leakage, replay, and launch gates are unresolved.

## Recommendation

Use a small **recursive rank-space MTP adapter** as the teacher-compatible candidate, with the existing rank-128 output factor shared across the main and future predictions. For a hidden state \(h_i\), define \(r_0=h_i A\), then predict the next two *future* tokens recursively:

- The existing main head \(r_0B\) supplies proposal \(q_{i+1}\).
- For future depth \(j=1,2\), compute \(r_j = r_{j-1}U + e(q_{i+j})C + b\), then logits \(r_jB\). During training feed the gold previous token \(y_{i+j}\); during drafting feed the preceding greedy proposal. \(A\) is \(512\times128\), \(B\) is \(128\times16{,}384\), \(U\) is \(128\times128\), and \(C\) is \(512\times128\). Tie \(U,C,b\) across the two recursive depths. Initialize \(U=I,\ C=0,\ b=0\), so both future distributions start as the existing main head and the base CE checkpoint is unchanged.

This adds **82,048 parameters / 41,536 packed bytes** for one shared \(U,C,b\) module, then reuses it twice. It needs the embedding row for the prior token at each depth. This is a deliberately small approximation of Lightning’s recursive, token-conditioned MTP path; it does not copy the teacher’s attention+MoE block. The shared-\(B\) output projection remains the dominant MTP work.

Keep a separate per-offset direct adapter as the cheap control: \(r^{(2)}=r_0U_2+b_2\), \(r^{(3)}=r_0U_3+b_3\). It adds just **17,024 bytes**, has no extra token-embedding lookup, and can test hard-label self-drafting first. It cannot consume Lightning’s teacher-forced MTP target faithfully because it has no input for the actual preceding future token. If direct hard-label heads already give enough acceptance, prefer their simpler state and cache path; only pay for the recursive arm if token conditioning or future-offset distillation improves held-out acceptance.

## Head byte and MAC budget

The draft JSON fixes \(V=16{,}384,D=512,R=128\), an untied input embedding, and the factorized output ABI. t64cs_hybrid.py:414–418,673–685 confirms the \(A,B\) factors and forward order. Its INT4 footprint is codes plus one FP16 scale per 512 parameters (:758–762). Base head: 2,162,688 parameters, 1,089,792 packed bytes, and 2,162,688 MACs for one hidden row.

All table rows are incremental to that base head, for two future predictions (offsets +2 and +3). Weight bytes assume deployed INT4+scales for matrices and FP16 for listed rank biases.

| Variant | Extra parameters | Extra packed weights | Extra MACs for +2/+3 | Notes |
|---|---:|---:|---:|---|
| Diagonal affine \(r\odot g_j+b_j\) | 512 | 1,024 B | 4,194,304 + 512 scalar ops | Smallest; little cross-rank adaptation |
| Direct rank adapters \(U_2,U_3,b_2,b_3\) | 33,024 | 17,024 B | 4,227,072 | Recommended cheap control; no token embedding input |
| Recursive shared \(U,C,b\) | 82,048 | 41,536 B | 4,358,144 | Recommended teacher-compatible candidate; two embedding-conditioned steps |
| Separate \(A_j\), shared \(B\) | 131,072 | 66,048 B | 4,325,376 | More expressive than direct \(U_j\); still no recursive token input |
| Two extra full \(A_j,B_j\) heads | 4,325,376 | 2,179,584 B | 4,325,376 | Duplicate output factors; poor memory trade |
| Two dense \(D\times V\) heads | 16,777,216 | 8,454,144 B | 16,777,216 | Reject on memory |

For the direct adapters, each step costs \(128^2 + 128V = 2{,}113{,}536\) MACs. For the recursive arm, each step costs \(128^2 + 512\cdot128 + 128V = 2{,}179{,}072\) MACs. footprint_report() on the draft architecture gives 60,489,728 base MACs/token; adding the two future heads yields 64,847,872 for the recursive variant, before omitted Engram-v2 projection and proposal/verification work. This is an **ANALYTIC** operation count, not a timing forecast. The direct arm totals 64,716,800 on the same accounting.

## Strict RDRAM screen

The policy values are physical 8 MiB (8,388,608 B), strict high-water 7,597,480 B, and exploratory stretch 8,357,228 B; the retained hot KV target is 256 tokens (n64_limits.md:7–8,21). The architecture JSON’s shared-loop KV formula is 2,560 B/token, so 256-token KV is 655,360 B and two additional proposal positions require up to 5,120 B of KV staging (t64cs_hybrid.py:794–795,824–834).

Two distinct accounting screens are useful; neither proves the exact build fits:

1. **Candidate formula components, ANALYTIC.** Running the existing footprint_report(ctx=256) formula on the exact draft JSON reports 163,840 B resident weights, 2,625,408 B core stream double buffer, 990,720 B expert double buffer, and 655,360 B hot KV: 4,435,328 B of enumerated components. It does not return an exact linker high-water. In particular, it reports 8,388,608 input-embedding parameters but does not place that untied table in its RDRAM/cart-stream sum, and its Engram-v2 report lists 524,288 projection parameters without assigning their deployed RDRAM bytes. Do not treat the arithmetic remainder to the strict cap as real headroom.
2. **Existing Tick proxy, SIM-TICK / EXTRAPOLATED sensitivity.** The 5-group ×2-loop, FFN-1344, 16K rank-128 row is 6,431,136 B (vocab_whatif_v2.csv:33), not this exact MoE+Engram-v2 architecture. The dense reference’s measured estimator gap is 671,824 B (vocab_whatif.py:72; not a universal correction). Raising its implicit 128-token KV to 256 adds 327,680 B. Applying both as a stress screen gives 7,430,640 B before MTP and temporary buffers.

For the second screen, temporary buffers assume two proposal KV positions, two BF16 hidden rows (2,048 B), two 16-bit token IDs, and one BF16 rank vector: 7,428 B for direct heads. The recursive head additionally stages two BF16 input rows (2,048 B), for 9,476 B. It can reuse the verifier’s embedding-row staging if the schedule proves their lifetimes overlap.

| Two-future head | Stress total | Margin to strict 7,597,480 B |
|---|---:|---:|
| Direct diagonal affine | 7,439,092 B | 158,388 B |
| Direct \(U_2,U_3\) | 7,455,092 B | 142,388 B |
| Recursive shared \(U,C,b\) | 7,481,652 B | 115,828 B |
| Separate \(A_2,A_3\) | 7,504,116 B | 93,364 B |
| Two full factorized copies | 9,617,652 B | exceeds strict by 2,020,172 B |

A materialized FP16 16K-logit vector would add 32,768 B per simultaneously live row; stream argmax or reuse the existing logits buffer. The recursive estimate’s ~116 KB sensitivity margin is not a pass: model-specific input-embedding placement, Engram-v2 projection, linker/runtime objects, scratch ownership, and the nontransferable estimator error remain unresolved. Exact 90M model strict fit needs its own allocator/linker map and high-water capture.

The exact JSON specifies use_engram=false because engram_v2 replaces legacy Engram; T64CSConfig asserts this (t64cs_hybrid.py:108–110,407–411). The table data are separate MicroSD storage: the current formula reports 427,824,992 deployed table bytes, 272 fetched row bytes/token, and eight lookups/token (engram_v2.py:239–262, t64cs_hybrid.py:807–862). These operations and their staging still need a real schedule.

## Training recipe and Lightning teacher limits

The freeze packet is a plan, not a frozen manifest or training authorization. Its calibration pilot is 1,526 × 131,072 = 200,015,872 student tokens/seed, with CE-only seeds 1996, 1997, and 2027 (lightning16k_freeze_packet_draft_v1.md:3,13,19–24). It also says leakage certification and data/panel freeze are on hold (:44–65). Stage A must remain evaluation-only.

1. Start from each matched rank-128 CE-only checkpoint; freeze its trunk, input embedding, and \(A,B\). Train only the selected MTP adapter on the same training replay. Do not persist hidden-state arrays: one BF16 hidden row costs 1,024 B/position (about 205 GB for the pilot); compute frozen hidden rows online or in approved batches. The existing pilot token budget is an upper bound for a future paired run, not a quality verdict.
2. For hard targets use shifted student IDs: \(y_{i+1}\) remains the CE control target; future heads receive \(y_{i+2}\) and \(y_{i+3}\). Mask document/window ends, pad, and positions after EOS. \(L=CE_1+\alpha(CE_2+CE_3)/2\). Use \(\alpha=0.1\) as the first hypothesis (the released Lightning base report gives MTP scale 0.1); do not call it a validated optimum.
3. For soft targets, add a paired **MTP-KD** arm with identical initialization, replay, optimizer, and base checkpoint. Use per-offset masks and a top-k-plus-tail projected teacher distribution only at aligned, valid rows: \(L=CE_1+\frac{\alpha}{2}\sum_{j=2}^{3}[(1-\lambda m_{i,j})CE_j+\lambda m_{i,j}KD^{MTP}_j]\). Start with \(T=1,\lambda=0.5\) as a pilot hypothesis. Set \(m_{i,3}=0\) until a second future teacher MTP output is verified; use shifted CE at that offset. Keep the top-k choice open until the projected-tail pilot, as the freeze packet requires.

The local Lightning config declares num_nextn_predict_layers: 1 and mtp_layers_block_type: [attention, moe] (models/nemotron-3.5-lightning-30b-a3b-base-bf16/config.json:43,117–120); the local safetensors index contains 270 mtp.* tensors, including mtp.layers.0 attention and mtp.layers.1 MoE components (model.safetensors.index.json weight_map). Taken with the official release note’s “2-step recursive MTP” description, this supports planning for the normal LM output plus one additional recursive future prediction, not two independent future classifiers. This is an inference from the configuration and release description; verify the admitted native forward’s actual output depth before preparing a cache.

At an aligned teacher-native row, an MTP-enabled Lightning forward can in principle supply a soft target for its extra future offset, conditioned on the ground-truth preceding future token. That conditioning is why the recursive student arm accepts teacher MTP targets more faithfully than the direct \(U_2,U_3\) arm. The signal still needs per-offset byte-boundary alignment and full-softmax projection to the student vocabulary. It cannot create a teacher state at an unaligned student boundary, provide deeper offsets than the exposed MTP stack, or be reconstructed from the present P1 top-k cache. The existing kd_cache_v1.py:98–113,106 calls model(...).logits and stores main next-token rows only; it has no MTP-logit cache path. A teacher MTP target also is not the student’s greedy target: at inference the student consumes its own proposal instead of the gold token, so acceptance replay must test that exposure mismatch.

The existing dense cache record is \(4k+3\) B/attempted position (uint16 IDs, fp16 log-probs, fp16 tail, valid byte), with k=32/64/128 = 131/259/515 B (lightning16k_cache_control_plan_v1.md:27). One additional future offset costs that many bytes; two offsets cost 262/518/1,030 B/position. At the 200,015,872-token pilot, two offsets reserve 52.404/103.608/206.016 GB decimal per seed. These are storage formulas, not measured outputs; invalid rows do not reduce dense memmaps. No new persistent cache is needed for shifted hard labels.

## Acceptance replay and Tick handoff

Use the held-out clean Stage A documents at state/zd/20261025-002612-5e70/teacher_inputs/stageA_clean/docs.jsonl; never use them for head training. For each CE-only control seed, produce its deterministic greedy trace. On the same prefixes, run MTP-CE and MTP-KD heads attached to the frozen CE checkpoint. Record per-row exact greedy agreement at offsets +2 and +3, offset +3 agreement conditional on +2 agreement, the 0/1/2-length accepted-prefix histogram, and per-document means. Proposal +1 is the existing main head and is trivially the same model’s greedy token only if the CPU and verifier arithmetic path is identical; report it separately. Compare accepted positions and the prefix histogram by seed and by document, not a single pooled percentage. Because the trunk/head are frozen, confirm main logits and base CE/BPB are unchanged. CPU agreement is a host screening result, not proof of N64 bit-exactness.

For the two future proposals, pass measured conditional \(p_2,p_3\) to acceptance_prefix_outputs; its current formula returns \(1+p_2+p_2p_3\) target-correct outputs for the modeled proposal batch (multi_position_v1.py:46–64). Keep the already-produced main offset +1 separate in the report. Do not turn this into tokens/sec: the current helper does not settle target-continuation position count, PI/CPU/SP-DMA overlap, or whole-token wall time.

Tick-ready inputs for this candidate are: \(G=5\), two physical blocks/group, two loops/group, shared FFN 704, 10 routed experts ×640 top-1, vocab 16K, \(D=512,R=128\); direct or recursive head weights/MACs; MTP depth 2; verifier batch M=2 future positions; conditional \(p_2,p_3\); 256-token hot KV (2,560 B/token); Engram-v2 geometry and SD lookups; PI mode and streamed head/embedding bytes; per-position hidden/KV/token/embedding buffers and lifetimes; RSP MAC/RSPQ count; CPU routing/argmax/commit work; SP-DMA tiles; exactness flag and evidence class. multi_position_v1.py:142–207 gives its physical single-GEMV reference sweep and analytical loop MACs, :217–258 separates cartridge loads from repeated DMA/compute, and :274–345 applies a measured marginal slope to an existing Tick row and runs only the A2+SD8 stand-in loop sweep.

Still missing for a real MTP Tick event graph: MTP proposal projection/argmax; candidate embedding row lookup (recursive arm); shared-B load/compute accounting; production-shaped M=2 target verifier with serial-oracle equality; MTP-specific RSPQ and CPU schedule; accept/reject, commit, KV rollback, and buffer-lifetime events; Engram-v2 rather than SD8 stand-in; input-embedding PI/staging; full-token continuation and CPU/PI/SP-DMA overlap; overlay/IMEM reload where changed. Current price_position_batch intentionally returns no wall time and omits CPU, PI, SP-DMA, and overlap (multi_position_v1.py:84–120). The A2 loop sweep is **SIM-TICK / EXTRAPOLATED**, not a prediction for this exact student.

## Sources and evidence

Local sources: experiments/teacher_transfer_v1/lightning16k_freeze_packet_draft_v1.md; experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json; experiments/teacher_transfer_v1/lightning16k_cache_control_plan_v1.md; experiments/teacher_transfer_v1/kd_cache_v1.py; experiments/t64_quality/t64cs_hybrid.py; experiments/t64_quality/engram_v2.py; codesign/event_sim/vocab_whatif.py; codesign/event_sim/results/vocab_whatif_v2.csv; codesign/event_sim/multi_position_v1.py; .agents/skills/t64-training-knowledge/n64_limits.md; /Volumes/NVM/AI_Agent_Runtime/models/nemotron-3.5-lightning-30b-a3b-base-bf16/config.json; its model.safetensors.index.json. Line references above point into canonical main’s current draft/source files; the lane worktree is behind those drafts and was not edited.

External primary sources checked {{d}}:
- NVIDIA NeMo’s Lightning 3.5 pretraining/release notes distinguish the released base’s frozen-backbone 100B MTP warm-up and 0.1 loss scaling from the open reference recipe’s depth-2 MTP and 0.3 scaling: https://github.com/NVIDIA-NeMo/Nemotron/blob/main/docs/nemotron/lightning35/pretrain.md.
- NVIDIA Megatron-LM’s MTP guide describes sequential future-token prediction, prior-token embedding input, shared embedding/output head, and one additional future target per MTP layer: https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/multi_token_prediction.md.
- NVIDIA’s Nemotron-H configuration defines num_nextn_predict_layers as additional MTP layers and mtp_layers_block_type as their block-type list: https://github.com/huggingface/transformers/blob/main/src/transformers/models/nemotron_h/configuration_nemotron_h.py.

**No host training/replay numbers exist in this result.** Required next evidence before adopting the head: freeze/validate the 16K replay and leakage gates; qualify the Lightning MTP-enabled forward and offset-alignment cache; run matched MTP-CE versus MTP-KD heads on CE-only controls; then add proposal and verifier events to Tick and register the M=2 physical kernel experiment before any console run.
