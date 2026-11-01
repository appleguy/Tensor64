# Post-trained first-byte prediction adapter: bounded CPU experiment

Date: 2026-11-01. Native Goal: Instruction-teacher distillation and tokenizer transfer. Slice: SCO-301. **HOST CPU only, numerical/synthetic, NOT teacher-forced post-trained weights, NOT qualified KD training.**

The previous full-16K first-hop output map is a useful inexpensive baseline, but prefix-cylinder events can overlap. An unqualified cross-tokenizer softmax target is not a true categorical next-student-token distribution when student and teacher segment differently.

This challenger uses a **disjoint 258-event next-emitted-byte partition**:
- 256 actual ByteLevel first bytes for ordinary source/student outputs.
- 1 explicitly mapped native assistant message EOT event.
- 1 unresolved event for other teacher specials, native output holes and Ultra PAD.

The source must be the **whole native teacher logits** at a verified common decoded UTF-8 byte prefix, not source topK. The CPU reference performs stable FP64 full softmax, aggregates into the common event partition, and explicitly reports/thresholds unresolved source probability. A row above default **0.5%** unresolved mass is rejected, never silently renormalized. For qualifying rows, the loss is CE against teacher's **conditional valid next-byte event**. Student normalization still includes PAD/residual, so student probability spent there is penalized. A separate exact assistant/EOT and canonical prefix alignment mask is mandatory; those are not derived from the vocab map.

**Pinned private immutable result** `/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101/firstbyte-001/AUDIT.json` SHA256 `c8fa4e9fb344dbe57968144cc0e2495ca574ae159604d0ab2b6e675edf2d9ca5`.

| Binary map | SHA256 | Partition check |
|---|---|---|
| Ultra16K to 258 events | ac89f932da0f452c5a5f177a7eb73f42c6d2d00e7cc7440c00fa64ebb40281ef | 16,384 entries, EOS0 and PAD1 distinct |
| Official post-trained Nemotron | c6e8a92647dbba53bd2d0269e10e08a31df98198ad3bdf38c156543c9df55bcb | 131,072 entries, 999 source residual |
| Official post-trained LFM 8B | 9299eb4591e64545f21782173b23d683d5ca1145121565a65de57f47c102acdd | 128,000 entries, 3,106 source residual |

The synthetic CE values 3.26394458 nats (Nemotron mock logits) and 3.97449999 nats (LFM mock logits) are **pure software verification only**; they are not teacher quality, throughput, actual retained mass or expected student improvement. All source residual logits were deliberately suppressed in this test so the synthetic rows passed the 0.5% eligibility gate; this is not representative of a real model.

**Tests:** `python -m unittest discover -s experiments/teacher_transfer_v1/tests -p 'test_instruction_posttrained_*v1.py' -v` using private `T64_INSTRUCTION_ROOT` / `T64_ULTRA_TOKENIZER` to run readback checks. **12 passed**: source token/output-width checks, 258-way probability mass conservation, context mask/threshold fail-closed, finite-difference loss gradient over grouped events, positive-target impossible-event rejection, pinned map identity/readback, and original first-hop/official chat-template audit.

**Next required owner work:** integrate actual unspeculated native post-trained teacher logit generation in SCO-295; capture the complete logit distribution at every approved assistant/EOT position; verify native chat state, source/Ultra common-prefix alignment, residual mass and model precision before compressing to the 258-way event shard. Only after a source-qualified shard passes readback, compare student CE-only vs CE+byte-event auxiliary under matched initialization/positions/quality eval in SCO-302. Any train-only Torch scatter-logsumexp consumer must be separately implemented and gradient-checked. No teacher tokenizer surgery is required by this byte-event ABI.

**Safety:** No model weights loaded, GPU touched, Runpod funds spent, or protected data accessed. Existing C2 curriculum reviewed panel is pilot-only and production training is not approved. WRX80 live 2026-11-01 01:18 PDT GPU0 22,550 MiB and GPU1 16,933 MiB used; native NVIDIA driver event 153 from Oct 31 12:07 PDT remains inside its safety window. Do not start a heavyweight teacher or displace optimizer sessions.
