# Official post-trained LFM Unsloth Q8_K_XL, full C1 teacher-score comparison

**2026-11-01 verified result:** A native GPU1 full-logit scorer completed 26 canonical C1 contexts, 660 teacher-forced scoring positions and the entire 128,000-class output distribution per row. Compared against existing matched official BF16 and official GGUF Q8_0 source data, the professionally published Unsloth Q8_K_XL checkpoint was modestly **closer to BF16 on mean fidelity**.

| Fidelity metric (lower is better) | Official Q8_0 | Unsloth Q8_K_XL |
|---|---:|---:|
| Mean KL(BF16 || quant) | 0.013969738668 | 0.013666463189 |
| Mean 258-event L1(BF16, quant) | 0.017225101768 | 0.016849151000 |
| Eligible <=5% EOT/unknown byte positions | 606 | 606 |

Mean KL improvement: **2.1709%**. Mean byte-event L1 improvement: **2.1826%**. Q8_K_XL has lower KL on **49.39% of individual positions**, so it is **not** uniformly better. It may reduce a minority of larger errors. These are teacher prediction fidelity observations, **not a demonstrated increase in Ultra student quality**.

## Source and actual hardware receipts

- Official post-trained teacher: LiquidAI/LFM2.5-8B-A1B, not its Base checkpoint.
- Published quantizer: Unsloth, repo unsloth/LFM2.5-8B-A1B-GGUF, revision '37563684c4a625e9958906fd924e15095cf9c896'. Source model Q8_K_XL GGUF SHA256 '3e3df81ea436475a727905f01968069f0d2b4bc361b831f10d9137b004c3c395' (full 9,340,497,504-byte file freshly checked). No ad-hoc or below-Q8 quantization.
- Native tokenizer parity versus official post-trained HF: **26/26 exact token IDs**, original private receipt SHA256 '02cbe5c2a7fb7c0812ee669d232f3697ab1a58b7334fe2ae3ff465aa3f9c0f5b'.
- Original C1 requests immutable SHA256 'ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9'; 26 contexts; 639 ordinary first-byte candidates; C1 scope **teacher scoring only**, pending global source-disjointness certification before training.
- New versioned C++ native scorer compiled with MSVC 14.44/llama.cpp b11716 and CUDA 12.x backend, unique binary SHA256 '93e1f52f334ef3699d7394cfe35cb2b31c15b66ec82d1bdd6ece6017c7292d99'. No original C++ scorer or shared system install was modified. Its in-process Python gate checks the same pinned v11 receipt/lease, changed by exactly one path and one SHA pin relative to the versioned original admission header. Build/source/receipt snapshots are in this directory.
- GPU1 RTX4090 UUID 'GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9', canonical SCO-301 holder 'SCO-301-LFMPOST-UNSLOTH-Q8XL-C1-GPU1-20261101-V11-01'. Scorer exit=0, 660 actual native full-logit rows of 128000 floats (337,920,020 bytes including header); peak observed GPU1 VRAM **9,413 MiB**; 1,370 input tokens and observed forward **1,848.4 tokens/s**. The supervisor exited successfully and CAS-released GPU1 at 2026-11-01T22:10:07Z, confirmed in the canonical lease. GPU0 DeepSeek was preserved (22,554 MiB VRAM), GPU2 was not used.
- Raw full-logit private file on WRX: 'E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8xl_run_20261101_05\T64LP001_LFM_POST_Q8XL_C1_FULL_660_F32LE.bin' SHA256 '82a16125b23ea0aa2ddd4c6047849ec236d033dfa2ec6ccedccdaf50a2718f3c'. Original private GOLD NLL SHA256 'ac535effa017a56184fb2004636d80a6a54e0a4ff62e22edcb125732f1b5a1ab'. Original supervisor exit SHA256 '0b80f475c51d45ddb75c176badc967eb025dc5f14c133a865d48a9b6f27970e'.
- Aggregate 'q8xl_q8_bf16_aggregate.json' SHA256 'd4bb18b650fe6918816fc5874d09e49bebdd4ac6cbb9fc2116c36aa3630df1f4'; all 660 vectors passed full-normalization, source/gold identity, and byte-event mass/gold NLL checks. Previously reported Q8_0 mean KL was reproduced within numerical precision.

## Interpretation, safety, next

Unsloth Q8_K_XL uses 9.34 GB versus 9.01 GB for Q8_0 and peaked at 9,413 MiB vs 9,099 MiB previously. Its 1,848 tok/s native forward measurement and Q8_0's earlier ~2,224 tok/s use different policy/time conditions, **not an authoritative matched speed comparison**. Follow-up should run a contemporaneous same-GPU, same-policy, same-content performance A/B before declaring that the small fidelity gain justifies the extra memory/cost. Compare actual student-quality outcome with matched CE controls only on approved, source-disjoint data.

The model was scored via the preserved CUDA 12.x llama.cpp backend. The separate CUDA 13.4.3 isolated hardware smoke was committed in Tensor64 'c7df3566'; the two exercises must not be combined into a claim of full-model CUDA13.4 speedup. No new paid services, no model/teacher data publication, no GPU lease bypass, and no Maya/DeepSeek process restart.

Keep the complete model weights, private 338MB logits, original per-row details, process logs and full receipts under their existing WRX folders through at least 2026-11-30. Public source/aggregate artifacts here contain no raw C1 examples or model weights.

## Same-GPU-policy native Q8_0 control, 2026-11-01 22:20Z

A further **one-pair**, non-interleaved comparison used the **same** newly compiled native v11 scorer SHA, direct SCO-301 GPU1 supervision, 450 W GPU policy SHA, source 26 contexts/660 logits and identical runtime environment and CPU threads. Both runs exited 0 and released their canonical GPU1 leases; GPU0 Maya/DeepSeek remained resident.

| SM89 GPU1 forward measure | Official Q8_0 control | Unsloth Q8_K_XL |
|---|---:|---:|
| Input tokens | 1,370 | 1,370 |
| Forward time | 0.6373579 sec | 0.7411792 sec |
| Forward tokens/sec | **2,149.4987** | 1,848.4059 |
| Peak VRAM | **9,099 MiB** | 9,413 MiB |

Q8_K_XL measured **14.0076% lower forward throughput** (16.2893% longer forward time) on this pair; there was no model loading/host IO in the reported forward interval. It is a screening result, **not** a statistically settled ABBA timing result or a full target-production rate. Prefer Q8_0 for bulk inference until an interleaved repeat and downstream matched CE/KD prove value from XL's 2.17% smaller *mean* KL.

The new Q8_0 control generated a full 337,920,020-byte T64LP001 output **byte-for-byte identical** to the original official Q8_0 source scored earlier, both SHA256 '97118609f80386510f50008ad0905efad090ad752d853275a29d076e065d7562'. That independently confirms the new source path, scorer and policy pin did not change the original official Q8_0 outputs.

- New control supervisor EXIT SHA256 '28f8c6718168e7ffb99c72b8b54fc3614fc647c4904896bdbdf61830c122'.
- One-pair aggregate 'q8_q8xl_matched_forward_aggregate.json' SHA256 'ceaf534fbc8dcfe50903d0ae221e28016d6f4faa4d03d46214d67fbbf1ad4d11'.
- Full private source records remain at 'E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8_matched_v11_20261101_06'; scripts here are the exact source-pinned generator and post-run verifier. No additional model quantization and no student training were performed.
