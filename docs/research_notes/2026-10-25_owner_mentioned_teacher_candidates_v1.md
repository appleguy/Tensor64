# Teacher options the owner mentioned (saved 2026-10-25 8:0x PM PDT, t64-codesign)

Owner instruction (verbatim): "Make sure to save all of the options that I'm mentioning." Exact owner words for each ask are in `2026-10-25_codesign_owner_asks_exact_v1.md` (rows O11 to O13). This file keeps the options themselves, so none gets lost.

Owner rule for the tokenizer comparison (verbatim, 8:0x PM): "Please only consider rebuilt student 16K optimized for matching each specific teacher model." Every number below is therefore a rebuilt 16K student, every token a token of that one teacher (existing builder `pruned_qwen_tokenizer.build_pruned`), measured against that teacher only. Ranking documents (full text, odd source_index, 980 docs, 4.37 MB) and measurement excerpts (first KB, even source_index, 940 excerpts, 942,886 B) are disjoint. MEASURED-CPU boundary agreement and exact-string overlap; NOT probability mass and NOT student quality.

## 1. Options the owner mentioned
| Option | Link | Mentioned | Status |
|---|---|---|---|
| LFM2.5-24B-A2B-Base (xpert0 copy of LiquidAI's release; same tokenizer as LFM2.5-8B-A1B-Base) | https://huggingface.co/xpert0/LFM2.5-24B-A2B-Base | 7:3x PM | tokenizer measured; weights not fetched; not on WRX |
| Mellum2-12B-A2.5B-Base-Pretrain (same tokenizer as Mellum2 Base; code-oriented family) | https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Base-Pretrain | 7:4x PM | tokenizer measured; weights not fetched |
| Nemotron-3.5-Super-VL-120B-A12B (NVFP4 quantized, post-trained, vision-language) | https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | 7:5x PM | tokenizer fit good; NVFP4 weights downloading to Mac NVM; performance tests requested from wrx-lead and t64-training |

## 2. Rebuilt 16K student, matched to each specific teacher (held-out 940 excerpts)
| Teacher | Boundary coverage [95% CI] | Teacher kept | Exact occ | Student bytes/token | Teacher bytes/token | Ceiling (ratio) |
|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B-Base | 89.87% [89.52-90.21] | 99.89% | 91.40% | 4.2255 | 4.6966 | 0.900 |
| OLMo-Hybrid-7B | 89.77% [89.48-90.06] | 99.89% | 91.14% | 4.3350 | 4.8238 | 0.899 |
| Ling-3.0-tiny-base | 89.35% [89.01-89.66] | 99.93% | 91.05% | 4.2252 | 4.7256 | 0.894 |
| Nemotron-3.5-Lightning-30B-A3B-Base = Nemotron-3.5-Super-VL-120B-A12B (text tokenizer) | 89.12% [88.77-89.46] | 99.77% | 90.74% | 4.2067 | 4.7096 | 0.893 |
| Mellum2-12B-A2.5B | 88.41% [88.10-88.72] | 99.93% | 90.65% | 4.1121 | 4.6478 | 0.885 |
| LFM2.5-24B-A2B = LFM2.5-8B-A1B | 88.09% [87.74-88.41] | 99.67% | 89.67% | 4.2112 | 4.7648 | 0.884 |
| Gemma-4-26B-A4B | not built | n/a | n/a | n/a | n/a | n/a (SentencePiece with byte fallback; the pruned builder does not apply) |
Reading: the spread across seven teachers is 1.8 points (88.1 to 89.9); the fit does not separate them strongly. Nemotron Super VL sits 0.75 points below Qwen and 1.0 above LFM2.5. Coverage is bounded by the compression ratio (last column), and every rebuilt student reaches 99.6 to 99.9 percent of its ceiling. Result JSONs: `AI_Agent_Runtime/tmp/t64-codesign/rebuilt16k_20261025/compat_*.json`; driver scratch scripts in the session scratchpad (`prune16k_all.py`).

## 3. Nemotron 3.5 Super VL: facts and what they mean
Model card and Hub API, read 2026-10-25 (card text read to character 100,000 of 117,340):
- 120B total, 12B active; Mamba-2 and Transformer hybrid MoE with 512 routed experts per MoE layer and multi-token prediction; C-RADIO vision encoder; up to 1M context; released 10/15/2026; license OpenMDW-1.1; not gated.
- This NVFP4 repo (revision da5b2650a835292c678994a1fa3fb653250fb508) is POST-TRAINED (supervised fine-tuning, reinforcement learning, multi-teacher distillation; `enable_thinking` levels) and quantized with quantization-aware distillation from the BF16 post-trained model. 113 files, 75.06 GB (88 safetensors).
- A BASE sibling exists: `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Base-BF16` (revision 5d80455a9bf1305b898a1088f8824b02ba451c93, 88 files, 248.9 GB). Post-trained BF16: `...-VL-120B-A12B-BF16`. Drafter: `...-NVFP4-LiLiCorr`.
- Tokenizer: byte-identical `tokenizer.json` in the NVFP4 and Base-BF16 repos (sha256 d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299). Against Nemotron-3.5-Lightning-30B (sha 623c3456...): same 269,443 merges, same pre-tokenizer, normalizer, post-processor and decoder; only 12 added-token names differ (for example id 18 `<SPECIAL_18>` is `<image>`). So all Lightning fit numbers apply unchanged.
- NVFP4 inference: W4A4 on Blackwell and W4A16 on other platforms per the card; the card lists Blackwell and Hopper hardware (DGX Spark, RTX PRO 6000, H200, H100, GB200) and vLLM, SGLang, TensorRT-LLM, with llama.cpp and Unsloth as local options. The WRX80 cards (RTX 4090 and 3090) are not listed. UNTESTED here.
- Pre-training data: card states more than 20T foundation tokens (text more than 10T) and names Nemotron-CC-v2/v2.1 9.1T, Nemotron-CC-Code-v1 427.9B, Nemotron-Pretraining-Code v1 to v3 1.7T, Nemotron-CC-Math-v1 133.3B, Nemotron-Pretraining-Specialized 660.0B, Nemotron-Pretraining-Legal-v1 4.3B; many are public and linked, others are private third-party or NVIDIA-internal; a "Public Summary of Training Content" PDF is linked.

INFERENCE (not measured):
- Pre-training data availability helps: the public portion allows an item-level overlap check of our 2,499 test documents against Nemotron data (the missing proof that keeps Qwen UNCLEAN), but private portions cannot be checked, so a clean certificate stays impossible; the check measures contamination, it does not certify it. Our FineWeb-style documents come from Common Crawl, as does Nemotron-CC, so overlap is plausible and must be measured before any claim.
- Practical hurdles: (1) NVFP4 is the tuned teacher; by the standing stance (owner questions on instruction-tuned teachers, answered 4:45 PM) it belongs to a separate chat-data arm, and the matching base is the 248.9 GB BF16 repo; (2) 75 GB does not fit one 24 GB card, so a test needs expert offload to host RAM; (3) 12B active against 3 to 4B active for the other contenders means a larger forward cost per cached token; (4) NVFP4 on 4090 and 3090 goes through a weight-only fallback not listed on the card.

## 4. Performance test request (routed, GPU admission is wrx-lead's)
Owner (8:0x PM): "Download it and get some performance tests if the tokenizer fit is good." Fit is good (89.1 percent, 0.75 below Qwen). Download: started 8:01 PM to `AI_Agent_Runtime/models/nemotron-3.5-super-vl-120b-a12b-nvfp4` at the pinned revision (log `AI_Agent_Runtime/tmp/t64-codesign/nemotron35_super_download_20261025.log`). Test proposal, appended to the protocol in `2026-10-25_logit_saving_speed_and_nemotron_gate_protocol_v1.md` by reference: (a) which runtime loads NVFP4 on a 4090 and a 3090 with expert offload and the peak GPU and host memory; (b) teacher-forced scoring throughput on a fixed 64-document subset of the staged documents; (c) raw top-32 logit write proxy; label the route on every number and never compare speeds across routes. Mailed to wrx-lead and t64-training.
Owner questions with defaults (selector when the NVFP4 numbers exist): stage the 248.9 GB Base-BF16 too (default: no until NVFP4 performance is known); count Super VL as a base-teacher candidate or only as a tuned-teacher arm (default: tuned arm until the Base-BF16 is scored).
