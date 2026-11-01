# Post-trained LFM2.5-8B-A1B: complete native GPU precision ladder and behavior evidence

**November 1, 2026; SCO-301 / SCO-295; native Mission f40a7b19-c5de-42db-b44f-091e60b48e08.** Actual post-trained model forward inference on WRX80, not Base weights. C1 source remains approved for **scoped teacher prediction/scoring only**. This is NOT training approval, student-impact or an independent held-out quality result. User explicitly authorized GPU1 RTX4090 and released GPU2 RTX3090 to the Tensor64 lane; DeepSeek on GPU0 and its host expert cache were protected throughout. New cloud spending $0.

## Immutable sources and complete identity

Official original post-trained LiquidAI/LFM2.5-8B-A1B, revision `5dd22602c2e9f6a097b1de4c4efe0658b605015c`, BF16 `model.safetensors` SHA256 `c9b9e3c4b3be50b576e6da8c02de1b4223614ffe131d812abf92bb84421f6217` (16,936,006,912 B), post-trained tokenizer SHA256 `695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41`. **All quantized models officially published in `LiquidAI/LFM2.5-8B-A1B-GGUF` revision `49c14831707011e64d70b2ebd8462ba08d608434`**; exact source hashes:

| GGUF | Size (bytes) | Exact SHA256 | HF native 26-context tokenizer parity |
|---|---:|---|---|
| Q4_K_M | 5,155,564,768 | `4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0` | 26/26 |
| Q6_K | 6,959,787,232 | `7ccf57a2d410d8822d1560a1ca10c8318f3e15d6a8f6d42d1903d58e80ea20a6` | 26/26 |
| Q8_0 | 9,010,195,680 | `33ab3b8ce6a964fb8ebac89360c9b3cf72c4fa418d5e4c0a94d46883124d5c02` | 26/26 |

Native source-approved C1 scoring input `requests.bin` SHA256 `ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9` (26 teacher-visible contexts, 1,370 input native tokens, 660 requested full vocab logit vectors of size 128,000, 639 common-boundary ordinary candidates, 21 teacher chat EOT diagnostics). Original C1 manifest SHA256 `cff97d4a5053119befe47723db1f87966ae1aaac53777fe01a864086f6d57708`; original student Ultra16K tokenizer SHA256 `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`. Native teacher-vocabulary-to-258-event grouping map SHA `9299eb4591e64545f21782173b23d683d5ca1145121565a65de57f47c102acdd`, full native FP32 log-probs softmax BEFORE projection. Source-global-disjointness absent, `accepted_for_training=false` unmodified.

## Actual supervised GPU runs and readback

Q4, Q6 and Q8 all ran on dedicated physical RTX4090 GPU1 with the existing authenticated strict SCO-301 native V10 supervisor, correct 450W policy and physical UUID, exact canonical lease CAS, signed-by-hash in-process model receipt, 10 GiB private process memory/8 GiB resident working set guard, <=2 host CPU threads and below-normal priority. All three native GGUF score jobs exited **0**, output files existed and matched original C1 source, and the exact GPU1 lease was released; no GPU0/DeepSeek process touched. BF16 ran using original pinned Hugging Face Transformers 5.20.2 on RTX3090 GPU2, strict UUID and fresh CAS lease, parent venv redirector identity, independent event gate, source/checkpoint hash, E: floor, >=48GiB free host RAM floor, and automatic release after CUDA memory returned 0. Original source row ordering and native EOT control semantics unchanged.

| Model | Full C1 rows scored | Peak GPU memory | Native engine forward read of 1,370 tokens | Source native logprobs SHA256 |
|---|---:|---:|---:|---|
| Official Q4_K_M | 660 | 5,425 MiB | 0.61238 seconds (2,237.2 tokens/s) | `e1bd6fb1616f8a8677a76a7fd5eea82e4cb36995e116a59175a3c3880b1d8593` |
| Official Q6_K | 660 | 7,143 MiB | 0.55205 seconds (2,481.6 tokens/s) | `6a094003cc0fafc346210d854f01f7cb238ef47d2e70c3a469693744beb59105` |
| Official Q8_0 | 660 | 9,099 MiB | 0.61606 seconds (2,223.8 tokens/s) | `97118609f80386510f50008ad0905efad090ad752d853275a29d076e065d7562` |
| Official BF16 | 660 | 17,408,635,904 allocated bytes (~16.21 GiB) | Transformers: 19.09 seconds including 16.03 seconds weight load | `0fcbd78a8ac1757e94161fae8ba4bf5f662cefac8bec797b0931a0745bdf44aa` |

The quantized-forward figure excludes model startup, transfer and storage. These are **single-run observations** and do not establish a statistically ranked throughput. Engine published stdout uses `T64LP001` output format (full 128k logits) with NLL sidecar and one-shot supervisor telemetry. The Q6 and Q8 output paths have a **misleading historical Q4 filename inherited from the original spec**; exact source model/checkpoint pinned in their `SEQUENCE_EXIT.json` and original model source hashes, not inferred from the output filename. Do not misidentify precision.

## Numeric fidelity to post-trained BF16

Every row's original source native gold NLL was compared independently to the saved native log-probability vector; all 660 actual native full distributions had conserved mass within preregistered tolerance. The full native BF16 distribution is the reference for **KL(BF16 || quantized)**, not KL to Ultra's categorical next-token distribution (the latter is not mathematically well-defined for overlapping BPE prefix cylinders). All 258 next-byte/EOT/special events are disjoint.

| Native full-128k precision | Mean KL to BF16 (nats) | p95 KL (nats) | Mean 258-event L1 vs BF16 | Eligible ordinary-byte targets |
|---|---:|---:|---:|---:|
| Q4_K_M | 0.104881478 | 0.334169150 | 0.048759593 | **606** |
| Q6_K | 0.027353059 | 0.102950192 | 0.025828220 | **606** |
| Q8_0 | 0.013969741 | 0.050828335 | 0.017225102 | **606** |
| BF16 | 0 | 0 | 0 | **606** |

Q6 reduces mean KL relative to Q4 by **73.92%**; Q8 reduces mean KL relative to Q4 by **86.68%**, and relative to Q6 by about **48.9%**. All precisions preserve the *same eligibility decisions* under the strict 5% native teacher EOT+unknown special mass rejection policy. Of 639 strictly aligned ordinary answer-token candidate positions, 606 qualified for byte KD (94.84%); 33 failed high special mass; the 21 teacher EOT rows remain diagnostics, not student EOS training. This says actual qualified **teacher targets** exist, but **student training authorization and measured learning dose remain blocked** pending source-role review.

Full paired statistical readback comparison manifests on private WRX:
- Q4/Q6/BF16 `F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\FULL_PRECISION_LADDER_Q4_Q6_BF16_001\MANIFEST.json`, SHA `5d0fda7ff247bb0f546a43aa258b3056635ea481d71f12d9f04c5a2b9e188443`
- Q4/Q8/BF16 analogous `FULL_PRECISION_LADDER_Q4_Q8_BF16_001\MANIFEST.json`, SHA `ca543e427b5640b9496df48c41ea921b30cfbaf1c45af53ff9e37f387c658121`.
- Real Q4 source-scoped 258 event target shard `Q4_BF16_FULL26_NATIVE_C1_COMPARISON_002\MANIFEST.json` SHA `03383424789c05ce3f69d7726a375a10bde138b838325c3572914596d7840323`. Extended common Q6/Q8 targets can be derived via published exact source maps and full-logit binary after actual eligibility verification.

## Behavior conditioning caveat

The official BF16 model generated from **eight native C1 approved source-visible prefixes**, covering six source families, at greedy temperature zero max 96 tokens. **0/8 reached native EOT**; all 8 used full 96-token budget. Receipt SHA `a3ba07ad08126d3aae318c44039d10d8e7e92244df606523b6b16f627974c3ab`. Private original UTF8 emitted text and source provenance are stored on WRX only. This is not a factual quality evaluation and no source-generated output is approved for training; posttrained LFM uses native reasoning-oriented chat template, not a fake `enable_thinking=false` switch. Follow-on bounded 256-token generation on GPU2 is underway separately to determine whether final answer/EOT appears with longer budget. Do not silently strip or discard reasoning traces from the teacher-conditioned native scoring path.

## Conclusions / falsifiable next steps

1. **Production behavior author remains OPEN** pending matched official post-trained LFM vs post-trained Nemotron native final-answer quality, factuality, style, Ultra persona compatibility, EOT, cost.
2. **For native teacher predictions Q8_0 is the leading candidate** when sufficient GPU VRAM is available: much closer to BF16 than Q4/Q6 with about 8.9 GiB peak VRAM and similar observed single-run decode; Q6_K may be more efficient and still retains 606/639 targets. Student CE vs actual soft-target experiment and source-disjoint quality must determine whether additional quant fidelity materially helps. BF16 can be a reference, not necessarily bulk predictor.
3. **Do not swap/heal teacher tokenizer now.** True official posttrained native tokenizer-to-Ultra byte-event scoring works for 606 positions in the bounded C1 panel. Separate gold-teacher completion-set auxiliary is still unproven. Student role/EOS and C1 lexical/semantic residuals must remain independently qualified. The old Base caches and unaligned BPE first-piece projections are NOT authentic post-trained teacher KD.
4. **GPU allocation:** GPU0 DeepSeek remains live and not leasable despite its canonical row historically saying `free`; GPU1 belongs to original SCO-339 CE/KD/8K selection-only quality run after this teacher work, detected with its own live canonical lease; do not displace it. GPU2 RTX3090 was physically free after BF16 complete and was being used for separate authorized Nemotron staging/behavior experiments. All GPU jobs require fresh actual UUID, driver policy, queue/PAUSE, RAM/disk and canonical lease checks; do not indefinitely reserve an idle GPU or bypass a failed gate. SCO-339 score should be the next basis for actual CE/KD quality selection and perhaps continuation student experiments.
5. **Nemotron next:** post-trained Bartowski IQ4_NL source checkpoint `bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` revision `f0eec2267ae843d9eb21ea3926ab0046da0a8628` file SHA `8dff96e952e119bf2abf4cbce9b31611afc66a0c7f4ad7ed423b54cf000384cc` was queued for WRX source staging; exact 26 native Nemotron teacher prefixes, role EOT11 and tokenizer source SHA `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7` are prepared privately on Mac Pro. **No Nemotron GPU model had loaded when this report was authored.** Verify actual full GGUF source download and 26/26 HF/GGUF native token ID parity before considering GPU2 inference, and preserve its driver/lease protections.

**Retention:** all original full 128k×660 logit binaries and native NLL plus raw C1 answers are private under the named WRX run roots; preserve through Nov30 and scientific reconciliation. The canonical Git checkout contains only source/repro helpers and aggregate source-qualification statements, not original C1 source data, user data, private models or proprietary GPU logs. No cloud spend and no physical N64 performance result in these experiments.

## Follow-on, independent final-answer length and Nemotron source qualification (11:41 PDT)

Post-trained LFM BF16 native final-answer EOT sensitivity was actually measured on the **same eight C1 accepted-for-teacher-scoring source prefixes** at a longer cap of 256 emitted tokens, greedy, no fake no-thinking mode. **2 of 8 reached native EOT (ID124900)**; mean emitted tokens **236.5**, versus prior 96-token cap 0/8 native EOT and mean96. Full output remains private; source/behavior receipt `F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\BF16-GPU2-C1-GENERATION-256-002\SCORING_OUTPUT\BEHAVIOR_MANIFEST.json` SHA256 `fcf07c01bed208e6b78ef9ba1f3b1e738965e2a4955ecd147387e6cd4832f0e7`. This is genuinely measured model termination behavior, **not factual accuracy or persona quality** and no output is an approved student target. Existing source patient data/curriculum access not changed. RTX3090 lease released after run.

Official **post-trained Nemotron 3.5 Lightning 30B-A3B** has now qualified its first *production-shaped runtime prerequisite*: pinned Bartowski `bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` revision `f0eec2267ae843d9eb21ea3926ab0046da0a8628`, `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_NL.gguf` actual byte size **18,922,489,824** and SHA256 `8dff96e952e119bf2abf4cbce9b31611afc66a0c7f4ad7ed423b54cf000384cc`, stored on WRX `F:\Tensor64-TeacherModels\Nemotron35-Lightning30B-POST-IQ4NL-bartowski-f0eec226`. Official pinned HF posttrained teacher native tokenizer SHA `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`, official native chat EOT11 distinct from model-config EOS2, `enable_thinking=false`. Mac private `c1-native-nemotron-001/requests.bin` SHA `36e75c5231d7b8edc31e7d836c7762bd4f0ec022139d3a2a2ea2d5da4e69a9c5` generated the actual native prefix strings from the same C1 approved teacher-scoring records. The original official native HF decoder round-tripped **26/26** prefix-ID sequences. WRX llama.cpp **b11716** `llama-tokenize --no-bos --ids -ngl 0` on actual post-trained IQ4_NL GGUF matched **all 26/26 identical source token-ID sequences** with zero mismatches across full template prefixes. Native parity receipt `F:\Tensor64-TeacherEval\C1-Nemotron-Posttrained-Parity-20261101\PARITY_RECEIPT.json` SHA256 `36a02d862571c618ede1f892e53d908a75116ef4f394236d0e48ac6488241a16`. This does not yet prove that the b11716 CUDA backend supports *full hybrid model inference* or genuine official posttrained Nemotron BF16 vs IQ4 full logits; scoring and quality are next.

**Resource:** GPU1 RTX4090 has a new independent SCO-339 active selection-quality lease `SCO-339-CE-KD-STAGEA-GPU1-20261101` (first observed after Q8 exited); this takes priority, do not preempt. GPU0 DeepSeek still active despite canonical GPU0 row saying free. GPU2 RTX3090 free after BF16 scoring and behavior, available only with a fresh holder-specific canonical lease/event/power/queue admission, with model weights ~18.9GB on disk and narrow 24GiB VRAM fit needing a measured feasibility gate.

