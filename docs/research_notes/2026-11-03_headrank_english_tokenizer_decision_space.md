# Tensor64 architecture decision space: output-head rank × English student tokenizer

**Date:** 2026-11-03 PST. **Classification:** candidate architecture rule + reproducible CPU-only Tick sensitivity, **not** a production freeze, actual-console result, or student-quality result. **Owner steering:** investigate the whole vocabulary/head/memory Pareto frontier; the student should generate ordinary English rather than spend scarce capacity on arbitrary multilingual output; no additional teacher tokenizer/translator on the N64.

## Decision: adopt an explicit provisional baseline

- **Provisional:** student native **V=16,384**, **r=128**, **factorized untied output head**, with a **separate V×512 input embedding** fetched on demand from SC64; current draft ABI `head_rank=128, head_tied_input=false`. This is already the drafted geometry; formalizing the study requirement is **not** freezing the model, tokenizer, KD plan or RDRAM layout.
- **Qualify against:** r96 for extreme memory cases, **r192** for a plausible quality/size trade, r256 for a higher-capacity check, and r512 dense as a quality control. Cross these with V8/12/16/24/32K and consider genuinely tied-factorized input/output, streaming vs resident heads, and partial logit reduction.
- **Do not automatically drop arbitrary UTF coverage from the active student ABI:** owner does not need arbitrary Unicode *output*, but November 2 `tokenizer_lab_v1/ON_DEVICE_TOKENIZER_ABI.md` still demands lossless arbitrary Unicode *input*. A new versioned experimental tokenizer can narrow input/output scopes with explicit tests and ownership reconciliation. Preserve native student role, BOS, EOS, EOT, Markdown, punctuation, numbers, and direct decoder.
- **Quality is an open gate:** low-rank may constrain token-score expressivity; always score a trained, comparably initialized and trained rank arm on held-out bits per original text byte (BPB), task accuracy, repetition, long words, EOS/turn transitions and packed-head parity. Prior student pre-registration proposed <0.010 BPB regression vs full dense, not a proven result.

## Why rank is material

Full: `z = W h`, W shape `V×512`. Rank r: `z = B(A h)`, A shape `r×512`, B shape `V×r`. The logits vector still has V values, but the W matrix is restricted to rank <=r, so learned distributions can lose distinctions. Inference GEMV MACs go from `V×512` to `r×(512+V)`. For V16K: full 8.389M MAC / 4,227,072 INT4+scale bytes; r128 2.163M MAC / 1,089,792 bytes, a 74.2% reduction. That gives usable N64 head capacity rather than a compulsory 16K hard limit.

The **input embedding is a separate expense unless tied**. In the current untied r128 ABI, a 16K×512 INT4 input table adds 4,227,072 **cartridge** bytes but not a V×512 resident RDRAM allocation: only selected rows need staging. Hypothetical tied low-rank input/output would remove that cart table, but input lookup would need an r→512 projection and retraining; do not count these savings or claim parity without a real implementation.

## CPU-only Tick extended rank sweep: completed, bounded

Command executed on Mac Pro using isolated `uv run --no-project --with simpy --with numpy` (not the repo's Python environment):

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
PYTHONPATH=/Volumes/NVM/AI_Coding_Projects/Tensor64 PYTHONDONTWRITEBYTECODE=1 \
uv run --no-project --with simpy --with numpy python -B \
codesign/event_sim/headrank_english_sweep_20261103.py
```

**24 simulations:** G5, R2, FFN1344, fast PI, p5_sd8_hold_steady (the old **dense** calibrated shape, **not** today's MoE+Engram champion). V8/16/24/32K × (dense, r64, r96, r128, r192, r256). Full original rank128 V16K anchor **827.127 ms/token** was reproduced exactly. The code changes only its private process's `vocab_whatif.RANK`; no frozen predictions or other source files changed. Input embeddings remain separate dense V×512 cart tables.

| Vocabulary | Head | Tick ms/token | Head resident bytes | RDRAM estimate | RDRAM + known 671,824 B miss |
|---|---|---:|---:|---:|---:|
| 16K | dense 512 | 873.864 | 4,227,072 | 9,568,416 | 10,240,240 |
| 16K | rank 96 | 823.035 | 817,344 | 6,158,688 | 6,830,512 |
| 16K | **rank 128** | **827.127** | **1,089,792** | **6,431,136** | **7,102,960** |
| 16K | rank 192 | 835.311 | 1,634,688 | 6,976,032 | 7,647,856 |
| 16K | rank 256 | 843.425 | 2,179,584 | 7,520,928 | 8,192,752 |
| 24K | rank 128 | 841.146 | 1,618,176 | 6,959,520 | 7,631,344 |
| 32K | rank 96 | 847.105 | 1,609,920 | 6,951,264 | 7,623,088 |
| 32K | **rank 128** | **855.123** | **2,146,560** | **7,487,904** | **8,159,728** |
| 32K | rank 192 | 871.118 | 3,219,840 | 8,561,184 | 9,233,008 |
| 32K | dense 512 | 949.188 | 8,454,144 | 13,795,488 | 14,467,312 |

**Caution on accuracy:** The measured 8K/12K/16K physical head probes ground *relative* rank128 and dense throughput and V-linearity, but these predictions are Tick counterfactuals. Ranks other than 128 assume RSP throughput scales exactly with MACs, and reuse the measured r128 0.141 ms requant term without physical confirmation. V24/32K goes beyond actual head-probe vocabulary range; input/output tying, streaming placement, CPU vector-argmax and actual full-model peak are NOT simulated. The preexisting 671,824 B observed estimator underestimate is a sensitivity bound, not a guaranteed general correction.

**Physical tiers:** Expansion Pak 8,388,608 B; SOL5 historical strict high-water criterion 7,597,480 B; owner-approved stretch 8,357,228 B. In this **non-champion** shape, the adjusted 32K/r128 counterfactual is under stretch by 197,500 B but over strict by 562,248 B, i.e. *fragile*, not accepted for hardware. The adjusted 16K/r192 is over strict by 50,376 B yet under stretch. **Do not turn these Tick outcomes into the SCO-303 champion-layout disposition.**

**Bandwidth trade:** 32K/r128 (855.123 ms) is 3.385% slower per generated token than 16K/r128 (827.127 ms). To win generated bytes/sec, a real 32K tokenizer must achieve >**3.385% more bytes per token**, net of encoder and memory/quality differences. This threshold is arithmetic, not evidence 32K achieves it. Comparing raw tokens/sec between tokenizers is invalid without bytes/token. Head+logits-tail stage proxy is ~3.9% of total wall for 16K/r128, ~7.5% for 32K/r128, but the actual champion needs its own measured stage trace.

**Reproduction receipts:**
- Tracked script: `codesign/event_sim/headrank_english_sweep_20261103.py` (byte-identical to the original scratch script); scratch script path: `/Volumes/NVM/AI_Agent_Runtime/tmp/tensor64-headrank-20261103/head_rank_sweep.py`
- Full 24-row results: `headrank_sweep_v1.csv`, SHA256 **81e7c83fe821611cae7551b1eccac00d65e43d43ac6f3ea7f1fd255a6a890576**
- Source hashes + explicit extrapolation warnings: `headrank_manifest_v1.json`, SHA256 **4df1c3c39e27560ee6f2a82ceb666d42eeffb419ddd55ca25feec9bc6967a9de**
- Completion marker: `COMPLETED.txt`
- These are scratch artifacts, retained through the decision review and retired only after their receipts are integrated into the accepted architecture study.

## English tokenizer strategy: coupled with rank and final-text throughput

**Why not copy an arbitrary tiny model tokenizer?** Public `roneneldan/TinyStories-1M` uses GPT-2 50,257 tokens; `HuggingFaceTB/SmolLM2-135M` uses 49,152 tied tokens; `facebook/MobileLLM-125M` uses 32,000 shared-embedding tokens. A targeted BabyLM study used 8K for TinyStories and 16K for BabyLM; other small-scale BabyLM experiments tested 2K/4K/8K. The literature's size law is conditioned on training FLOPs, model capacity and corpus. Those vocab sizes are not direct N64 evidence.

**Preferred process:** keep current Lightning-derived `Global-mass 16K` as incumbent, then compare 8/12/24/32K *teacher-subset BPE* against independently learned **English-domain native BPE** (unigram only if the N64 encoder cost is competitive). The current 16K teacher-derived candidate achieved 4.213646 UTF-8 bytes per non-special token on eligible training data, 91.084% pooled aligned rows and 93.386% selected teacher-token occurrence share in the pinned run; this is train-only tokenizer evidence, **not** quality nor leakage clearance.

Optimize allocation using representative rights-eligible English dialogue, factual explanatory prose, names, numbers, and short answers, plus required simple Markdown/control tokens. Leading-space conventions and morphology matter; raw 7-bit ASCII limits can reduce vocabulary consumption by only ~128 IDs compared with 256 byte bases (<0.8% of 16K), so do not break valuable input behavior for that small saving without a measured win. English-only value mostly arises from how **thousands of merges** are selected and how training data is curated, not the first 128 alphabet rows. No N64 teacher tokenizer, translator weights, alias maps, or external EOS conversion.

Use the same shared original-byte spans, held-out domain slices and source-disjoint checks for tokenizer comparisons. Report median/p95 chars and bytes per student token, named-entity/number/format decomposition, control-stop correctness, decoder+encoder ROM/CPU cost, actual RDRAM, and the **break-even bytes/token gain** for each model-head choice. After safe GPU lease and data gate only, compare trained BPB and usable text output at equal raw bytes/compute, same student ID and input embeddings. Do not assume teacher alignment equals model competence.

## Decision gates, actual ownership and next experiments

1. **Keep** 16K/r128 untied as incumbent for existing student work. Rank 192 is the most informative quality challenger: +8.184 Tick ms/token and +544,896 B head vs rank128 in the calibrated synthetic shape; it may or may not win model quality.
2. **Measure** the *real* current MoE+Engram champion with head rank alternatives, including FFN/expert staging, active KV context, SC64 debug/save windows and actual linker high-water; SCO-303 already owns this physical integration path. No new SC64 capture without that issue's lock and access.
3. **Test** native English tokenizer 8/12/16/24/32K on matched text and break-even bytes/sec; record whether approximate teacher-subset alignment remains sufficient for source-disjoint KD. Fallback inputs, special tokens, stop boundaries and exact byte decoder are part of an explicit candidate ABI.
4. **Quality ablate** ranks 96/128/192/256/full dense on the *same student body, initialization protocol, bytes, epochs and packed inference kernel* once existing SCO-396 teacher/student data and GPU gates authorize a matched trial.
5. **Exit:** a versioned Pareto matrix with explicitly separated PHYS/SIM/HOST/ANALYTIC/BLOCKED rows; an evidence-backed owner decision, not a rank hardcode. Use the separate handoff `missions/headrank-english-tokenizer-20261103/HANDOFF.md` to launch the follow-on investigation.

### Primary/near-primary public external references (read-only)
- GPT-Neo TinyStories-1M config: https://huggingface.co/roneneldan/TinyStories-1M/blob/main/config.json
- SmolLM2-135M config: https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json
- Meta MobileLLM model: https://huggingface.co/facebook/MobileLLM-125M
- BabyLM tokenizer experiments: https://openreview.net/pdf?id=putz3ezpMa
- Vocabulary scaling laws, NeurIPS 2024: https://proceedings.neurips.cc/paper_files/paper/2024/hash/cf5a019ae9c11b4be88213ce3f85d85c-Abstract-Conference.html
