# Tensor64 IFEval: third instruct SLM (Falcon) and bounded SmolLM2 trial (2026-10-15)

**Evidence:** Mac Pro MLX, original published safetensors, unchanged official Google Research IFEval strict/loose scorer pinned at `e6890f85757dd84e27ca6df2dd30651dafad28e0`. Same **120 of 541** deterministic prompts selected with seed 1996, input SHA256 `5ea672d016dfed39e8c6c5509799fa0921c20eea9b799c4ee6cfd6d217a4059a`, 195 original instruction predicates. Generation: model-native chat template, greedy, 768-token cap. **Not a vendor-equivalent full IFEval score.**

| Real BF16 instruct checkpoint | Strict prompt (all constraints) | Strict individual instruction | Loose prompt | Capped /120 | Median generated tokens |
|---|---:|---:|---:|---:|---:|
| IBM Granite 4.0-H-350M | 45.83% | 61.03% | 50.00% | 10 | 78 |
| LiquidAI LFM2.5-230M | 54.17% | **68.21%** | 58.33% | 20 | 153 |
| **Falcon-H1-Tiny-90M-Instruct** | **55.00%** | 65.13% | **59.17%** | **34** | **480** |

Falcon's strict prompt score is one additional success out of 120 relative to Liquid. Paired prompt-level bootstrap (5,000 replicates, seed 1996), Falcon minus Liquid: **+0.83 percentage points**, 95% interval **[-7.50,+9.17] pp**. Strict instruction fraction: **-3.08 pp**, 95% interval **[-9.90,+4.06] pp**. These *do not* resolve the relative instruction-following ranking. Falcon versus IBM strict prompt: +9.17 pp, 95% interval [-1.67,+20.00] pp, also inconclusive.

Falcon's **480 median output tokens and 34/120 length-capped responses** are qualitatively important. At a hypothetical 1–1.5 physical N64 tokens/sec, 480 tokens would require 320–480 seconds, *if such a checkpoint could run at that rate*, before prefill. This is not physical timing evidence. A small model can follow public, checkable formatting constraints without being a concise, factual assistant; do not use IFEval alone to select Ultra architecture, especially when previous 600-question factual scores and qualitative generations disagree.

**SmolLM2-135M-Instruct:** The same official-data invocation was voluntarily stopped after **81 of 120** prompts, with **39** generations already capped at 768 tokens. This is **INCOMPLETE_HOST_EVAL**, **not** an IFEval accuracy measurement or a score against the other three. Partial raw responses remain in private working assets. It was stopped deliberately to avoid further resource consumption and left all other agents/production processes untouched. No full/partial Smol accuracy number should enter the comparative leaderboard.

## Decision for the next increment

The scorecard needs **separate axes**: heldout English factual/reasoning correctness, checkable instruction following (IFEval and a private independent suite), brevity + early EOS at **16/32/64-token** budgets, abstention and conversation memory, quantized model fidelity, and physically measured N64 runtime/memory. Both public benchmark contamination and answer-length-driven gaming are possible, so there is no single winner. Next high-value experiments: official full 541-sample IFEval with adequate model-specific output cap when compute is free; matched few-shot MMLU/MMLU-Pro; original short-budget English factual/instruction holdout excluded from all training; then real INT4 conversion and host numeric tests before using the shared SC64 hardware. The console need not be powered on to evaluate published full-precision checkpoints.

Official source: https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval . Original full-precision weights and all per-question outputs remain private. Complementary fully measured IBM/Liquid and 768→1536-token sensitivity control: [paired120 report](2026-10-15_published_slm_ifeval_paired120_v1.md).
