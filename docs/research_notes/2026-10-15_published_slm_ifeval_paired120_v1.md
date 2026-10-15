# Tensor64: official Google IFEval scorer, paired published SLM checkpoints (2026-10-15)

**Evidence:** host MLX execution of original public full-precision published checkpoints, official **unmodified Google Research IFEval strict/loose scorer**. This is a **120-prompt deterministic subset** of the original 541-prompt dataset, not the vendor-reported full IFEval benchmark and not a native N64 runtime test. Run on Mac Pro while preserving active Colibri, WRX80 training, console and tape processes.

## Protocol and integrity

- Source of truth: `google-research/google-research` `instruction_following_eval`, pinned Git commit `e6890f85757dd84e27ca6df2dd30651dafad28e0`. Dataset `data/input_data.jsonl` SHA256 `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`, all **541** original unique prompts; official evaluation_main/evaluation_lib/instructions/instructions_registry/instructions_util verified against recorded hashes by the runner.
- Selected uniform deterministic `random.Random(1996).sample` of **120** original prompts, preserving source order. Selection SHA256 `5ea672d016dfed39e8c6c5509799fa0921c20eea9b799c4ee6cfd6d217a4059a`. Both models received the exact same prompts, with **195** total independently checked instruction predicates, including all nine source categories.
- IBM: `ibm-granite/granite-4.0-h-350m` at `3b17b717b8f2f5d305b0a92c1491e239aeda19c8`, BF16 checkpoint SHA256 `5e8e1b9957216467f080a186b13ef8886f23a6da273f55b8287f41de54faafc7`.
- Liquid: `LiquidAI/LFM2.5-230M` at `40cb2ad3b3044d5a41eee083a6103c8b523afa45`, BF16 checkpoint SHA256 `f630da86651136c9aee893b04b7542007e90fdd718355358e57e7ecc31517cfd`.
- Generation: MLX LM 0.32.0, official native chat template, **greedy temperature=0**, output **768 new tokens max**, ordinary model-native EOS stop. No use of answer keys in generation. Full prompt, full responses, official per-prompt results, log and source code stay in the private Tensor64 asset area, **never in Git**.
- Official-scorer **independent replay** from saved outputs was byte-identical in all four strict/loose JSONL files for IBM and Liquid (separate scorer invocations, no GPU regeneration). This checks repeatability of the exact original grading functions on this dataset.
- Scorer: Google's original `python -m instruction_following_eval.evaluation_main`, in isolated Python 3.12 environment with `absl-py==2.3.1`, `langdetect==1.0.9`, `nltk==3.9.2`, `immutabledict==4.2.2`; punkt and punkt_tab available privately. Strict means *all instructions followed without output adjustment*, loose allows original scorer's documented output-normalization variants.

## Matched results, 120 prompts / 195 instruction predicates

| Metric | IBM Granite H-350M | LiquidAI LFM2.5-230M | Liquid minus IBM |
|---|---:|---:|---:|
| Strict, all-instructions-per-prompt | 55/120 = **45.83%** | 65/120 = **54.17%** | **+8.33 pp** |
| Strict, individual instructions | 119/195 = **61.03%** | 133/195 = **68.21%** | **+7.18 pp** |
| Loose, all-instructions-per-prompt | 60/120 = **50.00%** | 70/120 = **58.33%** | **+8.33 pp** |
| Loose, individual instructions | 124/195 = **63.59%** | 139/195 = **71.28%** | **+7.69 pp** |
| Length-capped outputs at 768 tokens | **10/120 (8.33%)** | **20/120 (16.67%)** | **+8.33 pp** |

5,000-replicate, seed-1996 *paired prompt-cluster bootstrap*, Liquid minus IBM:
- **Strict prompt** +8.33 pp, 95% interval **[-0.83,+17.50] pp**. Not conventionally conclusive at 95% on this sample.
- **Strict instruction** +7.18 pp, 95% interval **[+0.50,+13.83] pp**. There are 195 correlated instruction predicates across only 120 independent prompts, so the bootstrap resamples entire prompts, not individual predicates.
- **Loose prompt** +8.33 pp, 95% interval **[-2.50,+18.33] pp**.
- **Loose instruction** +7.69 pp, 95% interval **[+0.49,+14.95] pp**.

## Output-cap sensitivity, deterministic extension of only capped prompts

Re-decoded **only** the original length-capped responses with 1,536 rather than 768 new-token budget, on the *same exact original BF16 weights* and the same greedy decoding. The other prompt responses remain byte-identical; Google's original strict/loose scoring rules were rerun without modification. This is an **additional diagnostic arm**, not a new evaluation split or official full-sample score.

| Metric after longer-cap replay | IBM | Liquid |
|---|---:|---:|
| Strict prompt compliance | **56/120 = 46.67%** | **67/120 = 55.83%** |
| Strict instruction compliance | **120/195 = 61.54%** | **136/195 = 69.74%** |
| Loose prompt compliance | **61/120 = 50.83%** | **72/120 = 60.00%** |
| Loose instruction compliance | **125/195 = 64.10%** | **142/195 = 72.82%** |
| Still capped after 1,536 tokens | **7/120** | **9/120** |

The original 768-token results changed by just **+1 prompt for IBM and +2 prompts for LiquidAI**. The principal relative instruction-following finding remains. However, 16 outputs still reach the longer cap, so do not describe this as output-cap-free inference.

## Category contrasts (strict instruction)

| Instruction category | IBM | Liquid |
|---|---:|---:|
| Detectable format | 25/38 = 65.8% | **35/38 = 92.1%** |
| Detectable content | 6/14 = 42.9% | **13/14 = 92.9%** |
| Keywords | 26/42 = 61.9% | **30/42 = 71.4%** |
| Length constraints | 18/37 = 48.6% | 18/37 = 48.6% |
| Punctuation | **18/18 = 100.0%** | 14/18 = 77.8% |
| Language | **6/8 = 75.0%** | 3/8 = 37.5% |
| Combination | 5/13 = 38.5% | 3/13 = 23.1% |
| Change case | **11/17 = 64.7%** | 10/17 = 58.8% |
| Start/end | 4/8 = 50.0% | **7/8 = 87.5%** |

Small category denominators, especially language and start/end, preclude strong per-category architectural conclusions. **Liquid's biggest observed strengths are structured format/content constraints**; IBM leads on punctuation and language constraints in this sample.

## Critical Tensor64-specific axis: useful instructions per generated token

The median captured completion was **78 tokens for IBM** and **153 for LiquidAI** at the host 768-token cap. At the owner's N64 physical decoding target of **1.0–1.5 tokens/sec**, these correspond to roughly **52–78 seconds** versus **102–153 seconds** for a single median-length reply, before prefill overhead. These are *hypothetical response-length implications*, not achieved physical hardware latency.

Therefore, IFEval should be a **capability diagnostic, never Ultra's only optimization target**. Add an N64-oriented objective using **16/32/64-token answer budgets**: required factual content, complete formatting compliance, useful answer per token, early EOS/stop success, and abstention when uncertain. Ensure the same short-response fixtures remain excluded from training. Short-budget performance and original standard IFEval must be reported as separate scores.

## Interpretation and next steps

1. LiquidAI's better instruction compliance is directionally consistent with its own published `IFEval` emphasis; IBM's better zero-shot factual choice-text likelihood in Tensor64's prior 600-item suite remains an independently supported signal. These tasks measure different capabilities, and **do not justify one blended score**.
2. The 768-token cap was reached more often by Liquid. Keep output-censored failures visible. A deterministic targeted longer-cap replay is a useful *sensitivity check*, but cannot be silently substituted into the frozen original arm.
3. Reproduce **all 541** source prompts with a documented sufficiently high cap and exact model-native decoding settings before calling anything a full-sample score. Compare with vendor card values only when scorer version, prompt templating, generation settings, and aggregation metric are aligned.
4. Extend to Falcon and SmolLM2 on this identical selection using official native chat templates. Pure Mamba-130M is a base model without an official chat instruction format, so omitting it from chat IFEval is correct.
5. For Ultra, separately test information retrieval, calibrated abstention, conversation length, 2002-era console technical facts, and human-reviewed persona. Never put evaluation prompts into the training loop.
6. **Do not request the N64 be powered on for this particular evaluation.** IBM's original BF16 Mamba-2 recurrent state exceeds N64's 8MiB, neither IBM nor Liquid has a validated N64-native checkpoint/decoder, and their theoretical INT4 streaming floors already exceed the 1–1.5 tok/s goal. A physical console run becomes discriminative after a checkpoint-derived quantized kernel and state implementation passes host numerical checks.

## Reproduce in the authorized environment

```bash
# From canonical Mac Pro checkout on main:
.venv/bin/python experiments/open_checkpoints/run_official_ifeval_mlx_v1.py \
  --models ibm,liquid --limit 120 --seed 1996 --max-tokens 768 \
  --output-root '<NEW_PRIVATE_OUTPUT_DIR>'
.venv/bin/python experiments/open_checkpoints/analyze_ifeval_subsets_v1.py \
  --directory '<PRIVATE_RESULT_DIR>' --models liquid,ibm --output '<NEW_PRIVATE_AGGREGATE_JSON>'
.venv/bin/python -m unittest experiments.open_checkpoints.test_official_ifeval_mlx_v1
```

External source references: [Google Research IFEval official scorer/data](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval); [IBM Granite model card](https://huggingface.co/ibm-granite/granite-4.0-h-350m); [LiquidAI LFM2.5 model card](https://huggingface.co/LiquidAI/LFM2.5-230M). Original official data and scored model responses are private.
