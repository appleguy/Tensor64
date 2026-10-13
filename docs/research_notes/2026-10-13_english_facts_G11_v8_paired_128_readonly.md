# Ultra English/Facts: verified paired G11 versus legacy v8 SFT 128-token read-only comparison

**Date:** October 13, 2026. **Execution host:** native WRX80 Windows CPU (no CUDA admission). **Source:** immutable original 8K tokenizer and two existing historical checkpoints. **No model training or service disruption.**

## Matched evaluation controls and provenance

The new `eval_english_facts_checkpoint_v2.py` independently decoded a complete **128 tokens** for each of the first two locked English/facts prompts for both checkpoints, with temperature 0.7, top-k 40, seed 1996 (per-prompt seeds 1996/2996), and exact `User: ...\nAssistant:` input formatting. The tokenizer was read directly using isolated `tokenizers==0.20.3` and SHA `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`.

- **Left: historical pretrain G11**, trained 80k steps using historical mixed sources including 2% authored persona, INT4 QAT; final checkpoint SHA `972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322`. Immutable output: `T:\z-scratch\t64q1\evals\english_facts_g11_cpu_bpe_128x2_20261013_v1\full_generations.jsonl`, SHA `cdc3f295638bb96fe730d7745d9d7d08f73b74fad5b0c0bf35c0a071ca5dfa16`.
- **Right: historical v8 2,000-step assistant-only SFT** from the exact same G11 weights; original G11 persona exposure is inherited, but the new v8 SFT training itself added no authored persona. v8 used an older, **not completely code-screened / EF128-disjoint** assistant corpus; do not confuse it with the current verified SFT v4 or a clean-data experiment. v8 final SHA `14f71b3a26eb7adb78c7f6c0b97ee819c3bfec0017cb9c76518d21c246418c09`. Immutable output: `T:\z-scratch\t64q1\evals\english_facts_historical_v8_cpu_bpe_128x2_20261013_v1\full_generations.jsonl`, SHA `64574a29b47c442797203109dfa666e62eb0d0f04ef1243b6d83eff6830eb8be`.

Both checkpoints were strictly loaded with `torch.load(weights_only=True)`, state dictionaries matched geometry exactly (24,654,336 model parameters), and INT4-QAT was enabled as recorded. Each produced exactly 256 generated tokens total across two questions. The new `compare_english_facts_generations_v1.py` independently validates SHA of *both* source receipts/output files, tokenizer and fixture identity, prompt order, generation seeds, decoding parameters and length, then refuses an automatic model promotion.

**Full pair audit:** `T:\z-scratch\t64q1\evals\paired_english_facts_G11_v8_128x2_20261013_v1.json`, SHA `2bec2cd1f6eb1421f5b795c992f4566823b1e901763c3d5c98cb1ff063a9c7c0`. The audit explicitly says `locked_full_48x128_comparison=false`, `historical_smoke_only=true`, `can_promote_model_quality=false`, with unset machine factual-review fields. Separate manual reading below is an **illustrative 2-question assessment, not a statistical model grade**.

## Full-length qualitative comparison

| Frozen question | G11 pretrain (128 tokens) | G11 + old v8 SFT (128 tokens) | Human factual reading |
|---|---|---|---|
| EF128-001: How did the Expansion Pak change N64 memory? | Starts “The Expansion Pak War (1791) was an American computer security system…” then fabricates Babbage/Einstein history | Starts “The Expansion Pak was a time of significant change over the nineteenth century…” and invents a centralized information web | **Both incorrect.** Neither says the actual 4 MiB → 8 MiB RDRAM increase or that CPU clock is unchanged |
| EF128-002: What is the difference between weather and climate? | Starts “Factcharts are charts…” and confuses it with data-visualization categories | Starts “Squood weather is a type of weather where the air is thick with the sun…” | **Both incorrect.** Neither gives the weather-short-term versus climate-long-term distinction |

The older v8 SFT checkpoint visibly changes word choice and sometimes produces smoother complete sentences, but **it does not demonstrate improved factual correctness** on these two prompts. This is exactly the failure mode the owner wishes the newly acquired English/facts corpus to address. No trainable performance gain from that corpus has been measured.

## Admission and continuation

**RTX4090 WDDM still reports 20,644 MiB allocated and 3,499 MiB free**, below 16,384 MiB safe-training admission. E: remains approximately 41.42 GiB free; T: ~16.38 GiB. No active inference, CUDA trainer, N64 or tape process was touched. No new checkpoint was written.

The matched **conservative v1 versus refined v2** no-programming pretraining comparison is configured and waiting for exclusive native CUDA resource admission. After two bounded 48-step numerical canaries, use separate matched 2k/20k trials if resources permit, then all **48×128** original factual/instruction/reasoning outputs, independent human factual review and heldout family loss before any quality promotion. The 2-question historical audit must never be substituted for the 48-question locked study.
