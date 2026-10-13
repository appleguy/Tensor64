# Ultra English/Facts: frozen-8K-BPE evaluator and historical G11 128-token baseline

**Date:** October 13, 2026. **Status:** Completed read-only CPU evaluator smoke on WRX80. **Training:** none launched, GPU admission remains blocked. **Source control:** Mac Pro canonical `main`.

## Executed work and verified receipts

- Installed **tokenizers 0.20.3** via pip `--no-deps` **only in the existing isolated** `E:\Tensor64\corpus-cache\tools\english_facts_venv`. Global Python, installed CUDA runtime, and active inference services were untouched; E: remains approximately **41.42 GiB free** above the protected 40 GiB floor.
- Verified that the original immutable frozen tokenizer file `E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json` has SHA-256 `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`, exactly 8192 IDs, EOS ID 0 and PAD ID 1. A byte-level English dialogue prompt round-trips without mutation using `tokenizers.Tokenizer.from_file`.
- Introduced `experiments/t64_quality/eval_english_facts_checkpoint_v2.py`, independent of Transformers and persona-evaluation imports. Loads a SHA-pinned T64CSHybrid checkpoint strictly with `weights_only=True`, preserves its recorded INT4-QAT flag, tests all 48 locked evaluation prompts only in resource-admitted **native Windows CUDA** mode (128 max new tokens), and uses a distinctly labeled CPU-only historical *smoke* mode capped at two prompts. Fixes deterministic temperature 0.7 / top-k 40 / seed 1996 with the original `User: ...\nAssistant:` prefix. Always retains complete generated continuations with immutable output hashes, without automatically claiming factual accuracy.
- Historical checkpoint: `T:\z-scratch\t64q1\runs\overnight_streamed_group_sections_20261012_v4\study80k_G11_2groups3layers2passes_f1792\final.pt`; independently verified SHA **`972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322`**, 80,000 old-data steps / 655,360,000 processed positions, **INT4 QAT enabled**, 24,654,336 model parameters. **Historical G11 was trained with 2% authored persona content. This is not a clean-data, matched-compute baseline** for the planned new arms.
- Actual **two complete 128-token CPU generations** completed in **38.8 seconds**. Full unedited tokenizations and text are in `T:\z-scratch\t64q1\evals\english_facts_g11_cpu_bpe_128x2_20261013_v1\full_generations.jsonl`; receipt at `...\receipt.json`. Independently checked output SHA-256 **`cdc3f295638bb96fe730d7745d9d7d08f73b74fad5b0c0bf35c0a071ca5dfa16`**. The earlier separately executed 16-token generation is **a deterministic text prefix** of the 128-token EF128-001 run under the same seed and decoding settings. Neither model nor tokenizer SHA changed.

## Full observed G11 answers (historical, not new training)

**EF128-001, Expansion Pak factual question.** Expected: adding the Expansion Pak raises N64 RDRAM from 4 MiB to 8 MiB and does not change the CPU clock. The full **128-token** generated answer was:

> The Expansion Pak War (1791) was an American computer security system designed to prevent a computer from functioning as intended by a human-readable interface. The first computers board were invented on the same system in the 19th century, when General Moald Einstein invented the mechanical general-purpose computer.
>
> 19th-19th century: The first compact, early compact computer was introduced by the British astronomer, Charles Babbage, in the mid-19th century. Babbage was designed by Isaac Newton and his discoveries changed

**Manual factual assessment: incorrect.** Fabricates an unrelated “Expansion Pak War,” does not describe the RDRAM memory expansion or distinguish RAM capacity from CPU frequency, and invents historical claims.

**EF128-002, weather versus climate.** Expected: weather is short-term atmospheric conditions; climate is the statistical pattern over longer periods. Full **128-token** answer:

> Factcharts are charts, which are data points that can be analyzed and used to create visual representations and summarize information. They are commonly used in data visualization to analyze and understand the temperature and atmospheric changes that occur in different states.
>
> One of the main differences between these two types of charts is their precision and the type of data they analysis. Fact-checking charts can be used to represent data in a way that makes them more accurate and reliable. The coefficient of the data, along with the quality of the analysis, can significantly impact the accuracy of

**Manual factual assessment: incorrect.** Confuses weather/climate with made-up chart categories and never identifies the short- versus long-term distinction.

**Scope of these failures:** 2/2 selected historical G11 answers are incorrect. This does not measure the pretraining quality of either English/facts v1 or refined v2; **neither has been trained yet**. The 48-prompt locked quality evaluation remains unrun and human review fields in machine receipts deliberately remain `null` until a reviewed comparison.

## Safety and next actions

The production RTX 4090 remains **20,644 MiB used / 3,499 MiB free**, below the **16,384 MiB minimum** for the separate matched-data canary and full CUDA evaluator; GPU utilization was 0% at these checks but allocation ownership is not proven. No GPU workload, training job, model checkpoint modification or inference process termination was performed.

1. Reconfirm clean Windows `main`, verified refined/conservative 1.22B/1.11B source binaries, CUDA device/process admission and E:/T: disk reserves. Do not stop other inference or use the N64 console/tape without lane ownership.
2. Run 48-step **conservative and refined canaries sequentially**, using identical G11-style 24.65M model init and pinned 92/8 general/reasoning mixture; their modest output quality cannot be used as an intelligent-model ranking.
3. Once verified, conduct independent longer paired 2k/20k studies after explicit promotion and compare complete **48×128 generated answers**, correctness, instruction adherence and honest uncertainty, not NLL alone.
4. Preserve SFT v4 source, locked EF128 48, historical G11/v8 checkpoints, all external tests, and the exclusive CUDA admission rule. Never inject authored Ultra persona or programming-language material into the new English/facts training corpus.

The two unrelated pre-existing untracked work areas on the Mac Pro (including Nintendo Power material) are intentionally untouched.
