# Ultra English/Facts: SFT v5 canary-only launch and dense/MoE guard verification

**Executed:** October 13, 2026. **Checkout:** Mac Pro canonical `main`, native-Windows WRX80 clean main, all work on existing data. No GPU training launched, no checkpoint rewritten, no inference or N64/tape agent interrupted.

## Actual SFT v5 launcher delivered

New opt-in `experiments/t64_quality/run_clean_english_sft_cuda_v12.py`. Historical launcher `run_clean_english_sft_cuda_v11.py` **must be treated as a deprecated v4 experimental launcher**, not EF128-exact-clean: SFT v4 retained two later-turn exact-question matches. Do not repurpose any old v10/v11 experiment name or advertise those results as heldout-clean. Their scripts and checkpoints remain preserved.

The new launcher is pinned to the **verified** successor `T:\z-scratch\t64q1\data_sft_english_ef128_disjoint_v5`, SFT manifest SHA **`807cd323a739988ed76ee2438bdf66eea0207b0a84166723bb2bb37f0b92ab70`**. It independently recomputed all **six** data-file hashes and enforced counts: **252,886 train dialogue documents / 270,419,449 tokens** and **7,797 validation dialogue documents / 8,398,370 tokens**. It also validated the full frozen-48-question compiled-subsequence audit SHA **`f32150723c65e97b3fc7a5ad3c304c0a515f51b6633a57bd3adc7868cbdc5ce5`**: 288 tested encoded variants, every compiled position in both splits scanned, exactly **zero test-question matches**.

The launch contract independently pins:
- Immutable 8K tokenizer SHA `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`.
- Frozen 48-question EF128 fixture SHA `d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5`, with Windows CRLF/LF-normalization only.
- Historical G11 80k, INT4-QAT model init SHA `972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322`.
- Generic assistant-only masked-label trainer SHA `81b646da2d35a4e368a4fa4a4187086f396e980f18b357f74e76259e526fb7b2`.
- V5 source code/programming-dialogue quarantine, external SmolTalk prompt-group exclusion, exact-first-question exclusion and exact-all-turn question screening, source and validation span metadata. These are **not** a semantic-near-duplicate certificate.

**Historical persona caveat:** The pretraining **G11 initialization checkpoint previously saw 2% authored persona material**. The *new SFT source* introduces **zero** authored persona examples. This SFT experiment is therefore a historical-init instruction-tuning probe, **not** a zero-persona-from-scratch pretraining result. Do not confuse it with the entirely fresh-seed code/persona-free English-facts conservative/refined pretraining A/B.

Unlike the old v11 launcher, v12:
1. Performs a full source and audit hash check, Windows main-only check, GPU free-memory/utilization check, E/T disk-reserve check and competing-trainer scan **before creating any output directory or loading a CUDA model**.
2. Offers `--check-only`, which reads current state and **never starts training or creates a run directory**.
3. Runs **one single 48-step** SFT canary, batch 8 × seq128 × grad accumulation 2, fixed seed 1996, original historical G11 base. No 2,000-step automatic sequel; any longer training requires separately approved frozen **48×128 full response** and factual/instruction-quality review.
4. Stores an event journal and verifies the generic trainer's completed checkpoint SHA, step/role mask/data manifest and absence of new authored persona data. Previous runs are create-only protected.

## WRX80 runtime evidence

The new Windows isolated venv `E:\Tensor64\corpus-cache\tools\english_facts_venv` passed **5 launcher tests** and then an actual `--check-only` invocation. The tool verified all six source binaries, the exact full-EF128-zero-hit receipt, frozen tokenizer, historical base checkpoint and generic trainer hashes.

**Admission denied correctly**:
- RTX 4090 WDDM **20,644 MiB used / 3,499 MiB free**, **0% instantaneous utilization**. Safe admission **requires at least 16,384 MiB free**, regardless of utilization or inability to map WDDM allocations to a specific inference process.
- E: **41.42 GiB** free, protected corpus reserve **40 GiB**. T: **15.53 GiB** free, required **13 GiB** for the one-job checkpoint allowance + emergency reserve.
- No competing CUDA trainer PID detected; inference stack/gateways remained running.
- `T:\z-scratch\t64q1\runs\persona_free_english_sft_v5_cuda_20261013_v12` **does not exist**, verified after read-only admission. No new model/checkpoint, no claims of SFT v5 factual quality.

## Dense/MoE readiness cross-check

On native Windows, **21 additional tests passed** for:
- `train_english_facts_matched_v1.py` and `matched_english_facts_cuda_v3.json`: fixed 24.65M-parameter G11-style geometry; unchanged original frozen 8K tokenizer, 92/8 general/reasoning mixture, 8192 context positions/optimizer step and seed 1996; conservative/refined fixed-data-split comparison with **identical nine SHA-pinned excluded documents** removed from eligible sampler ranges, train and validation.
- `train_moe32_english_facts_qat_cuda_v1.py`: four sparse arms E128/E256 × QAT covering the final 25%/50% of training, with 32 experts / top-2 routing, fixed data source, seed and 8192 context positions/step. All use the same refined-audit exclusion-aware sampler, are restricted to bounded canaries, and **require a separately human-reviewed dense paired 48×128 quality-promotion receipt** before launching sparse training.
- `locked_eval_exclusion_sampler_v1.py`: fail-closed SHA checks, family and train/validation coverage and document-range exclusion.
- The original source binaries and all G11/v8/v9/v10/v11 checkpoints remain untouched. No native CUDA canary admitted.

## Next bounded increments

1. Keep GPU/inference ownership unchanged unless exclusive resource admission becomes possible; never reduce safety guards to fit a trainer. Recheck Windows GPU/WDDM allocations, E/T free space, competing jobs and main-only checkout before every launch.
2. When safely admitted, execute the **fresh-init, zero-persona pretraining dense conservative/refined canaries first**, with pinned exclusion-aware views, checkpoint SHA receipts and complete factual-generation outputs. Do not promote based on 48-step random-init samples or NLL alone.
3. SFT v5 canary is ready as a *separate* instruction-tuning experiment against historical G11, but the first priority for the owner's **English/factual intelligence** goal is training a clean pretraining foundation. Avoid conflating their result or creating any persona data.
4. Require human-reviewed 48×128 factual/instruction/uncertainty outputs and sane grad/QAT/router telemetry before 2k, 20k, 80k or MoE exploration. Revisit benchmark independence with source-disjoint paraphrase inspection; exact-zero does not prove semantic-zero.
5. Preserve main-only coordination; other agents own current native N64/architecture work. Do not stage unrelated untracked `training_material/sources/nintendo_power/` files.
