# Ultra English/Facts: CUDA admission and externally clean SFT v4

**Date:** October 13, 2026. **Canonical checkout:** Mac Pro `main` (base: `21def0f`). **Execution:** WRX80 native Windows, CPU-only verification. No training or model inference launched.

## Ground truth and disposition

The new English/facts pretraining variants, frozen 8,192-token tokenizer, and 48-question locked evaluation fixture were re-checked. Native WRX80 independently verified every compiled file SHA for each pretraining arm:

| Arm | Train tokens | Verified binary data bytes | Receipt SHA-256 |
|---|---:|---:|---|
| Conservative | 1,107,445,087 | 3,583,464,551 | `3eba0e040a7dda108983bba79c18dd0fa8ddf84a9367d75be188c4d63001036b` |
| Refined facts | 1,220,229,201 | 3,935,635,677 | `8057f157bff7cba2a1c30b9ba3864b20abfc4baf31e1e172db8bf76e8caca7ce` |

The frozen tokenizer SHA remains `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`. No coding/programming corpus or generated persona data has been admitted.

**CUDA admission denied, correctly:** RTX 4090 WDDM reports **20,644 MiB allocated, 3,499 MiB free**. The read-only strict preflight requires at least **16,384 MiB free** and no competing trainer. Windows did not expose a CUDA training PID, but this does not identify the allocator of the 20.6 GiB or grant permission to terminate another service. E: free remains **41.43 GiB**, with **40 GiB protected**. T: free after v4 build is **16.39 GiB**, above the preflight's one-arm 8-GiB output budget plus 5-GiB reserve. Do not launch until freshly re-admitted. Never auto-stop inference, tape, N64, or other agents.

Scripts: `preflight_english_facts_cuda_v1.py` (SHA-check all source binary files; strictly block busy GPU/disk), `eval_english_facts_checkpoint_v1.py` (frozen 48 prompts, up to 128 generated tokens each, pinned temperature/seed, output full continuations with unscored human review fields). The checkpoint evaluator has not run on GPU. **No evidence yet of actual model quality improvement.**

## Real SFT heldout leakage discovered and corrected

An independent read-only audit streamed **all 366,155 original filtered source dialogues**, SHA-verified the 1.527-GB input file `af326a261a35135b5125c453abdc9ecef95481c4e72c4757f356c3ea32adfb2e`, and compared their first-user questions against 48 locked English/facts prompts `d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5`.

**One prompt was duplicated twice:** `EF128-045`, “What is the smallest prime number?” Both full records survived into the otherwise source-verified SFT **v3 training split**, totaling 644 token positions and 564 assistant supervised tokens. Their SHA-256 document hashes are:

- `225f14ce6277d26cdffaf182b56c260b93b1aa306b7724f806b6de5b034a4a92`
- `1f5e8e83f5386233d24db25b280e2b4ed3955a4eb44081cedb564ec20e3a06be`

The v3 manifest was SHA-verified as `28d171672cff2456a49d903f18ab492f57da7380727ad908b1704896453f5574`. V3 was **not modified or removed**; it is now a reproducibility baseline, **not** the preferred clean SFT for evaluating all 48 prompts.

A create-only, 6-file **SFT v4** was built on T: at:

`T:\z-scratch\t64q1\data_sft_english_ef128_disjoint_v4`

It copies all other document token bytes, assistant mask bytes, and train/val assignments without recomputing source text or changing frozen tokenizer. It removes **exactly two complete training documents**, **644 positions**, **564 assistant targets**. New counts:

- **Train:** **252,888 dialogues, 270,420,253 tokens, 236,750,963 assistant targets**
- **Validation:** **7,797 dialogues, 8,398,370 tokens, 7,368,681 assistant targets**, unchanged.
- The original external SmolTalk test exact-prompt quarantine and code-dialogue quarantine remain inherited; removing documents cannot reintroduce excluded text.
- V4 manifest SHA `a6f3c769fbbad19aa33ee77d3133d603df90b174f5f669a38a2c54a1dc407163`. **All six binary/mask/index files independently SHA-verified** after creation; exact string search of both final span indices independently confirms both leaked document SHA hashes absent.
- The isolated native Windows NumPy 1.26 / PyTorch sampler passed an actual **8 × 128** CPU batch, **781 supervised and 243 ignored target positions**. Nothing modified system/global Python packages.

These claims concern **exact normalized first-user-prompt matches** in the source dialogues and SHA-exact copied documents. The audit also found several weaker lexical candidates, which are not proof of contamination. **Semantic/paraphrase near-duplicate independence remains unproven**, and encyclopedic facts can naturally occur in pretraining. The training data is still subject to earlier heuristic code screening and source provenance caveats.

Private receipts (do not commit raw dialogues or private binary data):

- `E:\Tensor64\corpus-cache\tools\english_facts_sft_overlap_receipt_20261013_v1.json`
- `E:\Tensor64\corpus-cache\tools\english_facts_final_sft_contamination_receipt_20261013_v1.json`
- `T:\z-scratch\t64q1\data_sft_english_ef128_disjoint_v4\build_manifest.json`

Repro code: `audit_english_facts_sft_overlap_v1.py`, `trace_english_facts_sft_contamination_v1.py`, `remove_frozen_eval_sft_leaks_v4.py`. Six additional pure-CPU protocol tests pass.

## Next autonomous increments

1. Recheck WRX80 inference ownership, GPU free memory, active training queue and disk at launch. Do **not** kill any service to admit training. Only `preflight_english_facts_cuda_v1.py` passing with pinned manifest/tokenizer is sufficient for *resource admission*, not model-quality certification.
2. Pin one explicit T64CSHybrid geometry/config and all optimizer/QAT parameters, source mixture (92% general / 8% reasoning), seed 1996, **8,192 effective tokens/step** and 48-step matched canary recipe for both arms. Use bounded warmup appropriate to 48 steps; default 1,000-step warmup would undertrain the canaries. Avoid interpreting 48-step output as final model quality.
3. Enforce resume contracts covering model geometry, seed, warmup, schedule, optimizer hyperparameters, corpus SHA, and batch/accum parameters. Keep historical v8/G11 weights and unrelated queues read-only.
4. Once admitted, run one new trainer at a time. Capture throughput, peak VRAM, training and heldout family NLL, router/engram stats, QAT stability, **complete 128-token responses across all 48 pinned prompts**, plus instruction adherence and human factual review. Promote matched 2k/20k/80k only if gains are demonstrated. Do not promote models on loss rankings alone.
5. SFT must use **v4** instead of leaked v3; keep it separate from pretraining and deferred authored persona training. Recheck exact external-test and English/facts heldout disjointness on any future source additions.

Protected resources: production N64 hardware, tape, all inference services, active agents, checkpoints, private raw source text, and preexisting unrelated untracked `training_material/sources/nintendo_power/`.
