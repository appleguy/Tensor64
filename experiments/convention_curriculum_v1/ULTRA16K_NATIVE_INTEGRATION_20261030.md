# Native Ultra 16K SFT, EOS, assistant-mask and trainer integration

Date: 2026-10-30. Status: verified isolated native Windows CUDA integration smoke; NOT full production student training.

Paperclip source owners: SCO-295 (teacher target/data scorer) and SCO-302 (student training), both blocked on SCO-309 (curriculum/source roles). No new issue or agent was created.

## Implementation

The native 16K corpus bridge is ultra16k_native_sft_v1.py. It transforms four SHA-verified, TRAIN-only paired experimental arms into the exact existing DocumentMaskedSamplerV2 input format, under a separate private output root per arm:

- train_ultra.bin, uint16 little-endian token IDs
- train_ultra.assistant_mask.bin, uint8 mask with zeros for user and role labels; ones for assistant content and terminal EOS
- train_ultra.doc_spans.jsonl, with strict contiguous document boundaries, true assistant_target_tokens counts and source/fact-family IDs
- tokenizer.json, exact Lightning Global-mass 16K tokenizer SHA256 b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98
- native_manifest.json, which binds those files, count and provenance with SHA-256 and sets training_ready=false and external_eval_disjointness_certified=false.

The native EOS ID is 0 and PAD ID is 1. Context maximum is 256. Earlier assistant turns in a multi-turn dialogue are supervised; user turns, role labels and padding are not. Generation-prefix token IDs through the final Assistant label have their own hashes and must be reproduced exactly with generation_prefix_tokens; a different one-shot BPE encoding of concatenated text is not automatically equivalent.

Ultra16kTrainSampler verifies native bytes, tokenizer, roles, EOS, source coverage, hashes and the external approval flags before delegating to the EXISTING DocumentMaskedSamplerV2. Its batch interface matches native x/y/left training with all unlabelled targets set to -100. It refuses unapproved data unless explicitly invoked for exploratory smoke testing.

The actual integration runner is run_ultra16k_native_smoke_v1.py. It uses the canonical T64CSHybrid class, native 16384-head output logits, original assistant-only masked-next-token NLL, finite backward gradients and AdamW updates. It executes only bounded two-step smoke runs with scratch-initialized small architecture, creating a receipt but never saving a model checkpoint. Step one is normal FP; step two enables QAT.

The production train_t64cs.py v2 path remains governed by existing source-disjointness/locked evaluation admission. This smoke bridge does NOT bypass those gates or imply a full production CLI training launch is ready.

## Verified

On Mac: 32 Python unit tests passed, comprising 12 fail-closed native corruption/role/EOS/prefix cases, 6 existing reference serialization tests, 8 short-reasoning preparation tests and 6 offline HF-inventory tests.

On native Windows: 20 actual torch/numpy sampler tests passed (five per arm). They reconstructed x/y/left for sampled document windows from the exact binary files, verified no cross-document context, deterministic RNG replay, correct EOS and loss masks, and zero gradient at user/padding positions.

The same canonical T64CSHybrid and DocumentMaskedSamplerV2 source bytes were SHA256-matched between Mac and WRX80. The native WRX80 test venv on the F: volume uses Torch 2.3.1+cu121 and NumPy 1.26.4; the global Python install was untouched. GPU smoke used CUDA_VISIBLE_DEVICES=1 exclusively (physical GPU1), no heavyweight model, no interruption to GPU2 GLM.

Four CUDA smoke runs with two optimizer steps each all passed:

| Variant | Native corpus tokens | Corpus assistant/EOS labels | CUDA supervised labels sampled | CUDA EOS labels |
|---|---:|---:|---:|---:|
| Direct | 385 | 194 | 92 | 7 |
| Reason 8 | 459 | 268 | 108 | 7 |
| Reason 16 | 494 | 303 | 127 | 7 |
| Reason 30 | 557 | 366 | 149 | 7 |

Every run verified finite losses/gradients, masked-logit invariance and actual changed student model weights. The local PyTorch CUDA build warns that optimized flash attention is unavailable; this is a performance warning, not a correctness failure. The smoke measurements are NOT model-quality, student convergence or N64 token/s benchmarks.

Exact Mac private files:
- /Volumes/NVM/Tensor64-Private/working/training_panel/ultra16k_native_20261030_v3/
- /Volumes/NVM/Tensor64-Private/working/training_panel/ultra16k_native_gpu1_smoke_20261030_v1/receipts/

Native Windows isolated testing copy:
- F:\Tensor64-UltraNative16K\arms-v3\
- F:\Tensor64-UltraNative16K\receipts\cuda_*_v3.json

## Original failures found and repaired

1. Native DocumentMaskedSamplerV2 expects assistant_target_tokens in each source span. The previous reference compiler called the same count supervised_tokens. Now both names and their consistency are verified, and a real native consumer successfully opens all arms.
2. WRX80's shared Python had NumPy 2.2.3, whose ABI was incompatible with torch 2.3.1+cu121 NumPy integration. Isolated venv with NumPy 1.26.4 fixes the native conversion without changing shared packages.
3. Explicit inference-prefix token hashes now prevent a future chat-template re-encoding from silently changing student conditioning.
4. An experimental smoke cannot be accidentally promoted into an approved student training run: the data is TRAIN-only, no heldout source was read, every source/provenance residual remains recorded, and the adapter requires an explicit smoke-only opt-in.

## Remaining gates and next source owner actions

SCO-309: independent primary-source/content review for the initial eight cases and their assistant-drafted rationales, additional reviewed source/fact families, leakage and license checks. Eight cases are for implementation testing, not enough for student comparisons.

SCO-295: bind verified native assistant/EOS token positions and exact generation prefixes to the approved scorer/teacher tokenizer and projector; create real target shard receipts only after proper source/role approval. No teacher logits were created in this phase.

SCO-302: connect accepted TRAIN and source-family-disjoint evaluation roots to the production trainer, with appropriate native roles/validation, exact tokenizer, masked labels and matched supervised-token budgets across arms. Use actual GPU lease/admission. A subsequent real student checkpoint result must be measured independently and with physical N64 INT4 latency.

All existing Paperclip issue ownership, blockers, ongoing unrelated processes, repo dirty state and GPU reservations were preserved. No full production model trained or promoted.
