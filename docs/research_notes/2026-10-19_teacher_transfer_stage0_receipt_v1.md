# Teacher-transfer Stage 0 receipt (2026-10-19 23:xx PDT, Sonnet medium)

Task: `2026-10-19_sonnet_task_teacher_transfer_stage0_v1.md` (from `t64-codesign`). Labels: MEASURED-LOCAL = CPU run on the Mac this session; REPORTED = HF API/config; UNVERIFIED = not run. No GPU, no WRX80, no real-model inference, no training. `HF_HOME=/Volumes/NVM/Tensor64-Private/working/hf_cache` (3.3 GB). Data: `/Volumes/NVM/Tensor64-Private/working/teacher_transfer_v1/`.

## 1. Pins, licenses, config facts (REPORTED, HF API 2026-10-19)

| Model | Revision | License | Params | Vocab | Tied | Layers |
|---|---|---|---|---|---|---|
| Qwen/Qwen3.5-0.8B-Base | `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` | Apache-2.0 | 873,438,784 (includes ~0.2 B vision tower + MTP head) | 248,320 | yes | 24: 18 gated-DeltaNet + 6 full attention, d1024, 8 heads / 2 KV, head_dim 256 |
| Qwen/Qwen3.5-2B-Base | `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` | Apache-2.0 | 2,274,069,824 | 248,320 | yes | 24: 18 + 6, d2048, MLP 6144 |
| Qwen/Qwen3.5-4B-Base | `1001bb4d826a52d1f399e183466143f4da7b741b` | Apache-2.0 | 4,659,865,088 | 248,320 | yes | 32: 24 + 8, d2560, 16 heads / 4 KV, linear value heads 32 |
| allenai/Olmo-3-1025-7B (the "Olmo-3-7B" base; `allenai/Olmo-3-7B` does not exist) | `a81bae42db3975be1671e27b9c9a56da1a9f980f` | Apache-2.0 | 7,298,011,136 | 100,278 | no | 32 transformer layers, 24 sliding-window (4096) + 8 full, d4096 |

All Qwen3.5 sizes: `model_type qwen3_5`, class `Qwen3_5ForConditionalGeneration` (multimodal wrapper: checkpoint keys `model.language_model.*`, `model.visual.*`, plus an `mtp.*` head), `linear_conv_kernel_dim 4`, `full_attention_interval 4`, 16 linear key heads / 128 head dim, max positions 262,144. Kernels: the linear-attention layers are gated DeltaNet and need a transformers release that has `qwen3_5` plus, for speed, `flash-linear-attention` (Triton) and `causal-conv1d`; which exact versions and what the pure-torch fallback costs are UNVERIFIED (Mac transformers 4.50.3 has no `qwen3_5`, and `import transformers.models.*` is also broken in the Mac anaconda env by a scipy dlopen error). Olmo-3 needs only a recent transformers with `olmo3`, no special kernels. Downloaded: 0.8B full snapshot (weights, 1.75 GB), 2B config+tokenizer, 4B and Olmo config (Olmo also tokenizer). All three Qwen3.5 sizes share one tokenizer.json (sha256 `fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927`; 0.8B and 2B files compared byte-identical). It has an NFC normalizer; ours has none (BPB denominators use the original bytes; see `teacher_bpb.py` docstring).

## 2. Tokenized protocol sets (MEASURED-LOCAL)

Manifest: `…/teacher_transfer_v1/sets_manifest_v1.json`. Bytes/token:

| Set | Docs | Bytes | sha256 | ours 8K | Qwen3.5 | Olmo-3 |
|---|---|---|---|---|---|---|
| fineweb_edu_eval_v1 (sample-10BT rows 52000-52399; tokenizer trained on rows 0-24999, G1 train from 60000) | 400 | 1,918,118 | `f04da5c5740f…` | 3.874 | 4.569 | 4.728 |
| wikitext103_test_v1 (test lines grouped to articles) | 62 | 1,287,656 | `1b8dca896565…` | 3.641 | 4.335 | 4.453 |
| val_rescore_v1 text (seed 1996, n1024) | - | - | **NOT BUILT** | | | |

`val_rescore_v1` is blocked: it needs the G1 val shards and the run directory on WRX80, which I may not touch. `build_sets.py --val-text-jsonl` ingests it once someone produces the decoded windows (the Luna tokenizer-matched task also needs it). Wikitext note: the plan's earlier 116-doc proxy used a different grouping; this one is the full test split (62 articles, the standard count is 60 by title rule differences, not checked). The FineWeb eval set is outside the tokenizer-training and train ranges, but I could not verify overlap with the G1 *val* view (rows 50000+ per `tokenizer_data.py`), so the plan's "leakage in either direction" check still applies for that overlap.

## 3. Code (all in `experiments/teacher_transfer_v1/`, 9 CPU tests pass: `python3 -m pytest experiments/teacher_transfer_v1/tests`)

- `build_sets.py`, `tt_common.py`: set build, bytes/token, sha256.
- `teacher_bpb.py`: BPB = bits / UTF-8 bytes of the scored text; windows `bytes1024` and `stu128` (128 student tokens, boundaries from our tokenizer's offsets), each scored as `[bos]+tokens` so every byte is scored once; batch-1 CPU path and padded-batch CUDA path; tests assert exact byte tiling, equality with a manual log-softmax, batch-1 = batch-8, and a random model near log2(V).
- `subset_exact_scorer.py`: Phan-style scoring of our segmentation. Single-path likelihood only (lower bound; the full marginal and the paper body are NOT implemented/read). Handling: exact tokens map 1:1; unmapped byte-level tokens are replaced by the teacher's BPE pieces of the same bytes (bytes preserved; likelihood of a finer valid segmentation); special tokens absent from the teacher are dropped and counted. Reports exact/expanded/dropped counts, canonical vs our-segmentation BPB on identical chunks (drift ratio), restricted-8K NLL at exact positions, mass in the 8K slice and top-32 mass.
- `transfer_init.py`: bit-identical row copy for exact tokens, FVT mean-of-pieces for the rest, mean row for specials; tied/untied. Unit test: copied rows `torch.equal` and int-view identical in fp32 and bf16.

Test limits: the tiny model is a pure-torch random transformer (HF import is broken in this env), so `load_hf_causal_lm` and the Qwen3.5 path are UNTESTED. No test run touched Qwen weights except `transfer_init.py`, which read only the embedding tensor.

## 4. Real-vocab results (MEASURED-LOCAL, no model inference)

| Teacher | Exact in 8K vocab | Expanded (FVT) | Dropped/special | Token-exact on FineWeb eval | Byte-exact FineWeb | Token-exact wikitext | Byte-exact wikitext |
|---|---|---|---|---|---|---|---|
| Qwen3.5 | 7,804 (95.26%) | 387 | 1 (`<|pad|>`) | 97.93% | 98.20% | 97.04% | 97.48% |
| Olmo-3 | 7,799 (95.20%) | 393 | 0 | 98.29% | 98.26% | 97.27% | 97.52% |

(The plan's 7,803 was one lower; here `<|endoftext|>` also maps exactly.) In running text only ~2% of tokens / ~2% of bytes fall on unmapped tokens. Real slice built: `qwen35_0p8b_slice8k_v1.safetensors` (8192x1024 bf16, 16 MB, sha256 `7f2c13d2…a1c5`, report `.report.json`), `copied_bit_identical: true` against the downloaded 0.8B embedding table.

## 5. GPU run sheet

`docs/research_notes/2026-10-19_teacher_transfer_gpu_run_sheet_v1.md`. Stage 3 training step (ALM reimplementation) is not written; flagged there.

## Not done / open

- `val_rescore_v1` text set (needs WRX80 data). 2B/4B weights not downloaded (GPU host will pull). No teacher BPB numbers exist yet; nothing here says transfer quality is kept.
