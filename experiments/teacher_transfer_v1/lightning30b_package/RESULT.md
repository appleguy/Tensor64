# Pipeline engineer result: Lightning-30B WRX package

**Status: package ready for wrx-lead.** No WRX/CUDA inference, cloud or paid run was performed. No quantized Lightning file or teacher-cache production shard was generated.

## Deliverables

- Package: `experiments/teacher_transfer_v1/lightning30b_package/`
- Quant order: prior flat IQ4_NL/no-imatrix request as preflight, then MTP-free H-NL4-PROTECT, ROOM, REPAIR3. The exact PROTECT map is IQ4_NL for the 46 main routed expert tensors and BF16 catch-all for other eligible tensors.
- Private imatrix text: `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/pipeline-engineer/imatrix_training_1310720.txt`, SHA-256 `800782a1b561c6691d1e7d8d545e753e00bb34af422dccf0ff816208fa5f1d18`, 5,055,475 bytes, mode 0600.
- Private imatrix receipt: adjacent `imatrix_training_1310720.receipt.json`, SHA-256 `6fff9367be650db385c603f6c116362f2dc2422f85273f3f63a6239f353fd754`, mode 0600. The generator selected 1,310,720 student-token IDs across four training-view source groups; separate retokenization with the pinned Lightning tokenizer (SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`) measured 1,087,574 native teacher positions. The sample excludes Stage A, Stage B, the 64-document panel and locked-evaluation documents by source document SHA/ordinal. This token volume covers the proposed checkpoint ladder but does not establish per-expert coverage; all 2,944 cells still need measured counts, with at least 128 each to claim complete minimum coverage. The earlier 1,048,576-student-token file retokenized to only 871,271 native positions and is superseded, retained privately.
- MTP: pinned b11846 conversion supports `--no-mtp`; the stock main-token loader skips MTP before buffer allocation. Omission therefore saves disk, not default VRAM. The scorer's `load_mtp` override remains unverified. The estimated encoded file reduction is 834,726,400 bytes for PROTECT; actual GGUF delta and scorer memory behavior remain unmeasured.
- Quant follow-up source: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-021241-5405/turn-2.result.md`, SHA-256 `e81540bd7c2f90f1ab0a01638fe345a269189e45c7b606cd387ff67bfd1847e6`.

## Verification

- Homebrew llama.cpp 0.7.0 / ggml 0.27.0 C API build completed on the Mac.
- C++ math unit: `cache_math_test: ok` (scatter-add, tie ordering, mass conservation, drop reasons, top-k/tail normalization, gold log-prob, fp16 packing and NaN rejection).
- Tiny GGUF end-to-end test used `ggml-org/test-model-stories260K/stories260K-f32.gguf`, SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`. The isolated CPU backend produced three rows at K=32 and K=64; both independent NLL comparisons had max absolute difference `0.0` nats. Payload checks passed at 131 bytes/position (K=32) and 259 bytes/position (K=64).
- Planner / HF cache regressions: 19 passed (`test_teacher_cache_packet.py`, `test_t64_cache_hf.py`, `test_t64_cache_hf_nemotron.py`).
- Pinned P1 preparation smoke check: passed against the private Lightning map and tokenizer files; verified map SHA, tokenizer SHAs, 131,072 teacher rows, 16,384 student vocabulary, and the 16,382 exact-text subset.
- All tests ran on the Mac CPU with four threads or fewer; the passing GGUF run restricts the ggml backend loader to the CPU plugin and logs no Metal initialization.
- The PowerShell build/run wrappers were not executed on Windows in this lane. No Lightning 16K replay request is bundled because the current match plan says that record does not yet exist; do not substitute the old 8K replay records.

## Evidence boundary and incident note

Quant sizes and peak estimates in the run sheet are copied from the `DESIGN ONLY` quant-recipe report and its follow-up; they are not measured. Original report SHA-256: `45d9241316babd158aabdcabed1d168050f5ae51e7240054e88bbc433ecb59c4`. Follow-up SHA-256: `e81540bd7c2f90f1ab0a01638fe345a269189e45c7b606cd387ff67bfd1847e6`.

An early fixture attempt used Homebrew's default backend loader; despite `n_gpu_layers=0`, it initialized the bundled Metal plugin before the CPU-only guard was added. No model layers were offloaded, but backend initialization did touch Metal. That attempt failed the test and is not counted as a CPU-only pass. The final integration test used an isolated CPU backend directory and rejected Metal log lines.

## Commit and handoff

The repo's assigned lane worktree had been removed before this work resumed. The current owner instruction prohibits creating a replacement worktree, so this package and its two planner changes were prepared on canonical `main`; unrelated dirty paths were left untouched. The final completion receipt to t64-codesign carries the scoped commit SHA and this RESULT path.
