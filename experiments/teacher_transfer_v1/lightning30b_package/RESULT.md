# Pipeline engineer result: Lightning-30B WRX package

**Status: package ready for wrx-lead.** No WRX/CUDA inference, cloud or paid run was performed. No quantized Lightning file or teacher-cache production shard was generated.

## Deliverables

- Package: `experiments/teacher_transfer_v1/lightning30b_package/`
- Quant order: prior flat IQ4_NL/no-imatrix request as preflight, then MTP-free H-NL4-PROTECT, ROOM, REPAIR3. The exact PROTECT map is IQ4_NL for the 46 main routed expert tensors and BF16 catch-all for other eligible tensors.
- Private imatrix text: `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/pipeline-engineer/imatrix_training_1310720.txt`, SHA-256 `800782a1b561c6691d1e7d8d545e753e00bb34af422dccf0ff816208fa5f1d18`, 5,055,475 bytes, mode 0600.
- Private imatrix receipt: adjacent `imatrix_training_1310720.receipt.json`, SHA-256 `6fff9367be650db385c603f6c116362f2dc2422f85273f3f63a6239f353fd754`, mode 0600. The generator selected 1,310,720 student-token IDs across four training-view source groups; separate retokenization with the pinned Lightning tokenizer (SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`) measured 1,087,574 native teacher positions. The sample excludes Stage A, Stage B, the 64-document panel and locked-evaluation documents by source document SHA/ordinal. This token volume covers the proposed checkpoint ladder but does not establish per-expert coverage; all 2,944 cells still need measured counts, with at least 128 each to claim complete minimum coverage. The earlier 1,048,576-student-token file retokenized to only 871,271 native positions and is superseded, retained privately.
- MTP: pinned b11846 conversion supports `--no-mtp`; the stock main-token loader skips MTP before buffer allocation. Omission therefore saves disk, not default VRAM. The scorer's `load_mtp` override remains unverified. The estimated encoded file reduction is 834,726,400 bytes for PROTECT; actual GGUF delta and scorer memory behavior remain unmeasured.
- Quant follow-up source: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-021241-5405/turn-2.result.md`, SHA-256 `e81540bd7c2f90f1ab0a01638fe345a269189e45c7b606cd387ff67bfd1847e6`.

## Latest codesign correction

The follow-up from `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-030139-a47c/teacher_match_followup.md` (sections B and E) is incorporated. Each aligned row now carries the full fp32 conditional `q` vector in the optional phase-2 `T64QF001` file; distinct raw projectable mass `M` and exact 16K-subset mass `Z`; `S_k` and `R_k` for K=32/64/128; native EOS/control/special mass; projected `q(gold_student_id)`; teacher-native gold-token log-probability; boundary-token probability; and per-reason dropped mass. The verifier recomputes S/R from full q and confirms replayed top-k IDs, each fp16 log-probability and tail against that q. Full teacher logits remain transient in the writer.

Cache rows continue to come from `teacher_cache_packet.py`: it retokenizes the complete UTF-8 block with the native teacher tokenizer, verifies byte round-trip, and accepts a student label only at a shared cumulative byte end. It does not use `kd_cache_v1.py`'s student-token expansion or expansion-based validity logic. The input request format is now `T64RQ002`/v2 and carries both teacher and student gold IDs.

The run sheet now makes the teacher-GPU sequence explicit: (1) fit and quant fidelity, (2) full projection/alignment/target fidelity on disjoint windows, (3) end-to-end economics and ALM gradient ratios. The order is an admission gate; none of those teacher-GPU phases has run in this lane.

## Reviewer follow-up

The reviewer report `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/reviewer/RESULT.md` identified a missing replay check and writer overwrite behavior in commit `95282395`. `verify_cache_replay` now requires the full-q file and compares every stored fp16 log-probability to `log(q[id])` within `max(1e-5, abs(log(q[id]))/1024)` nats. The tiny integration includes a mass-preserving two-slot corruption and asserts rejection. The C++ writer now refuses existing cache, sidecar or full-q paths before it opens any output; direct-writer negative checks assert sentinel contents survive.

Alignment reference: the fixed 64-document panel has 85,418 aligned student-token ends out of 99,879, or 14.4785% unaligned (14.48%). This is a panel-specific HOST tokenization result, not a whole-mix estimate; measure each admitted window/domain. Source: [Lightning teacher-match plan](../../../docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md).

## Verification

- Homebrew llama.cpp 0.7.0 / ggml 0.27.0 C API build completed on the Mac.
- C++ math unit: `cache_math_test: ok` (scatter-add, tie ordering, mass conservation, drop reasons, top-k/tail normalization, gold log-prob, fp16 packing and NaN rejection).
- Tiny GGUF end-to-end test used `ggml-org/test-model-stories260K/stories260K-f32.gguf`, SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`. The isolated CPU backend produced three rows at K=32 and K=64; both independent NLL comparisons had max absolute difference `0.0` nats. Payload checks passed at 131 bytes/position (K=32) and 259 bytes/position (K=64).
- Planner / HF cache regressions: 19 passed (`test_teacher_cache_packet.py`, `test_t64_cache_hf.py`, `test_t64_cache_hf_nemotron.py`).
- Pinned P1 preparation smoke check: passed against the private Lightning map and tokenizer files; verified map SHA, tokenizer SHAs, 131,072 teacher rows, 16,384 student vocabulary, and the 16,382 exact-text subset.
- All tests ran on the Mac CPU with four threads or fewer; the passing GGUF run restricts the ggml backend loader to the CPU plugin and logs no Metal initialization.
- The PowerShell build/run wrappers were not executed on Windows in this lane. No Lightning 16K replay request is bundled because the current match plan says that record does not yet exist; do not substitute the old 8K replay records.
- Follow-up CPU verification: the cache tools rebuilt; `cache_math_test` passed; the tiny GGUF K=32/K=64/K=128 integration passed with full-q/top-k/per-slot-logp/tail replay checks and zero max absolute native gold-NLL difference over three rows per K. Payload checks passed at 131/259/515 bytes per row. The mass-preserving corrupted-logp negative case was rejected. Direct writer refusal checks preserved pre-existing cache, sidecar and full-q sentinels. The request writer's `T64RQ002`/v2 round-trip retained both gold IDs. The eight planner tests passed with an import-only PyTorch shim (no Torch operations). Pytest 9.1.1 was installed into the shared NVM `t64-lightning-p1` venv from official PyPI per code-lang. The full HF cache tests could not be collected because no available Python environment has PyTorch; no Torch dependency was installed.

## Evidence boundary and incident note

Quant sizes and peak estimates in the run sheet are copied from the `DESIGN ONLY` quant-recipe report and its follow-up; they are not measured. Original report SHA-256: `45d9241316babd158aabdcabed1d168050f5ae51e7240054e88bbc433ecb59c4`. Follow-up SHA-256: `e81540bd7c2f90f1ab0a01638fe345a269189e45c7b606cd387ff67bfd1847e6`.

An early fixture attempt used Homebrew's default backend loader; despite `n_gpu_layers=0`, it initialized the bundled Metal plugin before the CPU-only guard was added. No model layers were offloaded, but backend initialization did touch Metal. That attempt failed the test and is not counted as a CPU-only pass. The final integration test used an isolated CPU backend directory and rejected Metal log lines.

## Commit and handoff

The repo's assigned lane worktree had been removed before this work resumed. The current owner instruction prohibits creating a replacement worktree, so this package and its planner changes were prepared on canonical `main`; unrelated dirty paths were left untouched. The single completion receipt already sent to t64-codesign reported the initial package commit `0d6297804c4cfc06bd194a1458f2bcf3fe6beb6b`. This codesign follow-up is recorded here and committed locally; no second receipt was sent.
