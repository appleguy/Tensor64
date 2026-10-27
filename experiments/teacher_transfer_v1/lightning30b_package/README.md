# Lightning-30B WRX quant and P1 cache package

This package prepares the next WRX80 runs for the Nemotron-3.5-Lightning-30B-A3B Base teacher. It contains a quant run sheet, a private disjoint imatrix source receipt, a measurement protocol, a C++ llama.cpp cache writer, an independent NLL scorer, Mac CPU fixture checks, and a PowerShell run wrapper for wrx-lead.

## Run order

The flat IQ4_NL/no-imatrix fit probe was already requested from wrx-lead. Treat it as preflight and do not request it again. Then build MTP-free **H-NL4-PROTECT**, followed by H-NL4-ROOM and H-NL4-REPAIR3 under the conditions in [QUANT_LADDER.md](QUANT_LADDER.md). PROTECT is estimated at 20.955 GB and 20,789 MiB peak; ROOM at 20.063 GB and 19,938 MiB; REPAIR3 at 20.542 GB and 20,395 MiB. Sizes are ANALYTIC and peaks HYPOTHESIS until wrx-lead measures them. MTP omission saves disk; the stock b11846 main-token loader already skips MTP by default, so do not count that as an additional VRAM saving without checking the custom scorer. Follow the strict three-phase admission order in [MEASUREMENT_PROTOCOL.md](MEASUREMENT_PROTOCOL.md).

## Cache contract

`teacher_cache_packet.py` is the only source of cache rows. Its `plan_window` concatenates the complete UTF-8 text block, retokenizes it with the native Lightning tokenizer, checks byte-for-byte round trip, and selects a row only when the student token's byte end equals a native teacher token end. It does not call or reuse `kd_cache_v1.py`'s `tab.expand` student-token-to-teacher-piece expansion or its expansion-based validity check. Each selected row carries the native teacher continuation ID and the original student label ID. A continuation token is appended so the final retained row has both targets while its causal prefix remains unchanged.

`prepare_cache_inputs.py` validates the prebuilt P1 map and tokenizer pins, then writes a compact `T64RQ002` input bundle containing both `gold_teacher_id` and `gold_student_id`. Its source P1 file must have SHA-256 `c4400d846b23324cdbfe814af77fa44d677428b6497f811d23c400158a27572f`; expected tokenizer SHA-256 values are in the manifest. It never rebuilds the map. Keep generated map, flags, requests and manifest in private storage.

`cache_writer` accepts runtime `K` and computes the full teacher softmax inside the writer. It scatter-adds every native teacher token through P1 before sorting student probabilities. Full teacher logits are transient. The normal cache contains the top-k payload; an optional `-FullQPath` writes a row-major `T64QF001` file with the full conditional 16K fp32 `q` vector for each aligned row. This file is for bounded projection/fidelity windows because it costs 65,536 bytes per aligned row. Its row order matches `record` in the JSONL sidecar.
The writer runs the first request once as an untimed backend/graph warm-up, clears the sequence state, then measures the request stream. Its throughput excludes model load and warm-up but includes forward, softmax, P1 projection, top-k packing and file writes.

The cache file has a 64-byte header, then fixed-size payloads in request-row order. A payload is `K` little-endian uint16 student IDs, `K` IEEE fp16 conditional log-probabilities, one fp16 conditional tail mass, and one valid byte: `4*K+3` bytes per position (131 at K=32; 259 at K=64; 515 at K=128). The sidecar JSONL maps each ordinal to `sample_id` and `student_position`, and records:

- `M_raw_projectable` before renormalization and distinct `Z_subset` over the exact 16K text subset, plus `Z/M`;
- `S_k` and `R_k=1-S_k` for k=32/64/128, and absolute retained mass at each k;
- native EOS, non-EOS control, combined native-special mass, and ALM boundary-token probability;
- dropped probability mass split into added control, unmapped EOS, nonprojectable, no student first piece, padded vocabulary and other unmapped rows;
- projected conditional `q(gold_student_id)`, the full-q closure sum, and the teacher-native gold-token log-probability/NLL in nats (these gold measures are distinct).

`run-cache.ps1` is the production entry point. It checks the expected P1 SHA and every prepared input-file SHA before calling the executable with a PowerShell argument array. Use it instead of invoking `cache_writer.exe` directly on WRX. Add `-FullQPath` only for bounded phase-2 fidelity windows; the run receipt includes the full-q path/hash/bytes when enabled. The main receipt pins model, executable, request, map and output hashes and the `4*K+3` top-k payload size.

`teacher_nll_reference` is a separate process and independently recomputes native teacher gold-token NLLs. `verify_gold_nll.py` joins the two outputs on sample ID and student position and fails if their difference exceeds `1e-4` nats. `--cache PATH` requires `--full-q PATH`; replay checks full fp32 q closure and `q(gold_student_id)`, recomputes S/R, checks M/Z/drop and native-special accounting, verifies cached top-k IDs, compares every stored fp16 log-probability with `log(q[id])` within `max(1e-5, abs(log(q[id]))/1024)` nats, confirms the cached tail, and checks replay closure.

## Private imatrix text

The generated source is outside this repository:

- Text: `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/pipeline-engineer/imatrix_training_1310720.txt`
- Receipt: `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/pipeline-engineer/imatrix_training_1310720.receipt.json`
- Text SHA-256: `800782a1b561c6691d1e7d8d545e753e00bb34af422dccf0ff816208fa5f1d18`
- Receipt SHA-256: `6fff9367be650db385c603f6c116362f2dc2422f85273f3f63a6239f353fd754`

It selects 1,310,720 student-token IDs from the existing `pod10b_view_train` general pretraining view, stratified in that view's source proportions. Retokenization with the pinned Lightning tokenizer (SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`) yields 1,087,574 native teacher positions, enough input for the sixteen cumulative 65,536-position checkpoints ending at 1,048,576. This volume does not prove router coverage: wrx-lead must log every main layer/expert cell at each checkpoint and require at least 128 activations in every one of 2,944 cells. The generator checks the view's 8K tokenizer SHA, `holdout_flag`, locked evaluation ordinals and hashes from Stage A, Stage B and the 64-document panel. It rechecks every selected document hash immediately before recording it. The private manifest contains hashes, counts and document IDs only; no training text is committed.

To regenerate into new private paths (it refuses to overwrite either output):

```bash
nice -n 10 env OPENBLAS_NUM_THREADS=4 /Volumes/NVM/AI_Agent_Runtime/venvs/t64-lightning-p1/bin/python3 experiments/teacher_transfer_v1/lightning30b_package/make_disjoint_imatrix.py \
  --tokens 1310720 \
  --out-text /private/path/imatrix_training.txt \
  --out-receipt /private/path/imatrix_training.receipt.json
```

## Build and CPU checks on the Mac

The Mac build uses the Homebrew llama.cpp and ggml C API packages. The test script restricts the backend loader to the Homebrew CPU plugin, clears `GGML_BACKEND_PATH`, and rejects any log that reports Metal initialization.

```bash
experiments/teacher_transfer_v1/lightning30b_package/build_mac.sh
/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/pipeline-engineer/build/cache_math_test
experiments/teacher_transfer_v1/lightning30b_package/tests/run_tiny_model_test.sh \
  /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/pipeline-engineer/build \
  /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/pipeline-engineer/stories260K-f32.gguf
```

The fixture is the public `ggml-org/test-model-stories260K` file `stories260K-f32.gguf` (1,185,376 bytes; SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`). It is downloaded into lane scratch, never committed. The integration check exercises K=32, K=64 and K=128 payload lengths, writes full fp32 q, and checks q(gold), S/R, per-token fp16 log-probabilities, top-k IDs/tail and native gold NLL against the independent CPU reference after disk readback. Negative checks corrupt a mass-preserving log-probability pair and verify that the validator rejects it; direct writer runs verify that existing cache, sidecar and full-q paths remain untouched.

For the planner regressions, run from the repository root:

```bash
nice -n 10 env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -m pytest -q \
  experiments/teacher_transfer_v1/tests/test_teacher_cache_packet.py \
  experiments/teacher_transfer_v1/tests/test_t64_cache_hf.py \
  experiments/teacher_transfer_v1/tests/test_t64_cache_hf_nemotron.py \
  --basetemp=/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/pipeline-engineer/pytest
```

## Build and run on WRX

Build the same sources against wrx-lead's llama.cpp b11846 install. Point `-LlamaCppRoot` at the install containing `include/llama.h` and the import libraries, and `-GgmlInclude` at the directory containing `ggml.h` and `ggml-backend.h`:

```powershell
pwsh -File .\build-wrx.ps1 `
  -LlamaCppRoot 'E:\z-build\llama.cpp\install' `
  -GgmlInclude 'E:\z-build\llama.cpp\ggml\include' `
  -OutDir 'E:\z-build\lightning-cache\bin'
```

Prepare inputs with the frozen P1 projection, metadata and tokenizers. Store that private output beside the WRX run, and check its `manifest.json` before scoring. Then:

```powershell
pwsh -File .\run-cache.ps1 `
  -WriterExe 'E:\z-build\lightning-cache\bin\cache_writer.exe' `
  -ModelPath 'F:\Tensor64\bakeoff35\gguf_local\<selected-model>.gguf' `
  -PreparedInputDir 'E:\Tensor64\lightning-cache\prepared' `
  -OutputPath 'E:\Tensor64\lightning-cache\<run-id>\teacher_top128.t64' `
  -TopK 128 -FullQPath 'E:\Tensor64\lightning-cache\<run-id>\projected.q32' -Threads 4 -GpuLayers 999
```

The placeholder paths are intentional. Use `-FullQPath` and K=128 only for bounded phase-2 projection/fidelity windows. wrx-lead chooses fresh output paths, admitted runtime/device flags and model SHA after the fit probe. After width selection, phase-3 production economics uses the selected runtime K (often K=32) without writing full q.

## MTP export decision

The pinned llama.cpp b11846 converter supports `NemotronHModel --no-mtp`; use it for H-NL4-PROTECT. The stock main-token loader sets `load_mtp=false` and skips MTP tensors before allocation, so omitting MTP saves disk bytes and does not by itself lower default VRAM. Check whether wrx-lead's custom scorer overrides `load_mtp`. Source: [conversion/nemotron.py at the pinned b11846 commit](https://github.com/ggml-org/llama.cpp/blob/1a24df163920a4744a95373d178d790b72a9bb2f/conversion/nemotron.py), [default model parameters](https://github.com/ggml-org/llama.cpp/blob/1a24df163920a4744a95373d178d790b72a9bb2f/src/llama-model.cpp). Under PROTECT's analytic precision assignments, omission is estimated to remove 834,726,400 encoded bytes; actual GGUF size and scorer memory deltas remain unmeasured.
