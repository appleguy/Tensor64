# Lightning-30B WRX quant and P1 cache package

This package prepares the next WRX80 runs for the Nemotron-3.5-Lightning-30B-A3B Base teacher. It contains a quant run sheet, a private disjoint imatrix source receipt, a measurement protocol, a C++ llama.cpp cache writer, an independent NLL scorer, Mac CPU fixture checks, and a PowerShell run wrapper for wrx-lead.

## Run order

The flat IQ4_NL/no-imatrix fit probe was already requested from wrx-lead. Treat it as preflight and do not request it again. Then build MTP-free **H-NL4-PROTECT**, followed by H-NL4-ROOM and H-NL4-REPAIR3 under the conditions in [QUANT_LADDER.md](QUANT_LADDER.md). PROTECT is estimated at 20.955 GB and 20,789 MiB peak; ROOM at 20.063 GB and 19,938 MiB; REPAIR3 at 20.542 GB and 20,395 MiB. Sizes are ANALYTIC and peaks HYPOTHESIS until wrx-lead measures them. MTP omission saves disk; the stock b11846 main-token loader already skips MTP by default, so do not count that as an additional VRAM saving without checking the custom scorer.

## Cache contract

`teacher_cache_packet.py` creates byte-preserving canonical teacher prompts and aligned rows. Each selected row also carries the next canonical teacher token as `gold_teacher_ids`; one continuation token is appended to the prompt so the last retained row has a gold target while the causal prefix at that row is unchanged. The planner still drops rows whose byte endpoint is not a teacher token boundary.

`prepare_cache_inputs.py` validates the prebuilt P1 map and its tokenizer pins, then writes a compact input bundle. Its source P1 file must have SHA-256 `c4400d846b23324cdbfe814af77fa44d677428b6497f811d23c400158a27572f`; the expected tokenizer SHA-256 values are in the manifest it emits. It never rebuilds the map. Keep the generated `.i32le`, flag, request, and manifest files in private storage.

`cache_writer` accepts runtime `K` and computes the full teacher softmax inside the writer. It scatter-adds every native teacher token through P1 before sorting student probabilities. Full teacher logits are transient: only the top-k payload and row diagnostics are written.
The writer runs the first request once as an untimed backend/graph warm-up, clears the sequence state, then measures the request stream. Its throughput excludes model load and warm-up but includes forward, softmax, P1 projection, top-k packing and file writes.

The cache file has a 64-byte header, then fixed-size payloads in request-row order. A payload is `K` little-endian uint16 student IDs, `K` IEEE fp16 conditional log-probabilities, one fp16 conditional tail mass, and one valid byte: `4*K+3` bytes per position (131 at K=32; 259 at K=64). The sidecar JSONL maps each ordinal to `sample_id` and `student_position`, and records:

- absolute and mapped-conditional retained mass at K=32, K=64 and K=128;
- pre-renormalisation mapped mass and exact-text 16K-subset mass;
- EOS mass, non-EOS control mass, total control mass, and ALM boundary-token probability;
- dropped probability mass split into added control, unmapped EOS, nonprojectable, no student first piece, padded vocabulary and other unmapped rows;
- the teacher gold-token log-probability and NLL in nats.

`run-cache.ps1` is the production entry point. It checks the expected P1 SHA and every prepared input-file SHA before calling the executable with a PowerShell argument array. Use it instead of invoking `cache_writer.exe` directly on WRX. It writes a run receipt with model, executable, request, map and output hashes and the `4*K+3` payload size.

`teacher_nll_reference` is a separate process and independently recomputes native teacher gold-token NLLs. `verify_gold_nll.py` joins the two outputs on sample ID and student position and fails if their difference exceeds `1e-4` nats.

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

The fixture is the public `ggml-org/test-model-stories260K` file `stories260K-f32.gguf` (1,185,376 bytes; SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`). It is downloaded into lane scratch, never committed. The integration check exercises K=32 and K=64 payload lengths and compares both against the independent CPU NLL process.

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
  -OutputPath 'E:\Tensor64\lightning-cache\<run-id>\teacher_top64.t64' `
  -TopK 64 -Threads 4 -GpuLayers 999
```

The placeholder paths are intentional. wrx-lead chooses fresh output paths, admitted runtime/device flags and model SHA after the fit probe. To measure the production top-32 cache path, pass `-TopK 32`; the parameter is runtime-configurable and does not require rebuilding.

## MTP export decision

The pinned llama.cpp b11846 converter supports `NemotronHModel --no-mtp`; use it for H-NL4-PROTECT. The stock main-token loader sets `load_mtp=false` and skips MTP tensors before allocation, so omitting MTP saves disk bytes and does not by itself lower default VRAM. Check whether wrx-lead's custom scorer overrides `load_mtp`. Source: [conversion/nemotron.py at the pinned b11846 commit](https://github.com/ggml-org/llama.cpp/blob/1a24df163920a4744a95373d178d790b72a9bb2f/conversion/nemotron.py), [default model parameters](https://github.com/ggml-org/llama.cpp/blob/1a24df163920a4744a95373d178d790b72a9bb2f/src/llama-model.cpp). Under PROTECT's analytic precision assignments, omission is estimated to remove 834,726,400 encoded bytes; actual GGUF size and scorer memory deltas remain unmeasured.
