# Lightning-30B quant ladder run sheet

All GGUF sizes below are **ANALYTIC**; peak estimates are **HYPOTHESIS**. None of these candidate files was built or scored in this lane. The flat IQ4_NL/no-imatrix fit probe was already requested by t64-codesign and remains the preflight; do not duplicate it.

Design provenance: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-021241-5405/quant_recipe_report.md`, SHA-256 `45d9241316babd158aabdcabed1d168050f5ae51e7240054e88bbc433ecb59c4`. Follow-up: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-021241-5405/turn-2.result.md`, SHA-256 `e81540bd7c2f90f1ab0a01638fe345a269189e45c7b606cd387ff67bfd1847e6`. Converter/runtime claims were checked at pinned llama.cpp commit `1a24df163920a4744a95373d178d790b72a9bb2f`.

## Ordered runs

| Order | Recipe | Tensor plan | Size | Peak / margin to 21,504 MiB | Use |
| --- | --- | --- | ---: | ---: | --- |
| Preflight, already requested | Flat IQ4_NL, no imatrix | Existing fit/speed probe request | Not estimated here | Not established | Verify converter/runtime fit, actual type histogram, kernels, and preliminary full-logit/top-32 cache-write throughput. Not a quality result. |
| 1 | **H-NL4-PROTECT** | Main 23-layer routed `ffn_up_exps` and `ffn_down_exps`: IQ4_NL; BF16 everywhere else; omit MTP during conversion | **20.955 GB** (19.516 GiB) | **20,789 MiB / 715 MiB** | First mixed candidate after preflight. |
| 2 | H-NL4-ROOM | Main routed experts IQ4_NL; embedding, attention and shared experts Q8_0; Mamba and routers BF16; LM head BF16; omit MTP | **20.063 GB** (18.685 GiB) | **19,938 MiB / 1,566 MiB** | Use if PROTECT fails the measured memory gate. Lower size is not a quality result. |
| 3 | H-NL4-REPAIR3 | ROOM, except three frozen main backbone MoE layers use Q5_0 routed experts; omit MTP | **20.542 GB** (19.131 GiB) | **20,395 MiB / 1,109 MiB** | Use only after a quality miss with measured headroom and a successful disjoint REPAIR3 selection. |

The peak projections start from a **MEASURED-WRX** Q4_K_M full GGUF size of 25,430,729,344 bytes and peak of 24,109 MiB. They use the transfer formula `P_new ≈ 24109 + (S_new_noMTP - [S_old_full - S_old_MTP])/2^20 + Δworkspace`, with the old MTP size provisionally set to 994,372,096 bytes and unknown `Δworkspace=0`. Those two inputs are hypotheses pending the old file's tensor histogram and new runtime receipts. The earlier Q4_K_M fit problem is attributed to expert rows of 2,688 and 1,856 elements falling back from Q4_K to Q5_0; verify on the actual b11846 inventory/log rather than inferring from the old filename.

## Teacher-GPU admission order

Follow the strict order in [MEASUREMENT_PROTOCOL.md](MEASUREMENT_PROTOCOL.md): first fit plus quant fidelity, then full-projection/alignment/target fidelity on windows disjoint from Stage A, imatrix and confirmation panels, then end-to-end cache economics plus train-only ALM gradient ratios. Do not start a later phase when an earlier phase fails. Phase 2 uses full transient teacher logits and bounded `-FullQPath` captures; phase 3 uses the smallest K that passes the frozen width-selection criteria. This run sheet contains no new GPU admission or measurement.

## MTP-free conversion and runtime accounting

Convert the HF model without MTP; do not try to remove tensors with `llama-quantize` or post-edit a GGUF:

```bash
python convert_hf_to_gguf.py MODEL_HF_DIR --outtype bf16 --no-mtp --outfile lightning-no-mtp-bf16.gguf
```

At the pinned b11846 source, `NemotronHModel` supports `--no-mtp` and filters the `mtp.*` tensors. The stock/default main-token loader sets `load_mtp=false` and skips them before buffer allocation. Therefore `--no-mtp` saves disk bytes; **do not subtract that saving again from default VRAM**. The custom WRX scorer may override `load_mtp`; inspect its model-parameter assignment and per-buffer receipts before making a scorer-specific claim. The MTP parameter count is 1,335,325,952. The estimated encoded file reduction is 834,726,400 bytes for PROTECT and about 794 MB for ROOM/REPAIR3; exact converter alignment and actual GGUF deltas are unmeasured.

Pinned source locators: [Nemotron converter](https://github.com/ggml-org/llama.cpp/blob/1a24df163920a4744a95373d178d790b72a9bb2f/conversion/nemotron.py), [default model parameters and loader](https://github.com/ggml-org/llama.cpp/blob/1a24df163920a4744a95373d178d790b72a9bb2f/src/llama-model.cpp), [Nemotron-H tensor skip](https://github.com/ggml-org/llama.cpp/blob/1a24df163920a4744a95373d178d790b72a9bb2f/src/models/nemotron-h.cpp).

## Exact PROTECT type map

Use the actual GGUF tensor names and first-match-wins rules below. The map assigns IQ4_NL only to the packed main routed expert projections and BF16 to every other eligible tensor; norms/1D tensors that are not quantizable retain their source type.

```text
^blk\.[0-9]+\.ffn_(up|down)_exps\.weight$=IQ4_NL
.*=BF16
```

For PROTECT, first dry-run and then quantize the MTP-free BF16 GGUF with the pinned b11846 binary:

```bash
llama-quantize --dry-run --tensor-type-file tensor_types.txt --output-tensor-type BF16 --token-embedding-type BF16 lightning-no-mtp-bf16.gguf lightning-no-mtp-iq4nl.gguf IQ4_NL
llama-quantize --tensor-type-file tensor_types.txt --output-tensor-type BF16 --token-embedding-type BF16 lightning-no-mtp-bf16.gguf lightning-no-mtp-iq4nl.gguf IQ4_NL
```

Do not pass `--imatrix` in the fit/speed preflight. Expected main expert tensors are 46 total (23 up and 23 down), zero MTP tensors, and zero unexpected Q5_0/F16 fallbacks. Inspect the tensor dump, dry-run, quantizer log and final histogram; fail on missing/renamed experts, unexpected types, non-finite values or unsupported CUDA kernels. ROOM and REPAIR3 need their own explicit tensor maps and histogram checks.

## Imatrix coverage gate

The private training-only text is `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/pipeline-engineer/imatrix_training_1310720.txt` (SHA-256 `800782a1b561c6691d1e7d8d545e753e00bb34af422dccf0ff816208fa5f1d18`; 5,055,475 bytes). Its private receipt is the adjacent `imatrix_training_1310720.receipt.json` (SHA-256 `6fff9367be650db385c603f6c116362f2dc2422f85273f3f63a6239f353fd754`). It selects 1,310,720 IDs from the four source groups in the pinned training view; the Lightning tokenizer (SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`) retokenizes the text to **1,087,574 native teacher positions**. Process at cumulative native-position checkpoints of 65,536 through 1,048,576, logging routed activations for every one of the 2,944 main `(layer, expert)` cells at each checkpoint. Require **at least 128 activations in every cell** to claim complete minimum coverage. If any cell is below 128 at 1,048,576, record `IMATRIX-COVERAGE-INCOMPLETE`; do not use evaluation/panel data to fill the gap and do not claim rare-expert protection. Token volume alone does not establish coverage.

This is a four-source pretraining sample, not a five-domain calibration set. REPAIR3 requires its own disjoint calibration source described below. Imatrix coverage is a minimum-count gate, not proof that activation distributions are statistically sufficient.

## Deterministic REPAIR3 selection

Use a separate calibration set disjoint from both the imatrix text and all confirmation panels, balanced across the five domains and ordered by SHA-256 of source ID. Start at 32,768 native teacher positions. If any of the 2,944 expert cells has fewer than 32 routes, double the set to 65,536, 131,072, and at most 262,144 positions. If any cell is still below 32, stop with `NO_REPAIR_SELECTION`.

For each of the 23 main MoE layers `l`, keep BF16 inputs and router decisions fixed and compare only routed contributions before residual addition: BF16 routed up/down (`y_i^BF16`), IQ4_NL (`y_i^IQ4`), and Q5_0 (`y_i^Q5`). Keep shared expert, router, residual and all other layers BF16. Compute in FP64:

```text
r_l = [Σ_i ||y_i^IQ4 - y_i^BF16||² − Σ_i ||y_i^Q5 - y_i^BF16||²]
      / [Σ_i ||y_i^BF16||² + 1e-12]
```

Use a deterministic finite-only reduction; any non-finite value aborts selection. Select the three largest strictly positive `r_l`; treat scores within `1e-12` as tied and choose the smaller original layer ID. If fewer than three are positive, stop with `NO_REPAIR3`. Freeze the selected IDs, scores, input/token hashes, seed and code revision before Stage A/B confirmation. This is a local routed-output error proxy and does not guarantee whole-model BPB improvement.

## Gates and transitions

- Hard 4090 fit gate: **21,504 MiB peak** (23,040 MiB usable less the 1,536 MiB reserve). A predicted peak is not a fit.
- The existing no-imatrix fit/speed probe can measure residency and preliminary full-logit/top-32 cache-write throughput at `n_batch=512`, with 1, 4 and 8 distinct sequences. Use separate fresh processes and identical context/KV/state settings; capture maximum peak. It is not a quality test, and routing-dependent speed may change with imatrix.
- Stop on a missing/mismatched expert type, unsupported kernel, peak above 21,504 MiB, inadequate free-memory reserve, non-finite/incorrect logits, runtime error, or unusable cache-writing throughput against the predeclared floor.
- After a fitting candidate, run the imatrix quality build and the paired Stage A gate in `MEASUREMENT_PROTOCOL.md`. If PROTECT misses memory, try ROOM. Use REPAIR3 only for a quality miss with measured headroom and a frozen successful selection.
- If no single-card recipe meets fit and quality gates, stop this ladder and report measured two-card/offload options to wrx-lead. A 3090 repeat is a separate WRX-admitted operation in the agreed GLM-offline window.
