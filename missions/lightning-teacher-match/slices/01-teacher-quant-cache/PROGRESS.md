# Progress — Teacher quant and logit cache

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

The pinned native Windows CUDA quant tools are built on WRX80; the MTP-free BF16 converter is running detached on E: scratch, CPU-only with CUDA hidden. No admitted H-NL4-PROTECT candidate exists yet and no quantization has started. Next: validate converter output structure, rerun the recipe dry-run against the MTP-free input, then quantize and capture the first candidate's size, peak memory, quality, and teacher-forced throughput. GPU0/1 lease remains held for this work; GPU2 remains with wrx-lead.

## Outcomes

- `HOST`: standalone `llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-bench`, and `llama-batched-bench` built at llama.cpp `1a24df163920a4744a95373d178d790b72a9bb2f` with CUDA 12.9 / sm_89. Two build failures are retained; the final tools-only configuration succeeded. Evidence and SHA copy receipt: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/lightning_quant_b11846/wrx_native_20261027/`.
- `HOST`: dry-run on the existing full-MTP BF16 GGUF is not an admitted candidate: 48 expert tensors across 24 layers plus five `nextn` tensors, while the selected map expects 46 experts across 23 layers and no MTP tensors. It wrote no quant output; no quantization started. Do not treat its planned-size text as candidate data.
- Converter attempt 01 failed before dependency installation because the worker used a nonexistent `conversion\\convert_hf_to_gguf.py` path. Failure log, launcher receipt, and script were copied to NVM with matching per-file SHA-256 values under `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/lightning_quant_b11846/attempt01_missing_converter/`. Corrected attempt 02 is detached on WRX80 (PID 11968), BelowNormal; output and completion receipt are pending. No model result numbers are available yet.
