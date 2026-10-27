# Progress — Teacher quant and logit cache

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

The pinned native Windows CUDA tools are built. The MTP-free BF16 input was converted from the local HF shards and SHA-verified; the no-imatrix flat IQ4_NL preflight is now running detached on E: as a CPU-only job with CUDA hidden. No quantized candidate or GPU fit/speed result exists yet. Next: finish the preflight, capture its receipt, then run the H-NL4-PROTECT structural dry-run before quantizing the mixed candidate. GPU0/1 lease remains held for this work; GPU2 remains with wrx-lead.

## Outcomes

- `HOST`: standalone `llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-bench`, and `llama-batched-bench` built at llama.cpp `1a24df163920a4744a95373d178d790b72a9bb2f` with CUDA 12.9 / sm_89. Two build failures are retained; the final tools-only configuration succeeded. Evidence and SHA copy receipt: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/lightning_quant_b11846/wrx_native_20261027/`.
- `HOST`: dry-run on the existing full-MTP BF16 GGUF is not an admitted candidate: 48 expert tensors across 24 layers plus five `nextn` tensors, while the selected map expects 46 experts across 23 layers and no MTP tensors. It wrote no quant output; no quantization started. Do not treat its planned-size text as candidate data.
- Converter attempt 01 failed before dependency installation because the worker used a nonexistent `conversion\\convert_hf_to_gguf.py` path. Failure log, launcher receipt, and script were copied to NVM with matching per-file SHA-256 values under `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/lightning_quant_b11846/attempt01_missing_converter/`.
- `HOST`: corrected attempt 02 converted the 14 local safetensor shards with `--outtype bf16 --no-mtp`; source revision `1a24df163920a4744a95373d178d790b72a9bb2f`, output 63,181,494,336 bytes, SHA-256 `be323e6561c44ae48194e0b2f93a07d2af916d42231c2fa1e5d633d2d0a2f16c`. Receipt, manifest and logs were copied to NVM with per-file SHA-256 matches under `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/lightning_quant_b11846/attempt02_converter/`. The large BF16 intermediate stays on transient E: scratch for quantization.
- `HOST`: flat IQ4_NL/no-imatrix preflight worker launched detached on WRX80 E: (PID 4376, BelowNormal, CUDA hidden) to fulfill the existing probe. Its dry-run/quantization output and receipt are pending; this is not a model-quality result.
