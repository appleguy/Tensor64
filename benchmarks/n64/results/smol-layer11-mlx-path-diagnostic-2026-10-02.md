# Pinned MLX-LM check of SmolLM2 layer-11 activation

**Date:** 2026-10-02  
**Checkpoint:** HuggingFaceTB/SmolLM2-135M-Instruct, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`  
**Quantization:** pinned MLX-LM affine groupwise INT4 checkpoint, group size 64  
**Runtime:** MLX 0.24.2, MLX-LM 0.22.4, native macOS arm64 with MLX GPU  
**Inputs:** the two saved 37 × 576 layer-10 activation matrices (captured N64 path and host-chain path)

## Result

The official MLX-LM implementation of layer 11 reproduces the large p0/c507 output for both saved inputs. From the N64 layer-10 input, MLX emits `26139.240234375`; from the host-chain layer-10 input, it emits `26139.87109375`. The signed path difference at that coordinate is `−0.630859375`. The host arithmetic oracle gives `26140.6796875` and `26141.380859375`, a path difference of `−0.701171875`.

| MLX layer-11 result vs host oracle from the identical input | Max absolute difference | RMSE | Values > 0.01 | Target-position max |
| --- | ---: | ---: | ---: | ---: |
| N64 layer-10 input | 1.439453 | 0.0386022 | 559 | 0.001297 |
| Host-chain layer-10 input | 1.509766 | 0.0387201 | 555 | 0.001411 |

The largest MLX-to-host difference is at p0/c507 for both inputs. The target-position differences are much smaller. These are absolute differences between two implementations using the same quantized checkpoint and input arrays; they are not evidence that the layer output is inaccurate relative to model quality.

The complete MLX cross-input comparison has max/RMSE `0.630859 / 0.00460233`, with 24 values over `0.01` and target-position max `0.00577450`. The corresponding host-oracle split is `0.701172 / 0.00507320`, with 16 values over `0.01` and target-position max `0.00668764`; both maxima are at p0/c507. This confirms that the high-magnitude activation and a similar cross-input difference are present in the pinned MLX execution path as well as the N64/host path. It makes an N64 pack/export defect a less likely explanation for the activation jump. It does not isolate whether the output magnitude comes from a particular layer-11 substage, input sensitivity, quantized weights, or implementation-level rounding.

## Reproduction

The comparison calls the actual `model.layers[11](x, mask="causal")` implementation on each saved matrix after loading the pinned quantized checkpoint. The JSON dynamically records MLX/MLX-LM versions, inputs, metrics, and hashes. The script masks only an unused optional scikit-learn import because this host's installed SciPy extension fails to load; it does not install or modify packages. Full 37 × 576 FP32 MLX output matrices are persisted on NVM.

- Script: [`compare_smol_layer11_mlx_paths.py`](../../../experiments/open_checkpoints/compare_smol_layer11_mlx_paths.py)
- Result JSON: `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/smol-layer11-mlx-path-diagnostic.json`
- N64-input MLX output `smol-layer11-mlx-output-n64_layer10_input-f32.bin`, SHA-256 `c5953dfec8a9414806086104d7ecafa47d5223f5089e711fd9f0b1b6e7e67e29`
- Host-chain-input MLX output `smol-layer11-mlx-output-hostchain_layer10_input-f32.bin`, SHA-256 `09c5bc1b84f25875bb998d18ae845a20c777935a07a293380d5f2aa0cf5dc1a4`
- Result JSON SHA-256: `79a57352782abd84d397f23c7aa2b02cb2bb69825d843c2cd142e9a3ebc07ce9`
- Run log: `smol-layer11-mlx-path-diagnostic-2026-10-02.log`
- Script SHA-256: `96a2a407c269ca53a1e128dc3b71bff12900bc24f2a41390a46876a91a25df90`
- Run-log SHA-256: `0bc6ae85d439bcd0926acb8ee755b2ec687d51034fdc3192a16e926fba9ef62f`
- Captured N64 comparison: [layer-11 Ares report](ares-v148-smol-layer11-captured-input-g64-8m-2026-10-02.md)
