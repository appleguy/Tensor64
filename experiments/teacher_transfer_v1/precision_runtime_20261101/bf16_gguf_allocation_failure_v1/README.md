# LFM2.5-8B official posttrained BF16 GGUF native scoring: negative result

**2026-11-01 15:48–15:50 Pacific.** The officially post-trained Unsloth BF16 GGUF has not produced full native C1 logits through the Windows llama.cpp scorer, despite exact tokenizer parity. Both admitted scorer children failed model loading. The parent's exit 0 denotes safe cleanup, **not successful scoring**.

Source: `unsloth/LFM2.5-8B-A1B-GGUF`, revision `37563684c4a625e9958906fd924e15095cf9c896`, BF16 GGUF 16,947,260,768 bytes, full SHA256 `bc9c40afbdbeb0bbc764f52c7d0b0088701fdecc78668c92ebc0a89e4a463bbe`. CPU-only tokenizer compatibility 26/26 native HF C1 token IDs passed, receipt SHA256 `7701e557aba037d249f5c5cc21cbc6550a71e1db5eaf5e5d0a44cb6350925408`. No GPU used for tokenizer check. C1 teacher scoring requests SHA256 `ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9`; scoring-only source, never student-training admission.

## Two immutable GPU1 experiments

| Root under E:\Tensor64\sco301\ | GPU layers | Single CUDA allocation | Child outcome |
| --- | ---: | ---: | --- |
| `gpu1_lfm_posttrained_bf16_gguf_c1_run_20261101_07` | 99 | 16,154.31 MiB | cudaMalloc failed; scorer exit 1 |
| `gpu1_lfm_posttrained_bf16_gguf_c1_partial19_run_20261101_08` | 19 | 13,117.10 MiB | cudaMalloc failed; scorer exit 1 |

Both used the independently qualified SCO-301 v11 in-process admitted scorer and **fresh exclusive GPU1 canonical CAS leases**. The backend identified one visible RTX4090 device at physical PCI 02:00.0, with ~23,040 MiB initially free. It then failed the large allocation before generating any real logits or NLL targets. GPU1 runs in Windows WDDM mode; a budget or contiguous-allocation limit is a hypothesis, not a demonstrated cause. The smaller offload changed the requested allocation by 3,037 MiB but did not fix it. **Do not rerun either unchanged failure.**

| Evidence SHA256 | Full 99-layer | Reduced 19-layer |
| --- | --- | --- |
| `SEQUENCE_EXIT.json` | `8d3e96dd5080d9c0e96da3af0098beaa264835f4d5e1495e448ff3c5a94de252` | `c92c3b5d7fde21bfb936ae1a7bb5b55d59cf3b2be665631689278d56d35420d7` |
| `WRX_ADMITTED_LAUNCH.json` | `28f7344012c6a47f7be95ca1fcf3b21078dca6915167393ee602585534ed9e4d` | `e45a78797dc3316e45c3897f4f22d000b885789c79b29606775b9d4b7b741a09` |
| Original stderr | `02e70664917f3e365e43b5040589b8f3280c014ff165084d849018ebd4c18097` | `6be47c1bd8ecafa36f618665dab2ec1c3655bc0f4d2890b41bc07621b0eca664` |

Both child exit codes 1; both original supervisors **verified canonical GPU1 lease release**. Peak sampled VRAM 65 MiB each. GPU2 was not touched; GPU0 DeepSeek and its live Maya process were preserved. Preserve raw stderr, specs, output roots and receipts privately on WRX through at least November 30.

## Next action / existing correct baseline

**Native BF16 GGUF scorer remains blocked** until a changed, safe allocation path can be qualified: investigate WDDM process/contiguous allocation limits, or an isolated, genuine backend allocation-chunking fix. Never change WDDM GPU driver/production Maya/settings as a speculative workaround.

The **original official post-trained Hugging Face BF16 scorer on GPU2 is the real reference**: already completed 660 C1 native positions at about 16.21 GiB peak. Native Q8_0 and Unsloth Q8_K_XL on GPU1 already scored the same 660x128K position panel. Keep Q8_0 as performance-first bulk choice pending downstream quality. See `../q8xl_full_native_comparison_v1/README.md`.

Prioritize the original SCO-301/C1 source qualification and SCO-339 missing KD text completion, then source-disjoint matched student CE/KD with verified nonzero dose. Do not promote C1 scoring-only sources to student training.

Ownership: [SCO-301](https://Scotts-Mac-Pro.local/SCO/issues/SCO-301), Lead coordination [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396). This summary includes no private row-level data or raw model weights.
