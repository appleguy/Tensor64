Incomplete: pass 2, engine API and quant evidence advanced, 8 new source pages, next obtain primary reproducible GPU-card and exact scoring-path evidence.

## Pass 2 findings
- Confirmed from current SGLang source/docs: `Lfm3ForCausalLM` handles conv, full attention and sliding attention; top-logprobs per prompt position and `max_new_tokens=0` prefill-only requests exist in the server code. Likely high-throughput candidate; exact raw top-K endpoint/request-output alignment still requires validation. [model implementation](https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/lfm3.py), [sampling parameters](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/sampling_params.mdx), [scheduler code](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_batch.py)
- ExLlamaV3's current README lists LFM3 but exposed prompt top-K API and scoring alignment not yet confirmed. [README](https://github.com/turboderp-org/exllamav3/blob/master/README.md)
- TensorRT-LLM current support matrix does not list LFM3; separate TensorRT-Edge-LLM PR is not evidence for TensorRT-LLM. [matrix](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/models/supported-models.md)
- QuantDiff measured Q8_0 top-1 match 98.3%, Q6_K 95.1%, Q4_K_M 85.1% against BF16; KLD 0.0012/0.0106/0.0995. This is not top-K-set recall; prefer BF16/Q8 for teacher logit generation until validated. The listed prompt speed 1469-1684 tok/s is Apple M2 Pro, not RTX. [report](https://www.quantdiff.com/models/lfm3-1.7b/)
- Reported only: secondary index repeats RTX3090 llama.cpp ~21.7k prefill tok/s, original inaccessible; localLLMrig's 3090/4090 speeds are formula estimates and not data. Generic 4090 pp baselines for other models exist but do not justify LFM3 card estimates. [index](https://raytone-lab.github.io/awesome-local-inference-recipes/hw/rtx-3090.html), [estimate disclaimer](https://localllmrig.com/can-i-run/lfm3-1.7b/rtx-4090)

Source pages saved: 19; opened URLs logged: 22; no final card-specific tokens/s ranking yet. Continue.

## M1 status
Draft prepared and queued for the PaperclipWeb pump at `web-runs/queue/t64/68-t64-teacher-serve-research-draft.md`; M1 comment/mail sent to t64-teacher-score. Direct runner failed on transcript archive finalization; M1 is not marked reviewed, and its gaps remain open.

Next-difficulty: 4.0 unresolved design choices across engine APIs, throughput comparability, and top-K quant fidelity.
