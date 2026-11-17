Incomplete: pass 1, verified LFM3 architecture and vLLM prompt-scoring capabilities, 9 sources, next engine-by-engine API and quantization evidence.

## Preliminary findings
- Confirmed: LFM3-1.7B uses 24 layers combining gated width-7 convolution, global attention and 256-token sliding attention; BF16 is the checkpoint default. [model config](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json)
- Confirmed: current vLLM docs list native `Lfm3ForCausalLM`; an October issue's unsupported status is stale. [supported models](https://docs.vllm.ai/en/latest/models/supported_models/), [issue history](https://github.com/vllm-project/vllm/issues/64645)
- Confirmed: vLLM prompt logprobs can return per-position top-K; `prompt_logprob_token_ids` scores selected IDs only and is optimized as an int32 matrix, but requires V2 runner and is not OpenAI API exposed. [prompt scoring API](https://github.com/vllm-project/vllm/blob/main/docs/training/prompt_token_id_logprobs.md)
- Confirmed: llama.cpp documents top_logprobs for generated tokens, not yet verified for input-token prompt positions. Official model-card LFM3 llama.cpp tests do not report RTX 3090/3070/4090 throughput. [server API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [model card](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/README.md)
- Reported measured datapoint: a secondary index cites llama.cpp on RTX 3090 at ~21.7k prompt prefill tok/s, but the linked original post is blocked and exact setup/top-K overhead are unknown; do not treat as reproducible throughput for this workload. [report index](https://raytone-lab.github.io/awesome-local-inference-recipes/hw/rtx-3090.html)
- Reported vendor datapoint only: FastFlowLM shows 1.09–1.54k prefill tok/s on XDNA2 NPU; not transferable to RTX cards. [benchmark](https://fastflowlm.com/docs/benchmarks/lfm3_results/)

See SOURCES.tsv, SEARCHES.tsv and `sources/` for saved evidence. No ranked card plan yet; continue research.
