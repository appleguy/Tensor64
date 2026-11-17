Incomplete: pass 3, RTX 3090 Ti prefill datum and official Windows/llama.cpp support added; 3070/4090 LFM3 speeds and direct top-K reproducibility remain missing.

## Pass 3 findings
- Confirmed from LiquidAI model cards: LFM3-1.7B is 13 gated short-conv + 5 sliding-window + 6 global attention layers; model provider documents direct vLLM and SGLang launch paths. Official GGUF card states llama.cpp >= b11960/v0.8.0 support and Windows install, and offers QAD Q4_0, Q4_K_M, Q6_K, Q8_0, BF16. This makes llama.cpp the strongest lowest-friction Windows baseline, while SGLang/vLLM remain plausible Linux/WSL paths. [architecture/server docs](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/README.md), [GGUF + Windows docs](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
- Reported, not independently reproduced: llama.cpp on RTX 3090 Ti, Q8_0, Flash Attention, full GPU offload, llama-bench pp512: 20,648.6 prompt tok/s. The related RTX 3090 index reports ~21.7k at 256K but its linked X source returned 403. Neither is proof of all-position top-K score throughput. [3090 Ti report](https://llamaperf.com/report/fab12169-3ebb-4254-8a47-1cb808cc9099), [RTX 3090 index](https://raytone-lab.github.io/awesome-local-inference-recipes/hw/rtx-3090.html)
- FastFlowLM reports LFM3 prefill 1,092–1,543 tok/s on Strix Halo NPU, not transferable to NVIDIA. Generic RTX 3090 reports for other models are not converted into LFM3 estimates. No credible LFM3 RTX 3070/4090 direct prefill numbers surfaced this pass. [FastFlowLM data](https://fastflowlm.com/docs/benchmarks/lfm3_results/)
- Quant drift: LFM3 top-K set overlap still unreported. A separate-model quant comparison shows decision agreement is model/task dependent and can change despite stable aggregate accuracy; it does not answer LFM3 token top-K fidelity. [separate-model paper](https://borowiecki.dev/pdf/2611.15671)
- A SGLang hybrid-model issue reports selected-logprob drift under cache in another architecture; this is not an LFM3 defect, but motivates exact cached/uncached logprob comparison. [issue](https://github.com/sgl-project/sglang/issues/41351)

Opened sources: 33; saved source-note pages: 25. Search rounds R8–R10 each had five queries; round R8 added direct card-specific leads, so saturation is not met. Need final three saturation rounds once topic-specific searches stop adding relevant leads; continue implementation-path evidence.

## M1 status
M1 draft remains in PaperclipWeb queue and has no reviewed response. Earlier integration bead comment/mail were sent; do not treat queued as completed or reviewed.

Next-difficulty: 4.0 direct performance coverage and top-K accuracy evidence still constrain ranked estimates.
