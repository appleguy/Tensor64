<!-- ChatGPT Web (GPT-6 High) output, copied UNMODIFIED below this banner 2026-10-27; a PROPOSAL until verified by the reviewer lane and t64-codesign (verified/wrong table pending). Source task dir in AI_Agent_Runtime/state/zd/. -->

# Nemotron-H Lightning 30B-A3B Base: 24 GiB-card mixed GGUF quantization design
Date: 2026-10-27; lane M (Models & Quality). DESIGN ONLY. No quant generated, no GPU/WRX/SC64 accessed. All numeric estimates are ANALYTIC or HYPOTHESIS until wrx-lead measures them.

## Recommendation
Build **H-NL4-PROTECT** first: quantize all 23 backbone layers' 128 routed-expert up/down projections and MTP routed experts to IQ4_NL; preserve embedding, untied head, 23 Mamba in/out projections, all SSM/convolution/norm, six attention layers, 23 shared experts, all routers and the rest of MTP in BF16. Use an imatrix from verified training-only representative data, not Stage A/B/64-document/bakeoff evaluation windows. On the inspected safetensors headers the routed parameter total is 30,651,973,632 and total parameters including MTP are 32,913,266,240. The conventional Q4_K default silently falls back to Q5_0 on 32-but-not-256-divisible expert rows in current llama.cpp source. IQ4_NL has 32-element blocks and 4.5 bits/weight. *Inspect b11846 quantizer before accepting this behavior as guaranteed on this installed build.*

## Input and evidence
Local tensor-header parser read 14 BF16 safetensors shard headers and config.json (no tensor payload reading). Header count 32,913,263,168 BF16 plus 3,072 FP32 values, including 1,335,325,952 MTP parameters. Backbone routed experts 29,374,808,064; MTP routed 1,277,165,568; combined nonrouted 2,261,292,608. Main Mamba in 637,034,496, out 253,231,104, conv weights+bias 706,560, mixer norms 94,208, A_log/D/dt_bias 4,416. Main attention Q/O/K/V 140,378,112; shared routed expert 458,981,376; router 7,913,472 plus correction bias 2,944 FP32. Embedding/head 352,321,536 each. MTP additionally includes attention, experts, shared, eh_proj and router.

Repo checked: docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md §§1,3–5; docs/research_notes/2026-10-25_teacher_score_qwen_owner_retry_v1.md §Final scoring status; docs/research_notes/2026-10-25_logit_saving_speed_and_nemotron_gate_protocol_v1.md §§1–2; docs/PORTFOLIO_LANES.md lane M; AGENTS.md. Host measurements: existing GGUF BF16 65,852,174,464 B; Q4_K_M 25,430,729,344 B; Q4_K_M scoring retry GPU peak 24,109 MiB, model buffer 23,140.02 MiB, compute 556.04 MiB; stopped with 455 MiB free under its special rule. The required gate is 23,040 MiB usable minus 1,536 MiB reserve = 21,504 MiB.

## Conditional size model
GGUF base overhead from BF16 file less raw tensors: 25,635,840 B. Hold that overhead fixed and assign 18 bytes/32 parameters to IQ4_NL, 34/32 to Q8_0 and 22/32 to Q5_0, BF16 2B. Memory prediction transfers same scoring-retry 24,109MiB peak minus each GGUF-size difference against 25,430,729,344B. It is NOT a peak measurement; shape-dependent buffers, allocator, SSM state or GGUF handling can invalidate it.

| Recipe | Routed backbone + MTP | Embedding | LM head | Mamba incl states | Attention | Routers | Shared experts | MTP non-expert | GGUF size (ANALYTIC) | Predicted peak (HYPOTHESIS) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H-NL4-PROTECT (FIRST) | IQ4_NL | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 | 21.789956224 GB = 20.293478 GiB | 20,637 MiB |
| H-NL4-ROOM | IQ4_NL | Q8_0 | BF16 | BF16 | Q8_0 | BF16 | Q8_0 | MTP eh_proj BF16, MTP attention/shared Q8_0 | 20.857112704 GB = 19.424700 GiB | 19,747 MiB |
| H-NL4-REPAIR3 | IQ4_NL except three preselected entire backbone MoE layers Q5_0 | Q8_0 | BF16 | BF16 | Q8_0 | BF16 | Q8_0 | MTP routed IQ4_NL, rest as ROOM | 21.336049792 GB = 19.870745 GiB | 20,204 MiB |

Each selected repaired main MoE layer contains 1,277,165,568 weights; Q5_0 rather than IQ4_NL costs 159,645,696 bytes. Three repairs add 478,937,088 bytes. These exact size figures require GGUF actually retain those tensors in quantizable shape; verify tensor inventory and quant logs. Do not claim fit or quality until measured. BF16 reference CPU acceptable if provenance and scoring route identical except execution.

## Implementation sequence for wrx-lead, only after owner unpauses GPU work
0. Verify llama-quantize b11846 --help accepts --imatrix and --tensor-type-file, BF16 override, IQ4_NL CUDA inference; dump BF16 GGUF tensor names/dims. In current source manual regex overrides work when base ftype is quantized. Select IQ4_NL base and **explicitly assign every tensor** via anchored regex exact matches; audit actual resulting types and fallback warnings. Honor float non-matrix and norm tensors.
1. Prepare imatrix from deduplicated, disjoint five-domain training data with exact tokenizer and example SHA manifest; coverage counts per expert and rare experts recorded. Never train quantizer on Stage A/B, 64 panel or earlier bakeoff scoring windows.
2. Build H-NL4-PROTECT first, inspect file size/sha, 32-block expert types, expected head and SSM BF16, MTP accounted. Fail closed if unintended fallback, NaN, missing tensors or backend unsupported.
3. Run fixed VRAM probe 4090 then same device BF16 CPU and quant quality on matched Stage A 64-document/1024-byte windows; full-softmax KL p_BF16||p_quant by window; paired delta BPB weighted over identical bytes and document bootstrap; record domain tails and longest-context Mamba drift. Top-32 production projected cache rate, file bytes/s, window entropy, EOS, mapped-mass and top-32/tail coverage. Only pass if measured peak <=21,504 MiB and BF16 relative deterioration <=0.010 BPB; conservative CI upper bound desirable.
4. If fit margin is inadequate: H-NL4-ROOM. If quality is inadequate but margin ample: select three sensitive MoE layers using a DISJOINT calibration set and build H-NL4-REPAIR3; do not pick layers after examining confirmation errors. If both fail, staged two-card alternative, not blind sub-3bit.
5. Repeat a qualifying file on 3090 only in wrx-lead owner-authorized GLM-offline period, respecting WHEA/bus 0x70 stop condition. No WRX action by this report.

## External literature (accessed 2026-10-27)
- llama.cpp current source: https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp (256->32-bit block compatibility and manual overrides), and https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/quantize.cpp (CLI). This is not an assertion that installed b11846 is identical.
- MoEQuant, peer-reviewed ICML 2025: https://proceedings.mlr.press/v267/chen25aa.html (expert imbalance/affinity).
- EAQuant, preprint 2025: https://arxiv.org/abs/2506.13329 (router and activation outliers).
- MoPEQ, peer-reviewed ICCV workshop 2025: https://openaccess.thecvf.com/content/ICCV2025W/BiVision/html/Chitty-Venkata_MoPEQ_Mixture_of_Mixed_Precision_Quantized_Experts_ICCVW_2025_paper.html (mixed expert sensitivity).
- MambaQuant, peer-reviewed ICLR 2025: https://proceedings.iclr.cc/paper_files/paper/2025/hash/51ba8a68f471d952af625d1faf55e6c6-Abstract-Conference.html (scan and projection outliers).
- Quamba2, peer-reviewed ICML 2025: https://proceedings.mlr.press/v267/chiang25a.html (specialized Mamba2 W4A16 PTQ, not automatically GGUF-equivalent).

## Host-RAM offload decision
No for production cache scoring. At each MoE layer 6/128 experts route per individual position, but a 512-position batch can touch most or all of 128 experts depending on route distribution. Per-expert CPU residence introduces PCIe waits and/or CPU compute on almost every forward and can destroy throughput. If on-device high-quality quant cannot pass budget/quality jointly, consider an explicitly admitted two-GPU layer split rather than offload, after respecting resident GLM and hardware-error restrictions.

## Unknown and result
UNKNOWN: exact b11846 fallback/CLI applicability to Nemotron GGUF, actual per-tensor quant histogram, resulting GGUF sizes, peak VRAM on batch 512 and multiple sequences, BF16 reference on clean matched bytes, domain KL, actual production top-32 projected cache writing speed, router drift, long-context Mamba drift, and 3090 WHEA/GLM admission. DECISION: request H-NL4-PROTECT as first build. No GPU or runtime test performed. STATUS: DONE (design complete, confirmation pending).
