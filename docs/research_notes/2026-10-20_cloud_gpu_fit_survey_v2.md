# Cloud GPU fit survey for Tensor64 training (v2)

**Checked:** October 20, 2026, approximately 12:58–1:06 PM PDT
**Purpose:** estimate whether renting a different single GPU meaningfully speeds up the current training recipe, versus buying more independent training lanes.
**Evidence rule:** vendor hardware specifications and provider price pages are linked directly. Measured Tensor64 results remain separate from public benchmark results and modeled projections.

## Owner verdict

For the 112M dense arm, an H100 SXM is the strongest verified single-GPU candidate in this comparison: the profile-based central estimate is 2.9× compiled and 2.8× eager versus the measured 4090. That is useful wall-clock acceleration for one long run, but the projected speedup is below the current hourly-price ratio at several public listings. A 5090 is the most interesting direct consumer-card probe: its officially published BF16 rate and memory bandwidth support a conservative central estimate of 1.4×, while its 32 GB does not address a real memory limit for the 112M arm. Larger-memory classes mostly buy unused capacity; B200 is modeled at 4.3× compiled but costs much more per predicted token. The current best use of spend is likely several low-cost, independent 4090 lanes for seed pairs and ablations, with one bounded 4090/5090/H100 probe to replace projections with measurements. These are estimates, not cloud benchmark results.

## Workload being projected

The owner-provided dense-arm fingerprint is 112M parameters, d_model 512, three physical layers repeated four times, Engram tables, 8K vocabulary, sequence 256, batch 64 with eight gradient-accumulation steps (131,072 tokens per optimizer step), BF16 autocast with FP32 residual stream, INT4 fake-quant for the final 15% of training, and fused AdamW.

The local RTX 4090 measured 174.8k tokens/s eager and 276.1k tokens/s with torch.compile; peak allocation was 8.8 GB eager and 7.6 GB compiled. The eager profile reports 95% GPU busy, large GEMMs at about 128 TFLOP/s and 35% of kernel time, and elementwise/copy/add work on [64,256,512] FP32 tensors at about 50% of kernel time. Treat GPU busy as activity, not proof that every SM is saturated. The reported 817M arm uses about 20 GB and is a useful fit test for a 24 GB card; the 112M arm leaves most of the 4090’s VRAM unused.

These Tensor64 figures come from the project receipts linked in the project context and the task file. They are measurements of the current local recipe, not public benchmark measurements. The project’s compile receipt reports a training-curve parity failure against its preregistered tolerance even though final NLL passed. Throughput alone therefore cannot authorize adopting a cloud recipe.

## Hardware and public hourly listings

Peak BF16 means dense Tensor Core throughput with FP32 accumulation, matching the arithmetic mode relevant to BF16 training. Bandwidth is vendor peak, not sustained training bandwidth. Sparse “effective” rates and FP4/AI TOPS are not substituted for dense BF16. Values refer to the named SKU where the provider’s listing exposes it.

Prices are public on-demand catalog/listing values captured on the checked date, before tax, storage, CPU/RAM supplements, transfer, or availability checks. Marketplace “from” or typical values are not quotes. A dash means I found no exact public listing for that provider/SKU, not that the provider cannot rent it. CoreWeave rates are its public 8-GPU node price divided by eight. Hyperstack’s RTX PRO 6000 Server Edition is a related but non-identical offer and is marked as such. The RTX PRO 6000 Workstation Edition rate shown by RunPod does not identify the exact edition in the public catalog; that match is unverified.

| GPU class / variant | VRAM | Peak bandwidth | BF16 dense TFLOP/s | RunPod | TensorDock | Lambda | Hyperstack | CoreWeave | Paperspace |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | 24 GB | 1,008 GB/s | 165.2 | $0.89 | $0.35 typical | — | — | — | — |
| RTX 5090 | 32 GB | 1,792 GB/s | 209.5 | $1.19 | from $0.60 | — | — | — | — |
| L40S | 48 GB | 864 GB/s | 362.1 | $1.09 | — | — | — | $2.25/GPU | — |
| RTX 6000 Ada | 48 GB | 960 GB/s | 364.2 | $0.99 | $0.75 typical | — | — | — | — |
| RTX PRO 6000 Blackwell Workstation | 96 GB | 1,792 GB/s | — | $2.49, exact edition unclear | — | — | $1.85 for Server Edition only | — | — |
| A100 40 GB PCIe | 40 GB | 1,555 GB/s | 312 | — | — | $1.99 | — | — | $3.09, A100 listing |
| A100 80 GB SXM | 80 GB | 2,039 GB/s | 312 | $1.79, 80 GB listing | $1.80 typical | $2.79 in multi-GPU node | $1.60 SXM / $1.35 generic 80 GB | $2.70/GPU | $3.18, 80 GB listing |
| H100 PCIe | 80 GB | 2,000 GB/s | 800 | $2.89 | — | $3.29 | — | — | $5.95 |
| H100 SXM | 80 GB | 3,350 GB/s | 989.5 | $3.99 | $2.25 typical | $4.29 single GPU | $3.20 | $6.16/GPU | — |
| H200 SXM | 141 GB | 4,800 GB/s | 989.5 | $5.29 | — | — | $3.99 | $6.31/GPU | — |
| B200 | 180 GB | 8,000 GB/s | 2,250 | $7.99 | — | $6.99 single GPU | $6.00 | $8.60/GPU | — |
| L4 | 24 GB | 300 GB/s | 121 | $0.59 | — | — | — | — | — |

The 4090, 5090, RTX 6000 Ada, H100 PCIe/SXM, H200, A100, L40S, B200, and L4 specs come from NVIDIA’s product pages/datasheets and official architecture material linked below. The 5090 BF16 rate is 209.5 dense, not a value inferred from the headline 3,352 FP4 AI TOPS. For the RTX PRO 6000 Workstation Edition, NVIDIA’s public datasheet lists 4,000 AI TOPS with sparsity but does not provide the BF16 dense figure in that datasheet. I exclude it from the ranked performance and cost conclusions. NVIDIA lists 1 PFLOP BF16 for the distinct Server Edition SKU; that value is not silently transferred to the Workstation Edition.

### Price interpretation and provider limits

- RunPod’s public price catalog exposes both consumer and data-center pod rates and has multiple security/availability classes. The selected rows use its displayed GPU rate; the exact Secure/Community pool, host, region, CPU/RAM package, and billing option must be confirmed in the deployment UI before any authorized run.
- TensorDock’s marketplace prices are host-dependent “typical”/“from” listings. Its 4090 product page advertises 1–8 GPU VMs and spot options but also states that multi-4090 supply can be difficult to secure. Do not treat the 8-GPU configuration as guaranteed availability or as a measured interconnect.
- Lambda’s public page lists 1-GPU and multi-GPU products separately. Its A100/H100/B200 prices vary by node size; the table uses the specific listed class noted. Multi-GPU node rates are not directly equivalent to a single-GPU pod.
- Hyperstack prices are public, minute-billed rates. It lists L40, not L40S, so no L40S value is imputed. Its RTX PRO 6000 offer is Server Edition, not Workstation Edition.
- CoreWeave lists these products as 8-GPU nodes; per-GPU numbers here divide the on-demand node price by eight. A single-GPU rental is not implied.
- Paperspace’s public docs list A100 and H100 products and say multi-GPU prices scale with GPU count. The A100 listing has separate 40/80 GB rates.
- Vast.ai is a dynamic host marketplace with per-second billing and both on-demand and interruptible offers. Public search pages indexed a few days before this survey showed multi-4090 and multi-5090 offers, but those are stale snapshots rather than a live quote. They are not used in the price ranking. Interruptible offers are cheaper but can be reclaimed; bandwidth/storage and host reliability also matter.

## Prediction method and confidence

For each published dense BF16 GPU, let A be its vendor peak divided by the 4090’s 165.2 TFLOP/s, and B be its vendor memory bandwidth divided by the 4090’s 1,008 GB/s. I approximate normalized throughput as:

    speedup = 1 / (compute_share / A + bandwidth_share / B + fixed_share)

The eager scenario uses the measured kernel-time split: compute 0.35, bandwidth-bound elementwise/copy/add 0.50, and remaining work 0.15. For compiled mode, there is no matching operation-level profile in the provided receipts, so I use a scenario split of 0.45 / 0.40 / 0.15, reflecting the measured compiled speedup and a plausible shift toward fused work. That compiled split is an assumption, not an additional measurement.

The low and high values are 0.75× and 1.25× of each central modeled speedup. They are sensitivity bands, not statistical confidence intervals. They cover neither every kernel-efficiency difference nor cloud host variation. Every non-baseline prediction has **low confidence** until measured with the exact recipe. The 4090 value is the measured normalization baseline. Estimates omit cold start, compilation, data loading, evaluation, checkpoint writing, thermal/power differences, CPU/RAM sharing, and cloud scheduling effects.

The model assumes the GEMM slice scales with peak BF16 ratio and the bandwidth-bound slice scales with advertised DRAM bandwidth. This is a roofline-style comparison, not a GPU simulator. It will over-predict when GEMM tiles underfill a large GPU, launch/dispatch dominates, the provider’s GPU is power-limited, or kernels fail to reach comparable efficiency. It can also under-predict when the new GPU enables a better kernel or workload packing. The fact that the 4090 is 95% busy says kernels are running; it does not show whether the current workload saturates SMs, Tensor Cores, or memory bandwidth.

## Modeled tokens/s and cost per billion tokens

“Eager” and “compiled” use the measured 4090 rates multiplied by each modeled central ratio. Cost per billion tokens is the selected public hourly rate times 1 billion divided by central tokens/s and 3,600 seconds/hour. The provider price used is the lowest public on-demand listing found among the six providers above; price/host/CPU combinations are therefore not matched. Treat the cost ranking as a screening estimate, not an invoice forecast. Unverified BF16 rows are not ranked.

| GPU class | Eager speedup low / central / high | Compiled speedup low / central / high | Central tok/s eager / compiled | Selected rate | Modeled $/B eager / compiled | Projection confidence |
|---|---:|---:|---:|---:|---:|---|
| RTX 4090 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 174.8k / 276.1k | $0.35 | $0.56 / $0.35 | Baseline measured |
| RTX 5090 | 1.06 / 1.41 / 1.77 | 1.03 / 1.37 / 1.71 | 247.2k / 378.3k | $0.60 | $0.67 / $0.44 | Low |
| L40S | 0.84 / 1.12 / 1.40 | 0.91 / 1.22 / 1.52 | 195.7k / 335.9k | $1.09 | $1.55 / $0.90 | Low |
| RTX 6000 Ada | 0.90 / 1.20 / 1.50 | 0.97 / 1.29 / 1.61 | 209.7k / 356.7k | $0.75 | $0.99 / $0.58 | Low |
| RTX PRO 6000 Blackwell Workstation | — | — | — | $2.49, edition unclear | — | Unranked: BF16 dense spec not published for this exact SKU |
| A100 40 GB PCIe | 1.15 / 1.54 / 1.92 | 1.17 / 1.56 / 1.95 | 268.8k / 431.2k | $1.99 | $2.06 / $1.28 | Low |
| A100 80 GB SXM | 1.29 / 1.72 / 2.15 | 1.28 / 1.71 / 2.13 | 300.1k / 471.2k | $1.35 | $1.25 / $0.80 | Low |
| H100 PCIe | 1.58 / 2.11 / 2.64 | 1.69 / 2.25 / 2.81 | 368.6k / 621.1k | $2.89 | $2.18 / $1.29 | Low |
| H100 SXM | 2.09 / 2.79 / 3.48 | 2.17 / 2.89 / 3.62 | 487.1k / 799.2k | $2.25 | $1.28 / $0.78 | Low |
| H200 SXM | 2.39 / 3.19 / 3.99 | 2.43 / 3.23 / 4.04 | 557.7k / 893.2k | $3.99 | $1.99 / $1.24 | Low |
| B200 | 3.14 / 4.19 / 5.24 | 3.21 / 4.28 / 5.35 | 732.3k / 1,182.7k | $6.00 | $2.28 / $1.41 | Low |
| L4 | 0.32 / 0.43 / 0.54 | 0.36 / 0.47 / 0.59 | 75.7k / 131.0k | $0.59 | $2.16 / $1.25 | Low |

For the 112M recipe, the modeled speedup rises slowly on a faster card because half the eager kernel time is bandwidth-bound tensor elementwise work, while some fixed work stays unchanged. A 5090’s 1.78× bandwidth over a 4090 does not turn the 1.37× compiled central estimate into a 1.78× end-to-end speedup. Conversely, a B200’s very high published compute and HBM bandwidth do not guarantee the modeled 4.28× result: the current tile shapes may not occupy enough of its much larger GPU.

The modeled H100 SXM compiled cost ($0.78/B) is about 2.2× the TensorDock 4090 estimate ($0.35/B) despite a 2.9× central speedup, before accounting for price comparability or provider setup. At the RunPod Secure catalog rates, one H100 SXM day is $95.76 versus $85.44 for four 4090s and $170.88 for eight. On TensorDock’s marketplace, one H100 SXM day is $54, four typical 4090 listings total $33.60/day, and eight total $67.20/day, with multi-GPU availability uncertain. These amounts show why multiple independent lanes can be a better research purchase than one faster accelerator.

## Public performance evidence and what it says about scaling

Public evidence is useful for checking direction and software limits, but it is not a clean cross-GPU prediction set for this recipe. Most reported speedruns differ in batch size, sequence length, optimizer, model structure, precision, fused kernels, token budget, and whether the reported rate includes validation or checkpointing. We therefore use them to constrain expectations and show the evidence gap rather than directly fit a universal GPU multiplier.

1. The llm.c GPT-2 124M speedrun discussion reports training on FineWeb10B and records an eight-A100 run, including an approximately 178k tokens/s 8×A100 result under a large global batch. Its own notes distinguish PCIe A100 40 GB from SXM A100 80 GB. This is a valuable small-model data point, but large-batch throughput across eight accelerators is not directly comparable to one 4090 running this 112M recipe.
2. The nanoGPT speedrun repository tracks GPT-2 124M experiments including 8×A100 and 8×H100 runs. The approximately 90-minute A100 and 45-minute H100 run comparisons include the full stack used by those contributors, not just a GPU swap.
3. The modded-nanogpt repository reports a 124M training speedrun on 8×H100 under a substantially modified architecture, optimizer and precision stack. It is evidence that stack changes can dominate generation changes; it is not a hardware-only H100 multiplier.
4. Jonathon Schwartz’s GPT-2 124M notebook records H100 throughput from a baseline around 27k tokens/s to roughly 350k after enabling BF16, FlashAttention, compilation, fused optimizer and a much larger batch. Those settings change several variables at once, so the ratio is not an H100-versus-4090 comparison.
5. Martin Mashalov’s GPT-2 124M harness measures a small MPS training setup at 4,024 tokens/s for batch 4 × sequence 256 and reports a separate hypothetical extrapolation. The author explicitly distinguishes the measured MPS run from peak-based estimates. This is useful evidence that a small-model measurement is recipe-specific.
6. MLCommons Training results include BERT-large (340M) and language-model workloads on specified systems. The benchmark suite is repeatable and useful for broad scaling/stack context, but published multi-accelerator submissions do not establish single-card parity with our sequence-256 Engram model.
7. NVIDIA’s MLPerf v3.0 H100 report describes up to 3.1× per-accelerator performance over the prior A100 result across its evaluated workloads. This supports the direction of an H100 advantage, but it combines vendor system and software choices and does not isolate this workload.
8. NVIDIA’s MLPerf v2.0 A100 report shows that software-stack optimization materially changes BERT training time on the same accelerator generation. It is another reason to benchmark the whole recipe rather than rank hardware on FLOPS alone.
9. The FlashAttention paper reports up to 3× speedup for GPT-2 at sequence length 1K and an end-to-end BERT-large improvement. The current Tensor64 profile has attention backward at only 2.6% of kernel time, so even removing that slice entirely would have a small Amdahl-limited effect on this exact short-sequence recipe.
10. FlashAttention-2 reports higher A100 efficiency for GPT-style training with sequence lengths and batch arrangements different from this workload. It demonstrates kernel and occupancy headroom, but cannot be applied as a fixed multiplier here.
11. NVIDIA’s CUDA Programming Guide explains how grid size, block count, registers and shared-memory allocation affect SM occupancy. It supports the concern that a single small-model launch may not fill the larger accelerator even when GPU utilization counters look high.
12. PyTorch’s CUDA Graph and torch.compile documentation explains that replay can reduce CPU launch overhead for static workloads, while graph capture and compilation may increase memory use and require graph-safe code. It does not promise a speedup when the workload is already GPU-bound.
13. NVIDIA’s MPS documentation says MPS can overlap kernels from separate processes and partition active threads, and documents its Linux and QNX support. It is an opportunity to pack multiple small jobs only when the GPU has underused execution resources. It does not combine their memory into one larger model.
14. NCCL documentation describes topology-aware collectives across NVLink, PCIe and network fabrics. It can make DDP available on Linux, but DDP is not automatically useful for this job: a 112M arm fits on one 4090 and communication can consume the savings from dividing a small model across cards.
15. PyTorch Distributed documentation lists Linux support for NCCL and Gloo, while Windows distributed support is more limited/prototype-oriented. The owner’s current Windows environment reports NCCL unavailable and no direct 4090-to-4090 peer access; the Linux cloud benefit is therefore concrete for distributed experiments, but not a speed guarantee.

### Where this model stops scaling

The 112M model uses batch 64 and sequence 256 per microbatch. Its largest GEMMs have meaningful work, but only a portion of measured kernel time is GEMM. The remaining dominant elementwise, copy, and residual-stream operations move FP32 tensors and are bandwidth-sensitive. Bigger HBM bandwidth may help those operations, but short kernels, kernel launch/dispatch, and incomplete SM occupancy limit scale-up. The eager activity counter is 95%, while the kernel profile reports 35% of time in GEMMs; neither number alone establishes saturated Tensor Core throughput. The exact 112M recipe needs an Nsight-class breakdown or same-container probe on each card to resolve occupancy, memory throughput, and launch gaps.

The 817M arm is different: about 20 GB peak memory makes 24 GB capacity a real constraint, so a 40–96 GB card could improve operational margin and reduce out-of-memory risk. That is a capacity benefit rather than evidence of faster 112M training. It is also worth checking allocator/optimizer-state peaks and compile mode before concluding that 24 GB is insufficient. We have no measurements here showing the 817M arm is faster per token on a larger VRAM card.

## Parallel lanes, multi-GPU availability, and Linux features

The daily program needs many seed pairs and ablations, with occasional 2–3B-token runs. That is naturally a throughput-across-experiments problem. One H100 could shorten a single run; four or eight low-cost cards can advance four or eight independent arms at once. Eight cards do not make one recipe eight times faster unless the training is distributed and the interconnect, communication volume, and software support are favorable.

| Example day | Public rate basis | Spend/day | Ideal independent lanes | Interpretation |
|---|---|---:|---:|---|
| 1× H100 SXM on RunPod | $3.99/GPU-h | $95.76 | 1 | One run; central modeled 2.9× compiled vs 4090 |
| 4× RTX 4090 on RunPod | $0.89/GPU-h each | $85.44 | 4 | Near the single H100 daily price; four seed/ablation arms |
| 8× RTX 4090 on RunPod | $0.89/GPU-h each | $170.88 | 8 | More aggregate experiments, but higher daily cost |
| 1× H100 SXM on TensorDock | $2.25/GPU-h typical | $54.00 | 1 | Marketplace rate; verify exact host and availability |
| 4× RTX 4090 on TensorDock | $0.35/GPU-h typical each | $33.60 | 4 | Attractive if four compatible hosts/VMs are available |
| 8× RTX 4090 on TensorDock | $0.35/GPU-h typical each | $67.20 | 8 | 1–8 GPU offering, but multi-4090 capacity is not guaranteed |

At 276.1k compiled tokens/s, one 200M-token arm takes about 12.1 minutes of steady training on the measured 4090, excluding startup, evaluation and checkpointing; eager takes about 19.1 minutes. Eight separate 4090 lanes can ideally finish eight such arms in parallel in about that same per-arm time. An H100 SXM at the modeled 2.9× compiled speed would take roughly 4.2 minutes for one arm, but does not provide eight separate seed results. Real rental overhead, CPU bottlenecks, data reads, and simultaneous host availability reduce these idealized comparisons.

### Multi-GPU and interruption notes

- RunPod advertises managed multi-GPU clusters for data-center parts, with public cluster pricing and region-specific capacity. Its ordinary pod catalog does not make a guaranteed 4–8×4090/5090 interconnect offer. Separate 4090 pods are independent and are best viewed as experiment lanes, not an NVLink system.
- TensorDock offers dedicated-GPU VMs and advertises up to eight RTX 4090s. Its spot VM documentation describes reclaimable instances and a bid model; interrupted jobs need resumable checkpoints, and storage can still be billed. Public product material does not specify a guaranteed multi-GPU link topology for every host.
- Lambda offers multi-GPU nodes with NVIDIA interconnect/topology depending on product. Its listed H100/A100/B200 node rates should be read as node offers, not a promise that cheaper consumer GPUs are available.
- CoreWeave and Paperspace expose multi-GPU data-center configurations, not commodity multi-4090 rentals in the cited rate pages.
- Vast.ai public listings show multi-GPU hosts and interruptible/on-demand options, but indexed multi-4090/5090 examples are stale at the time of writing. Host reliability and bandwidth vary; check a live quote before using those numbers.

### What Linux adds and what it may buy

- **FlashAttention:** Linux cloud containers can use the standard flash-attn package and CUDA kernels; the owner reports it does not run in the present Windows setup. FlashAttention’s published benefit is strongest at longer sequence lengths and attention-heavy workloads. With attention backward at 2.6% of this recipe’s kernel time, the direct expected benefit at sequence 256 is limited unless it also changes memory traffic or fusion elsewhere.
- **CUDA Graphs / compile:** PyTorch supports graph replay and compilation on CUDA. Graph replay reduces Python/CPU launch work for static shapes; torch.compile can fuse pointwise operations, which targets the current memory-heavy residual path. The 4090 already has a measured 1.58× compile speedup, but the project’s compile parity receipt fails its training-curve tolerance. Verify the approved numerical contract before adopting it for quality runs.
- **MPS:** NVIDIA MPS runs on Linux and permits concurrent work from multiple CUDA processes to share execution resources. It may raise aggregate throughput by packing separate small jobs when one job leaves SM capacity idle. It does not increase VRAM per job, eliminate memory-bandwidth contention, or guarantee that two saturated jobs run faster together. The current 95% busy reading makes this a measurement question, not a presumed win.
- **NCCL / DDP:** Linux exposes NCCL for collective communication and is the straightforward environment for multi-GPU distributed tests. Distributed data parallel helps only if one run’s compute exceeds the communication and synchronization cost. Since the dense arm fits in 24 GB, first use multi-GPU capacity for independent arms; test DDP only for the 817M/flagship case or when one run’s wall-clock target justifies the complexity.

## Minimal paid probe proposal (not authorized or performed)

**Provider:** RunPod, using one consistent public GPU catalog and a per-second-billed pod class if the deployment UI confirms that option. **GPU classes:** RTX 4090 baseline, RTX 5090, H100 PCIe. This compares a same-provider consumer baseline, a bandwidth/architecture step with publicly published BF16 specs, and a data-center accelerator. A 5090 is preferred over a bigger-memory L40S for this probe because the 112M arm already fits comfortably and 5090 measures the most plausible consumer speedup. The H100 PCIe is selected as a potentially lower-cost H100 variant; the SXM projection can be checked later if an H100 result is compelling.

Run the same 100-optimizer-step 112M dense-arm recipe on each card, with two repeats per GPU for six runs total. Keep batch, accumulation, sequence, seed, optimizer, compile setting, quantization schedule, software/container versions, and data ordering identical. The run measures steady-state tokens/s, peak allocated/reserved memory, step-time distribution, GPU clocks/power where exposed, compile and warm-up separately, and final loss/parity against the local recipe. Use the public-only data stream described in cloud GPU trial plan v1 section 4; do not upload private assets, credentials, or checkpoints. Destroy each instance and its attached volume after exporting the approved small metrics artifact. Hold the all-in cap at $30, including boot, GPU, CPU/RAM, storage, and transfer. Stop if the catalog cannot guarantee the cap or per-second billing.

This 100-step probe answers throughput and stability, not training-quality equivalence over a long run. If a card passes, a later paired 200M-token quality/parity run would need its own explicit authorization.

**Continue renting only if** the measured single-card speedup is repeatable, parity passes the already registered recipe tolerance, and the dollars per completed arm compare favorably with parallel 4090 lanes. For the 5090, require at least 1.4× measured speedup versus same-provider 4090 before allocating more money. For H100 PCIe, require at least 2.5× per-arm speedup and a clear reason to value one-run wall-clock over independent seeds; if it is below 1.5×, end the H100 idea. Stop regardless of speed if parity fails, variance is large, or startup/IO overhead consumes the savings. Consider B200 only if the H100 clears the speed threshold and a measured run demonstrates that a still faster single lane is needed. These are proposed decision thresholds, not observed outcomes.

**Exact owner-selector option text to show:**

> Authorize a capped RunPod Secure Cloud probe: RTX 4090, RTX 5090, and H100 PCIe; six identical 100-step runs of the 112M dense recipe (two repeats per GPU), using the public-only data stream from cloud GPU trial plan v1 §4. Use per-second billing, verify the deployment and full-cost estimate before launch, export only the approved metrics, then destroy each instance and attached volume. Hard cap: $30 all-in; stop if the cap or billing mode cannot be enforced. No longer quality run is included.

No account was created, no API key was used, no instance was rented, and no money was spent for this survey.

## Open questions

1. Do same-provider 4090, 5090 and H100 PCIe runs preserve the local recipe’s numerical parity and the existing compile/ eager speed ratio?
2. Is the 112M arm limited by effective DRAM bandwidth, Tensor Core occupancy, CPU launch time, or the long tail of pointwise kernels on each GPU? Need synchronized profiler evidence on the actual cloud container.
3. How much of the 817M arm’s roughly 20 GB peak is allocator reserve, optimizer state, and activation memory, and does compile mode change its fit on 24 GB?
4. Can the provider offer four or eight concurrently available 4090s with sufficient CPU/RAM and an acceptable interruption policy? Would independent jobs bottleneck on shared data transfer or object storage?
5. What does the owner prefer to optimize after seeing the selector: shorter flagship wall-clock, number of quality-controlled seed pairs per day, or lower spend per token?

## Source list

All sources below are primary manufacturer, provider, framework, benchmark-owner, paper, or project records. Provider prices were checked on October 20, 2026 around 12:58–1:06 PM PDT. Dynamic marketplace offers are marked as snapshots rather than live quotes.

### Hardware specifications

1. [NVIDIA Ada GPU Architecture whitepaper, including RTX 4090 BF16, memory and bandwidth specifications](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf).
2. [NVIDIA RTX Blackwell GPU Architecture whitepaper, including RTX 5090 BF16, VRAM and bandwidth](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf).
3. [NVIDIA L40S product specification](https://www.nvidia.com/en-us/data-center/l40s/).
4. [NVIDIA RTX 6000 Ada whitepaper appendix with dense BF16 Tensor Core rate, 48 GB and 960 GB/s](https://images.nvidia.com/aem-dam/en-zz/Solutions/technologies/NVIDIA-ADA-GPU-PROVIZ-Architecture-Whitepaper_1.1.pdf).
5. [NVIDIA RTX PRO 6000 Blackwell Workstation Edition datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/rtx-pro-6000-blackwell-workstation-edition/workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf).
6. [NVIDIA RTX PRO 6000 Blackwell Server Edition specifications, a different SKU that publishes BF16](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/).
7. [NVIDIA A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet.pdf).
8. [NVIDIA H100 Tensor Core GPU datasheet](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-tensor-core-gpu-datasheet).
9. [NVIDIA H200 product specifications](https://www.nvidia.com/en-in/data-center/h200/).
10. [NVIDIA HGX H100/H200/B200 components reference, including B200 memory configuration](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html).
11. [NVIDIA L4 product specifications](https://www.nvidia.com/en-us/data-center/l4/).

### Provider prices, availability and terms

12. [RunPod GPU pricing catalog](https://www.runpod.io/pricing).
13. [TensorDock public GPU marketplace price table](https://marketplace.tensordock.com/cloud-gpus.html).
14. [TensorDock live deployment catalog for current GPU listings](https://console.tensordock.com/deploy).
15. [TensorDock RTX 4090 product and multi-GPU availability notes](https://www.tensordock.com/gpu-4090.html).
16. [TensorDock spot VM terms](https://docs.tensordock.com/virtual-machines/spot-instances).
17. [Lambda GPU instance rates and node configurations](https://lambda.ai/instances).
18. [Hyperstack GPU pricing](https://www.hyperstack.cloud/gpu-pricing).
19. [CoreWeave public pricing](https://www.coreweave.com/pricing).
20. [DigitalOcean Paperspace GPU pricing documentation](https://docs.digitalocean.com/products/paperspace/pricing/).
21. [Vast.ai pricing and interruption model](https://vast.ai/pricing).
22. [Vast.ai CLI filtering documentation](https://cloud.vast.ai/cli/).
23. [Vast.ai indexed multi-4090 marketplace search, stale dynamic snapshot excluded from ranking](https://cloud.vast.ai/?gpu_option=rtx+4090).
24. [Vast.ai indexed multi-5090 offer page, stale dynamic snapshot excluded from ranking](https://cloud.vast.ai/create/?gpu_option=RTX+5090&offerGpuNumIn=8&ref_id=236521).

### Small-model training performance and software behavior

25. [Karpathy llm.c GPT-2 124M speedrun discussion and logs](https://github.com/karpathy/llm.c/discussions/481).
26. [nanoGPT speedrun records and 124M run configurations](https://github.com/sam-schorb/nanogpt-speedrun).
27. [Modded nanoGPT training speedrun repository](https://github.com/KellerJordan/modded-nanogpt).
28. [Jonathon Schwartz GPT-2 124M scaling notebook and H100 measurements](https://jjschwartz.github.io/blog/scaling-gpt2.html).
29. [Martin Mashalov GPT-2 124M measured training harness and method](https://github.com/MartinMashalov/gpt2-harness).
30. [MLCommons Training benchmark suite and official results](https://mlcommons.org/benchmarks/training/).
31. [NVIDIA MLPerf v3.0 report on H100 training results](https://developer.nvidia.com/blog/breaking-mlperf-training-records-with-nvidia-h100-gpus/).
32. [NVIDIA MLPerf v2.0 report on A100 training and optimization](https://developer.nvidia.com/blog/?p=49597).
33. [FlashAttention paper, measured long-sequence GPT-2 and BERT results](https://arxiv.org/abs/2205.14135).
34. [FlashAttention-2 paper and GPU training efficiency measurements](https://arxiv.org/abs/2307.08691).
35. [NVIDIA CUDA Programming Guide: kernel grids, blocks and occupancy considerations](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html).
36. [PyTorch CUDA semantics and CUDA Graph guidance](https://docs.pytorch.org/docs/stable/notes/cuda.html).
37. [PyTorch torch.compile documentation, including CUDA graph and memory behavior](https://docs.pytorch.org/docs/stable/generated/torch.compile.html).
38. [NVIDIA MPS documentation and supported use cases](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html).
39. [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/index.html).
40. [PyTorch Distributed documentation and backend support](https://docs.pytorch.org/docs/stable/distributed.html).
41. [PyTorch blog: accelerating workloads with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/).

### Tensor64 evidence used

42. [Task brief and workload fingerprint, 2026-10-20](2026-10-20_luna_task_cloud_gpu_fit_survey_v2.md).
43. [Cloud GPU trial plan v1](2026-10-20_cloud_gpu_trial_plan_v1.md).
44. [Training performance program v1](2026-10-20_training_perf_program_v1.md).
45. [Measured eager kernel profile receipt](2026-10-20_mor_kernel_profile_receipt_v1.md).
46. [Measured torch.compile throughput and parity receipt](2026-10-20_torch_compile_parity200m_receipt_v1.md).

## Final assessment

A larger GPU can shorten an individual run, but the 112M arm is not short of VRAM and spends much of its time outside large GEMMs. That limits the return from buying peak FLOPS alone. The best hardware candidate for a materially faster single run is H100 SXM; the plausible low-cost experiment is 5090. Neither projection is proven for this recipe, and current public prices do not make a single large accelerator the obvious cost winner. For the program’s many independent seed pairs and ablations, a few cheap 4090 lanes are the likely better first spend. Run the small, parity-gated cloud probe only after owner selection, then decide from measured tokens/s, parity, and cost per completed arm.
