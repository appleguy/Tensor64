# Cloud GPU fit survey for Tensor64 training (v2)

**Checked:** October 20, 2026, approximately 12:58–1:06 PM PDT
**Purpose:** estimate whether renting a different single GPU meaningfully speeds up the current training recipe, versus buying more independent training lanes.
**Evidence rule:** vendor hardware specifications and provider price pages are linked directly. Measured Tensor64 results remain separate from public benchmark results and modeled projections.

Evidence labels used below: **MEASURED** means a Tensor64 local receipt; **REPORTED** means a linked primary source or provider catalog; **ANALYTIC** means arithmetic or the stated roofline-style model; **HYPOTHESIS** means a decision to test; **UNVERIFIED** means no primary evidence establishes the claim. Public rates are a timestamped snapshot, not an availability check.

## Owner verdict

**ANALYTIC (low confidence):** H100 SXM has the highest practical projected single-run speed in this comparison, about 2.9× compiled and 2.8× eager versus the measured 4090; the model does not establish that speed on this recipe. **MEASURED:** the 112M arm uses only 7.6–8.8 GB on the local 24 GB 4090. A 5090 is a useful consumer-card probe, projected at 1.4× compiled, but its 32 GB adds capacity the 112M arm does not need. **HYPOTHESIS:** several independent 4090 lanes are the better first use of money for seed pairs and ablations; one small 4090/5090/H100 probe can test whether a faster single lane changes that choice. B200’s modeled 4.3× compiled result is especially uncertain because its much larger GPU may be underfilled. **UNVERIFIED:** no cloud instance was benchmarked and no public benchmark matches the Tensor64 recipe.

### Ranked recommendations

1. **For daily seed pairs and ablations:** start with independent 4090 lanes if several compatible hosts can be secured. This increases experiments in flight; it does not accelerate one run.
2. **For a measured consumer-card upgrade:** use the capped 4090/5090 probe below. The 5090’s projected gain is modest and does not yet justify a long rental.
3. **For a shorter flagship run:** consider H100 only if a same-recipe measurement shows a repeatable gain and shorter wall-clock is worth the higher modeled cost per token. Current projections do not support renting it by default.
4. **For the 817M arm:** consider 40–96 GB cards for memory margin after measuring the real peak and allocator reserve. That is a capacity case, not a reason to rent larger GPUs for 112M.
5. **For B200:** defer until an H100 probe shows the recipe can use a larger accelerator and a single-run deadline warrants the added cost.

**Avoid:** choosing a GPU for unused VRAM on the 112M arm; treating vendor peak TFLOP/s as achieved training speed; assuming MPS, FlashAttention, CUDA Graphs, or DDP automatically improve this short-sequence workload; and treating marketplace “from” rates or stale indexed offers as guaranteed supply.

## Workload being projected

The owner-provided dense-arm fingerprint is 112M parameters, d_model 512, three physical layers repeated four times, Engram tables, 8K vocabulary, sequence 256, batch 64 with eight gradient-accumulation steps (131,072 tokens per optimizer step), BF16 autocast with FP32 residual stream, INT4 fake-quant for the final 15% of training, and fused AdamW.

The local RTX 4090 measured 174.8k tokens/s eager and 276.1k tokens/s with torch.compile; peak allocation was 8.8 GB eager and 7.6 GB compiled. The eager profile reports 95% GPU busy, large GEMMs at about 128 TFLOP/s and 35% of kernel time, and elementwise/copy/add work on [64,256,512] FP32 tensors at about 50% of kernel time. Treat GPU busy as activity, not proof that every SM is saturated. The reported 817M arm uses about 20 GB and is a useful fit test for a 24 GB card; the 112M arm leaves most of the 4090’s VRAM unused.

These **MEASURED** Tensor64 figures come from the task fingerprint and project receipts [42–46]. They describe the current local recipe, not public benchmark measurements. The compile receipt reports a training-curve parity failure against its preregistered tolerance even though final NLL passed. Throughput alone therefore cannot authorize adopting a cloud recipe.

## Hardware and public hourly listings

Peak BF16 means dense Tensor Core throughput with FP32 accumulation, matching the arithmetic mode relevant to BF16 training. Bandwidth is vendor peak, not sustained training bandwidth. Sparse “effective” rates and FP4/AI TOPS are not substituted for dense BF16. Values refer to the named SKU where the provider’s listing exposes it.

Prices are public on-demand catalog/listing values captured on the checked date, before tax, storage, CPU/RAM supplements, transfer, or availability checks. Marketplace “from” or typical values are not quotes. A dash means I found no exact public listing for that provider/SKU, not that the provider cannot rent it. CoreWeave rates are its public 8-GPU node price divided by eight. Hyperstack’s RTX PRO 6000 Server Edition is a related but non-identical offer and is marked as such. The RTX PRO 6000 Workstation Edition rate shown by RunPod does not identify the exact edition in the public catalog; that match is unverified.

Spec source map: NVIDIA [1–11, 50]. Price source map: RunPod [12], TensorDock [13–16], Lambda [17], Hyperstack [18], CoreWeave [19], Paperspace [20]. Provider page snapshot time is 12:58–1:06 PM PDT on October 20, 2026; it records listed rates, not confirmed stock. `—` means no exact public price found during this survey.

| GPU class / variant | VRAM | Peak bandwidth | BF16 dense TFLOP/s | RunPod | TensorDock | Lambda | Hyperstack | CoreWeave | Paperspace |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | 24 GB | 1,008 GB/s | 165.2 | $0.89 | $0.35 typical | — | — | — | — |
| RTX 5090 | 32 GB | 1,792 GB/s | 209.5 | $1.19 | from $0.60 | — | — | — | — |
| L40S | 48 GB | 864 GB/s | 362.1 | $1.09 | — | — | — | $2.25/GPU | — |
| RTX 6000 Ada | 48 GB | 960 GB/s | 364.2 | $0.99 | $0.75 typical | — | — | — | — |
| RTX PRO 6000 Blackwell Workstation | 96 GB | 1,792 GB/s | — | $2.49, exact edition unclear | — | — | $1.85 for Server Edition only | — | — |
| A100 40 GB PCIe | 40 GB | 1,555 GB/s | 312 | — | — | $1.99 | — | — | $3.09, A100 listing |
| A100 80 GB SXM | 80 GB | 2,039 GB/s | 312 | $1.79, variant unclear | $1.80 typical | $2.79 in multi-GPU node | $1.60 SXM / $1.35 generic, variant unclear | $2.70/GPU | $3.18, variant unclear |
| H100 PCIe | 80 GB | 2,000 GB/s | 800 | $2.89 | — | $3.29 | — | — | $5.95 |
| H100 SXM | 80 GB | 3,350 GB/s | 989.5 | $3.99 | $2.25 typical | $4.29 single GPU | $3.20 | $6.16/GPU | — |
| H200 SXM | 141 GB | 4,800 GB/s | 989.5 | $5.29 | — | — | $3.99 | $6.31/GPU | — |
| B200 | 180 GB | 8,000 GB/s | 2,250 | $7.99 | — | $6.99 single GPU | $6.00 | $8.60/GPU | — |
| L4 | 24 GB | 300 GB/s | 121 | $0.59 | — | — | — | — | — |

The **REPORTED** 4090, 5090, RTX 6000 Ada, H100 PCIe/SXM, H200, A100, L40S, B200, and L4 specifications come from [1–11, 50]. Some dense rates are obtained by dividing vendor 2:1 structured-sparsity rates by two. B200’s 2,250 TFLOP/s is **ANALYTIC**, derived from NVIDIA’s 8-GPU 36 PFLOP/s BF16 figure with sparsity [50], divided by two and eight. The 5090 BF16 rate is 209.5 dense, not a value inferred from its 3,352 FP4 AI TOPS (RTX Blackwell whitepaper, p. 46). For the RTX PRO 6000 Workstation Edition, NVIDIA’s datasheet lists 4,000 AI TOPS with sparsity but does not provide dense BF16 in that SKU’s datasheet. It is excluded from performance and cost ranking. NVIDIA lists 1 PFLOP BF16 for the distinct Server Edition SKU; that value is not transferred to Workstation Edition. The RunPod edition match remains **UNVERIFIED**.

### Price interpretation and provider limits

- RunPod’s public price catalog exposes both consumer and data-center pod rates and has multiple security/availability classes. The selected rows use its displayed GPU rate; the exact Secure/Community pool, host, region, CPU/RAM package, and billing option must be confirmed in the deployment UI before any authorized run.
- TensorDock’s marketplace prices are host-dependent “typical”/“from” listings. Its 4090 product page advertises 1–8 GPU VMs and spot options but also states that multi-4090 supply can be difficult to secure. Do not treat the 8-GPU configuration as guaranteed availability or as a measured interconnect.
- Lambda’s public page lists 1-GPU and multi-GPU products separately. Its A100/H100/B200 prices vary by node size; the table uses the specific listed class noted. Multi-GPU node rates are not directly equivalent to a single-GPU pod.
- Hyperstack prices are public, minute-billed rates. It lists L40, not L40S, so no L40S value is imputed. Its RTX PRO 6000 offer is Server Edition, not Workstation Edition.
- CoreWeave lists these products as 8-GPU nodes; per-GPU numbers here divide the on-demand node price by eight. A single-GPU rental is not implied.
- Paperspace’s public docs list A100 and H100 products and say multi-GPU prices scale with GPU count. The A100 listing has separate 40/80 GB rates.
- Vast.ai is a dynamic host marketplace with per-second billing and both on-demand and interruptible offers. Public search pages indexed a few days before this survey showed multi-4090 and multi-5090 offers, but those are stale snapshots rather than a live quote. They are not used in the price ranking. Interruptible offers are cheaper but can be reclaimed; bandwidth/storage and host reliability also matter.

## Prediction method and confidence

For each GPU with a published dense BF16 rate, let A be its vendor peak divided by the 4090’s 165.2 TFLOP/s, and B be its vendor memory bandwidth divided by the 4090’s 1,008 GB/s. The **ANALYTIC** estimate is:

    speedup = 1 / (compute_share / A + bandwidth_share / B + fixed_share)

The eager scenario uses the **MEASURED** kernel-time split in the local profiler receipt [45]: compute 0.35, bandwidth-bound elementwise/copy/add 0.50, and remaining work 0.15. For compiled mode there is no matching operation-level profile in the receipts, so the 0.45 / 0.40 / 0.15 split is an **ANALYTIC assumption**, not a measurement. The low and high cases multiply each central estimate by 0.75 and 1.25; these sensitivity bands are not statistical confidence intervals.

Every non-baseline prediction has **low confidence** until measured with the exact recipe. The 4090 value is the measured normalization baseline [45–46]. Estimates omit cold start, compilation, data loading, evaluation, checkpoint writing, thermal/power differences, CPU/RAM sharing, and cloud scheduling effects.

The model assumes the GEMM slice scales with peak BF16 ratio and the bandwidth-bound slice scales with advertised DRAM bandwidth. This is a roofline-style comparison, not a GPU simulator. It will over-predict when GEMM tiles underfill a large GPU, launch/dispatch dominates, the provider’s GPU is power-limited, or kernels fail to reach comparable efficiency. It can also under-predict when the new GPU enables a better kernel or workload packing. The fact that the 4090 is 95% busy says kernels are running; it does not show whether the current workload saturates SMs, Tensor Cores, or memory bandwidth.

## Modeled tokens/s and cost per billion tokens

“Eager” and “compiled” use the measured 4090 rates multiplied by each modeled central ratio. Cost per billion tokens is the selected public hourly rate times 1 billion divided by central tokens/s and 3,600 seconds/hour. The selected rate is the lowest public on-demand listing with a sufficiently specific SKU match; where a provider’s A100 listing does not identify PCIe versus SXM, it remains in the price matrix but is not used for the SXM cost estimate. Provider price/host/CPU combinations are not matched, so treat this cost ranking as a screening estimate, not an invoice forecast. Unverified BF16 rows are not ranked.

| GPU class | Eager speedup low / central / high | Compiled speedup low / central / high | Central tok/s eager / compiled | Selected rate | Modeled $/B eager / compiled | Projection confidence |
|---|---:|---:|---:|---:|---:|---|
| RTX 4090 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 174.8k / 276.1k | $0.35 | $0.56 / $0.35 | Baseline measured |
| RTX 5090 | 1.06 / 1.41 / 1.77 | 1.03 / 1.37 / 1.71 | 247.2k / 378.3k | $0.60 | $0.67 / $0.44 | Low |
| L40S | 0.84 / 1.12 / 1.40 | 0.91 / 1.22 / 1.52 | 195.7k / 335.9k | $1.09 | $1.55 / $0.90 | Low |
| RTX 6000 Ada | 0.90 / 1.20 / 1.50 | 0.97 / 1.29 / 1.61 | 209.7k / 356.7k | $0.75 | $0.99 / $0.58 | Low |
| RTX PRO 6000 Blackwell Workstation | — | — | — | $2.49, edition unclear | — | Unranked: BF16 dense spec not published for this exact SKU |
| A100 40 GB PCIe | 1.15 / 1.54 / 1.92 | 1.17 / 1.56 / 1.95 | 268.8k / 431.2k | $1.99 | $2.06 / $1.28 | Low |
| A100 80 GB SXM | 1.29 / 1.72 / 2.15 | 1.28 / 1.71 / 2.13 | 300.1k / 471.2k | $1.60 | $1.48 / $0.94 | Low |
| H100 PCIe | 1.58 / 2.11 / 2.64 | 1.69 / 2.25 / 2.81 | 368.6k / 621.1k | $2.89 | $2.18 / $1.29 | Low |
| H100 SXM | 2.09 / 2.79 / 3.48 | 2.17 / 2.89 / 3.62 | 487.1k / 799.2k | $2.25 | $1.28 / $0.78 | Low |
| H200 SXM | 2.39 / 3.19 / 3.99 | 2.43 / 3.23 / 4.04 | 557.7k / 893.2k | $3.99 | $1.99 / $1.24 | Low |
| B200 | 3.14 / 4.19 / 5.24 | 3.21 / 4.28 / 5.35 | 732.3k / 1,182.7k | $6.00 | $2.28 / $1.41 | Low |
| L4 | 0.32 / 0.43 / 0.54 | 0.36 / 0.47 / 0.59 | 75.7k / 131.0k | $0.59 | $2.16 / $1.25 | Low |

For the 112M recipe, the modeled speedup rises slowly on a faster card because half the eager kernel time is bandwidth-bound tensor elementwise work, while some fixed work stays unchanged. A 5090’s 1.78× bandwidth over a 4090 does not turn the 1.37× compiled central estimate into a 1.78× end-to-end speedup. Conversely, a B200’s very high published compute and HBM bandwidth do not guarantee the modeled 4.28× result: the current tile shapes may not occupy enough of its much larger GPU.

The modeled H100 SXM compiled cost ($0.78/B) is about 2.2× the TensorDock 4090 estimate ($0.35/B) despite a 2.9× central speedup, before accounting for price comparability or provider setup. At the RunPod Secure catalog rates, one H100 SXM day is $95.76 versus $85.44 for four 4090s and $170.88 for eight. On TensorDock’s marketplace, one H100 SXM day is $54, four typical 4090 listings total $33.60/day, and eight total $67.20/day, with multi-GPU availability uncertain. These amounts show why multiple independent lanes can be a better research purchase than one faster accelerator.

## Public performance evidence and what it says about scaling

Public evidence is useful for checking direction and software limits, but it is not a clean cross-GPU prediction set for this recipe. Most reported speedruns differ in batch size, sequence length, optimizer, model structure, precision, fused kernels, token budget, and whether the reported rate includes validation or checkpointing. We therefore use them to constrain expectations and show the evidence gap rather than directly fit a universal GPU multiplier.

1. **REPORTED [25]:** llm.c’s GPT-2 124M discussion includes a roughly 178k tokens/s run on one A100 40 GB PCIe at a logged step, and a separate aggregate about 3.91M tokens/s on 8×H100. The distinction matters: the former is a useful single-card small-model point; the aggregate is not a one-card multiplier. The records use FineWeb and a different recipe.
2. **REPORTED [26]:** nanoGPT’s speedrun records include GPT-2 124M, about 1,750 steps over 0.9B FineWeb tokens on 8×H100, in roughly 20 minutes with its compiled stack. This is a multi-GPU training result, not evidence for one H100 on Tensor64.
3. **REPORTED [27]:** modded-nanogpt reports a 124M training run in under 40 seconds on 8×H100 after extensive model, optimizer, precision, and kernel changes. It demonstrates the large effect of the whole software recipe; it is not an H100-only speedup.
4. **REPORTED [28]:** Jonathon Schwartz’s GPT-2 124M measurements include about 11.4k tokens/s on an RTX 3090 and 27.0k on H100 in a baseline setup; after several changes and a much larger batch, the H100 run reached roughly 350k. Those settings change multiple variables, so the ratios are not a hardware-only comparison.
5. **REPORTED [29]:** Martin Mashalov’s GPT-2 124M harness measures 4,024 tokens/s for an MPS run at batch 4 × sequence 256 and separately labels a hypothetical extrapolation. It illustrates why measured recipe details matter.
6. **REPORTED [30]:** MLCommons Training includes BERT-large (340M) and language-model workloads with specified systems and time-to-quality methodology. Multi-accelerator submissions do not establish single-card parity with our sequence-256 Engram model.
7. **REPORTED [31]:** NVIDIA’s MLPerf v3.0 H100 report includes BERT training and reports up to 3.1× per-accelerator performance over prior A100 submissions across its workload set. It combines vendor systems and software and does not isolate this recipe.
8. **REPORTED [32]:** NVIDIA’s MLPerf v2.0 A100 report documents material software-stack effects for BERT training on the same accelerator generation. It supports benchmarking the whole recipe, not ranking GPUs on FLOPS alone.
9. **REPORTED [33]:** FlashAttention’s paper measures GPT-2 124M and BERT results, including up to 3× GPT-2 speedup at sequence length 1K. Tensor64’s attention backward is only 2.6% of kernel time, so eliminating that slice entirely has a small Amdahl-limited ceiling for this short-sequence recipe.
10. **REPORTED [34]:** FlashAttention-2 reports GPT-style training efficiency at different sequence lengths and includes GPT-3 1.3B/2.7B cases; those larger cases are excluded from the under-1B evidence count. Results still show kernel and occupancy headroom, not a fixed multiplier here.
11. **REPORTED [35]:** NVIDIA’s CUDA Programming Guide explains how grid size, block count, registers, and shared-memory allocation affect SM occupancy. A high activity counter alone cannot prove that the GPU’s SMs or Tensor Cores are saturated.
12. **REPORTED [36–37]:** PyTorch documents CUDA Graph replay and compile behavior, including reduced CPU launch overhead for static workloads and graph-safe constraints. These docs describe CUDA Graphs on CUDA, not a Linux-only feature, and promise no speedup when CPU launch work is not limiting.
13. **REPORTED [38]:** NVIDIA documents MPS for Linux and QNX and describes sharing execution resources among CUDA processes. It can help pack small jobs when there is idle execution capacity; it does not combine VRAM or guarantee gains when jobs are saturated.
14. **REPORTED [39–40]:** NCCL provides collectives for Linux multi-GPU/distributed work; PyTorch lists NCCL as the preferred CUDA backend and Windows distributed support as prototype/limited. The owner’s Windows receipt reports NCCL unavailable and no direct 4090-to-4090 peer access. Linux makes DDP easier to run; communication can still erase the benefit for a 112M arm.

The direct small-model evidence base includes at least eight separate records for models at or below 1B parameters: llm.c GPT-2 124M [25], nanoGPT GPT-2 124M [26], modded-nanogpt 124M [27], Schwartz GPT-2 124M [28], Mashalov GPT-2 124M [29], MLCommons BERT-large 340M [30], NVIDIA MLPerf BERT reports [31–32], and FlashAttention GPT-2 124M/BERT [33]. These are **REPORTED** measurements under different recipes and scales, not a matched comparison set. The MLPerf multi-GPU data and long-sequence FlashAttention data constrain possible performance but do not directly calibrate a one-GPU speedup for Tensor64.

### Where this model stops scaling

The **MEASURED** 112M model uses batch 64 and sequence 256 per microbatch. Its largest GEMMs have meaningful work, but only about 35% of profiled kernel time is GEMM. The remaining dominant elementwise, copy, and residual-stream operations move FP32 tensors and are bandwidth-sensitive. Bigger HBM bandwidth may help those operations, but short kernels, launch/dispatch, and incomplete SM occupancy can limit scale-up. The eager activity counter is 95%, while the profiler reports 35% of time in GEMMs; neither establishes saturated Tensor Core throughput. An Nsight-class breakdown or same-container probe is needed to resolve occupancy, memory throughput, and launch gaps [45].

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
- RunPod Secure prices are catalog on-demand rates and are not listed as spot; Community Cloud is a distinct peer-host pool with different reliability/security terms, not a guaranteed discount tier [12]. Lambda’s inspected on-demand page did not identify spot/preemption pricing [17].
- TensorDock offers dedicated-GPU VMs and advertises up to eight RTX 4090s. Its spot VM documentation describes reclaimable instances and a bid model, with no single fixed discount percentage; if outbid, the VM stops while storage can continue billing [15–16]. Interrupted jobs need resumable checkpoints, and public product material does not specify a guaranteed multi-GPU link topology for every host.
- Lambda offers multi-GPU nodes with NVIDIA interconnect/topology depending on product. Its listed H100/A100/B200 node rates should be read as node offers, not a promise that cheaper consumer GPUs are available.
- CoreWeave and Paperspace expose multi-GPU data-center configurations, not commodity multi-4090 rentals in the cited rate pages.
- Hyperstack lists H100 PCIe spot at $2.00/GPU-h versus $2.50 on-demand and explicitly says spot can be reclaimed; it is not a multi-4090 offer [18].
- CoreWeave lists interruptible 8-GPU cluster pricing alongside on-demand (e.g. H100 $19.51/node-h versus $49.24 on-demand; B200 $34.87 versus $68.80); these are cluster totals, subject to reclamation, not per-GPU consumer rates [19].
- Vast.ai advertises interruptible offers at 50%+ below on-demand, but they are preemptible and host-specific; indexed multi-4090/5090 pages are stale snapshots, not a live quote. Host reliability, storage, and bandwidth vary [21–24].
- No spot rate was found on the cited Paperspace public pricing page; do not infer interruptible pricing from its on-demand multi-GPU rates [20].

### What Linux adds and what it may buy

- **FlashAttention:** Linux is the officially supported path for the standard `flash-attn` package. Its upstream README says Windows may work starting with 2.3.2 but compilation still needs testing [48]; the owner reports it does not run in the current Windows setup. Published gains are strongest at long sequence lengths and attention-heavy workloads. Attention backward is only 2.6% of this recipe’s kernel time, so its direct expected gain at sequence 256 is limited unless the implementation also changes other memory traffic or fusion.
- **CUDA Graphs / compile:** PyTorch supports CUDA Graph replay on CUDA independent of Linux; this is not cloud-only [36–37]. Replay can reduce CPU launch work for static shapes, and `torch.compile` can fuse pointwise operations. The local 4090 already has a measured 1.58× compile throughput gain, but its compile receipt fails the training-curve parity tolerance [46]. Quality runs still need the numerical contract.
- **MPS:** NVIDIA documents MPS for Linux and QNX, not Windows [38, 47]. It permits concurrent work from CUDA processes and may raise aggregate throughput by packing separate jobs when one leaves execution capacity idle. It does not increase VRAM per job, remove memory-bandwidth contention, or guarantee gains when jobs are saturated. The current 95% busy counter makes this a measurement question.
- **NCCL / DDP:** Linux is the supported platform for CUDA NCCL collectives; PyTorch documents Windows distributed support as prototype/limited and without NCCL [39–40]. DDP helps only when one run’s compute exceeds communication and synchronization cost. Since the dense arm fits in 24 GB, use extra GPUs for independent arms first; test DDP only for the 817M/flagship case or a justified single-run deadline.

### What changed in 2025–26

- **REPORTED:** this comparison includes consumer RTX 5090 and RTX PRO Blackwell classes plus A100/H100/H200/B200 and their published memory tiers [2, 5–10]. For this recipe, the 5090’s bandwidth makes it a better first consumer-card probe than a high-memory workstation card.
- **REPORTED:** PyTorch 2.14’s CUDA wheel matrix lists CUDA 12.6 builds through Hopper and CUDA 13 builds for Blackwell; the release notes mark PTX support as Linux-only [47]. A cloud image should pin a CUDA 13-compatible PyTorch build for Blackwell. This is compatibility evidence, not proof of faster training.
- **REPORTED:** CUDA Graphs are documented as general CUDA functionality, while MPS remains Linux/QNX-only [36–38, 47]. The practical Linux advantages here are supported NCCL and a more straightforward FlashAttention path, not exclusive access to CUDA Graphs.
- **ANALYTIC:** provider prices were refreshed October 20, 2026 and classes missing from the archived v1 survey were added. Rates remain snapshots and should be re-quoted before any authorized rental.

## Minimal paid probe proposal (not authorized or performed)

**Provider:** RunPod, using one consistent public GPU catalog and a per-second-billed pod class if the deployment UI confirms that option. **GPU classes:** RTX 4090 baseline, RTX 5090, H100 PCIe. This compares a same-provider consumer baseline, a bandwidth/architecture step with publicly published BF16 specs, and a data-center accelerator. A 5090 is preferred over a bigger-memory L40S for this probe because the 112M arm already fits comfortably and 5090 measures the most plausible consumer speedup. The H100 PCIe is selected as a potentially lower-cost H100 variant; the SXM projection can be checked later if an H100 result is compelling.

Run the same 100-optimizer-step 112M dense-arm recipe on each card, with two repeats per GPU for six runs total. Set the probe schedule to 100 total steps so the final 15 steps exercise the recipe’s INT4 fake-quant phase. Keep batch, accumulation, sequence, seed, optimizer, compile setting, software/container versions, and data ordering identical across cards; repeat each GPU with the same seeds to measure run variance. Measure steady-state tokens/s, peak allocated/reserved memory, step-time distribution, clocks/power where exposed, compile and warm-up separately, and loss/numerical parity against a matched local short run. Use the public-only data stream described in cloud GPU trial plan v1 section 4; do not upload private assets, credentials, or checkpoints. Destroy each instance and its attached volume after exporting the approved small metrics artifact. Hold the all-in cap at $30, including boot, GPU, CPU/RAM, storage, and transfer. Stop if the catalog cannot guarantee the cap or per-second billing.

This 100-step probe answers throughput and stability, not training-quality equivalence over a long run. If a card passes, a later paired 200M-token quality/parity run would need its own explicit authorization.

**Advance to a separately authorized quality trial only if** the 100-step probe has repeatable throughput, no gross numerical divergence against the matched local short run, and its dollars per completed arm compare favorably with parallel 4090 lanes. For the 5090, require at least 1.4× measured speedup versus same-provider 4090 before proposing more spend. For H100 PCIe, require at least 2.5× per-arm speedup and a clear reason to value one-run wall-clock over independent seeds; below 1.5× ends the H100 idea. Stop if variance is large or startup/I/O erases the savings. The short probe cannot establish long-run training-curve parity; a later 200M-token quality/parity run needs separate authorization. Consider B200 only if the H100 clears the speed threshold and a measured run shows a still faster single lane is needed. These are proposed thresholds, not observed outcomes.

**Exact owner-selector option text to show:**

> Authorize a capped RunPod Secure Cloud probe: RTX 4090, RTX 5090, and H100 PCIe; six identical 100-step runs of the 112M dense recipe (two repeats per GPU), using the public-only data stream from cloud GPU trial plan v1 §4. Use per-second billing, verify all three GPU classes are selectable and confirm the full-cost estimate before launch, export only the approved metrics, then destroy each instance and attached volume. Hard cap: $30 all-in; stop if the cap or billing mode cannot be enforced. No longer quality run is included.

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

### Supplemental primary software sources

47. [PyTorch 2.14 release notes and CUDA build matrix](https://github.com/pytorch/pytorch/blob/release/2.14/RELEASE.md).
48. [FlashAttention upstream installation notes and Windows support status](https://github.com/Dao-AILab/flash-attention).
49. [NVIDIA H100 specifications in the Hopper architecture technical blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/).
50. [NVIDIA HGX B200 and B300 platform performance specifications](https://www.nvidia.com/en-us/data-center/hgx/).

The list contains 45 distinct public source URLs [1–41, 47–50] and five local Tensor64 records [42–46]. Direct locators for figures and observations used above: RTX 4090 BF16 in the Ada whitepaper p. 29 [1]; RTX 5090 p. 46 [2]; RTX 6000 Ada p. 28 [4]; A100 datasheet pp. 26–44 [7]; H100 dense/sparse comparison and memory bandwidth in NVIDIA’s Hopper technical blog and H100 datasheet [8, 49]; B200 memory in HGX component specs and its 8-GPU BF16 figure in the HGX platform table, including the sparsity footnote [10, 50]. The small-model locators are llm.c discussion logs [25], nanoGPT speedrun configuration/results [26], modded-nanogpt result history [27], Schwartz’s measurement sections [28], Mashalov’s measured-versus-projected section [29], MLCommons training methodology and BERT-large listing [30], FlashAttention paper Table 2 and Appendix E [33], CUDA Guide occupancy section [35], PyTorch CUDA Graph notes [36], NVIDIA MPS use-case page [38], and PyTorch Distributed backend support [40]. Provider rate pages and their October 20 snapshot time are identified in the price source map above. All cloud throughput values in this report remain **ANALYTIC** projections; none comes from a rented Tensor64 run.

## Final assessment

A larger GPU can shorten an individual run, but the 112M arm is not short of VRAM and spends much of its time outside large GEMMs. That limits the return from buying peak FLOPS alone. The best hardware candidate for a materially faster single run is H100 SXM; the plausible low-cost experiment is 5090. Neither projection is proven for this recipe, and current public prices do not make a single large accelerator the obvious cost winner. For the program’s many independent seed pairs and ablations, a few cheap 4090 lanes are the likely better first spend. Run the small, parity-gated cloud probe only after owner selection, then decide from measured tokens/s, parity, and cost per completed arm.
