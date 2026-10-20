# Cloud GPU fit survey for Tensor64 training (v2)

**Checked:** October 20, 2026, approximately 12:58–1:45 PM PDT for provider pages, with Vast's public offers endpoint re-queried at approximately 1:54 PM PDT.
**Purpose:** estimate whether renting a different single GPU meaningfully speeds up the current training recipe, versus buying more independent training lanes.
**Evidence rule:** vendor hardware specifications and provider price pages are linked directly. Measured Tensor64 results remain separate from public benchmark results and modeled projections.

Evidence labels used below: **MEASURED** means a Tensor64 local receipt; **REPORTED** means a linked primary source or provider catalog; **ANALYTIC** means arithmetic or the stated roofline-style model; **HYPOTHESIS** means a decision to test; **UNVERIFIED** means no primary evidence establishes the claim. Public rates are a timestamped snapshot, not an availability check.

## Owner verdict

**ANALYTIC (low confidence):** H100 SXM has the highest practical projected single-run speed in this comparison, about 2.9× compiled and 2.8× eager versus the measured 4090; the model does not establish that speed on this recipe. **MEASURED:** the 112M arm uses only 7.6–8.8 GB on the local 24 GB 4090. A 5090 is a useful consumer-card probe, projected at 1.4× compiled, but its 32 GB adds capacity the 112M arm does not need. **HYPOTHESIS:** several independent 4090 lanes are the better first use of money for seed pairs and ablations; one small 4090/5090/H100 probe can test whether a faster single lane changes that choice. B200’s modeled 4.3× compiled result is especially uncertain because its much larger GPU may be underfilled. **UNVERIFIED:** no cloud instance was benchmarked and no public benchmark matches the Tensor64 recipe.

### Direct answers to the six requested questions

1. **ANALYTIC, low confidence:** a single H100 SXM is projected at 2.79× eager / 2.89× compiled; H200 at 3.19× / 3.23×; B200 at 4.19× / 4.28×. Their low/high values are in the prediction table. That suggests a faster individual run is plausible, not that it is established on our exact recipe.
2. **REPORTED + ANALYTIC:** public evidence includes small GPT-2 runs, benchmark-owner material and framework/vendor performance records. Only the Schwartz RTX 3090-to-H100 pair can be used as a rough cross-GPU check; the recipes do not match Tensor64. See “Public small-model calibration check” and the source-opening log.
3. **ANALYTIC:** four RunPod 4090s cost $85.44/day versus $95.76/day for one H100 SXM. TensorDock's public 4090 pages disagree ($0.35, $0.37 and $0.50/GPU-hour), implying $33.60–$48/day for four; a current Vast fixed-price listing showed four 4090s at $1.76/hour ($42.24/day). These are host-specific offers, not guaranteed supply. Four/eight cards can run that many independent arms, not make one arm 4×/8× faster.
4. **REPORTED + ANALYTIC:** Linux enables the supported FlashAttention build and NCCL backend, and NVIDIA MPS; MPS helps when individual jobs leave GPU capacity idle. CUDA Graphs are already general CUDA functionality, including on Windows. At sequence 256, FlashAttention's direct opportunity is small for this recipe because attention backward is 2.6% of its profiled kernel time. None of these features is an automatic speedup.
5. **HYPOTHESIS:** the capped probe is six matched 100-step runs (two each on 4090, 5090 and H100 PCIe), per-second billing, public-only data, all-in cap $30, with a parity check and full destruction after each instance. The exact selector text appears below; no probe was launched.
6. **Likely spend choice:** for many seed pairs and ablations, several cheap independent 4090 lanes are the likeliest first spend. Test one faster class before committing to it for a flagship run; the current model expects H100 SXM to help a single run but cannot prove the gain or parity.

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

Spec source map: NVIDIA [1–11, 49–50, 52–53]. Price source map: RunPod [12], TensorDock [13–16], Lambda [17], Hyperstack [18], CoreWeave [19], Paperspace [20], and Vast [21–22, 51]. Provider pages were accessed October 20, 2026 from 12:58–1:45 PM PDT; the Vast fixed-price offers endpoint was queried again at about 1:54 PM PDT. These are listed rates, not confirmed stock. `—` means no exact public price found during this survey.

| GPU class / variant | VRAM | Peak bandwidth | BF16 dense TFLOP/s | RunPod | TensorDock | Lambda | Hyperstack | CoreWeave | Vast fixed-price offers | Paperspace† |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | 24 GB | 1,008 GB/s | 165.2 | $0.89 | $0.35 marketplace / $0.37 product / $0.50 deploy catalog | — | — | — | from $0.17 (next non-deverified offer) | — |
| RTX 5090 | 32 GB | 1,792 GB/s | 209.5 | $1.19 | from $0.60 | — | — | — | from $0.51, host-specific | — |
| L40S | 48 GB | 864 GB/s | 362.1 | $1.09 | — | — | — | $2.25/GPU | — | — |
| RTX 6000 Ada | 48 GB | 960 GB/s | 364.2 | $0.99 | $0.75 typical | — | — | — | — | — |
| RTX PRO 6000 Blackwell Workstation | 96 GB | 1,792 GB/s | — | $2.49, exact edition unclear | — | — | $1.85 for Server Edition only | — | — | — |
| A100 40 GB PCIe | 40 GB | 1,555 GB/s | 312 | — | — | $1.99 | — | — | — | $3.09, A100 listing |
| A100 80 GB SXM | 80 GB | 2,039 GB/s | 312 | $1.79, variant unclear | $1.80 typical | $2.79 in multi-GPU node | $1.60 SXM / $1.35 generic, variant unclear | $2.70/GPU | — | $3.18, variant unclear |
| H100 PCIe | 80 GB | 2,000 GB/s | **UNVERIFIED** | $2.89 | — | $3.29 | — | — | — | $5.95 |
| H100 SXM | 80 GB | 3,350 GB/s | 989.5 | $3.99 | $2.25 typical | $4.29 single GPU | $3.20 | $6.16/GPU | — | — |
| H200 SXM | 141 GB | 4,800 GB/s | 989.5 | $5.29 | — | — | $3.99 | $6.31/GPU | — | — |
| B200 | 180 GB | 8,000 GB/s | 2,250 | $7.99 | — | $6.99 single GPU | $6.00 | $8.60/GPU | — | — |
| L4 | 24 GB | 300 GB/s | 121 | $0.59 | — | — | — | — | — | — |

The **REPORTED** 4090, 5090, RTX 6000 Ada, H100 SXM, H200, A100, L40S, B200, and L4 specifications come from [1–11, 49–50]. Some dense rates are obtained by dividing vendor 2:1 structured-sparsity rates by two. B200’s 2,250 TFLOP/s is **ANALYTIC**, derived from NVIDIA’s 8-GPU 36 PFLOP/s BF16 figure with sparsity [50], divided by two and eight. The 5090 BF16 rate is 209.5 dense, not a value inferred from its 3,352 FP4 AI TOPS (RTX Blackwell whitepaper, p. 46). For standard H100 PCIe, NVIDIA's preliminary Hopper table reports 800 dense BF16 [49], but a later NVIDIA technical blog states 1,513 BF16 without explaining the discrepancy [53]; the board datasheet gives 80 GB and 2,000 GB/s but no tensor rate [52]. The exact dense rate is therefore **UNVERIFIED** and excluded from speed and cost rankings; its probe slot remains useful because the run would measure the recipe directly. For the RTX PRO 6000 Workstation Edition, NVIDIA’s datasheet lists 4,000 AI TOPS with sparsity but does not provide dense BF16 in that SKU’s datasheet. It is excluded from performance and cost ranking. NVIDIA lists 1 PFLOP BF16 for the distinct Server Edition SKU; that value is not transferred to Workstation Edition. The RunPod edition match remains **UNVERIFIED**.

### Price interpretation and provider limits

- RunPod’s public price catalog exposes both consumer and data-center pod rates and has multiple security/availability classes. The selected rows use its displayed GPU rate; the exact Secure/Community pool, host, region, CPU/RAM package, and billing option must be confirmed in the deployment UI before any authorized run.
- TensorDock’s public 4090 rate surfaces disagree: the marketplace shows $0.35 typical, its product page starts at $0.37 (and $0.20 spot), and its deployment catalog starts at $0.50. Use the deployment-catalog rate for conservative cost screening; the other pages show the listing spread, not a guaranteed quote. Its 4090 product page advertises 1–8 GPU VMs but says multi-4090 supply can be difficult to secure. No public page guarantees a particular interconnect.
- Lambda’s public page lists 1-GPU and multi-GPU products separately. Its A100/H100/B200 prices vary by node size; the table uses the specific listed class noted. Multi-GPU node rates are not directly equivalent to a single-GPU pod.
- Hyperstack prices are public, minute-billed rates. It lists L40, not L40S, so no L40S value is imputed. Its RTX PRO 6000 offer is Server Edition, not Workstation Edition.
- CoreWeave lists these products as 8-GPU nodes; per-GPU numbers here divide the on-demand node price by eight. A single-GPU rental is not implied.
- Paperspace’s public docs list A100 and H100 products and say multi-GPU prices scale with GPU count. The page says its rates were last verified July 13, 2026, so those prices are documented but **UNVERIFIED as live October 20 rates** and excluded from current price ranking. These values are shown with a dagger in the pricing matrix.
- Vast.ai has per-second fixed-price and interruptible offers [21]. Its public offers endpoint returned 33 full-card single-4090 and 38 single-5090 fixed-price listings, plus 18 listings with at least four 4090s and 35 with at least four 5090s. At about 1:54 PM PDT, the lowest returned four-card 4090 offer was $1.76/hour total ($0.44/GPU-hour) with a 0.976 reliability score; four-card 5090 listings also started at $1.76/hour, with a 0.970 score. Among single-card 4090 listings, the $0.16 minimum was marked deverified; the next fixed-price offer was $0.17 with a 0.961 reliability score. The endpoint is a live host-marketplace snapshot, not a confirmed booking; no host IDs are retained here. Interruptible bids can be reclaimed, and host reliability, storage, bandwidth, and topology vary.

## Prediction method and confidence

For each GPU with a published dense BF16 rate, let A be its vendor peak divided by the 4090’s 165.2 TFLOP/s, and B be its vendor memory bandwidth divided by the 4090’s 1,008 GB/s. The **ANALYTIC** estimate is:

    speedup = 1 / (compute_share / A + bandwidth_share / B + fixed_share)

The eager scenario uses the **MEASURED** kernel-time split in the local profiler receipt [45]: compute 0.35, bandwidth-bound elementwise/copy/add 0.50, and remaining work 0.15. For compiled mode there is no matching operation-level profile in the receipts, so the 0.45 / 0.40 / 0.15 split is an **ANALYTIC assumption**, not a measurement. The low and high cases multiply each central estimate by 0.75 and 1.25; these sensitivity bands are not statistical confidence intervals.

Every non-baseline prediction has **low confidence** until measured with the exact recipe. The 4090 value is the measured normalization baseline [45–46]. Estimates omit cold start, compilation, data loading, evaluation, checkpoint writing, thermal/power differences, CPU/RAM sharing, and cloud scheduling effects.

The model assumes the GEMM slice scales with peak BF16 ratio and the bandwidth-bound slice scales with advertised DRAM bandwidth. This is a roofline-style comparison, not a GPU simulator. It will over-predict when GEMM tiles underfill a large GPU, launch/dispatch dominates, the provider’s GPU is power-limited, or kernels fail to reach comparable efficiency. It can also under-predict when the new GPU enables a better kernel or workload packing. The fact that the 4090 is 95% busy says kernels are running; it does not show whether the current workload saturates SMs, Tensor Cores, or memory bandwidth.

### Public small-model calibration check

**REPORTED:** Schwartz's same GPT-2 124M float32 setup measured 11,381 tokens/s on RTX 3090 and 27,026 on H100, a 2.37× ratio [28]. That source reports 36 and 67 TFLOP/s as the corresponding peak FP32 rates; NVIDIA lists RTX 3090 bandwidth at 936 GB/s and H100 SXM at 3.35 TB/s [2, 49]. **ANALYTIC:** applying the model's eager split (0.35 compute / 0.50 bandwidth / 0.15 fixed) to those FP32 and bandwidth ratios predicts 2.09×; the compiled split (0.45 / 0.40 / 0.15) predicts 1.99×. The observed ratio is about 14% and 19% above those model points. This paired small-model result is the calibration check behind the ±25% sensitivity band in the tables; that band is not a statistical confidence interval.

This is only an external sanity check. Schwartz uses a different batch, precision and code path, while Tensor64 uses BF16 autocast, FP32 residuals, sequence 256 and an Engram model. A second **REPORTED** point, llm.c's single A100 40GB PCIe GPT-2 example at about 178k tokens/s, is close to Tensor64's 174.8k eager 4090 rate but uses 10B FineWeb tokens and sequence 1024 [25]. It is not a valid hardware-only comparison. Public evidence therefore constrains the uncertainty but does not supply a compatible GPU matrix from which to fit a reliable universal multiplier.

## Modeled tokens/s and cost per billion tokens

“Eager” and “compiled” use the measured 4090 rates multiplied by each modeled central ratio. Cost per billion tokens is the selected hourly rate times 1 billion divided by central tokens/s and 3,600 seconds/hour. Rates use the lowest public listing with a clear SKU match, except where provider pages conflict: the 4090 uses TensorDock's higher live deployment-catalog rate ($0.50/hour) rather than its $0.35 marketplace and $0.37 product-page floors. For the A100 SXM estimate, listings that do not identify PCIe versus SXM remain in the price matrix but are not used. Provider price/host/CPU combinations are not matched, so treat this cost table as a screening estimate, not an invoice forecast. Unverified BF16 rows are not ranked.

| GPU class | Eager speedup low / central / high | Compiled speedup low / central / high | Central tok/s eager / compiled | Selected rate | Modeled $/B eager / compiled | Projection confidence |
|---|---:|---:|---:|---:|---:|---|
| RTX 4090 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 174.8k / 276.1k | $0.50 | $0.80 / $0.50 | Baseline measured |
| RTX 5090 | 1.06 / 1.41 / 1.77 | 1.03 / 1.37 / 1.71 | 247.2k / 378.3k | $0.60 | $0.67 / $0.44 | Low |
| L40S | 0.84 / 1.12 / 1.40 | 0.91 / 1.22 / 1.52 | 195.7k / 335.9k | $1.09 | $1.55 / $0.90 | Low |
| RTX 6000 Ada | 0.90 / 1.20 / 1.50 | 0.97 / 1.29 / 1.61 | 209.7k / 356.7k | $0.75 | $0.99 / $0.58 | Low |
| RTX PRO 6000 Blackwell Workstation | — | — | — | $2.49, edition unclear | — | Unranked: BF16 dense spec not published for this exact SKU |
| A100 40 GB PCIe | 1.15 / 1.54 / 1.92 | 1.17 / 1.56 / 1.95 | 268.8k / 431.2k | $1.99 | $2.06 / $1.28 | Low |
| A100 80 GB SXM | 1.29 / 1.72 / 2.15 | 1.28 / 1.71 / 2.13 | 300.1k / 471.2k | $1.60 | $1.48 / $0.94 | Low |
| H100 PCIe | — | — | — | $2.89 | — | Unranked: exact dense BF16 rate is unverified |
| H100 SXM | 2.09 / 2.79 / 3.48 | 2.17 / 2.89 / 3.62 | 487.1k / 799.2k | $2.25 | $1.28 / $0.78 | Low |
| H200 SXM | 2.39 / 3.19 / 3.99 | 2.43 / 3.23 / 4.04 | 557.7k / 893.2k | $3.99 | $1.99 / $1.24 | Low |
| B200 | 3.14 / 4.19 / 5.24 | 3.21 / 4.28 / 5.35 | 732.3k / 1,182.7k | $6.00 | $2.28 / $1.41 | Low |
| L4 | 0.32 / 0.43 / 0.54 | 0.36 / 0.47 / 0.59 | 75.7k / 131.0k | $0.59 | $2.16 / $1.25 | Low |

For the 112M recipe, the modeled speedup rises slowly on a faster card because half the eager kernel time is bandwidth-bound tensor elementwise work, while some fixed work stays unchanged. A 5090’s 1.78× bandwidth over a 4090 does not turn the 1.37× compiled central estimate into a 1.78× end-to-end speedup. Conversely, a B200’s very high published compute and HBM bandwidth do not guarantee the modeled 4.28× result: the current tile shapes may not occupy enough of its much larger GPU.

The modeled H100 SXM compiled cost ($0.78/B) is about 1.6× the conservative TensorDock deployment-catalog 4090 estimate ($0.50/B), despite a 2.9× central speedup; provider and host terms are not matched. At the RunPod Secure catalog rates, one H100 SXM day is $95.76 versus $85.44 for four 4090s and $170.88 for eight. TensorDock's 4090 public rates span $0.35–$0.50/hour across marketplace, product, and deployment pages: four cards imply $33.60–$48/day and eight imply $67.20–$96/day, compared with $54/day for one typical H100 SXM listing. A Vast fixed-price four-4090 listing at $1.76/hour totals $42.24/day. These dynamic offers are not guaranteed supply or comparable host configurations. The same-provider RunPod comparison is the firmer daily-cost anchor; its arithmetic shows why multiple independent lanes may be a better research purchase than one faster accelerator.

## Public performance evidence and what it says about scaling

Public evidence is useful for checking direction and software limits, but it is not a clean cross-GPU prediction set for this recipe. Most reported speedruns differ in batch size, sequence length, optimizer, model structure, precision, fused kernels, token budget, and whether the reported rate includes validation or checkpointing. We therefore use them to constrain expectations and show the evidence gap rather than directly fit a universal GPU multiplier.

1. **REPORTED [25]:** llm.c’s GPT-2 124M discussion includes a roughly 178k tokens/s run on one A100 40 GB PCIe at a logged step, and a separate aggregate about 3.91M tokens/s on 8×H100. The distinction matters: the former is a useful single-card small-model point; the aggregate is not a one-card multiplier. The records use FineWeb and a different recipe.
2. **REPORTED [26]:** nanoGPT's README says the reproduction commands should finish in under 20 minutes on 8×H100; its history table reports a 4.66-minute record for 124M active parameters to 3.28 validation loss on 0.9B FineWeb tokens. The run is multi-GPU, and this repository is forked from modded-nanogpt, so these are related records rather than independent benchmark lineages [26–27].
3. **REPORTED [27]:** modded-nanogpt's README reports under 40 seconds on 8×H100 and under 330M tokens after architecture, optimizer, precision and kernel changes. Its repository heading still says “in 90 seconds”; retain the body claim with that inconsistency visible. This is a whole-recipe result, not an H100-only speedup.
4. **REPORTED [28]:** Jonathon Schwartz's GPT-2 124M measurements show 11.4k tokens/s on RTX 3090 and 27.0k on H100 for the initial float32 setup. The same sequence of changes raises H100 throughput through BF16, FlashAttention, torch.compile and fused AdamW/Tensor Cores; a much larger 65K batch reaches roughly 350k. The batch and software changes prevent treating that final number as a hardware-only comparison.
5. **REPORTED [29]:** Martin Mashalov's GPT-2 124M MPS harness measures 4,024 tokens/s at batch 4 × sequence 256, then compares operator-level roofline estimates against measured kernels. It runs on an Apple M3, not a CUDA GPU; it supports the memory-bound-versus-compute-bound analysis but is not a cloud GPU speed point.
6. **REPORTED [30]:** MLCommons Training documents a time-to-quality methodology and publishes benchmark results across submitted systems. I did not extract a directly comparable single-card small-model rate from this page, so it is methodology context rather than a speed datapoint for this workload.
7. **REPORTED [31]:** NVIDIA’s MLPerf v3.0 H100 report includes BERT training and reports up to 3.1× per-accelerator performance over prior A100 submissions across its workload set. It combines vendor systems and software and does not isolate this recipe.
8. **REPORTED [32]:** NVIDIA’s MLPerf v2.0 A100 report documents material software-stack effects for BERT training on the same accelerator generation. It supports benchmarking the whole recipe, not ranking GPUs on FLOPS alone.
9. **REPORTED [33]:** FlashAttention's paper reports GPT-2 small training on 8×A100 with 3.5× speedup over HuggingFace (9.5 to 2.7 days) and 1.7× over Megatron-LM; GPT-2 medium shows 3.0× and 1.7×, respectively. The paper also reports BERT-large time-to-quality results on 8×A100. These are multi-GPU long-training results, not a single-GPU scaling factor, and the attention opportunity is much smaller in Tensor64's sequence-256 profile.
10. **REPORTED [34]:** FlashAttention-2 reports GPT-style training efficiency at different sequence lengths and includes GPT-3 1.3B/2.7B cases; those larger cases are excluded from the under-1B evidence count. Results still show kernel and occupancy headroom, not a fixed multiplier here.
11. **REPORTED [35]:** NVIDIA’s CUDA Programming Guide explains how grid size, block count, registers, and shared-memory allocation affect SM occupancy. A high activity counter alone cannot prove that the GPU’s SMs or Tensor Cores are saturated.
12. **REPORTED [36–37]:** PyTorch documents CUDA Graph replay and compile behavior, including reduced CPU launch overhead for static workloads and graph-safe constraints. These docs describe CUDA Graphs on CUDA, not a Linux-only feature, and promise no speedup when CPU launch work is not limiting.
13. **REPORTED [38]:** NVIDIA documents MPS for Linux and QNX and describes sharing execution resources among CUDA processes. It can help pack small jobs when there is idle execution capacity; it does not combine VRAM or guarantee gains when jobs are saturated.
14. **REPORTED [39–40]:** NVIDIA describes NCCL as a GPU-to-GPU communication library; PyTorch lists NCCL as the preferred CUDA backend on Linux and Windows distributed support as prototype/limited without NCCL. The owner's Windows receipt reports NCCL unavailable and no direct 4090-to-4090 peer access. Linux makes DDP easier to run; communication can still erase the benefit for a 112M arm.

Ten distinct primary performance pages were opened and inspected for the claims in this section [25–34]. Eight contain training records for models at or below 1B parameters: the GPT-2 pages [25–29], the BERT training reports [31–32], and FlashAttention's GPT-2 small/medium results [33]. MLCommons [30] supplies methodology context, while the larger-model cases in FlashAttention-2 [34] are not included in that count. nanoGPT and modded-nanogpt are related records, and the MLPerf and FlashAttention results are multi-GPU; these are not eight independent cross-GPU datapoints. All are **REPORTED** under different recipes and scales, not a matched comparison set. They constrain the uncertainty but do not directly calibrate a one-GPU speedup for Tensor64.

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
| 4× RTX 4090 on TensorDock | $0.35–$0.50/GPU-h across public pages | $33.60–$48.00 | 4 | Pages disagree; 1–8 GPU availability is uncertain |
| 8× RTX 4090 on TensorDock | $0.35–$0.50/GPU-h across public pages | $67.20–$96.00 | 8 | Pages disagree; multi-4090 capacity is not guaranteed |
| 4× RTX 4090 on Vast.ai | $1.76/hour total fixed-price listing | $42.24 | 4 | Live API snapshot; one host-specific offer, not confirmed supply |

At 276.1k compiled tokens/s, one 200M-token arm takes about 12.1 minutes of steady training on the measured 4090, excluding startup, evaluation and checkpointing; eager takes about 19.1 minutes. Eight separate 4090 lanes can ideally finish eight such arms in parallel in about that same per-arm time. An H100 SXM at the modeled 2.9× compiled speed would take roughly 4.2 minutes for one arm, but does not provide eight separate seed results. Real rental overhead, CPU bottlenecks, data reads, and simultaneous host availability reduce these idealized comparisons.

### Multi-GPU and interruption notes

- RunPod advertises managed multi-GPU clusters for data-center parts, with public cluster pricing and region-specific capacity. Its ordinary pod catalog does not make a guaranteed 4–8×4090/5090 interconnect offer. Separate 4090 pods are independent and are best viewed as experiment lanes, not an NVLink system.
- RunPod Secure prices are catalog on-demand rates and are not listed as spot; Community Cloud is a distinct peer-host pool with different reliability/security terms, not a guaranteed discount tier [12]. Lambda’s inspected on-demand page did not identify spot/preemption pricing [17].
- TensorDock offers dedicated-GPU VMs and advertises up to eight RTX 4090s. Its spot VM documentation describes reclaimable instances and a bid model, with no single fixed discount percentage; if outbid, the VM stops while storage can continue billing [15–16]. Interrupted jobs need resumable checkpoints, and public product material does not specify a guaranteed multi-GPU link topology for every host.
- Lambda offers multi-GPU nodes with NVIDIA interconnect/topology depending on product. Its listed H100/A100/B200 node rates should be read as node offers, not a promise that cheaper consumer GPUs are available.
- CoreWeave and Paperspace expose multi-GPU data-center configurations, not commodity multi-4090 rentals in the cited rate pages.
- Hyperstack lists H100 PCIe spot at $2.00/GPU-h versus $2.50 on-demand and explicitly says spot can be reclaimed; it is not a multi-4090 offer [18].
- CoreWeave lists interruptible 8-GPU cluster pricing alongside on-demand (H100 $19.71/node-h versus $49.24 on-demand; B200 $34.11 versus $68.80); these are cluster totals, subject to reclamation, not per-GPU consumer rates [19].
- Vast.ai's public indexed multi-4090/5090 pages [23–24] are stale snapshots, but its unauthenticated fixed-price offers endpoint was queried during this survey [51]. A filter for full-card, rentable, non-bid listings showed multi-GPU supply at that moment; the live offer is host-specific and can disappear. Vast's interruptible offers are reclaimable and advertised as 50%+ below on-demand [21]. Host reliability, storage, bandwidth, and topology vary.
- No spot rate was found on the cited Paperspace public pricing page; do not infer interruptible pricing from its on-demand multi-GPU rates [20].

### What Linux adds and what it may buy

- **FlashAttention:** Linux is the officially supported path for the standard `flash-attn` package. Its upstream README says Windows may work starting with 2.3.2 but compilation still needs testing [48]; the owner reports it does not run in the current Windows setup. Published gains are strongest at long sequence lengths and attention-heavy workloads. Attention backward is only 2.6% of this recipe’s kernel time, so its direct expected gain at sequence 256 is limited unless the implementation also changes other memory traffic or fusion.
- **CUDA Graphs / compile:** PyTorch supports CUDA Graph replay on CUDA independent of Linux; this is not cloud-only [36–37]. Replay can reduce CPU launch work for static shapes, and `torch.compile` can fuse pointwise operations. The local 4090 already has a measured 1.58× compile throughput gain, but its compile receipt fails the training-curve parity tolerance [46]. Quality runs still need the numerical contract.
- **MPS:** NVIDIA documents MPS for Linux and QNX, not Windows [38, 47]. It permits concurrent work from CUDA processes and may raise aggregate throughput by packing separate jobs when one leaves execution capacity idle. It does not increase VRAM per job, remove memory-bandwidth contention, or guarantee gains when jobs are saturated. The current 95% busy counter makes this a measurement question.
- **NCCL / DDP:** Linux is the supported platform for CUDA NCCL collectives; PyTorch documents Windows distributed support as prototype/limited and without NCCL [39–40]. DDP helps only when one run’s compute exceeds communication and synchronization cost. Since the dense arm fits in 24 GB, use extra GPUs for independent arms first; test DDP only for the 817M/flagship case or a justified single-run deadline.

### What changed in 2025–26

- **REPORTED:** this comparison includes consumer RTX 5090 and RTX PRO Blackwell classes plus A100/H100/H200/B200 and their published memory tiers [2, 5–10]. For this recipe, the 5090’s bandwidth makes it a better first consumer-card probe than a high-memory workstation card.
- **REPORTED:** PyTorch 2.14 provides CUDA 12.6 and CUDA 13.0/13.2 builds; CUDA 13 builds list Blackwell, with the `+PTX` path Linux-only. CUDA 13.0 is the default wheel. A cloud image should pin a CUDA 13-compatible PyTorch build for Blackwell; this is compatibility evidence, not proof of faster training [47].
- **REPORTED:** CUDA Graphs are documented as general CUDA functionality, while MPS remains Linux/QNX-only [36–38, 47]. The practical Linux advantages here are supported NCCL and a more straightforward FlashAttention path, not exclusive access to CUDA Graphs.
- **ANALYTIC:** provider prices were refreshed October 20, 2026 and classes missing from the archived v1 survey were added. Rates remain snapshots and should be re-quoted before any authorized rental.

## Minimal paid probe proposal (not authorized or performed)

**Provider:** RunPod, using one consistent public GPU catalog and a per-second-billed pod class if the deployment UI confirms that option. **GPU classes:** RTX 4090 baseline, RTX 5090, H100 PCIe. This compares a same-provider consumer baseline, a bandwidth/architecture step with publicly published BF16 specs, and a data-center accelerator. A 5090 is preferred over a bigger-memory L40S for this probe because the 112M arm already fits comfortably and 5090 measures the most plausible consumer speedup. The H100 PCIe is selected as a potentially lower-cost H100 variant; NVIDIA's public PCIe BF16 figures conflict, so this paired probe would measure its speed directly rather than borrow an unverified roofline rate. The SXM projection can be checked later if an H100 result is compelling.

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

All sources below are primary manufacturer, provider, framework, benchmark-owner, paper, or project records. Provider pages were checked on October 20, 2026 between 12:58 PM and 1:45 PM PDT; the Vast fixed-price endpoint was refreshed at about 1:54 PM PDT. Dynamic marketplace offers are snapshots, not guaranteed live quotes.

### Hardware specifications

1. [NVIDIA Ada GPU Architecture whitepaper, including RTX 4090 BF16, memory and bandwidth specifications](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf).
2. [NVIDIA RTX Blackwell GPU Architecture whitepaper, including RTX 5090 BF16, VRAM and bandwidth](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf).
3. [NVIDIA L40S product specification](https://www.nvidia.com/en-us/data-center/l40s/).
4. [NVIDIA RTX 6000 Ada whitepaper appendix with dense BF16 Tensor Core rate, 48 GB and 960 GB/s](https://images.nvidia.com/aem-dam/en-zz/Solutions/technologies/NVIDIA-ADA-GPU-PROVIZ-Architecture-Whitepaper_1.1.pdf).
5. [NVIDIA RTX PRO 6000 Blackwell Workstation Edition datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/rtx-pro-6000-blackwell-workstation-edition/workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf).
6. [NVIDIA RTX PRO 6000 Blackwell Server Edition specifications, a different SKU that publishes BF16](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/).
7. [NVIDIA A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet.pdf).
8. [NVIDIA H100 GPU product specifications](https://www.nvidia.com/en-us/data-center/h100/).
9. [NVIDIA H200 product specifications](https://www.nvidia.com/en-us/data-center/h200/).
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
51. [Vast.ai public GPU offers API endpoint, queried without account or API key](https://console.vast.ai/api/v0/bundles/).

### Small-model training performance and software behavior

25. [Karpathy llm.c GPT-2 124M speedrun discussion and logs](https://github.com/karpathy/llm.c/discussions/481).
26. [nanoGPT speedrun records and 124M run configurations](https://github.com/sam-schorb/nanogpt-speedrun).
27. [Modded nanoGPT training speedrun repository](https://github.com/KellerJordan/modded-nanogpt).
28. [Jonathon Schwartz GPT-2 124M scaling notebook and H100 measurements](https://jjschwartz.github.io/blog/scaling-gpt2.html).
29. [Martin Mashalov GPT-2 124M measured training harness and method](https://github.com/MartinMashalov/gpt2-harness).
30. [MLCommons Training benchmark suite and official results](https://mlcommons.org/benchmarks/training/).
31. [NVIDIA MLPerf v3.0 report on H100 training results](https://developer.nvidia.com/blog/breaking-mlperf-training-records-with-nvidia-h100-gpus/).
32. [NVIDIA MLPerf v2.0 report on A100 training and optimization](https://developer.nvidia.com/blog/?p=49597).
33. [FlashAttention paper, measured long-sequence GPT-2 and BERT results](https://arxiv.org/html/2205.14135).
34. [FlashAttention-2 paper and GPU training efficiency measurements](https://arxiv.org/html/2307.08691).
35. [NVIDIA CUDA Programming Guide: kernel grids, blocks and occupancy considerations](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html).
36. [PyTorch 2.14 CUDA semantics and CUDA Graph guidance](https://docs.pytorch.org/docs/2.14/notes/cuda.html).
37. [PyTorch 2.14 torch.compile FAQ, including kernel fusion and graph behavior](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_faq.html).
38. [NVIDIA MPS documentation and supported use cases](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html).
39. [NVIDIA NCCL 2.32 setup guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/setup.html).
40. [PyTorch 2.14 Distributed documentation and backend support](https://docs.pytorch.org/docs/2.14/distributed.html).
41. [PyTorch blog: accelerating workloads with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/).

### Tensor64 evidence used

42. [Task brief and workload fingerprint, 2026-10-20](2026-10-20_luna_task_cloud_gpu_fit_survey_v2.md).
43. [Cloud GPU trial plan v1](2026-10-20_cloud_gpu_trial_plan_v1.md).
44. [Training performance program v1](2026-10-20_training_perf_program_v1.md).
45. [Measured eager kernel profile receipt](2026-10-20_mor_kernel_profile_receipt_v1.md).
46. [Measured torch.compile throughput and parity receipt](2026-10-20_torch_compile_parity200m_receipt_v1.md).

### Supplemental primary software sources

47. [PyTorch release compatibility matrix and PyTorch 2.14 CUDA support matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md).
48. [FlashAttention upstream installation notes and Windows support status](https://github.com/Dao-AILab/flash-attention).
49. [NVIDIA H100 specifications in the Hopper architecture technical blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/).
50. [NVIDIA HGX B200 and B300 platform performance specifications](https://www.nvidia.com/en-us/data-center/hgx/).
52. [NVIDIA H100 PCIe board brief, with memory and bandwidth specifications](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf).
53. [NVIDIA H100 PCIe system performance blog containing a conflicting 1,513 BF16 TFLOP/s statement](https://developer.nvidia.com/blog/nvidia-h100-system-sets-records-for-hpc-and-generative-ai-financial-risk-calculations/).

The list contains 48 distinct public source URLs [1–41, 47–53] and five local Tensor64 records [42–46]. Direct locators for figures and observations used above: RTX 4090 BF16 in the Ada whitepaper p. 29 [1]; RTX 5090 p. 46 [2]; RTX 6000 Ada p. 28 [4]; A100 datasheet p. 1 [7]; H100 SXM dense/sparse comparison in NVIDIA’s Hopper technical blog [49] and H100 product table [8]; standard H100 PCIe memory/bandwidth in the board brief [52]. The PCIe dense BF16 conflict is between NVIDIA's preliminary 800/1,600 table [49] and its later 1,513 BF16 statement [53], so the exact rate stays **UNVERIFIED**. B200 memory is in HGX component specs and its 8-GPU BF16 figure is in the HGX platform table with its sparsity footnote [10, 50]. All 44 source URLs opened for this survey, their body locators and what was checked are recorded below. Provider rates are catalog/listing snapshots rather than confirmed supply. All cloud throughput values in this report remain **ANALYTIC** projections; none comes from a rented Tensor64 run.

### Primary-source opening log

This log records 44 distinct primary source URLs actually opened and read in the page body, source repository, API response, or paper body. The performance evidence includes ten distinct primary pages [25–34]; some share benchmark lineage or report multi-GPU runs, as noted above. Source-list entries not shown below are not included in this opened-source count.

| Source | Body locator opened | What was checked |
|---|---|---|
| [1] NVIDIA Ada whitepaper | Appendix A, p. 29; downloaded with `curl` and read via extracted PDF text after web PDF open failed | RTX 4090 BF16 peak, 24 GB and bandwidth |
| [2] NVIDIA RTX Blackwell whitepaper | Table 3, p. 46 | RTX 5090/4090/3090 memory sizes, bandwidth and tensor performance |
| [3] NVIDIA L40S product page | Product specifications, lines 275–287 | 48 GB, bandwidth and dense/sparse BF16 figures |
| [4] NVIDIA RTX 6000 Ada whitepaper | Appendix, p. 28 | 48 GB, bandwidth and dense BF16 figure |
| [5] NVIDIA RTX PRO 6000 Workstation datasheet | Full 3-page datasheet, pp. 1–3 | 96 GB, bandwidth and absence of a dense BF16 listing for this SKU |
| [6] NVIDIA RTX PRO 6000 Server Edition page | Specifications, lines 175–188 | Distinct Server SKU's BF16 and bandwidth; not transferred to Workstation SKU |
| [7] NVIDIA A100 datasheet | p. 1, lines 29–56 | BF16 rates, memory, bandwidth and sparsity footnote |
| [8] NVIDIA H100 GPU product page | Product specifications, lines 119–146 | H100 SXM and NVL sparse BF16/FP16 rates, memory, bandwidth and form factor |
| [9] NVIDIA H200 product page | Specifications, lines 117–145 | H200 SXM/NVL sparse BF16/FP16 rates, memory, bandwidth and preliminary-specification footnotes |
| [10] NVIDIA HGX component guide | Table 1, lines 44–56 | H100/H200/B200 per-GPU memory and bandwidth |
| [11] NVIDIA L4 product page | Specifications, lines 125–140 | 24 GB, 300 GB/s and BF16 peak |
| [12] RunPod pricing | Updated date/terms lines 6–36; H100/5090/4090 rows lines 141–176, 342–360, 423–441 | Listed hourly rates and visible Secure/Community and billing controls |
| [13] TensorDock GPU marketplace | Product rates, lines 53–78 | H100 SXM, A100 SXM and RTX 4090 public listings |
| [14] TensorDock deployment catalog | Current catalog lines 73–79 | Deployment-page 4090 and 5090 listing floors; compared with other TensorDock pages |
| [15] TensorDock RTX 4090 product page | Rates lines 58–60 and product/spot detail lines 115–134 | Separate $0.37 on-demand and $0.20 spot starts; 1–8 GPU supply caveat and storage billing |
| [16] TensorDock spot terms | Lines 2–30 | Beta status, bid model, reclaim behavior and storage billing |
| [17] Lambda instance page | Lines 117–155 | 1–8 GPU products, per-minute billing and rates |
| [18] Hyperstack price page | On-demand lines 27–122; spot terms lines 253–276 | SKU rates, per-minute billing and H100 PCIe spot/reclaim terms |
| [19] CoreWeave pricing | HGX H100/H200 lines 338–380; B200 lines 163–205 | 8-GPU node prices, spot totals and per-GPU arithmetic inputs |
| [20] Paperspace pricing docs | Lines 37–92 | Hourly billing, stopped-instance billing and multi-GPU rate basis |
| [21] Vast.ai pricing | Lines 39–75 | Live marketplace framing, per-second on-demand and interruptible terms |
| [25] Karpathy llm.c discussion | Training setup and A100 log lines 226–236 | 124M, 10B-token setup, price, sequence/batch context and measured A100 40GB throughput |
| [26] nanoGPT speedrun repository | Run description lines 187–202; record history lines 212–227; fork notice lines 115–118 | Token budget, expected rerun time, 4.66-minute record and lineage |
| [27] modded-nanogpt repository | README lines 207–222 | 8×H100 target, reported under-40-second result, token count and recipe changes |
| [28] Schwartz GPT-2 measurements | Hardware and MFU sections lines 92–125, 165–179, 355–367 | RTX 3090/H100 measured rates, float32 setup and software/batch progression |
| [29] Mashalov GPT-2 harness | Roofline and MFU sections lines 326–353 | M3 MPS measured throughput, operator roofline comparisons and limitations |
| [30] MLCommons Training benchmark page | Methodology/results overview, lines 145–159 | Time-to-quality methodology and scope; no directly comparable small-model single-GPU rate extracted |
| [31] NVIDIA MLPerf v3.0 H100 report | Summary lines 22–27; BERT section lines 76–87 | H100 per-accelerator claims and workload-specific software/data optimizations |
| [32] NVIDIA MLPerf v2.0 A100 report | Same-generation comparison and table lines 51–64 | Demonstrated software-stack effects on A100 benchmark outcomes |
| [33] FlashAttention paper | Full paper, Table 2, p. 7, lines 557–575 | GPT-2 small/medium times and 8×A100 speedups |
| [34] FlashAttention-2 paper | Full paper, §4.2, p. 10, lines 947–962 and Table 1, p. 11, lines 1075–1082 | Multi-GPU performance at 2K/8K context; larger models separated from the ≤1B set |
| [35] NVIDIA CUDA Programming Guide | Kernel launch/occupancy section, lines 802–838 | Grid/block/resource limits and occupancy definition |
| [36] PyTorch 2.14 CUDA notes | CUDA Graphs section, lines 1167–1227 | Capture/replay behavior, CPU launch-overhead benefit and constraints |
| [37] PyTorch 2.14 compiler FAQ | Fusion and speedup guidance, lines 461–471; graph-related caveats lines 535–538 | Pointwise fusion, graph behavior and the need to benchmark actual code |
| [38] NVIDIA MPS guide | Use cases and OS limits, lines 22–40 | Under-occupancy fit case and Linux/QNX support |
| [39] NVIDIA NCCL 2.32 setup guide | Lines 7–24 | NCCL's GPU-to-GPU communications role and setup constraints |
| [40] PyTorch 2.14 Distributed docs | Backend/platform sections, lines 3850–3879 | Linux stable/NCCL backend, Windows prototype/no NCCL, backend guidance |
| [47] PyTorch release matrix | PyTorch 2.14 CUDA support matrix, lines 254–266 | CUDA 12.6/13.0/13.2 architecture support and Linux-only `+PTX` note |
| [48] FlashAttention repository | Installation/platform and CUDA support, lines 297–328 | Linux install requirement, Windows caveat, CUDA and GPU support |
| [49] NVIDIA Hopper architecture blog | H100 table lines 115–128 and bandwidth lines 254–257 | H100 dense/sparse FP32/BF16, form factors and bandwidth |
| [50] NVIDIA HGX platform page | B200 table and footnotes, lines 124–144 | 8-GPU BF16 sparse/dense interpretation, memory and bandwidth |
| [51] Vast.ai public offers API | Read-only `curl` request; fixed-price query filters `is_bid=false`, full GPU, rentable, exact GPU and card count | Live listing counts and hourly GPU-bundle rates; no account, API key, host IDs or instance actions |
| [52] NVIDIA H100 PCIe board brief | PDF pp. 2–4, lines 67–74, 92–136 | Exact PCIe SKU, 80 GB memory and 2,000 GB/s bandwidth; no tensor throughput figure |
| [53] NVIDIA H100 system performance blog | Lines 69–72 | Conflicting 1,513 TFLOP/s BF16 statement for PCIe; scope/sparsity basis not stated |

Access exceptions: an earlier attempt to read NVIDIA's H100 product datasheet returned an embedded viewer; the H100 PCIe board brief [52] was opened directly and supplies memory/bandwidth but no tensor rate. The NVIDIA sources disagree on H100 PCIe BF16 throughput [49, 53], so the unresolved value stays unverified. The initial NCCL top-level index failed to render and its curl response was a short HTML page; the current NCCL setup page [39] opened successfully and PyTorch's versioned backend documentation [40] supports the platform statement. The Ada whitepaper [1] failed in the web PDF viewer but was read after a successful curl download and local PDF text extraction.

## Final assessment

A larger GPU can shorten an individual run, but the 112M arm is not short of VRAM and spends much of its time outside large GEMMs. That limits the return from buying peak FLOPS alone. The best hardware candidate for a materially faster single run is H100 SXM; the plausible low-cost experiment is 5090. Neither projection is proven for this recipe, and current public prices do not make a single large accelerator the obvious cost winner. For the program’s many independent seed pairs and ablations, a few cheap 4090 lanes are the likely better first spend. Run the small, parity-gated cloud probe only after owner selection, then decide from measured tokens/s, parity, and cost per completed arm.
