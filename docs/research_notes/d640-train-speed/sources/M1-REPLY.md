Tensor64 D640 training performance: integration review

Primary recommendation: Prioritize compiler and telemetry optimization on the exact D640 architecture, retain independent GPU training arms as the default, and use Runpod only when a measured workload-specific advantage justifies its cost.

The research establishes three important boundaries:

Tensor64 has measured substantial speed improvements on earlier models, including approximately 1.96× throughput from compilation plus deferred telemetry compared with eager execution on a 112M-parameter arm. That is not yet a validated D640 speedup.

The existing Windows two-4090 DDP experiment was dramatically slower, delivering 33,608 aggregate tokens/s against 187,246 on one GPU. This rules against repeating that configuration, but does not rule out correctly implemented Linux/NCCL data parallelism.

No matched, full-training-step D640 benchmark exists across the target GPUs and Runpod offerings. Consequently, the research cannot establish an actual D640 cost per billion tokens. Published GPU prices and dense-model benchmarks are useful planning inputs, not substitutes for that measurement.

The official Runpod pricing page currently displays Secure Cloud rates of $0.89/hour for RTX 4090, $1.39/hour for RTX 5090, $2.89/hour for H100 PCIe and $4.39/hour for H100 SXM. These are published prices, not guarantees of available inventory. 
Runpod

Five highest-priority experiments and adoptions

One important correction emerged from the original receipts: static MoE dispatch was already adopted for an earlier Tensor64 MoE configuration. The initial worker receipt was incomplete, but the later lead ledger documents the completed two-seed validation at 200M tokens. Static dispatch is also already the D640 trainer's default.

That changes the integration objective from implement static routing to verify its performance and correctness on D640.

Priority

	

Action

	

Measured evidence and possible gain

	

Effort




1

	

D640 torch.compile × deferred/device telemetry A/B

	

Tensor64 112M: compile 1.53–1.59× eager; telemetry another +23.6% over compiled. Exact D640 gain unknown.

	

Low–medium




2

	

Profile D640 recurrence, MoE, Engram and QAT; test existing optimized kernels

	

Earlier MoE: 1.51–1.68× static versus legacy under compile, with completed parity checks. D640 incremental gain unknown because static is already enabled.

	

Low diagnostic, medium–high optimization




3

	

Measure input stalls, padding waste, batch geometry and synchronization

	

No established D640 speedup. Earlier compiled microbatch adjustment gained only 4.8% and was not adopted.

	

Very low diagnostic




4

	

Run independent training arms across released GPUs

	

Two independent 4090s might provide 1.8–2.0× aggregate experiment throughput, not single-run acceleration. This remains unmeasured on D640.

	

Low implementation, scheduling-dependent




5

	

Targeted FP8 linear-layer experiment

	

External 0.5B/4090 study: +20% versus BF16; other small-model experiments show regressions. D640 benefit could be zero or negative.

	

High

The cheapest discriminating test is a short, matched D640 compiler/telemetry factorial on a future authorized GPU slot, using identical token order and microbatch geometry. Compare warmed full-training-step throughput, cold-start amortization, memory, graph breaks, MoE routing, and validation loss. Only advance a consistent improvement to a two-seed 200M-token acceptance run.

PyTorch's compilation documentation and an independent 124M GPT-2 benchmark support this ordering. That benchmark measured compile improvements of 13.4% on RTX 4090 and 26.5% on H100, while checkpointing reduced throughput when memory was not the limiting factor. 
GitHub

Important lower-ranked options

BF16 should remain the baseline. The trainer already uses it, and the CUDA optimizer path already selects fused AdamW. The earlier Tensor64 profile attributed only approximately 0.6% of step time to AdamW, so optimizer-kernel tuning is unlikely to be a leading whole-step improvement without a new D640 profile.

NorMuon deserves a separate time-to-quality study. Earlier Tensor64 runs showed improved validation NLL, but roughly 3–9% lower token throughput, with gains shrinking over longer training. Its mixed parameter-group coverage is particularly important for Engram and MoE. It is not an established D640 tokens/s optimization.

FP8 is hardware- and shape-dependent. NVIDIA Transformer Engine supports BF16 on RTX 3090/3070 but not FP8 there; RTX 4090 supports per-tensor FP8, with different recipe support on Blackwell. Tiny GEMMs and quantization overhead can erase any benefit. 
Transformer Engine 2.22.0.dev0

Packing is only useful if real padding waste exists. In D640, concatenating documents without explicit recurrent-state resets and attention boundaries would risk changing the learning problem. Likewise, E-core affinity and additional loader workers have no demonstrated benefit for this existing memory-mapped training pipeline.

GPU fleet: independent arms versus DDP

Default: independent runs

One training arm per available 4090, with the 3090 as an additional independent ablation/seed lane once released. This maximizes useful comparisons without gradient communication or coupling heterogeneous cards.

Conditional: Linux/NCCL DDP

Worth a future matched test only for accelerating one exact run. The Windows Gloo collapse is compelling negative evidence for that configuration, but an independent three-3090 GPT-2 study achieved 2.769× throughput with one process per rank. That result does not establish D640 scaling.

The RTX 3070's 8GB capacity makes it a candidate for small independent screening runs, not an assumed full D640 training worker. The M5 is best treated as an independent MPS/MLX correctness and experimentation machine. Published M5 Air GPT-2 figures are not measurements on the actual M5 Max or Tensor64 architecture.

Runpod options and cost per billion tokens

To keep the dollars comparable, this table uses one explicitly hypothetical D640 scenario: an RTX 4090 processes 50,000 full-training tokens/s, and each other card has the assumed relative throughput shown below. The 50,000 rate is a planning assumption, not a D640 measurement; the ratios are unverified for D640. All figures exclude setup, compilation, storage, interruptions and retries.

On-demand rates in USD per GPU-hour, Secure / Community. Public pricing checked in the research corpus on November 17, 2026 UTC.

GPU

	

Hourly price Secure / Community

	

Assumed speed versus 4090

	

Hours / 1B

	

Compute $ / 1B Secure / Community




RTX 3070

	

Not offered / $0.13

	

Unknown

	

n/a

	

n/a




RTX 3090

	

$0.50 / $0.22

	

0.50×

	

11.11

	

$5.56 / $2.44




RTX 4090

	

$0.89 / $0.34

	

1.00×

	

5.56

	

$4.94 / $1.89




RTX 5090

	

$1.39 / $0.69

	

1.30×

	

4.27

	

$5.94 / $2.95




H100 PCIe

	

$2.89 / $1.99

	

2.00×

	

2.78

	

$8.03 / $5.53




H100 SXM

	

$4.39 / $2.69

	

2.90×

	

1.92

	

$8.41 / $5.15




H200

	

$5.29 / $3.59

	

2.50×

	

2.22

	

$11.76 / $7.98




B200

	

$7.99 / $5.98

	

3.00×

	

1.85

	

$14.80 / $11.07

The exact calculation to replace these scenarios is:

Compute dollars/B
=
GPU hourly price
×
10
9
3600
×
measured D640 training tokens/s
Compute dollars/B=
3600×measured D640 training tokens/s
GPU hourly price×10
9
	​


The Secure 4090 is the most defensible first cloud comparison, not an authorization to rent it. At Secure prices, a 3090 must achieve at least 56.2% of 4090 throughput to break even on compute cost per token; a 5090 needs 1.562×. The earlier Tensor64 L255 Runpod probe measured only 1.28–1.31× for the 5090.

Although Community 4090 is cheaper on the rate card, prior Tensor64 cloud testing reported 79 attempts with no accepted result. Its lower price cannot be treated as an operationally proven alternative.

Spot remains unbudgeted. The research could not establish a public static spot tariff or a live account-specific price and inventory quote. Runpod's product and API-migration documentation leave conflicting signals about availability, so neither a spot discount nor a discontinuation claim is sufficiently verified. 
GitHub

There is also no public matched D640 recurrent+MoE+Engram training benchmark on Runpod. External 97–126M dense-model measurements are useful reference points but not valid D640 denominators.

Highest-value gaps and shipped review

The outstanding evidence is concentrated rather than broad: exact D640 full-step throughput and kernel attribution; recurrence-safe packing and route/quality parity; 3090/3070/M5 fit and performance; same-host NCCL efficiency; and current per-datacenter Runpod inventory and price. Two source notes, S265.md and S266.md, were missing from the lane's saved note set, while the requested perf.py and perf2.py were not present in the inspected checkout.

M1 review committed: 8858ec39

docs/research_notes/d640-train-speed/M1_GAPS.md

Written on the Mac Pro and sent to tensor64-lead through Agent Mail. The research-source audit is delivered; D640 GPU validation and the lane's M2 review remain open.

No hardware jobs, cloud deployments, spending, production trainer changes or WRX80 GPU0/1 modifications were performed.

Next actions
Reconcile the missing research source notes and locate the requested performance files, read-only.
Prepare an exact D640 benchmark and quality-gate protocol without running GPU jobs.
Investigate Runpod inventory, spot availability and current quotes through read-only sources.
Continue selected
