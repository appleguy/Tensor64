Tensor64 D640 training: final integration recommendation
Research saturation met

R68–R70, November 17, 2026 UTC

Recommendation: optimize the existing D640 trainer first, keep the GPUs on independent training arms by default, and postpone cloud expansion or distributed training until matched D640 measurements demonstrate a real advantage.

The research has met its source-saturation requirement: the final three search rounds introduced no recommendation-changing evidence, and the M1 corrections have been incorporated. The previously missing S265/S266 source notes have also been recovered.

One distinction governs the entire decision: Tensor64 has substantial measured improvements on earlier training architectures, but no verified full-step D640 throughput across the requested hardware. Therefore, we can rank integration work confidently, but cannot yet claim a D640 speedup or actual Runpod cost per billion tokens.

The M1 review also resolved an important ambiguity. Static MoE dispatch already passed a two-seed, 200M-token adoption gate on the older X3 configuration, with 1.51–1.68× throughput relative to legacy compiled dispatch. D640 already defaults to static dispatch. This is a preserved optimization, not a new D640 speedup.

1. Ranked trainer optimizations

Rank

	

Experiment or adoption

	

Evidence and measurable upside

	

Effort




1

	

Compile × device/deferred telemetry factorial

	

Measured Tensor64 other-model: compile 1.53–1.59× eager; telemetry +23.6% on compiled. D640 benefit unknown.

	

Low–medium




2

	

Profile and optimize recurrence, MoE, Engram and QAT bottlenecks

	

Measured earlier MoE: 1.51–1.68× for an already-adopted static path. Further D640 gain unknown.

	

Low diagnostic, medium–high implementation




3

	

Remove demonstrated host synchronization and input stalls; check batch geometry

	

Measured earlier model: 128×4 versus 64×8 improved compiled throughput only 4.8%, not adopted. Data-loader gains unmeasured.

	

Low diagnostic




4

	

Independent one-arm-per-card fleet scheduling

	

Hypothesis: two 4090s could approach 1.8–2.0× aggregate experimental throughput, without speeding one run.

	

Low technical, scheduling-dependent




5

	

Targeted FP8 matrix-only pilot

	

External measured other-model: +20% on a 0.5B/4090 custom trainer, but performance can regress on small GEMMs.

	

High

The most credible performance opportunity is already implemented as a set of optional D640 flags: --compile block, --compile model, --device-telemetry, --defer-telemetry and --s2-no-sync. Their effects should be tested independently before choosing a combined configuration.

I would not enable reduce-overhead, fullgraph, or max-autotune indiscriminately. Earlier Tensor64 experiments encountered CUDA-graph gradient-buffer issues, full-graph failures, or poor measured performance. PyTorch also distinguishes steady-state gains from compilation and recompilation costs. 
GitHub

For the rest of the stack, preserve BF16, existing fused AdamW, and static routing. Profile before porting grouped-GEMM, specialized recurrent, fused cross-entropy or Engram kernels. NorMuon stays in a separate time-to-quality category: Tensor64 observed quality improvements on some earlier configurations, but slightly lower tokens/s and no D640 acceptance result.

2. Runpod cost and availability decision

I independently rechecked Runpod's public GPU catalog on November 17, 2026 at 05:53 UTC. The published on-demand rates match the research corpus. All requested GPUs returned null spot-price fields. This does not prove spot is permanently discontinued, but there is no verified static spot tariff or account-specific quote to budget. Per-datacenter inventory was not established. 
Runpod
+2

The following table deliberately uses one common illustrative D640 workload: 50,000 full-training tokens/s on a 4090, with hypothetical relative GPU speeds. The 5090's 1.30× ratio has supporting Tensor64 evidence from L255, not D640. All other ratios are unverified D640 planning assumptions.

GPU-hour prices and compute-only scenarios, USD. Spot: unquoted for every row. Stock: not verified for any row.

GPU

	

Secure / Community $/h

	

Hypothetical D640 tok/s

	

Time per 1B

	

Secure / Community $ per 1B




RTX 3070

	

Not offered / $0.13

	

Unknown

	

n/a

	

n/a




RTX 3090

	

$0.50 / $0.22

	

25,000

	

11.11 h

	

$5.56 / $2.44




RTX 4090

	

$0.89 / $0.34

	

50,000

	

5.56 h

	

$4.94 / $1.89




RTX 5090

	

$1.39 / $0.69

	

65,000

	

4.27 h

	

$5.94 / $2.95




H100 PCIe

	

$2.89 / $1.99

	

100,000

	

2.78 h

	

$8.03 / $5.53




H100 SXM

	

$4.39 / $2.69

	

145,000

	

1.92 h

	

$8.41 / $5.15




H200 SXM

	

$5.29 / $3.59

	

125,000

	

2.22 h

	

$11.76 / $7.98




B200

	

$7.99 / $5.98

	

150,000

	

1.85 h

	

$14.80 / $11.07

The calculation is:

Compute cost/B
=
Hourly price
×
10
9
3600
×
training tokens/s
Compute cost/B=
3600×training tokens/s
Hourly price×10
9
	​


All estimates exclude startup, compilation, storage, checkpointing, idle billing, interruptions and retries.

Owner decision: a local available RTX 4090 is the preferred first comparison. If cloud is eventually justified, obtain a Secure RTX 4090 quote first. Community 4090 has an attractive rate but failed earlier Tensor64 acceptance attempts. H100 PCIe is a possible wall-clock choice for one exact training run, not yet a cost-efficiency winner.

At Secure on-demand prices, an H100 PCIe would need over 3.24× the D640 throughput of a 4090 to cost less per training token. The assumed 2× scenario is below that threshold.

A reported 126.7M-parameter Runpod H100 training pilot did achieve 222,427 tok/s in its measured region. That is useful measured other-model evidence, not a D640 benchmark or a verified rental invoice. 
AI Systems Engineering

3. Existing GPU fleet allocation

Device

	

Recommended role

	

Evidence limitation




RTX 4090 ×2

	

Primary D640 throughput comparison, separate seed and quality arms

	

D640 exact throughput unknown; preserve live leases




RTX 3090

	

Independent third training or ablation arm

	

Must establish fit and speed relative to 4090




RTX 3070

	

Low-memory diagnostics, sampler and small-model experiments

	

8GB VRAM; full D640 fit unverified




M5 Max

	

Data preparation, MPS/MLX operator validation, independent small experiments

	

No exact D640 training-rate measurement

Separate arms should remain the default. They maximize completed independent experiments and avoid synchronizing a faster card against a slower one. The historical native-Windows Gloo result gives no reason to adopt that DDP configuration.

Linux/NCCL DDP remains a future test candidate for reducing the wall time of one model, provided it proves distinct rank data, equivalent global batch and optimization semantics, reliable MoE routing, and acceptable aggregate GPU-hours. The independent homogeneous three-3090 GPT-2 result supports testing that possibility, not assuming it will work on the mixed D640 fleet.

For compiler modes, the authoritative support for the compatibility and recompilation cautions above is PyTorch torch.compile documentation. The Runpod migration reference inadvertently attached to that earlier compiler sentence is not its source.

4. What remains to establish

The highest-value gap is a real D640 full-step profile and matched compile/telemetry measurement. After that come recurrent-state and MoE numerical parity, GPU-specific memory/throughput qualification, homogeneous Linux/NCCL scaling, and actual cloud SKU/stock/reliability data.

The corpus audit confirmed that S265 and S266 are now present, yielding 287 consecutive numbered source notes. All three final search rounds contain five queries, and R69–R70 meet the two-source-stable-pass stopping rule. The requested perf.py and perf2.py still were not found in the inspected Tensor64 experiments checkout; that remains a source-location gap, not evidence of a completed performance benchmark.

5. Delivered integration

M2 synthesis committed: 53050638

docs/research_notes/d640-train-speed/M2_SYNTHESIS.md

Source-backed recommendations, evidence tiers, normalized Runpod cost table, GPU-role decisions, acceptance gates and unresolved gaps are included.

The handoff was sent by Agent Mail to t64-train-perf and tensor64-lead. Bead t-train.28.3 remains open for later authorized GPU benchmarking and D640 quality certification. The research synthesis is complete, but target performance certification is not.

No GPU training, cloud deployments, spending, production GPU modifications or Resource Controller changes were performed.

Next actions
Prepare the exact D640 compile/telemetry comparison as CPU-only configuration and validation work
Reconcile the canonical lane RESULT and M2 synthesis with the training lead
Perform read-only Runpod availability and pricing preflight without spending
Continue selected

Completion: M2 final research synthesis delivered, committed and routed.
