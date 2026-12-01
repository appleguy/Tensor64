Class: deep-review
Decision: For Tensor64 Lead's SCO-303 and the public N64 convention demo, choose the most defensible feasible architecture/schedule experiment under strict RDRAM, PI/RSP, throughput and quality limits. Also qualify one GPT-6 Extra High managed Web response with exact send/readback and no Retry/Move to Work.
Model: GPT-6
Power: Extra High
Repo: /Volumes/NVM/AI_Coding_Projects/Tensor64

This is a NEW, owner-authorized, single-use Tensor64 ChatGPT Project review. It is not a replay, recovery, or supersession of SCO-169, SCO-196, SCO-224, SCO-226, or SCO-303. Only one provider prompt is authorized. If the dedicated browser or selected model/power/project cannot be verified, STOP WITHOUT SEND and preserve evidence. Do not use paid API inference. Do not click Retry, Regenerate or Move to Work. Keep the original conversation visible beyond the 30-second Work offer.

Assigned task to send verbatim to ChatGPT in the Tensor64 project:

You are an independent adversarial systems co-design reviewer for Tensor64: a genuine on-cartridge/Nintendo 64 text generator intended to impress convention visitors, with no hidden host/cloud/cartridge-side accelerator generating tokens. We need one next experiment that is likely to change the architecture decision, not a broad brainstorming list.

Constraints and provisional evidence to challenge:
* Stock N64 + Expansion Pak (8 MiB raw RDRAM) + SummerCart64 cartridge, CPU VR4300, RSP, PI cartridge bus and SD/SDRAM. Effective strict resident budget has been estimated at 7,597,480 bytes including mandatory reserved memory. Size with 256-token KV for a prior 90M MoE+Engram top-2 concept was estimated at 9,551,768 bytes, so fully resident form is not strict-fit. Streaming head/expert weights from cartridge is allowed; fully resident dense alternatives are out of scope.
* Genuine end-to-end generation target >=1.0 useful emitted tokens/sec (stretch 2.0), not isolated MAC throughput. Latency boundary includes all dependent layers, PI/SD/DRAM transfers, RSP compute and DMA, VR4300 tasks, KV, sampling, rendering/control, buffer lifetimes, and any hidden residuals. Physical PI evidence varies markedly with timing and framing; some final timing probes have invalid strict captures. Do not promote a diagnostic capture to accepted evidence.
* Model quality matters at least as much as speed. Native 16K tokenizer compatibility, EOS/PAD/stop conditions, long-context degradation, source-grounded N64-convention facts, persona safety, held-out leakage and teacher/student vocabulary projection are major edge cases. Tensor64 is evaluating LFM/Qwen teachers and a small MoE/Engram student; no unmeasured teacher win is accepted as fact.
* Existing RSP tile measurements and overlap are partial fixtures, not a closed-loop useful-token rate; hardware service and CPU orchestration need honest roofline/critical-path bounds. The preferred real demo is coherent, accurate, entertaining, and locally generated even if domain-bounded.

Task:
1) Audit these constraints: distinguish accepted physical evidence, HOST simulation, estimates, invalid/unknown records, and assumptions. Do not invent measurements, references, or an exact latest source revision. State what extra input would change your rank.
2) Propose and rank exactly THREE feasible model-memory/schedule approaches (including streaming head/expert staging or reduced hot KV if justified), with a symbolic peak-live RDRAM ledger and transfer/compute critical path. Expose overlap limits and required PI throughput for 1 tok/s without double-counting.
3) Enumerate at least TWELVE adversarial edge cases spanning buffer aliasing, SP DMA/RSP layout, PI contention, cache coherency, invalid measurement framing, nonuniform expert selection, INT4 rounding, KV rollover, BPE/EOS/PAD, multi-turn memory, leakage, and real-text quality. Give each a concrete observable failure signature and deterministic acceptance/rejection check.
4) Choose ONE smallest, production-shaped, reproducible next experiment that distinguishes the top two architectures. Specify exact input fixtures, oracle/checksums, calibration counters, complete token timing boundary, independent replay, stop conditions, and the single success criterion to advance toward physical N64 deployment.
5) Finish with a compact decision table and a single valid JSON object with keys "recommended_architecture", "next_experiment", "critical_unknowns", "hard_no_go_conditions". This also tests the Web runner's fidelity across tables, lists, JSON, and a long reasoning response.

Be candid: a model that fails strict fit or 1 useful token/sec must not be hand-waved into viability; avoid appealing but unfalsifiable suggestions. Make the recommendation immediately actionable for the Tensor64 Lead, with enough specificity to assign one bounded local test.