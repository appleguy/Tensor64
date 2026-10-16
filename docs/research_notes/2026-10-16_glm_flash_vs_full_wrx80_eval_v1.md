# Tensor64 × GLM Flash/Full — WRX80 and Mac Pro eval v1

**Status: GLM_EVAL_PROGRESS, October16. No completed matched T1–T5 results yet.** LaneX evaluation orchestration, supporting LaneM. The active Colibri goal now includes the owner's explicit capability/performance suite, overnight delegation choice and hardware-upgrade decision. Do not infer success from staged inputs or a running model.

## Frozen inputs and exact budgets

Input revision: `9cccb784d554d100011961cd8ead78d54327bc43` (current main at staging). Mac artifacts: `/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/tensor64-glm-eval/`. WRX80 destination: `T:\z-scratch\glm_eval_20261016\`. Four named T1 documents and T2 queue source are frozen with hashes in `manifest.json`; T3 and30T5questions plus hidden grading references are staged. LaneM T4 data stays on WRX80 and has not been sampled yet.

| Parameter | Explicit eval profile |
| --- | --- |
| Context | 131072 **per slot**, both models/hosts; additional Flash native-max test after metadata verification |
| Reasoning | Maximum effort;32768thinking-token ceiling |
| Final output | 4096tokens;T5≤64tokens/item |
| Required reserved space | 36864tokens plus32template/safety margin; maximum rendered input94176 |
| Compaction | None for single-shot; agentic trigger earlier than80% when needed to retain full reserves |
| 100K input | Owner approved **prefill-only timing**; no silently reduced thinking/output reserves |
| Repeats | Flash3/task, Full2/task, time permitting; fixed seed20261016 |
| Sampling | Thinking model-card settings; exact common sampling profile still to qualify |
| Concurrency | Flash1/2/4slots; verify actual context in every live slot, not just global CLI context |

The original four T1 files produced only13,455rendered tokens. The owner authorized relevant additional pinned repository documents. The frozen supplemented packet is218,444bytes and **62,497rendered tokens** under both Mac checkpoint tokenizers, with31,679tokens remaining after full thinking/final reserves and margin. No source repetition or silent truncation. The original packet/counts are preserved; supplementary paths/hashes are in the manifest. Exact GGUF rendering/tokenization must be rechecked before Windows prefill.

## Resource and model readiness

Owner expressly authorized stopping the WRX80 CPU Qwen server for the eval and restoring it afterwards. It has **not** been stopped because the concrete GGUF/model plan is not ready. Native QwenPID26992,8unified-KV slots; live `/props` and `/slots` report262144positions in each slot, all idle at the snapshot. Preserve its exact saved command and configuration on restoration.

The training queue currently reports `L90e_sft_v5_on_L220` running; GPU snapshot9528MiB/24564MiB,91%utilization. Before an actual ready window, create only the owner-specified pause sidecar with owner`glm-eval` and expiry run-end+30minutes, then wait for **both** no running state entry and GPU<1GiB. Never kill training. Do not overwrite another owner's pause. Remove only this eval's pause on exit and restore Qwen. No pause has been created yet. No write toE: occurred.

Native llama.cpp: Windows build11482, commit`b86d2f075`, Clang20.1.8. Local help confirms`--reasoning-budget`, `--reasoning-effort`, `--kv-unified-per-slot`, `--parallel`, `--cpu-moe` and tensor overrides. This is flag evidence, not actual GLM architecture/load/quality qualification. Separate final-channel4K enforcement still needs verification; a shared36864cap alone does not enforce4K when thinking ends early.

**Storage blocker:** latest native query shows C:11,367,661,568bytes free (11.4decimalGB), T:17,596,547,072bytes (17.6GB). The owner asked whetherC:could work; it cannot accommodate the candidate GGUFs at current capacity. The inspected `T:\z-models\GLM-5.3-Flash` is a partial HF snapshot (four of62safetensor shards observed), and neither inspected GLM T: directory contains a GGUF. This is not a whole-host inventory. Existing native Colibri GLM paths are onE:, while this eval explicitly requires models/logs/output onT: and llama.cpp GGUF. No model deletion, conversion or large download has begun; owner asked for an existing GGUF location or approvedT:space.

Mac historical weights are custom ColibriINT4g64. A four-bit GGUF is the same broad quant family, **not identical quantization/math**. A [published Full UD-Q4_K_XL candidate](https://huggingface.co/unsloth/GLM-5.3-GGUF/tree/main/UD-Q4_K_XL) is about467GB across11shards. These are capacity references, not selected/downloaded model artifacts. Exact GGUF filenames, revisions, hashes, sizes and tensor quant distribution must be recorded before results are compared. For size planning only, the [llama.cpp-maintainer Flash GGUF listing](https://huggingface.co/ggml-org/GLM-5.3-Flash-GGUF/tree/main) shows aQ4_K shard of about181GB plus a9.43MB first shard, already far beyond currentT:free space. No candidate was downloaded or selected by substituting a smaller quant.

## Performance dimension — pending matched runs

Every measured4K/32K generation row will include prompt-processing tok/s, generation tok/s, TTFT, task wall, peak RAM/VRAM, CPU/GPU utilization and readable power.100K is prefill-only; generation fields will be explicitlyN/A. Report cold/warm/prefix reuse separately. Flash1/2/4slots adds aggregate throughput, latency and actual per-slot context/memory.

| Host/model | 4K | 32K | 100K prefill-only | Peak RAM/VRAM | Completed T1–T5 |
| --- | --- | --- | --- | --- | --- |
| Mac Pro M2Ultra / Flash | Pending | Pending | Pending | Pending matched suite | 0 |
| Mac Pro M2Ultra / Full | Pending | Pending | Pending | Pending | 0 |
| WRX80 / Flash | Pending GGUF/storage/resource window | Pending | Pending | Pending | 0 |
| WRX80 / Full | Pending GGUF/storage/resource window | Pending | Pending | Pending | 0 |

Earlier Mac strategic-prompt results are **different tasks/settings**, retained only as operational references:

| Mac reference | Prompt/completion | Prefill tok/s | Decode tok/s | Applied budget | Outcome |
| --- | --- | --- | --- | --- | --- |
| Flash v2 | 2561/3217 | 6.130 | 1.742 | 69GB | Normalstop with final answer |
| Flash strategic R1 | 9313/8192 | 3.267 | 1.679 | 141GB | Length cap;all reasoning;empty final answer |
| Flash strategic R3 | 9313;completion pending | Running | Not yet decoding | 137GB;193expert slots | Separate256K/64K/xhigh request;not aT1–T5 score |
| Full previous v2 | Partial | Unqualified | Unqualified | 69GB | Interrupted by fleet shutdown |

No fair completed-answer Flash/Full speed ratio or WRX80/Mac ratio has been established. The increased R3 context allocation also changes expert residency; do not attribute speed differences to RAM alone.

## Capability dimension — pending scored outputs

| Task | Grading and artifact | Mac Flash | Mac Full | WRX80 Flash | WRX80 Full |
| --- | --- | --- | --- | --- | --- |
| T1 retrieval | Eight owner reference answers; exact match, source conflicts recorded separately;62,497token supplemented packet staged (owner authorized) | Pending | Pending | Pending | Pending |
| T2 queue reasoning | Every admission condition, sidecars, demonstrated bug/race with line numbers;Claude coordinator review | Pending | Pending | Pending | Pending |
| T3 arithmetic | Deterministic three-matrix/tile-scale calculation with assumptions | Pending | Pending | Pending | Pending |
| T4 screening | 60WRX80-only items:20kept/40dropped;agreement plus disagreements;labels hidden from model | Pending sample | Pending | Pending | Pending |
| T5 teacher | 30fixed factual items;median length,clean-stop rate,cross-model error flags and coordinator spotcheck | Pending | Pending | Pending | Pending |

Analytic T3 grading reference: three512×1024matrices at4bits give786432weight bytes;3072tiles at2scale bytes add6144bytes; total792576bytes/layer/token. At14.76decimalMB/s, bandwidth-only cost is53.6976ms/layer; floor(14.76e6/1.5/792576)=12streamed layers/token. This assumes no padding, headers, activations, DMA contention or compute cost. It is a grading reference, not a new physical measurement.

## Overnight and upgrade decision

**No model/slot recommendation or upgrade purchase is justified by completed matched evidence yet.** Report expected useful tokens/night only after aggregate throughput, clean stops, quality and availability are measured; disclose the assumed night length, startup/prefill/queue time and any failures. Separate screener agreement, teacher factuality and audit reasoning rather than using one capability score. Historical batch-one Flash decode is not a forecast for4slotWindows throughput.

Immediate work: resolve GGUF storage capacity (C:andT:both insufficient); verify exact native model/quant and separate reasoning/final budgets; sampleT4locally; stage actual per-slot commands and cleanup/restoration; then reserve GPU and stop authorized Qwen for a real qualified eval window. Do not idle the training queue while model readiness is unresolved.

## Evidence and continuity

The task's authoritative existing cursor/log/backlog remain at the Colibri benchmark root. Staging and model runs are visible in Moshi fleetw8; direct read-only Desktop Commander inventory is **not** mirrored into Moshi, and curated native facts are saved as`wrx80-preflight-summary.json`. A timed-out read-only inspection was stopped only after its exact encoded-command hash matched;Qwen/training were untouched. The published [budget incident correction](https://github.com/appleguy/z-agent/blob/main/docs/research/colibri-strategic-20261015/long-budget-incident-20261016.md), z-agent commit`ddb0c5f`, prevents silent small-cap substitution through the managed strategic path;8regressions and exact patch replay pass. Single-shot compaction is explicitly not applicable.

Budget enforcement research is assigned to the existing native Luna xhigh worker (codexw2:p5), read-only with one ≤1000-word result. Fresh/status shows36%five-hour and20%weekly allowance; no local model or expensive fallback was launched. It is checking separate reasoning/final accounting and per-slot native controls before runtime integration.
