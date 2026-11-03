# SCO-513 rank-128 / rank-192 trained-run readiness

**Result: the real, exact champion draft successfully completed a matched four-update GPU1 pair. This is HOST readiness evidence, not trained quality qualification or an N64 speed measurement. Keep rank-128 / 16K.**

The complete aggregate is `EXECUTE_v1_AGGREGATE.json`. The source manifest is `SOURCE_PINS_v1.json`. Numerical adoption proposals and the remaining training, data, ABI and physical gates are in `../QUALIFICATION_GATES.md`. No existing issue assignment, Mission, live source file, SC64 owner or GPU0 service was changed by this study. Paperclip assignments/status changed externally during the study; the recorded coordination is a historical receipt, not a claim about current organization state.

## Actual execution

| Item | Recorded value |
|---|---|
| Exact draft | `lightning16k_moe_engram_rank128_arch_draft_v1.json` |
| Model geometry | Hidden 512; 10 experts F640, shared F704; G5 × 2 physical blocks; two loops per group; full Engram V2 |
| Training graph | 933,219,840 parameters; rank-192-shaped head for both arms |
| Inputs and outputs | Independent dense input embedding; untied factorized output head |
| Source tokenizer | Historical Mellum16K, SHA `cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582` |
| Per-arm data | Same four TRAIN rows/order; 437 original assistant bytes plus 779 prompt bytes |
| Training | Four AdamW updates, batch 1, 192 padded positions/update, INT4 QAT, same initial body/input and nested head |
| GPU | GPU1 RTX4090 UUID `GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9` |
| Native worker | PID 144372; Mac `wrxps` wrapper PID 83576 |
| Canonical holder | `SCO-513-rankpair-gpu1-144372` |
| Lease acquisition | 2026-11-03 19:22:13Z |
| Lease release | 2026-11-03 19:23:44Z, verified canonical free |
| Exit | Native/wrapper exit 0; 95.313 seconds inside worker, 98.59 seconds wrapper |
| Lead coordination receipt | SCO-396 comment `cbf0d352-5391-4c01-a74e-a61450940a8e` |
| Runtime | Native Windows Python 3.12; Torch `2.3.1+cu121`; process-local tokenizer environment |
| Private output | `F:\Tensor64\teacher_candidates\sco513-rankpair-20261103-execute-v1` |

Fresh canonical admission, UUID, queue, temperature, free memory, idle-Ollama and disk checks passed before CAS acquisition. The run used an 85% allocator cap; the full exact graph was not silently reduced. GPU0 DeepSeek remained at 22,560 MiB and 97–98% utilization in before/after observations. GPU2 stayed free. After worker termination, GPU1 was 52 MiB used, 24,091 MiB free, 0% utilization, and its canonical row was free. No GPU displacement, reset, driver change or SC64 access was needed.

The tokenizer is **not** the incumbent Lightning-derived candidate or the new ASCII-native control-token candidate. It preserves historical EOS=0/PAD=1 and rendered role text for compatibility with the admitted source loader. No tokenizer translation model is added to N64. A historical first-byte map is read only to validate the existing private source artifact, then discarded. No new teacher inference or KD was performed.

## Readiness observations

| Observation | Rank-128 arm | Rank-192 arm |
|---|---:|---:|
| Finite updates completed | 4 / 4 | 4 / 4 |
| First update loss, nats | 9.7357053757 | 9.7357053757 |
| First update extra B-row gradient norm | 0 exactly | 0.8076014519 |
| CUDA peak reserved bytes | 17,809,014,784 | 17,788,043,264 |
| CUDA peak reserved GiB | 16.5859375 | 16.56640625 |
| Before tiny INNER_DEV canonical text BPB | 3.2822908061 | 3.2822908061 |
| After tiny INNER_DEV canonical text BPB | 3.2708907456 | 3.2695095585 |
| True exported head bytes, including scales | 1,089,792 | 1,634,688 |
| Padded/trimmed FP32 fake-QAT head max logit error | 0 | 0 |
| FP16 packed-scale reconstruction max logit error | 0.0001954436 | 0.0001671910 |
| Q15 packed-scale reconstruction max logit error | 0.0007262230 | 0.0009371936 |

Both CUDA peaks are measured on the deliberately equal-shaped rank-192 training graph; these numbers do not estimate native-rank training savings or N64 residency. The analytical 17.918 GiB preflight estimate was conservative for this exact four-step workload. Longer sequences, different batching and optimizer choices still need fresh admission.

The tiny INNER_DEV comprises four previously inspected source-family-separated records, 465 target bytes and 109 ordinary tokens, with four EOS controls scored separately. The r192–r128 BPB difference of −0.001381 is a smoke observation with no confidence interval, no replication and no accepted quality interpretation. The sources are UNCLEAN research data. They are useful for original-byte and model-plumbing checks, not a fresh semantic lockbox. MoE expert-drop telemetry was about 0.456–0.571 on these small batches; routing/capacity behavior must be evaluated before a quality experiment. Per-arm elapsed time includes initialization, evaluation, serialization and warm-up, so it is not a performance comparison.

The packed checks use eight fixed hidden feature vectors on the host and the actual exporter. Both scale formats kept argmax on all eight vectors, but scale quantization measurably changed logits. This does not establish deployed integer accumulation, Q15 flooring/saturation, whole-model parity, control handling or physical RSP correctness. No generated-text bytes/second was measured by this run.

## Reproducibility and preserved evidence

`SOURCE_PINS_v1.json` SHA-256: `47859fee4e94b21c7d826f8eb1edf22145740a77b4a6c552ac97419b4085e4e4`.

| Artifact | SHA-256 |
|---|---|
| Actual executing `rank_pair_v1.py` | `62e4eb3b39dd77f13e19286b0047089ead41513b03386ac00da9053775e810cc` |
| Actual executing `rank_pair_core.py` | `f429f6e9480923948f2cd3b6b63784cdb00dbd50b2ec9bf66dece720a6a112ae` |
| Private `RUN_RECEIPT.json` | `823b5f0ee5f4b5c7d3ffe9e25319a3c6465efe443825ac1cdfcc49e638a2bc15` |
| Private `PREFLIGHT.json` | `25a2a1c25e8892c109b0f7b7717cebffc3adee876e450c348abede92d27b4481` |
| Initial checkpoint, 3,745,509,828 bytes | `335ff09ebeb50b120468189f205c515bf6a874d38ca46aa815b7f0160d5df49e` |
| Rank-128 checkpoint, 3,741,186,820 bytes | `7cbdd4bbaf8e74bbfe6590dc66b105fa9bb8652ccecc54d2e0eeb4776ea6b38f` |
| Rank-192 checkpoint, 3,745,512,196 bytes | `41a6aa8498441a45ebf441def65491deb740cefb420a25b10cd5cf03ec7b2211` |
| GPU run stdout | `7b58b187e5a83ac2454b66db89a1c31455dd74d01f4f6a082ff98b602c0de76f` |
| GPU run stderr | `217d9c38bc762abec436297123139151e6553f632fca2f50fd70b8f619413c2b` |

The initial complete state hash is `6dfb5d36ad5797a8f78c76254eec205b2310a04c28a2ea9f91277c477e219c60`; the shared body/input state hash is `b6fc182711b8a0d9c66b49653ca5cf65d25516dbbbdfcb6e3d767bb6b5e9b9b6`. Each arm verifies the body hash before GPU transfer. The private aggregate includes per-step record digests, checkpoint shape and packed A/B hashes.

Original source-row JSON SHA is `f59585f4c9ccefb7a903cc92952ff861d0668a75f5c2e78351358d8947b501ba`; its scoring/source aggregate SHA is `164ab33e48f68e06c644bb84d095f727a91617c755ba60e5d1167642e9eb313b`. Their private locations and preserved source-family boundaries are in the run receipt. Raw texts, distributions, full model states and token sequences remain outside Git. Retention is through 2026-11-30 and decision review.

Initial transport/environment attempts were retained: the first CPU attempt used the tokenizer-only environment and lacked Torch; a preflight could not read a private UNC tokenizer path, so the exact hash-verified bytes were copied to F; the next preflight lacked `tokenizers` in the global Torch environment, corrected through process-local `PYTHONPATH`. All failed before acquiring a GPU lease. A remote unsigned PowerShell invocation was rejected; the canonical `wrxps` file staging route was then used. No signing policy or global environment was changed. Successful source preflight v3 completed at 19:18:19Z. The successful GPU run has no `FAILURE.json`.

## Tests and v2 corrections

The actual v1 CPU suite passed **9/9 tests** in 1.730 seconds at 19:12:47Z, with CUDA uninitialized. It verifies exact champion meta geometry, untied config rejection, nested head masking and live extension gradients, original-byte BPB/control separation, exporter sizes, true zero INT4 encoding, trim correctness and state hashes. Its private stderr SHA is `f3ecc353391dab0966bf0e0f83de8b47d4c3b09b72950287cfbd06d0957420d4`.

Independent review found two v1 failure-path weaknesses. First, the entry/core were loaded from the earlier frozen CPU-test snapshot before the run's repo snapshot was checked. A post-run audit of the actual executing file paths found both on-disk hashes exactly equal to v1 pins, but v1 lacked an in-process pre-admission check of those loaded paths. Second, a thrown CUDA cleanup or a traceback retaining tensors could make the original cleanup/release sequence unsafe. The successful v1 run released correctly, the worker terminated and the device returned to baseline; no corrective lease intervention was required.

The v1 source snapshot, pins and output remain unchanged. A separate **v2** adds pre-admission attestation of the actual entry, core and lifecycle files. Its finalizer always attempts a receipt; every failed primary run retains the lease, even if the allocator reports zero, because tracebacks can hold CUDA tensors. Cleanup failure or nonzero allocations also retain it. A successful run releases only after synchronization, zero allocated bytes and verified CAS/readback. The native parent wrapper waits for child completion and can invoke the pinned `post_exit_release_v2.py`: that verifies actual Windows worker exit, exact expected holder, source pins and fresh canonical device checks before a release. It never clears another owner. An abruptly killed worker without a usable receipt requires manual verification and the canonical helper; it is not automatically cleared.

`SOURCE_PINS_v2.json` SHA-256: `760c374301f5d140c2202f5870c9aa6a1448f2fcaae4302b45ca0002f7843e8d` (17 pinned files). Native Windows lifecycle regressions passed **11/11 tests** in 0.076 seconds at 19:30:48Z, including real live/dead PID checks, thrown synchronization, traceback retention, residual allocation, source tampering and CAS/readback failures. Stderr SHA: `bd67fc6f07c26d4f658b2826127828ac635589e53282710c6ab8e8e930ff805e`. These tests do not touch GPU or canonical leases. V2 has not been GPU-executed or fault-injected against a real lease; no repeat GPU run was necessary to preserve the valid v1 readiness evidence.

For future work use `run_rank_pair_v2.ps1`, which defaults to preflight and a create-only output directory, after fresh Lead coordination and source checks. Historical `execute_rank_pair.ps1` is an execution receipt, not the recommended reusable launcher. `wrxps` accepts a script file, not positional script arguments; create a reviewed launcher with an explicit mode/run tag in this isolated subtree when a future run is authorized.

## Decision and remaining blockers

There is no current GPU capacity or exact-champion topology blocker for a bounded rank pair. The decisive outstanding work is an admitted, sufficiently large source/semantic-disjoint original-byte training and evaluation plan; a versioned English tokenizer/control ABI; matched multi-seed converged training; meaningful task scoring; packed full-model CPU/RSP parity; and actual N64 allocation/lifetime and generated English bytes/second evidence. The current runner intentionally admits only the existing four-record readiness budget and is not a production training launcher. Any longer run needs a separately reviewed source/budget schedule and retention plan, not an unrecorded constant change.

Rank-128 versus rank-192 remains the first qualification comparison. Test rank-96 or rank-256 only when the quality/memory/physical-byte-rate frontier warrants it. Genuine tied input/output must be its own architecture arm; current `head_rank=None` is tied dense and cannot stand in for an untied dense control. Keep the provisional rank-128 / 16K untied design until a qualified challenger meets the decision rule.
