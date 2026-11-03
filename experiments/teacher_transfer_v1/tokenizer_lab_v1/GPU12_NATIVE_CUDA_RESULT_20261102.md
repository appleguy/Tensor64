# SCO-396 GPU1/GPU2 native CUDA full-head numerical results

**Executed:** November 2, 2026, approximately 22:49-22:54 Pacific.
**Existing Mission:** f40a7b19-c5de-42db-b44f-091e60b48e08.
**Existing Lead:** [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396).
**Evidence class:** Windows native **CUDA synthetic numerical** test; NOT real teacher probability, trained-student quality or physical N64.

## Verified execution

On WRX80 Windows, existing Tensor64 tokenizer_lab_v1/gpu_projection.py ran with --gpu-index 1 then --gpu-index 2. Each isolated physical GPU tested Mellum2 98,304 source output IDs, Gemma4 262,144, and Xing4 131,072, at temperatures 0.7/1.0/2.0 and two seeds each, for 18 test cases/device and 36/36 total.

Each case used complete nonuniform float32 synthetic source logits and a float64 CUDA full-head softmax/scatter into 16,384 student IDs plus analytic residual 16,384. An independent Python float64 math.exp/math.fsum reference took the ORIGINAL LOGITS, not GPU probabilities, computed its own full-head normalization and independently scattered all source classes. Both checked total probability ~1, strictly zero unqualified student EOS0/PAD1 and positive residual. No truncated top-K or fabricated stop-token supervision.

| Target and UUID | Passed | Maximum absolute difference from independent CPU | Median CUDA projection | Average CUDA projection including cold-start | Peak Torch CUDA reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU1 RTX4090, GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9 | 18/18 | 2.55351295663786e-15 | 2.224 ms | 8.908 ms | 24 MiB |
| GPU2 RTX3090, GPU-67dee5f9-d668-a5de-60c4-44fc348051f3 | 18/18 | 2.35922392732846e-15 | 2.780 ms | 6.929 ms | 24 MiB |

This tiny numerical kernel does not establish end-to-end GPU model throughput or general reliability. GPU1 is the owner-preferred target and had lower median, while the two means reversed because of startup overhead.

## Write-once private evidence and SHA

Windows original output root: F:\Tensor64\teacher_candidates\t64-sco396-fullhead-cuda-20261102-run01

- GPU1_SYNTHETIC_PROJECTION.json SHA-256 c27eb4dad7c2bc19f00be32805ea2d42693d2c70946057c05a610301b30c10cb
- GPU2_SYNTHETIC_PROJECTION.json SHA-256 383547f6ecae9213a06eb30b4b4fa251bb2af184a6252a36ea16cdb342451e68
- Private maps folder contains the four exact original native-head geometry JSONs. AGGREGATE.json SHA-256 654609ccf514797c72010b821cac8deb7936df82c2d4ce56fda38ee16f7741d5 matches original Mac private report. No complete private ID maps, sources, text or tokenizer JSONs enter Git or Paperclip.

Retain originals through at least November 30, 2026. CUDA code is scoped to the existing laboratory, not a new service.

## Post-run independent state checks

- Canonical exclusive-file CAS lease GPU1 acquired and released to FREE at 2026-11-03 06:49:48.198067 UTC; GPU2 acquired and released to FREE at 2026-11-03 06:50:44.883710 UTC. No stale-lease cancellation. Readback confirmed both rows FREE after the GPU jobs.
- Original Tensor64 pending and running queues empty, PAUSE_ALL absent, E: more than 950 GiB free. All actual NVIDIA display PnP devices reported OK.
- GPU1 post-run 50 MiB, 30 C, 0% utilization; GPU2 post-run 0 MiB, 36 C, 0% utilization. GPU0 DeepSeek continues with about 22,558 MiB occupancy, unchanged by our experiments. Its prior lease row misleadingly says FREE; physical usage governs admission.
- Windows 15-minute post-experiment query: zero nvlddmkm or Display provider events; WHEA corrected Event17 entries present on AMD PCIe paths, not evidence of failed target CUDA work. No driver reset, reboot, reinstall, Event Viewer log deletion or active process termination.
- The GPU projection script no longer uses a historical global 24-hour driver-event veto. It still requires exact UUID, genuine foreign-compute absence (Windows WDDM GUI independently classified), idle VRAM/utilization/temperature, queue, pause, disk floor and canonical exclusive-file CAS lease. It releases the exact leased holder in a finally block.
- Existing WRX isolated Tokenizers environment passed 27/27 tokenizer-lab tests. Mac system Python lacked Tokenizers so its complete suite failed due to missing dependency, but Mac Python syntax compilation passed.
- Existing Windows PyTorch 2.3.1+cu121 against global NumPy 2.2.3 emitted a **nonfatal ABI warning**. CUDA numerical proof passed despite warning. Future production teacher work should use a compatible task-local environment, without changing global Python or CUDA installation.

## Limitations and next executable action

No real teacher logits, weights, KV cache, output-head quantization or instruction-tuned stop policy was tested. These original native maps are static first-hop structural mappings, not exact general-case conditional BPM/continuation. No new student embeddings/head, CE/KD training, N64 tokenizer input encoder or physical N64 generation was measured.

**Next owner:** Tensor64 execution lead on the existing SCO-396 issue, not a new Mission/Lead. First qualify already-staged instruction-tuned Mellum2 Q8_0 on the preferred GPU1 alone with full residency and positive headroom, publisher SHA, direct-answer behavior, tokenizer context and EOS/EOT fidelity. Keep GPU2 independently available for task-admitted student work. Use a task-local compatible Torch/NumPy stack if the selected real teacher runtime depends on Torch. Check real CUDA compute processes, canonical lease and queue again immediately before every launch.

**Recovery:** Preserve receipts on failure. Do not retry a duplicate write-once filename; if interrupted before finally cleanup, inspect the exact PID, lease holder and job recovery receipts before repairing only that row with canonical CAS. GPU0 DeepSeek and its active sessions are protected. The original Paperclip assignee remains non-invokable and requires Board recovery for automatic work; direct authorized Chat work can continue.

**Conclusion:** 36/36 synthetic CUDA complete-head numerical tests were independently CPU-verified on two Windows GPUs. This is a genuine CUDA result, not a claim of teacher quality or N64 model success.
