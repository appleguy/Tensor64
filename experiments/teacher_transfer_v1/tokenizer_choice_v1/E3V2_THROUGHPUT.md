# E3 v2 throughput investigation, 2026-11-11

Jobs 300 (P16) and 301 (C16) were still running when inspected. No trainer or queued job was changed. The observations below are snapshots, not a controlled benchmark. The data path is a credible host-side contributor, but the available evidence does not establish the dominant cause of the remaining throughput gap.

## Steady-state comparisons

Consecutive `progress.jsonl` records at step >=50, using their elapsed-time differences; throughput divides the fixed padded positions per update by the median step time. The v1 runs have different data and training schedules, so these are directional comparisons rather than an isolated experiment.

| Run, seed 1996 | Sample intervals | Median seconds/update | Padded positions/update | Median padded positions/s |
|---|---:|---:|---:|---:|
| v1 P16 | 129 | 2.762 | 131,072 | 47,458 |
| v1 C16 | 129 | 2.893 | 131,072 | 45,307 |
| v2 P16 | 215 | 8.133 | 262,144 | 32,232 |
| v2 C16 | 121 | 9.397 | 262,144 | 27,897 |

The v2 rates are about 32% and 38% lower than the corresponding v1 rates. V2 uses batch 16, sequence length 256, accumulation 64; v1 uses the same batch and sequence geometry but accumulation 32. Therefore seconds per update alone exaggerate the difference: v2 does twice as many padded positions and microbatches per update. At the sampled final records, P16 reported 202,083 real tokens out of 262,144 positions and C16 210,656 out of 262,144; these are different steps, not a matched-arm comparison. Padding still consumes model computation, so report padded throughput separately from real tokens and raw bytes.

## Profile and attribution

Step-20 profiler summaries are under `C:\Tensor64\e3v2-train-1996-{p16,c16}\profile\summary_step20.json`. V2 P16/C16 respectively reported 23.31/18.20 s profiled wall and 9.15/9.09 s summed self-device event time. V1 seed-1996 C16 reported 8.48 s wall and 4.57 s summed device events. The profiled step has instrumentation overhead and is not representative of normal step time; sums of device event times can overlap and are not GPU occupancy. Compiled graph calls in the v2 summaries occur 640 times for one graph and 1,280 for each of three others, versus 320 and 640 for v1 C16, consistent with twice the accumulation work. The graph entries demonstrate compiled execution; they do not exclude graph breaks or recompilation elsewhere.

The readable queue transcripts `E:\Tensor64\gpu{0,1}-queue\running\{300-e3v2-train-p16,301-e3v2-train-c16}.log` contain only PowerShell transcript headers, not trainer output. Searches found no `torch._dynamo`, recompilation, graph-break, cache-limit, or compile warnings, but these empty transcripts cannot establish their absence. Obtain captured trainer stderr or a later instrumented run to assess recompilation and fallback.

Each process synchronously reconstructs source documents, encodes both tokenizers, computes paired windows and packs the entire next update before its first microbatch (`e3_mellum/paired_sampler.py` and its scheduler). Existing pinned transfer prefetch drains within one update; it does not prepare the next update concurrently. This identifies an avoidable serial host segment, but current progress records do not time it separately. The observed process private commitments of roughly 26–31 GiB are not resident working set and do not prove CPU saturation. Without per-update preparation timings and CPU sampling, decoding/tokenization cannot be declared the sole or dominant bottleneck.

A point-in-time `nvidia-smi` showed the two training processes on separate GPUs 0 and 1, with another workload on GPU 2 and Windows desktop processes on GPU 1. Sampled GPU utilization varied (including 0%, 51%, and 52% for training devices across snapshots). These instantaneous readings neither establish sustained utilization nor exclude shared CPU, PCIe, or desktop contention. No unrelated workload was modified.

## Future-only mitigation and verification

`--e3v2-prefetch` opts into a single CPU worker that prepares at most one next paired update while the consumer trains the current update. It preserves iterator order, propagates worker exceptions, and stops at the planned update count; default behavior remains synchronous. It can increase simultaneous CPU activity and memory consumption by one update, and Python/GIL behavior and shared-host contention may limit or reverse any benefit. It is not applied to jobs 300/301. A pause may wait for an already-running preparation to finish.

Future progress records report `e3v2.update_build_s` (worker preparation time) and `e3v2.update_ready_wait_s` (consumer wait at the update boundary); in synchronous mode both approximate preparation time. Compare these alongside padded positions/s, real tokens/s, bytes/s, CPU utilization, and actual compiler stderr in a controlled identical-data A/B run. A throughput smoke on WRX is deferred while 300/301 are active to avoid adding CPU load. The CPU-only unit test checks ordering, bounded production, concurrent preparation, and exception propagation; it does not claim a measured speedup.
