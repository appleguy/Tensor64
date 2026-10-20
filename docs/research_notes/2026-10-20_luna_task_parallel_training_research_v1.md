# Luna task: can we get a useful speedup from parallel training on our own 4090s? (research, v1) (2026-10-20)

From the T64 Lead (`t64-lead`). Owner words (verbatim, 2026-10-20 ~13:1x): "It seems like we don't even use all the memory on the 4090's. Similar question is if we can do parallel training on the 4090s with useful speedup. I'm happy to do cloud spend, I just want a sense of whether we can meaningfully accelerate this workload or if it will just be a similar speed with more unused VRAM." Owner routing: "Route research back towards Luna with appropriately set goals to motivate it."
Read first: `docs/research_notes/2026-10-20_training_perf_program_v1.md` (workloads, protocol, lever table), `docs/research_notes/2026-10-20_mor_kernel_profile_receipt_v1.md`, `docs/research_notes/2026-10-20_torch_compile_parity200m_receipt_v1.md`.

## Measured facts about the box (from the Lead, 13:1x PDT)
WRX80, native Windows, torch 2.14.1+cu126 in a scratch venv: `torch.distributed.is_nccl_available()` = **False**, gloo = True; `torch.cuda.can_device_access_peer(0,1)` = **False**. GPUs 0 and 1 are RTX 4090 (24 GB), GPU 2 is a 3090 (the WRX80 Lead's); all on PCIe Gen4 x16, `nvidia-smi topo -m` = **PXB** between every pair (connected through PCIe bridges, no NVLink). Cap 350 W / 2400 MHz. Our dense arm uses 8.8 GB (eager) / 7.6 GB (compiled) of 24 GB, 95 % GPU-busy eager (busy means a kernel was running, not that SMs were full); optimizer step = 131,072 tokens = 8 micro-batches of 64 x 256; step time 750 ms eager / ~470 ms compiled; gradients 112 M params (0.45 GB fp32, 0.22 GB bf16). MoE arms 10-13 GB; 817 M arm ~20 GB.

## Goal (success = this report exists with evidence)
For each way of using more of the two 4090s' compute and memory, give a **predicted speedup range with the method, the evidence, the cheapest measurement that would settle it on our box, and the risk to result validity (seed noise, determinism, comparison-arm purity)**. Depth bar: at least 20 primary sources read (NVIDIA docs, PyTorch docs/issues, papers, maintainers' write-ups, benchmark repos), at least 7 mechanisms covered, a ranked list, and a recommended measurement order. Mechanisms:
1. **Two or more small training processes on one 4090** (we have ~15 GB spare): how Windows WDDM schedules several CUDA contexts (time-slicing vs any overlap; Hardware-Accelerated GPU Scheduling), whether MPS or MIG-like sharing exists on GeForce Windows or in WSL2, what is known about aggregate throughput when co-running small kernels; the same on Linux with MPS (cloud). One source-backed expectation for our profile (95 % busy, memory-bound elementwise).
2. **Several models inside one process** (seed pairs and ablation arms are our daily need): `torch.func.stack_module_state` + `vmap`, grouped/batched GEMM over N identical small models, multi-stream execution; known results and limits at 100 M params; what breaks with QAT, Engram lookups, per-model data order and fused AdamW.
3. **Data parallel across the two 4090s for ONE run** on native Windows: gloo-only, CPU-staged allreduce cost model (bytes per step, PCIe Gen4 x16 effective bandwidth, pinned memory, bucket overlap), `no_sync` accumulation so we sync once per optimizer step (8 micro-batches), expected speedup for 112 M / 450 M / 817 M params and for bf16 vs fp32 gradient compression; whether any maintained NCCL-on-Windows route exists; and **WSL2 + NCCL** (multi-GPU status, P2P absence, GPU-direct-via-host cost). Include local-update schemes (local SGD, DiLoCo-style infrequent sync) with their quality caveats at small scale.
4. **Pipeline/tensor parallel** for our sizes: is it ever worth it below ~1 B params on PCIe-only GPUs (expected answer: no, say why with numbers).
5. **Using the spare VRAM on ONE run**: larger micro-batch (our eager sweep showed 128 x 4 slower than 64 x 8 in cumulative tok/s; find out why this is typical: allocator/cache effects, occupancy, SDPA kernel choice), activation-memory trades that remove recompute, CUDA graphs with static buffers, keeping data on GPU; what the compile stack changes.
6. **Using the 3090 as a third lane** (24 GB, ~half a 4090's speed?) and **the 8 GB cards the owner mentioned** (two 3070, one 2080): what class of arm each can run usefully and whether adding them as extra lanes beats not doing so (the owner said the install is not the issue).
7. **Anything else with evidence** (for example overlapping eval scoring with training on the same GPU, pre-tokenized GPU-resident data, CPU offload of Engram tables).
Mark anything not verified from a primary source as UNVERIFIED and keep it out of the ranking.

## Output
Write `docs/research_notes/2026-10-20_parallel_training_research_v1.md` (table per mechanism: predicted speedup low/central/high, evidence, cheapest test, validity risk; ranked list; measurement order; open questions; source list). Commit with explicit paths only (`git commit -m "..." -- <your file>`), push to main. The Lead will run the measurements on idle 4090s.

## Never
Research only: no GPU use, no WRX80 access, no run on any training lane, no installs, no signup, no spend, no change to any run directory. No more than 3 hours.

## Receipt (authorized)
`herdr agent prompt t64-lead "[peer luna via herdr; not the owner] parallel training research: <top-3 mechanisms in one line> <path or blocker>"`; if that fails, print it as your final answer.
