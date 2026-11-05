# T-49: deployed-scale QAT receipt

HOST / UNCLEAN. CPU only; no GPU, SC64, console or corpus evaluation. Implementation and evidence are in the same commit as this receipt; the exact commit is recorded on the Paperclip issue.

`--qat-scale {fp32,q15}` is available in both T64CS trainers and SFT, with `fp32` as the unchanged default. Checkpoints record the mode and evaluation loaders restore it. Q15 keeps code selection against the FP32 source scale, then uses one shared Q0.15 scale rule in forward and export. The forward has an identity straight-through gradient and reports `qat_q15_clamped_tiles` and `qat_q15_tile_evaluations` in model telemetry when collection is enabled. Counts describe quantization evaluations; repeated loops count again unless cached. Export still rejects upper overflow. Declared FP32 checkpoints require `--allow-scale-gap`; checkpoints without scale metadata warn that parity is unverified.

Exact fixture parity also required matching Engram's stored FP16 row scales (and FP16 rows for 16-bit tables). This is restricted to Q15 mode. Existing Triton FP32 quantizers are bypassed in Q15 mode in favor of the shared PyTorch implementation; CUDA performance is unmeasured. The loop-cache path is covered on CPU.

Frozen fixture: `/Volumes/NVM/Tensor64-Private/working/sco587-cdb3-export-v3/records`. Regenerated source state hash `2a1db4fbcc52` matches its frozen manifest. The records were read in place, without regeneration or modification. P1 is `[2,17,233,4097]`; P2 is `[8191,31,1024,7,73]`. Both rollouts cover the full original 16-step fixture length. Logit gaps use common source prefixes; greedy token matches also compare independent free-running HOST sequences. The threshold is the existing approximately 2e-6 HOST numerical tolerance (3e-6 assertion).

| Mode | Prompt | Decode max logit difference | Prefill max difference | Greedy prefix match | First route mismatch |
| --- | --- | ---: | ---: | ---: | --- |
| FP32 before | P1 | 0.05555080 | 0.01829165 | 16/16 | Step 5, position 8, routers 3 and 8 |
| FP32 before | P2 | 0.01703551 | 0.01726256 | 16/16 | None |
| Q15 after | P1 | 1.78814e-6 | 1.78814e-6 | 16/16 | None |
| Q15 after | P2 | 2.14577e-6 | 1.90735e-6 | 16/16 | None |

The original step-5 failure was a router mismatch, rather than a greedy token mismatch within these 16 steps. Q15 fixes that route mismatch and brings logits within the existing HOST tolerance. Every route at every prefix position matches in Q15 mode. See `fixture.json` for individual steps and token sequences.

Real A2 snapshot: `F:\Tensor64\runs\t64lead_a2_cdb3moe\final.pt`, retained locally at `/Volumes/NVM/Tensor64-Private/working/t49-qat-q15/a2-final.pt`, checksum prefix `5855afc10d72`. Metadata reports step 22,888 and 2,999,975,936 tokens. This is an informational scale-mode comparison on arbitrary fixture token IDs, without corpus reads. A2 has `kv_share_loops=true`, which the present CDB3 exporter rejects; these numbers do not establish A2 ROM parity.

| A2 prompt | Max FP32/Q15 logit gap | First greedy divergence |
| --- | ---: | --- |
| P1 | 0.01366758 | None within 16 steps |
| P2 | 0.01691580 | None within 16 steps |

CPU cost: PyTorch 2.14.1, four threads, one QAT linear forward/backward, 512x512 weights and 16 tokens, five warmups and 50 alternating measurements per mode. Median FP32: **0.51160 ms**; median Q15: **0.53640 ms**; overhead **4.85%**. This measures the tile quantizer plus linear forward/backward, not full training throughput. Raw samples are in `fixture.json`; the A2 invocation's separate benchmark remains in `a2.json`.

Focused verification, including both trainers' one-step synthetic Q15 runs, SFT metadata/resume/eval loading, legacy default equality and gradients, scale boundaries, cloud/local parity, loop-cache parity, existing QAT tests, and all seven original exporter tests:

```text
Ran 34 tests in 2.147s

OK
```

Full test names are in `tests.log`. The separate pre-existing adversarial exporter suite still has its two documented failures: aligned expert manifest-record aliasing and finite float64 auxiliary values overflowing FP32. Those exporter-review defects were not changed by this slice; no claim that all repository tests pass is made.

Partial columns remain padded only in QAT; the exporter still rejects matrices without full 8x64 tiles. This interaction is covered by a regression test. No partial-tile ABI was added.

Reproduce using `/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python`:

```sh
python scripts/measure_qat_scale_gap_v1.py --fixture /Volumes/NVM/Tensor64-Private/working/sco587-cdb3-export-v3 --out /Volumes/NVM/Tensor64-Private/working/t49-qat-q15/fixture.json
python scripts/measure_qat_scale_gap_v1.py --a2-checkpoint /Volumes/NVM/Tensor64-Private/working/t49-qat-q15/a2-final.pt --out /Volumes/NVM/Tensor64-Private/working/t49-qat-q15/a2.json
python /Volumes/NVM/Tensor64-Private/working/t49-qat-q15/run-tests.py
```

Residual data status remains UNCLEAN: 178 train / 4 validation legacy locked-evaluation hits unresolved; 297 train / 2 selection lexical candidates excluded without independent disposition; semantic, near-duplicate, source-family and SFT all-turn scans incomplete. These are inherited residuals, not newly evaluated claims.

The G2-B Lead's freeze command must bind `--qat-scale q15` for the main run (QAT from step 19,465) and SFT, as specified in the assignment. This slice supplies the implementation and numerical evidence; it does not launch either run or edit the Lead's PREREG command.
