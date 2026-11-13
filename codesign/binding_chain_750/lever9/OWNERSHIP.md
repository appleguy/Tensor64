# Lever9: release Q/K/V before attention while retaining three expert banks

## What the lossless capture proves

The two long baseline refusals are ownership waits. The next shared DMA becomes eligible immediately after the matching old shared owner retires. They total **65.267797 ms across two late tokens**, not 65 ms per token. The arithmetic average of those two captured gaps is **32.6338985 ms/token**; it is not an estimate of the uninstrumented 128-token mean.

Source: `/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-20261112-174528/route/guest_usb.log`; associated loss/CRC/guard receipt is `route/tick-ingested/TICK_PRICE_INPUTS.json`. All six captures are indexed by `MERGED_TICK_PRICE_INPUTS.json` beside `route/`.

| Token | Previous completed load | Refused next shared load | Physical shared slot | Logical owner | Completion-to-issue gap |
| --- | --- | --- | --- | --- | ---: |
| 126 | expert1262 | 1263 | 0 | 1260: group0/layer0, final recurrent pass | 21.169557 ms |
| 127 | expert1272 | 1273 | 1 | 1270: group0/layer0, final recurrent pass | 44.098240 ms |

Exact source events, in CP0 Count ticks at 46,875,000 ticks/s:

| Event | Token126 | Token127 |
| --- | ---: | ---: |
| Expert complete, event68 | 1716042298 | 1760322166 |
| Ring-held refusal, event69/detail5 | 1716043139 | 1760323069 |
| Old shared owner retired, event81 | 1717033362 | 1762388016 |
| Next shared eligible, event72 | 1717033883 | 1762388508 |
| Next shared issue, event1 | 1717034621 | 1762389271 |

Refusal-to-retirement is 21.124757 and 44.052203 ms. Retirement-to-issue is 0.026859 and 0.026773 ms. The separately reported maximum eligibility-observation-to-issue interval is 0.026496 ms; the metrics have different starting events. Other sampled gaps total 7.780587 ms of SD hold, 0.572886 ms of shared/expert handoff, and 0.483394 ms unresolved, for 74.104664 ms across all 39 observed gaps.

The route-only capture contains no pass or stage events. It identifies each logical owner and the matching retirement, but cannot identify the exact attention or FFN instruction executing at the refusal. The final consumer is established by source, not by adding nonexistent stage timestamps.

## Why the shared owner is released late

`benchmarks/n64/heldout_x5_v6/x5v6_ring_sched.h` defines three shared banks and three expert rears. A shared load k may start only after shared_finished[k%3] reaches k-3. `ring_retire_shared` advances that generation only when the previous pass is the layer's final recurrent pass.

`scripts/build_g3_stream_decoder_v1.py` inserts the shared-retire callback immediately after the successful shared `linear(...W[M_WD]...)`. `g3_shared_retire` masks interrupts, releases the shared lease, polls the chain immediately, and unmasks interrupts. Therefore the whole shared bank remains owned through final-pass Q, attention, output projection, shared FFN gate/up and W_D. Its Q/K/V portion has already had its last reader while unrelated W_O/FFN bytes keep the coarse shared lease alive.

`x5v6_main.c:map_stream_layer` copies the CPU-read attention norm, FFN norm and recurrent step embeddings into model-owned arrays at mapping time. Matrix codes and scales remain pointers consumed by RSP. The last shared W_D return is an existing safe whole-shared fence. Releasing the entire shared bank at attention completion would overwrite live FFN matrices.

## Why lever7 made the PI window longer

Lever7 added a fourth shared bank by reducing expert rears from three to two. `lever7/stage_ring.py:patch_sched` changes expert retirement and reuse to k%2 and k-2. Expert load2 can then wait for expert load0's final pass, while baseline expert load2 has an unused third rear. A completed shared phase does not permit the FIFO chain to skip that blocked expert and start a later shared load.

`x5v6_chain.h:w7_chain_advance` leaves the logical load pending in dma_phase=3 while its old expert owner is live. `x5v6_main.c:chain_hw_start` sets transfer_start at the first shared issue. `chain_hw_done` adds end-minus-transfer_start to pi_window_ticks only after both phases finish. **The reported PI window includes phase3 ownership idle between shared and expert transfers.** It is not a physical PI-bus-busy integral.

The lever7 physical result is +120.622823 ms/token wall, +172.784923 ms/token software PI window and +96.428883 ms/token consumer PI wait, with model-stage time changing only +0.284018 ms/token. The source explains the new rear dependency and why idle can move inside the PI window bracket. It does not provide a measured decomposition of every millisecond: variant-specific 4x2 owner stamps are absent. See `codesign/tick_e2e/LEVER8_CERTIFICATION_SUMMARY.json`, `LEVER8_VARIANT_REPRICING.json` and the private `b-7bk-lever7-abba-20261112/ABBA_SUMMARY.json`.

A reduction in a software PI window, or an increase in its ratio to wall time, cannot alone establish a throughput or physical-utilization improvement.

## Implemented schedule and unchanged numerics

The default-off `--g3-ring-release` staging splits each canonical shared record at the exact Q/K/V boundary. It preserves three expert rears and adds only one tail bank:

| Region | Bytes per bank | Bank count | Owner index | Last-use release |
| --- | ---: | ---: | --- | --- |
| Q/K/V prefix | 198,144 | 3 | k%3 | Final recurrent pass, after the existing Q/K/V GEMV block returns |
| W_O, shared FFN, norms and step records | 685,184 | 4 | k%4 | Final recurrent shared W_D return |
| Selected expert | 495,360 | 3 | k%3 | Full final layer-pass retirement |

Each load issues Q/K/V, then tail, then its selected expert. A prefix can be overwritten once its own final reader is complete, while the old layer's independent W_O/FFN tail remains protected in its fourth-bank rotation. The chain must separately honor the tail k-4 and expert k-3 owners before their phases. It retains one physical DMA at a time and FIFO logical load completion. Only fully finalized loads may be mapped to the consumer.

The canonical cartridge bytes and order within each segment are unchanged. Prefix/tail matrix pointers reconstruct the original byte ranges; CPU tail invalidation uses the relocated tail address. The model's loop order, arithmetic and trained routes are unchanged. The safe-release boundary is the existing synchronous return after Q/K/V, not command submission or an assumed DMA completion.

Splitting shared transfer introduces a third descriptor: **30 weight PI descriptors/token instead of 20**, with **13,786,880 weight bytes/token unchanged**. Any extra ISR/descriptor cost and device contention must be measured. This construction removes the coarse dependency on the old same-slot W_D before prefix issue; it does not by itself prove that every observed gap is eliminated or that a new tail/expert wait never arises.

## RDRAM budget and lead direction

The lead's response in `lever9/INBOX.md` permits exceeding the strict 7,597,480-byte tier behind the opt-in flag, retains the **8,357,228-byte hard limit**, and requests ms saved per extra RDRAM KB because the same memory competes with tokenizer tables and the larger vocabulary head.

| Quantity | Bytes |
| --- | ---: |
| Baseline three complete ring slots | 4,136,064 |
| Lever9 prefix3/tail4/expert3 ring | 4,821,248 |
| Additional ring allocation | 685,184 |
| Historical observed baseline high-water | 7,579,584 |
| Conditional high-water before linked-code/layout delta | 8,264,768 |
| Measured final linked static extent increase | 368 |
| Total additional ring plus linked static extent | 685,552 |
| Conditional high-water including linked extent delta | 8,265,136 |
| Conditional hard-limit margin | 92,092 |
| Conditional excess above strict tier | 667,656 |

This is a source-allocation projection. The candidate's linked image and actual guarded high-water remain the authority for fit. No unproven reclamation is credited. Physical ABBA must report both the allocated 685,184-byte cost and the actual A/B peak difference. Report saved ms divided by extra bytes/1000 as ms per kB, and optionally by extra bytes/1024 as ms per KiB; do not silently mix units.

## Tick interpretation

Use `price_schedule.py` and its receipts for the exact current model results. The intended improvement is supported by specific ownership dependencies, and the three expert rears avoid lever7's k-2 dependency. That makes the graph suitable for checking schedule legality and evaluating conditional sensitivity. It does not repair missing RSP/SP-DMA service prices or make physical timing certified.

The existing CPU-overlay replay underpredicts lever7's observed regression by 71.450514 ms/token and gets lever3's sign wrong. Any lever9 estimate must retain this limitation and identify extra descriptor/ISR costs as measured or explicitly assumed. The ABBA run is the test of throughput; no variant wall residual may be inserted into Tick as an artificial service price.

## Reproducing the baseline gap arithmetic without writing outside lever9

The older `lever6/probe_cause.py` recognizes expert issue90; v2 uses66. Supply the additional event mapping before reusing that analyzer, otherwise expert transfer time is incorrectly counted as ring-held gaps:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
from pathlib import Path
from codesign.binding_chain_750.lever6 import probe_cause
probe_cause.START[66] = 'expert'
log = Path('/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-20261112-174528/route/guest_usb.log')
gaps, summary = probe_cause.analyze(log)
for gap in gaps:
    if gap['primary'] == 'ring_ownership_confirmed_at_sample':
        print(gap)
print(summary)
PY
```
