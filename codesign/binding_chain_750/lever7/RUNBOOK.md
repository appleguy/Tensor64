# Lever7: G3 split-ring PI-stall console ABBA gate

**Hardware seat only. This lane has built and tested software but HAS NOT operated the N64, SummerCart64, SD bank, WRX80, or model servers.** The 4×2 ROM is experimental, and it is **not** approved as the default.

## Candidate identity and safety

- Control A, unchanged G3 builder via default-off wrapper: `build-off/g5l2/x5v6_g5l2.z64`; SHA-256 `af9184ea57d72e9d13096be1d678830651bf2d5b12d78c462b4f5e7ca74ce412`.
- Candidate B, `--g3-split-ring-4x2`: `build-on2/g5l2/x5v6_g5l2.z64`; SHA-256 `ae29e73e9a4ace3da2b2d5f850bbad229f3304cd6b847e51c8e587a58d50bc2a`.
- A and direct canonical build are byte-identical only **when the exact output root was reused**. A’s SHA is not the old physical control hash; first compare a fresh A run with the preexisting physical 783.774520 ms/token reference before claiming a paired gain.
- B build: guarded physical, trained T75, 256 context, 128 prompt tokens + 128 generated tokens, `--text-pad 4096 --moe-gap 4:1786048`, 64 MiB ROM. No arithmetic changes; **N64 RSP and PI relocation have not run on guest hardware or emulator**. The host CPU reference is 128/128 bit-exact and cannot establish physical ROM parity.
- B four shared slots of 883,328 B (`k%4`) plus two expert slots of 495,360 B (`k%2`), independently fenced. Allocation 4,524,032 B versus A 4,136,064 B, +387,968 B. Baseline observed high-water 7,579,584 B, B projected **7,967,552 B**, hard limit 8,357,228 B, projected 389,676 B margin. **This is NOT measured high-water**; it exceeds the stricter 7,597,480 B tier by 370,072 B. The physical guard verdict overrides the projection.
- B reuses expert rear sooner, and a two-slot rear might replace the original 2→3 stall with a 1→2 stall. Do not assume PI streaming will stay continuous. Tick priced-only cadence A 774.559509/B 777.353408 ms/token, a +2.793899 ms modeled **regression**, with 22,062 unpriced events/token. Tick is not a hardware decision.

## Physical measurement sequence (authorized console owner, separate seat)

1. Read `lever6/RUNBOOK.md` and reuse its existing validated 128-token trained-bank T75/CRC/guards capture runner, USB logging, PI-busy bins, and SD bank identity. Verify the exact A/B ROM SHA above before any console operation. Keep the SD bank, PI timing, context, sampler, power state, case, and run counters fixed.
2. Run an **A-B-B-A** sequence twice (two complete interleaved pairs at minimum), including the entire 128-token timed decode each time. Prefer A-B-B-A / B-A-A-B or equivalent alternating order to rule out temperature/priming drift. Capture all per-token `total_ticks`, `pi_window_ticks`, `pi_bytes`, `pi_wait_ticks`, PI ISR/poll counters, `max_dma_in_flight`, PI reset/missed DMA, and any ring wait/phase3 stamps supported by the selected capture.
3. Before inspecting throughput, require **128/128 token IDs and full-logit CRC exact** against `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt`, **255/255 guard checks**, successful stream accounting (20 shared/expert layer loads per token), no stalled/partial/reordered loads, `max_dma_in_flight=1`, and physical RDRAM high-water **≤8,357,228 B** with no overlapping buffers. Halt the trial and reject B if any parity, memory, cache, PI, or crash guard fails.
4. For each A/B pair, compute mean/median 128-token wall time (CP0 46,875,000 ticks/s), the physical PI occupied-time/window and idle partition separately, bytes/token, the observed gap after expert load2 before next shared load3, and **any new expert-phase waiting on rear slot2**. Do not equate CPU completion stamps to hardware PI busy. Compare with the historical 783.774520 ms/token and 716.36 ms PI-window baseline only after establishing A matches that setup.
5. Accept B only with paired physical wall improvement, no regression in long-context tail or phase3 stall, all exactness and memory gates passed, and a replicable steady wall time **≤750.000 ms/token**; if PI-idle is still nonzero, report it honestly. A reduction in observed idle without wall improvement is **not a win**. If B is slower or neutral, reject and retain A.

## Host verification commands (read-only w.r.t. console)

From `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
python3 -m unittest -v codesign.binding_chain_750.lever7.test_lever7
clang -O2 -std=c11 -Wall -Wextra -Werror -I codesign/binding_chain_750/lever7/build-on2/g5l2/source/benchmarks/n64/e2e_decoder_v1 codesign/binding_chain_750/lever7/test_split_ring.c -o codesign/binding_chain_750/lever7/test_split_ring
codesign/binding_chain_750/lever7/test_split_ring
cmp codesign/binding_chain_750/lever7/host-on2-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
cmp codesign/binding_chain_750/lever7/build-off-wrapper-archive/g5l2/x5v6_g5l2.z64 codesign/binding_chain_750/lever7/build-off/g5l2/x5v6_g5l2.z64
python3 codesign/binding_chain_750/lever7/price_scenarios.py
shasum -a 256 codesign/binding_chain_750/lever7/build-{off,on2}/g5l2/x5v6_g5l2.z64
```

Build command for B, already run with exit 0 (**software only**):

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 codesign/binding_chain_750/lever7/build_optin.py \
  --trained-export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --trained-checkpoint /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/final-e1.pt \
  --g3-architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --ctx 256 --g3-sustained --g3-physical --g3-t75 \
  --g3-sd-extents /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/bank_extents.json \
  --prompts /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/chat_prompt.json \
  --allow-dirty --text-pad 4096 --moe-gap 4:1786048 \
  --g3-split-ring-4x2 \
  --output-root "$PWD/codesign/binding_chain_750/lever7/build-on2"
```

The build output directory must be absent before rebuilding, and different output paths can change ROM bytes via path-sensitive linking. To regenerate, create a **new** output root inside lever7 rather than replacing the archived receipt. Do not flash from this lane.

**Single next step:** authorized console owner performs the two-session A/B/B/A trial above and reports parity, actual PI and expert-slot gaps, memory guards, and paired ms/token; reject any variant that does not clear all gates.
