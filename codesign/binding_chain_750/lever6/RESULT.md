Incomplete: Exhaustive ring-DMA versus non-ring-DMA intervals are accounted for across the available 128-token trace; exclusive hardware PI-idle causes are NOT identifiable without the newly built physical cause probe.
Changed: Added pi_timeline.py, PI_INTERVALS.csv, PI_TIMELINE.json, probe_cause.py, default-off PI cause stamps + route-wakeup build flags, scenario_price.py, SCENARIOS.json, five host tests and RUNBOOK.md. N64 guarded route/probe ROMs build; host replay 128/128 exact; no console touched.
Verify: cd /Volumes/NVM/AI_Coding_Projects/Tensor64 && python3 -m unittest -v codesign.binding_chain_750.lever6.test_lever6 && python3 codesign/binding_chain_750/lever6/scenario_price.py && cmp -s codesign/binding_chain_750/lever6/build-off.wrapper/g5l2/x5v6_g5l2.z64 codesign/binding_chain_750/lever6/build-off/g5l2/x5v6_g5l2.z64
Measured: Baseline 783.774520 ms/token, PI window 716.36 ms (91.399%), PI-off 67.414520 ms; traced stable 795.023873, ring-DMA-bracketed 716.722964 ms (90.151%), non-ring 78.300909 ms. Main gaps 2→3: 51.3636; two 1→2: 20.9975 ms/token. Conditional, NOT physical: ~751.938 ms/token and 35.578 ms residual PI-off, sensitivity 733.543–777.031 ms.
Next: Authorized hardware seat captures the two-token cause probe and matched control/route-wakeup ABBA, then attributes the unobserved PI owner and validates throughput before any default change.

Code commit: 65eec348 (source parser, opt-in stager, host tests, local artifact ignore policy).

## What was measured and what is still not known

The physical no-flag control and PI-window numbers are copied from codesign/binding_chain_750/RESULT.md, which measured two baseline B1/B2 runs, all 128 T75 output IDs/CRCs exact, 255/255 memory guards, and 7,579,584-B RDRAM high-water. The current lane did not run or touch the N64, SC64, or WRX80.

The new timeline parses /Volumes/NVM/Tensor64-Private/working/b-7bk-edge-stamps-run2/guest_usb.log. All 128 token boundaries have zero lost main or IRQ events. It normalizes CP0 Count modulo 2^32 at 46,875,000 ticks/s and pairs event 1 or 66 PI issue with 67/68 software-observed completion. The CPU stamps bracket weight ring DMAs, but they are not physical PI bus transitions; the gaps can include SD/Engram/SC64 PI users. It partitions token time into ring DMA, non-ring time, and explicit unknown boundary; all token intervals close without overlap. PI_INTERVALS.csv contains 5,241 observed intervals. The initial cross-prefill completion lacks its issue, as expected. Excluding token 0 startup and token 127 context drain leaves 126 steady tokens with complete coverage, summarized in PI_TIMELINE.json.

| Measured partition | Mean ms/token | Percentage of that run |
| --- | ---: | ---: |
| Untouched physical control, total | 783.774520 | 100% |
| Control PI occupied window | 716.360000 | 91.399% |
| Control outside PI window, causal owner unknown | 67.414520 | 8.601% |
| Separate instrumented 126-token steady mean, total | 795.023873 | 100% |
| Traced CPU-bracketed ring DMA | 716.722964 | 90.151% |
| Traced non-ring interval (not proven bus-idle) | 78.300909 | 9.849% |

**The traced run costs ~11.249 ms/token more than the physical baseline and is not a speed estimate for untraced changes.** The previous 16.878 ms/token ring_PI_fence stage accumulator is CPU-only measurement, not 16.878 ms of proven PI idle.

### Exact location ledger for the 78.300909 traced non-ring milliseconds

| Sequential ring-load transition, stable 126-token mean | Gaps per token | Mean ms/token | Causal confidence |
| --- | ---: | ---: | --- |
| k mod10 2→3 (load2-to-load3 gap) | 1 | 51.3636 | Ring-slot lifetime **or** unresolved layer-compute dependency; wait for 69/81/82/85 stamps |
| k mod10 1→2 (both within/across token window) | 2 | 20.9975 | Prefetch/retirement, CPU compute and potentially SD/route; wait for cause stamps |
| All other DMA handoffs and boundaries | Various | 5.9398 | Mostly small direct handoffs plus context-dependent late gaps; distinguish SD, PI-owner, ISR dispatch |
| **Total** | | **78.3009** | Software-observed non-ring time only |

For example, each 2→3 gap grows from ~45 ms near initial tokens to ~57 ms near token 126 as attention context length increases. The current event filter lacks ring slot retirement, route publish and SD hold, so the preceding table partitions by **transition**, not by exclusive cause. Never equate an observed ring-nontransfer interval with free cartridge PI time.

## Changes safely landed inside lever6

- pi_timeline.py: loss-checked, wrap-aware, per-token exhaustive interval reconstruction, CSV and JSON outputs; emits an unknown classification rather than guessing hardware occupancy.
- probe_cause.py: for the new two-token capture, pairs shared/expert PI register-issue stamps against software completion and attaches sampled no-issue, slot-retired, route-published, fence, SD and eligibility evidence. Multiple tags are preserved; causal categories are explicitly tentative.
- stage_pi.py + build_optin.py: flag --g3-pi-cause-probe compiles only in guarded physical T75 and stages the existing ring probe plus event 1/2 issue/complete, 90 pre-expert register issue, 91 exact trained route publish, and wider bounded trace buffers. The shared builder originally strips the inactive deferred-router branch before its ring-probe rewriter checks both branches; this wrapper restores only a dead #if 0 anchor inside the opt-in staging process, without changing the live router. A 4-KiB text-pad probe failed the guarded I-cache alias audit; the successful diagnostic build uses --text-pad 8192. This failure was not treated as a usable ROM.
- Flag --g3-pi-route-wakeup inserts a single guarded chain_poll_guarded call after the exact previous-token trained routes are published, under existing chain synchronization. PI ISR remains the unique hardware issuer; no extra ring, no byte order or arithmetic changes. It is opt-in, and may yield no hardware gain.
- scenario_price.py uses only the measured physical window + traced gap share and explicitly stated recovery/overhead assumptions; SCENARIOS.json records the conditional projections. The source Tick two-token model was run for ring3/ring4, not misrepresented as physical timing.

The no-flag wrapper and direct canonical builder produced byte-identical ROMs **when both used the same output-root**: SHA-256 d5298dd4f286c60342004743cf9c24321beb0910c24f9e4760117f566e08c7c6; cmp exit 0. Different output roots produce different linked ROMs due path-sensitive link/layout and are not a valid comparison.

Guarded ROMs and exact host replay:

| Build | ROM SHA-256 prefix | Outcome |
| --- | --- | --- |
| control off | d5298dd4 | canonical and wrapper ROM byte comparison matched |
| route wakeup on | 4a2f45ed | ROM build passed; host 128/128 exact, output SHA b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd |
| cause probe on, 8-KiB text-pad | d23f118b | ROM build passed; host 128/128 exact, same output SHA |
| rejected 4-KiB-text-pad probe | none | I-cache alias failure, not eligible for hardware |

Focused verification: five Python unit tests PASS; native C chain_edges PASS, ring_regions PASS, x5v6 schedule (G3, R2) PASS. No physical performance claim, no ROM install, no hardware benchmark in this lane.

## Costed schedules and RAM gates

The available Tick priced-only two-token ring graph reported 774.559509 ms/token cadence and 90.294% PI utilization **both** with 3 and 4 ring slots. It still has **22,062 unpriced events per token** including attention and SP-DMA work. Its 0.0-ms ring4 difference is NOT a certified prediction; it cannot rule out a physical schedule improvement. Route wakeup's extra CPU poll and route-publication latency are unpriced in this graph.

| Change | Build flag and certification | Extra RDRAM | Current Tick price / evidence |
| --- | --- | --- | --- |
| Existing ISR chaining and early shared-region retirement | Already on, unchanged | 0 | Hardware baseline only; another ISR is redundant |
| Publish route then poll immediately | --g3-pi-route-wakeup BUILT, 128/128 host exact | 0 | Extra poll unpriced; physical ABBA needed |
| Source-stamped cause capture | --g3-pi-cause-probe BUILT, 128/128 host exact | Diagnostic-only ~9,728 B event buffer delta | Timing overhead, not a speed optimization; hardware capture needed |
| Four whole ring slots | BLOCKED, not available | +1,378,688 B; 601,044 B beyond measured 777,644-B headroom | 0 gain in incomplete Tick; cannot safely build |
| Independent early 640-KiB shared prefix, scatter/gather expert | Design only, not implemented; proposed --g3-pi-front-lookahead640k | +655,360 B nominal, strict guard margin insufficient | Cannot price until DMA/cache and full mapping modeled; host exactness not established |
| Route-aware image packing or earlier trained routing | Design only, no flag enabled | Dynamic expert offsets and potential ROM duplication | Unpriced; numerical and manifest proof needed |
| RSP direct PI DMA issue | Not wired; RSP's SP-DMA is not a substitute for CPU PI-register writes | N/A | Existing ISR already issues as early as safe |

Potential deterministic schedule: while DMA k is active, consume the oldest ready ring slot on the RSP; on its shared last-use, retire the front region; PI ISR issues next shared DMA into a provably free region immediately, or completes the routed expert phase in the same logical slot. Publish the next token's trained routes as soon as the exact activations are available, and wake the chain once. Future split-front prefetch would run the next shared **route-independent** prefix into spare memory before the original slot is free; the remaining shared bytes and selected expert must be made visible only after lifetime fences and cache invalidation, without copying/overwriting live weight operands. Existing three-slot geometry and arithmetic are retained until the host replay, memory guards and physical trace validate a new storage map.

The measured headroom limit is 8,357,228−7,579,584 = **777,644 B**. A fourth complete ring slot at 1,378,688 B overflows it by **601,044 B**. The stricter recorded 7,597,480-B bound leaves only 17,896 B above measured high-water. The proposed 640-KiB scratch therefore **does not yet pass** the stricter memory gate, even before any code overhead.

## Conditional throughput estimate (not hardware validation)

Baseline PI-off gap 67.414520 ms/token. Almost all (99.3486%) traced non-ring time is in gaps ≥1 ms, but that percentage says nothing about how much is actually removable. Assuming a redesigned, memory-safe front-prefetch/release combination recovers 55% of this long-gap exposure, *keeps PI occupancy 716.36 ms unchanged*, and adds 5 ms of unhidden CPU handling:

- Hypothetical saved gap 36.836 ms/token.
- Hypothetical wall **751.938 ms/token** and residual PI-off **35.578 ms/token**.
- Broad parameter sensitivity 25% recovery +10 ms overhead to 75% +0 ms: **777.031–733.543 ms/token**, residual idle **60.671–17.183 ms/token**. This is not a confidence interval and the optimistic case is not currently memory-safe.
- The **implemented route-wakeup alone has no evidence of a measurable throughput saving**. No code path currently certifies the ≤750 ms/token target.

## Verification commands (Mac Pro only, without touching hardware)

From the repository root:

    python3 -m unittest -v codesign.binding_chain_750.lever6.test_lever6
    python3 codesign/binding_chain_750/lever6/pi_timeline.py /Volumes/NVM/Tensor64-Private/working/b-7bk-edge-stamps-run2/guest_usb.log --output codesign/binding_chain_750/lever6
    python3 codesign/binding_chain_750/lever6/scenario_price.py
    clang -O2 -std=c11 -Wall -Wextra -Werror -Ibenchmarks/n64/heldout_x5_v6 benchmarks/n64/heldout_x5_v6/test_chain_edges.c -o codesign/binding_chain_750/lever6/test_chain_edges
    codesign/binding_chain_750/lever6/test_chain_edges
    clang -O2 -std=c11 -Wall -Wextra -Werror -Ibenchmarks/n64/heldout_x5_v6 benchmarks/n64/heldout_x5_v6/test_ring_regions.c -o codesign/binding_chain_750/lever6/test_ring_regions
    codesign/binding_chain_750/lever6/test_ring_regions
    clang -O2 -std=c11 -Wall -Wextra -Werror -Ibenchmarks/n64/heldout_x5_v6 benchmarks/n64/heldout_x5_v6/test_x5v6_sched.c -o codesign/binding_chain_750/lever6/test_x5v6_sched
    codesign/binding_chain_750/lever6/test_x5v6_sched
    cmp -s codesign/binding_chain_750/lever6/build-off.wrapper/g5l2/x5v6_g5l2.z64 codesign/binding_chain_750/lever6/build-off/g5l2/x5v6_g5l2.z64
    cmp -s codesign/binding_chain_750/lever6/host-route-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
    cmp -s codesign/binding_chain_750/lever6/host-probe-route-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt

Exact build commands and build output receipts are preserved under lever6/build-route.log, build-probe-route-stamps.log, build-off.log, and build-off.samepath-direct.log. RUNBOOK.md contains the authorized hardware follow-up; no hardware actions are performed here.

**Single next step:** have the hardware seat capture the default-off 2-token PI cause probe and interleaved control/wakeup 128-token A/B, then update the interval-cause ledger and enable nothing unless it is faster, exact and memory safe.
