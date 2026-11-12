# G3 PI stream: physical capture runbook

Hardware seat only. This lane built ROMs and ran host tests; it has not operated the console, SC64, WRX80, or model servers. Diagnostic ROM timing is not production timing.

## Prior measurements

- Physical A/B baseline: 783.774520 ms/token, 128/128 exact; the PI occupied window is 716.36 ms/token (91.399%), leaving 67.414520 ms outside that window. This window includes software observations, not exclusively cartridge DMA bus cycles.
- Separate traced physical run b-7bk-edge-stamps-run2/guest_usb.log: 128 tokens with zero lost events. Stable tokens 1..126 average 795.023873 wall, 716.722964 ms software-bracketed ring DMA (90.1511%), 78.300909 ms without ring DMA. Do not substitute traced occupancy for untraced baseline.
- Dominant traced intervals: k modulo10 2→3 averages 51.3636 ms/token, the pair of k modulo10 1→2 gaps 20.9975 ms/token. Together they account for ~92% of ring-nontransfer windows. They are ownership/dependency candidates, not exclusively bus-idle causes.
- The 16.878 ms/token ring_PI_fence in the separately instrumented stage_acc2 run is CPU-only stage time and may overlap PI. Do not subtract it from idle.
- Existing 128-token edge trace lacks ring retirement, scheduler-refusal, route-publication and SD-hold cause stamps; this is why a new diagnostic ROM is necessary.

## ROMs built, no hardware operation

| Purpose | ROM under codesign/binding_chain_750/lever6 | SHA-256 prefix |
| --- | --- | --- |
| Matched no-flag control, canonical builder | build-off/g5l2/x5v6_g5l2.z64 | d5298dd4 |
| Opt-in route publication wakeup | build-route/g5l2/x5v6_g5l2.z64 | 4a2f45ed |
| Diagnostic-only cause probe | build-probe-route-stamps/g5l2/x5v6_g5l2.z64 | d23f118b |

All three derive from the pinned trained export and pass host replay 128/128 with SHA-256 b897aa01...; the no-flag wrapper versus direct canonical build compared byte-identically when built to the same output path. A previous probe at 4-KiB text padding failed the I-cache alias check and was rejected. The valid diagnostic needs 8-KiB text pad and has additional trace overhead. NEVER use it for speed comparisons.

## Hardware-seat action

1. Keep the physical SD bank and prompts unchanged. On the authorized hardware seat perform at least two interleaved A1→B1→B2→A2 sessions: control build-off versus route-wakeup build-route. Capture all 128 T75 outputs, IDs, CRCs, 255 memory guards, PI-window counters, high-water, SC64 errors and per-token ms. Abandon the variant on any mismatch, DMA reset, hang or RDRAM guard failure.
2. In a separate session capture the diagnostic build-probe-route-stamps ROM using the existing b-7bk-edge-stamps-run2 capture harness and its same 16-byte big-endian edge_config.sav prefix (magic G3ED, mode0, bitwise complement). The probe records positions 126–127 only, with T64EDGE event 83/84 token delimiters. Save complete guest_usb.log, all META and EVENT lines, RING_GEOMETRY, T75 outputs and guards. Do not compare its timing with untraced A/B timings.
3. Verify T64EDGE,META lost_main=0 and lost_irq=0. Analysis command, from repository root:

   python3 -m codesign.binding_chain_750.lever6.probe_cause /absolute/path/to/captured/guest_usb.log --output codesign/binding_chain_750/lever6/cause-capture

   Read CAUSE_INTERVALS.csv and CAUSE_SUMMARY.json. The parser refuses lost events, non-monotonic timestamps and inconsistent DMA phases.
4. Event mapping: 1 = shared PI preissue; 90 = expert PI preissue; 67/68 = CPU software-observed phase completion; 69/no-issue detail 5 = ring slot still owned, 3 = SD hold, 8 = expert region owned, 6 = hardware refused; 85/86 detailed refusal 1 = other PI owner busy, 2 = route unpublished, 3 = invalid route; 81/82 = shared/expert retirement; 72/73 = shared/expert eligible; 91 = trained next-token route published; 25/26 = SD job; 14/15 = layer fence. The probe also has pass begin/end stamps.
5. Assign each gap conservatively. No-issue slot busy before retirement is evidence of ring-lifetime blocking; refusal/route-before-91 is route gating; SD hold overlapping SD job is not free PI; hardware-refusal/PI-busy means another owner rather than idle. Gap after eligibility/retirement before next issue suggests a main/ISR dispatch delay. If no cause evidence is present, leave unresolved. Causal tags may overlap and must not be summed as exclusive hardware bus occupancy.
6. A future diagnostic PI_STATUS_BUSY sampler could disambiguate another PI owner during non-ring-DMA gaps. Such samples would have finite resolution and perturbation, so do not claim continuous bus-state proof from this two-token log.

## Continuous-stream scheduling ladder

1. Already active: PI-completion ISR chains shared→routed expert→next load; early shared retirement and guarded polling release ring ownership. A new ISR path would duplicate this mechanism, not remove the 2→3 ~51-ms critical gap.
2. Implemented opt-in --g3-pi-route-wakeup: at exact trained route publication, call one synchronized chain_poll_guarded; zero new RDRAM scratch, no weight or numerical reordering. Extra CPU poll Tick cost is UNPRICED; host 128/128 exact. Physical benefit unknown until A/B.
3. Proposed, NOT implemented: --g3-pi-front-lookahead640k as a staging experiment. Stream an early 640-KiB shared prefix while an old slot is still live, then safely expose it with a scatter/gather mapping or a measured exact copy; route-dependent expert bytes follow the original trained decision. Current code requires a contiguous shared+expert slot, so enabling without buffer/cache lifetime proofs would corrupt weights. 655,360 B scratch nominally leaves 122,284 B under the measured active memory limit, but only 17,896 B under the strict bound before adding other code. Reject until host replay, memory guards and fully priced Tick model exist.
4. Block full fourth slot: one additional 1,378,688-B slot exceeds measured 777,644-B headroom by 601,044 B. The incomplete Tick model prices ring3 and ring4 identically at 774.559509 ms/token, modeled PI utilization 90.294%; 22,062 unpriced operations/token prevent certification. Do not imply a 4-slot build is safe.
5. Expert block reordering or static cart contiguous packing cannot fuse every selected expert with shared bytes without up to tenfold expert duplication or a new cartridge index. A route-aware image layout requires host byte-exact validation and manifest remapping first. Direct RSP SP-DMA cannot substitute for the current CPU PI-register writer; RSP may help compute and free ring lifetimes, but CPU ISR issue is already implemented.

Conditional sensitivity (not a physical forecast): if a safe future split-front/earlier-retire plan eliminates 55% of long-gap exposure without harming the 716.36-ms busy window, and adds 5 ms other unhidden work, projected wall is 751.938 ms/token, residual PI-off window 35.578 ms/token. Assumption-dependent scenarios and the source Tick prices are recorded in SCENARIOS.json. This does not prove 750ms feasible. Require controlled physical 128/128 and 255/255 guard passes before promoting any new mechanism.

**Single next step:** hardware seat runs the two-token cause probe plus same-session control/route-wakeup A/B, then fills the exclusive cause ledger from the new trace.
