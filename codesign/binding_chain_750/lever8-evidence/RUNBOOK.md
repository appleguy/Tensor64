# Tick lever8 v2: six lossless captures under strict RDRAM cap

This is the ACTIVE hardware-seat RUNBOOK. The previous v1 run below is kept
only as history and MUST NOT be repeated: physical B1 overflowed its journal
(lost_main=1714, lost_irq=33), although the 128/128 T75 CRCs and 255/255
guards passed. No console, SC64, WRX80 or model server was accessed by
this coding seat. Console work belongs exclusively to the authorized
hardware seat under the existing guarded sc64_session runner.

## Exact v2 capture choices

The 7,168-byte RDRAM journal is UNCHANGED (704 main + 192 IRQ, 8 B each).
Each build was made with --g3-tick-evidence and its own immutable
--g3-evidence-classes= mask. The allowed masks are:

  route: rom-route-v2 (ring owner, publish, eligibility, issue, completion)
  poll,isr: rom-cpu-poll-isr-v2
  submit,sync: rom-cpu-submit-sync-v2
  flush,softmax: rom-cpu-flush-softmax-v2
  reduce,wait: rom-cpu-reduce-wait-v2
  q6,cache: rom-cpu-q6-cache-v2

All images are in codesign/binding_chain_750/lever8-evidence/<name>/g5l2.
The old rom-on/g5l2 is v1: DO NOT RUN IT. Full new ROM SHA-256 values
are pinned in ROM_LOCK_V2.json. All ten CPU service aggregate counters still
span exactly 128 timed tokens (decoder positions 127..254). Detailed edge
journals span only positions 126/127. Route capture excludes hot CPU edge
pairs and redundant IRQ events 2, 65, 90. CPU captures exclude all route
edges except token boundaries. Poll/cache detailed pairs sample 1/128,
ISR 1/8, other selected CPU classes 1/16. All class counters retain
100% of invocations. USB dump occurs after timing.

## Hardware-seat operation (never execute from coding/Web seat)

Keep the verified trained SD bank unchanged. Every command below uses the
guarded run_sustained_physical.py runner, which owns sc64_session, rechecks
the bank SHA/extents, captures raw USB+SRAM and parks on teardown. Use
new output folders, never overwrite prior B1. In one mode, capture two
detailed token windows plus the full 128-token T75 pass. The RUN folder
uses the operator's date command, never a hardcoded timestamp.

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    L=codesign/binding_chain_750/lever8-evidence
    RUN="/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$RUN"
    for mode in route cpu-poll-isr cpu-submit-sync cpu-flush-softmax cpu-reduce-wait cpu-q6-cache; do
      shasum -a 256 "$L/rom-$mode-v2/g5l2/x5v6_g5l2.z64" >> "$RUN/ROM_SHA256.txt"
      python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
        --build "$L/rom-$mode-v2/g5l2" \
        --verify-rom "$P/sd_verify_build/sd_file_verify.z64" \
        --bank "$P/exp-e1/sol11_bank.bin" \
        --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
        --expected "$P/expected-t75.txt" --output "$RUN/$mode" \
        --verify-timeout 1200 --wait-timeout 3600 \
        --edge-timer off --edge-capture on || break
      python3 codesign/tick_e2e/ingest_tick_evidence.py \
        "$RUN/$mode/guest_usb.log" --physical-result "$RUN/$mode/result.json" \
        --expected-t75 "$P/expected-t75.txt" --out "$RUN/$mode/tick-ingested" || break
    done

HARD GATE FOR EVERY MODE: exact 128/128 real token IDs and full-logit CRCs,
255/255 memory guards, physical=true, no errors or mismatches, and actual
RDRAM high-water at most 7,597,480 bytes. USB has one T64TICK CONFIG with
schema=2, the selected detail_mode/detail_class_mask, ten SERVICE aggregate
rows, exactly one T64EDGE META, and lost_main=0 AND lost_irq=0.
The parser also rejects invalid event classes, missing CPU span ends,
ambiguous CP0 wraps, failed guards, and T75 mismatches. STOP immediately
if any condition fails. There is no acceptable partial pricing or
automatic retry on capture loss. Record every ROM hash and environment
for reproducible comparison.

The raw hardware runner's result.json remains immutable. Each validated
tick-ingested/result.json is a checked COPY with top-level
rdram_highwater_bytes, rdram_headroom_bytes, rdram_strict_limit_bytes,
and exact parity/losslessness provenance. This meets the RAM guard request
without modifying the shared physical capture or the canonical runner.

## Merge and timing discipline

Only when all six masked captures pass and have zero event loss:

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    RUN=/absolute/path/to/the/v2/capture/folder
    python3 -m codesign.tick_e2e.merge_tick_evidence \
      "$RUN"/{route,cpu-poll-isr,cpu-submit-sync,cpu-flush-softmax,cpu-reduce-wait,cpu-q6-cache}/tick-ingested/TICK_PRICE_INPUTS.json \
      --out "$RUN/MERGED_TICK_PRICE_INPUTS.json"
    python3 -m unittest -q codesign.tick_e2e.test_ingest_tick_evidence codesign.tick_e2e.test_merge_tick_evidence

The merger refuses missing or duplicate CPU masks, an absent route mode,
missing detailed CPU pairs, any loss or failed T75/guard/RAM check. Preserve
per-class source ROM/hash and actual wall time; do not average timing from
different instrumented ROMs into a fictional baseline or claim physical
RSP/SP-DMA occupancy.

For probe overhead on v2, do an additional matched A1 -> route B1 ->
route B2 -> A2 control quartet, using rom-off-wrapper/g5l2 for A and
rom-route-v2/g5l2 for B, identical bank, clocks, runner and environment.
No edge flags on A; --edge-timer off --edge-capture on on B. Run each in
its own fresh output folder under the existing guarded sc64_session.
Previous v1 ABBA was A1 783.785, B1 787.540, B2 787.527, A2 783.761:
A mean 783.773, B mean 787.5335, trace overhead +3.7605 ms/token
(+0.4798%). This historical overhead is NOT a v2 timing calibration.
Old B1 physical high-water 7,588,832 B left 8,648 B strict headroom.
The hardware seat must report new v2 overhead and high-water directly.

Tick remains Incomplete even with all six captures: CPU call brackets may
include IRQ preemption; SP_STATUS readings are points, not exclusive SP
DMA begin/end; CPU RSP queue waits do not prove exclusive RSP busy.
Keep RSP/SP-DMA/PI utilization and currently unpriced service prices null.
Guest-side RSP/physical SP DMA measurements are separate gates.
Completed: hardware seat's six v2 captures have 128/128 exact, 255/255
guards, lost_main=lost_irq=0, and 7,588,896-byte actual high-water.
Their merged CPU/route inputs are ingested by Tick conditionally;
the RSP command-stamp capture is also complete; the next operator step is the SP-DMA call-wall probe below.

## RSP-side DP-clock command stamp: completed hardware evidence and retained capture command

The six baseline lossless v2 CPU/route captures have now run, passing
128/128 full-logit CRCs, 255/255 guards, zero journal loss, and
7,588,896-byte high-water. Their merged CPU data is incorporated into
Tick through the optional tick.py --certify --cpu-evidence interface.
Do not repeat the six class captures without a new request.

The NEW default-off RSP command stamp is separate from the CPU event journal:
- rom-rsp-command-v1/g5l2/x5v6_g5l2.z64: actual RSP CP0 DP_CLOCK
  reads (mfc0 fp/k0,COP0_DP_CLOCK) bracket one KeyDot and one
  ValueDot command per sampled token. Entry is BEFORE the initial
  activation DMA; exit is AFTER the ordinary result DMA. A
  16-byte record in dead KW0 DMEM scratch holds magic, argument,
  clock begin/end. AFTER the bracket an extra DMAOut copies this
  record into a 64-byte-isolated RDRAM mailbox, which the CPU drains
  only after the token completes.
- rom-rsp-command-null-v1/g5l2/x5v6_g5l2.z64: same linked code size,
  telemetry output DMA and scratch, but zero-valued clock reads. This
  is a null-bracket/placement control, not a guarantee of no impact.
- rom-rsp-off-v1/g5l2/x5v6_g5l2.z64: the canonical default-off
  image, rebuilt byte-identically by wrapper and original builder
  at exactly the same path and source revision.

Full ROM hashes are in RSP_STAMP_LOCK.json. Linked RSP overlay IMEM
text is 2,544 bytes and DMEM data 3,376 bytes, both below the
4,096-byte hardware limits. The CPU captures sixteen sparse T75
positions (every eighth, 0..120), with one K and one V command each;
the other RSP commands are unchanged. Both active and null-clock
images passed host 128/128 T75 exactness; the physical 32-sample RSP command capture is completed and verified at the private run path below. Exclusive RSP/SP-DMA remains missing.

HISTORICAL CAPTURE COMMAND (already completed by hardware seat): the existing guarded run_sustained_physical.py
which owns sc64_session, validates physical bank SHA/extents, and parks
on teardown. The capture session requires --hold-timeout 3600, not
merely --wait-timeout 3600. Keep all output directories fresh.
Never access SC64 or flash from the coding seat.

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    L=codesign/binding_chain_750/lever8-evidence
    RUN="/Volumes/NVM/Tensor64-Private/working/b-7bk-rspcmd-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$RUN"
    for mode in rsp-off-v1 rsp-command-null-v1 rsp-command-v1; do
      shasum -a 256 "$L/rom-$mode/g5l2/x5v6_g5l2.z64" >> "$RUN/ROM_SHA256.txt"
      python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
        --build "$L/rom-$mode/g5l2" \
        --verify-rom "$P/sd_verify_build/sd_file_verify.z64" \
        --bank "$P/exp-e1/sol11_bank.bin" \
        --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
        --expected "$P/expected-t75.txt" --output "$RUN/$mode" \
        --verify-timeout 1200 --wait-timeout 3600 --hold-timeout 3600 || break
    done

Every arm requires 128/128 real T75 token IDs/full-logit CRCs,
255/255 heap+stack guards, no SP/PI errors or DMA reset,
and actual RDRAM high-water at most 7,597,480 bytes.
The active RSP stamp requires exactly 32 K/V SAMPLE records plus
one META with schema=1, ring_depth=1, samples=16,
commands_per_sample=2, lost=0. Stop on missing, duplicated, or
ambiguous modular-clock stamps. Record the physical DPC_CLOCK
frequency with an independently checked clock bridge rather
than assuming 62.5 MHz.

    PHYSICALLY_MEASURED_DP_HZ=<verified_device_rate>
    python3 -m codesign.tick_e2e.ingest_rsp_command_stamp \
      "$RUN/rsp-command-v1/guest_usb.log" \
      --physical-result "$RUN/rsp-command-v1/result.json" \
      --expected-t75 "$P/expected-t75.txt" \
      --dp-clock-hz "$PHYSICALLY_MEASURED_DP_HZ" \
      --out "$RUN/RSP_COMMAND_CANDIDATES.json"

Compare off/null/clock-arm timing and ROM ELF identity, but do NOT
call an inclusive command window exclusive RSP execution or SP DMA.
The next physical layer needs SP-DMA issue, last-BUSY and first-IDLE
bounds and independent queue/IRQ arbitration before Tick can certify.

---

## RSP SP-DMA input/output call-wall probe: next protected hardware capture

The preceding RSP command-stamp physical run completed in the hardware
seat at /Volumes/NVM/Tensor64-Private/working/b-7bk-rspcmd-20261112-194235.
Control=783.783542, null=785.420429, stamp=785.416811 ms/token.
All arms: 128/128 full-logit CRC, guards 255, zero SP/PI errors;
RDRAM peaks 7,579,584 / 7,580,800 / 7,580,800 B.
Stamp-minus-null is -0.003618 ms/token, noise-sized. The 32
lossless RSP command samples at verified 62,500,000-Hz DP clock
give K=0.080011 and V=0.086233 ms INCLUSIVE per command.
These command durations are ingested into Tick's conditional
--rsp-command-evidence envelope, replacing older nested candidate
timings rather than adding a duplicate full-command service charge.
Exclusive RSP/SP-DMA remains unpriced.

Next default-off probe (new opt-in flags in build_optin.py), with only
one 16-byte record in dead KW0 DMEM and existing 128-B CPU mailboxes:

- rom-rsp-dma-input-v1: clock begin/end around the unchanged
  synchronous first DMAIn RSP library call only. KeyDot K loads
  128 B; ValueDot V loads 256 B. All async KV bank DMAs remain out of
  scope. rom-rsp-dma-input-null-v1 is its same-shape null-clock arm.
- rom-rsp-dma-output-v1: bracket only the normal last DMAOut call
  (KeyDot K outputs 512 B, ValueDot V outputs 256 B), before the
  existing 16-byte telemetry DMAOut. rom-rsp-dma-output-null-v1
  is its same-shape null-clock arm.
- rom-rsp-dma-off-v1: canonical no-probe control. The builder wrapper
  ROM is byte-identical to the direct builder at the same root/revision.
  The four active/null variants and ROM hashes/IMEM/DMEM sizes
  are pinned in RSP_DMA_BOUND_LOCK.json.

These are CALL-WALL bounds, not hardware SP-DMA_BUSY/BUSY-fall edges.
No physically exclusive SP-DMA price may enter the certificate on the
basis of these probes alone. The source stays default-off, assembly
patching is anchored/fail-closed, and all host 128-token T75 outputs
are byte-identical. The RSP overlay is at most 2,568 B text IMEM /
3,376 B DMEM, under both 4,096-B limits.

Authorized hardware seat ONLY, guarded sc64_session:
use fresh directories, physically verify the trained bank SHA and ROM
against the pinned manifest. IMPORTANT: --hold-timeout 3600 is
required, in addition to --wait-timeout 3600. Park on teardown and
stop on errors. Do not access console/SC64 from the Web/coding seat.

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    L=codesign/binding_chain_750/lever8-evidence
    RUN="/Volumes/NVM/Tensor64-Private/working/b-7bk-rspdma-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$RUN"
    for arm in rsp-dma-off-v1 rsp-dma-input-null-v1 rsp-dma-input-v1 rsp-dma-output-null-v1 rsp-dma-output-v1; do
      shasum -a 256 "$L/rom-$arm/g5l2/x5v6_g5l2.z64" >> "$RUN/ROM_SHA256.txt"
      python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
        --build "$L/rom-$arm/g5l2" \
        --verify-rom "$P/sd_verify_build/sd_file_verify.z64" \
        --bank "$P/exp-e1/sol11_bank.bin" \
        --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
        --expected "$P/expected-t75.txt" --output "$RUN/$arm" \
        --verify-timeout 1200 --wait-timeout 3600 --hold-timeout 3600 || break
    done

For each active arm require 32 T64RSPDMA SAMPLE records (16 K,16 V),
one META schema=1, phase=input or output, scope=call_wall_upper_bound,
ring_depth=1, lost=0, and a validated hardware receipt.
Every arm must pass exact 128/128 T75, guard 255/255 heap+stack,
zero SP/PI errors and physical RDRAM high-water <=7,597,480 B.
Use physical DP clock=62,500,000 only if the physical clock bridge
is independently reconfirmed; reject ambiguous 24-bit wraps.
The following CLI fails closed and NEVER labels the call as exclusive bus
service:

    for phase in input output; do
      python3 -m codesign.tick_e2e.ingest_rsp_dma_bound \
        "$RUN/rsp-dma-$phase-v1/guest_usb.log" \
        --physical-result "$RUN/rsp-dma-$phase-v1/result.json" \
        --expected-t75 "$P/expected-t75.txt" \
        --dp-clock-hz 62500000 --phase "$phase" \
        --out "$RUN/RSP_DMA_$phase-CALL_BOUNDS.json" || break
    done

Compare active versus null-clock for the same phase. Record run-level
overhead and distributions by K/V and geometry. Before exclusive SP-DMA
and RSP decomposition, the next rung must bracket real DMA issue,
last-observed-BUSY and first-IDLE with no new polling path, and
calibrate queue/PI overlap. Keep outstanding Tick certificate false.

---

---

# Historical v1 procedure below: RETIRED (overflowed physical B1)

# Tick lever8: protected hardware evidence capture

**Operator: authorized Tensor64 hardware seat only.** No SC64, console, WRX80,
flash or model server was used in this coding lane. This is a future procedure,
not a completed hardware capture. Tick remains **Incomplete** until independent
exclusive RSP and SP-DMA service clocks can be measured and priced.

## Image and data gates

- Trace ROM: codesign/binding_chain_750/lever8-evidence/rom-on/g5l2/x5v6_g5l2.z64
- Control: codesign/binding_chain_750/lever8-evidence/rom-off-wrapper/g5l2/x5v6_g5l2.z64
- Export: /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1
- Verified bank SHA-256: ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc
- CPU expected 128 tokens: /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt, SHA-256 b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd

Pin fresh full SHA-256 for ROMs and bank before the first run. The off-wrapper
and direct canonical ROMs were byte-identical **at the same output root**.
This trace uses 4-KiB text padding; a prior 8-KiB layout was rejected by the
I-cache alias gate. The B trace is diagnostic, never a production candidate.

The opt-in uses a bounded journal of 704 main + 192 IRQ events, 8 bytes each
(7,168-byte event storage). It emits sparse paired CPU spans, SP status point
samples, route publish/eligibility, and PI register issue/programmed stamps.
It retains detailed positions 126 (last prefill) and 127 (first timed), then
aggregates ten CPU service classes over **all 128 timed positions 127..254**.
There is no continuous RSP start/end or SP-DMA begin/end in this ROM.

## Hardware seat: two token windows + full 128-token run

Use only the verified, guarded physical runner. It takes its own sc64_session
lease, re-verifies the bank SHA/extents, uploads the ROM only while authorized,
captures USB and SRAM separately and parks on teardown. Never run this from
the coding/Web seat. The edge-control flags cause the runner to provision its
own big-endian G3ED SRAM magic/complement record, not a manually constructed
stale save. The timer remains off; timestamps use CPU CP0.

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    RUN="/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-capture-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$RUN"
    shasum -a 256 codesign/binding_chain_750/lever8-evidence/rom-{off-wrapper,on}/g5l2/x5v6_g5l2.z64 > "$RUN/ROM_SHA256.txt"

    # Authorized HARDWARE seat only. B1 is the initial two-window/128-token probe.
    python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
      --build codesign/binding_chain_750/lever8-evidence/rom-on/g5l2 \
      --verify-rom "$P/sd_verify_build/sd_file_verify.z64" \
      --bank "$P/exp-e1/sol11_bank.bin" \
      --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
      --expected "$P/expected-t75.txt" --output "$RUN/B1" \
      --verify-timeout 1200 --wait-timeout 3600 \
      --edge-timer off --edge-capture on

Gate: B1/result.json reports physical=true, synthetic_untrained=false,
passed=true, 128/128 IDs and logit CRCs, no errors/mismatches, all 255 memory
guards (heap=ok, stack=ok), a single decoder completion, and actual high-water
at most 7,597,480 bytes. B1/guest_usb.log contains exactly one T64TICK CONFIG,
all ten T64TICK SERVICE rows, and exactly one T64EDGE META with timer=0,
lost_main=0 and lost_irq=0. CPU span events are 96..115, SP status point
samples 118/119, route publication 91, eligibility 72/73, PI issues 1/66
and register-programmed marks 92/93; missing classes remain unpriced.
Failure of **any** gate means preserve evidence, park and stop.

For overhead/drift calibration perform a matched **A1 -> B1 -> B2 -> A2**
interleaving, beginning A1 before B1 if a session has not started. A is the
control build rom-off-wrapper/g5l2 with the same verified bank, oracle,
capture settings, CPU clock and runner, but **without** --edge-timer or
--edge-capture. Run B2 and A2 in fresh output folders with all other flags
unchanged. Every arm must pass 128/128 and guards 255/255. Record A1/A2 and
B1/B2 wall ms/token, deltas and drift; B-minus-A is a trace overhead bound
mixed with code-layout effects, not a model optimization. Do not price or
certify from a single one-way B/A comparison.

## Ingest without accessing hardware

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    RUN=/absolute/path/to/b-7bk-lever8-capture-date
    python3 codesign/tick_e2e/ingest_tick_evidence.py \
      "$RUN/B1/guest_usb.log" --physical-result "$RUN/B1/result.json" \
      --expected-t75 "$P/expected-t75.txt" --out "$RUN/B1/tick-ingested"
    python3 -m unittest -v codesign.tick_e2e.test_ingest_tick_evidence

This writes TICK_PRICE_INPUTS.json and TICK_CAPTURE_INTERVALS.csv and
fails closed on missing classes, dropped events, wrap ambiguity, unmatched
sample pairs, T75 mismatches and invalid guard evidence. It prices only
**software-observed** CPU brackets and route-to-PI eligibility/issue deltas.
An interrupt can preempt a main-thread bracket; inclusive RSP sync waits are
not RSP service, PI register writes are not bus edges, and SP status snapshots
are not SP-DMA begin/end. Hence RSP/SP-DMA/PI exclusive utilization fields
remain null and certificate_valid=false. Never fill unknowns with zero or
force-fit the +2.670952-ms VSum sign miss. Existing sparse DP clock work has
its own hardware gates in codesign/tick_e2e/probe_attn_chunk/RUNBOOK.md;
its measurements are **not** combined by this ROM.

**Single next step:** hardware seat captures the bounded trace and an
interleaved control, then passes ingested timing candidates and the remaining
device-exclusive price obligations to tensor64-lead.
