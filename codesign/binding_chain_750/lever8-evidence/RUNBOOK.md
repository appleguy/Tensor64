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
