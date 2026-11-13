Incomplete: Device-exclusive RSP/SP-DMA start/end clocks are still unavailable; Tick certification remains blocked.
Changed: Opt-in console CPU/PI stamps, 704+192-event journal, Tick ingestion, capture RUNBOOK, and fail-closed VSum correction (ffb8a8cc).
Verified: ROM-on build; off-wrapper ROM byte-identical to canonical at the same path; host T75 128/128 exact; 16 tests pass.
Measured: 7,168-B journal; +9,264-B linked footprint; projected 3,896-B strict headroom; prior physical 783.779 ms/token and 91.399% PI window; new probe overhead/utilization unmeasured.
Next: Authorized hardware seat captures sc64_session A1-B1-B2-A2 with two-token detail and 128-token T75, then obtains exclusive RSP/SP-DMA prices.

## Delivery and source scope

Source commit ffb8a8cc contains only the new lever8-evidence lane and
codesign/tick_e2e ingestion/model-correction paths. No lever3, lever6, lever7,
production builder, SC64 console or WRX80 files were changed.

- build_optin.py adds opt-in --g3-tick-evidence; without that flag it
  runs the canonical builder directly. It intercepts only immutable source
  templates in-memory, validates anchors, and requires an output directory
  inside this lane. Generated main.c is patched **after** G3 stage code
  generation to start timing at the precise first sustained T75 token.
- stage_evidence.py and tick_evidence.h add default-off CPU service
  brackets for 10 classes: ring poll, PI interrupt dispatch, RSP enqueue,
  syncpoint issue, flush, ordered softmax/quant, ordered value reduce,
  inclusive RSP sync wait, expert q6-to-float, and CPU cache operations.
  Sampled start/end pairs are event IDs 96..115. SP_STATUS/SP_DMA_BUSY/FULL
  are **sampled** under codes 118/119, not physical DMA edges. Route
  publication, eligibility, register-programming and PI issue/retirement
  use explicit 90..93 plus existing ring evidence.
- CPU aggregate counters cover exactly 128 timed positions 127..254.
  Detail-only two-token windows are positions 126..127, retained until
  a post-run USB dump. Main and IRQ buffers are statically bounded at
  704+192 events (7,168 bytes). Poll/IRQ event pairs are sampled 1:4,
  other CPU spans 1:16; every invocation contributes to aggregate ticks.
- codesign/tick_e2e/ingest_tick_evidence.py emits
  TICK_PRICE_INPUTS.json and TICK_CAPTURE_INTERVALS.csv. It checks ten
  classes, lost-event counts, monotonic modular CP0 clocks, paired events,
  hardware runner result.json 128/128 IDs and CRCs, 255 guards and strict
  7,597,480-byte RDRAM cap. It never assigns exclusive RSP/SP-DMA/PI
  utilization from inclusive CPU brackets or register snapshots.
- codesign/tick_e2e/vsum_counterfactual.py plus
  VSUM_MODEL_CORRECTION.json preserve the frozen preregistration, mark
  unpriced RSP/SP-DMA/PI overlap as UNKNOWN rather than zero, and require
  an independent device-service delta before issuing another signed price.
  VSum merges 320 ValueDot commands/token to 160 but retains 2,560
  compute body chunks and changes output DMA geometry, RSP scratch and
  queue scheduling. The code makes a timing/model mismatch plausible, but
  does not establish a unique physical cause without more evidence.

## Reproducible verification (Mac Pro only; no console)

Run these from /Volumes/NVM/AI_Coding_Projects/Tensor64:

    python3 -m unittest -v codesign.tick_e2e.test_ingest_tick_evidence codesign.tick_e2e.probe_attn_chunk.test_probe
    python3 codesign/tick_e2e/vsum_counterfactual.py
    python3 -m py_compile codesign/binding_chain_750/lever8-evidence/build_optin.py codesign/binding_chain_750/lever8-evidence/stage_evidence.py codesign/tick_e2e/ingest_tick_evidence.py

    L=codesign/binding_chain_750/lever8-evidence
    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    cmp "$L/rom-off-wrapper-original/g5l2/x5v6_g5l2.z64" "$L/rom-off-wrapper/g5l2/x5v6_g5l2.z64"
    cmp "$L/host-on-t75.txt" "$P/expected-t75.txt"
    shasum -a 256 "$L/rom-on/g5l2/x5v6_g5l2.z64" "$L/rom-off-wrapper/g5l2/x5v6_g5l2.z64" "$L/host-on-t75.txt"

Build reproducer, with a **fresh absolute** output root and current source:

    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    L="$PWD/codesign/binding_chain_750/lever8-evidence"
    python3 "$L/build_optin.py" --g3-tick-evidence \
      --trained-export "$P/exp-e1" --trained-checkpoint "$P/final-e1.pt" \
      --g3-architecture "$P/architecture.json" --ctx 256 \
      --g3-sustained --g3-physical --g3-t75 \
      --g3-sd-extents "$P/bank_extents.json" --prompts "$P/chat_prompt.json" \
      --allow-dirty --text-pad 4096 --moe-gap 4:1786048 \
      --output-root "$L/rom-on-reverify-$(date +%Y%m%d%H%M%S)"

Host T75 replay against the committed diagnostic ROM, with no console:

    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    L="$PWD/codesign/binding_chain_750/lever8-evidence"
    cd "$L/rom-on/g5l2"
    T64_G3_ASSETS="$PWD/build/obj/fsroot" \
      ./build/host_engram_replay_f704_g5r2 \
      oracle/weights_full.bin oracle/prompts.bin engram_kv_fused.bin \
      engram_norms.bin "$P/exp-e1/sol11_bank.bin" oracle/moe_experts.bin \
      > "$L/host-on-t75.txt"
    cmp "$L/host-on-t75.txt" "$P/expected-t75.txt"

Detailed hardware commands and physical capture gates are in
codesign/binding_chain_750/lever8-evidence/RUNBOOK.md; do not run them in
this coding lane.

## Reproducible numbers and limitations

The final **on ROM** SHA-256 is
df131dbdc214822be0e5037cfc352c0fb0d27c79ddc350ba6cb315f0a8055abf.
The **off ROM** SHA-256 is
afb941eb3106fb4acc67116f3fddd0e65b2c5b0a42378f8207df27f352ad8f8b.
Default-off wrapper versus canonical builder at the **same output-root**
passed a byte-for-byte cmp. The final on-image host replay produced 128/128
tokens identical to the SFT-A CPU oracle, SHA-256
b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd.
Six new focused tests plus ten existing sparse-attention-probe tests passed.

Linked sections of the G3 ELF, on minus off: .text +864 bytes, .data
+24 bytes, .bss +8,376 bytes, total +9,264 bytes. Of that, the journal is
704*8+192*8=7,168 bytes. Compared with a **different prior physical ROM**
high-water 7,584,320 bytes, a simple linked-footprint projection gives
7,593,584 bytes under the 7,597,480-byte strict ceiling, leaving 3,896
bytes. This is not a physical proof: relocations, stack, allocator peaks
and trace layout still require the guarded console high-water measurement.
An earlier 8-KiB text-pad variant was rejected by the I-cache alias check;
the final 4-KiB layout passes the checker and links.

Prior uninstrumented G3 console baseline (supplied by tensor64-lead) was
783.779 ms/token. Independently, lever6 measured a CPU-observed PI-active
window of 716.36 ms/token, 91.399% of its 783.774520-ms/token control;
the stream non-transfer intervals were primarily ring-ownership gated
(68.2 of 76.5 ms). These are **prior** measurements, not new probe
utilizations or proof of bus-exclusive PI activity. The current Tick
conditional graph estimated 801.698 ms against 783.779 ms console
(+17.919 ms), but its 2,472 unpriced service events and nine omissions
prevent certification. Physical VSum was +1.881 ms slower while Tick's
preregistered conditional model predicted -0.789952 ms (sign miss
+2.670952 ms). The revised model leaves the missing exclusive RSP/SP DMA
resource and PI overlap deltas unpriced rather than fitting a residual.

**No new physical milliseconds or RSP/SP-DMA utilization were measured.**
The instrumentation adds CPU CP0 reads, sampled register reads and bounded
journal writes; its runtime perturbation is intentionally uncalibrated until
the hardware seat's matched A1-B1-B2-A2 physical comparison. A physical
RSP command start/end and exclusive SP DMA in/out probe remains to be
implemented or supplied by independently gated device instrumentation.
Tick cannot certify on CPU wait or SP register snapshots alone.

**Single next step:** authorized hardware seat runs the protected two-window
trace with full 128-token guarded T75 and interleaved same-bank off controls,
then attaches exclusive RSP/SP DMA timings to the ingested candidates for
the next Tick certification attempt.
