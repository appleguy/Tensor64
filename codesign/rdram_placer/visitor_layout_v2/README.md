# Visitor production RDRAM ledger + solver, version 2

Scope: both existing physical visitor ROMs, their real ELF link maps and two
successful MEASURED-PHYS prompt=Hello runs. No SC64 access in this lane.

## Checked results

| Counter | Linked/RDRAM baseline | SC64 tokenizer solved |
|--|--:|--:|
| ROM SHA-256 | dd64ccd544dd7a9d1c5c98e765a6d20831b14601f73fcafbdb716361e4992842 | 57e20485ec7eb92518f84397af4535d164d390f2f5709282cd5e85d89dbaeec4 |
| ELF SHA-256 | 9ba8be337d74c7882917b155ae261de565f5f30e51cc0fbcd352922b238cfa64 | d41877f06d40dee7f05c8fa714b5557e1b41644969a0895888100c6c989bce3e |
| RDRAM high-water bytes | 7,830,992 | 7,540,144 |
| Utilization / 8 MiB | 93.3527% | 89.8855% |
| Headroom vs strict 7,597,480 B policy | -233,512 | +57,336 |
| Demo-inclusive elapsed ms/token | 851.684888 | 852.200819 |
| Token identities | 64 exact | same 64 exact |
| Linked prefix end | 0x80197588 | 0x80150558 |
| Tokenizer | 295,317 B in 4 linked tables | 756,776 B SC64 at ROM offset 5,343,264 |

Physically observed improvement: 290,848 B (3.4672% of 8 MiB) high-water
saved, with 290,864 B smaller static linked prefix. The 16 B difference is
outside the static image. Ledgers have 990 and 999 interval rows, cover
all 8,388,608 B, have UNACCOUNTED=0 and fail-closed criterion evidence.
Classification MOVE:review is explicitly NOT a verified reclamation.

Independent older diagnostic ROM wrote 14,704 B of painted stack post-startup.
It is MEASURED-PHYS but a lower bound, different ELF, and no rehashable
diagnostic ELF is available; stack_measurement marks both limitations. The
actual 64 KiB stack reserve is retained.

## Solver and calibration

HiGHS independently chooses SC64 tokenizer as the lowest sampled PI overhead
under the strict high-water policy. It then reproduces the two matched ELF
static prefixes, 64 KiB top-of-RDRAM stack, and solved ROM tokenizer cart
address. Pinned region geometry is checked for alignment, static lifetime,
same-tier overlap, cartridge USB/save exclusions, and validated against
the deployment_layout_v2 region sub-schema. The generated link assertions
for each arm were injected into native GNU ld and reproduced their original
ELF and patched ROM hashes BYTE FOR BYTE.

Trace source: /Volumes/NVM/Tensor64-Private/working/t64_tok_sc64_trace_console_v2/result.json
PI tokenizer decode MEASURED-PHYS: 64 pieces, 128 PI reads, 984 bytes,
135,737 PI-only ticks at 46.875 MHz. SIM trace-shape replay estimate is
0.045245667 ms/token. The calibrated bulk PI model in
docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md is valid
for >=512-byte isolated transfers; its 0.003263006 ms/token estimate for
these much shorter reads undershoots physical trace by 13.87x and is
INVALID for tokenizer lookups. What-if streaming 290,848 bytes every token
in five <=64 KiB chunks predicts 14.945781 ms/token bulk PI service.
No such resident-weight optimization is implemented or measured.

The libdragon heap envelope is a verified aggregate only; there are no
allocation addresses, fragmentation trace, ring lease lifetimes, or
per-buffer minimal-size evidence. No speculative weight allocation is
deployed. This is NOT full deployment_layout_v2 runtime certification.

## Exact focused verification (Mac Pro; no console)

From /Volumes/NVM/AI_Coding_Projects/Tensor64:

    UV_CACHE_DIR=/Volumes/NVM/AI_Agent_Runtime/tmp/rdram-placer-uv-cache uv run --no-project --python /opt/homebrew/bin/python3.12 --with pytest --with highspy --with jsonschema python3 -m pytest codesign/rdram_placer benchmarks/n64/g3_champ16k_runtime_v1/test_rdram_ledger.py benchmarks/n64/g3_champ16k_runtime_v1/test_visitor_cart_layout.py -q

Expected: 43 passed, 26 subtests passed.

    python3 codesign/rdram_placer/check_ledger.py codesign/rdram_placer/visitor_layout_v2/baseline_ledger_v2.json
    python3 codesign/rdram_placer/check_ledger.py codesign/rdram_placer/visitor_layout_v2/solved_ledger_v2.json

Expected: PASS_LEDGER_V2_LIMITED (no hidden heap-placement certification).

    bash codesign/rdram_placer/visitor_layout_v2/relink.sh baseline /Volumes/NVM/Tensor64-Private/working/t64_tok_sc64_visitor_baseline_v2 /Volumes/NVM/AI_Agent_Runtime/tmp/t64-rdram-replay-baseline-NEW
    bash codesign/rdram_placer/visitor_layout_v2/relink.sh solved /Volumes/NVM/Tensor64-Private/working/t64_tok_sc64_visitor_cart_v4 /Volumes/NVM/AI_Agent_Runtime/tmp/t64-rdram-replay-solved-NEW

The guarded relinks require NEW scratch destinations and fail if the
generated GNU ld assertions, ELF SHA, ROM SHA or linked prefix drift.
Both passed on this turn, hashes above unchanged. No SD, USB, SC64 or
console operation is performed.

## Ares and remaining console gate

Ares was launched on the cart ROM for 18 seconds using
benchmarks/n64/tools/run_ares_mac.sh. It timed out without visitor token
telemetry. Thus Ares *sampler parity* is NOT verified. The two independently
measured console runs yield identical 64/64 token IDs and generated ROMs
exactly match those binary identities, which is stronger than an unobserved
emulator claim but does not satisfy the requested Ares-specific receipt.

Console request: use the existing run_visitor_physical.py verifier and known
bank SHA eec4461d0aec979620e6cfa4a7cf65fbfc768ba791dbf90b6495dd967ae44f5e
for the two existing physical builds above with --prompt Hello, same
verified --base, --verify-rom, --bank and --bank-sha256 as prior. Record
VISITOR,TOKEN 64 IDs, VISITOR,DONE wall_ticks, ticks_per_sec,
rdram_highwater and the stack paint sample. Previous receipts:
  /Volumes/NVM/Tensor64-Private/working/t64_tok_sc64_baseline_console_v4/
  /Volumes/NVM/Tensor64-Private/working/t64_tok_sc64_cart_console_v3/
Do not overwrite prior captures. Follow-on is to instrument the live
allocator's arena addresses and ring lease/last-consumer phases so a
complete source-bound layout_v2 can be checked.
