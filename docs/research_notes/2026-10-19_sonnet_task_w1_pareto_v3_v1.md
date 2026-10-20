# Sonnet task: W1 capacity screen v3 on SIM v2.3 - measured co-design schedules as candidates (2026-10-19 23:5x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Host-only: no console, cart, USB, serial or SD access; do not run
`scripts/run_*` or `scripts/sc64_*` (a console session is running now; never touch it). File scope:
`codesign/tools/capacity_candidates_v1.py`, `codesign/tools/test_capacity_candidates_v1.py`. Outputs go to
`codesign/results/capacity-candidates-v3/` (symlink into the private tree; write there, never `git add` it). Do NOT write or
rewrite `docs/research_notes/2026-10-19_capacity_candidates_pareto_v{1,2}.md` or `codesign/results/capacity-candidates-v{1,2}/`.
Shared checkout: commit only your files with `git commit -m ... -- <paths>`; other files in the tree are dirty and not yours.

## Why
SIM v2.3 (`494c7c1`) is now the default. Held-out console results tonight (MEASURED-PHYS, ledger `8f2b14a`):
X5 v3 streamed core (`heldout_x5_pingpong_v3`, 3 groups x 2 layers x 2 loops, 1,131,008 B layers): `group_depth1` + hit-op
maintenance 869.7 ms (SIM 884.9), `group_depth1` + `cpu_read_ranges` 797.3 (SIM 806.4), **`ring` with 1 spare slot +
`cpu_read_ranges` 492.3 (SIM 542.0)**. So the ring + cheap-cache schedule is the measured co-design for family D, but the W1 sweep
only generates family D with the default `group_depth1` + `hitops_x5path`; a trial run puts every family D row at 891+ ms.
MoE: the `cpu_read_ranges` (no per-fetch cache op) expert path is being validated on the console now (`t2_moe8_cr`); include the
variants, the report decides admission.

## Do
1. `generate_candidates()`:
   - Family D: for every existing family D candidate (base and `_stream_per_pass_f*`), also emit a copy with id suffix `_ring_cr`
     and extensions `core_stream_policy="ring"`, `core_spare_slots=1`, `cache_maintenance="cpu_read_ranges"`,
     `cpu_read_range_bytes=8192`; everything else identical. Keep the originals unchanged.
   - Family C: for every family C candidate with `moe_source_semantics == "prev_token"`, also emit a copy with suffix `_cr` and
     `cache_maintenance="cpu_read_ranges"`, `cpu_read_range_bytes=0` (the CPU never reads expert slots; see
     `docs/research_notes/2026-10-19_heldout_moe_v3_build_receipt_v1.md` "CPU-read audit").
2. RDRAM accounting for streamed cores (`evaluate_candidate`, the `if not cfg.get("core_resident", True):` block near line 1310):
   today it counts `buffers` (2 if they fit, else 1) whole groups. For `core_stream_policy == "ring"` the ROM allocates
   `layers_per_group + core_spare_slots` per-layer slots (`heldout_x5_pingpong_v3` build receipt: 3 slots of 1,131,008 B for 2
   layers/group + 1 spare). Count exactly that: `weight_bytes_rdram = (layers_per_group + spare) * layer_bytes + head_bytes`, with
   `layer_bytes = core_bank_bytes / layers_per_group` (use the same per-layer bytes the v2.3 core schedule uses), and set
   `stream_buffer_bank_count` / `stream_double_buffer_fits` consistently (document the meaning for ring in the memory dict).
   `group_depth1` and legacy rows must produce byte-identical results to now.
3. Report: generalize `_write_report_v2` (title + preface parameters, or a thin `_write_report_v3` wrapper) so the v3 report title
   is "Capacity candidates Pareto v3 (W1 capacity screen v3, SIM v2.3)", its change-log section describes v2.1 -> v3 (SIM v2.3 terms:
   discrete-event core schedule, cache-maintenance terms, slot-resident MoE counts + fence model; the new `_ring_cr` / `_cr` variants;
   ring RDRAM accounting) instead of the v1 -> v2.1 MoE table, and the family-winner tables are produced per family for BOTH the
   default rows and the new variants (so `D` and `D ring_cr`, `C` and `C cr` appear as separate lines). Keep every other table.
   Add a per-family delta table: v2.1 (`codesign/results/capacity-candidates-v2/predictions.json`) vs v3 ms/token, min / median /
   max over shared ids per family.
4. Run: `python3 codesign/tools/capacity_candidates_v1.py --out-dir codesign/results/capacity-candidates-v3 --report
   <scratch path>/pareto_v3_generated.md` (scratch under `/Volumes/NVM/AI Agent Runtime/tmp/sonnet-w1v3/`, not /tmp). Do not
   commit the generated report; I write the committed note around it.
5. Tests (`codesign/tools/test_capacity_candidates_v1.py`): (a) ring RDRAM for the X5 v3 geometry equals 3 x 1,131,008 B + head
   bytes + the same non-weight terms as the depth-1 row; (b) `_ring_cr` and `_cr` variants exist with the right extensions;
   (c) depth-1 / legacy rows unchanged vs the pre-change code (pin two ids' ms and RDRAM). Run the whole test file + 
   `codesign/tools/test_fit_sim_v23_terms.py`; all must pass.

## Report back (one message)
Commit sha, test counts, the path of the generated report, and a 10-line summary: the INT4 Pareto ids at 667 and 1000 ms, and
the family winners (id, ms/token [80%], RDRAM B, unique params) for D, D ring_cr, C, C cr. Flag anything in the code you think is
wrong rather than silently changing it.
