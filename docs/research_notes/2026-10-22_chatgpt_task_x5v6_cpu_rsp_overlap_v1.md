# x5v6 CPU/RSP overlap at fast PI: port W7 head + FFN-chunk pipelining into the CDB3 streaming decoder
class: repo-work
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
decision: Whether CPU/RSP overlap makes the fast-PI CDB3 token PI-bound again (SIM: p5 822 ms = CPU 358 + RSP 472 run serially, PI busy 713), which decides whether 6 groups or FFN 1600-1792 fit 1.0 tok/s, and whether the A2 MoE router can hide in RSP waits at fast PI; t64-codesign reviews, merges and runs the console checks.

## Why
At PI DOM1 (5,4,15,0) the cart streams x1.314 faster (MEASURED-PHYS, `docs/research_notes/2026-10-22_pi_timing_sweep_physical_results_v1.md`).
The event simulator predicted the fast-PI CDB3 ROM before it ran: p5 822.5 vs MEASURED-PHYS 821.9 ms/token, real Engram hold 836.2 vs
835.4 (n=1, strict PASS). The token is now compute-bound: the CPU waits on the RSP for ~471 ms of every token and the RSP waits on
the CPU for ~358 (SIM split, frozen `codesign/event_sim_freezes/a2_pifast_v1/README.md` on main). W7 measured on an older resident
decoder: head pipelining -5.9, FFN chunking -32.1, both -38.6 ms/token, savings additive, all strict PASS (MEASURED-PHYS,
`docs/research_notes/2026-10-20_w7_overlap_results_v1.md`, code `benchmarks/n64/w7_overlap_v1/`, host check `host_pipe_check.c`).
For the A2 MoE ROM the SIM also says (pre-data, console run in progress) that at fast PI the deferred FP32 router finds no PI fence
waits to hide in and costs +55.6 ms/token (P3p fast 911.1 vs 855.5 without the router).

## Where to work
Your leased worktree `/Volumes/NVM/AI_Agent_Runtime/worktrees/Tensor64-codesign-overlap-20261022`, branch `agent/codesign-overlap`
(base = main 3e1ce996, which has `--pi-fast`). Commit there with `git commit -- <paths>`; never `git add -A`, never push.

## Increments (one per turn; after each answer with STATUS: CONTINUE and stop; I review and send the next turn)
1. NOW, dense overlap. In `benchmarks/n64/heldout_x5_v6/`, behind one build flag `X5V6_OVERLAP` (default 0, so existing ROMs and
   their frozen predictions are byte-identical; prove it by building one flag-off ROM and comparing `.text` with main's), implement
   the engine hooks W7 used (`ffn_gate_up`, head pipelining) for the streamed layers: FFN gate/up in tile-aligned row chunks (every
   chunk a multiple of 64 rows: F1344 = 3 x 448 or 7 x 192; say which and why), CPU SwiGLU + quantize of chunk k while the RSP
   computes chunk k+1; attention K/V and head work overlapped as P1. Keep the 3-slot ring, PI ISR chain, SD hold policy, Engram and
   router code paths unchanged; the overlap must not issue a second weight DMA. Builder flag in `scripts/build_heldout_x5_v6.py`
   (`--overlap`), compatible with `--pi-fast`, `--engram`, `--text-pad`; the I-cache alias guard must pass (an alias cost +6 ms
   before, ledger P3 entry). Host oracle: guest output bit-exact to the host replay for every timed token (the existing strict
   verifier); extend the host pipe check so the chunked schedule is proven identical to the unchunked one on the host.
   Builds (do not run the console): g5l2 real Engram `--pi-fast --overlap` and the same-generation control `--pi-fast`, both
   `--text-pad 8192`, under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_overlap/builds_{ovl,ctrl}_v1/`. Record image
   sha256, RDRAM high-water (limit 7,597,480 B; stretch 8,357,228 B) and the trace event names your schedule adds.
2. A2 router in RSP waits: with `X5V6_A2_ROUTER_DEFER=1`, add `X5V6_A2_ROUTER_RSPWAIT` (default 0) so the deferred router's
   128-element chunks also run inside the CPU's RSP-completion polls (one chunk per poll iteration, only while the RSP is still
   busy), keeping the route-known gate one load ahead. Builds: A2 P3p `--pi-fast` with and without it (same text pad as
   `build_p3p_fast_v3`). Routes must equal the host's (the existing X5_A2_ROUTE check).
3. Capacity rows the simulator flags: `--ffn F` for F1600 and F1792 with tile-aligned chunks, and a g6l2 shape; synthetic weights
   are fine for timing; same flag-off byte-identity rule.
4. A short note `docs/research_notes/2026-10-22_x5v6_overlap_build_v1.md`: design, chunk sizes, tests run, what the event sim needs
   to model it (which waits disappear, which remain). No ms predictions: t64-codesign freezes the simulator's numbers before any
   console run.

## Working rules
Labels on every number (MEASURED-PHYS / SIM / ANALYTIC / HYPOTHESIS). A diagnosed stop is a good result. Do not poll inside a turn
for more than ~10 minutes.

## Never touch
The canonical checkout (read-only); git push; other branches and worktrees (`agent/codesign-eventsim` is a read-only input); the
console and `scripts/sc64_*`; captures; WRX80; `docs/research_notes/glm_ds_prompts_20261021/`.
