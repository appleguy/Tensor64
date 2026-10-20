# Sonnet task: broad SIM v2.3 architecture sweep (owner Q4) (2026-10-20 00:5x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Host CPU only: no console, cart, USB, SD, GPU, WRX80 or model loads.
Owner question (23:5x 10-19, verbatim): "Are we running broad SIM sweeps and trying many architectures and parameters to come up
with concepts and vet our understanding of the machine?" Honest answer so far: no; W1 is a hand-enumerated ~763-row grid over ~11
families. Owner rule for memory (23:5x, verbatim): "Let's allow things that slightly violate memory - we may find other
optimizations later or very slightly detune the model at the end. This is important." (= the Pareto v3 stretch tier, +10%).

Read first: `codesign/tools/capacity_candidates_v1.py` (SIM v2.3 path, `_config`, `make_candidate`, `evaluate_candidate`,
`pareto`, `_mem_ok`, `stretch_recovery`, `binding_resource`, `--candidates`), `docs/research_notes/2026-10-19_capacity_candidates_pareto_v3.md`
(picks, stretch rows, in-sample labels), `codesign/results/capacity-candidates-v3/` (candidates.json, predictions.json).

## Build
1. New driver `codesign/tools/sim_broad_sweep_v1.py` that imports the generator; do NOT change `capacity_candidates_v1.py`
   semantics. Prove it: re-evaluating the v3 candidate list through your driver reproduces v3 predictions.json values exactly
   (test).
2. Sample >= 20,000 valid candidates (seeded; Latin-hypercube or stratified random, plus every v3 pick as an anchor) over every
   knob the generator already models: d_model (384-1024, head-dim-consistent n_heads/n_kv_heads), physical layers, loops and
   loops_per_group, n_groups and core_resident (ping-pong/ring, incl. 3x2 geometry), shared_ffn_hidden, MoE (num_experts,
   expert_ffn_hidden, top_k, route source), Engram v2 multiplier and placement (SDRAM vs SD where modelled), head_rank, weight
   formats (INT4 / INT2 / INT8 / INT4_ROW_SCALE as the generator labels them; keep their scenario labels), stream policies the
   generator supports. If vocab (8K/12K/16K; the T64 Lead is comparing tokenizers now) can be varied through `stage_counts(vocab=)`
   without editing calibrated code, add it as a knob labelled ANALYTIC-head-scaling; otherwise say so.
3. Reject invalid configs before evaluation; count rejections by reason.

## Report `docs/research_notes/2026-10-20_sim_broad_sweep_v1.md` (+ tables under `codesign/results/sim-broad-sweep-v1/`)
- Frontiers (params vs ms/token) at 667 and 1000 ms, strict and stretch, next to the v3 picks: list every sampled config that
  beats a v3 pick by >= 5% params at <= its ms (or same params at >= 5% lower ms), with its full config.
- Sensitivity: marginal ms per million params per knob around each v3 pick; the binding-resource histogram on each frontier.
- Concepts: 3-6 clusters of good designs in plain words (what they spend and why it works on this machine).
- Vet the machine model: for frontier rows, which SIM terms carry the most ms and how far each is outside its MEASURED-PHYS
  calibration domain (use the generator's extrapolation flags and calibration sources). Rank the 5 least-validated terms the
  frontier depends on; for each, propose one small probe ROM (cases, what it would measure, what result would move the frontier).
- Label every number SIM (v2.3, generator commit) / ANALYTIC / in-sample as the generator does; no quality claims (training owns
  quality). Runtime and row counts.

Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index (others have dirty files under
`experiments/t64_quality/`: never touch them): `git add` only your files, `git commit -m "..." -- <paths>`, never `git add -A`;
push to main. Tests for the driver (reproduction + sampler validity) must pass.
