Incomplete: pass 1; reviewed recipe/checkpoint/coherence inputs and opened nine sources; continue all topic tracks and saturation searches.

Local evidence reviewed: RECIPE.md/MOE/ENGRAM/RESULT, CHECKPOINT_EVALS, SEQ512_SWITCH, architecture.json, D640_POSTTRAIN.md, trainer, and D640_COHERENCE_CURVE.md. The curve is incomplete: only D640 1B has scored heldout BPB/stop-count; 250M, 2.25B, 5B and most fixed prompts remain pending.

New evidence: continued-pretraining literature motivates only conditional data/LR coordination; repeated-data harms are non-monotonic, so do not change the live data mixture without byte/exposure audit. Model-soup sources do not justify D640 checkpoint averaging. Current posttrain already implements top-32 token KD + teacher-text CE and CPU smoke; require coherent checkpoint and review scoring before selecting it for launch. Seq512 switch already has CPU resume smoke and exact flags; lead's 2026-11-16 GPU memory note instead sets `--perf-coalesce 1 --grad-accum 32`.

No code applied this pass; implementation readiness and ranked selection remain open. Native seat goal CLI reported missing seat key after `goal set`; thread goal remains active. No live run, GPU, or external spend touched.

Next-difficulty: 4.0 — evidence supports contrasting coupled resume decisions with gated post-training, and implementation selection must avoid duplicating existing trainer changes.
