# D640 seed-1997 1e-4 CE: blind full vs muted generation prereg (staged, not run)

Subject identity: d640_ce_eval_spec.json (ckpt 38e4c269, tokenizer 27ac228a, arch 315ec5b6). Not a release; incumbent unchanged; no claim about a trained no-Engram counterfactual (muting a trained-with-Engram model is an inference-time ablation only).

- Arms: full vs muted at the final injected value, same checkpoint/QAT/sampler; run only after the CE spec's identity and hook-full==unpatched gates pass.
- Rows: pinned fixed95 (1e-4 reference: 1e-4 archived T75 53/95 EOS, 9/20 coherence-labelled), identical item order/caps/seeds in both arms.
- Blinding: shuffled arm labels per item; scorer sees text only; unblind after all scores are frozen and hashed.
- Metrics: clean-ending rate (EOS within cap, no mid-sentence cut/repetition tail); coherence rubric score (pinned rubric 4d136a5b, protocol 3ea54248); EOS rate and length; paired by item with 2000-rep item bootstrap seed 0.
- Decision: pre-state before unblind that Engram "helps" only if full beats muted with 95% interval excluding 0 on both clean-ending and coherence; otherwise report no evidence.
- Not run: needs separately authorized generation job.
