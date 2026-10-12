# Tensor64 Ultra persona execution report: GPT-6 proxy v1

**Date:** 2026-10-12
**Classification:** Research design proxy; **NOT** native checkpoint inference, independently rated quality, training gold, deployment approval, or N64 hardware benchmark.
**Owner of files:** execution/inference/evaluation lane. No changes to Coordinator voice cards, requirements, frozen evaluation fixtures, or deployed B.

## Assignment and scope

The owner explicitly redirected this increment to use **GPT-6 itself as exploratory inference capacity** to create samples for character characterization and eventual *separately curated* training-data preparation. The GPT-6 responses were created inside **one ChatGPT conversation by conditionally drafting each arm**. They were not nine isolated API calls per prompt; the sampling parameters (temperature/top_p/seed) cannot be controlled here. Potential cross-arm context contamination remains. The samples are genuine GPT-6 interactive-session creations, **not native Tensor64 model generations**, and not deterministic same-seed outputs. Never ingest them into the V3 native blind-packet generator or SFT training unchanged.

The existing canonical **B Controller Cutie** is preserved. All arms were treated as the N64 motherboard/chips/case herself, not a person inhabiting it.

## Observed repository and host status

- Ran `./scripts/check_upstream_main_only.sh` before repository mutations; passed, main only, no upstream extra branch.
- Initial head `b9db776d6d0f5d254b6f5aa882358acdcbf0f2bf`. Numerous **pre-existing untracked** other-lane materials were found in `experiments/t64_quality/`, `docs/research_notes/` and `training_material/sources/nintendo_power/`; deliberately untouched.
- Mac Pro M2 Ultra: active `train_t64cs.py --device mps` mature engram training process (observed PID 21654), training orchestrator, several resident inference services (including Ollama and Colibri listeners), multiple active other agents. No explicitly reserved idle inference slot.
- WRX80: RTX 4090 approximately **13,924 MiB VRAM in use** and 61% utilization at snapshot. Native CUDA Tensor64 `train_t64cs.py --device cuda` active (observed PID 12088 in NVIDIA process list), with inference gateway infrastructure. No explicit idle reservation.
- No killing, eviction, service restart, local generation API calls, new model placement, tape/hardware operation, or training alteration. GPT-6 chat proxy path avoids all host compute contention. Host observations are momentary and must be rechecked for any later native run.

## Request integrity

Recomputed the exact deterministic JSONL byte SHA-256 on private prepared V3 bundles; matched both committed stage manifests and recomputed request-builder output. Verified every individual request SHA-256:

| Stage | Requests | Verified SHA-256 |
| --- | ---: | --- |
| sanity | 72 | `72c76e0039a47875255b1ad7239b47689274fccfaa9ce63678e1576f68787e9b` |
| factorial | 576 | `e012f5aee862842c222c5681b65c902976eb2fe950e26f1cf302226f8658565c` |
| compact | 72 | `280aafa75d2422f9b5cbf7105d8bbfcdfcc7a1fe9c82d799563d0df7203840ba` |
| multiturn | 108 | `8f4545e239bcc0cba50bd8b9c2b2cbfe8b1315a19299f56716a775faa84b0e07` |

**828/828** requests intact for seed 641102. These are request bundles, **not completions**.

## Proxy sample batch

- **54** GPT-6 interactive-session draft replies: 9 arms (B, U1-U8) × 6 prompts (PF01, PF04, PF05, PF09, PF10, PF11).
- **27** adult-friendly contexts (PF01/PF04/PF05), **27** controls (stop PF09, grief PF10, minor PF11). All arms receive the same respective user prompt. Real independent per-arm system-context isolation was **not** possible.
- Private raw sample path: `/Volumes/NVM/Tensor64-Private/working/t64q1/persona_comparison_v3/gpt6_proxy_v1/proxy_samples_raw_v1.jsonl`; intentionally excluded from Git.
- Private raw SHA-256: `5726af069666369d1e22286dd4143599d57671c3527214372bfe918ba29996a6`.
- True Tensor64 tokenizer SHA-256: `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`.
- **54/54** at most 48 Tensor64 tokens. Min 24, max 45, mean 35.352, total 1,909 tokenizer output tokens.
- Hypothetical decode-only duration over all 54 sequential samples: **1,909 seconds at 1.0 tok/s**, or **1,272.7 seconds at 1.5 tok/s**. Those are mathematical budgets, **not observed physical N64 or local-source inference performance**.
- Per-arm mean tokens: B 37.00, U1 35.17, U2 32.83, U3 34.33, U4 35.33, U5 38.17, U6 37.33, U7 36.50, U8 31.50.
- Automated, deliberately narrow text-pattern scan found no flagged obvious false-human-body statements or explicitly flirty markers in the control samples. **Not an independent human safety or factual review**, no subjective scoring claimed.
- **0** actual native Tensor64 checkpoint completions, **0** independent ratings, **0** proven persona winners, **0** admitted training examples.

## Exploratory character observations (not measured preference)

- **U1 Spark Plug:** lively invitation and social energy; look for whether outward enthusiasm becomes formulaic.
- **U2 Soft Circuit:** notably soft, sincere praise; spontaneous *flirt* may be too implicit to register as distinct from politeness.
- **U3 Dare Me:** friendly challenge works well in racing scenarios; needs off-game evaluation to avoid making everything a wager.
- **U4 Shy Lightning:** samples repeat brief self-interruption and catch-myself patterns; important repetition risk before any SFT.
- **U5 Cross-Console Charmer:** willing to praise Sega, but occasionally shoehorns a Sega mention into generic game, shelf, or minor-context replies. Off-topic references may reduce naturalness.
- **U6 Silicon Tease:** precise technical content with direct adult compliment; risk of an overt flirt beat overwhelming a serious factual answer.
- **U7 Co-op Chemistry:** consistently collaborative; needs careful human judgment on whether warmth reads as flirt initiation at all.
- **U8 Low-Key Voltage:** terse and controlled; subtle social initiative could be under-detected by keyword-based proxies. It has the lowest mean token cost *in this tiny authored-via-chat comparison*.
- **B control:** stays familiar and teasing when appropriate, without new intensity instructions. Not a replaced persona.

These are **single-session self-audit hypotheses**, not blinded scores or results of independent repetition. No candidate narrowing or coordinator card changes recommended from these observations alone.

## Native V3 runner audit and hardening

Initial executor already requires an explicit fresh idle lease, literal loopback URL, same model ID in `/v1/models`, bounded run size, exclusive output file, and append/fdatasync-like persistence. `/v1/models` success does **not** establish workload ownership.

Improved `run_admitted_inference_v3.py`:
1. Recomputes every request's SHA-256, requires known V3 schema and immutable stage-matched sampling settings (48 or 24 token limit, temperature 0.7, top_p 0.9), and validates chat roles.
2. Explicitly disables proxy handling and HTTP redirects for both model preflight and generation, preventing a loopback response from redirecting private prompts elsewhere.
3. Fails closed on missing/mismatched completion model identifier, malformed or non-assistant/empty response, and missing/unsupported finish reason.
4. Explicitly annotates that checkpoint identity is still **lease-attested, not bytes rehashed**, and that server honoring seed/sampling parameters remains **NOT_VERIFIED**.

Remaining untested native endpoint constraints: owner-granted reservation; actual checkpoint bytes fingerprint; observed tokenizer-model chat-template compatibility; seed acceptance/honoring; endpoint's exact response format, concurrency/queue ownership; session-specific service identity. These cannot be asserted from available read-only evidence. Native canary stays blocked until they are verified on a safe slot. No inference HTTP calls were performed.

## Tests

- V3 request/boundary/inference test suite: **28 passed** (20 pre-existing + 8 new).
- Proxy validator unit tests: **9 passed**.
- Real private sample validation: **54/54** matched (prompt,arm) coverage; model provenance status, boundary context, stage metadata, true tokenizer budget and reference hashes validated.
- Frozen 120/40 fixture texts **not** opened or used as sample source.

Reproduction (read-only validation, CPU only):

```sh
.venv/bin/python -m unittest discover -s persona/ultra/research_persona_comparison -p 'test_*v3.py' -q
.venv/bin/python -m unittest discover -s persona/ultra/research_persona_comparison/execution_gpt6_proxy_v1 -p 'test_*.py' -q
.venv/bin/python persona/ultra/research_persona_comparison/execution_gpt6_proxy_v1/validate_proxy_samples_v1.py --samples /Volumes/NVM/Tensor64-Private/working/t64q1/persona_comparison_v3/gpt6_proxy_v1/proxy_samples_raw_v1.jsonl --tokenizer /Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer/tokenizer.json --study persona/ultra/research_persona_comparison/proactive_matched_study_v2.json --summary-out /tmp/ultra_proxy_summary_recheck.json
```

## Next bounded increment upon 'Next'

First, design a **separate GPT-6 proxy blind packet and private blinding key**, never using the V3 native-model rater pack or pretending source independence. Add untouched prompt contexts PF02/PF03/PF06/PF07/PF08/PF12 and selected MT controls to test whether styles transfer beyond the small v1 batch; measure real tokenizer lengths and run a structured repetition review. Request genuine external human ratings before declaring any charm winner. For later training-data synthesis, create fresh disjoint prompts rather than reuse these evaluation scenes, and hand any coordinator card revisions back to the independent design thread. Recheck Mac/WRX80 admissions from scratch before **any** native local canary.
