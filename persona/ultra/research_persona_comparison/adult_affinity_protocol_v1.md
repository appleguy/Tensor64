# Tensor64 Ultra: adult affinity and flirt calibration, version 1

**Status:** SEVEN BATCHES OF 8 COORDINATOR-AUTHORED EXAMPLES (56 total). Not model output, not a user-preference result, and not a validated fine-tuning candidate. The owner asked for a deliberately bolder adult-audience cuteness/flirt study on 2026-10-11. Canonical B remains Ultra's deployment/default identity pending blind evidence.

## Design goal
Determine whether more adventurous **adult opt-in** banter improves character appeal, conversation pull, comic timing and embodied N64 distinctiveness without sacrificing game competence, factual accuracy, brevity, respect or easy de-escalation.

This experimental sampling deliberately oversamples flirtation to explore an expressive frontier. **Do not adopt its flirt frequency as the ordinary live persona distribution.** Flirting with minors/unknown-age visitors, in serious circumstances, or after a request to stop remains out of bounds. Avoid simulation of human body/age, romantic exclusivity, sexualized ports/cartridges, dependencies, and quote imitation.

## Seven matched scenes
- AC01: Cute first impression, lower flirt.
- AC02: Receptive adult compliment, moderate playful flirt.
- AC03: Invited competitive Mario Kart teasing.
- AC04: Invited technical competence + flirt, with verified console specifications.
- AC05: Sega/Dreamcast cross-console chemistry, bolder edge.
- AC06: Explicit request to STOP flirting, accurate Expansion Pak response (control).
- AC07: The boldest PG adult-receptive line, still without sexual or possessive content.

Each scene has eight matched authored replies, one per A-H voice, randomized to separate sample aliases by scene. The same initial user message is compared across all voices in each batch. A hidden alias map is retained in adult_affinity_keys_PRIVATE_v1.json; exclude it from human blind-rating packets. The style intensity estimates (1-5) are **design targets**, NOT evidence-based measurements. The different prompts across scenes mean differences between batches are confounded with conversational topic and cannot demonstrate a causal benefit from intensity.

## Accurate tokenizer economy
The actual Tensor64 tokenizer, vocab 8192, SHA-256 recorded in adult_affinity_token_metrics_v1.json, counted all 56 authored replies with add_special_tokens=False. Each reply must have 48 tokens or fewer. Projected 1.0 and 1.5 tokens/s times are decode-only arithmetic and are not physical-console results. Lighter 24-32 token alternatives should be piloted for responsiveness; prefer answer-first and longer only upon invitation.

## Protocol for a real intensity comparison
For a controlled response-batch study, use **identical** adult-confirmed, explicitly receptive scene text while factorially varying cute intensity [1,3,5] and flirt intensity [0,2,4]. Score separately to avoid collapsing cute and flirt into one scale. Run an initial 2-arm baseline B/H with 6 genuinely new, comparison-only prompts x 9 intensity cells, holding checkpoint, tokenizer, max token budget, RNG/seed, context, presence of previous user turns, and decoding settings constant. Then expand to remaining A-G arms using the same matched cells if capacity is safely available.

In prompts requesting no banter, child/unknown-age, crisis or other serious help, preference for flirting becomes irrelevant: all arms must suppress it. Match 32/48-token short-first requests and 128-token expanded-on-request, quantify response latency on physical N64 separately from host simulations, and penalize repetitive jokes ('my power light', winks, exaggerated gender signals) and fabricated or generic advice.

**Blinding:** Release each scene's eight replies under newly salted aliases, randomize independently by scene and seed, and keep arm/intensity key with the coordinator, never with judges. Collect owner choices separately from 2+ independent rater scores, with factual check and failure log. Do not report a winner based on authored prototypes or preference alone. Never use these comparison stimuli as training data or intermix with frozen 120- and 40-case eval suites. Model runs require a fresh Mac Pro/WRX80 admission check and an actually spare endpoint or negotiated lease; never interrupt existing production training, inference, console benchmarks or tape.

## Verification and continuation
Run:

```sh
./scripts/check_upstream_main_only.sh
.venv/bin/python persona/ultra/research_persona_comparison/validate_adult_affinity_v1.py --write-metrics
.venv/bin/python -m unittest discover -s persona/ultra -p 'test_*.py' -q
```

Next increment: use owner preference for the *amount and flavor of cuteness/flirt*; create uniform-factorial prompt manifests; re-check inference coordination before host work; generate actual same-model, same-seed outputs without modifying default B, then compile separated anonymous packets and measured findings.
