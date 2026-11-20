# RESULT: D640 held-out on-topic blind evaluation protocol

## What changed
- Authored `heldout_ontopic_v1.jsonl`: 72 original English-only locked-test prompts, **18 each** story, explainer, howto, description; zero exact overlap with the 40 exposed panel prompts; IDs unique and training admission explicitly false.
- Extended `sample_checkpoint_panel.py` with `--prompts-jsonl`; original fixed 40-prompt behavior remains default. Extended `blind_pairs.py` with exact one-sided superiority, full-sheet validation, strict identical arm keys, duplicate/overwrite protection, and token/stop metadata on blind sheets.
- Added `test_blind_heldout_v1.py` with fixture, sealed-loader and blind scorer end-to-end tests.
- Preregistered owner + local model-rater protocol, both presentation orders, 16 owner calibration votes, EOS/length policy, exact 65/35 power math and general-regression gates in `docs/research_notes/2026-11-20_blind_eval_protocol.md`.

## Exact verification commands
```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest experiments.t64_quality.test_blind_heldout_v1 -v
PYTHONDONTWRITEBYTECODE=1 python3 experiments/t64_quality/sample_checkpoint_panel.py --help
PYTHONDONTWRITEBYTECODE=1 python3 experiments/t64_quality/blind_pairs.py score --help
shasum -a 256 experiments/t64_quality/heldout_ontopic_v1.jsonl docs/research_notes/2026-11-20_blind_eval_protocol.md
git show --check --oneline --stat HEAD
```

## Measured checks and resource use
- **Tests:** 3/3 passed; measured **76.31 ms wall**, **66.34 ms child-process CPU**, **86.9% child-process CPU utilization relative to one core** for the local verification invocation. Initial focused in-process smoke check: **3.70 ms wall**, **3.41 ms CPU**, **92.3% single-process CPU utilization**. These are test-harness timings, **not** model decoding latency or fleet host utilization.
- **Fixture:** 72/72 distinct IDs and prompts, 18/18/18/18 balance, **0/40** exact overlap with exposed set; prompt lengths **13–21 whitespace-separated words**.
- **Synthetic deterministic sign sanity:** 42 candidate wins, 27 losses, 3 ties; exact one-sided p **0.045593**. This is a fabricated unit-test vote pattern, **not** evidence of checkpoint quality.
- **Sign-test power:** >=80% at true 65/35 among non-ties needs **69 one-sided** or **90 two-sided** judgments (alpha=.05). Owner reviews just 16 calibration/veto pairs; model's 72-prompt judgments need calibration and both baseline gates.
- **GPU/model utilization, generation ms, NLL and MC accuracy:** **not measured**. No checkpoints were sampled, no model judge was called, no model server started, and no SC64/flash action occurred. No superiority or no-regression claim is made yet.

## Single next step
Freeze the **candidate, run1, parent and tokenizer hashes** plus matched validation manifest, then authorize an evaluator to generate all three uninspected held-out panels under the protocol.

Blind eval complete: held-out prompts committed, owner + model-rater protocol with sample size, regression measures named.
