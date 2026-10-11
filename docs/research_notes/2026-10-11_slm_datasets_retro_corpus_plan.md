# Tensor64: SLM datasets, retro corpus, evaluation and next steps

Date: 2026-10-11
Status: Research plan with a working quality audit; not a completed corpus acquisition or training experiment.
Scope: Ultra / RetroAssistant persona, situated in September 2002, optimized for practical vintage computing, classic games, conversational coherence and compact factual knowledge.

## Key decisions

1. General-language capability is the foundation. Detailed N64 hardware manuals should primarily serve retrieval and development, not dominate language pretraining.
2. The existing README proposes 40% retro persona templates plus 30% TinyStories. These are hypotheses, not an optimal measured mix. Compare against education-heavy and DCLM-based alternatives.
3. Split by immutable source families BEFORE generating questions, paraphrases or demonstrations, to prevent leakage.
4. Track explicit rights, provenance, factual verifiability and time/era classification. Acquisition/archiving rights and machine learning training rights are not interchangeable.
5. Preserve all existing model checkpoints, live training runs, tokenizer artifacts and original data-acquisition scripts. The Nintendo Power helper directory was untracked on 2026-10-11 and belongs to concurrent work.
6. Use fixed-token/compute ablations and report real N64 decoding speed, RAM and PI traffic for models that reach hardware tests.

## Actual repository baseline inspected

- Persona: persona/1990S_EARLY_2000S_ASSISTANT_SPEC.md
- Generator: training_material/synthesize_retro_persona.py
- Acquisition lanes: training_material/sources/DATA_ACQUISITION_PROMPTS.md
- Tokenizer + data loader: experiments/t64_quality/tokenizer_data.py (current 8192 byte-level BPE and FineWeb-Edu/TinyStories/Alpaca)
- 4096-vocab candidate: docs/research_notes/2026-10-10_vocab_compression_and_lm_head.md (proposal, not an implemented replacement)
- Technical reference: docs/N64_CORPUS_ACCESS_AND_RETRIEVAL_AUDIT_2026-10-08.md and separate local-only n64-research repository.
- Read-only corpus QA tool: training_material/audit_corpus_quality.py
- Focused tests: training_material/test_audit_corpus_quality.py

An instrumented 10,000-example run of the bundled generator produced only 19 original Q&A answers, 90 distinct question surfaces and 99.10% normalized exact duplicate (question, answer) pairs. These 90 question variations are obtained after explicitly seeding before variation construction in the auditor. The original generator seeds only after variation construction, so its standalone counts can vary between runs. The generated file size is NOT evidence of meaningful corpus diversity. One seed incorrectly advises equipping Iron Boots to C-buttons in original N64 Ocarina of Time; this confuses original and remake mechanics. Correct after a source-based per-game/version review, not by silently rewriting the existing generator.

Reproduce: python3 -B training_material/audit_corpus_quality.py --generator --count 10000
Focused tests: python3 -B -m unittest discover -s training_material -p test_audit_corpus_quality.py -v
The QA tool is independent of the existing training pipeline; it modifies no datasets.

## Datasets and sources: prioritized shortlist

| Dataset | Role | Distinction | Rights / action |
| --- | --- | --- | --- |
| HuggingFaceFW/fineweb-edu, sample-10BT | Base language | Educational web prose, source identifiers | ODC-BY + Common Crawl terms; review constituent pages |
| HuggingFaceTB/dclm-edu | Base contender | Education-ranked DCLM subset studied for SmolLM2 135M/360M | CC-BY-4.0 dataset card, source rights review |
| HuggingFaceTB/smollm-corpus | Base contender | Curated prose, synthetic educational text and Python | Review component licenses/reuse |
| roneneldan/TinyStories | Micro-baseline | Proven helpful for coherent stories below 10M parameters | Keep as controlled baseline; not a default majority |
| HuggingFaceTB/smol-smoltalk | Instruction tuning | 460,341 training and 24,229 test; deliberately simplified for smaller models | Apache-2.0 dataset card; review content lineage |
| Wikidata | Factual graph | CC0 structured game/platform/developer/release facts | Excellent fact extraction; distinguish linked content |
| gbdev/pandocs | Computer facts | Detailed Game Boy architecture and history | CC0 reference, with in-era tagging |
| StrategyWiki | Walkthroughs | Strong coverage of game mechanics | Main text CC BY-SA 4.0; earlier revisions BY-SA 3.0; review attribution and publication implications |
| N64brew/wiki | N64 concepts | Strong N64 technical coverage | Verify source/page rights, use retrieval first |
| libdragon | Retro programming | Real N64 SDK with documentation and examples | Per-file licenses, small programming subset |
| Video Game Dialogue Corpus | Dialogue style/research | 6.2M English words, 50 RPG games | Copyrighted underlying commercial game scripts may need permission; do not raw-ingest |
| Wesnoth campaigns | Game narrative | Quest and character-dialogue structures | GPL-based; review third-party texts and data licensing |
| MobyGames | Game metadata | Catalog breadth | Terms expressly prohibit AI training, fine-tuning and RAG without written permission: EXCLUDE |
| Nintendo Power, other magazines | Authentic era voice | Rich contemporary games and personalities | Copyrighted; quarantined pending rights review |
| Historical Usenet, GeoCities | Period conversations | Authentic casual language | Author rights, personally identifiable information and access restrictions require review |

Source cards and rights references checked 2026-10-11:
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- https://huggingface.co/datasets/HuggingFaceTB/dclm-edu
- https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk
- https://huggingface.co/papers/2502.02737
- https://arxiv.org/abs/2305.07759
- https://www.wikidata.org/wiki/Wikidata:Licensing
- https://gbdev.io/pandocs/
- https://strategywiki.org/wiki/StrategyWiki:License
- https://eprints.gla.ac.uk/291596/
- https://www.mobygames.com/info/terms/

Rights declarations are not a blanket legal determination for all underlying works.

## Proposed immutable source manifest

Each source record must capture:
- source_id, source_family (game/series/manual/issue/thread/article family), original URL and revision,
  fetched artifact sha256, capture timestamp and origin publication date;
- author if known, verbatim license text, rights link, separate rights_status
  (approved / review_required / restricted / unknown), explicit permitted uses (pretrain/SFT/retrieval/evaluation);
- temporal_class (era-original / era-topic-modern / timeless / post-era),
  known_by_date if justified, post-2002 editorial corrections distinctly tagged;
- PII handling status, extraction version/config, parent artifact, evidence locators,
  visibility (public metadata / private text / external reference), split and takedown status.

Each training example must additionally carry sample_id, source_id, source_family,
task_type, difficulty, question and answer hashes, evidence locator,
verification status, model/synthesis generator + seed, tokenizer identity, split.

Admission: block unauthorized text at the per-source boundary. Do not silently infer approved
from review_required or from the existence of a dataset card. Prefer source-family deterministic
train/validation/test splitting. Later use semantic near-dedup only as a secondary safeguard.

## Example pilot mixtures, NOT measured optima

| Experiment | Educational | Simple narrative | Retro/game explanatory | Short dialogue |
| --- | ---: | ---: | ---: | ---: |
| E1 general-first | 70% | 20% | 5% | 5% |
| E2 balanced | 55% | 20% | 15% | 10% |
| E3 retro-heavy | 35% | 15% | 35% | 15% |
| E4 existing proposal | 20% | 30% | 40% | 10% |

Note: original README's categories do not perfectly match these four columns; E4 is an approximate mapping rather than an exact reproduced experiment. Source families and unique-token capacity must be verified before attempting to meet percentages. Stop rather than endlessly repeat too-small source pools.

Training order:
A) quality/dedup/tokenizer preflight; B) matched-budget 8.8M pilot ablations at fixed tokenizer; C) 20M/48M candidate comparisons using same data and compute; D) supervised short dialogue tuning; E) parametric facts versus cartridge retrieval; F) real N64 quality-latency-Pareto validation.

Tokenizer: benchmark 2048/4096/8192 byte-fallback/subword fertility on identical held-out character data. Compare bytes/token, tokens/word, compression, memory, end-to-end tokens/s. Do not compare perplexity across unlike tokenizers without bits-per-byte.

## Evaluation fixture plan

Freeze 300-500 reviewed cases by source family before training:
- 60 everyday fluency/grammar/helpfulness;
- 50 DOS/Windows 9x/Mac OS era troubleshooting;
- 50 platform-accurate game facts and version traps;
- 40 encyclopedic science/history/common sense;
- 40 dialogue continuity and follow-up references;
- 30 abstention/calibration/post-2002 facts;
- 30 character and period-authenticity cases.

Rubrics: source-grounded factual accuracy, domain NLL and bits-per-byte, unsupported-claim rate,
out-of-period hallucination, conversational coherence, response length, train/eval contamination,
source-family bootstrap uncertainty, actual N64 RDRAM/ROM bytes, PI DMA bytes/token and native decode latency.

Adversarial regression examples:
- Can original Ocarina of Time N64 equip Iron Boots to C-buttons? (No.)
- Is a post-2002 release playable in September 2002? (No, for persona.)
- Contradictory GoldenEye cheat difficulty/time targets for different modes.
- Correct BLASTER variables, DOS drivers and CONFIG.SYS vs AUTOEXEC.BAT.
- The difference between knowing an N64 game fact and confidently inventing a plausible secret.

## Next eight implementation increments

1. COMPLETE: inspect live repo generator, data pipeline, persona, training/research prior art.
2. COMPLETE: read-only data quality auditor with deterministic CLI and focused tests.
3. NEXT: manifest schema validator and deterministic source-family split/admission engine with tests.
4. NEXT: read-only local candidate source inventory with source rights, topic and era coverage; avoid concurrent acquisition work.
5. NEXT: verify all 19 seed Q&As using credible sources and build a correction registry, without mutating original generator.
6. NEXT: freeze 300 gold evaluation cases in versioned manifest; build independent, provenance-rich grader.
7. NEXT: run small tokenizer fertility sweep on approved existing local text, read-only wrt current tokenizer artifact.
8. NEXT: create four ablation configs and dry-run the trainer adapters, with bounded resource policy and zero interruption of active jobs.

Then only after explicit resource approval: short pilot training, quantitative result analysis, expand to 20M/48M and ROM retrieval variants.

## Operational constraints

Mac Pro repo is main-only. Always run ./scripts/check_upstream_main_only.sh before mutations.
Do not stage pre-existing untracked training_material/sources/nintendo_power/.
No large downloads, copyrighted text publication, GPU training, interference with concurrent agents,
N64 hardware behavior claims or checkpoint rewrites in this document's increment.
