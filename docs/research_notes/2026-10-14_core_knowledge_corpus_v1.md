# Core-knowledge teacher-distilled corpus v1 (2026-10-14)

Status: **design + topic list + scripts DONE; pilot NOT RUN (teacher blocked by Mac heavy-model slot).**

## Rationale (primary sources verified 2026-10-14, arXiv abstracts)
- Allen-Zhu & Li, Physics of LMs Part 3.1 (arXiv 2309.14316): knowledge is reliably *extractable* only if the pretraining data is augmented (paraphrase, shuffling, translation); without it knowledge may be memorized yet give 0% extraction accuracy regardless of later instruction tuning.
- Part 3.3 (arXiv 2404.05405): models store at most ~2 bits of knowledge per parameter (at sufficient exposure); the abstract excerpt read does not restate the exposure counts, so check the paper body before quoting numbers. For a 25M model that is ~50 Mbit total, so the corpus must be a *small, high-value* fact set repeated in varied phrasings, not broad web text.
- Inference: 5 Q/A pairs + 3 phrasings per topic is the paraphrase augmentation that 3.1 asks for. (HYP: not yet shown to help a 25M model; that is the point of the later A/B.)

## Topic list (step 1, MEAS)
- Source: Wikipedia Vital Articles Level 4 (superset of L1-3), `https://en.wikipedia.org/wiki/Wikipedia:Vital_articles/Level_4`, fetched 2026-10-14T13:14Z via the MediaWiki API; per-subpage revision ids pinned in `topics_meta.json`; titles sha256 `246d85aa...bdd0502cae3239cb88f00abddad0`.
- 10,026 unique titles. Seeded (64) random 15% hold-out: **1,504 eval-only**, 8,522 train. Files under `/Volumes/NVM/Tensor64-Private/working/t64q1/data/core_knowledge_v1/` (`topics_all.jsonl`, `topics_train.txt`, `topics_eval_only.txt`, `topics_meta.json`). The generator refuses to generate `split=eval`.
- Caveat: list is a wikitext link scrape; a few non-article/duplicate-concept titles may remain (not yet audited). The Level-4 list contains people and persons-of-interest; "modern facts allowed" per owner.

## Generation design
One chat call per topic, temperature 0.7, top_p 0.95, thinking disabled, seed 1000+topic_id: `[EXPLANATION]` 150-300 w, `[QA]` 5 one-sentence pairs, `[RETELL_SIMPLE]` (10-year-old), `[RETELL_ADVANCED]` (adult). System prompt forbids code, tables, persona; "I'm not sure" only when genuinely uncertain. Expected ~1,100-1,400 tokens/topic (to be measured). Each JSONL row: topic id, prompt SHA, model id + weights fingerprint SHA, sampling params, usage, parse_ok, raw text. Resumable by topic id, append-only.
Scripts (`experiments/t64_quality/core_knowledge_v1/`): `fetch_topics.py`, `gen_core_knowledge.py`, `contamination_screen.py` (exact, normalized-exact, Jaccard>=0.6, difflib>=0.85 against the 48 locked prompts; whole record quarantined), `measure_tokens.py` (frozen 8K tokenizer `experiments/t64_quality/tokenizer.json`, sha256 `1e2fcb26...`, vocab 8192).

## Teacher availability (BLOCKER, 2026-10-14 ~13:20Z)
- Only instruct models on disk: Qwen3.8-Flash-Next-4bit (104 GB, via llama-swap :18083 `mtplx-flash-next-optimized-speed/quality`), GLM-5.3 / DeepSeek-V4.1 Colibri (181-475 GB), Gemma-4-31B base. Falcon-H1-Tiny-90M-Instruct is too weak.
- `heavy_model_slot.py status`: busy. GLM-5.3 full Colibri (pid 26665/26688, 50 GB RSS, ~1200% CPU, up 6 h 52 m, port 18176) holds the slot with one request in flight (`active:1`, `completed:0`). Launching Qwen3.8 would be a second large model on the host (forbidden) and would disturb another agent's active run, and GLM-5.3 xhigh thinking is far too slow for ~10M output tokens. Nothing was launched or killed.
- Unblock: slot owner releases GLM (or owner approves), then llama-swap routes `q`/`s` exclusively.

## Launch (once the slot is free)
```
python3 "/Volumes/NVM/AI Coding Projects/z-agent/ops/fleet/moshi_visible_run.py" launch --title "t64 core-knowledge pilot" --heavy --cwd "/Volumes/NVM/AI Coding Projects/Tensor64" -- \
  python3 experiments/t64_quality/core_knowledge_v1/gen_core_knowledge.py \
  --topics $D/topics_all.jsonl --out $D/pilot200.jsonl --limit 200 --pilot-seed 7 \
  --model mtplx-flash-next-optimized-speed --model-dir /Volumes/NVM/models/Qwen3.8-Flash-Next-4bit
```
(`D=/Volumes/NVM/Tensor64-Private/working/t64q1/data/core_knowledge_v1`.) Then `measure_tokens.py`, manual read of 15 outputs (stop if hallucination >10%), then the full run with `--out core_knowledge_v1.jsonl` and no `--limit`, then `contamination_screen.py`.

## Pilot measurements / ETA
Not measured. Back-of-envelope (ANALYTIC, unverified): 8,522 topics x ~1,300 tok = ~11 M teacher tokens, ~10-12 M corpus tokens after tokenization; at an assumed 40-100 tok/s aggregate (3 concurrent) that is ~30-80 h. Replace with measured numbers after the pilot.
