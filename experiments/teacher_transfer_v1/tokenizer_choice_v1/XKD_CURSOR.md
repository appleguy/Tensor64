# XKD mapping work cursor

## Pass 2 — 2026-11-16
- Added primary-paper and implementation pointers for ALM, ULD, DSKD, MinED, BPM, BLD, and recursive BPE cross-tokenizer likelihood scoring to `REFERENCES.md`.
- Discovered `/Volumes/NVM/Tensor64-Private/working/kd-teacher-answers-v1` (topk-*.npz; schema in `experiments/teacher_transfer_v1/kd_answers_v1/storage.py`), but these are a separate llama-server IQ4_XS answer-generation experiment; existing provenance explicitly says not approved for the current Qwen/Nemotron arms. Do not treat these as the requested C:\\w680\\t52 artifacts.
- Checked `/Volumes/NVM/Tensor64-Private/working/t-train52-20261114`: `convs600.jsonl` contains only `{id,messages}` and no top-k/probability fields; no top-k files are present. `t-train18-20261114` has no top-k files either.
- Consequently no valid four-teacher top-32 data has yet been identified. No alternative-rule measurement or cross-teacher conclusion is claimed; do not fabricate it from the unrelated cache.

## Pass 3 — 2026-11-16
- Added `XKD_MAPPING_V1.md` as a clearly labeled preliminary artifact: extracted baseline soft/short/inside shares from `SMALL_VOCAB_V1.json` at 4K/6K/8K for each of the four teachers; included per-teacher closure-tokenizer conclusion from the source report.
- Data audit strengthened: mounted NVM has no W680 share; `t-train18` has answer text but no teacher top-k, `t-train52/convs600.jsonl` is only `{id,messages}`, and the separate `kd-teacher-answers-v1` top-k has IQ4_XS provenance and is not usable for the named arms.
- Current recommendation is explicitly provisional: keep `span_rows` unchanged pending valid inputs; avoid claiming an alternative mapping can restore interior-prefix conditional mass or missing top-32 tail.
- Source survey added newer prefix/BPE methods and improved the key conclusion: ALM/BPM/recursive BPE are continuation-scoring methods, not transforms of a single teacher top-k row. The survey is not saturated; source searches continue.

## Pass 4 — 2026-11-16
- Implemented `xkd_mapping.py::prefix_marginalize`: top-k path prefix conditioning, normalized conditional student target, unconditional transferred/listed mass, and target entropy. It deliberately returns no target when the list contains no compatible continuation.
- Narrow tests: `python3 -m unittest discover -s experiments/teacher_transfer_v1/tokenizer_choice_v1 -p 'test_xkd_mapping.py' -v` — 4 passed. Baseline share partition check across 12 teacher×vocab rows — passed. `git diff --check` — passed.
- This is implementation/fixture evidence, not a substitute for CPU measurements on the four named top-32 caches. Table in `XKD_MAPPING_V1.md` now states the real-data measurement is pending.

## Next
## Pass 5 — 2026-11-16
- Discovered `C:\\w680\\t52\\nemo_gen\\items.jsonl` via W680 SSH; verified its local copy at `/Volumes/NVM/Tensor64-Private/working/nemo-teacher-gen/items.jsonl` has the same SHA-256 `28756904e173f901781ee9f02318fce5fee49f1c6147723d6af5b48e3608d89b` (1,866,025,529 bytes). It is Nemotron top-32 only. This corrects the earlier no-W680-share inference; it does not establish availability of Qwen3.6/Ling/Mellum top-k data.
- Implemented and ran one-pass CPU measurement with the exact 4K/6K/8K student tokenizer assets. 19,679 EOS-complete rows measured; 3,393 skipped (3,231 intentionally incomplete `finish=limit`, rest failed validation). Direct result and interpretation are in `XKD_MAPPING_V1.md`; full stdout is `/Volumes/NVM/AI_Agent_Runtime/tmp/nemo-xkd-measure.json`.
- Nemotron byte-prefix vs `span_rows` soft share (after the later clean_map/--keep audit): 85.80/86.79/87.50% vs 71.45/76.96/80.50% at 4K/6K/8K. Mean stored mapped teacher mass: 97.03/97.68/98.10% vs 99.37/99.36/99.35%. This is evidence for improved coverage but not model-quality equivalence; no cross-teacher conclusion yet.
- Fixed an alignment guard so interior-prefix measurements require the observed student segmentation to fully and contiguously cover the chosen teacher-token byte span. Added one-pass stream for all three vocabularies; later corrected baseline to mirror build_records.clean_map and apply --keep 24, reran all valid rows, and matched cleaner against production on synthetic cases.

## Pass 6 — 2026-11-16
- Corrected measurement baseline to reproduce production markdown/whitespace cleaning, answer byte alignment, 50% listed-mass gate, and top-24 storage. Reran 19,679 complete rows; exact updated figures and caveats are in XKD_MAPPING_V1.md. `clean_map` output matches production helper on synthetic markdown cases.
- Broader cache audit: only Nemo `items.jsonl` found under W680/T52; local `items.jsonl` candidates are Nemo or review files. The broad 4,238-row `kd-teacher-answers-v1` cache is explicitly `accepted_for_training=false`, its expected model hash is unverified, and its server metadata identifies a Nemotron Lightning POST IQ4_XS GGUF, not the requested teacher arms; do not use it.
- New primary research opened and saved: CSD sequence-event support, E-SCOT sparse span-constrained OT, BLD byte interface, and OPD reliability analysis. OPD evidence warns that increasing mismatch-span coverage can reduce accuracy in its own on-policy setup; supports retaining `span_rows` absent Tensor64 quality evidence, without transferring that result directly to offline KD.
- This research round produced new candidate families and changed the recommendation rationale; topic coverage is not saturated.

## Next
Continue source discovery and cache provenance search; locate remaining three teachers' cache or report absence precisely. Validate same-tokenizer/pairwise tokenizer effects in SMALL_VOCAB_V1, complete research saturation and final review milestones before commit and integration handoff. Keep all comparative adoption claims explicitly provisional until the full teacher set is accounted for.
- Measurement implementation calls tested `xkd_mapping.prefix_marginalize`; EOS is routed through explicit student EOS slot. Full data rerun updated prefix shares, entropy and mass. Four unit tests and `py_compile` pass.

## Pass 7 — 2026-11-16
- Audited EOS handling in the prefix rule: prior comparator omitted EOS from the prefix denominator's soft-target set although production `span_rows` supplies an EOS target. Fixed it to route EOS through the explicit student EOS slot and reran the entire cache (same 19,679 complete rows, 3,393 skips). Updated prefix shares/entropy/mass: 85.80/86.79/87.50% soft share, 0.4379/0.4685/0.4874 nats, 97.03/97.68/98.10% mass at 4K/6K/8K. Baseline unchanged. Four narrow tests had passed before rerun; re-run after this edit.
- Prefix gains vs baseline now +14.34/+9.84/+6.99 pp; transferred mass costs 2.34/1.69/1.25 pp. Coverage remains not a quality proxy, and only Nemotron has a valid teacher top-32 cache found so far.

## Pass 8 — 2026-11-16
- Applied EOS-inclusive rerun results to this cursor and recommendation table: the prefix candidate increases Nemotron soft coverage but loses mapped mass; retain `span_rows` pending quality evidence and remaining teacher caches. Added ACTD/KDFlow primary sources to REFERENCES.md. The new methods further support that learned/sequence-level mapping requires model scoring and does not solve the requested offline cache limitation.

## Pass 9 — 2026-11-16
- Rechecked W680 `items.jsonl` recursively: only Nemo T52 and its derived Nemotron thinking experiment/smoke caches found, no Qwen3.6/Ling/Mellum data. The extra `think_gen` file is explicitly Nemotron two-phase short-thinking for t-train.5/t-train.10; excluded as wrong population/teacher identity.

## Pass 10 — 2026-11-16
- Expanded the method-fit table with SeDi, DWA-KD, ACTD, CTPD, BLD, and X-Token. New official ICLR finding: recursive BPE likelihood scoring can score an exact student-vocab subset at O(1) model evaluations/token; general vocab has lossless/approx paths. It is the strongest further direction for 4K–8K only if student vocab-subset conditions are verified; fixed teacher top-32 cache cannot satisfy it. Per-teacher alternative measurement remains blocked by absent named-arm top-32 files.

## Pass 11 — 2026-11-16
- Opened and saved primary sources for CSD, SimCT, and O²PD (S021–S023; three unique sources). CSD default support for many-to-many chunks retains only the observed final-token pair for compute reasons; richer support is optional. SimCT expands to jointly realizable short multi-token continuations. Both require model scoring on histories/continuations not preserved in our isolated top-32 cache. O²PD is adjacent rollout-reliability evidence, not a cross-tokenizer mapping.
- Updated method table and references; MinED clarification remains in place. Search rounds are logged in `SEARCHES.tsv`; newly identified candidates and implementation evidence mean topic discovery remains unsaturated. The local private-data filename sweep surfaced unrelated teacher/score logs but no validated Qwen3.6/Ling/Mellum top-32 cache.
- `test_xkd_mapping` last passed 4/4 and py_compile/diff-check passed before this pass's documentation changes; rerun after current edits. No four-teacher data coverage, saturation, milestones, commit, or Beads integration yet.
- Expanded local filename audit to all 17,766 JSONL files under `/Volumes/NVM/Tensor64-Private/working`; candidate-name filter surfaced only the known Nemotron top-32 cache among KD/logit candidates. Mellum review shards, Qwen/Nemotron answer-generation files, and LFM3 teacher-eval files are not top-k distributions. This is a local working-tree audit only, not a claim about W680 inaccessible volumes or other private mounts.

## Pass 12 — 2026-11-16
- Opened and saved official implementation evidence S024–S031: Hugging Face TRL GOLD docs/paper index/source; NVIDIA NeMo RL X-Token docs, repo, releases, and a concrete feature issue; plus TRL byte-offset alignment CI. Round widened ecosystem breadth across package/topic/community terms; official primary pages confirm GOLD is experimental and byte-span/model-logit based, X-Token is available off-policy through sparse projection, and shipped matrix is frozen. NeMo RL repo is Apache-2.0 and v0.8.0 released 2026-11-06; issue #2545 documents a separate same-tokenizer off-policy request. These make upstream implementation options more credible, but none is a static cached-top-32 prefix conditional mapper.
- This strengthens the interim choice to retain `span_rows` for production until valid teacher-specific caches and quality evidence exist; no adoption claim about downstream quality. Search saturation remains unmet; these fresh implementation/release details changed deployment evidence.
- Current narrow tests: `python3 -m unittest test_xkd_mapping -v` — 4 passed; `py_compile` for mapping, measure and tests passed; `SOURCES.tsv`/`SEARCHES.tsv` parsed with consistent tab columns; `git diff --check` passed.
- Still missing: top-32 caches for Qwen3.6/Ling/Mellum, exhaustive research saturation/final Web milestones, branch/commit, and t-train.20 comment.

## Pass 13 — 2026-11-16
- Deepened implementation check for the TRL GOLD shortlist: opened/saved official license, current release page, and two GitHub user/maintainer issues (S032–S035). TRL is Apache-2.0; v1.18.0 released Nov 13, 2026. GOLD is documented experimental. Issue #4393 reported incremental decode errors on split multibyte characters and repeated-decode cost; an offset-based correction was linked to merged PR/CI evidence. Issue #4562 documents why shared-vocab token KL cannot be retrofitted to GKD/MiniLLM and why maintainers direct cross-tokenizer users to GOLD/ULD.
- This strengthens implementation maturity and caveat evidence, while confirming GOLD is an online/full-logit span method, not cache-only. Query set and opened pages are logged; source records now cover S021–S035 (15 newly opened URLs). Saturation is not met: release/issue evidence changed deployment understanding.
- No change to empirical recommendation or numeric measurements. Need the missing three teacher top-32 files to complete the requested per-teacher alternative-rule measurements; source saturation/final Web rounds, milestones, integration/commit remain incomplete.

## Pass 14 — 2026-11-16
- New primary sources S036–S039: BPM full paper; ESCD event-set completion; CAST credit alignment; ICLR 2026 recursive BPE likelihood scoring. BPM and ESCD formalize compatible completion/prefix cases but require rollout/context-specific teacher or student probability evaluation; neither extends the current static top-32 mapper directly. CAST is advantage-credit redistribution, not a next-token map. Recursive BPE likelihood scoring is a serious smaller-vocabulary option only if teacher model scoring is available; fixed cached rows cannot supply it.
- These discoveries add distinct methods and implementation constraints; saturation remains false. Measurement is still Nemotron-only because no valid Qwen3.6/Ling/Mellum caches identified. No M1/M2 rounds or integration yet.

## Pass 15 — 2026-11-16
- Added an optional CPU measurement mode to `measure_xkd_top32.py` for the four teacher-closure student tokenizers at 4K/8K, alongside the existing mixed 4K/6K/8K set; `span_rows` implementation remains unchanged. An 11-tokenizer, 30-valid-row smoke run passed, covering all closure paths. Full cache measurement is running under local session 92941; no results claimed until it exits and output is checked.
- Re-audited W680 `cap41/experiments/teacher_transfer_v1`: the discovered 2026-11-01 LFM Ultra16K adaptive-top-k scorecard is analytical first-hop data with explicit no multi-token likelihood; project JSONLs are only a 10-prompt screen and curriculum text, not named-arm top-32. This cannot substitute for Qwen3.6/Ling/Mellum cache. Targeted four-query web round found existing likelihood-scoring and BPM sources, but no new cache-compatible candidate.
- Search round continuation opened and saved S040–S041: CDM and MultiLevelOT are additional primary cross-tokenizer candidates. Both use context/sequence distributions and model scoring; neither maps a cached single-row top-32 into exact interior-prefix conditionals. The method table now includes both, so topic 1 remains unsaturated.


## Pass 16 — 2026-11-16
- Opened and saved primary source S042, DVLM (arXiv:2609.33816), a 2026 cross-tokenizer OPD approach for large vocabulary mismatch. Its parallel-tokenized inputs and hybrid-prefix attention re-tokenize student tokens into teacher-token groups, then a trained student-vocabulary head produces aligned logits. This is the first surfaced 2026 method handling this setting at the output-space level, but it requires the teacher backbone and head training; it cannot be applied to the current sparse top-32 cache. Method row and source notes added.
- Research still unsaturated: current source count 22; no eligible Qwen3.6/Ling/Mellum caches; final Web milestones/integration remain outstanding. Nemotron closure profile process session 92941 remains active at high CPU/RSS with zero-byte output after ~13 min; preserve and await rather than restart.


## Pass 17 — 2026-11-16
- Added primary X-Token paper (S043) and official NeMo-RL implementation docs (S045): sparse lexical projection plus aligned chunk-level KL supports multi-token student mappings. It is the strongest practical full-logit candidate found so far; requires aligned model logits and is not a substitute for the static top-32 cache mapper. Per-teacher objective can differ (P-KL vs H-KL), so no universal rule should be assumed. Added ACL Sparse Logit Sampling (S044) as a top-K caveat: transferred listed mass is not full-distribution calibration.
- Audited Nemotron closure run 92941: process remained live at ~99% CPU, RSS rose from 4.2 to 5.6 GB, input FD stayed at byte 1,607,969 (inside record 14), output stayed 0 bytes for >17 min; interrupt showed it was still in `target_summary`. Stopped unproductive run; preserved empty output as `XKD_NEMO_CLOSURES_V1.aborted-20261116.json`. Need redesign/benchmark closure profiling; existing base measurements remain intact.
- An 8-query discovery sweep surfaced leads (E-SCOT, X-Token repo, CSD/SeDi, BLD); snippets are not treated as opened evidence and need primary-source follow-up. Current opened-source count 25. Four-teacher top-32 cache remains absent; saturation, Web milestones and integration remain open.

## Pass 18 — 2026-11-16
- Replaced the 11-tokenizer full sweep with a bounded `--limit 14` smoke run; it completed in ~2 seconds, returned 14 valid records for each profile, and saved `XKD_NEMO_CLOSURES_SMOKE_14.json`. Closure 4K/8K outputs are now visible as a diagnostic only (all tested against Nemotron cache, not matched teacher data); summary added with N caveat. 6K per-teacher closure tokenizers are unavailable.
- Rechecked W680 current layout: `D:\w680` exists but `D:\w680\t52` does not; bounded recursive JSONL inventory under current `D:\w680` found only an unrelated code-sweep profiling JSONL. No requested Qwen3.6/Ling/Mellum teacher top-32 data found. The task's historical C:\w680 path and previous broader C/D/E audit remain unresolved, so keep cache discovery open.
- Full closure run was stopped as documented in Pass 17; no process remains. Main full Nemotron mixed-tokenizer result remains the only full-data alternative-rule comparison. Research topic 1 remains unsaturated and the four-teacher objective/M1-M2/integration remain incomplete.

## Pass 19 — 2026-11-16
- Opened and saved primary E-SCOT source S046 (ICML 2026). Character-span sparse transport and entropy weighting are useful for low-overlap alignment, but require contextual teacher/student distributions and cannot calculate exact interior-prefix conditionals from cached top-32. Candidate status confirmed, not a cache-rule replacement.
- New opened-source count 26. No requested Qwen3.6/Ling/Mellum caches surfaced in the W680 current workspace; the canonical path `D:\w680\t52` is absent, and the only bounded JSONL filename candidate was unrelated profiling output. Full task remains unsaturated and four-teacher dataset-constrained.

## Pass 20 — 2026-11-16
- Opened/saved BLD primary source S047 and BPM official repo/issues S048-S049. BLD's temporary byte head has principled prefix handling but demands approximate teacher byte probabilities and training; not static cache-only. BPM repository confirms Apache-2.0, two commits, 8×H200 reproduction, zero open issues; no independent user report found, so implementation maturity is limited evidence, not adoption proof. Both excluded from current CPU row mapper.
- Opened-source count 29. Topic coverage expanded; neither new candidate changes cache-only verdict. Broader saturation remains unmet; no matched top-32 caches for other three teachers, and final Web rounds/integration remain outstanding.

## Pass 21 — 2026-11-16
- Rechecked current W680 file-share inventory after finding a mapped R: drive: `R:\` exists but contains only `$RECYCLE.BIN`, `Recovery`, and `System Volume Information`; no research/cache directory surfaced. `C:\w680\t52` remains the only known source location and has 18 files; `D:\w680\t52` is absent and `D:\w680\t64-teacher19` is empty. This is bounded evidence, not proof about every inaccessible share/path. Qwen3.6/Ling/Mellum top-32 inputs remain unavailable in checked locations.
- No source-search round this pass; research saturation, M1/M2, all-teacher measurements and integration remain open. Next: search additional authorized NVM/W680 data roots or identify the upstream producer for Qwen/Ling/Mellum cache rows; preserve Nemo-only data boundary meanwhile.

## Pass 22 — 2026-11-16
- Searched Tensor64-Private's broader working tree for teacher top-k artifacts. Found an adjacent existing bakeoff corpus with per-position top-64 dumps for Qwen3.5-35B (10,279 positions), Qwen3.5-0.8B (10,279), and Nemotron3.5 Lightning 30B (10,261) under `training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/bakeoff/`. Metadata confirms different Qwen generation/models and a different fixed window population; it contains no Qwen3.6, Ling, or Mellum dump. These are not substitutes for the requested T52 answer rows, so no conflated measurement added.
- This does reveal a plausible optional transferability check for a later pass, but required priority remains obtaining correctly identified teacher rows/cache producer. Four-teacher objective remains unmet; no web sources or saturation this pass.

## Pass 23 — 2026-11-16
- New six-query discovery/depth round opened and saved CSD primary paper S050 and official NVIDIA NeMo RL CSD PR S051. CSD advances the prefix-handling comparison: multi-token chunks fix observed prefixes, vary last-token completions, chain-rule score them, and preserve excluded mass in REST. Its official PR describes top-K IPC K=128 with exact normalizer and forced realized labels, but remains open/unmerged at access; multi-teacher recipe lacks GPU validation. This is relevant beyond the previous generic CSD table entry, but still requires contextual model/student probabilities and is not an offline transform of one fixed top-32 row.
- Round queries are logged in SEARCHES.tsv; total opened-source rows now 34. Topic 1 remains unsaturated (fresh implementation evidence changes feasibility detail); no final web milestone or integration.

## Pass 24 — 2026-11-16
- Expanded read-only W680 cache discovery to all current `C:\w680` experiment roots except the `t64` virtual environment. `t52` has `nemo_gen/items.jsonl` and `t55_nemo/items.jsonl`; the latter is only 37,109 bytes and its row schema is scalar likelihood metrics (`own_nats`, `mis_nats`, student values), not teacher top-k probabilities. Other discovered named-file matches under cap41 are code/model metadata, and think_gen files are Nemotron outputs. No Qwen3.6/Ling/Mellum top-k cache surfaced.
- Also searched `/Volumes/NVM/Research` index/readme and existing web-run synthesis; no relevant prior canonical survey found. `bd memories` returned no matching memory. The only valid teacher top-32 input remains Nemotron `nemo_gen/items.jsonl`; data scope stays bounded to checked roots. Four-teacher measurement incomplete.

## Pass 25 — 2026-11-16
- Fresh five-query round opened/saved ESCD primary paper S055-S056. ESCD materially clarifies the interior-prefix alternative: it aggregates teacher event mass and supervises the sum over all byte-valid student completions at the visited child, intentionally avoiding an arbitrary split among those child tokens. This is complementary to a per-token soft target, not a rule with teacher target entropy, and requires student probabilities/trajectory; code was stated forthcoming. Updated the method table accordingly.
- Revisited `SMALL_VOCAB_V1` implementation: it evaluates teacher-tokenizer boundary geometry from tokenizers and source texts, not teacher logits/top-k. Local path list confirms only Nemo answer top-32 plus review/answer text; the extra W680 `t55_nemo` is scalar likelihood metrics. No Qwen3.6/Ling/Mellum distribution cache identified. Corpus now has 36 source rows; topic 1 still unsaturated.

## Pass 26 — 2026-11-16
- Opened SimCT primary full text (S057) after five-query discovery; it formalizes short shared multi-token continuation events, expanding beyond common-token support but requires contextual teacher/student rollout likelihoods. This reinforces the conclusion that prefix-aware continuation supervision cannot be reconstructed from the existing single-row cache.
- One new primary source; no new static cache-only method or teacher cache surfaced. Topic 1 remains unsaturated; Qwen3.6/Ling/Mellum distributions, all-topic saturation, M1/M2, and integration remain open.

## Milestones
- [fired 2026-11-16] /Volumes/NVM/AI_Agent_Runtime/web-runs/queue/t64/65-t64-tok-xkd-draft.md (M1 Extra High). Draft queued at partial first-pass coverage; 57 source IDs available at queue time. Integrator message and Beads comment sent. M1 reply/gaps not yet reviewed.

## Pass 27 — 2026-11-16
- Revalidated active native goal, task and inbox; no new Agent Mail. Repeated bounded private-cache filename scan surfaced no matched Qwen3.6/Ling/Mellum top-32 rows; adjacent top-64 dumps are Qwen3.5/Nemotron3.5 and remain ineligible. WRX80 wrapper failed because local `pwsh` is unavailable; no cache conclusion based on that failed invocation.
- Fired M1 Extra High at partial first-pass coverage; queued `/Volumes/NVM/AI_Agent_Runtime/web-runs/queue/t64/65-t64-tok-xkd-draft.md`, sent tensor64-lead summary and commented on t-train.20. SOURCES.tsv has 57 source IDs available at queue time excluding header. M1 review not yet received. Topic 1 unsaturated; four-teacher data, M2, commit and integration remain open.

## Pass 29 — 2026-11-16
- Expanded cross-tokenizer OPD coverage with primary DPCA paper, official repository and code, and its open user issue (S062-S065; 45 opened-source rows total). DPCA primary paper defines minimal synchronized chunks and semantic-prior-proportional credit; inspected repo code instead divides the summed teacher chunk logprob uniformly among student tokens. This paper/code mismatch plus an open 1024-vs-4096 PPO tensor-shape issue materially lowers confidence in the current public implementation, but does not change the conclusion that it requires rollouts/model scoring, not static top-32 mapping.
- Also reviewed 2026 byte-logit conversion paper and the verl-omni OPD RFC (S058-S061): exact End-Of-Token byte logits are a candidate only for a 256-byte student and full teacher support; not the requested fixed BPE tokenizer. RFC-reported DPCA/BPM/SimCT/GOLD claims remain classified as reported unless supported by their primary papers/code.
- Current source discovery continues; topic 1 remains unsaturated, Qwen3.6/Ling/Mellum measurements and M1 reply are outstanding. No model training or GPU work run.

M1 count correction — 2026-11-16: queue-time count was 57 source IDs S001-S057 (not the 37 repo S021+ rows); current full corpus is 65 IDs S001-S065. D source corpus synced and corrected via Agent Mail + t-train.20 comment; M1 review remains pending.

## Pass 30 — 2026-11-16
- Ran five-query discovery round spanning ALM, ULD, DSKD, MinED/byte-span and 2025–26 prefix-aware methods; opened and saved four primary records S066–S069. ALM and DSKD require contextual chunk/hidden-state methods; DWA-KD adds 2026 entropy weighting and time-warped alignment. BPM explicitly handles student tokens interior to teacher-token byte strings through conditional prefix marginals and spanning-token corrections, but is on-policy/contextual and cannot be reconstructed fully from isolated top-32 rows.
- Search round yielded at least one materially relevant new candidate (BPM) and a new method family (DWA-KD), so Topic 1 remains unsaturated; two consecutive no-change passes have not occurred. Qwen3.6/Ling/Mellum caches remain open. Native goal stays active; no M2/integration.

## Pass 31 — 2026-11-16
- Ran a fresh five-query round focused on ULD, MinED/ALM implementations, prefix cases and 2025 methods. Opened/saved primary ULD and MultiLevelOT papers, official tokenkit README and CDM Findings ACL paper (S070-S073), advancing the required method coverage. ULD transfers rank distribution rather than explicit token identity/prefix mass; MultiLevelOT matches contextual token/sequence distributions; CDM uses contextual span and dynamic vocab mapping. None yet provides an offline mass-preserving prefix map from truncated teacher top-32.
- New candidate evidence changes/clarifies the method table, so Topic 1 remains unsaturated; latest consecutive passes are not no-change. No teacher cache source surfaced in this web round; missing Qwen3.6/Ling/Mellum measurements remain the top actionable gap.

## Pass 32 — 2026-11-16
- Five-query discovery/depth round found and opened four directly relevant primary 2026 methods: recursive-BPE cross-tokenizer likelihood scoring (ICLR), E-SCOT (ICML), X-Token v2 and ESCD (S074-S077). Likelihood scoring has explicit arbitrary/subset student-vocab handling and is the strongest new small-vocab candidate, but it scores sequences from model evaluations rather than remapping cached top-32. X-Token projection merits code audit; ESCD confirms explicit prefix completion-set handling.
- New relevant candidates materially advance/alter method coverage; topic 1 remains unsaturated. Missing three teacher top-32 sets remain decisive for measurement completion.

## Pass 33 — 2026-11-16
- Continued implementation-depth follow-up: opened NeMo RL X-Token off-policy guide and official cross-tokenizer-scoring repo (S078-S079). X-Token guide reveals reverse projection direction (student→teacher) with CUDA IPC/full teacher logits and top-k pruning, not static teacher-top32→student target conversion; recursive-BPE scorer's official repo is early (2 commits, 2 stars, no releases) and examples are model/CUDA workflows. No direct static cache alternative identified.
- This implementation evidence materially clarifies feasibility/maturity, so no saturation. Missing three teacher top-32 distributions still prevents requested measured per-teacher comparison.

## Pass 34 — 2026-11-16
- Five-query current-method round surfaced ACTD (EMNLP 2026), preference-specific CTPD, and newly expanded CSD evidence. Opened/saved ACTD and CSD primary records (S080-S081). ACTD adds anchor/residual regularization and multi-teacher alignment but no explicit byte-prefix map in the abstract. CSD fixes prefixes, scores alternative completions by chain rule, and reports top-k ablations on other models; still cannot derive needed conditionals from our cached top-32.
- The candidate landscape is still yielding relevant updates; no saturation. Need audited source corpus breadth, target teacher files and final round milestones remain outstanding.
