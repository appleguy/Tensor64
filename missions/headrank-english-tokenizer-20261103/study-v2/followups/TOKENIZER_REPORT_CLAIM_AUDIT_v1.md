# Tokenizer REPORT + QUALITY_PLAN claim audit v1 (SCO-652)

Claim-by-claim red-team ledger for `study-v2/tokenizer/REPORT.md` (113 lines) and
`study-v2/tokenizer/QUALITY_PLAN.md` (71 lines). Evidence classes per mission HANDOFF:
PHYS (N64 measurement), SIM (Tick), HOST (CPU measurement on Mac/WRX), ANALYTIC (arithmetic).
Audit date: 2026-11-04. Read-only audit; `REPORT.md` and `QUALITY_PLAN.md` untouched.

**Bottom line: 0 MISMATCH.** Every quantitative number in both documents traces to a JSON key,
script line, or pinned file and matches to the printed precision. Findings are 2 UNSOURCED
observational timing values and 1 minor heading mislabel. All claims that SCO-636/637/638
build on are SOURCED.

## 1. Claim ledger

Stated class is the class the document itself assigns (or implies from section context).
Status: SOURCED (traceable + matching), MISMATCH (value differs), UNSOURCED (no record),
MISLABELED (wrong class/wording). `AR` = aggregate_results.json.

| # | doc:line | claim (≤25 words) | stated class | correct class | source | status |
|---|---|---|---|---|---|---|
| 1 | REPORT.md:3 | Keep provisional rank-128/16K model | recommendation | — | STATUS.json `.recommendation` | SOURCED |
| 2 | REPORT.md:7 | Architecture reference is commit 40dbdaf4 | ANALYTIC | ANALYTIC | AR `.source_commit` | SOURCED |
| 3 | REPORT.md:9 | Private input 14,808,685 bytes, SHA 33047ee5… | — | HOST | AR `.corpus_manifest.source_bytes/.source_sha256`; live shasum | SOURCED |
| 4 | REPORT.md:9 | Input contains 3,370 dialogues | — | HOST | AR `.corpus_manifest.corpus_boundaries.source_dialogues` | SOURCED |
| 5 | REPORT.md:9 | Upstream revision f73fe857…; parent TRAIN hash af326a26… (declared, not recomputed) | declared | ANALYTIC | AR `.declared_parent_revision/.declared_parent_train_sha256`; `.parent_train_hash_recomputed:false` | SOURCED |
| 6 | REPORT.md:11 | Fit uses 8,426 assistant messages / 11,798,376 bytes from two strata | — | HOST | AR `.train_assistant` (8040+386=8426) | SOURCED |
| 7 | REPORT.md:11 | Assistant DEV 444/153,850; user DEV 439/101,662 | — | HOST | AR `.dev_assistant`, `.dev_user` | SOURCED |
| 8 | REPORT.md:11 | 47 unsupported/reserved user messages excluded | — | HOST | AR `.corpus_boundaries.rejected.user_unsupported_or_reserved` | SOURCED |
| 9 | REPORT.md:13 | Manifest SHAs 537865bf… / b7ebd420… / cab161ef… | — | ANALYTIC | AR `.train_assistant/.dev_assistant/.dev_user.length_prefixed_records_sha256` | SOURCED |
| 10 | REPORT.md:13 | Zero exact train messages matched dev guard; no semantic dedup | — | HOST | AR `.corpus_boundaries` (0; "NOT PERFORMED") | SOURCED |
| 11 | REPORT.md:19-26 | Compression table: 8 candidates × 7 numeric columns | HOST | HOST | AR `.results[].dev_assistant/.dev_user/.word_tail.unseen` (all 56 values match) | SOURCED |
| 12 | REPORT.md:30 | new16K improves assistant bytes/token 11.74% vs Lightning, 13.77% vs Mellum | HOST | HOST | AR `.results[4]/[0]/[1].dev_assistant.bytes_per_token`; package_results.py:65 | SOURCED |
| 13 | REPORT.md:30 | Native12K also improves pooled compression | HOST | HOST | pooled arithmetic from AR tokens+bytes (4.3632 vs 4.1836) | SOURCED |
| 14 | REPORT.md:30 | new16K unseen-word decomposition worse than both baselines | HOST | HOST | AR `.word_tail.unseen.mean_isolated_tokens_per_word` 3.464 vs 3.319/3.243 | SOURCED |
| 15 | REPORT.md:36-43 | Cost table: 8 candidates × 7 columns (JSON/decoder/assets/rates) | HOST | HOST | AR `.results[].tokenizer_json_bytes/.assets/.host_timing` (all 56 values match) | SOURCED |
| 16 | REPORT.md:45 | Timings used 356 messages / 131,388 bytes, 1 warm-up, median of 5 | HOST | HOST | AR `.host_timing.messages/.original_bytes/.warmup_repetitions/.timing_repetitions` | SOURCED |
| 17 | REPORT.md:45 | CPU only on Scotts-Mac-Pro.local, Python 3.12.16, tokenizers 0.22.1 | HOST | HOST | AR `.host_timing.host`, `.corpus_manifest.python/.tokenizers` | SOURCED |
| 18 | REPORT.md:45 | TOKENIZERS_PARALLELISM=false, RAYON_NUM_THREADS=2 | HOST | HOST | study.py:5-6 (`os.environ.setdefault`) | SOURCED |
| 19 | REPORT.md:45 | Run used `nice -n 10` | HOST | HOST | doc text + package_results.py:71 literal only; no JSON key | UNSOURCED |
| 20 | REPORT.md:45 | Native fitting ≈16–29 s per candidate | HOST | HOST | AR `.results[].fit_seconds` (15.80–28.54; "approximately" covers) | SOURCED |
| 21 | REPORT.md:45 | Full fit/eval/replay took 472.78 seconds | HOST | HOST | hardcoded package_results.py:71 literal; no JSON key records it | UNSOURCED |
| 22 | REPORT.md:47 | Asset formulas: offsets 4(V+1); merge_order 6(V−107); base_ids 256; lookup 4·pow2≥2(V−107) | ANALYTIC | ANALYTIC | AR `.results[].assets.files.*.bytes` (verified at 8K/12K/16K/24K/32K) | SOURCED |
| 23 | REPORT.md:49 | cap48: max piece 47, saves 118 binary bytes, 2 assistant DEV tokens | HOST | HOST | AR `.results[7].assets`; 418691−418573=118; 32915−32913=2 | SOURCED |
| 24 | REPORT.md:49 | cap48 synthetic results match uncapped16K | HOST | HOST | AR `.results[4]/[7].synthetic_probes` identical | SOURCED |
| 25 | REPORT.md:49 | Uncapped max pieces 34/60/68/73/82 bytes across 8/12/16/24/32K | HOST | HOST | AR `.results[].assets.noncontrol_piece_length_bytes.max` | SOURCED |
| 26 | REPORT.md:53 | Six new candidates passed 53 native boundary cases | HOST | HOST | AR `.results[].boundary_tests.cases=53`, `failures:[]` | SOURCED |
| 27 | REPORT.md:53 | Reconstruction on 158 fixtures / 35,904 bytes; every Rust ID matched; 14 rejections | HOST | HOST | AR `.binary_validation.results[]` (fixtures, ids_match_Rust_tokenizers, rejections) | SOURCED |
| 28 | REPORT.md:53 | Second independent 16K fit byte-identical | HOST | HOST | run01/determinism.json `byte_identical:true` (SHA dd5f27c2…) | SOURCED |
| 29 | REPORT.md:55 | Successful lookup averages 19.3–34.4 probes, maxima 278–620 | HOST | HOST | AR `.binary_validation.results[].lookup_mean_probes/.lookup_max_probes`; verify_exports.py:38-43 counts successful lookups only | SOURCED |
| 30 | REPORT.md:57 | Lazy heap peaked 2,047 entries / 2,048 input bytes / 3,070 pushes | HOST | HOST | AR `.binary_validation.results[].maximum_heap_entries/.maximum_input_bytes/.max_total_heap_pushes` | SOURCED |
| 31 | REPORT.md:57 | At most B−1 merges, 3(B−1) pushes; C-layout ceiling 84B−72; 171,960 at B=2,048 | ANALYTIC | ANALYTIC | arithmetic (12B + 72(B−1) = 84B−72; 84×2048−72=171,960) | SOURCED |
| 32 | REPORT.md:63 | 26 authored cases / 2,197 bytes not used for fit | HOST | HOST | AR `.results[].synthetic_probes.messages/.original_bytes` | SOURCED |
| 33 | REPORT.md:67-74 | Synthetic table: 9 categories × 8 candidates | HOST | HOST | AR `.results[].synthetic_probes` incl. `.by_source.dialogue` (all 72 values match) | SOURCED |
| 34 | REPORT.md:82 | Break-even BPT: 12K −0.8449%, 24K +1.69489%, 32K +3.38473% | SIM | SIM | AR `.SIM_scenarios[].same_body_rank128_BPT_break_even_percent` | SOURCED |
| 35 | REPORT.md:78 | Heading "SIM-only final-text throughput sensitivity" | SIM | HOST+SIM | ratios = HOST compression ÷ (1+threshold) combined with SIM scenarios; body line 82 self-corrects ("combination of HOST and SIM") | MISLABELED (minor, heading only) |
| 36 | REPORT.md:86-90 | Proxy table 1.0710x…1.2385x | SIM | SIM | AR `.SIM_scenarios[].proxy_bytes_per_second_ratio` (all 10 match); formula package_results.py:27 | SOURCED |
| 37 | REPORT.md:92 | 32K same-body accounting 8,421,872 B > 8,388,608 physical > 8,357,228 stretch | ANALYTIC | ANALYTIC | study-v2/DECISION.md:86; HANDOFF.md:17; arithmetic ✓ | SOURCED |
| 38 | REPORT.md:96 | 98 allowed bytes, nine native IDs, learned merges V−107 = 16,277 at 16K | ANALYTIC | ANALYTIC | candidate_abi_v1.json `.base_symbols/.native_controls`; AR `.results[4].assets` consistent | SOURCED |
| 39 | REPORT.md:96 | Policy's eight-control example illustrative; candidate uses nine | ANALYTIC | ANALYTIC | tokenizer_lab_v1/OWNER_ASCII_ONLY_STUDENT_POLICY_20261103.md:8 (8 controls → 16,278) | SOURCED |
| 40 | REPORT.md:106-113 | Tokenizer SHA-256 table (8 candidates) | ANALYTIC | ANALYTIC | AR `.results[].tokenizer_sha256`; STATUS.json | SOURCED |
| 41 | QUALITY_PLAN.md:3 | CPU-only HOST experiments completed; no GPU launch, ABI rewrite, or promotion | — | HOST | STATUS.json `.status`; AR `.PHYS:"NOT RUN"`, `.student_training:"NOT RUN"` | SOURCED |
| 42 | QUALITY_PLAN.md:7 | Use committed architecture decision at 40dbdaf4 | ANALYTIC | ANALYTIC | AR `.source_commit` | SOURCED |
| 43 | QUALITY_PLAN.md:7 | Lightning 16K b6f63c50… distinct from Mellum 16K cd8250ba… | ANALYTIC | ANALYTIC | STATUS.json; AR `.corpus_manifest.baseline_sha256`; live shasum of Lightning file | SOURCED |
| 44 | QUALITY_PLAN.md:9 | Compare untied rank 128 vs 192, identical tokenizer; no GPU used so far | recommendation | — | AR `.student_training:"NOT RUN"` consistent | SOURCED |
| 45 | QUALITY_PLAN.md:11 | Admit 24K only with lifetime memory feasibility; 32K same-body exceeds RDRAM | SIM | SIM | AR `.SIM_scenarios[6/7].memory_qualification` | SOURCED |
| 46 | QUALITY_PLAN.md:15 | 3,370 dialogues; 8,426/11,798,376; 444/153,850; 439/101,662; 47 excluded; zero dupes | — | HOST | AR `.corpus_manifest` (all match) | SOURCED |
| 47 | QUALITY_PLAN.md:27 | candidate_abi_v1.json covers 98 ordinary bytes, nine native controls | ANALYTIC | ANALYTIC | candidate_abi_v1.json `.base_symbols/.native_controls/.allowed_bytes` (3+95=98) | SOURCED |
| 48 | QUALITY_PLAN.md:39 | Current export correctness-checked but collision-heavy; poorly mixes left token ID | HOST | HOST | candidate_abi_v1.json `.hash_index`; AR probe stats; verify_exports.py:38-43 | SOURCED |
| 49 | QUALITY_PLAN.md:53 | 8,357,228-byte stretch and 8,388,608-byte RDRAM are distinct limits | ANALYTIC | ANALYTIC | HANDOFF.md:17 | SOURCED |
| 50 | QUALITY_PLAN.md:55 | Encoder estimate 84*B−72; 171,960 at B=2,048; ANALYTIC, not measured firmware | ANALYTIC | ANALYTIC | arithmetic; label explicitly ANALYTIC ✓ | SOURCED |
| 51 | QUALITY_PLAN.md:59 | HOST compression + Tick scenarios is HOST-plus-SIM, not physical | SIM | HOST+SIM | AR `.SIM_scenarios[].not_actual_generated_text_throughput:true`; `.PHYS:"NOT RUN"` | SOURCED |
| 52 | QUALITY_PLAN.md:67 | Python 3.12.16 / tokenizers 0.22.1; source SHA 33047ee5… | HOST | HOST | AR `.corpus_manifest.python/.tokenizers/.source_sha256`; live shasum | SOURCED |
| 53 | QUALITY_PLAN.md:69 | Sweep fits 8K/12K/16K/24K/32K + 16K capped; repeats uncapped 16K | — | HOST | study.py:278 sweep list; run01/determinism.json replay | SOURCED |
| 54 | QUALITY_PLAN.md:71 | Timing values observational, need not be bit-identical on replay | — | HOST | class label consistent with rows 19/21 findings | SOURCED |

## 2. MISMATCH details

**None.** No doc value differs from its source. Two near-misses, both within the documents'
own stated tolerances:

- Row 20: doc says "approximately 16–29 seconds per candidate"; JSON `fit_seconds` are
  15.80 / 16.40 / 16.91 / 28.54 / 17.64 / 17.53 s (range 15.8–28.5). "Approximately" covers it.
- Row 35: section heading says "SIM-only" but the ratios combine HOST compression measurements
  with SIM break-even thresholds; the body text (REPORT.md:82) correctly states "It is a
  combination of HOST and SIM, not measured generated English bytes/second." No downstream
  number is affected; the heading could be renamed "HOST+SIM" in a future revision.

## 3. Claims that SCO-636, SCO-637 and SCO-638 depend on

- **SCO-638 (r128 vs r192 prereg):**
  - Retain rank128/16K incumbent — REPORT.md:98, QUALITY_PLAN.md:9 — SOURCED (row 1, 44).
  - Qualify 128-vs-192 first at identical tokenizer/model/data identity — REPORT.md:92,98 —
    SOURCED (rows 37, 40).
  - 32K same-body infeasible (>RDRAM) — REPORT.md:92 — SOURCED (row 37).
  - Tokenizer artifact identities (Lightning b6f63c50…, Mellum cd8250ba…) — REPORT.md:106-113 —
    SOURCED (rows 40, 43; Lightning file verified live by shasum).
- **SCO-636 / SCO-637 (native 12K/16K tokenizer panels):**
  - Native 12K/16K compression rows — REPORT.md:22-23 — SOURCED (rows 11, 13).
  - Synthetic regressions (names, prose, dialogue, factual, Markdown) prevent an English-quality
    claim — REPORT.md:76 — SOURCED (rows 33, 14).
  - candidate_abi_v1.json: 98 bytes, nine controls, V−107 merges — REPORT.md:96 —
    SOURCED (rows 38, 39, 47).
  - Correctness: 53 boundary cases, 158-fixture reconstruction, byte-identical replay —
    REPORT.md:53 — SOURCED (rows 26, 27, 28).
  - Provisional hash index needs a new optimized qualified version — REPORT.md:55,
    QUALITY_PLAN.md:39 — SOURCED (rows 29, 48).
  - No trained-quality or physical-throughput winner exists — REPORT.md:98 — SOURCED
    (AR `.PHYS:"NOT RUN"`, `.student_training:"NOT RUN"`, row 41).

## 4. SHA-256

Documents under audit:

```
4cb10ad52f2a4f812f4081f81099a8ba6bf855d62957a120e7ade9ea15d1ac46  REPORT.md
69463571e3475721aed5645b99ce74cf1aa4a28338ea345c3f08b9efb9ee2d12  QUALITY_PLAN.md
```

Cited source files (study-v2/tokenizer/ unless noted):

```
17d71acfe094f485da4ff6ac5c27f05c7c8e5304cc7918c09ee99fc0e5b85804  aggregate_results.json
8f0dc599cbb0609deb9ab1689c03f3959a0eb05c9c17e5f91b03572c7aea8355  STATUS.json
3ac45821afe671c4e5be15ce0ae337e8335724cc543ab6b4c7f786308dfd8750  candidate_abi_v1.json
0332f0960f8fcc5ab79f049c214dad4a0830cc77127c7853d913912de127c839  study.py
2d73f841f08389f45735e51e6d6b5015c5d73d98e0633e0bad86628745b81537  measure_existing.py
f7d7fa6e48d47b523f19698a136ec1576d828c0cd0d3b09058e9006b61ee9d14  package_results.py
2add5406156596dc514b70c8a150fc764c86bf2361e3ef34175a8d61dd810d82  verify_exports.py
f24267f3c3d5aeba157391fc423f78602d6c5e703fdb7dc594a27c1f8adb665c  index-v2/REPORT.md
ba5067b84bb8db040dcd55e0339a144cf3e680524db153e1c81f1fe8969fa0a5  ../DECISION.md
0432d120f9a308a0ac2faa73cc568259472e523bbe07854fe0acb6ff1acc97f2  ../../HANDOFF.md
```

Cited private/external evidence:

```
ef43b3fed8a8fce4aeddc01950982da8c1afb748d9a4c05a5c61efd2cc6872f7  run01/determinism.json
33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94  plain_ascii_core_CANDIDATE_ONLY.jsonl (live-verified)
b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98  Lightning baseline tokenizer (live-verified)
d17db5aa6170f8eec6204e33976500ad8c1129a829b1b55e261d98d28cbbd0bf  OWNER_ASCII_ONLY_STUDENT_POLICY_20261103.md
```

## 5. Acceptance checks (run 2026-11-04)

```
$ rg -c 'REPORT\.md:[0-9]+|QUALITY_PLAN\.md:[0-9]+' TOKENIZER_REPORT_CLAIM_AUDIT_v1.md
54
```

(≥30 required; 54 doc:line references present.)

```
$ rg -c '\| SOURCED ' TOKENIZER_REPORT_CLAIM_AUDIT_v1.md   → 51
$ rg -c '\| UNSOURCED ' TOKENIZER_REPORT_CLAIM_AUDIT_v1.md → 2
$ rg -c '\| MISLABELED' TOKENIZER_REPORT_CLAIM_AUDIT_v1.md → 1
$ rg -c '\| MISMATCH'   TOKENIZER_REPORT_CLAIM_AUDIT_v1.md → 0
Final status counts: SOURCED 51, UNSOURCED 2, MISLABELED 1, MISMATCH 0 (total 54 rows).
```

### Five SOURCED rows spot-checked by command

```
$ jq '.results[] | select(.name=="english_ascii_16384_uncapped") |
  {tokens:.dev_assistant.tokens, bpt:.dev_assistant.bytes_per_token,
   sb:.dev_assistant.single_byte_piece_token_fraction}' aggregate_results.json
{"tokens":32915,"bpt":4.674160716998329,"sb":0.13264469087042383}
  → row 11 (doc: 32,915 / 4.674161 / 13.264%) ✓

$ jq '.results[] | select(.name=="english_ascii_16384_cap48") |
  {all:.assets.all_assets_bytes, dec:.assets.decoder_bytes, maxpiece:.assets.noncontrol_piece_length_bytes.max}' aggregate_results.json
{"all":418573,"dec":189583,"maxpiece":47}
  → row 23 (doc: 418,573 / 189,583 / 47; saves 418691−418573=118) ✓

$ jq '[.binary_validation.results[].lookup_mean_probes] | {min:min, max:max},
      [.binary_validation.results[].lookup_max_probes] | {min:min, max:max}' aggregate_results.json
{"min":19.303012888925377,"max":34.398089464498945}
{"min":278,"max":620}
  → row 29 (doc: averages 19.3–34.4, maxima 278–620) ✓

$ sed -n '82p' REPORT.md | grep -o '12K -0.8449%\|24K +1.69489%\|32K +3.38473%'
12K -0.8449%
24K +1.69489%
32K +3.38473%
  → row 34; matches AR .SIM_scenarios[].same_body_rank128_BPT_break_even_percent ✓

$ sed -n '86p' study-v2/DECISION.md   # (from study-v2 dir: sed -n '86p' DECISION.md)
This moves the old 32K/r128 sensitivity from 8,159,728 B to **8,421,872 B**, which is 33,264 B above physical capacity.
  → row 37 (doc REPORT.md:92 "reaches 8,421,872 bytes"; 8,421,872−8,388,608=33,264) ✓
```

### Documents not edited

```
$ git show --stat HEAD   # after the scoped commit of this file only
```

REPORT.md and QUALITY_PLAN.md were not modified; only this new file is committed.
