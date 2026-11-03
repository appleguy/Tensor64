#!/usr/bin/env python3
"""Package aggregate HOST evidence only; never publish corpus rows or learned tokens."""
import hashlib,json,pathlib
ROOT=pathlib.Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
OUT=ROOT/'missions/headrank-english-tokenizer-20261103/study-v2/tokenizer'
PRIVATE=pathlib.Path('/Volumes/NVM/Tensor64-Private/working/training_panel/headrank_english_tokenizer_20261103_study_v2')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])
results=json.loads((PRIVATE/'run01/results.json').read_text())
results.insert(1,json.loads((PRIVATE/'Mellum2_existing16K.result.json').read_text()))
manifest=json.loads((PRIVATE/'run01/input_manifest.json').read_text())
validation=json.loads((PRIVATE/'export_validation.json').read_text())
for r in results:
 assert r['dev_assistant']['original_bytes']==153850 and r['dev_user']['original_bytes']==101662
 assert r['dev_assistant']['exact_roundtrip_failures']==0 and r['dev_user']['exact_roundtrip_failures']==0
pins=[]
for rel in ['run01/input_manifest.json','run01/results.json','run01/SHA256_MANIFEST.json','run01/determinism.json','Mellum2_existing16K.result.json','export_validation.json']:
 p=PRIVATE/rel;pins.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
for rel in ['study.py','measure_existing.py','verify_exports.py','package_results.py']:
 p=OUT/rel;pins.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
scenarios=[]
for r in results[2:]:
 v=r['vocab'];threshold={12288:-.8449,16384:0,24576:1.69489,32768:3.38473}.get(v)
 if threshold is not None:
  for baseline in results[:2]:
   scenarios.append({'candidate':r['name'],'baseline':baseline['name'],'evidence':'HOST compression times SIM token-throughput scenario','same_body_rank128_BPT_break_even_percent':threshold,'proxy_bytes_per_second_ratio':r['dev_assistant']['bytes_per_token']/baseline['dev_assistant']['bytes_per_token']/(1+threshold/100),'not_actual_generated_text_throughput':True,'memory_qualification':'32K historical sensitivity exceeds physical 8 MiB and owner stretch budget' if v==32768 else 'Requires integration with actual candidate lifetime memory audit'})
aggregate={'schema':'t64-headrank-english-tokenizer-study-v2-host-aggregate-v1','source_commit':'40dbdaf4','evidence':'HOST','data_admission':'candidate-only research; not representative or trained-quality lockbox','corpus_manifest':manifest,'results':results,'binary_validation':validation,'pins':pins,'SIM_scenarios':scenarios,'student_training':'NOT RUN','PHYS':'NOT RUN','active_ABI_changed':False}
dump(OUT/'aggregate_results.json',aggregate)
abi={'schema':'t64-english-ascii-bpe-candidate-abi-v1','status':'PROPOSED RESEARCH ONLY; active tokenizer ABI unchanged','allowed_bytes':[9,10,13]+list(range(32,127)),'unsupported_input':'fail closed before encoding; no normalization, transliteration, replacement, or silent deletion','native_control_ids':{n:i for i,n in enumerate(['bos','eos','eot','pad','system','user','assistant','think_start','think_end'])},'control_spelling':'<|t64_NAME|> with lowercase NAME; reserved spellings rejected in untrusted ordinary text','text_normalization':'none; preserve original allowed bytes including spaces, CR, LF and HT','pretokenization':'none beyond reversible byte-to-glyph representation in host training; BPE merges may span whitespace','token_id_width_bits':16,'base_symbols':98,'native_controls':9,'learned_merge_count':'V - 107','merge_record':'ordered BE uint16(left_id,right_id,result_id), rank is record index; choose lowest rank adjacent pair, break ties by leftmost byte position','decoder':'BE uint32 offsets[V+1] into raw ASCII pool; controls have empty text pieces and require state-machine semantics','base_map':'BE uint16[128], unsupported sentinel 65535','hash_index':'optional BE uint32 power-of-two array; ordinal+1 or zero empty; provisional collision-heavy index, not performance qualified','teacher_translation_weights':0,'teacher_id_map':'not an on-console requirement; any distillation-only mapping remains training metadata','ordinary_text_encoder':'must validate allowed bytes and reserved spellings first','structured_controls':'insert as native IDs by trusted role/state framing; never tokenizer substitutions for arbitrary teacher markers','output':'ordinary tokens emit allowed original bytes; control tokens update framing and stop/think state; hidden think/control bytes excluded from visible-text throughput','runtime_input_limit':'NOT FROZEN: propose bounded input and explicit error contract, then qualify measured firmware workspace','requires_new_candidate_version':['change in byte coverage','control IDs or meanings','normalization','merge order','token pieces','input-limit contract']}
dump(OUT/'candidate_abi_v1.json',abi)
short={'teacher_subset_16384':'Lightning subset 16K','mellum_selected_16384':'Mellum selected 16K','english_ascii_8192_uncapped':'Native 8K','english_ascii_12288_uncapped':'Native 12K','english_ascii_16384_uncapped':'Native 16K','english_ascii_24576_uncapped':'Native 24K','english_ascii_32768_uncapped':'Native 32K','english_ascii_16384_cap48':'Native 16K cap48'}
rows=[]
for r in results:
 d=r['dev_assistant'];rows.append([short[r['name']],f"{d['tokens']:,}",f"{d['bytes_per_token']:.6f}",f"{r['dev_user']['bytes_per_token']:.6f}",f"{d['sequence_tokens']['p95']:.2f}",d['sequence_tokens']['max'],f"{100*d['single_byte_piece_token_fraction']:.3f}%",f"{r['word_tail']['unseen']['mean_isolated_tokens_per_word']:.3f}"])
compression=table(['Candidate','Assistant tokens','Assistant bytes/token','User bytes/token','Assistant p95 length','Max length','Single-byte tokens','Unseen word fertility'],rows)
rows=[]
for r in results:
 a=r['assets'];t=r['host_timing'];rows.append([short[r['name']],f"{r['tokenizer_json_bytes']:,}",f"{a['decoder_bytes']:,}",f"{a['all_assets_bytes']:,}" if 'all_assets_bytes'in a else 'not exported',a['noncontrol_piece_length_bytes']['max'],f"{t['encode_MB_per_s']:.3f}",f"{t['decode_MB_per_s']:.3f}",f"{t['encode_including_python_guard_MB_per_s']:.3f}" if t['encode_including_python_guard_MB_per_s'] else 'n/a'])
cost=table(['Candidate','HOST JSON bytes','Decoder bytes','All binary assets','Max piece bytes','HOST encode MB/s','HOST decode MB/s','Encode + guard MB/s'],rows)
probe_keys=['prose','dialogue','factual_prompts','names','numbers','punctuation','markdown','long_tail','literal_teacher_markers']
probes=table(['Candidate']+probe_keys,[[short[r['name']]]+[f"{r['synthetic_probes']['by_source'][k]['bytes_per_token']:.3f}" for k in probe_keys] for r in results])
sha_table=table(['Candidate','Tokenizer SHA-256'],[[short[r['name']],r['tokenizer_sha256']] for r in results])
sim=table(['Candidate','Versus Lightning16K','Versus Mellum16K'],[[short[r['name']]]+[f"{next(x['proxy_bytes_per_second_ratio'] for x in scenarios if x['candidate']==r['name'] and x['baseline']==b['name']):.4f}x" for b in results[:2]] for r in results[2:] if r['vocab']!=8192])
report=f'''# English tokenizer study v2: bounded CPU evidence

Status: complete HOST tokenizer sweep; no student training or N64 measurements. Keep the provisional rank-128/16K model. No active tokenizer ABI, original evidence, lease, issue, hardware state, or existing live tokenizer file was changed. This is a source-pinned candidate investigation, not a model freeze.

## Sources and data boundary

The architecture reference is commit `40dbdaf4`, `docs/research_notes/2026-11-03_headrank_english_tokenizer_decision_space.md`, and its mission HANDOFF. Two distinct existing 16K tokenizers are retained: the historical Lightning/Nemotron subset pinned by the architecture work, and the current SCO-396 Mellum-selected candidate. Confusing their identities changes the apparent compression gain. Full source paths and hashes are in `aggregate_results.json`.

The private input is `plain_ascii_core_CANDIDATE_ONLY.jsonl`, 14,808,685 bytes, SHA-256 `33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94`, copied read-only from the existing WRX80 candidate area. It contains 3,370 dialogues derived from the declared TRAIN-only smol-smoltalk material. Upstream revision is `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`; declared parent TRAIN hash is `af326a261a35135b5125c453abdc9ecef95481c4e72c4757f356c3ea32adfb2e`. This run verified the candidate file hash, not the entire upstream parent file. The prior strata sample came from 12 spaced byte windows with 800 complete records per window; filtering then selected this ordinary-ASCII subset. This is a convenience sample, not a random or representative English corpus.

Fit uses only 8,426 assistant messages / 11,798,376 original bytes from smol-magpie-ultra-short and smol-contraints (the stored label's spelling). Development uses separate source families: openhermes-50k, everyday-conversations, explore-instruct-rewrite. The identical assistant development set has 444 messages / 153,850 bytes; user development has 439 messages / 101,662 bytes. All candidates receive the same exact original byte strings in the same order. Forty-seven unsupported or reserved user messages were excluded from every candidate's common comparison domain; this does not establish arbitrary-Unicode input coverage. No normalization changes the shared bytes.

Length-prefixed manifests pin TRAIN `537865bfcf067f72c5db3d5ef55a26dceb9af5ccbb46cecdeeb6eaa87ea24fc6`, assistant DEV `b7ebd42010d2b7ba9b3184e1dd9e95151ab500a102ea0451a8e28ef9550e68c1`, user DEV `cab161ef0b601a94b140feb2d8af36d5976912e25ba8e4de80fe11af4a1e1e16`. Zero exact training messages matched the development text removal guard. Semantic near-duplicate auditing was not performed. The existing baselines' original training exposure to these development strings is not certified. Candidate provenance does not substitute for rights, leakage or model-training admission. These results are development measurements, not a held-out model-quality claim.

## HOST compression and sequence lengths

{compression}

Bytes/token divides pooled original bytes by pooled ordinary-text tokens. Quantiles use linear interpolation across complete messages. Single-byte fraction counts emitted tokens whose decoded piece is one byte. Unseen word fertility is isolated encoding of the 699 case-folded ASCII word occurrences absent from the fit set; it is a diagnostic, not contextual span alignment. The full aggregates include source breakdowns, p50/p90/p95/p99/max, rare-token frequency, and unused IDs.

The new 16K uncapped tokenizer improves assistant bytes/token by {100*(results[4]['dev_assistant']['bytes_per_token']/results[0]['dev_assistant']['bytes_per_token']-1):.2f}% against Lightning and {100*(results[4]['dev_assistant']['bytes_per_token']/results[1]['dev_assistant']['bytes_per_token']-1):.2f}% against Mellum on this sample. Native12K also improves pooled compression. However, new16K unseen-word decomposition is worse than both baselines. Vocabulary growth improves mean compression while allocating more low-frequency tokens; none of this measures learned answer quality or bits per byte.

## HOST cost and concrete binary assets

{cost}

MB means 1,000,000 original bytes. Rust-tokenizers timings used the same 356 complete development-prefix messages / 131,388 bytes, one warm-up and median of five repetitions. The native Python input guard is separately charged in the last column. Runs used CPU only on Scotts-Mac-Pro.local, Python 3.12.16 and tokenizers 0.22.1, with `TOKENIZERS_PARALLELISM=false`, `RAYON_NUM_THREADS=2`, and `nice -n 10`. Shared-host noise makes small timing differences unqualified. Native fitting took approximately 16–29 seconds per candidate. The full fit, evaluation, frequency analysis and deterministic replay took 472.78 seconds. These rates are not N64 or cartridge performance.

Baseline decoder sizes are derived offset-table-plus-byte-pool sizes, not their complete production ROM layouts. Native assets were actually written and hashed: `decoder_offsets.u32be` = 4(V+1) bytes; `decoder_pool.bin` = observed byte pool; `merge_order.u16be` = 6(V-107); `ascii_base_ids.u16be` = 256; optional `merge_lookup.u32be` = 4 times the next power of two at least 2(V-107). Total native binary asset bytes include all five, with no translation weights. HOST JSON is not the console payload.

The 16K optional cap48 sensitivity yields an actual maximum piece of 47 bytes, saves 118 binary bytes, and changes assistant DEV by only two tokens. Its synthetic results match uncapped16K. This is a useful bounded-decoder candidate, not evidence that a 48-byte cap optimizes quality. The uncapped candidates require maximum pieces of 34/60/68/73/82 bytes across 8/12/16/24/32K.

## Correctness validation and unresolved runtime cost

All six new candidates passed 53 native boundary cases, all common assistant/user/synthetic round trips, and independent reconstruction from the binary assets on 158 fixtures / 35,904 bytes. The independent heap BPE encoder matched every Rust token ID; all 14 unsupported or reserved-input cases were rejected. Fixtures include all 98 allowed bytes, empty input, repeated text, whitespace, the synthetic probes, and bounded prefixes of real development messages. A second independent 16K fit produced a byte-identical tokenizer JSON. This is finite HOST evidence; firmware correctness and all-input equivalence remain gates.

The optional pair hash index is deliberately provisional and performs poorly: successful lookup averages range from 19.3 to 34.4 probes, maxima 278–620. Its low-bit multiplicative hash poorly mixes the packed left/right IDs. The Python reference encoder uses a dictionary and therefore does not benchmark the exported index's access cost. Correct lookup and compact size do not establish acceptable R4300 or cartridge latency. Replace/qualify the lookup design in a new version before deployment; preserve these original artifact hashes.

The observed lazy heap peaked at 2,047 entries for 2,048 input bytes and 3,070 total pushes. Do not use this observation as a universal bound. With B initial bytes, at most B-1 successful merges and at most 3(B-1) total candidate pushes bound a straightforward lazy-heap implementation. A proposed unoptimized C layout with byte input B, uint16 IDs 2B, two int32 links 8B, live flags B, and 24-byte heap records has a conservative workspace ceiling 84B-72 bytes, before allocator alignment, output arrays, control framing and table caches. At B=2,048 that is 171,960 bytes. An optimized compact layout could reduce it; only implemented allocation/lifetime measurements may reclaim that budget.

Cartridge placement keeps static tables out of resident model memory, but PI fetch/cache buffers, binary-search or hash probes, prompt scratch, output piece buffers and screen/serial output still consume resources. Pre-tokenization can release workspace before decode only if the real control flow and allocator prove non-overlap. Decoder offsets and byte-pool access remain live during generation. Charge maximum piece length, DMA alignment and staging, text formatting and native-control state. SC64 capacity alone does not make tokenizer residency free.

## Synthetic category diagnostics

These 26 authored cases / 2,197 bytes were not used for fit. They are deterministic smoke probes, not representative corpus estimates or factual-answer tests. Higher numbers mean fewer tokens for identical bytes.

{probes}

Native16K improves numbers and the long-tail strings, while losing compression on these names, prose, dialogue, factual prompts and Markdown versus the baselines. A combined overall average hides these differences. Literal teacher markers remain ordinary ASCII strings; they must not silently become native role or think controls. Native control tokens are tested through framing/boundary rules rather than counted as visible output bytes.

## SIM-only final-text throughput sensitivity

Let BPT be bytes per ordinary generated token. For a fixed generated byte workload, final-text throughput is B / (prompt tokenization + model generation + decoder/PI + output handling + synchronization), with hidden reasoning and control-token generation included in elapsed time but excluded from visible B. Only when non-model costs and output distribution are held constant does the simplified proxy become BPT times model tokens/second. Our development BPT is only a proxy for that future generated distribution.

Parent Tick same-body resident rank128 scenarios give break-even BPT changes relative to16K/r128: 12K -0.8449%, 24K +1.69489%, 32K +3.38473%. The table applies `candidate_BPT / baseline_BPT / (1 + threshold/100)` to the HOST assistant compression. It is a combination of HOST and SIM, not measured generated English bytes/second.

{sim}

The32K scenario is a mathematical sensitivity only: the parent's historical same-body accounting reaches 8,421,872 bytes, exceeding both physical8MiB (8,388,608) and the owner stretch budget8,357,228. Do not promote it as a champion-fit configuration. The different tokenizer binary sizes and actual cache/workspace overlap must also be integrated into every feasible case. Rank192 versus128 must first be qualified with the same tokenizer so model-head quality changes are separable from vocabulary changes.

## ABI and qualification decision

`candidate_abi_v1.json` is a proposed research ABI honoring `OWNER_ASCII_ONLY_STUDENT_POLICY_20261103.md`. It allows98 ordinary bytes (printableASCII,HT,LF,CR), reserves nine native IDs, rejects unsupported input and native control spellings, and emits no arbitraryUnicode. There is no normalization or host tokenizer-translation model. Existing tokenizer ABIs and teacher artifacts remain immutable. The policy's eight-control example is illustrative: this candidate explicitly uses nine, so learned merges are V-107, including16,277 at16K. Any change to coverage, normalization, IDs, merge order, pieces or the eventual input bound requires a new candidate ABI version and new dataset/weight/export pins.

Recommendation: retain rank128/16K. Qualify128vs192 first at the exact current tokenizer/model/data identity. Native12K and16K are promising compression candidates for a subsequently admitted balanced corpus and matched training comparison; current synthetic regressions prevent an English-quality claim.24K deserves a memory-qualified sensitivity after those results.32K requires a different genuinely feasible architecture. Rank96/256 admission depends on the integrated memory/quality frontier. No trained-quality or physical-throughput winner exists in this experiment.

See `QUALITY_PLAN.md` for the admission, matched-budget BPB/answer, physical runtime, and promotion gates. `aggregate_results.json` contains complete measurements, source paths, source manifests, deterministic replay and binary-validation references. Raw corpus, fitted vocabulary, merges and per-candidate artifacts remain in the private asset area.

## Tokenizer artifact identities

{sha_table}
'''
(OUT/'REPORT.md').write_text(report)
status={'status':'complete','main_PID':29015,'main_exit_code':0,'mellum_PID':55236,'mellum_exit_code':0,'validation_PID':60562,'validation_exit_code':0,'deliverables':['REPORT.md','QUALITY_PLAN.md','aggregate_results.json','candidate_abi_v1.json','study.py','verify_exports.py','measure_existing.py','package_results.py'],'private_root':str(PRIVATE),'git_commits_made':False,'blockers':['representative admitted corpus/semantic dedup not complete','no matched trained BPB/answer results','no N64 CPU/PI correctness or timing','provisional hash index needs new optimized qualified version'],'source_sha256':manifest['source_sha256'],'current_Mellum_tokenizer_sha256':results[1]['tokenizer_sha256'],'historical_Lightning_tokenizer_sha256':results[0]['tokenizer_sha256'],'recommendation':'Keep provisional rank128/16K; study native12K/16K next after128vs192 same-tokenizer qualification'}
dump(OUT/'STATUS.json',status)
print(json.dumps({'report':str(OUT/'REPORT.md'),'aggregate':str(OUT/'aggregate_results.json'),'candidates':len(results),'pins':len(pins),'note':'No raw corpus or learned tokenizer bytes written to git tree'}))
