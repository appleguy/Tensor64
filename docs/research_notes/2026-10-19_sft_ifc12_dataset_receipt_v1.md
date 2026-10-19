# IFC1+IFC2 teacher-IF SFT dataset receipt (2026-10-19)

Candidate corpus only. No GPU job was launched and no queue state was appended. The wave31 queue specification is separate and remains unappended. Raw-source rights remain unreviewed.

## IFC2 verification

The ifc1 verifier reproduction passed at 16,958/20,000. For ifc2, `req_sel.jsonl` contains the teacher-request-format rows in `teacher_requests.jsonl` order, selected by the 40,000 IDs in the ifc2 API request file; all IDs were present, user text matched, and the ifc1 ID overlap was zero. Its SHA-256 is `141548a5128de8aabe3a6aa32f5c4f8f87583a2772b3d45c2458865cf45acdbc`.

`resp_v.jsonl` wraps each raw ifc2 response as `{id, response: <text>}` in raw `response.jsonl` order, all 40,000 rows. Its SHA-256 is `a9234f8a1dcb3f1f069a428752d0bf2eb44837125600daa535f2f064b2a13c71`; the raw response file SHA-256 is `1f884d98ed12f545efc4878a9d3c55aaeafc658cb1916aa0747719d8c68d8115`.

| Ifc2 verifier result | Rows |
|---|---:|
| Requests | 40,000 |
| Pass | 33,790 (84.475%) |
| Constraint fail | 5,527 |
| Over token limit | 671 |
| Language policy reject | 11 |
| Post-generation contamination | 1 (`combined_shared_8gram`) |
| DPO pairs | 30,257 |

The verification report SHA-256 is `068c686e865e19abe147a1db4b238b89b060aeb48af2cf4fbaf8653070e4f4c6`. The updated `ifc2_artemis_v1/SHA256SUMS.txt` lists 13 files and verifies 13/13; its SHA-256 is `9c58aade0ea20bd0cf85465404f4e38d5cebc90f49328c5c645999accaadd743`. The earlier empty-response failure output is preserved separately and remains covered by that list.

## Corpus recipe and funnel

The input is the byte-concatenation of ifc1 verified SFT first, then ifc2 verified SFT: 16,958 + 33,790 = 50,748 rows. Ifc1 `verified/sft.jsonl` SHA-256 is `7bc6cb8761614f9384a59c4c9f89658d2f0d09cfc978f9b6820a8935eeb8d01d`; ifc2 `verified/sft.jsonl` SHA-256 is `129855fde167fb8a3588a3e233f3ae2363a018bbb53fe584bf9bfcac9a5c8bef`. `union_sft.jsonl` SHA-256: `148e3af6825e18f43b0110351ad2c5aea752d1b7f9fa61771470b6a129743f2b`.

The ifc1 adapter and S2-IF v2 pipeline were reused unchanged under the instruct venv Python 3.14.8. The frozen tokenizer SHA-256 is `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`; IFEval-541 `input_data.jsonl` SHA-256 is `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`. The external SmolTalk test prompt lock was regenerated from the pinned test parquet (SHA-256 `be6773dcce145f3918ff14237b1f765affa427b0b13f6a02d397e665ac908b9a`) and matched ifc1's recorded hash list SHA-256 `df8c70da66cc44dc6cd32beec9520c06d0158bb04e3ae792d64374062443d86e`.

| Stage | Rows | Details |
|---|---:|---|
| Verified union input | 50,748 | ifc1 rows first, then ifc2 |
| Prep | 50,748 | All retained; one system prompt dropped per row; IFEval v2 decontamination |
| Screen | 50,620 accepted | 48,024 train, 2,596 heldout; 128 rejects (69 disclaimer, 45 math, 11 safety moralizing, 2 policy-guideline mention, 1 language confidence) |
| Refine v2 | 50,620 | No drops |
| Refine v3 | 50,611 | Dropped 9 low-English-function-word rows (7 train, 2 heldout) |
| Constraint rows after 96-token cap | 48,055 | Dropped 2,556 over-cap rows; no truncation |
| General S1 v3 c96 rows | 12,014 | Sampled from the eligible 20,207-row pool with `random.Random(1996)`; `round(0.25 × 48,055)` |
| Final corpus | 60,069 | 80.0:20.0 constraint/general by rows |

The eligible general pool also applied the same IFEval v2 decontamination (2,956 drops) and prompt length/format-cue filters (9,371 drops). `val_ppm=50000`; document-disjoint split and duplicate checks were performed by `build_document_disjoint_corpus_v2`.

## Compiled corpus

Mac output: `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/compiled_ifc12_c96` (seven files, 38,647,045 bytes). Build manifest SHA-256, also pinned by wave31: `c72c94c1bc72f01ceb8edcaabadc7c8e364fb9634f640c90ea6c62a7c01fadf4`. The private source manifest SHA-256 is `137d91f2bab2f7e748e7a8030328126e1388bff158933e2f0c6a97c92426c73f`; its `train_clean_sft.jsonl` SHA-256 is `20c7c6a975a7b707807be9298bafbc5fb61bcb6612ff94448aefa0ba7eade216`. The seven-file Mac `zhash` verification passed 7/7.

| Split | Documents | Tokens |
|---|---:|---:|
| Train | 57,167 | 9,157,288 |
| Validation | 2,902 | 468,921 |

Train tokens correspond to 69.86 steps at 131,072 positions per step; the wave31 one-epoch arms use 70 steps. Assistant token counts (no EOS):

| Rows | Median | Mean | P90 | Max |
|---|---:|---:|---:|---:|
| Constraint (48,055) | 51 | 49.6 | 72 | 96 |
| General (12,014) | 71 | 65.6 | 91 | 96 |
| All (60,069) | 53 | 52.8 | 81 | 96 |

The builder is intentionally unchanged per the task. Its legacy IFC1 adapter metadata labels the teacher source rows `ifc1_artemis` and its build-manifest note says IFC1; this receipt records the actual ifc1+ifc2 input union and counts. The compiled training tensors are derived from the recorded union input and settings above.

## Output files and transfer

The local seven-file hash list is in `ifc12_logs/mac_sha256.txt`. Hashes:

| File | SHA-256 |
|---|---|
| `build_manifest.json` | `c72c94c1bc72f01ceb8edcaabadc7c8e364fb9634f640c90ea6c62a7c01fadf4` |
| `train_dialogue.assistant_mask.bin` | `ed23c3ce09ef27880951b1e912336aec9705ac304e4e0abf969d3fa742092c16` |
| `train_dialogue.bin` | `168eb9d534c880f257bfca7b5caa25888b1932547be68132e21d0e6953c3e6bc` |
| `train_dialogue.doc_spans.jsonl` | `4fc98ff51d830660ec0c2931c20fa95c23cd33b2fe2ec13340d45af2cca5647c` |
| `val_dialogue.assistant_mask.bin` | `89549837f590b8819dc9f6b3366cbb61a6e9faccba1109f196c3ef1e5e7efb2f` |
| `val_dialogue.bin` | `b35a2f669ffd0779668f68e8ed6df0f06bdc3c822438967463e0899c1a22f9da` |
| `val_dialogue.doc_spans.jsonl` | `3fd62fb259089d8695e70e44e3e752977b4700aec29dbc846257f6cf82cb2835` |

WRX80 destination: `T:\z-scratch\t64q1\data_sft_english_screened_ifc12_c96`. Lead update 2026-10-19 13:57 PDT: the T64 Lead copied the seven files (scp) and remote `Get-FileHash` matched all 7 hashes above. Wave31 was appended to the long-v2 queue at 13:57 (16 rows, old-chain-safe, no `fixture` key).

## Wave31 specification

`experiments/t64_quality/queue_long_v2_append_wave31_ifc12_on_L255.json` contains unappended training arms `L97m_ifc12_c96_e1_on_L255` and `L97n_ifc12_c96_e1_on_L231`, each with sampled, factual, IFEval seed-1996, and IFEval reseed-1997–2000 rows. All 16 entries passed `validate_append_entry`; its static baseline was supplemented with the two base IDs explicitly named by the task. The SFT arms pin the manifest hash above. No `fixture` key is present and no WRX80 queue state was read or changed.
