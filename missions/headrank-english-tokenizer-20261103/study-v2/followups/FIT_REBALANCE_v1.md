# FIT_REBALANCE_v1 — deterministic in-corpus oversampling refit of the native English 16K BPE

Issue: SCO-826 (parent SCO-574 overnight queue). Evidence label: **HOST** (Mac Pro, CPU-only;
no GPU, no lease, no SC64, no paid API). Date: 2026-11-05.

## Goal

Refit the study-v2 native English 16K BPE tokenizer with a deterministic, documented
in-corpus oversample of Markdown/web + proper-name assistant messages, measure k=1/2/4 arms
on dev, the nine probe categories and the SCO-637 second panel, and test whether any arm
overtakes Mellum16K on panel 2 without losing >0.5% of k=1 dev bytes/token.

## Environment

| item | value |
|---|---|
| host | macOS-27.0.1-arm64-arm-64bit-Mach-O (Scotts-Mac-Pro) |
| python | 3.14.8 (main, Sep 30 2026) via repo `.venv` |
| tokenizers | 0.23.2 (run01 recorded under 3.12.16 / 0.22.1 — gate below shows the refit is byte-identical anyway) |
| script | `fit_rebalance_v1.py` sha256 `26e9f05e97e6bd7df025e31552083c8296a1faef09d67d6cd9a4877f74af20a6` |
| source | `plain_ascii_core_CANDIDATE_ONLY.jsonl` sha256 `33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94` (pinned, verified) |

## Oversample rule (deterministic, train-split assistant text only)

A message qualifies if it contains any Markdown/web marker — a ``` fence, a `---` run, a
`://` URL, a `|` table pipe, or a line starting with `#` (regex `(?m)^#`) — **or** it contains
≥3 capitalized words that are not sentence-initial (a word starting A-Z whose preceding
non-space/tab char is not start-of-text and not in `. ! ? \n`). Selection never consults
dev/probe/panel text; leakage check vs dev+user hashes: **0 leaks**.

k is the total occurrences of each oversampled message in the training iterator: k=1 leaves
the corpus unmodified; k=2/4 append (k−1) further copies of the oversample set, corpus order
preserved per pass.

| stat | value |
|---|---|
| selected / total train messages | 3807 / 8426 (45.2%) |
| selected bytes / total train bytes | 5,617,506 / 11,798,376 (47.6%) |
| markdown-marker triggered | 36 |
| ≥3-caps triggered | 3794 (23 messages trigger both) |

## Determinism gate (k=1 must reproduce recorded run01 native-16K)

**PASS** — byte-identical at the strongest level:

| check | recorded run01 | refit k=1 | match |
|---|---|---|---|
| tokenizer sha256 | `dd5f27c2d4c0cc8bd44082f29f1658b554c0e505a8e32c444cfb5aef52ed0552` | `dd5f27c2…ed0552` (identical) | ✅ |
| dev tokens | 32915 | 32915 | ✅ |
| ascii_base_ids.u16be | `00c5030b…` | identical | ✅ |
| decoder_offsets.u32be | `5d1cbe84…` | identical | ✅ |
| decoder_pool.bin | `bcbbf97c…` | identical | ✅ |
| merge_lookup.u32be | `fc48eddd…` | identical | ✅ |
| merge_order.u16be | `2a899751…` | identical | ✅ |

Baseline comparison vs the recorded run01 is therefore **VALID**. Mellum re-measured in-run
on the identical panel admission matches the recorded panel-2 values exactly
(prompt 3.7909011373578303, reference 4.229352346999406, pooled 4.052016985138004).

## Per-arm results

Panel admission: 75/96 rows included (fail-closed ABI, identical policy to SCO-637).

| arm | k | train msgs / bytes / tokens | dev bytes/token | Δ vs k=1 | panel2 prompt / ref / pooled |
|---|---|---|---|---|---|
| rebalance_k1 | 1 | 8426 / 11,798,376 / 1,980,595 | 4.674160716998329 (32915 tok) | — | 3.586921 / 4.053531 / **3.863360** |
| rebalance_k2 | 2 | 12233 / 17,415,882 / 2,976,817 | 4.693983402489627 (32776 tok) | **+0.424%** | 3.589892 / 4.072082 / **3.875127** |
| rebalance_k4 | 4 | 19847 / 28,650,894 / 5,121,782 | 4.58378024073412 (33564 tok) | **−1.934%** | 3.589892 / 3.976536 / **3.820821** |
| Mellum16K (recorded, re-verified in-run) | — | — | 4.108473 (dev) | — | 3.790901 / 4.229352 / **4.052017** |

All three arms pass ABI/export validation (vocab exactly 16384, control ids 0..8,
ASCII-only pieces, 9 specials) and boundary tests (0 failures). Tokenizer shas:
k=1 `dd5f27c2…` (recorded), k=2 `7adc9b96a0e9c7a6…`, k=4 `348ac2fd5d4af4c9…` — all distinct.

### Nine probe categories (tokens / bytes-per-token)

| category | k=1 | k=2 | k=4 |
|---|---|---|---|
| prose | 62 / 4.838710 | 61 / 4.918033 | 63 / 4.761905 |
| dialogue | 75 / 3.893333 | 72 / 4.055556 | 72 / 4.055556 |
| factual_prompts | 77 / 3.324675 | 73 / 3.506849 | 71 / 3.605634 |
| names | 140 / 1.921429 | 136 / 1.977941 | 135 / 1.992593 |
| numbers | 111 / 1.963964 | 113 / 1.929204 | 118 / 1.847458 |
| punctuation | 93 / 2.182796 | 93 / 2.182796 | 94 / 1.966102 |
| markdown | 115 / 2.017391 | 115 / 2.017391 | 118 / 2.159574 |
| long_tail | 104 / 2.625000 | 101 / 2.702970 | 104 / 2.625000 |
| literal_teacher_markers | 61 / 2.524590 | 61 / 2.524590 | 61 / 2.524590 |

## Verdict

**No arm is acceptable under the stated criterion.** Mellum16K's panel-2 pooled
bytes/token is 4.052017; the best oversampled arm (k=2) reaches 3.875127 — it improves on
k=1 (3.863360) and gains +0.424% dev bytes/token, but it does **not** overtake Mellum
(short by ~0.177 bpt pooled). k=4 degrades both dev (−1.934%) and the panel (3.820821).

Interpretation: duplicating 45–48% of the train corpus (markdown/proper-name-heavy
assistant messages) is not the lever that closes the ~4.5% panel-2 gap to Mellum16K. The
gap persists in prompt/reference compression, where the Mellum (optimized-teacher-derived)
tokenizer's merge order wins; in-corpus frequency re-weighting at k=2/4 perturbs merge
order without restructuring those merges. k=2 is the least-harmful arm (small dev gain,
small panel gain) but fails the overtake bar, so nothing is promoted.

## Outputs and evidence (private, write-once)

Directory: `/Volumes/NVM/Tensor64-Private/working/overnight-sco574-qwen/SCO-826/`
(full per-file sha256 in `SHA256_MANIFEST.json`, 28 files):

| file | sha256 (16) |
|---|---|
| rebalance_k1.tokenizer.json | `dd5f27c2d4c0cc8b` |
| rebalance_k2.tokenizer.json | `7adc9b96a0e9c7a6` |
| rebalance_k4.tokenizer.json | `348ac2fd5d4af4c9` |
| rebalance_k1.result.json | `08c7ce06fd88ceb2` |
| rebalance_k2.result.json | `98eab7d11673b301` |
| rebalance_k4.result.json | `b109a230a6ed710d` |
| mellum_panel2.result.json | `4917ee6e164295aa` |
| determinism_gate.json | `eaeb50d7822469a1` |
| arm_table_v1.csv | `6bbf794ccb1f2db6` |
| input_manifest.json | `fd599c2c0f6fd99a` |
| oversample_rule.json | `51959d9824f0c576` |
| panel_admission.json | `ca0a19d864ea8f2b` |
| results.json | `ff39aec6ee9be1b5` |
| SHA256_MANIFEST.json | (self-lists all 28 outputs) |

## Tests

`test_fit_rebalance_v1.py` (sha256 `6bf2ab6359cc93b9081f1f94b586108671ef44860f36285f630070f72fac3806`):
rule edge cases (markers, line-start `#` vs mid-line `#42`, caps 3-vs-2 boundary,
sentence-initial exclusion), iterator order/counts, gate/verdict branch logic, small
end-to-end BPE (vocab 128: k=1 refit deterministic, k=2 diverges, roundtrip), and
output-consistency on the run dir (gate pass, k=1 sha == recorded, 3 distinct arm shas,
Mellum exact match, verdict consistency, CSV 4 lines, manifest sha re-verification).

- standalone: `OK 11 tests`
- pytest: `11 passed in 0.29s`

## Next step (suggested)

Close the panel-2 gap structurally rather than by frequency: either (a) a merge-seed/
merge-order intervention targeting prompt/reference bigrams, or (b) accept k=1 (recorded
baseline) as the native 16K reference and spend remaining budget on the second-panel
diagnosis. No intervention is authorized beyond this report's scope.
