# Ultra curriculum contract v1 (SCO-365, frozen 2026-11-01)

Label: HOST / ANALYTIC / UNCLEAN. No model scoring, inference, GPU or training produced this. Child of SCO-309; consumed by forge (authoring), SCO-295 (native scorer) and SCO-302 (student comparison).

## Files (hashes in `MANIFEST.sha256`)

| File | Role |
| --- | --- |
| `CURRICULUM_SPEC_v1.json` | Frozen contract: unit, axes, weights, concept DAG, roles, rights classes, credit rule, persona tests |
| `SOURCE_FAMILY_REGISTRY_v1.json` | 17 families, 24 sources, 8 overlap edges, scans, candidate batches, eval assets. Ids, hashes, URLs only; no training text |
| `ACCEPTED_LEDGER_v1.json` | Credited and dev-pilot native positions per source group, pinned to the scoped native handoff |
| `DEFICIT_MATRIX_v1.json` / `.csv` | Generated: 33 cells, 11 topic x format combos, 5 topics, 56 concepts |
| `contract_check.py`, `test_contract_check.py` | `verify`, `matrix --write`, `audit-batch [--apply]`, `persona-lint`; 37 tests |

## What is frozen

- **Unit:** native 16K supervised assistant/EOS positions (student tokenizer b6f63c50, EOS 0, context 256), i.e. the loss-mask-1 count. Teacher-valid cache positions are a subset and reported as yield, never substituted.
- **Weights (initial 5M round):** topic 35/25/20/15/5 and format 45/45/10 are inherited from `curriculum_v1`. This contract adds the topic x format joint (retro .16/.16/.03, science .13/.11/.01, stories .16/.03/.01, conversation dialogue only, persona dialogue only) and difficulty 1/2/3 (a row's level is its question family's, 9 families in the spec) mixes per format (prose 30/45/25, dialogue 25/40/35, persona 35/45/20, conversation 15/40/45). The joint and difficulty mixes are hypotheses, not measured optima.
- **Roles:** train, inner_dev, selection (Stage A), confirmation (Stage B), lockbox (never read). A macro family never spans two roles unless a declared overlap edge says so; derived rows inherit the parent role.
- **Credit:** a TRAIN row counts when native positions are verified, rights are creditable, content review is recorded and no open edge touches its family. Every credited row stays UNCLEAN; the panel's `approved_for_production=false` is carried as a residual, and the strict count if it were a gate is shown (0).
- **Persona:** PERSONA_TESTS_v1 pins PERSONA.md (62493e95) with 10 lint rules plus the 96-token gate. Legacy assets are prompt-only, training-forbidden: 80 of 120 style prompts and all 40 embodiment prompts are compatible. The frozen convention persona eval is not authored yet.

## Deficit snapshot (ledger revision 2)

Credited: 1,200 UNCLEAN positions (51 rows, nine families) of 5,000,000; deficit 4,998,800. Batches: `C1-scoped-pilot` 467 (earthquakes, water cycle, ocean salinity; difficulty unclassified) and `C2-curated-20261101` 733 (N64 basics, controllers, tides, museum fiction, visitor dialogue, Ultra identity). By topic: retro 355, science 555, stories 79, conversation 61, persona 150. No candidate family remains uncredited, so further credit needs new source families. 518 dev-pilot positions (four NASA groups) stay exploratory.

Scale is a source-supply problem: the round needs about 213k-321k rows (15.57 planning positions per row; 23.5 observed over the 51 credited rows, so the planning parameter is conservative). At a 1,500-position cap per fact cluster the remaining deficit implies at least 1,167 retro, 833 science and 667 story clusters (cap sensitivity in the matrix). SCO-309 acceptance already allows publishing a smaller valid manifest with the shortfall.

## Using it

1. Pick work from `concepts[]` with status `ready` and `creditable_families > 0`; `satisfied` concepts unlock their dependents.
2. Author with forge. Exports now carry `difficulty`, `skill` and `record_type`, so rows land in a cell.
3. Ingest a native export with `python3 contract_v1/contract_check.py audit-batch --export-dir DIR --batch-id ID` (dry run), then `--apply` (appends ledger entries, credits the families, records revision hashes). Then `matrix --write` and `verify`. The audit checks the manifest and file hashes, tokenizer and spec binding, span contiguity, assistant-only masks and terminal EOS, cell weights, rights, registry source hashes, persona hard rules and duplicates.
4. Add a source by registering its family, overlap edges and role before authoring (split before paraphrase).

```sh
python3 contract_v1/contract_check.py verify [--private] [--ops-dir /Volumes/NVM/Paperclip/ops/convention-curriculum]
python3 contract_v1/contract_check.py matrix --write
python3 -m unittest -v test_contract_check   # from contract_v1/
```

## Open items

- **OV-001 (open, disposition recorded):** `space_astronomy` spans TRAIN (Moon, seasons; held) and the INNER_DEV NASA pilot. The Training owner chose option C (keep roles, quarantine; `SCO309_OV001_DISPOSITION_20261101.md`), accepted here over the recommended B because it follows the no-role-rewrite direction. Consequences stay: no new TRAIN space authoring, NASA dev exploratory only.
- **Out-of-order credit:** `n64_controller_generations` has 173 credited positions while its prerequisite `controllers_analog` has none (status `satisfied_out_of_order`). Data is valid; author `controllers_analog` next.
- The 18 INNER_DEV style probes (`ULTRA_PERSONA_DATA_v1_C1.json`) share the persona policy family with TRAIN rows, so they are development probes, not the frozen persona eval.
- Volcano and groundwater stay out of every artifact (OV-004/005, mitigated).
- Retro sources are RC2 publisher summaries; a rights-cleared N64 source base is the main retro supply gap. RC4 open-license text is held pending a rights note.
- Persona: author `ultra_convention_persona_eval_v1` against PERSONA_TESTS_v1 before any persona-quality claim.
- Planning parameters (positions per row, cluster cap, 5% dev floor) are unvalidated.

## Amendments

- Revision 2 (2026-11-01): batch `C2-curated-20261101` accepted by the C1 owner after `audit-batch` passed on the private export (manifest `cff97d4a…`); ledger and registry revision hashes are in each file's `revision_history`. The spec is unchanged. Revision 1 files are in git at `997dfc5d`.
- Registry revision 3, T-64 `W1-P2-C1`: [source rights, canonical split and mix disposition](W1_P2_C1_v1.md) clear 16 rows, hold 131 and drop 8; five permanent R1 rejects remain rejected. No export or credit is added. The explicit W1 neutral-no-system instruction supersedes v1's descriptive grounded-dialogue messages string for W1 and Forge defaults; only persona dialogue receives the persona prompt. Other frozen weights, axes, DAG edges and pins are unchanged. Source-level holds cannot inherit clearance from an existing family.
- The untracked top-level `CURRICULUM_SPEC_v1.json` / `SOURCE_FAMILY_REGISTRY_v1.json` are not canonical.

## Not claimed

No independent review, human fact or rights certification, global semantic decontamination, or teacher-cache result. Legacy residuals stay open: 178 TRAIN and 4 validation locked-eval hits, 297 TRAIN and 2 selection lexical exclusions, and the incomplete all-turn SFT scan.
