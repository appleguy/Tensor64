# morphology_probes_v1

Evaluation-only morphology and word-boundary stress fixture for the headrank
English-tokenizer comparison (SCO-651). It complements the nine-category probe
set in `english_probes_v1.jsonl` (SCO-642) by grouping words into morphological
families, which is what makes stem-reuse scoring possible.

## Provenance

- `AUTHORED_SYNTHETIC, eval-only, never train` — per `QUALITY_PLAN.md` §2 this
  fixture must never be used for tokenizer fitting, training, tuning or
  vocabulary decisions; probe use only.
- Authored deterministically by a no-deps Python generator (CPU-only, no
  installs); no raw corpus, tokenizer piece or per-example model output copied.
- Allowed alphabet: printable ASCII plus HT/LF/CR per
  `../tokenizer/candidate_abi_v1.json` (98 ordinary bytes). Every `text` value
  verified to use only those bytes.

## Counts per kind (371 items total, one JSONL object per line)

| kind | n | minimum | content |
|---|---|---|---|
| family | 235 | 40+ families x 4-6 forms | 42 families; regular inflection, derivation (`-ness`, `-able`, `-tion`, `un-`, `re-`), irregular forms (`go/went/gone`, `drive/drove/driven`, ...) marked as such in `notes` |
| boundary | 48 | 15+ families x 3 | 16 families x 3 per base word: at line start, after a space mid-sentence, after punctuation (`"word`) |
| case | 36 | 10+ words x 3 | 12 words: `word`, `Word`, `WORD` |
| long | 28 | 20+ | single words of 14+ letters (e.g. `internationalization`) |
| hyphen | 12 | 10 | hyphenated compounds (e.g. `decision-making`, `mother-in-law`) |
| contraction | 12 | 10 | contractions incl. `wouldn't`, `y'all've`, `shouldn't've` |

Family count: **42** (unique `family` ids among `kind=="family"` rows).

## Schema

`{"id","kind","family","form","text","notes"}` where `kind` is one of
`family`, `boundary`, `case`, `long`, `hyphen`, `contraction`; `family` is the
shared stem id (null where not applicable). `family` rows carry the bare form
as `text`; `boundary` rows keep the base word embedded in identical trailing
context (` takes the lead.`) so the three variants differ only in what precedes
the word: start-of-text, a space, or a quote.

## Scoring stem reuse

- For each family, take the base form's first token as the reference stem id
  under the tokenizer under test (encoded with `add_special_tokens=False`).
- Primary metric: the fraction of the family's other forms whose first token
  equals that reference stem id (stem-reuse rate), reported per family and
  aggregated as a mean over families.
- Score regular, derivation and irregular subgroups separately; irregular
  families (`notes` marks them) are expected to score lower, and a tokenizer
  that keeps pace on regulars but collapses on irregulars should be visible.
- Use `boundary` rows to measure boundary-condition sensitivity: the same base
  word at line start, after a space, and after punctuation can be compared
  token-for-token against the bare `family` row to expose whitespace-spanning
  merge behavior and leading-space handling.
- Use `case`, `long`, `hyphen` and `contraction` rows as stratified
  diagnostics (case folding, long-word fragmentation, hyphen and apostrophe
  segmentation), never as a substitute for the text-wide compression result.

## Integrity

- SHA-256 of `morphology_probes_v1.jsonl`:
  `0044289ee220ec93cecb8e019cc5fa40889b568d17224cb6d34c354d6ac42c50`
- No duplicate `text` values; no `text` equals a `PROBES` entry in
  `../tokenizer/study.py` or any SCO-642 probe in `english_probes_v1.jsonl`.
