# G2-B tokenizer pipeline — provisional, UNCLEAN

This is preparation for T-50, not the tokenizer of record. SCO-873's admitted
membership and T-51's template/ID decision were pending when this was written.
Do not use the output for model training, replay or G3 packing until those are
bound and the full acceptance tests pass. Residuals include 178 legacy train /
4 validation hits, 297 train / 2 selection lexical candidates awaiting individual
disposition, and unproven semantic, near-duplicate, source-family and all-turn
disjointness. No clean-data claim is made.

The pipeline uses Hugging Face `tokenizers` 0.23.3 BPE with the complete 256
ByteLevel alphabet, the standard ByteLevel regex, no unknown token, no normalizer,
and no prefix space. The 256 one-byte bases are the fallback: this is ByteLevel BPE, not the distinct
`<0xNN>` representation of the library's `byte_fallback=True` mode. The
resulting encoder handles any valid UTF-8 text exactly, including unseen
characters. The ID map enumerates the byte bases and nine proposed controls,
retaining BOS=0, EOS=1, EOT=2, PAD=3 and roles 4–6 from the previous candidate.
Markdown is ordinary lossless text, and thinking controls are 7–8. No template
or terminator choice is claimed to be final.

Ordinary text must be encoded with `encode_special_tokens=True`; otherwise a
literal control spelling in a user's text can be misinterpreted as a role.
Insert control IDs explicitly rather than encoding their spellings as text.
Decode ordinary text with `skip_special_tokens=False`. Train and verify scripts
set this policy, but every downstream implementation must follow it too.

Input is a UTF-8 JSONL materialized view with `role`, `text` and `sha256` of
the original UTF-8 text on each row. The TRAIN input must be derived and
independently checked against the final SCO-873 manifest, including the rights,
English and exclusion rules. A role string or text hash alone does not prove
admission; the real manifest adapter remains to be built once its schema lands.
Never add DEV, EVAL, panel or lockbox rows to the training view. Verify uses
separate role-labeled views; it compares fertility on DEV only and checks EVAL
and panel only for candidate round trip. Lockbox is not an accepted role.

Run using the existing NVM environment, with outputs in a new directory:

```
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-lightning16k-tokenizer/bin/python train.py --train-jsonl /path/train.jsonl --output /path/new-output
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-lightning16k-tokenizer/bin/python verify.py --input /path/dev.jsonl --role DEV --tokenizer /path/new-output/tokenizer.json --baseline ascii=/path/66dd-tokenizer.json --baseline export=/path/6958-tokenizer.json --output /path/dev-result.json
```

Repeat verification with the complete EVAL and panel views and no baseline
arguments. The reported throughput is host encoding time only, excludes I/O,
packing and startup, and its 3B-token projection assumes the same text mix;
it is not a measured end-to-end retokenization time. Compare baseline fertility
only where their own exact round trips succeed; report their failures. Preserve
the preliminary and final SHA separately, then commit the admitted tokenizer,
ID map and receipt on main. Train once again after any R8 control change.

`python -m unittest -v test_pipeline.py` checks the pipeline on synthetic text;
this is not a substitute for complete DEV/EVAL/panel verification.

## Preliminary CPU experiment

`legacy_pool.py` trained a private candidate on the first 10,000 documents
(40,906,981 UTF-8 bytes) in the historical 218,963-document TRAIN-role export,
after its previously recorded exclusion of 297 lexical candidates. This is an
exploratory prefix, **not SCO-873 admitted TRAIN**, nor proof of English, rights,
or cross-split clearance. Raw historical text was decoded in memory only. The
training input has length-prefixed text digest `d540caed27f3e3bb31f7d8e3565b8b69ab21b1577723e9e51a1ceb39544b9c39`.
Two independent fits produced byte-identical tokenizer SHA-256
`8db1fa4ad2fbf213c84909d55fe36e0815b121234a1e21380de56bd5959fee13`.
Private artifacts and receipts are in
`/Volumes/NVM/Tensor64-Private/working/g2b_tokenizer_t50/`; this SHA is not
authorized for replay, G3 or student training.

The exploratory historical selection set (966 documents, 4,000,146 bytes) is
not the new DEV, and its disjointness and remaining exclusions are unresolved.
The candidate round-tripped all 966 without UNK, at 0.237106 tokens/byte.
The old `69582074` tokenizer round-tripped all at 0.244156 tokens/byte. The
`66dd4a54` baseline returned 0.240993 tokens/byte but failed exact round trip on
678 documents; its value is not a comparable lossless fertility measurement.
On the same historical text the candidate's host encode-only rate was about
1.02 million tokens/s, projecting about 0.82 hours for 3 billion tokens at
the same mix; this excludes source reads, output writes, packing and startup.
It is not a measured production retokenization time. All 20 prompts in the
historical panel round-tripped exactly, with no unknown ID; that is not the
complete future admitted DEV/EVAL/panel acceptance test.

Remaining work: adapt and verify the actual SCO-873 manifests and original
bytes; fit only their admitted TRAIN; bind T-51's final template/control IDs;
repeat the complete DEV, EVAL and panel tests and the DEV comparisons; commit
the final files and their SHA; hand that exact SHA to the G3 dry-run owner.
