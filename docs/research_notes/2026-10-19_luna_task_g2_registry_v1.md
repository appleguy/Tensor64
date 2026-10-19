# Luna task: registry generator for the G2/G3 dedup output (2026-10-19)

Owner P0 (exact words, selector ~15:40 PDT): "I think it makes sense to keep some training running, but most important of all, put the pedal to the metal for maximizing the size and quality of our training data set. That work seems to have been moving much too slowly. How can you make that go as fast as possible?" The owner picked "Parallel Luna workers + early fetch". Assigned by the T64 Data Lead; mechanical code + tests, the Data Lead keeps all policy calls.

## Goal / finish line
New script `experiments/t64_quality/g2_make_registry_v1.py` that writes the `REGISTRY.json` that `g2_build_root_v1.py` expects (read its docstring and body), for ANY ordered list of screened/deduped file names from G1+G2+G3a+G3b, so the real run on WRX80 (dedup output at about 7 PM PDT) needs one command. Finish line: running it for the G1 file order reproduces a registry equivalent to `W/registry_g1_v1.json` (diff the `sources`, `shards` and `policy` fields; explain any intended difference), plus a pytest in `experiments/t64_quality/tests/` (or the repo's test dir) with a small synthetic fixture.

## Inputs (Mac; W=/Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_20261018)
- Pinned lists in `experiments/t64_quality/`: g1_fetch_list_v1.json, g2_fetch_list_v1.json, g3a_fetch_list_v1.json, g3b_fetch_list_p0..p3.json (entries: name, repo, rev, path, sha256, license). Screened names map to shards: `<parquet stem>[_existing|_persona].jsonl` (e.g. 000_00005.jsonl = DCLM data/000_00005.parquet; train-00003-of-00234.jsonl = FineWeb-Edu-dedup; cosmopedia train-00001-of-00104; wikipedia train-00002-of-00041). The same stem can exist in two sources only if the source name differs: resolve by the `name` field and the `-of-NNNNN` suffix, and make ambiguity a hard error.
- Existing-portion files (`*_existing.jsonl`) take their sha from `W/../acquisition_20261013/verified_source_inventory_v3.json`, as the G1 registry did (read W/registry_g1_v1.json to see exactly how).
- Policy block: copy the mechanism used for W/registry_g1_v1.json (sha256 of g1_screen_v1.py and rule modules).
- CLI: `g2_make_registry_v1.py OUT.json FILE1.jsonl FILE2.jsonl ...` (order = source ids order of first appearance). A file with no pinned sha -> exit non-zero naming it. Cosmopedia licence string: "ODC-BY corpus; generator Mixtral-8x7B-Instruct".

## Never touch
- Anything under `/Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_20261018/{raw,screened,final,label}` (read-only); no running process (no signals); the Data Lead cursor `docs/research_notes/2026-10-18_data_lead_cursor.md`; other agents' uncommitted files; nothing on WRX80 (this task is Mac-only); nothing under `~` (O-050).
- Mac load: nice -n 10, `taskpolicy -a -c utility`, at most 4 workers, total RSS under 8 GB (GLM Full is resident).
- Policy: do not change filters, source lists, exclusions, thresholds, licences or file order.

## Receipt and stop
The receipt prompt to the Lead is part of this task and authorized; always send it on completion or any stop: `herdr --session claude agent prompt w1:p2 "[peer luna via herdr; not the owner] ..."` (Data Lead; if the pane is gone, SendMessage is not available to you: write the same text to the result file) with commit hash, files, test output summary, anything that failed or looked inconsistent. Then stop. On any script error or mismatched count: stop and report, do not guess.
