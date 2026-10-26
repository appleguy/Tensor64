# Nemotron public-text overlap check: pilot evidence (2026-10-25 21:2x to 21:4x PDT)

Counts, logs, ledgers and scripts of the pilot in `2026-10-25_nemotron_public_text_overlap_protocol_v1.md` sections 5a, 5b and 10. No reference text and no control text is stored here (control row ids, source object:line and sha256 only: `ctrl_rows.tsv`). Raw per-document reports (`m1.json`, `m2.json`) and the three compressed objects stay in `AI_Agent_Runtime/tmp/t64-codesign/overlap_pilot/` (objects 1.12 GB, sha256 in `obj.sha256`).

- `net.log`: network probe (high one connection, medium 8 range connections, low one connection). Its first script version died on a zsh clock error before the medium wall time and the low download; medium parts were concatenated by hand and the wall time is the longest part's own curl timer (labelled in the log). `net_probe.sh` is the script as run.
- `decode.log`, `keys.log`, `obj.sha256`: decode times, key presence per object, object hashes.
- `run_A/` (query side without training windows) and `run_B/` (with the 219,260 training documents): `ledger.jsonl` (one line per object: pipe, start line, lines, bytes, seconds), `run.log`, `m1.err` and `m2.err` (contain stderr plus `/usr/bin/time -l`). `rss_B.log` is the memory sampler.
- `analysis_A.txt` (`analyze.sh`): controls C1 to C4 and descriptive real-set counts. `run_A/real_set_M1_flags_pilot.tsv`: the three real documents with 80 or more shared 13-word windows (descriptive only).
- `run_https/`: 64 MiB range of the high object through the real `curl | zstd -dc | pipe` path; the `premature end` error is expected (range cut inside the compressed frame).
- A first attempt of run A failed (contain binary missing in the pilot folder, feeder blocked on its pipes, killed by PID); nothing from it is used.
- Code: `experiments/t64_quality/go/nemofeed/` (feeder, controls builder, 4 tests). Runs A and B used an earlier build (sha256 prefix 7bb726c3) that differs from the committed source only by the `-curl-args` flag and the order of curl/zstd error reporting (build d74645f9 was used for the https test).
