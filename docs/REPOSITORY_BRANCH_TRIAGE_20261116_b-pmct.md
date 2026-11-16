# Branch triage — b-pmct (repo:tensor64)

`lane/t64-probe-console-20261111-1358` — verdict **drop, already merged**.

| item | value |
|---|---|
| merged tip | `c8ba5371` |
| merge | main reflog: `merge lane/t64-probe-console-20261111-1358: Fast-forward`, 2026-11-11 16:19:03 -0800 → `c8ba5371` |
| ancestor check | `git merge-base --is-ancestor c8ba5371 main` → exit 0 |
| branch ref | absent; preserved WIP tip at tag `refs/tags/keep/t64-probe-console-wip-20261111` → `8edc1b89` |

`git cherry -v main keep/t64-probe-console-wip-20261111`: 4 patch-equivalent commits already in main (`5fa941bb`→`75d6151a`, `bf3131e8`→`d13dc008`, `e3fa0bee`→`cf4b0380`, `1215c0cb`→`d2519230`); the single `+` commit `8edc1b89` adds only 41 gitignored `obj/` build artifacts (`.o/.elf/.map/.d/.z64`) under `benchmarks/n64/rsp_{attention_service,scaled_group}_probe/obj/`, no source.

Main is a superset of the surviving branch sources: `dfd7a542` wires `t64_status` into both probes and `38c9c79d` adds the `rsp_attn_chunk` arm plus the `rsp_attention_chunk_in_situ` calibration block; `git diff main..8edc1b89` over the probe/calibration sources shows only main-side additions.

Resolution: no merge action. Sources are already in main and the only unique content is regenerable build output; the preserved tag keeps the original WIP tip reachable.

Check: `git merge-base --is-ancestor c8ba5371 main` → exit 0.
