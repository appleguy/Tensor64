# Research cursor

Current frontier: source-backed integration decision and actionable incomplete handoff. Conditional 24k/32k shape feasibility only; no usable SC64 row transport is established. Hard blockers: no immutable allocator-backed row LBA map; no bounded all-writers-idle/abort on SD/PI timeout/error; unknown row+Engram physical endpoint and full runtime RDRAM peak. M1 was SENT (marker 2026-11-13T08:50:17-08:00; receipt 2026-11-13T16:55:42.985387Z) and its reply artifact was collected 2026-11-13T17:19:06.311784Z. Reply summarizes existing findings/tests, adds no sources or physical authorization; M2 not fired. Older no-reply statements below are historical and superseded.

## Focused Pass 12 — rerun shape/extent boundary
Ran `python3 experiments/teacher_transfer_v1/tokenizer_choice_v1/whole_image/sd_rows/sd_rows.py layouts` read-only. All four 24,576/32,768-vocabulary tokenizer projections reproduce cart shape estimates 64,192,640 / 64,845,440 B (<67,108,864 B) and sampled-RDRAM-plus-sector estimates 6,597,056 / 6,662,592 B. Candidate row extents are only hypothetical: 24,576 / 32,768 sectors at LBA 2,932,444 through 2,957,019 / 2,965,211, with `free_space_verified:false`, `sd_status=unknown_free_extents_and_runtime`, and `rdram_status=unknown_actual_peak`. The row start is immediately after Engram's captured `[2,093,568,2,932,444)` extent, not a filesystem allocation proof. These outputs are explicitly byte-accounting/shape-only, retain no trained candidate rows, and do not validate relocations/runtime. No source count or conclusion changed; they make exact reproducible geometry and missing evidence explicit. M1 reply adds no evidence; M2 not fired.

## Focused Pass 13 — stage/cache alias and minimum memory accounting
Source trace: existing guest consumer owns aligned static `g3_row[320]`, decodes from its first 272 bytes, and uses it as the one-row cache; multiway cache adds `(ways-1)*272` row bytes and `(ways-1)*sizeof(unsigned)` token tags. C sector reader instead requires a caller-owned 512-byte stage and returns a row pointer aliasing that stage, so a design can replace/resize `g3_row` to one aligned 512-byte stage and reuse it as the primary row cache rather than automatically adding 512 B beside a redundant 320-B buffer. This is a potential 192-B raw static-size delta before alignment/link effects, not a candidate link proof; if buffers coexist the cost differs. The 36-byte wire manifest decodes into a 20-byte `t64_row_manifest`; the reported 64-byte fetch frame excludes caller/backend/interrupt stacks and stage. Preserve DMA/cache alignment and backend quiescence independently. No whole-system peak changes without an exact linked candidate and stack/lifetime audit; the earlier +512 projection is an additive conservative model, not a measured lower bound or final design. No new external sources or physical evidence; decision unchanged.

## Focused Pass 14 — file-API random-sector alternative (R7)
Five targeted queries are recorded below. Official FatFs docs show `f_expand(...,1)` allocates contiguous space only for a zero-length writable file with feature enabled; no contiguous free space can fail and FAT file sizes are <4 GiB. For read-only runtime random access, `f_lseek` fast-seek CLMT removes subsequent FAT traversal from `f_read`/`f_lseek`; CLMT sizing is `(fragments+1)*2` DWORDs. Sector-aligned `f_read` can transfer directly to caller buffer; it still depends on the disk-control layer's ownership/serialization. Low-level LBA arithmetic in `FIL`/`FATFS` fields is explicitly nonportable, and application code must not mutate those fields. New practical design alternative: an image/provisioning-built immutable contiguous row file, verified by digest/manifest, then ordinary sector-aligned file reads with `FF_USE_FASTSEEK` and a prebuilt CLMT—avoids raw-FIL LBA dereference in the token path. This is not available unchanged in the pinned libdragon config (`FF_USE_EXPAND=0`, `FF_USE_FASTSEEK=0`; pinned `ff.c` contains conditional `f_expand` code) and adds a FatFs/libdragon feature change plus scheduler/latency testing. Existing `sd_file_verify` source can enumerate/hash file extents but directly reads internal fields and is verification code, not a supported row transport/allocator or physical result. R7 added a relevant access-path alternative, so saturation is not claimed. Sources opened and current exact queries are logged in `SOURCES.tsv` and `SYNTHESIS.md`.

## Focused Pass 11 — contiguous FAT extent candidate
R5 (five queries) found an upstream FatFs `f_expand` contiguous-allocation route and libdragon PR #961's file-sector-range API. Neither closes allocation: pinned libdragon at `e356bf3...` has `FF_FS_READONLY=0` but `FF_USE_EXPAND=0` but conditional implementations exist in pinned ff.c and are disabled by config; #961 is an unreviewed draft to preview in an archived/read-only repo and only enumerates ranges, with no reservation/pinning. Candidate approach: static/preallocated row file + verified chain/ranges/hash + immutable manifest and no mutation/repack; would require dependency change or deterministic image allocator, then tests. Standard `f_read` is a separate fallback path with unmeasured runtime latency. The actionable unknown is now a candidate allocation design absent from current pinned runtime—not “no known way.” 28 logged source identities; R5 found a relevant candidate, so saturation not met. Prior exact queries and sources are in SYNTHESIS.md/SOURCES.tsv.

## M1 reply collected
Lead receipt 2026-11-13T17:19:06.311784Z confirms `reply.md` and `done` exist in the M1 run. The five-line response reports 3/3 row-layout tests, transport sanitizer model and VR4300/o64 build passing; repeats 53.125% utilization and prior isolated physical probes; confirms conditional feasibility/fail-closed transport and the same allocator, quiescence, RDRAM-peak and physical-runtime unknowns. It claims no ninth-row measurement and asks for the already specified allocation/lifetime proof and G3 acceptance test. The response introduces no new primary sources, conclusion change, or physical authorization. Its embedded “no reply observed” describes an earlier state and is superseded by collection. M2 is not fired; do not duplicate M1.

## Focused Pass 10 — existing linked RDRAM audit
Ran `audit_rdram_peak.py` against existing private `g5l2` ELF SHA-256 `cb046b9b1fe2893884e3ab5686de3cdf7c1458d6a178c2a0cf776ce2f27cb93b`. Static prefix is 1,483,096 B (end `0x8016a158`; `.bss` 1,142,680 B), but this is not the 24k/32k relocated candidate. Audit status `OPEN`: zero `.su` files, 47 indirect callers, 463 targets without stack records, no physical high-water input; stack/library/interrupt and allocation lifetime bounds remain unresolved. Shape-only sample+512B-stage projections are 6,597,056 B (24k) / 6,662,592 B (32k), leaving 1,000,424 B / 934,888 B under the strict limit before unaccounted stack/allocator/lifetime costs; do not call these safe margins. Exact source and current opening date logged in SOURCES.tsv. This narrows the required next proof to an exact-candidate, hash-matched physical high-water and complete stack/allocator-lifetime audit; no feasibility claim. M1 reply collected 2026-11-13T17:19:06.311784Z with no new source/conclusion/physical authorization; M2 not fired.

Pass 1: first-pass topic coverage and M1 brief setup. Pass 2: deepened API/command/cache contract, compared four row-storage layouts, calculated complete counterfactual 24k/32k image-space deltas, and advanced conditional feasibility from purely negative framing to viable-but-unproven. New evidence does change conclusion, so saturation is not claimed.

Discovery rounds this pass: R2, R3, R4, five distinct queries each; all exact queries and search leads are logged at the end of `SYNTHESIS.md`. Three rounds did not discover another relevant N64 runtime implementation; R4 surfaced one USB GUI wrapper excluded as irrelevant to on-console reads. This is not the final saturation sequence: topic deepening remains in progress and conclusion changed in pass 2.

Actual primary-source opens this pass: current SC64 protocol docs and memory map; pinned SC64 `sc64.c`, controller `cfg.c` and `sd.c`; pinned libdragon `cart.c`, `cart.h`, `n64sys.c`; libdragon DMA/cache API docs; Nintendo `osPiRawStartDma` reference; whole-image shape outputs and existing G3 runtime/tests/ABI read-only. SOURCES.tsv contains 10 normalized URL identities actually opened (repeat opens counted once); search-result snippets are excluded. Local corpus primary source paths and inspected Tensor64 files are separately identified in synthesis.

## Topic status
- Exact API/DMA/cache/alignment/ownership: deep — synchronous SC64 SD helper, controller copy to cart memory, libcart PI+cache stage, alignment paths source-inspected; actual device mapping and ninth-read timing unknown.
- LBA allocation/bank integrity: first-pass — existing solver validates Engram extents/hash; input-row sidecar allocation/build rule and filesystem extent publication still need a concrete safe packing prescription.
- Blocking/asynchronous lifecycle/Engram coexistence: deep in source and production scheduler — current wrappers and G3 hold policy serialize; physical contention/possible firmware-specific overlap remains unknown.
- Worst-case movement/RDRAM buffers: first-pass — sector granularity and scratch estimates computed; exact allocator lifetime/fragmentation and safe cache eviction remain unknown.
- Next-token dependency/prefetch: first-pass — next token ID is unavailable before decode; only speculation over multiple candidate IDs can prefetch; no useful hit-rate evidence.
- Alternatives/negative cases at 24k/32k: deep shape-only counters and row packing alternatives recorded; complete rebuilt image/runtime fit remains unknown.
- Integration decision/experiment: first-pass — conditionally viable, preserve fallback; need physical ninth/random/boundary comparison and packer/runtime adoption decision.

## Milestones
- M1: [fired 2026-11-13T08:50:17-08:00; reply collected 2026-11-13T17:19:06.311784Z] /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-t64-sd-residency-draft-20261113; send.json sent=true/state=submitted (GPT-6, Extra High); thread https://chatgpt.com/g/g-p-6aeae2c708f88191a40dbe10a0cdd678-paperclipweb/c/6af73fcc-b538-83e8-8c87-5bd1513199f0. No new source or conclusion; M2 not fired.
- M1 receipt also recorded in lane INBOX at 2026-11-13T08:55; research Bead `t-train.8.12`; M2 not fired.
- M2 not fired. Stop at the lead-defined actionable physical unknown with an explicit incomplete handoff; do not add generic searches while awaiting M1.

## Latest authoritative state (receipt correction)
The lead reports pass-7/8 allocator and actual-consumer/lifetime findings accepted. Keep the physical unknowns explicit; no generic search while waiting for Web. M1 queue64 SENT at 2026-11-13T08:50:17-08:00; run is `t64-t64-sd-residency-draft-20261113`, submitted GPT-6 Extra High, thread `6af73fcc-b538-83e8-8c87-5bd1513199f0`; reply collected 2026-11-13T17:19:06.311784Z with no new source/conclusion/physical authorization; M2 not fired. Research Bead `t-train.8.12` remains open; physical integration remains with open parent `t-train.8`; scoped children `.8.11` and `.8.13` remain closed. Native goal remains active; this is an incomplete handoff, not goal completion.

## Pass 3 recovery update

Canonical research files recovered from AO common repo commit `5c19cfb3c1bcd3f50312f1e46f28d8315d8e78aa` (parent `42f06d17deb2e25e171122e4c2d662354dd77041`); see `RECOVERY.md`. Corrected raw 272-byte PI-DMA-length claim and separated dense-stream phase (16/32) from reset 15-row groups (7/15). No new external sources opened in this recovery pass. Next: resolve exact allocator/manifest LBA ownership and RDRAM/cache lifetimes; physical ninth-read/contention remains a hardware-only gate.


## Pass 4 — source-backed service and unresolved physical gate

- Current public libcart path is sync/serial by construction; separate raw SD->BRAM API path is physically shown to overlap a 64-KiB SDRAM PI stream (0.211-ms exposed of 0.834-ms SD, ~0.0005% DMA change; synthetic 8-read token saves 5.41-5.44 ms). Not evidence for input-row runtime or present Engram runtime.
- C reader contract: sync callback; one 512-byte sector/token; borrowed 512-byte stage; timeout backend must stop all DMA before return; no async cancellation/cache/transport. 896 text, 64-byte local stack frame, stage and callback excluded.
- LBA contract is enforceable bounds+disjointness only after packer-owned allocation exists; manifest bounds do not prove filesystem allocation. Existing post-Engram start is hypothetical only.
- Actionable unknown: physical ninth row read integrated with eight Engram reads under random/cold and repeated/warm IDs, BRAM overlap and RDRAM copy; current bank bytes and LBA interval immutable.
- M1 queue64 remains pending/not sent; M2 not fired.


## Pass 5 — source-backed transport blocker and stopping handoff

Inspected the committed fail-closed `sd_rows/sc64_transport` prototype and its implementation. It refuses all production fetches; model abort/quiescence events are hypothetical, not MMIO or physical evidence. The underlying controller timeout/error path does not wait for STOP acknowledgement, while the synchronous reader contract requires no SD/PI writer to reach the borrowed stage after callback return. This identifies the actionable integration unknown: bounded all-writers-idle proof on every error/timeout path (or an asynchronous quarantined-buffer contract). The local source and evidence are recorded in `SOURCES.tsv` and `SYNTHESIS.md`.

This pass adopts the lead's stopping rule: stop broad discovery at this sourced integration decision/actionable physical unknown and make an explicitly incomplete handoff; do not pursue quiet-round or source-count churn.

## Topic status (authoritative current state)
- API/DMA/cache/alignment/ownership: deep source evidence; failure-path quiescence and physical endpoint unknown.
- LBA allocation/bank integrity: actionable unknown; no packer-owned allocation/publication rule proves safe row LBAs. Preserve Engram bytes and extents exactly.
- Blocking/asynchronous lifecycle and Engram coexistence: source/runtime schedule known; no proven bounded abort-and-idle contract for callback timeout/error; physical contention unknown.
- Worst-case movement/RDRAM buffers: 512-byte stage and reader footprint known; runtime allocation/lifetime/fragmentation unknown.
- Next-token/cache/prefetch: token dependency known; hit-rate evidence absent.
- Alternatives/negative cases: shape/layout calculations only; no complete rebuilt-image/runtime proof.
- Integration decision: do not adopt/enable transport; keep fail-closed, preserve fallback. Next gate: source-supported bounded quiescence or async ownership design, then allocated disposable scratch test, followed by actual G3 ninth-read/random/boundary/contention measurement.

## Milestones
- M1: [fired 2026-11-13] /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-t64-sd-residency-draft-20261113 (send.json: sent=true, state=submitted).
- M2: not fired.
- M2: not queued; not fired.


## Pass 6 — model verification, unresolved actual contract

Ran the prototype's own host sanitizer and VR4300/o64 target check. Model tests and compilation passed; 960 executable text bytes, with `size -A` total 1,171 bytes including ELF metadata; `model_begin`/`fail` stack frames 72 bytes each. Because the actual callback refuses reads and abort/quiescence signals are simulated, this does not prove hardware completion/deadline or runtime lifetime/allocator constraints. No topic promoted based on the test. Stop broad discovery under the lead's current criterion; outstanding handoff is precise: obtain supported bounded SD+PI all-writers-idle proof (or async quarantined ownership), implement real allocated extent/arbiter binding, then perform error-injection and row+Engram physical tests. M1 queue64 SENT (receipt 2026-11-13T16:55:42.985387Z); reply collected 2026-11-13T17:19:06.311784Z with no new source/conclusion/physical authorization; M2 not fired.


## Pass 7 — allocation prototype checked; integration handoff

Inspected the packer-side geometry and manifest functions and ran its three unit tests successfully. The geometry helper explicitly returns `free_space_verified: false`; candidate start is merely Engram end, and tests only check bounds/overlap/shape. No allocator-produced row extent, final image relocation proof or runtime manifest exists. Hence exact LBA ownership is now an evidenced blocker rather than only a gap. Conditional shape-only 24k/32k feasibility does not imply allocated card/image/runtime feasibility. Full findings and required gates are in `SYNTHESIS.md`; integration Bead is `t-train.8.11` (lead `tensor64-lead`).

Topic status: API/cache/alignment and source scheduling deep; real timeout quiescence unresolved. LBA/packer ownership not satisfied. Actual RDRAM lifetime/peak and row cache policy unknown. Next-token prediction hit rate unknown. 24k/32k calculations remain shape-only, no candidate image. Physical ninth-read gate remains unrun. M1 queue64 pending/not sent (not fired); M2 not fired.


## Pass 8 — runtime consumer and generated-token ordering

Source-inspected `guest_binding.h`, `input_row.h`, `e2e_core.c` and `main.c`: synchronous callback copies/decodes packed row into state at S_EMBED, then packed bytes may be reused; current DMA buffer 320 B aligned64, proposed sector stage must be 512 B. Optional cache off by default; W=16 adds 4,080 row+60 token bytes, W=32 adds 8,432+124; these do not establish total live RDRAM or hit rates. The generated next token becomes known only when e_step returns argmax; caller then Engram-prefetches it before following step. Prompt prefill is known-token case. Focused guest fake tests passed cache modes 0/1/16; no real SD. Findings, normalized commit/path sources and constraints added to synthesis.

Topic updates: API/cache/DMA source behavior deepened; LBA allocation remains unproven; actual static-buffer placement/peak/stack still unknown; prefetch ordering is source-known but hit rate unknown; no candidate 24k/32k built and no physical ninth-row test. M1 queue64 SENT (receipt 2026-11-13T16:55:42.985387Z); reply collected 2026-11-13T17:19:06.311784Z with no new source/conclusion/physical authorization; M2 not fired.


## Pass 9 — M1 send receipt

Verified actual Web run `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-t64-sd-residency-draft-20261113`: `send.json` has `sent: true`, `state: submitted`, model GPT-6; no reply/output artifact was present at that verification. This was a historical snapshot; reply collection is recorded above. M1 fired; M2 remains unfired. The send receipt arrived after Pass 8 analysis; the current local synthesis contains source-backed consumer/cache/token-order findings. Do not claim Web response or M2 completion until files/admission verify them.

## Pass 9 — source-to-physical boundary and next gate
Pinned libdragon trunk and preview both use synchronous `sc_card_rd_dram`/`sc_card_rd_cart`; `FF_USE_FASTSEEK=0` and upstream open PR #961 do not publish durable file LBAs. Pinned SC64 `sd_read_sectors`/bootloader lacks a bounded all-writers-idle acknowledgement for every failure. Verified source-code BRAM/SDRAM arbitration and corrected the top-level row-crossing fraction to 7/15 (reset blocks), 16/32 (continuous). Physical 2026-10-17 blocking random 512B p50/p99 0.793/0.839 ms is separate from 2026-10-21 raw BRAM 0.834 ms, 0.211 ms exposed; neither measures the added row+Engram path. Host tests: 3/3 row tests, sanitized fail-closed transport and VR4300/o64 build pass. Full integration gate and shape figures are in pass 9 of SYNTHESIS.md. Decision: shape-only conditional interest, no adoption or device writes. Next: a verified immutable allocation plus lifetime/abort contract; then only approved physical disposable-scratch and G3 ninth-read tests. M1 sent 2026-11-13T08:50:17-08:00, response absent; M2 not sent.
Pass 9 exact-command correction: a packed row spanning two adjacent sectors may require one 2-sector SC64 SD_READ command and 1,024-B PI copy, not necessarily two 1-sector commands. With eight one-sector Engram lookups, distinguish nine SD commands / ten sectors from ten SD commands / ten sectors; existing one-sector C row reader cannot decode a packed row without a new format/CRC contract. No physical timing inferred.


## M1 reply collection state
Lead confirms reply.md+done in the submitted run. It repeats the conditional/fail-closed decision and existing measurements/tests. No new primary sources or physical authorization; M2 not fired. Earlier no-reply lines describe prior snapshots and are superseded.

R7 exact queries: (1) `site:elm-chan.org/fsw/ff/doc/expand.html f_expand contiguous file allocation FatFs`; (2) `site:elm-chan.org/fsw/ff/doc FatFs f_expand contiguous clusters reallocate file truncate`; (3) `site:elm-chan.org/fsw/ff/doc/expand.html f_expand file must be truncated writable zero size 4 GB`; (4) `site:elm-chan.org/fsw/ff/doc/sfile.html FIL structure application must not modify member sector buffer stack`; (5) `site:elm-chan.org/fsw/ff/doc/appnote.html FatFs re-entrant same volume disk control layer synchronization`.


Correction: pinned `ff.c` does contain conditional `f_expand` and Fast Seek implementations; config disables both. Earlier “no implementation” phrasing is superseded. Actionable allocation question is whether enabling the API in this pinned build and provisioning a verified immutable contiguous file can deliver manifest-bound owned extents without conflicts; then prove disk-control serialization, buffer retirement/timeouts, runtime peak and authorized physical row+Engram behavior. Web M1 reply was read: no new source, conclusion change, or physical authorization; M2 remains unfired. Stop at this sourced actionable unknown; explicit incomplete handoff, no generic search.


Pass 15 refinement (official FatFs docs already in SOURCES.tsv): exact candidate allocation is `f_expand(fp,size,1)` after truncate-to-zero on writable FatFs with feature enabled; bytes are undefined and need image write/hash verification. `opt=0` is only a next-allocation hint conditional on no intervening allocation. Fast Seek CLMT uses `(fragments+1)*2` DWORDs and removes later FAT traversal after map creation; single contiguous run implies four entries. FIL internal LBA access remains nonportable, so prefer `f_read` path. These improve the integration prescription but do not prove pinning, timeout retirement, peak memory, or physical row+Engram viability. Existing corpus only; no new source/count or saturation.


Pass 16 build evidence: isolated target compile of pinned libdragon FatFs `ff.c` with pinned config succeeds; toggling only `FF_USE_EXPAND`/`FF_USE_FASTSEEK` on also compiles and exports `f_expand`. Object `.text` grows 31,456→33,352 B (+1,896), `.bss` remains 1,136 B. This makes feature enablement a demonstrated source-level build option, not a dependency replacement requirement. Scope limit: not full linked ROM/runtime; target layout probe shows `sizeof(FIL)=96` both configs and existing field offsets unchanged, with conditional `cltbl` at offset 92 consuming tail padding. Keep config consistent at source level; remeasure if FatFs configuration/pointer model changes. Does not close allocation ownership, writer quiescence, RDRAM peak, or physical performance. Raw sources/object artifacts and command context in `/Volumes/NVM/AI_Agent_Runtime/tmp/fatfs-feature-build/`; no new source identity, saturation claim, or M2.


Pass 17: Fast Seek layout probe narrows ABI uncertainty for pinned target config: `sizeof(FIL)` stays 96 B; existing offsets identical; `cltbl` at byte 92 fits final 4-byte tail padding. Not a full linked/runtime proof. Pass 16 generic layout-change caveat is superseded for this exact configuration only.


Pass 18: RAM-backed FatFs host sim from pinned ff.c passed both 24,576- and 32,768-sector files: `f_expand(opt=1)`, deterministic sector writes, reopen read-only, fast-seek CLMT count 4 (one fragment), and five random 512-B read comparisons per size. Harness config also disabled LFN/exFAT/64-bit LBA for host FAT32, so not exact libdragon config or physical card. Confirms file API/contiguous-allocation flow in source, not allocation ownership or media behavior. Relevant exact next validation: full target dependency build under production configuration and disposable-card extent/data verification; physical timing/abort/peak remain open.


Pass 19 exact-format extension: generated row+236-zero+CRC sectors in host FAT file; both 24k/32k extents reopened and five random `f_read` sectors each passed the repository C `t64_row_validate` and byte comparison. This is simulated file-API validation, not C `t64_row_fetch` physical-LBA backend or target/card test. Confirms encoding/interface compatibility at sector payload level only.


Pass 20 exhaustive check: all N sectors for N=24,576 and 32,768 read exactly once in pseudo-random permutation via Fast Seek/f_read; each passed C validator and exact expected-sector comparison; one-fragment CLMT (4 entries). Simulated disk/config only; physical endpoints, card persistence/mutation, target diskio, memory/latency remain open.


Pass 21 memory accounting: target `-O2 -fstack-usage` on pinned/enabled FatFs records `f_read=104 B` both, enabled `f_lseek=128 B` vs pinned 96 B, `f_open=176 B`, `f_close=48 B`, `f_expand=120 B`. Pair with `FIL=96 B`, one-run CLMT=16 B, sector stage=512 B. These do not sum to peak; call graph, diskio/SC64/PI/interrupt/caller stacks, volume state, and app lifetimes absent.


Pass 22: current pinned config has `FF_FS_REENTRANT=0`, `FF_USE_LFN=1`, `FF_FS_TINY=1`, 512-B sectors. FatFs appnote: same-volume calls aren't thread-safe unless configured with OS mutexes; reentrancy only protects filesystem objects, not all disk-control calls. Because Engram raw SC64 calls bypass FatFs, require one outer arbiter spanning row `f_read` and Engram sectors, through DMA/PI completion, or a proven shared scheduler. Mutex-only won't establish media serialization. Failure quiescence remains open.


Pass 23 measured component memory: pinned-config target `sizeof(FATFS)=600 B`, `sizeof(FIL)=96 B`; one-run CLMT=16 B and stage=512 B. Enabled FatFs object static `.bss/.sbss=1,138 B` (LFN/exFAT scratch + volume pointer table + Fsid). Subtotal 2,362 B, excluding call-chain/interrupt/diskio/arbiter/application memory; not whole RDRAM peak. Added pinned `ff.h` source identity; unique source count 33.

## M1 verified reply disposition
Read the collected five-line reply in `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-t64-sd-residency-draft-20261113/reply.md` (lead acceptance packet: `.../20261113T171838Z/PACKET.md`). It reports commit `fd161b2c`, existing tests/measurements and conditional decision; no new source, changed conclusion, or physical authorization. Supersedes earlier no-reply/absent snapshots. M1 remains SENT/replied; M2 not fired. Keep incomplete at allocator-owned immutable extent, bounded transport ownership/timeout, total runtime-memory peak, and authorized physical G3 row+Engram evidence; no broad search or quiet-round churn.

## Pass 24 — exact pinned FatFs-to-SC64 wait semantics
Opened pinned `debug.c` and re-inspected `cart.c`: FatFs disk_read forwards to synchronous `cart_card_rd_dram`/`sc_card_rd_dram`; SC64 busy polling in `__sc_sync` is unbounded; successful SD→RDRAM path cache-maintains then starts PI DMA and blocks in `dma_wait`; error path restores cart access and returns but shows no explicit abort/reset/flush. This is the source-backed actionable ownership gap: no bounded deadline, and no proven safe stage reuse on failure. Added pinned debug.c to ledger; source total now 34 unique normalized identities. Existing conditional decision/fail-closed policy unchanged; M1 reply added no physical authorization; M2 not fired.

## Pass 25 — controller timeout narrows, not closes, quiescence gap
Opened pinned SC64 v2.19 `sd.c`/`cfg.c`: controller data phase polls SD+controller-DMA busy under `DAT_TIMEOUT_DATA_MS=5000`; timeout/error requests DMA STOP and SD STOP|FIFO_FLUSH then returns error. There is no post-abort busy-clear poll. This refines Pass 24: device-side SD attempt is bounded, but N64 `__sc_sync` and PI `dma_wait` remain unbounded, and no end-to-end post-abort idle acknowledgement proves stage reuse. 5s is a fault ceiling, not acceptable token latency. Added both exact commit/path source identities; source ledger total 36 unique identities. No physical failure asserted; M1 no new authorization, M2 not fired.

## Pass 26 — deadline/API incompatibility
Derived from the already pinned C reader, libdragon `cart.c`/`dma.c`, and SC64 v2.19 `sd.c`: reader callback must implement nonzero deadline and hold borrowed stage until every writer stops; stock sync call has no caller deadline (`__sc_sync`/`dma_wait` unbounded) and firmware's fixed 5-s data timeout lacks post-abort idle confirmation. A wrapper timeout that returns while I/O continues violates memory ownership; waiting can overshoot deadline. Exact integration decision: lower-level bounded completion+abort-idle protocol with stage quarantine, or asynchronous job API with independent retained stage. No hardware outcome inferred; no new source identity. M1 replied/no adoption change; M2 not fired.

## Pass 27 — timeout recovery can block in CMD12
Exact SC64 v2.19 `sd.c`: after bounded 5-s `sd_dat_wait` timeout, caller aborts data/DMA then invokes CMD12; shared `sd_cmd` busy-polls `SD_SCR_CMD_BUSY` with no timeout. Thus controller data phase is bounded but entire error-return path may not be. STOP/flush has no post-abort idle poll, and outer CFG command completion/error does not establish SD-DMA idle. Refines Pass 25: no end-to-end bounded abort/return/retirement guarantee. New action: bound stop-command path and positively acknowledge all SD/PI writers idle before stage reuse, else quarantine. No physical hang inferred; no new source identity/M2.
