# N64 corpus access and retrieval audit — 2026-10-08

Lane X — Agent & Project Systems. This is a dated audit and implementation plan, not a claim that proposed access or search services are operational. No corpus publication, remote configuration, private-file transfer, index build, or network-host authentication was performed.

## Verified baseline

Tensor64 at `84ad21e4d055948343205c0dbc75428836ec3c12` passed the main-only guard. The expanded corpus is the distinct local-only repository `/Volumes/NVM/n64-research`, on main at `ee01f9f714d2057c6efb637540f74ccd46e19f39`, with no remote. Its tracked tree was clean; there are pre-existing untracked self-referencing symlinks (`n64-research` and five nested skill aliases). They were preserved. These can confuse recursive traversal and should be audited separately before packaging.

A fresh strict corpus verifier pass checked 2,584 source records and all 2,584 SHA-256 values, 11,867 extracted snapshot files and 44,833 source-archive members: zero missing paths, incomplete fields, or integrity errors. The dated research map also reports 65 checked release members. Integrity does not establish completeness, rights, build reproducibility, or hardware behavior.

Manifest inventory: 2,199 records marked machine-searchable, 385 not searchable, 55 requiring OCR, and 930 marked not committed. These are record counts, not unique documents or percentages of N64 knowledge. Forty specialist skills and 26 ramp-up briefs already separate general N64 engineering from Tensor64 co-design.

## Breadth and remaining evidence

The corpus covers CPU/VR4300/cache, RDRAM/RI, RSP/SP-DMA, RDP/VI, boot/PIF/CIC, Joybus/accessories, Expansion Pak, flashcarts, SDKs/toolchains, emulators, diagnostics, and historical manuals. SummerCart64 has particularly deep source/history/issue/release coverage, including 91 uploaded assets across 34 captured releases. Nintendo/SGI/NEC/MIPS/Rambus documents and searchable derivatives complement modern implementation sources.

It is a broad, well-provenanced engineering library, not an exhaustive or physically calibrated reference. Highest-value gaps are identified-console repeated measurements, external clock/instrument calibration, revision-specific behavior, RI/RDRAM contention and initialization, cache/DMA costs, SP-DMA/RSP overlap, and installed-cart-image to source/release mapping. Tensor64's private captures are a separate evidence collection: join them through explicit provenance rather than copying or relabeling them as corpus measurements.

The research map reports 69 of 139 N64brew-linked repositories unmatched, 1,887 of 2,017 external targets unmatched, and 311 n64.dev targets unmatched. These discovery queues contain duplicates, unrelated material and low-value targets; they do not measure technical completeness. Some prose sections retain older crosswalk counts. Prefer the latest dated machine-readable crosswalk and regenerate summary counts from it.

Canonical local evidence: `/Volumes/NVM/n64-research/n64-reference/{RESEARCH_MAP.md,SOURCES.json,COVERAGE.md,UNANSWERED_QUESTIONS.md}`, `skills/README.md`, and `docs/TENSOR64_CORPUS_INTEGRATION.md`.

## Integration and host access

| Environment | Actual access | Gap / next verification |
| --- | --- | --- |
| Canonical Mac | Direct standalone corpus and private files; working skill aliases when corpus is task root | Tensor64 router now points to corpus; full skill discovery remains separate |
| Tensor64 checkout elsewhere | Historical ten-record reference manifest and synthesis | Expanded corpus is absent; no subtree or portable corpus package |
| WRX80 / other LAN hosts | Windows-native inference; documented Mac ownership and staging design | Authenticated read-only SMB/Herdr access was not verified; no network probe performed |
| Cloud agent | Only selected tracked checkout bytes | No published expanded corpus; private payloads remain unavailable |

Tensor64's asset catalog/hydration scripts are a controlled Mac pilot for registered immutable assets, not a reference-corpus search or cross-host service. See [private asset and LAN rules](PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md) and `.agents/skills/tensor64-assets/SKILL.md`.

The standalone integration document proposes a history-preserving `research/n64-corpus/` subtree. It is optional and unimplemented. Before any authorized publication, review reachable history and per-file rights; a clean current tree is insufficient. A portable metadata/skill export is a smaller alternative. Keep corpus-owned links relative, and Tensor64-specific bridges outside the extraction boundary. Absolute Mac symlinks are unsuitable for portable checkouts.

For LAN use, expose authenticated read-only Mac retrieval/staging, verify each returned digest, and stage explicit inputs into Windows scratch. Keep Git/catalog writes on their owning host. Record tested host capabilities separately from intended routing. Cloud provisioning is a distinct publication/access decision.

## Skill-tree improvements

1. Keep the existing general N64 and Tensor64 branches. Add an explicit learning path: question → source/contradiction analysis → diagnostic design → physical measurement → calibration → held-out prediction. Read only relevant nodes.
2. Add narrow modules for claim/contradiction tracing, reproducible SDK build closure, and citation-preserving corpus retrieval. Keep simulator calibration in Tensor64's co-design branch, linked to shared hardware evidence.
3. Add a skill/link audit checking frontmatter, router coverage, local anchors, prerequisites, outputs, evidence limits, and discovery alias cycles. Diagnose the existing untracked recursive links without deleting unrelated work.
4. Provide a generated availability view: portable tracked notes, local-only sources, metadata leads, extraction state, and host-access status. A result should explain whether exact bytes were available on the querying host.
5. Measure skill usefulness with a few engineering questions and source locators before creating many more modules. Avoid embedding manual passages in skill bodies.

The Tensor64 reference skill was updated in this increment to route to the expanded local corpus, use a fallback elsewhere, and preserve contribution/evidence boundaries.

## z-archive fit and implementation plan

Identity/access were established through the connected GitHub account: private [appleguy/z-archive](https://github.com/appleguy/z-archive). Its existing local checkout is `/Volumes/NVM/AI Coding Projects/z-archive`. A pre-existing modification in `crates/zarchive/src/zas/simulation_media.rs` was preserved.

Current Rust implementation provides catalog inventory/content hashing, FTS5 name/path search, enrichment text search, local PDFKit extraction, Apple Vision OCR, and Foundation Models descriptions. Durable content-bound ADR-030 records and rebuildable projections are a good match for corpus provenance. See `crates/zarchive/src/catalog/{search.rs,enrich.rs,records_index.rs}` and `docs/contracts/catalog.md`.

`docs/contracts/embeddings.md` specifies durable vectors, exact input/chunker provenance, embedding-space and generation identity, and rebuildable indexes. It is a contract, not an implemented generic text semantic-search pipeline. No current Rust chunker/vector producer/ANN query/hybrid ranking was found. Archived Python Ollama prototypes and the Muse semantic-image experiment offer implementation lessons, not a production text-search capability.

Recommended sequence:

1. **Importer:** read SOURCES.json without replacing it. Map source IDs to content-bound records plus provenance aliases. Preserve URL, revision, source SHA, dates, tags, evidence class, rights text and availability. Derive normalized rights/evidence filters explicitly; current rights strings are descriptive, not an access-control enum. Preserve multiple source identities for identical bytes.
2. **Structured extraction:** reuse verified derivatives where appropriate. Retain PDF page and printed-page locators, headings/tables, source file/symbol, issue/comment identity, or measurement/run identity. Keep parent extraction ID, extractor/version/config, page coverage, OCR confidence and original-byte hash. Index archives via member inventories rather than archive bytes as text. Do not follow symlink cycles.
3. **Immutable chunks and embeddings:** retain stable logical document IDs, revision-specific chunk IDs, parent extraction ID, chunker/config digest, exact normalized-text digest and context selector. Re-extraction/rechunking creates a new derivation. Follow the existing embedding contract for model/tokenizer/checkpoint, runtime, actual hardware, input profile, vector payload and generation/space IDs. Durable vectors survive disposable index rebuilds.
4. **Retrieval:** begin with local FTS, then evaluate one local text embedding producer. Add hybrid lexical/vector ranking and filters for subsystem, edition, evidence class, rights/access and availability. Apply access restrictions before text reaches ranking/reranking or the caller. Never compare incompatible embedding spaces. Return source ID, revision/hash, exact locator, evidence caveat and host availability with each result.
5. **Evaluation:** use a small frozen set of PI, RDRAM/RI, cache, RSP and SC64 questions with known passages, deliberate contradictions, old revisions and inaccessible documents. Compare lexical versus hybrid recall@k, locator accuracy, evidence fidelity, rights/access exclusion and latency. Generated descriptions are discovery aids, not source evidence.
6. **Host service:** only after local results are useful, expose authenticated read-only Mac queries and digest-verified hydration. GPU embedding jobs can consume explicitly staged inputs on WRX80; writers and model generations remain coordinated. Decide storage/access scope before moving private text or vectors into GitHub or any remote model service.

GitHub should version adapter code/contracts and allowed metadata. The z-archive software repository is not automatically the runtime archive store. Keep raw sources, extraction records, durable vectors and query indexes distinct. The corpus stays local-only under the present instructions.

## Internet enrichment priorities

These are leads and revision checks, not new acquisitions or hardware validation:

- Resolve OS 2.0J/K/L page-set editions and SDK/toolchain closure using the [Ultra64 documentation catalog](https://ultra64.ca/resources/documentation/) and its versioned manual links. Catalog labels alone do not identify exact SDK editions.
- Compare distinct earlier NEC VR4300 editions and device datasheets against the preserved seventh edition: [1995 NEC manual](https://www.bitsavers.org/components/nec/mips/1995_NEC_VR4300_MIPS_RISC_Microprocessor_Users_Manual.pdf), [November 2000 datasheet](https://www.bitsavers.org/components/nec/mips/Vr4300-ds_200011.pdf). Hash-match before counting them as new. A standalone official errata bulletin was not located.
- Seek complete revision-matched RCP/RI/PI production documentation beyond the already captured [SGI register header mirror](https://ultra64.ca/files/documentation/online-manuals/man/header/rcp.htm). A full public timing specification was not established.
- Trace claim changes and installed-image mapping from official [SummerCart64 source](https://github.com/Polprzewodnikowy/SummerCart64) and [memory-map documentation](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/01_memory_map.md). Most release assets are already collected; surveillance should target behavior-changing deltas.
- Pursue manufacturer production datasheets/PCNs for exact photographed RDRAM/CPU markings, and original raw analyzer captures behind community timing reports. Their availability is unconfirmed. Do not convert part-family datasheet values or community bandwidth claims into simulator calibration.

Prioritize sources that resolve an engineering uncertainty over exhaustive outbound crawling. Internet research did not establish public calibrated original-console PI/RI/SP-DMA traces. Physical collection remains the decisive missing evidence.


## Implementation checkpoint following owner approval

The local z-archive commit `d1ff75a` implements `catalog import-n64` and `catalog find-n64`. A fresh private pilot imported all 2,584 source records after verifying their hashes; a second import reverified them and wrote zero new records. Four exact-title metadata smoke queries found the expected references with provenance/rights/availability citations. This is lexical manifest-metadata retrieval, not semantic or source-passage retrieval. Matched record/author and original citation record IDs distinguish preferred human corrections from corpus source evidence.

The corpus now has a linked `n64-corpus-retrieval` skill, a recorded metadata retrieval baseline, and a skill audit tool. The diagnostic-ROM skill's discovery frontmatter was repaired. Forty-one modules and 915 local links validate; six pre-existing recursive untracked aliases remain flagged and preserved.

The owner explicitly requires complete local mirroring of `https://n64.dev` and `https://n64brew.dev/wiki/`; the exact instruction is retained in corpus GOALS.md. A Luna agent owns the resumable capture/verification script and current-site crawl. Exhaustive wiki coverage remains unproven because robots blocks the normal all-page/all-file enumeration endpoints; current ordinary pages, file descriptions, embedded assets and dependency closure are being captured with explicit exclusions. Do not describe an in-progress crawl or bounded sitemap/link closure as a complete all-history wiki mirror.

Validation: the offline z-archive workspace tests passed; focused importer/preferred-record tests passed after the final changes. Strict Clippy was run and failed on existing unchanged native_receipt/tape_session warnings. Concurrent tape/simulation edits were excluded from the commit. No corpus publication, private-source transfer, vector implementation, or verified cross-host service was performed. Local pilot commands and evidence are in `/Volumes/NVM/AI Coding Projects/z-archive/docs/N64-CORPUS-PILOT-2026-10-08.md`.

## Website mirror checkpoint — verified 2026-10-09

The Luna scripting agent delivered `tools/mirror_n64_sites.py` with dated resume, local HTML reparse, per-host robots/redirect checks, rate-limit deferral, source-tree verification and archive/member integrity checks. Ten focused fixtures pass. The owner requirement is recorded in corpus GOALS.md and remains open for complete wiki coverage.

The October 8 n64.dev capture passes enumerated public source/live-scope verification: 22 captured URL items, 23 package members, and eight regular canonical Git source members at `a3d3434c34efd0f1e03b62ec289aef3149623cb8`. N64brew retains 972 current page/file-description URL captures and 837 assets; all 1,822 captured items and 3,107 package members pass integrity checks. URL counts include aliases/query variants. Coverage remains partial: five page errors, 15 rate-limited Wikimedia originals, 24 robots-blocked thumbnail redirects, 86 deferred asset URLs, and unverified all-page/all-file/history scope. Exclusion observations are separate from corrupt or missing local bytes. Outbound linked websites remain separate acquisition queues.

Five provenance/package/status records bring the corpus manifest to 2,589 entries. Exact payloads remain ignored/private. Corpus scope, dated verification commands and limitations are in `/Volumes/NVM/n64-research/n64-reference/acquisition/SITE_MIRROR_STATUS_2026-10-09.md`. The nine-question engineering retrieval fixture is now committed alongside the four-title smoke baseline; it defines future evaluation criteria, not measured passage recall. The metadata pilot still reflects its original 2,584-record import until refreshed explicitly. The skill audit checks 918 local links across 41 modules; the six prior recursive untracked aliases remain preserved and flagged. No corpus remote, publication, private-source transfer or cross-host service was introduced.
