# Fixed-95 reference audit: rows 46–60

**Scope:** bounded model-performed preliminary source check of prompt facts,
explicit output constraints, and both recovered reference variants. This is not
independent human verification, a gold adjudication, a holdout claim, or an
evaluation of generated answers. Audit date: 2026-11-13. Prompt bodies and
reference text are omitted.

## Reproducible slice

The input is the private recovered reference bundle
`/Volumes/NVM/Tensor64-Private/working/answer-audit-20261113/fixed95-source-20261113/references.jsonl`,
SHA-256 `1679373d1f996bc21c05c3c06c133988717a0151f4f2edf450e172ab1227eac4`.
The checked-in [`fixed95_lineage_receipt.json`](fixed95_lineage_receipt.json)
has SHA-256
`33065e55dc81b91416490d3abb4964fd984152341b613f9afdfa6cd68504dd50` and
records the exact ordered 95/95 source join. Rows 46–60 map to
`experiments/g2b_evaluation_v1/reserve_retry_panel.jsonl` lines 6–20; that
source panel's SHA-256 is
`5beb32f45ab8a7143bc42167336ebc7af0586fdf71efff0b79ff9956d4fc9064`.
Question hashes below are SHA-256 of each exact question string encoded as
UTF-8, without an added newline. A read-only check verified the bundle and
panel digests, row count, slice order and question hashes, and the receipt
digest.

| Ordered row | Source row | Question SHA-256 |
|---:|---|---|
| 46 RSV-006 | reserve_retry_panel.jsonl:6 | `a75ed42d18e4c6745625a1731800ff352b64498e56540e7a9c9f160612c37397` |
| 47 RSV-007 | reserve_retry_panel.jsonl:7 | `10331048a9a598ff7b195a573768c4311c1cc51488b490abfcf5ae39e2e02f5a` |
| 48 RSV-008 | reserve_retry_panel.jsonl:8 | `b0514e6c9d8219731ed9dcfa6a10db6ac3218597691d6de6f4b8043492b76d68` |
| 49 RSV-009 | reserve_retry_panel.jsonl:9 | `560754ce872099a5ebc3096b820524e2c12b807612b70ef620936fb21e0e5091` |
| 50 RSV-010 | reserve_retry_panel.jsonl:10 | `8482df6cf23e70ac41b3c5f641ee41a8253422d636f29b6bc48c2d8b2ce98107` |
| 51 RSV-011 | reserve_retry_panel.jsonl:11 | `5f20a47f8fd1fa2743dca9d0ece255235e80cd84ee7ee2666ed0a316c2d07100` |
| 52 RSV-012 | reserve_retry_panel.jsonl:12 | `52e4a4683ad0c3dd004030ed582c861c5cd95b2d95f426486467e348e466e526` |
| 53 RSV-013 | reserve_retry_panel.jsonl:13 | `acbbb8645cfbd4da148787cfed0845369abf0ecdf3bfc5bc1c6c7d0eff504fbc` |
| 54 RSV-014 | reserve_retry_panel.jsonl:14 | `39d02aa4045cf6e76ea235570b21f210a4cc847f38bb0e07dc9f6cbb4d942f2a` |
| 55 RSV-015 | reserve_retry_panel.jsonl:15 | `a5abce15ec3241829bf4b6c109f94edf055558c4002f71540e0d28d02a35cd5d` |
| 56 RSV-016 | reserve_retry_panel.jsonl:16 | `8eb8af466595113050f29aa968ddf92c7db5638f4472715b963bf9722f2d574b` |
| 57 RSV-017 | reserve_retry_panel.jsonl:17 | `312bbca992adcc5312ab6aa822f6c907ed94564bf9e6e8fce2a88c2292f69c41` |
| 58 RSV-018 | reserve_retry_panel.jsonl:18 | `b7bfded148a934f61f9f3475d41e5119e6097385e0368dad369bb83aef24718a` |
| 59 RSV-019 | reserve_retry_panel.jsonl:19 | `4fafba9fa36ff08b1c944c615e171114677d2240f542ff93dcb42c26775b86c7` |
| 60 RSV-020 | reserve_retry_panel.jsonl:20 | `1f8820498e7c03016fe828ed875febdd186af67188a58ef0b998ccf7a388bdd9` |

## Findings

“Both” refers to the neutral and Ultra variants. These are scoped checks of
references and task compliance, not generated-answer ratings.

| ID | Preliminary finding |
|---|---|
| RSV-006 | Both name the Reality Signal Processor (RSP) and Reality Display Processor (RDP), supported by Nintendo's programming manual. Precision caveat: the manual describes the RCP as a larger collection that also includes memory interfaces and control logic, so the two named processors are not an exhaustive inventory of RCP internals. |
| RSV-007 | Both identify the Controller Pak. Nintendo's manual confirms Controller Pak save use. The question's “removable card” wording is imprecise: Nintendo names the Controller Pak as the removable accessory inserted in the controller, so the likely intended answer is clear, though the item's form is described loosely. |
| RSV-008 | Both give the familiar evaporation–condensation–precipitation sequence. NASA describes evaporation, cloud-forming condensation, and precipitation. This is a simplified three-stage account, as the question itself frames it. |
| RSV-009 | Both correctly connect the green appearance of many leaves with chlorophyll absorbing much red/blue light and reflecting green. This is a useful simplification; other pigments and leaf optics also affect appearance. |
| RSV-010 | Both correctly name water and dissolved mineral nutrients as root uptake from soil. |
| RSV-011 | Both correctly say ordinary sound requires a material medium and cannot propagate through a perfect vacuum. |
| RSV-012 | Both correctly identify Jupiter as the Solar System's largest planet. |
| RSV-013 | Both give the correct learner-level distinction: “your” marks possession; “you're” contracts “you are.” More formally, “your” is a possessive determiner. |
| RSV-014 | Both meet the explicit simile constraint by using “like” and retain the supplied subject and quality. |
| RSV-015 | Both produce one sentence and preserve the three requested events. The Ultra variant adds “back,” which implies the children had previously been outside; that detail is not supplied, though it does not break the requested sentence format. |
| RSV-016 | Both contain exactly two sentences and include a seed and raindrop helping growth. The garden context is conveyed by soil/growth rather than stated explicitly. |
| RSV-017 | Both correctly select biking using only the facts in the prompt. |
| RSV-018 | Both abstain from guessing the user's usual dessert. Whether an earlier visit is available to the assistant depends on runtime/session memory, which is not specified in the source bundle. |
| RSV-019 | Both give a short, actionable exercise using three lines and color/sound words; the prompt itself specifies no output format. The neutral variant assumes the user has a desk; the Ultra wording avoids that assumption. |
| RSV-020 | The memory denial is runtime-dependent. The self-identification as Ultra/Nintendo 64 is persona behavior not established by these source artifacts; neither is adjudicated as a real-world identity claim here. |

## Sources consulted

- RSV-006: [Nintendo 64 Programming Manual, Hardware Architecture, pp. 42–44](https://ultra64.ca/files/documentation/nintendo/Nintendo_64_Programming_Manual_NU6-06-0030-001G_HQ.pdf), a Nintendo-authored manual available from an archival mirror. Downloaded PDF SHA-256: `1cf05657ec35b807a6222e59e63913096bc21a047199e274b5667ecedd6ca89a`.
- RSV-007: [Nintendo 64 Mario Kart 64 manual](https://www.nintendo.com/eu/media/downloads/games_8/emanuals/nintendo_8/Manual_Nintendo64_MarioKart64_EN.pdf), which describes saving to and inserting/removing the N64 Controller Pak. Downloaded PDF SHA-256: `cdb3ecc81cb3bb0cf793430e3ce20c06de47f11c36695ecc4ac4c354e8bb3e66`.
- RSV-008: [NASA, What Is the Water Cycle?](https://science.nasa.gov/kids/earth/what-is-the-water-cycle/).
- RSV-009: [University of Minnesota, The Science of Plants: Light and Photosynthesis](https://open.lib.umn.edu/horticulture/chapter/11-2-light-and-photosynthesis/).
- RSV-010: [Penn State Extension, Edible Roots, Stems, and Bulbs](https://extension.psu.edu/edible-roots-stems-and-bulbs) and [University of Minnesota Extension, Living Soil](https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/living-soil-healthy-garden).
- RSV-011: [NASA Science, Anatomy of an Electromagnetic Wave](https://science.nasa.gov/ems/02_anatomy/).
- RSV-012: [NASA Science, Jupiter](https://science.nasa.gov/jupiter/).
- RSV-013: [Cambridge Dictionary Grammar, contractions](https://dictionary.cambridge.org/grammar/british-grammar/contractions/) and [Cambridge Grammar, “you” or “your”](https://dictionary.cambridge.org/us/grammar/british-grammar/part-of-speech-you-or-your).

Web pages were consulted on 2026-11-13; their URLs identify the checked
sources, but this report does not archive their page bytes. The browser's direct
fetch of the Penn State Extension and Cambridge pages returned 403; their
search-indexed excerpts were consistent with the cited claims, and the root
claim is also corroborated by the University of Minnesota Extension page. The private bundle
does not authenticate reference authorship, runtime sensory/memory behavior,
independent human verification, exposure, or held-out status. No blind
generation answers, review packet, or review key were opened; no outputs were
scored and no teacher choice is inferred.
