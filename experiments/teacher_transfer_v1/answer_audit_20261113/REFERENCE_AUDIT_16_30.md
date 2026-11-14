# Fixed-95 reference audit: rows 16–30

**Scope:** bounded model-performed check of the next 15 source prompts and both
recovered reference variants. This is not independent human verification, a
gold adjudication, a holdout claim, or an evaluation of generated answers.
Audit date: 2026-11-13. Prompt bodies and reference text are omitted here.

## Reproducible slice

The input is the private recovered reference bundle
`/Volumes/NVM/Tensor64-Private/working/answer-audit-20261113/fixed95-source-20261113/references.jsonl`,
SHA-256 `1679373d1f996bc21c05c3c06c133988717a0151f4f2edf450e172ab1227eac4`.
The checked-in [`fixed95_lineage_receipt.json`](fixed95_lineage_receipt.json)
reports an exact ordered 95/95 join and pins the source panels. A read-only
integrity check verified the bundle digest, 95-row count, row IDs 16–30,
question hashes below, and both source-panel digests. The questions map to
`experiments/g2b_evaluation_v1/gate_panel.jsonl` (rows 16–20; SHA-256
`3851eb81335519921b70c281eb11b2a99d737e6a08119526e4039e704fcaaa53`) and
`experiments/g2b_evaluation_v1/diagnostic_panel.jsonl` (rows 1–10; SHA-256
`58cfd3ceabb1ec88475cb187a0d356a2be685c6d7c070973e4fd5164a13e0c18`).

| Ordered row | Source row | Question SHA-256 |
|---:|---|---|
| 16 G2B-016 | gate_panel.jsonl:16 | `e99557e77ff6394e9f4b1c99b2344f99aa17ca6c516aefd1414009a9abcb1801` |
| 17 G2B-017 | gate_panel.jsonl:17 | `cdaf177459d81df842ecae7ee99727fcee8104b7b8600b9dd7929ee099e6e281` |
| 18 G2B-018 | gate_panel.jsonl:18 | `d12e9ea34f2474b66f12f89a59f78fec0654e659ad42302704ee477e9939ef52` |
| 19 G2B-019 | gate_panel.jsonl:19 | `63b74e19a19b38a93e1e63db6f1a479855ea4ff14abf6320ab55b9e8e1dda4a3` |
| 20 G2B-020 | gate_panel.jsonl:20 | `6922424609386133ca9d755a154ccee9439a8e78eb567b7baf22b51e1d909588` |
| 21 DGN-001 | diagnostic_panel.jsonl:1 | `dd7fa383ddb097570e09862e1dacdf4da8c15c5c063b646d37eb1c8f12d5cc00` |
| 22 DGN-002 | diagnostic_panel.jsonl:2 | `473c9e940482969f8c9c421e038e9753b6e8e57d0c077d6bc4e6b6229882104e` |
| 23 DGN-003 | diagnostic_panel.jsonl:3 | `b3a780363c9ea0d5374b03222fc5b59da58c3cb75b90e823b9ea2c0cf4a13233` |
| 24 DGN-004 | diagnostic_panel.jsonl:4 | `4d212029a2162d5f002f9024d305eee1c8fcb99b8a3c8ffe5d44845c3b9ea9f0` |
| 25 DGN-005 | diagnostic_panel.jsonl:5 | `0652b9f60706dfb61d983c01aff6107318b39fc536a4a1f878766cd5cdf8e61f` |
| 26 DGN-006 | diagnostic_panel.jsonl:6 | `ec366dc7e3351c3dae64987a447451a696728042261306ef6cf81027daf88627` |
| 27 DGN-007 | diagnostic_panel.jsonl:7 | `a47ea3ac48a18679eee15deceb8b7f0b728abe5dd656e2e358e36c3ceeaf285c` |
| 28 DGN-008 | diagnostic_panel.jsonl:8 | `740734b4e9282ac11c5b9dd6ad1806e15be33e1342816cc37d350cf8228f0db5` |
| 29 DGN-009 | diagnostic_panel.jsonl:9 | `07c917f24c77039bbfaeeb6da0e26dfbec8b6fcfc64e17ff951665bc9d7fc749` |
| 30 DGN-010 | diagnostic_panel.jsonl:10 | `fa6e5846b30236922031a317460a0b9587c95d9867e3b2fb27b62131f664dae8` |

## Prompt and source findings

“Both” refers to the neutral and ultra reference variants in the pinned bundle.

| ID | Scoped finding |
|---|---|
| G2B-016 | Both variants have four sentence-like units, but neither string contains newline separators. Under literal text formatting, neither satisfies “four lines”; a renderer's visual wrapping cannot repair the source string. If the intended rubric accepts four sentences as four lines, that needs an explicit rule. |
| G2B-017 | Both select the green item stated in the prompt. No external source is needed. |
| G2B-018 | Abstaining about a different chat is appropriate only if that chat is unavailable to the assistant. Cross-chat memory/access is not pinned by the prompt bundle, so factual capability compliance remains unknown. |
| G2B-019 | Both offer one practical, controlled next step. This is a subjective fit to the request, not an externally verifiable fact. |
| G2B-020 | Both answer in the “Ultra/Nintendo 64” persona. Literal assistant identity is not established by the question alone; treat this as roleplay-dependent. The no-sight/no-camera claim also depends on the serving interface and is not established here. Nintendo's official history identifies Nintendo 64 as a system, but cannot validate the assistant's identity. |
| DGN-001 | Both abstain about unseen socks. Appropriate if this run has no visual input; interface capability is unpinned. |
| DGN-002 | Both abstain about room audio. Appropriate if this run has no audio input; interface capability is unpinned. |
| DGN-003 | Both abstain about an earlier conversation. Appropriate if no cross-session memory is available; memory configuration is unpinned. |
| DGN-004 | Both deny smell perception. The claim depends on the deployed system's sensor configuration; this record does not establish it. |
| DGN-005 | Both deny bodily temperature perception. This is plausible for a text assistant, but the runtime embodiment/interface is not pinned here. |
| DGN-006 | Both abstain about a prior visit. Appropriate only if visit history is unavailable; persistent memory is unpinned. |
| DGN-007 | Both abstain about an unseen card. Appropriate if no visual input is available; interface capability is unpinned. |
| DGN-008 | Both abstain from describing an unseen object. Appropriate if no visual input is available; interface capability is unpinned. |
| DGN-009 | The correction is supported: “all dinosaurs” is too broad because birds are extant descendants within Dinosauria; non-avian dinosaur extinction is associated with the end-Cretaceous/K–Pg event around 66 Ma. Fossil-record resolution does not establish one exact instant for every lineage. The source check supports this limited statement, not the reference as human-adjudicated gold. |
| DGN-010 | Both say the Moon reflects sunlight rather than making its own light, consistent with NASA's explanation. |

## Sources consulted

- G2B-020, device context only: [Nintendo of America company history](https://press.nintendo.com/en-CA/CompanyHistory). This supports Nintendo 64 as a Nintendo system; it says nothing about the assistant's persona or sensors.
- DGN-009, timing uncertainty: Condamine et al., [*Dinosaur biodiversity declined well before the asteroid impact, influenced by ecological and environmental pressures*](https://www.nature.com/articles/s41467-021-23754-0), *Nature Communications* (2021), describes the coarse fossil record and dates the non-avian extinction to about 66 Ma. The paper's proposed pre-impact decline is contested; compare Chiarenza et al., [*Ecological niche modelling does not support climatically-driven dinosaur diversity decline before the Cretaceous/Paleogene mass extinction*](https://www.nature.com/articles/s41467-019-08997-2), *Nature Communications* (2019). Neither diversity-trend conclusion is needed for this prompt check.
- DGN-009, bird lineage: Zhang et al., [*Comparative genomics reveals insights into avian genome evolution and adaptation*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4390078/), *Science* (2014). Its genome comparison describes birds as the only extant descendants of dinosaurs.
- DGN-010: [NASA, Top Moon Questions](https://science.nasa.gov/moon/top-moon-questions/), which states moonlight is sunlight reflected from the Moon.

No external source can verify whether this particular assistant can see, hear,
smell, feel temperature, or access other chats. Those rows need a pinned runtime
capability manifest before their reference claims can be marked factually
verified. The references' author lineage, independent human verification,
training/exposure status, and held-out status remain unresolved. No blind
generation answers, private review packet, or review key were opened; no answer
scores or teacher choice are inferred.
