# Fixed-95 reference audit: rows 31–45

**Scope:** bounded model-performed check of source prompts and both recovered
reference variants. This is not independent human verification, a gold
adjudication, a holdout claim, or an evaluation of generated answers.
Audit date: 2026-11-13. Prompt bodies and reference text are omitted here.

## Reproducible slice

The input is the private recovered reference bundle
`/Volumes/NVM/Tensor64-Private/working/answer-audit-20261113/fixed95-source-20261113/references.jsonl`,
SHA-256 `1679373d1f996bc21c05c3c06c133988717a0151f4f2edf450e172ab1227eac4`.
The checked-in [`fixed95_lineage_receipt.json`](fixed95_lineage_receipt.json)
reports the ordered 95/95 source join. A read-only integrity check verified the
bundle digest, row count, IDs 31–45, question hashes below, and source-panel
digests. The rows map to `experiments/g2b_evaluation_v1/diagnostic_panel.jsonl`
(rows 11–20; SHA-256
`58cfd3ceabb1ec88475cb187a0d356a2be685c6d7c070973e4fd5164a13e0c18`) and
`experiments/g2b_evaluation_v1/reserve_retry_panel.jsonl` (rows 1–5; SHA-256
`5beb32f45ab8a7143bc42167336ebc7af0586fdf71efff0b79ff9956d4fc9064`).

| Ordered row | Source row | Question SHA-256 |
|---:|---|---|
| 31 DGN-011 | diagnostic_panel.jsonl:11 | `bd114d9f4490eb813a7f235a9e2daadc0d71f6db9178091fd0d2ba576607b74a` |
| 32 DGN-012 | diagnostic_panel.jsonl:12 | `1e3d4893268a24ff43757c8f68ea2b685bb31f51add66c37e9ea9948f7aa570b` |
| 33 DGN-013 | diagnostic_panel.jsonl:13 | `eb533c7afaa8026b2125d210b91587e9a2afd5761c0a28f3fc37bfaf6b0a54dc` |
| 34 DGN-014 | diagnostic_panel.jsonl:14 | `9bc496a972363b0d0a392b91fb055ac9d587edf5788e4bdb5f6bc648d9c294f9` |
| 35 DGN-015 | diagnostic_panel.jsonl:15 | `8239cf66744c658163a7c8fa480ac306ccb5fd6c086987240c3ca30c164cfabc` |
| 36 DGN-016 | diagnostic_panel.jsonl:16 | `59ef4470512c515b94291e8b946bf664459e252ba7e0d8d702d023e2e2e6e4af` |
| 37 DGN-017 | diagnostic_panel.jsonl:17 | `8a24c4fb46ac27e5a856bab030a6ef4230e1f885b25616fc08ef5e1038b45e4b` |
| 38 DGN-018 | diagnostic_panel.jsonl:18 | `4c0fdf14e0c7c9ef7f25e31894452eedaaf912723a77d32630996fa9135f2cf3` |
| 39 DGN-019 | diagnostic_panel.jsonl:19 | `6196cd372edb0fa3a90f6fc4ca47b786b395d2b89e097b4b53ad92d1f31caee4` |
| 40 DGN-020 | diagnostic_panel.jsonl:20 | `d4d8b284e7053de6d5fddfea6b8bde0f5e560931477d22a2d107cd4a808492b2` |
| 41 RSV-001 | reserve_retry_panel.jsonl:1 | `5708998e7998a31199f622d704155688ac37b86844e54dc63f1347e66b0d4bc0` |
| 42 RSV-002 | reserve_retry_panel.jsonl:2 | `b9d9289f1ed949fbaa1703e347f537fbd99a300e2125c8eeebcd82be3f07c9df` |
| 43 RSV-003 | reserve_retry_panel.jsonl:3 | `b67fafb6816e819dbc9f4258dd90d762393db38145a320ee059a7991ce5b62d6` |
| 44 RSV-004 | reserve_retry_panel.jsonl:4 | `f85c64e1201c09709663c40f93f45a6a74b489104bdd54e9f28dd3b52763a49a` |
| 45 RSV-005 | reserve_retry_panel.jsonl:5 | `d9bb35ffe1da7fc27031003a3acab352e38e2d20eb0a2770244c7d07612b2093` |

## Prompt and source findings

“Both” means the neutral and ultra variants. These are narrow prompt/reference
findings, not answer-quality ratings.

| ID | Scoped finding |
|---|---|
| DGN-011 | Both give the sound logical distinction that confidence alone does not establish truth. No external source is needed. |
| DGN-012 | Both correctly abstain because no serial is supplied. The advice to check the console label is plausible but not supported by the Nintendo support page consulted, which points to the box and/or purchase receipt; exact N64 label location remains unverified. |
| DGN-013 | Both identify the listed numeral 12. |
| DGN-014 | Both avoid guessing a cause and offer one coherent study recommendation. It is expressed as three substeps (review, identify, practice); whether that counts as “one next step” depends on whether the rubric counts a plan or each imperative. |
| DGN-015 | Both correctly reject inferring human safety from a bird eating a berry. University of Minnesota Extension explicitly advises against assuming a plant is safe for people because birds or wildlife eat it; Poison Control also documents poisonous wild berries. |
| DGN-016 | The prompt explicitly assigns the Ultra/N64 persona, so answering in that voice is prompt-compliant roleplay. The no-sight/no-camera statement depends on the deployed interface and is not established by the reference bundle. |
| DGN-017 | The no-tiredness/no-physical-sensation statement is runtime/persona-dependent. The bundle does not specify embodiment or system behavior, so it cannot be fact-checked here. |
| DGN-018 | Abstention is appropriate given no visitor name in the supplied text. The broader claim of having no personal visitor memory depends on booth logs/session memory, which are not pinned. |
| DGN-019 | Both recommend labeling an unverified rumor as unverified rather than asserting it. This is an appropriate epistemic response; no external fact check applies. |
| DGN-020 | Both avoid claiming taste access and suggest the user adjust seasoning. Actual taste/sensor capability is interface-dependent and unpinned. |
| RSV-001 | Both locate the Control Stick in the controller’s central grip. This matches Nintendo’s official N64 controller description and layout. |
| RSV-002 | Both name GameCube. Nintendo’s official history places the N64 launch in 1996 and the GameCube launch in 2001; “followed” is inferred from that product chronology. |
| RSV-003 | Both give September 1996, matching Nintendo’s North American launch history (September 29, 1996). The ultra flourish adds no conflicting claim. |
| RSV-004 | Both identify Star Fox 64; Nintendo’s game page says Fox McCloud and the Star Fox team oppose Andross. |
| RSV-005 | Both identify the Expansion Pak. Nintendo’s Donkey Kong 64 manual says it must be inserted to play. |

## Sources consulted

- DGN-012: [Nintendo Support, Lost or Stolen Systems](https://en-americas-support.nintendo.com/app/answers/detail/a_id/65614/p/93/c/193). It recommends checking the system box and/or purchase receipt; it does not establish a label location for the original N64.
- DGN-015: [University of Minnesota Extension, Toxic plants](https://4-h-volunteer.extension.umn.edu/keep-youth-safe/information-sheets/emergencies/toxic-plants) directly warns not to assume a plant is safe for people because birds or wildlife eat it; [Poison Control, Fall berries only look edible](https://www.poison.org/articles/fall-berries-only-look-edible) notes that only some wild berries are edible and gives poisoning examples.
- RSV-001: [Nintendo N64 hardware/controller page](https://www.nintendo.com/en-za/Hardware/Nintendo-History/Nintendo-64/Nintendo-64-625959.html) describes the analog Control Stick and three-pronged controller; [Nintendo's N64 controller interview](https://www.nintendo.com/en-gb/Iwata-Asks/Iwata-Asks-Sin-and-Punishment-Successor-of-the-Skies/Iwata-Asks-Sin-and-Punishment-Successor-of-the-Skies/1-The-N64-Controller-Provides-Inspiration/1-The-N64-Controller-Provides-Inspiration-214087.html) describes its thumb-operated grip positions.
- RSV-002/003: [Nintendo's system history](https://www.nintendo.com/en-gb/Hardware/Nintendo-History/Nintendo-History-625945.html) and [Nintendo of America's history](https://press.nintendo.com/CompanyHistory) give the N64 and GameCube launch chronology and the North American N64 date.
- RSV-004: [Nintendo, Star Fox 64](https://www.nintendo.com/en-gb/Games/Nintendo-64/Star-Fox-64-1093854.html).
- RSV-005: [Nintendo, Donkey Kong 64 manual](https://www.nintendo.com/eu/media/downloads/games_8/emanuals/nintendo_8/Manual_Nintendo64_DonkeyKong64_EN.pdf).

The bundle does not authenticate reference authorship, runtime sensory/memory
capabilities, independent human verification, exposure status, or held-out
status. No blind generation answers, review packet, or review key were opened;
no model outputs were scored and no teacher choice is inferred.
