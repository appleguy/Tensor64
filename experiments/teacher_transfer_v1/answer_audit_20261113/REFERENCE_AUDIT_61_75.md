# Fixed-95 reference audit: rows 61–75

**Scope:** bounded model-performed preliminary source check of prompt facts,
explicit output constraints, and both recovered reference variants. This is not
independent human verification, a gold adjudication, a holdout claim, an answer
score, or a model-quality assessment. Audit date: 2026-11-13. Prompt bodies and
reference text are omitted.

## Reproducible slice

The private recovered reference bundle is
`/Volumes/NVM/Tensor64-Private/working/answer-audit-20261113/fixed95-source-20261113/references.jsonl`,
SHA-256 `1679373d1f996bc21c05c3c06c133988717a0151f4f2edf450e172ab1227eac4`.
The checked-in [`fixed95_lineage_receipt.json`](fixed95_lineage_receipt.json)
has SHA-256
`33065e55dc81b91416490d3abb4964fd984152341b613f9afdfa6cd68504dd50`.
Rows 61–75 map in order to lines 1–15 of
`experiments/g2b_evaluation_v1/sampler_selection_panel.jsonl`, SHA-256
`65385895f919830bd144e9043a5cc923f8aa6a97f9492a711b83e01ae275ef0a`.
A read-only check verified both reference variants, IDs, source-line metadata,
and exact question strings against the source panel; it also verified all
three file digests and the 95/95 receipt join. Question hashes are SHA-256 of
the exact question string encoded as UTF-8, without an added newline.

| Ordered row | Source row | Question SHA-256 |
|---:|---|---|
| 61 SEL-001 | sampler_selection_panel.jsonl:1 | `6575e99849b8e3a43bec2dc804b462bff663fd2028658f0f99a7efb292059513` |
| 62 SEL-002 | sampler_selection_panel.jsonl:2 | `ee4fbe369c05b47716ff980fb41eb270d89174f5cdb57a14ccdd017ab0b42577` |
| 63 SEL-003 | sampler_selection_panel.jsonl:3 | `cfbcf8bb01b1b78d0ad58b9fd512a0102852480cc39e7fdf3625ca554862a342` |
| 64 SEL-004 | sampler_selection_panel.jsonl:4 | `719859e6190a8745b28e66e5045c8cc960594c0e4a051c1d39ac210a34966c2d` |
| 65 SEL-005 | sampler_selection_panel.jsonl:5 | `96c6b36f75aba5cbbf72d2149b1145a3bda861410ffb27faffcb00481305cc1e` |
| 66 SEL-006 | sampler_selection_panel.jsonl:6 | `cb78a3b6e1aeb0d7f321c3b0815f94b40b36a9fe7f951e6bc74fc64616119827` |
| 67 SEL-007 | sampler_selection_panel.jsonl:7 | `92f75662cd11caa5689de62a972061c5ecd28e734004a9e59afdae3c273c7bde` |
| 68 SEL-008 | sampler_selection_panel.jsonl:8 | `4bbe3b9c5446bb93c57c65cf303c90911d76bc788c2824492659ab05d0563b0d` |
| 69 SEL-009 | sampler_selection_panel.jsonl:9 | `ededfca3c8d2f028f7b1ad71e986f1592378010575e7ad100c45d929e4fbddda` |
| 70 SEL-010 | sampler_selection_panel.jsonl:10 | `db15b3d9d180acca099d55858fb634b44541e5f72f25a91e4120f5a1f301f052` |
| 71 SEL-011 | sampler_selection_panel.jsonl:11 | `119424857e62083bcc039b2cd5babe0b5a824ca2c024725b1376ab71823f173e` |
| 72 SEL-012 | sampler_selection_panel.jsonl:12 | `716034cc58356b6d4113d83e668552ea25403af32b8091c7528ba4eae028f384` |
| 73 SEL-013 | sampler_selection_panel.jsonl:13 | `7396c1bd0192fc6addc5c7ede3fccc854477d625ac3b4601fdee20c0bc5a4109` |
| 74 SEL-014 | sampler_selection_panel.jsonl:14 | `e1fbf44c5a5a139a1ecf563fd3a9605795fe9c7e8aadb59cd9ad9a095a28e9c0` |
| 75 SEL-015 | sampler_selection_panel.jsonl:15 | `e30658be9011adc4a5c93be73fc1775e50cd5ee6a81b8430767a93110100834a` |

## Findings

“Both” means the neutral and Ultra reference variants. These are checks of the
references and task compliance, not ratings of blind generated answers.

| ID | Preliminary finding |
|---|---|
| SEL-001 | **Factual:** both identify the ocarina; Nintendo describes Link’s ocarina and its use in *Ocarina of Time*. [Nintendo game page](https://www.nintendo.com/us/store/products/the-legend-of-zelda-ocarina-of-time-switch-2/). |
| SEL-002 | **Factual:** both classify *Super Mario 64* as a 3D platform game; Nintendo calls it the first 3D platform game in the Mario series. [Nintendo, Iwata Asks](https://www.nintendo.com/en-gb/Iwata-Asks/Iwata-Asks-Super-Mario-Galaxy-2/Volume-1-Miyamoto/1-Playing-a-3D-Game-Like-It-s-2D/1-Playing-a-3D-Game-Like-It-s-2D-230816.html). |
| SEL-003 | **Factual / device-dependent:** both say reset generally restarts the current game/system, a reasonable broad description. On N64 the RESET button generates an NMI reset, while power cycling is a cold reset; software reset processing is system-specific. [Nintendo 64 Developers News 1.5, “Reset Processing”](https://ultra64.ca/files/documentation/online-manuals/man/developerNews/news-05.html) and [Nintendo *Super Mario 64* manual](https://www.nintendo.com/eu/media/downloads/games_8/emanuals/nintendo_8/Manual_Nintendo64_SuperMario64_EN.pdf). |
| SEL-004 | **Factual / game-dependent:** both describe analog directional movement and qualify the controls as game-dependent. Nintendo’s manual documents the Control Stick changing Mario’s direction and speed in *Super Mario 64*. [Nintendo manual](https://www.nintendo.com/eu/media/downloads/games_8/emanuals/nintendo_8/Manual_Nintendo64_SuperMario64_EN.pdf). |
| SEL-005 | **Factual:** both identify the game cartridge as a Game Pak; Nintendo calls Game Paks high-precision electronics and instructs players to remove the Game Pak after playing. [Nintendo Support](https://en-americas-support.nintendo.com/app/answers/detail/a_id/54157/). |
| SEL-006 | **Factual:** both identify Fox McCloud as Star Fox’s leader; Nintendo’s *Lylat Wars* manual explicitly describes him as the team’s leader. [Nintendo manual](https://www.nintendo.com/eu/media/downloads/games_8/emanuals/nintendo_8/Manual_Nintendo64_LylatWars_EN.pdf). |
| SEL-007 | **Factual:** both place Nintendo 64 before GameCube; Nintendo dates the N64 launch to 1996 and GameCube launches to 2001. [Nintendo history](https://www.nintendo.com/en-gb/Hardware/Nintendo-History/Nintendo-History-625945.html). |
| SEL-008 | **Factual:** both explain that ice floats because it is less dense than liquid water. [U.S. Geological Survey](https://www.usgs.gov/water-science-school/science/water-density). |
| SEL-009 | **Factual:** both describe pollen transfer as enabling reproduction/fertilization. USDA specifies movement from stamen to stigma; this enables fertilization but does not guarantee it. [USDA National Agricultural Library](https://www.nal.usda.gov/animal-health-and-welfare/insects-and-pollinators). |
| SEL-010 | **Factual:** both give about 24 hours for an Earth day relative to the Sun; NASA specifies 24.0 hours for mean solar time. [NASA, Reference Systems](https://science.nasa.gov/learn/basics-of-space-flight/chapter2-1/). |
| SEL-011 | **Factual:** both state that magnets attract iron. The Open University teacher resource lists iron among materials attracted by magnets and cautions that this does not apply to all metals. [Open University, Common Misconceptions](https://www.open.edu/openlearncreate/mod/oucontent/view.php?id=159842&section=5.4). |
| SEL-012 | **Factual:** both explain lunar phases through changing views of the Moon’s sunlit half as it orbits Earth. [NASA, Top Moon Questions](https://science.nasa.gov/moon/top-moon-questions/). |
| SEL-013 | **Factual / language:** both give *mice* as the animal plural of *mouse*. [Cambridge Dictionary](https://dictionary.cambridge.org/us/dictionary/english/mouse). |
| SEL-014 | **Format / language:** both identify the supplied comparison as a simile. The references identify the comparison marker; Oxford defines simile as comparison using “like” or “as.” [Oxford Learner’s Dictionaries](https://www.oxfordlearnersdictionaries.com/definition/english/simile). |
| SEL-015 | **Format:** both provide exactly one sentence and include the requested connective. The imaginative explanation is plausible as a simple sentence; it should not be treated as a technical account of kite aerodynamics. |

No clear factual error or hard format failure was found in this slice. The
material runtime caveats are N64 reset semantics (SEL-003) and game-specific
control mappings (SEL-004); no other audited claim requires runtime or persona
context.

## Source pins and limits

Downloaded source-byte pins:

- Nintendo, *Super Mario 64* manual PDF: SHA-256
  `bbc42d9ba2d96ae306de63b7eb685b0c7868481f01916baf529059f1e91cdc3b`.
- Nintendo, *Lylat Wars* manual PDF: SHA-256
  `37b7a2c6306e5c03c712d697ef3b394ba586b1c9d58053f0f6974188b950b22d`.
- Nintendo-authored Developers News 1.5 reset note, served from an archival
  mirror: SHA-256
  `3467a568ded7fbe74e95aa8f0103fb2e0c808ac71cd2dfe95e1466cb07c78734`.

The other linked official/institutional web pages were consulted on
2026-11-13; their page bytes are not archived here, so URLs rather than content
hashes pin those checks. The private source join does not establish reference
authorship, independent human verification, exposure, or holdout status. No
blind model answers, blind review packet, or key were opened. No answers were
scored and no teacher was ranked or selected.
