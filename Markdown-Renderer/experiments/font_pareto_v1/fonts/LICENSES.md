# Font licences and source custody

All seven inputs are pixel-style TrueType fonts distributed under **SIL Open Font License 1.1**. The complete, unmodified notices are adjacent; the source URLs and SHA-256 checks for both font and notice are in [manifest.json](manifest.json). Pixelify Sans uses its default variable-font instance; all other inputs are regular faces.

| Font | Copyright notice | Licence copy |
|---|---|---|
| Silkscreen | 2001 The Silkscreen Project Authors | [silkscreen-OFL.txt](silkscreen-OFL.txt) |
| Pixelify Sans | 2021 The Pixelify Sans Project Authors | [pixelify-OFL.txt](pixelify-OFL.txt) |
| VT323 | 2011 The VT323 Project Authors | [vt323-OFL.txt](vt323-OFL.txt) |
| Press Start 2P | 2012 The Press Start 2P Project Authors; reserved font name **Press Start 2P** | [pressstart-OFL.txt](pressstart-OFL.txt) |
| DotGothic16 | 2020 The DotGothic16 Project Authors | [dotgothic-OFL.txt](dotgothic-OFL.txt) |
| Micro 5 | 2023 The Soft Type Project Authors | [micro5-OFL.txt](micro5-OFL.txt) |
| Jersey 10 | 2023 The Soft Type Project Authors | [jersey10-OFL.txt](jersey10-OFL.txt) |

OFL permits use, embedding, bundling, redistribution and modification subject to its conditions, including retaining notices, not selling the font by itself, and respecting reserved names for modified versions. Keep the respective original notice with any distributed glyph pack and retain OFL for derived font software. The experiment's asset identifiers are filenames, not a claim of upstream endorsement or renamed source fonts.

Source TTFs are a local, ignored download cache. Full TTFs are not shipped in the runtime or committed here. `bash run.sh --download` retrieves only these fonts and their notices and verifies the locked hashes; the default run is offline. The acquisition URLs use upstream `main`; a changed upstream file causes a hash failure rather than silently changing the experiment. Preserve the downloaded bytes when long-term availability matters.
