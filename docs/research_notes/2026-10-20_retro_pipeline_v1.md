# Retro gaming and retro-computing source pipeline (2026-10-20)

## Result

**REPORTED — local package inventory:** `/Volumes/NVM/Tensor64-Private/working/t64-corpus/nintendo_power` is 20,368,918 bytes. Its catalog has 618 records, discovery has 1,160 records, and selection has 156 issue records. The `raw/`, `text/`, and `clean/` directories all exist but each has zero files and zero bytes. The pipeline therefore emitted a valid, empty screened-input JSONL and a counts manifest with `input_status: metadata_only_no_text_payloads`; no Nintendo Power text was available locally to screen.

**REPORTED — outputs:**

- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/nintendo_power_screened_input_v1.jsonl` (0 bytes; no local OCR inputs)
- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/nintendo_power_screen_counts_v1.json` (948 bytes)
- `experiments/t64_quality/retro_source_pipeline_v1.py`
- `experiments/t64_quality/test_retro_source_pipeline_v1.py`
- `experiments/t64_quality/retro_fetch_list_v1.json`

The local package and output live outside Git. No scan, PDF, or bulk source payload was copied into the repository.

## Normalizer and screening

`retro_source_pipeline_v1.py` reads already-present `.txt`, `.txt.gz`, `.html`, `.htm`, and hOCR derivatives from local `raw/`, `text/`, and `clean/` trees. It retains the required `text`, `id`, `source_group`, `meta`, `origin`, and `rights_note` fields. Metadata includes issue/date/page when known, plus revision, license, normalizer version, and policy version. Unknown page numbers remain null; the adapter does not invent page boundaries for flat OCR text.

The OCR pass joins line-end hyphenations, removes explicit advertisement/subscription/copyright/credit boilerplate, and drops lines when the measured punctuation/replacement-character ratio exceeds the configured cutoff. hOCR `ocr_page` geometry is retained and a conservative bounding-box heuristic orders two columns. Counts report dehyphenations, removed boilerplate, OCR-debris lines/chars, weighted garbage ratios, detected columns, policy exclusions, and estimated tokens.

**ANALYTIC — eligibility screen:** the adapter calls the unchanged `policy_screen_pretrain_v1.PS.reasons(PS.features(text))`, then applies the G1 persona/refusal regular expressions and its exact `\w+` five-word MinHash eligibility threshold. Persona text is excluded here because this task explicitly requires it; refusal text remains excluded. No G1 thresholds were changed. Keep counts reproduce eligibility, not MinHash signatures: `g1_screen_v1.py` itself could not run because `pyarrow` and `xxhash` are absent from both the system Python and local package venv. The frozen tokenizer JSON is present at 549,633 bytes, but the `tokenizers` runtime is absent; token estimates below use cleaned characters divided by 4.2.

## Measured source probes

**MEASURED —** 22 text/HTML probes were normalized on the Mac. Every fetched file was below 5 MiB; IA probes were text derivatives only. The eight-item IA sample batch totaled 4,987,743 bytes; a later Game Players sample added 284,480 bytes. Across this task's IA probes the payload total was 11,871,637 bytes; the two permitted web-page samples added 48,220 bytes. Temporary samples are held only under `/Volumes/NVM/AI Agent Runtime/tmp/t64-data/20261020-retro/` during this run and are removed at completion.

For hOCR, `records` are pages. For DjVuTXT and OCR Search Text without form-feed boundaries, `records` are one whole file; their keep rates are file-level and are not page-level yields. OCR ratios are measured after line extraction and before screening. Token counts use chars/4.2.

| Sample | Format | Bytes | Records kept | Garbage lines / chars | Dehyphenations | Column pages | Estimated kept tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nintendo Power issue 152, Jan 2002 | hOCR | 1,810,251 | 77/99 (77.78%) | 0.150% / 0.084% | 13 | 41 | 11,958 |
| Nintendo Power issue 180, Jun 2004 | hOCR | 2,484,562 | 78/97 (80.41%) | 0.252% / 0.142% | 42 | 45 | 17,518 |
| Nintendo Power issue 152 | DjVuTXT | 61,821 | 1/1 (flat file) | 0.085% / 0.071% | 13 | 0 | 12,197 |
| Nintendo Power issue 180 | DjVuTXT | 90,343 | 1/1 (flat file) | 0.141% / 0.121% | 41 | 0 | 17,834 |
| Nintendo Power issue 152 | OCR Search Text gzip | 25,303 | 1/1 (flat file) | 0.151% / 0.027% | 2 | 0 | 12,209 |
| Nintendo Power issue 180 | OCR Search Text gzip | 36,594 | 1/1 (flat file) | 0.469% / 0.122% | 13 | 0 | 17,847 |
| Electronic Gaming Monthly 157, Aug 2002 | DjVuTXT | 326,498 | 1/1 (flat file) | 0.040% / 0.048% | 294 | 0 | 72,388 |
| GamePro 85, Aug 1996 | DjVuTXT | 229,153 | 0/1 (flat file) | 0.171% / 0.169% | 634 | 0 | 0 |
| Game Players 69, Mar 1995 | DjVuTXT | 284,480 | 0/1 (flat file) | 0.200% / 0.259% | 191 | 0 | 0 |
| Sega Visions 23, Feb–Mar 1995 | DjVuTXT | 111,246 | 0/1 (flat file) | 0.088% / 0.123% | 164 | 0 | 0 |
| Computer Gaming World 131 | DjVuTXT | 620,780 | 0/1 (flat file) | 0.432% / 0.405% | 1,713 | 0 | 0 |
| Game Informer 18, Sep–Oct 1994 | DjVuTXT | 122,879 | 0/1 (flat file) | 0.096% / 0.059% | 51 | 0 | 0 |
| BYTE, Sep 1982 | DjVuTXT | 2,362,978 | 0/1 (flat file) | 0.882% / 1.391% | 5,390 | 0 | 0 |
| Creative Computing, Nov–Dec 1978 | DjVuTXT | 739,872 | 0/1 (flat file) | 0.630% / 1.024% | 858 | 0 | 0 |
| Compute!, Fall 1979 | DjVuTXT | 474,337 | 0/1 (flat file) | 2.296% / 1.960% | 983 | 0 | 0 |
| Nintendo Ultra64 Programming Manual | DjVuTXT | 877,855 | 0/1 (flat file) | 0.491% / 0.748% | 8 | 0 | 0 |
| Super Mario 64 Official Player's Guide | DjVuTXT | 179,742 | 0/1 (flat file) | 0.018% / 0.016% | 218 | 0 | 0 |
| Super Mario 64 Official Player's Guide | OCR Search Text gzip | 64,792 | 0/1 (flat file) | 0.000% / 0.000% | 6 | 0 | 0 |
| Diddy Kong Racing N64 manual | hOCR | 953,659 | 16/16 (100%) | 0.000% / 0.000% | 30 | 14 | 7,546 |
| Diddy Kong Racing N64 manual | OCR Search Text gzip | 14,492 | 1/1 (flat file) | 0.000% / 0.000% | 2 | 0 | 7,762 |
| libdragon API reference page | HTML | 10,105 | 1/1 (100%) | 0.000% / 0.000% | 0 | 0 | 196 |
| N64Brew VR4300 page | HTML | 38,115 | 0/1 (0%) | 0.000% / 0.000% | 0 | 0 | 0 |

**REPORTED — exclusions:** the Ultra64 manual and N64Brew VR4300 page triggered strict math/code vocabulary rules; Super Mario 64 guide probes triggered math-symbol/code rules. Flat GamePro, Game Players, Sega Visions, Computer Gaming World, Game Informer, BYTE, Creative Computing, and Compute! issue files triggered at least one math/code policy rule at whole-file granularity. EGM 157 was kept as one flat file. These are source-file unit outcomes, not page-level corpus yield.

**ANALYTIC — next ingestion choice:** page-preserving hOCR is the better candidate for magazine/page training records. Flat issue text can cause one code/math-heavy page to exclude a whole issue. The current report does not relax policy thresholds; a later screen should use hOCR/page boundaries where available and retain the current decisions as evidence.

## Pinned IA inventory

`retro_fetch_list_v1.json` inventories 18 IA items and 536 text derivatives: 184 DjVuTXT, 176 hOCR, and 176 OCR Search Text gzip files, totaling 275,725,987 bytes of metadata-listed derivatives. The Nintendo Power item has 2,191 total files and 34,009,627,864 bytes across its complete IA inventory; this task lists only its OCR/text derivatives (468 files, 102,814,266 bytes). These are metadata sizes, not local downloads. IA returned SHA1/MD5 for every listed derivative. The list includes exact identifier, filename, size, SHA1, MD5, item revision, URL, rights note, and a per-file curl command. Scans, image files, and PDFs are omitted.

Covered IA records include Nintendo Power, Electronic Gaming Monthly, GamePro, Game Players (issue 69, March 1995), Ultra Game Players, Sega Visions, Computer Gaming World, Game Informer, Retro Gamer, Official PlayStation, Official Sega Saturn, BYTE, Creative Computing, Compute!, the Ultra64 manual, and game manuals/player guides. A sample's keep rate is recorded only where a <=5 MiB probe was actually fetched.

GameFAQs' IA mirror has two deferred 7z files totaling 693,937,755 bytes; the Textfiles mirror is one 416,339,465-byte 7z; Data Crystal has 7,058,893-byte history and 18,978,316-byte current dumps. They remain metadata-only and `fetch_allowed: false`: they exceed the sample limit and are not plain text derivatives. No archive was unpacked or downloaded.

## Rights and access status

| Source | Rights evidence | Probe/access result |
|---|---|---|
| Nintendo Power and IA peer magazines | IA item metadata does not state reuse/training rights. Access is not a training license. Preserve item/page provenance and confirm rights separately. [Nintendo Power item](https://archive.org/details/NintendoPower1988-2004) | Text derivative inventory only; small samples listed above. |
| Game manuals and player guides | IA metadata does not state training rights for these items; preserve item provenance. | Ultra64 and two N64 guides/manuals sampled. |
| Computer Entertainer | VGHF reports CC BY 4.0 with VGHF attribution. [VGHF collection article](https://gamehistory.org/computerentertainer/), [collection catalog](https://library.gamehistory.org/repositories/2/resources/208) | Catalog reports 102 issues; digital folder reports 101 items. No text/OCR derivative endpoint identified, so metadata only. |
| StrategyWiki | Current text CC BY-SA 4.0; contributions before 2024-10-01 CC BY-SA 3.0; images are separate. [Official license](https://strategywiki.org/wiki/StrategyWiki:License) | `robots.txt` disallows GPTBot site-wide, so no API/page sample fetched. |
| libdragon documentation | Upstream repository root reports The Unlicense; docs-specific coverage was not separately stated. [Pinned upstream commit](https://github.com/DragonMinded/libdragon/tree/e356bf3f56f7afbf7e5246329562f145965cfdfc) | 10,105-byte reference page sampled; 1/1 normalized record kept (825 cleaned characters, ~196 tokens). |
| N64Brew | Sample page footer states CC BY-SA 4.0 unless otherwise noted. [VR4300 page](https://n64brew.dev/wiki/VR4300) | Revision 5928, last edited 2026-08-07; robots allow this canonical page. One page record excluded by strict math vocabulary policy. |
| Textfiles.com | Per-file rights vary; no archive-wide license identified. [Computers index](https://textfiles.com/computers/) | robots request timed out; no direct page fetched. IA mirror retained as deferred metadata only. |
| GameFAQs | Guide text remains author-specific; no blanket reuse grant identified. [Contributor page](https://gamefaqs.gamespot.com/contribute) | robots/help access returned HTTP 403; no direct page fetched. IA mirror contains large archives without a blanket license field. |
| The Cutting Room Floor | Reuse terms not verified from a primary source during this audit. [Main page](https://tcrf.net/Main_Page) | robots request returned HTTP 403; no page or dump fetched. |
| Data Crystal | IA metadata for the archived wiki reports GNU Free Documentation License 1.2 unless otherwise noted. [IA archive item](https://archive.org/details/wiki-datacrystal.romhacking.net_wikid) | Direct robots request returned HTTP 403; IA current/history dumps exceed the 5 MiB sample cap and are compressed archives. |

**REPORTED — no license gate was applied.** Rights are written as provenance notes; none of the screened sample counts implies permission to train. Textfiles' requested ASCII-art/code, PII, and exploit-content review was not run because no content probe was fetched. The current adapter enforces the shared policy screen but does not implement a specialized PII/exploit detector or a dedicated hexadecimal/assembly detector; those remain review items before any such source is admitted.

## Fetch and run commands

For every IA file row, `fetch_command` is a concrete command of this form; `download_url` is encoded from that row's metadata filename:

```sh
curl --fail --location --output 'Electronic Gaming Monthly Issue 157 (August 2002)_djvu.txt' 'https://archive.org/download/electronic-gaming-monthly-issue-157-august-2002/Electronic%20Gaming%20Monthly%20Issue%20157%20%28August%202002%29_djvu.txt'
```

Only use an IA row as a Mac probe when its metadata size is at most 5 MiB. The list is inventory for the Data Lead's later, separately managed retrieval; it does not authorize downloading all listed derivatives on this host.

Allowed direct HTML sample commands:

```sh
curl --fail --location --max-filesize 5242880 --user-agent 'GPTBot' --output libdragon_group.html 'https://libdragon.dev/ref/group__libdragon.html'
curl --fail --location --max-filesize 5242880 --user-agent 'GPTBot' --output n64brew_vr4300.html 'https://n64brew.dev/wiki/VR4300'
```

No fetch command is issued for StrategyWiki, Textfiles.com, GameFAQs, TCRF, or direct Data Crystal pages in this run because the robots/HTTP checks blocked or failed to establish permission. The VGHF listing exposed no text derivative to fetch.

Local run (read-only source; creates only the new output directory):

```sh
python3 experiments/t64_quality/retro_source_pipeline_v1.py local \
  --source-root /Volumes/NVM/Tensor64-Private/working/t64-corpus/nintendo_power \
  --out-dir /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020
```

Probe normalization command template:

```sh
python3 experiments/t64_quality/retro_source_pipeline_v1.py probe \
  --input SAMPLE --out OUT.jsonl --source-id ID --origin URL \
  --rights-note 'RIGHTS NOTE' --source-group GROUP \
  --revision REVISION --license LICENSE
```

## Limits

- The local Nintendo Power package has metadata but no OCR/text payload. The emitted JSONL is empty until the Data Lead provides a populated text path or stages permitted OCR derivatives.
- Flat DjVuTXT/Search Text samples have no page breaks, so page numbers remain null and whole-file policy decisions can over-reject mixed-content issues.
- The screen is the requested policy eligibility pass, not a manual accuracy audit. A zero keep rate on a flat mixed-content file does not prove that every page is unsuitable.
- No full IA collection, VGHF scan, archive, PDF, GameFAQs guide, Textfiles document, or blocked wiki page was downloaded. Sample rates are exploratory only.
- The tokenizer package and full G1 optional dependencies are missing; all token estimates are labeled chars/4.2 and eligibility only.
