# General English sources fetch plan (G4a, 2026-10-20)

## Result

Pinned metadata-only manifests are ready. The Common Corpus selection is 143,308,291,891 bytes (143.31 GB decimal; 133.47 GiB), split into four balanced parts of about 35.82 GB each. The Common Pile selection is 25,737,643,170 bytes (25.74 GB; 23.97 GiB). No bulk corpus payload was downloaded to this Mac; only the permitted small Common Pile probes were saved under temporary runtime storage.

Two source limits remain explicit. The Common Corpus Dataset Viewer cannot return row text from its current 430 MB Parquet row group under its 300 MB scan cap, so no Common Corpus keep-rate is measured. The official Common Pile filtered catalog did not expose a Hacker News dataset on 2026-10-20. No substitute news source is labeled Hacker News.

## Pinned fetch lists

| Source | Selected shards | Compressed bytes | Selection |
|---|---:|---:|---|
| PleIAs Common Corpus | 320 | 143,308,291,891 | 32 files from each of ten folders, evenly spaced across subset IDs 1–100 and rotating suffix IDs 1–10; exact per-file LFS SHA-256 and bytes in the master list and p0–p3 lists |
| Common Pile StackExchange filtered | 12 of 44 | 9,057,810,143 | Evenly spaced shard indices 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 43 |
| Common Pile PubMed filtered | 5 of 17 | 11,844,129,530 | Evenly spaced shard indices 0, 4, 8, 12, 16 |
| Common Pile pre-1929 books filtered | 8 of 26 | 4,835,703,497 | Evenly spaced shard indices 0, 3, 6, 10, 14, 17, 21, 25 |

The Common Corpus `sha256` values came from the Hub `paths-info` LFS object metadata; Common Pile values came from its pinned Hub file trees. These manifests identify fetchable archive files, not row-level eligibility. The Common Corpus shards are mixed-source Parquet; the Common Pile book shards still need item-level PG-19 decontamination before admission.

Files:

- [Common Corpus master list](../../experiments/t64_quality/g4a_fetch_list_cc_v1.json)
- Common Corpus balanced parts: [p0](../../experiments/t64_quality/g4a_fetch_list_cc_p0_v1.json), [p1](../../experiments/t64_quality/g4a_fetch_list_cc_p1_v1.json), [p2](../../experiments/t64_quality/g4a_fetch_list_cc_p2_v1.json), [p3](../../experiments/t64_quality/g4a_fetch_list_cc_p3_v1.json)
- [Common Pile list](../../experiments/t64_quality/g4a_fetch_list_cp_v1.json)

The Common Corpus card pins revision `307910e4c5d040d6f318e6edf2a2b97849155771`. It documents 2.267T tokens / 4.49 TB and row fields including `identifier`, `collection`, `open_type`, `license`, `date`, `title`, `language`, `language_type`, `word_count`, `token_count`, and `text`. The normalizer admits only rows whose `open_type` is Open Culture or Open Science, `language` is English, `language_type` is Written, and `word_count >= 1000`. It preserves `collection`, license, date, title, identifier, revision, and source path in per-row metadata. The selected files themselves are not known to be English or long-form at shard level.

The Common Pile choices pin these revisions:

- `stackexchange_filtered`: `c0ac7373830c688a43fc12d1988c4b19ccd884ab`
- `pubmed_filtered`: `c156f0569a92d8f2edc33cebe1f72f7d3e1cae84`
- `pre_1929_books_filtered`: `23f9d96dbb1db3324bbc9fbfe1f8299cc799c4d1`

`project_gutenberg_filtered` is deliberately omitted: its card says it contains PG-19 items. HathiTrust pre-1929 records are only book candidates; title and text decontamination against the existing PG-19/Gutenberg family is required before training. A cross-source exact and near-duplicate pass is still needed for all three sources.

## Normalizers and G1 screen

`normalize_common_corpus_sources_v1.py` reads the pinned Parquet files. `normalize_common_pile_sources_v1.py` reads the filtered JSONL.GZ sources. Both emit the G1-compatible JSONL schema `text`, `id`, `source_group`, `meta`, carrying source ID, URL where available, license, date, title, revision, source path, and a rights note. They do not add a license gate or the proposed quality thresholds.

`g1_screen_v1.py` now accepts those normalized JSONL rows under the name `normalized_g1_v1`. It applies the existing policy, persona/refusal, signature, and optional skip-SHA logic. Its existing `--min-edu` default remains 0, so these sources can be screened without education scores. Do not set `--min-edu` or `--only-edu` for these rows. Metadata fields from the normalizers survive into G1 output. Existing Parquet inputs and thresholds are unchanged.

## Probe sample results

Common Pile probes are 1,035,538 bytes / 300 rows for StackExchange, 1,067,964 bytes / 40 rows for PubMed, and 1,762,721 bytes / 2 rows for pre-1929 books. They were sampled at separated offsets from the Dataset Viewer’s first available partial partition; this is a small diagnostic sample, not a representative corpus estimate. Probe payloads are temporary and are not in Git. The Common Corpus attempt failed before any text payload was downloaded: its single Parquet row group is 429,962,586 bytes, while `/rows` reported `attempted to read 429954987 bytes, limit is 300000000 bytes`; `/filter` timed out. The Hub statistics endpoint exposed univariate counts for that one shard only (69,907 rows; 18,485 English; 11,626 Open Culture; 1,912 Open Science; median 304 words); it did not expose the conjunction needed to measure the requested keep rate.

The proposed additions below were measured but **not applied**. Proposed gates are Lingua English confidence >=0.80, text length 500–110,000 characters, duplicate normalized 5-gram fraction <=0.20, and—only for old books—OCR-suspicious-token ratio <=0.05. The OCR ratio is the fraction of whitespace tokens of length at least four whose alphabetic-character fraction is below 0.50. Existing `policy_screen_pretrain_v1` rules were measured separately. Values are counts after source normalization; “combined” means all proposed gates plus the existing policy rules.

| Probe | Normalized rows | Length gate | English score | 5-gram gate | OCR gate | Existing G1 screen, no edu | Combined proposal + policy |
|---|---:|---:|---:|---:|---:|---:|---:|
| StackExchange | 300/300 | 286/300 | 300/300 | 295/300 | n/a | 263/300 (87.7%) | 249/300 (83.0%) |
| PubMed | 36/40 (4 empty rows) | 36/36 | 36/36 | 36/36 | n/a | 4/36 (11.1%) | 4/36 (11.1%) |
| Pre-1929 books | 2/2 | 0/2 | 1/2 | 2/2 | 2/2 | 1/2 (50.0%) | 0/2 (0%) |

Both book probe rows are over 110,000 characters (213,633 and 1,527,193); the proposed length cap would reject them unless books are segmented into bounded prose passages before screening. This two-row result is not a keep-rate estimate for the full book source. In the probes, Lingua scored every normalized StackExchange and PubMed row at 1.0 English confidence; book scores were 0 and 1.0. The existing screen kept 263 StackExchange, 4 PubMed, and 1 book row without education scores. This confirms the G1 path works; it does not establish corpus-level retention or quality.

The focused pytest suite includes synthetic mapping and G1 JSONL integration tests plus the real Common Pile probes when `T64_G4A_PROBE_DIR` points to the temporary probe directory. Result: `10 passed`. Common Corpus is covered with synthetic normalizer rows only because the Hub did not return a text probe.

## Yield and overlap outlook

These are planning estimates, not measured yields. The 2026-10-19 source survey estimates 45–285B eligible unique tokens for the full source-selected Common Corpus and 3–8B for full filtered StackExchange; PubMed Central’s broad source range is 8–20B. Scaling those ranges by the selected compressed-file-byte fractions (an unverified proxy) gives about 1.4–9.1B for this Common Corpus selection, 0.8–2.1B for StackExchange, and 2.2–5.4B for PubMed. The book survey range (0.1–5B for eligible public-domain books beyond PG-19) is not specific to HathiTrust; no defensible selected-book token yield is available. Do not add these ranges: overlap and quality retention are unmeasured.

| Source | FineWeb / DCLM | Wikipedia / PG-19 | Other risks |
|---|---|---|---|
| Common Corpus Open Culture | Medium to high for digitized books/news that also appear in web crawls | High for Gutenberg/Wikisource-like works; exact work-level decontamination needed | The filter excludes Open Web, which is the category most likely to carry direct Wikipedia copies. Keep source IDs and licenses. |
| Common Corpus Open Science | Lower direct crawl duplication than general web, but not zero | Low direct Wikipedia overlap | Topic overlap with PubMed and science-heavy Cosmopedia; math/code policy rules can remove legitimate scientific prose. |
| StackExchange | High page-level overlap with Common Crawl-derived FineWeb/DCLM | Low direct article overlap | Strong contamination risk for public Q&A, coding, and reasoning evaluations; preserve site and URL. |
| PubMed | Low to medium direct crawl overlap | Low direct overlap | Topic overlap with Common Corpus Open Science and scientific synthetic text; screen benchmark-like content. Per-article terms may differ. |
| HathiTrust pre-1929 | Low to medium crawl overlap | Potentially high PG-19 overlap | Do not admit until exact/title/near-dedup against PG-19 is measured. OCR quality varies. |

Sources and primary locators: [Common Corpus pinned card](https://huggingface.co/datasets/PleIAs/common_corpus/blob/307910e4c5d040d6f318e6edf2a2b97849155771/README.md), [Common Corpus pinned tree](https://huggingface.co/datasets/PleIAs/common_corpus/tree/307910e4c5d040d6f318e6edf2a2b97849155771), [StackExchange filtered card](https://huggingface.co/datasets/common-pile/stackexchange_filtered/blob/c0ac7373830c688a43fc12d1988c4b19ccd884ab/README.md), [PubMed filtered card](https://huggingface.co/datasets/common-pile/pubmed_filtered/blob/c156f0569a92d8f2edc33cebe1f72f7d3e1cae84/README.md), [pre-1929 filtered card](https://huggingface.co/datasets/common-pile/pre_1929_books_filtered/blob/23f9d96dbb1db3324bbc9fbfe1f8299cc799c4d1/README.md), [Project Gutenberg filtered card](https://huggingface.co/datasets/common-pile/project_gutenberg_filtered/blob/3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7/README.md), [Common Pile filtered collection](https://huggingface.co/collections/common-pile/common-pile-v01-filtered-684fbd95e38d677fb7440c32), [Dataset Viewer filter API](https://huggingface.co/docs/dataset-viewer/filter), and the [source survey](2026-10-19_new_english_sources_survey_v1.md). The filtered collection and `common-pile` organization tree were checked on 2026-10-20; neither listed a filtered Hacker News source. The collection’s `news_filtered` source is not Hacker News.

## Fetch and screen commands for the Data Lead

Run on WRX80 in the staged Tensor64 repository directory. Choose the already approved WRX80 scratch destination as `T64_G4A_ROOT`; do not point it at this Mac checkout. The following PowerShell block downloads only the four Common Corpus parts and Common Pile manifest, resumes `.part` files, then verifies the upstream LFS SHA-256 values with the owner’s `zhash` tool.

```powershell
$env:T64_G4A_ROOT = 'D:\approved-t64-scratch\g4a_20261020'
@'
import json, os, subprocess
from pathlib import Path

root = Path(os.environ["T64_G4A_ROOT"])
repo = Path("experiments/t64_quality")
manifests = [repo / f"g4a_fetch_list_cc_p{i}_v1.json" for i in range(4)]
manifests.append(repo / "g4a_fetch_list_cp_v1.json")
checks = []
for manifest in manifests:
    for item in json.loads(manifest.read_text(encoding="utf-8"))["files"]:
        target = root / item["repo"] / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            part = target.with_name(target.name + ".part")
            url = f"https://huggingface.co/datasets/{item['repo']}/resolve/{item['rev']}/{item['path']}"
            if part.exists() and part.stat().st_size == item["size"]:
                part.replace(target)
            else:
                subprocess.run(["curl.exe", "--fail", "--location", "--retry", "4", "--retry-delay", "3", "--continue-at", "-", "--output", str(part), url], check=True)
            if part.stat().st_size != item["size"]:
                raise RuntimeError(f"size mismatch: {part}")
            part.replace(target)
        if target.stat().st_size != item["size"]:
            raise RuntimeError(f"size mismatch: {target}")
        checks.append(f"{item['sha256']}  {target.as_posix()}")
(root / "g4a_expected.sha256").write_text("\n".join(checks) + "\n", encoding="utf-8")
total_bytes = sum(json.loads(m.read_text())["total_size_bytes"] for m in manifests)
print(f"downloaded or present: {len(checks)} files; expected bytes: {total_bytes}")
'@ | python -
zhash.cmd -j 4 -c "$env:T64_G4A_ROOT\g4a_expected.sha256"
```

Then normalize and screen one source at a time. The filtered Common Pile folders contain only the shards in the pinned list. For Common Corpus, the loop consumes each balanced p0–p3 list. `--min-edu` is intentionally omitted so no education-score requirement is applied.

```powershell
$repo = 'experiments/t64_quality'
$ccRoot = Join-Path $env:T64_G4A_ROOT 'PleIAs/common_corpus'
0..3 | ForEach-Object {
  $i = $_
  $part = Get-Content "$repo/g4a_fetch_list_cc_p${i}_v1.json" -Raw | ConvertFrom-Json
  $inputs = @($part.files | ForEach-Object { Join-Path $ccRoot $_.path })
  $normalized = Join-Path $env:T64_G4A_ROOT "normalized/cc-p${i}.jsonl"
  python "$repo/normalize_common_corpus_sources_v1.py" --input $inputs --output $normalized
  python "$repo/g1_screen_v1.py" normalized_g1_v1 $normalized (Join-Path $env:T64_G4A_ROOT "screened/cc-p${i}") --workers 4
}

foreach ($source in @('stackexchange_filtered','pubmed_filtered','pre_1929_books_filtered')) {
  $folder = Join-Path $env:T64_G4A_ROOT "common-pile/$source"
  $inputs = @((Get-ChildItem $folder -Filter '*.json.gz' -File).FullName)
  $normalized = Join-Path $env:T64_G4A_ROOT "normalized/$source.jsonl"
  python "$repo/normalize_common_pile_sources_v1.py" --source $source --input $inputs --output $normalized
  python "$repo/g1_screen_v1.py" normalized_g1_v1 $normalized (Join-Path $env:T64_G4A_ROOT "screened/$source") --workers 4
}
```

Before adding the books to training, run the PG-19/Gutenberg exact and near-duplicate exclusion against the normalized HathiTrust rows; G1’s source quality screen does not certify that non-overlap.
