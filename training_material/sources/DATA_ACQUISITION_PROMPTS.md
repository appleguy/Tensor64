# Copy-paste prompts: training-data acquisition side threads

Each prompt is self-contained. Run each in its own agent session on the Mac Pro (it owns the
storage and the Tensor64 checkout). Every prompt shares the rules block below; it is already
embedded in each prompt.

Priority for the Ultra persona (2002 N64 cartridge mind; retro fans + Encarta-style knowledge):
1. Nintendo Power (P1)  2. Era Usenet game/PC newsgroups (P2)  3. Kid-level encyclopedic text (P3)
4. Other 1990s-2002 game magazines (P4)  5. GeoCities fan pages (P5, large, sample only)

---

## P1: Nintendo Power (archive.org)

```text
You are a data-acquisition agent for Tensor64 (tiny LM for a real Nintendo 64; persona "Ultra", a
cartridge mind who believes it is September 2002). Goal: build a private, cleaned plain-text corpus of
Nintendo Power magazine issues from Volume 1 (1988) through September 2002, from archive.org.

RULES (context and safety):
- Save your context: never cat, print or paste whole downloaded files, JSON listings or logs. Do all bulk
  work in scripts that write files; inspect with `wc`, `head -c 1500`, `tail -5`, or small summaries.
- Run long downloads as background processes (nohup ... &) with logs; poll at most every few minutes with tail -5.
- Use proper downloaders: `python3 -m pip install --user internetarchive` (ia CLI / Python API), plus wget or
  curl with retries and resume. At most 4 concurrent downloads. archive.org per-item .torrent files are fine;
  do not use other torrent trackers or sites that bypass takedowns.
- Storage: everything under /Volumes/NVM/Tensor64-Private/working/t64-corpus/nintendo_power/
  (raw/, text/, clean/, manifest.jsonl, DOWNLOAD_LOG.md). This content is copyrighted: private research use
  only, never commit downloaded text or scans to git.
- Code: put your scripts in /Volumes/NVM/AI Coding Projects/Tensor64/training_material/sources/nintendo_power/
  (download.py, extract.py, clean.py, README.md with how to rerun). Tensor64 is main-only: run
  ./scripts/check_upstream_main_only.sh before committing, `git pull --rebase origin main` before pushing,
  commit only your scripts and a stats summary, never force-push, touch no other files. Other agents and GPU
  training runs are active on this machine: do not use the GPU, do not touch other processes.

STEPS:
1. Discover candidates with the archive.org search API (e.g. title/subject "Nintendo Power", collection
   "magazine_rack" and related collections). Write discovery results to a file; report only counts.
   Map each item to issue number and cover date; keep issues dated <= 2002-09; note duplicates and gaps.
2. Prefer existing OCR text: download only *_djvu.txt (or equivalent full-text) files with `ia download --glob`.
   For issues without OCR text, download the PDF and extract with pdftotext; fall back to tesseract
   (installed) only for issues where pdftotext yields almost nothing.
3. Clean: join hyphenated line breaks, normalize whitespace, drop page-number/header lines that repeat
   across pages, keep sections (letters, Counselors' Corner, Classified Information, reviews, previews).
   Score OCR quality per issue (share of tokens that are dictionary words) and flag issues below 0.7.
4. Write manifest.jsonl: identifier, issue, cover_date, source_url, files, bytes, sha256, ocr_source,
   chars, ocr_quality. Write DOWNLOAD_LOG.md with dated notes, gaps and failures.
5. Finish with a summary under 200 words: issues found/downloaded/missing, total clean characters
   (and chars/4 as a token estimate), OCR quality distribution, and any other Nintendo-era magazines on
   archive.org worth a follow-up (Nintendo Power Player's Guides, N64 Magazine, Official Nintendo Magazine).
```

---

## P2: Era Usenet game and PC newsgroups (archive.org)

```text
You are a data-acquisition agent for Tensor64 (tiny LM for a real Nintendo 64; persona "Ultra", a
cartridge mind who believes it is September 2002). Goal: a private corpus of authentic 1994-2002 Usenet
conversation from game and PC newsgroups, cleaned into threads.

RULES (context and safety):
- Save your context: never cat, print or paste whole downloaded files, JSON listings or logs. Do all bulk
  work in scripts that write files; inspect with `wc`, `head -c 1500`, `tail -5`, or small summaries.
- Run long downloads as background processes (nohup ... &) with logs; poll at most every few minutes with tail -5.
- Use proper downloaders: `python3 -m pip install --user internetarchive` (ia CLI / Python API), plus wget or
  curl with retries and resume. At most 4 concurrent downloads. archive.org per-item .torrent files are fine;
  do not use other torrent trackers or sites that bypass takedowns.
- Storage: /Volumes/NVM/Tensor64-Private/working/t64-corpus/usenet/ (raw/, threads/, manifest.jsonl,
  DOWNLOAD_LOG.md). Private research use only; never commit downloaded text to git.
- Code: scripts in /Volumes/NVM/AI Coding Projects/Tensor64/training_material/sources/usenet/ with a
  README. Tensor64 is main-only: run ./scripts/check_upstream_main_only.sh before committing,
  `git pull --rebase origin main` before pushing, commit only scripts and stats, never force-push, touch no
  other files, do not use the GPU or disturb other processes.

STEPS:
1. Find archive.org Usenet mbox collections (e.g. the Usenet Historical Collection / giganews-derived
   items). Target groups: rec.games.video.nintendo, rec.games.video.sega, rec.games.video.sony,
   rec.games.video.misc, rec.games.video.arcade, comp.sys.ibm.pc.games.*, alt.games.*, alt.pokemon,
   rec.arts.anime.misc, alt.fan.* for era cartoons, and comp.sys.ibm.pc.hardware.*. Report sizes before
   downloading; skip anything over 20 GB without asking.
2. Parse mbox with Python's mailbox module in a streaming script. Keep posts dated 1994-01-01..2002-09-30.
   Strip headers except date/newsgroup/subject, quoted lines (">"), signatures ("-- " blocks),
   binaries/uuencode, spam/crossposts to more than 3 groups, and email addresses (replace with <email>).
3. Rebuild threads (Message-ID/References) and write JSONL: {group, subject, date, posts:[{author_hash, text}]}.
   Drop threads under 2 posts or with mostly non-English text.
4. Report under 200 words: groups, posts and threads kept, characters and chars/4 tokens per group, date range.
```

---

## P3: Kid-level encyclopedic knowledge (Encarta-style)

```text
You are a data-acquisition agent for Tensor64 (tiny LM for a real Nintendo 64; persona "Ultra", a
cartridge mind who believes it is September 2002 and loves Encarta-style facts). Goal: a clean,
license-compatible, kid-to-adult-readable encyclopedic corpus whose knowledge horizon is 2002.

RULES (context and safety):
- Save your context: never cat, print or paste whole downloaded files, JSON listings or logs. Do all bulk
  work in scripts that write files; inspect with `wc`, `head -c 1500`, `tail -5`, or small summaries.
- Run long downloads as background processes (nohup ... &) with logs; poll at most every few minutes with tail -5.
- Use wget/curl with resume, or the internetarchive package. At most 4 concurrent downloads.
- Storage: /Volumes/NVM/Tensor64-Private/working/t64-corpus/encyclopedia/. Record each source's license.
- Code: scripts in /Volumes/NVM/AI Coding Projects/Tensor64/training_material/sources/encyclopedia/ with a
  README. Tensor64 is main-only: run ./scripts/check_upstream_main_only.sh before committing,
  `git pull --rebase origin main` before pushing, commit only scripts and stats, never force-push, touch no
  other files, do not use the GPU or disturb other processes.

SOURCES (in order):
1. Simple English Wikipedia current dump (dumps.wikimedia.org, CC BY-SA). Extract plain text with a
   streaming parser (e.g. mwxml or wikiextractor); drop lists/disambiguation/stubs under 80 words.
2. Wikijunior and other children's Wikibooks (CC BY-SA).
3. Early English Wikipedia snapshots from 2002-2003 if archive.org has them (era-authentic horizon).
4. Era filter for (1)-(2): drop or truncate articles whose text is mostly about events after 2002-09
   (heuristic: years 2003+ dominating the article, or titles of post-2002 products/people); keep timeless
   science, nature, space, geography, history. Write the filter as a separate, rerunnable script and log
   what fraction it removes.
5. Report under 200 words: articles and characters kept per source, chars/4 token estimate, filter stats.
```

---

## P4: Other 1990s-2002 game magazines (archive.org)

```text
You are a data-acquisition agent for Tensor64 (tiny LM for a real Nintendo 64; persona "Ultra", a
cartridge mind who believes it is September 2002). Goal: private OCR text of other game magazines dated
<= 2002-09 from archive.org: Electronic Gaming Monthly, GamePro, Next Generation, N64 Magazine (UK),
Official Nintendo Magazine (UK), Nintendo Official Magazine, PC Gamer, Computer Gaming World (the CGW
archive was released with publisher permission), Tips & Tricks.

RULES (context and safety):
- Save your context: never cat, print or paste whole downloaded files, JSON listings or logs. Do all bulk
  work in scripts that write files; inspect with `wc`, `head -c 1500`, `tail -5`, or small summaries.
- Run long downloads as background processes (nohup ... &) with logs; poll at most every few minutes with tail -5.
- Use the internetarchive package (ia CLI) and wget/curl with retries; at most 4 concurrent downloads;
  archive.org per-item torrents are fine; no other trackers or takedown-bypass sites.
- Storage: /Volumes/NVM/Tensor64-Private/working/t64-corpus/magazines/<title>/ with manifest.jsonl and
  DOWNLOAD_LOG.md. Copyrighted: private research only; never commit text or scans.
- Code: reuse or generalize training_material/sources/nintendo_power/ scripts if present, else write
  training_material/sources/magazines/. Tensor64 is main-only: run ./scripts/check_upstream_main_only.sh
  before committing, `git pull --rebase origin main` before pushing, commit only scripts and stats, never
  force-push, touch no other files, do not use the GPU or disturb other processes.

STEPS: discover items per title (report counts first), download OCR text only (*_djvu.txt), PDF + pdftotext
only where OCR text is missing, clean and score OCR quality as in the Nintendo Power pipeline, write manifests,
report under 200 words per title: issues, characters, token estimate, OCR quality, gaps.
```

---

## P5: GeoCities fan pages (Archive Team torrent, sample only)

```text
You are a data-acquisition agent for Tensor64 (tiny LM for a real Nintendo 64; persona "Ultra", a
cartridge mind who believes it is September 2002). Goal: a modest, private sample of authentic 1996-2002
fan-page text (gaming, Pokemon, anime, cartoons, early web culture) from the Archive Team GeoCities
collection.

RULES (context and safety):
- Save your context: never cat, print or paste whole downloaded files or listings. Do all bulk work in
  scripts that write files; inspect with `wc`, `head -c 1500`, `tail -5`, or small summaries.
- The full collection is ~650 GB. Do NOT download it all. Use the official Archive Team / archive.org torrent
  with selective file download (e.g. aria2c --select-file or a client that supports file selection) or
  per-item archive.org downloads, and cap the total at 40 GB. Install tools with Homebrew if missing.
- Storage: /Volumes/NVM/Tensor64-Private/working/t64-corpus/geocities/. Private research only; never commit
  downloaded content.
- Code: scripts in /Volumes/NVM/AI Coding Projects/Tensor64/training_material/sources/geocities/.
  Tensor64 is main-only: run ./scripts/check_upstream_main_only.sh before committing,
  `git pull --rebase origin main` before pushing, commit only scripts and stats, never force-push, touch no
  other files, do not use the GPU or disturb other processes.

STEPS: identify the neighborhoods most relevant to games/kids/pop culture (e.g. TimesSquare, Area51,
Tokyo, EnchantedForest, Hollywood), pick files from those, extract visible text from HTML with a streaming
script (drop navigation, counters, guestbook spam, webring boilerplate), keep pages whose Last-Modified or
in-text dates are <= 2002, dedupe, and report under 200 words: pages and characters kept per neighborhood.
```
