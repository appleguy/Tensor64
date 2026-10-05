# Legacy root-level SRAM dumps

These 11 files were preserved from the repository root and moved here without
changing their contents. Each is a 32 KiB SRAM image captured on 2026-10-04.

The hardware telemetry extractor reports `salvage-only` for every image:
T64HW02 is missing or damaged, so the text payload is not validated. The
legacy offset-zero T6RJ probe journal is readable, as is the independent
T64LIVE1 record. All 11 images share live sequence 1764, startup current 9 of
46, and log sequence 132. Journal sequences and stages vary between captures;
retain each raw image for parser regression and crash-history analysis.

Files:

- `save-261004205421.313267000.sav`
- `save-261004205425.190347000.sav`
- `save-261004205430.994204000.sav`
- `save-261004210459.861238000.sav`
- `save-261004210503.737852000.sav`
- `save-261004210509.540514000.sav`
- `save-261004211008.378054000.sav`
- `save-261004211950.757114000.sav`
- `save-261004213213.347494000.sav`
- `save-261004213217.224989000.sav`
- `save-261004213223.002724000.sav`
