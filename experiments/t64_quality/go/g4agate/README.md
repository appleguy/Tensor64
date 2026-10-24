# g4agate (Go)
Family gates for the G4a (Common Corpus newspapers/books, Common Pile) screened rows, from the data cursor:
year >= 1850 when a year is in the row id, archaic words < 3 per 1000 words, OCR-noise character fraction <= 0.05.
Rows are copied verbatim when they pass; per-file `<name>.gate.json` records every reject reason (rejects are counted, not kept).
OCR noise = fraction of runes that are not letters, digits, whitespace or ordinary punctuation (`.,;:'"!?-()[]&$%/` and typographic quotes/dashes) -
a heuristic with no dictionary; audit kept/rejected samples before trusting the thresholds (see test).
Usage: `g4agate -in DIR -out DIR [-workers N]`. Active processing on NVM: copy DIR there first.
