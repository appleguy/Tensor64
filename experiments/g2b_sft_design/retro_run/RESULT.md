Incomplete: stage 2 token count; clean N64-relevant tokens 6,068,968 < 30M floor, so no training run; plan flips to synthetic N64 spec text
Commit: 8443b83c

- Input 166,593 passages (2.33G chars) -> English 164,712 -> exact dedup 46,525 (GameFAQs scrape holds each guide ~3-4x across title dirs; 46,528 distinct of 166,003) -> near-dup 46,114 (-411) -> decontam drop 11,167 (11,157 key-phrase+anchor per cover.go logic W=40, 10 by 8-word shingle overlap) -> admitted 34,947 passages.
- Eval sets: fixed95 (+ultra refs), evalq95, screen128, panel391 (sealed-holdout-v1), heldout200; 1,394 answer/key units.
- Decontam drops by class: gamefaqs non-N64 9,694; gamefaqs N64 1,049; IA non-N64 398; IA N64 26.
- Exact tokens (frozen tokenizer, no BOS/EOS): total 127,895,201 (gamefaqs non-N64 121.23M, N64 5.95M; IA non-N64 0.60M, N64 0.12M); N64-relevant 6,068,968. Earlier 552M/21.3M figures were chars/4.2 on undeduplicated text.
- Total retro 127.9M is above the 100M bar, but N64 at 4 epochs = 24M seen = 4% of 600M, not 14%. Not run.
- Receipts: admission_receipt.json (sha256 admitted.jsonl b850a346...1e67, dropped_decontam.jsonl 687a1e74...aead), token_count.json. Data: /Volumes/NVM/Tensor64-Private/results/b-913l8-retro/admission/; WRX80 /srv/wrx-windows/T/Tensor64/b-913l8-retro/admission/.
- Not done: mix bins, GPU arms (no GPU contact; Sabi untouched), eval. Lead decision: synthetic N64 spec text (c) or relax the 30M floor.
