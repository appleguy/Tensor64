# SCO-413 exact byte-event oracle: state growth on the real teacher tokenizers (SCO-634)

Evidence class: HOST = tokenizer-only measurement (no model, no C1 text, no logits, CPU only).
ANALYTIC = arithmetic on HOST counts or an independent DP; assumed evals/s rates are assumptions, not measurements.

Code: `sco413_oracle_state_growth_v1.py` (imports `sco301_multitoken_completion_oracle_v1.complete_byte_prefix` unmodified,
oracle source SHA-256 `1032e75a...fd4ba`, matches the SCO-413 report). Tests: `test_sco413_oracle_state_growth_v1.py` (19).
Private outputs (per-piece CSV, summary JSON, SHA256_MANIFEST.json): `/Volumes/NVM/Tensor64-Private/working/overnight-sco627/SCO-634/`.

## Method

- Target set: every ordinary Ultra16K piece (16,382 = all IDs except specials 0 EOS and 1 PAD), as raw bytes.
- Teachers: LFM post, Nemotron post, Qwen3.8-27B. Token to bytes via the ByteLevel map; specials from added_tokens `special=true`
  excluded; non-special added tokens are ordinary. Decoding cross-checked against the `tokenizers` library: 0 diffs.
- Stub: the oracle rejects a literal probability-1 stub (needs a normalized distribution), so the teacher is a uniform stub, p = 1/V
  over ordinary tokens, with one terminal sink for byte-inconsistent and special tokens. Branches whose bytes start with the remaining
  target are folded into one aggregate success branch (expanding them per token was verified identical on 200 random pieces per teacher).
  Lookups use bisect on sorted byte keys. This is a documented deviation: only the path structure matters, not the probabilities.
- Definitions: queries = histories (teacher next-token distributions needed); segmentations = histories x final tokens whose bytes
  start with the remaining target (exact = final token equals the remaining bytes); frontier_d = histories with d tokens, max_frontier
  = max over d; depth = tokens in the longest valid segmentation.
- Independent DP cross-check (E[i] = segmentations of target[:i]; queries = sum E[i], i<L): 0 mismatches on all 16,381 uncapped pieces
  per teacher; mass check 0 mismatches. Brute-force equality on toy vocabs (all targets up to 8 bytes over {a,b}).
- Caps (recorded, never silently dropped): 2,000,000 queries per piece, 20 s per piece, hop cap L+1 (cannot bind).

## Ultra16K identity

Variant `direct`, `ultra16k_native_20261030_v1/direct/tokenizer.json`, SHA-256
`b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`. Established by hashing the file and matching it to
`student_tokenizer_sha256` in the C1 `PROJECTED_C1_258_EVENTS/MANIFEST.json`. The reason_8, reason_16 and reason_30 variants hash identically.

## HOST results per teacher (uncapped pieces, n = 16,381 each)

| teacher | queries p50/p95/max | segmentations p50/p95/max | max frontier p50/p95/max | depth p50/p95/max | time per piece mean / p50 / p95 / p99 / max |
|---|---|---|---|---|---|
| LFM post | 32 / 1,280 / 55,428 | 19,687 / 679,143 / 24,917,257 | 10 / 312 / 11,198 | 6 / 12 / 18 | 2.0 ms / 216 us / 8.3 ms / 32 ms / 367 ms |
| Nemotron post | 31 / 1,082 / 50,242 | 10,549 / 287,382 / 23,188,352 | 10 / 258 / 10,400 | 6 / 12 / 18 | 1.5 ms / 217 us / 6.5 ms / 23 ms / 350 ms |
| Qwen3.8-27B | 32 / 1,214 / 65,460 | 19,153 / 544,804 / 30,421,981 | 10 / 294 / 13,331 | 6 / 12 / 18 | 1.5 ms / 205 us / 6.4 ms / 24 ms / 332 ms |

Timings are noisy: the host load average was about 18-21 on 24 cores (shared with other agents). Per-length-stratum and
leading-whitespace tables are in the summary JSON. Leading-ASCII-whitespace pieces (12,243) dominate state:
LFM mean 373 queries versus 28 for the other 4,138 uncapped pieces.

### Capped piece (1 per teacher, same piece)

Ultra ID 6875, 32 x `-` (hex `2d` x 32). The oracle stopped at the 2,000,000-query cap (11-15 s wall). Exact sizes from the DP (ANALYTIC):

| teacher | exact queries | exact segmentations | partial frontier (lower bound) | unresolved mass at cap (uniform stub) |
|---|---|---|---|---|
| LFM post | 2,146,661,976 | 1.63e12 | >= 344,863 | 1.4e-4 |
| Nemotron post | 1,468,238,269 | 1.20e12 | >= 375,729 | 6.9e-5 |
| Qwen3.8-27B | 2,147,251,223 | 1.99e12 | >= 345,021 | 7.3e-5 |

Depth is 32 (all 256 single-byte tokens exist). Repeated-character pieces explode; the 16K union below is dominated by this one piece.

## 24 C1 mismatches (ANALYTIC projection)

The 24 mismatch piece IDs are not in the SCO-413 report or the C1 manifest; recovering them needs C1 text or gold-ID rows, which were
not read. This is therefore a length/whitespace-stratum projection: 22 pieces from the leading-whitespace stratum and 2 from the other
(the C1 leading-whitespace fraction is an assumption), all 24 at the same statistic of finished pieces. "extra" evals exclude each
query's root (the position's own teacher distribution already exists).

| teacher | mean: extra evals / stub CPU | p95 | p99 | max (24 x worst finished piece) |
|---|---|---|---|---|
| LFM post | 8,248 / 0.06 s | 33,444 / 0.24 s | 123,274 / 0.84 s | 1,284,926 / 8.4 s |
| Nemotron post | 7,066 / 0.05 s | 29,126 / 0.18 s | 97,640 / 0.58 s | 1,161,928 / 8.2 s |
| Qwen3.8-27B | 7,892 / 0.04 s | 32,212 / 0.17 s | 115,520 / 0.59 s | 1,505,632 / 7.7 s |

At assumed teacher rates of 10 / 100 / 1000 single-token evals per second (assumptions, not measurements), the mean scenario costs
about 825 / 82 / 8 s (LFM), 707 / 71 / 7 s (Nemotron), 789 / 79 / 8 s (Qwen). The capped piece was excluded from these means and is
reported above.

## Full 16K pass (ANALYTIC)

Independent per-piece histories over the finished pieces (extra evals): LFM 4.67M, Nemotron 4.01M, Qwen 4.47M, plus the capped piece
(1.5e9-2.1e9 queries). If all pieces are scored at one context position, histories are shared across pieces (union over distinct strict
prefixes). Extra evals per scored position by longest piece included:

| max piece bytes | LFM | Nemotron | Qwen |
|---|---|---|---|
| 8 | 243,871 | 232,800 | 242,028 |
| 12 | 1,678,934 | 1,495,653 | 1,629,963 |
| 16 | 3,338,897 | 2,821,165 | 3,170,366 |
| 24 | 3,457,776 | 2,924,949 | 3,298,914 |
| 32 (all, includes the dash piece) | 2,150,086,985 | 1,471,134,904 | 2,150,517,369 |

Times 606 qualified C1 positions with no sharing across positions, pieces <= 16 bytes: 2.02e9 (LFM), 1.71e9 (Nemotron), 1.92e9 (Qwen)
extra evals. At 10 / 100 / 1000 evals/s assumed, one position with pieces <= 16 bytes is about 334k / 33k / 3.3k s (LFM).

## Recommendation (CPU; recommendation only, nothing launched)

Oracle path enumeration is cheap CPU work: median 0.2 ms per piece, p99 about 30 ms, and the 24-mismatch mean scenario enumerates in
under 0.1 s. CPU is sufficient for the 24 mismatches; no GPU is needed for enumeration. The open cost is the extra single-token teacher
evaluations (counts above: about 8k mean, 33k p95 for 24 events), which the existing teacher scorer must run; that is a
teacher-evaluation batching and KV-reuse question, not an enumeration one. State growth is heavily tailed, so an exact full-16K pass
needs explicit state/branch caps (for example max piece length 16, top-k branches, a query budget) with reported residual mass;
without caps the repeated-character piece dominates the shared union by about 600x (2.15e9 versus 3.5e6 extra evals for LFM).

## Caveats

- Uniform stub, so mass results (such as unresolved mass at the cap) describe the stub, not a real teacher; counts are exact.
- Assumed evals/s rates are not measurements. Host timings are contention-noisy.
- LFM output width 128000 versus 125017 known token IDs: only tokenizer-known IDs are enumerated.
- Qwen has an NFC normalizer; it does not affect token-to-bytes, so it does not change this enumeration.
- The oracle event is a byte-prefix cylinder (P(next bytes begin with x)), not P(next student token = x); counts here are per cylinder.
- The capped piece's measured frontier is only a lower bound; its exact queries and segmentations come from the DP.
