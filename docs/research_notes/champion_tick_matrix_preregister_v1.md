# Champion context/head/expert-buffer matrix preregistration

**Registered:** {{dt}}
**Purpose:** freeze assumptions and directional predictions before calculating the requested 2×2×2 Champion matrix or opening additional source outputs. The task-provided context-128, streamed-head, double-expert-buffer anchor is 8,113,816 B; it is a reference input, not a measured peak.

## Frozen accounting assumptions

- Matrix axes: context 128/256; rank-128 head resident/streamed; expert staging at the current double-buffer size or half-size (single-buffer hypothesis).
- Keep all other Champion geometry/weights fixed. Use the same Engram-v2 SD table for every cell and report SD backing separately from cartridge backing.
- The rank-128 factors have a stored backing copy in cartridge in **both** head modes. Resident means loaded and retained in RDRAM; streamed means fetched for each token. Do not subtract backing bytes when residency changes.
- The untied 16K input table remains row-packed in cartridge for the base matrix. The 272 B row fetch is incremental PI traffic only when the base contract says it is fetched; it does not move the table into RDRAM.
- Label stage sums and all components as analytic unless an exact matching Tick event exists. Do not call a sum an allocator-measured peak. List omitted lifetimes/allocations and model context/SD/PI event boundaries separately.
- Price the two storage/quality contracts as separate branches after the matrix: (a) one 8K dense tied input/output table; (b) 16K tied input/output with no separate untied embedding. Make vocabulary/tokenizer and tying assumptions explicit; do not select either branch.

## Predictions to compare with the matrix

1. Raising context from 128 to 256 increases RDRAM by the incremental KV live set, with cartridge and SD backing unchanged; PI traffic per token is unchanged unless context changes the executed kernel/event shape.
2. Making the rank-128 head resident lowers token-time RDRAM live bytes and PI bytes/token relative to streaming by the head payload, while **both** cases retain the same cartridge backing bytes. Streaming must add the head payload to every token's PI volume.
3. Halving the current expert double-buffer footprint saves at most half its named bytes if lifetimes are otherwise unchanged. My prediction is that this saving alone will not clear the supplied 516,336 B strict-tier deficit at context 128 / streamed head; any claim that it does must identify another lifetime alias or removed allocation.
4. The matrix's wall-time cells will mostly be `SIM-TICK extrapolated` only for the existing MoE/SD8 and rank-128 head events. The input-row DMA and expert-buffer-policy effects have no exact combined event, so those cells should say `no event` for that contribution rather than inventing timing. Changes to residency may alter the PI bound analytically without a matching full-shape event.
5. The 8K dense-tied branch reduces vocabulary capacity and changes the tokenizer/output contract; the 16K tied branch removes the separate embedding storage only if the tied factorization supplies a valid input embedding path. Neither has quality evidence here; they remain separate experiments.

## Planned outputs

For all eight matrix cells, record named RDRAM components and estimated total, strict/stretch comparison, omitted allocations, cartridge bytes, SD bytes, PI bytes/token, and event-qualified timing. Then give separate storage and quality-contract rows for the two tied alternatives, with no recommendation or freeze decision.
