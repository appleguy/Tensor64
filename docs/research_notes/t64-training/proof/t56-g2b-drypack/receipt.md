# T-56: G2-B CPU dry-pack receipt

**Verdict: G3 BLOCKED; UNCLEAN / RANDOM_INIT / HOST + ANALYTIC evidence.**
The exact requested checkpoint exists, but the supported exporter cannot export
this architecture. There is no deployable G2-B image, ROM, Ares inference result,
or <=1,000 ms/token result. The conditional byte layout fits both RDRAM limits
and the cart limit **only with Engram on SD**. Putting all requested Engram rows
on the cart does not fit. Do not mark PREREG row 8 passed from this receipt.

## Inputs and completed stages

- Architecture: `lightning16k_moe_engram_rank128_arch_draft_v1.json`, SHA
  `e86cfa93`; 16,384 vocabulary, untied rank-128 head, 5 groups x 2 physical
  layers x 2 loops, shared loop KV, ctx 256 for deployment (checkpoint maximum
  512). Engram v2 is active despite legacy `use_engram=false`.
- Checkpoint: CPU PyTorch 2.14.1, seed 1996, `qat_scale=q15` metadata,
  932,138,496 parameters, 3,741,192,197 file bytes, SHA `912bb65f`.
  Random initialization establishes sizes, not trained quality or numeric parity.
- Tokenizer: T-50 provisional candidate `8db1fa4a`, 16,384 IDs; JSON 1,137,087 B.
  It is the historical 10K-prefix candidate, not the tokenizer of record.
  T-50 remains blocked on admitted membership; final SHA must replace this pin
  before freeze. This diagnostic never reads or scores lockbox content.
- Exporter: `ed91f642` Q15 revision or later, actual source SHA `d5651f91`.
  CLI exit 1, no export manifest; first failure is vocabulary 16384 vs 8192.
- Stock tokenizer-asset CLI: exit 1, expects 8192 entries. Calling its existing
  packer with process-local `VOCAB_SIZE=16384` produces a **host-only diagnostic**
  asset of 198,166 B, SHA `869eecca` (56 B header, 98,304 B index, 99,806 B pool).
  This does not establish N64 tokenizer integration or encoding/BPE support.
- B07 emitter: source SHA `2f580759`; ctx 256. JSON-tokenizer payload fails ROM
  capacity. Compact-tokenizer conditional layout passes structural validation,
  SHA `eea4d46a`. The separate RAM-only layout uses tiny ROM proxies and is
  retained solely as a diagnostic, never as an image-fit result.
- t64calc v1: source revision `adb99d82`, source SHAs `930359f0` (main) and
  `4634703f` (layout); reused binary SHA `7c0f0ca6`. `layout ... --json` and
  `ledger ...` both exit 0 on the compact layout / declared allocation ledger.
  T-15 is still backlog, so its v2 checker is unavailable.
- ROM and Ares: not run because export is blocked and the chain does not execute
  this graph. SCO-620's script explicitly boots a transport-only synthetic main;
  even its successful boot would not establish G2-B inference. Its files and
  output paths were left untouched. No GPU, SC64 or console operations.

Full source, checkpoint and stage output/log SHA-256 values are in `receipt.json`.
Fresh t64calc results are in `t64calc_layout.json` and `t64calc_ledger.json`.

## Cart and SD accounting

These are source-shaped payload calculations in the existing INT4/Q15 tile and
Engram row formats, **not bytes emitted by a successful export**. INT4 matrices
use 8x64 tiles, 256 code bytes + 2 Q15 scale bytes per tile; auxiliary tensors
use FP32. Rank-head matrices require a target ABI that does not yet exist.

| Component | Conditional cart bytes | Basis |
|---|---:|---|
| Input embedding | 4,227,072 | 16384 x 512 INT4/Q15 |
| Core attention/shared FFN | 8,751,360 | 10 distinct physical blocks |
| MoE experts | 49,536,000 | 10 blocks x 10 complete experts |
| Auxiliary / routers / norms / step state | 296,960 | FP32 parameter payload |
| Engram projections | 264,192 | INT4/Q15 |
| Factorized output head | 1,089,792 | 33,024 A + 1,056,768 B |
| Derived RoPE tables | 131,072 | checkpoint maximum 512 retained |
| Provisional decode asset | 198,166 | host-only compact representation |
| Runtime/ROM code prefix | 1,048,576 | B07 reservation; no linked code size |
| USB excluded address window | 1,048,576 | hole charged to image extent |
| Stored alignment / tail | 42 | B07 packing |
| Engram rows | 0 | **429,504,512 B on SD**, excluded from cart |
| **Declared cart image extent** | **66,591,808** | includes prefix, hole, padding |
| **Cart limit** | **66,977,792** | 64 MiB minus 128 KiB |
| **Remaining** | **385,984** | actual headers/code/tokenizer integration unproved |

Engram row counts are prime-rounded to `[1179649, 1966123]`, four tables per
order, 64 columns each. Logical INT4+FP16-scale rows occupy 427,824,992 B;
15 rows per 512 B sector occupy **429,504,512 B**. These are different quantities.
B07 v1 has no SD extent/address-space contract, so its passing cart layout
cannot validate this backing store. With those SD payloads added to the cart,
the extent is at least **496,096,320 B**, exceeding the limit by 429,118,528 B.

## Resident RDRAM accounting (ctx 256)

All entries are **conditional reservations**, not linked allocations or measured
high-water. `buffer_count` divides a region's total reservation; it does not
multiply it. Complete per-region output is in `rdram_declared_ledger.json`.

| Component | Bytes | Basis / unresolved sufficiency |
|---|---:|---|
| Runtime + stack + heap | 786,432 | 524,288 + 131,072 + 131,072 |
| Resident weights + RoPE | 692,224 | auxiliary + Engram projections + RoPE |
| Core loop-reuse/prefetch slabs | 2,625,408 | 3 physical-block payloads, unimplemented schedule |
| Expert bank | 990,720 | 2 complete expert slabs |
| Committed KV | 696,320 | 10 physical layers x 2 K/V x ctx256 x 136 B |
| Staged + undo KV | 43,520 | 8 positions each; 21,760 + 21,760 |
| Journal metadata | 8,192 | placeholder |
| Activations + factor-head intermediates | 126,976 | 125,952 + 1,024 |
| Logits / Q6 / RSP output / guards | 196,736 | 3 x 65,536 + 128 |
| Engram working/cache allocation | 189,440 | B07 placeholder |
| PI input + head stream + SD stage | 131,584 | 512 + 65,536 + 65,536 |
| Tokenizer work | 16,384 | full tables/encoder lifetime not established |
| Framebuffer / booth UI estimate | 153,600 | one 320x240x16-bit buffer; fonts/UI unknown |
| Other state / loop history allowance | 65,536 | prior-token routing/state completeness unproved |
| **Declared total** | **6,723,072** | no measured high-water |
| **Margin to strict 7,597,480** | **874,408** | conditional |
| **Margin to G3 8,357,228** | **1,634,156** | conditional |

KV assumes 1-byte codes + FP32 scale per 64-element head row; the checkpoint
does not prove this target cache ABI. Sharing loops removes duplicate loop KV,
but does not prove prior-token routing passes, cache updates and activation
lifetimes correct. Conservatively adding the complete decode asset resident
(198,208 B aligned) plus a second framebuffer (153,600 B) raises the estimate to
7,074,880 B: still 522,600 B below strict, before unknown encoder tables, fonts,
allocator overhead and any missing inference state. No physical-fit claim follows.

## Exact blockers and smallest changes

1. **Exporter/oracle graph:** `validate_config` rejects `vocab_size=16384`,
   `kv_share_loops=True`, and `head_rank=128`. Its tensor/record specs hard-code
   8192 embedding rows, lack A/B head records, and its packed CPU decoder also
   hard-codes 8192 token bounds/history sentinel. Add all three graph semantics,
   record shapes, record-reloaded parity and runtime bindings together. Existing
   MoE and Engram-v2 packing are implemented for the supported 8K graph; they
   should not be reported as entirely missing.
2. **Tokenizer:** parameterize the stock 8K asset path, bind all 16K decode/control
   IDs and byte fallback in the target, and inventory any encoding/merge tables.
   Replace provisional `8db1fa4a` with T-50's final tokenizer and rerun sizes.
3. **Layout/runtime:** represent the 429,504,512 B SD extent and row lookup/cache
   plan; bind real exports and linked runtime allocations, shared-loop KV,
   factorized-head streaming, routing passes, output buffers and UI lifetimes.
   Structural v1 validation is not a complete deployment validator.
4. **Execution:** produce an architecture-compatible inference ROM before Ares;
   report Ares as functional evidence only. <=1,000 ms/token remains untested.

**Decision input for the Lead:** with intended SD backing, the declared sizes
need no vocabulary or context reduction. The current blocker is implementation,
not a demonstrated memory overflow. Reducing ctx256 to ctx128 saves 348,160 B
of committed KV (journals unchanged), but cannot fix cart size or the graph ABI.
An otherwise-identical 8K/r128 model saves **2,641,920 B** of embedding/head
payload, giving a cart bound no greater than 63,949,888 B if the tokenizer does
not grow. It still needs rank-head and shared-loop support; vocabulary alone
does not make it compatible with SCO-587's supported 8K tied-head/nonshared-KV
graph. Switching to that different graph requires a fresh layout and quality
decision, not substituting config fields for export.

If all rows must be cart-resident, neither ctx128 nor 8K closes a ~429 MB
deficit. Under these same reservations, four heads per order allow at most 188
sectors summed across the two per-head row tables. For example prime row counts
`[1051,1753]` consume 385,024 B, making a 66,976,832 B declared extent with only
960 B spare, before any new headers. That is a severe capacity change and an
arithmetic bound, not a quality recommendation or deployable configuration.
Keep SD backing or have the Lead select a substantially smaller Engram/fallback.

## Reproduction, preservation and continuation

The diagnostic driver is `scripts/dry_pack_g2b_t56_v1.py` (SHA `06a9b474`).
Use the existing CPU environment with `--out NEW_PRIVATE_DIRECTORY --tokenizer
TOKENIZER_JSON`; `--reuse-checkpoint` accepts the saved seed-1996 checkpoint.
The driver intentionally attempts unsupported stages and reports BLOCKED;
its own exit 0 does not mean export or G3 passed. Recheck every input hash.

Private durable artifacts:
`/Volumes/NVM/Tensor64-Private/working/g2b_t56_cpu_drypack_v1/` holds the original
checkpoint and t64calc binary; `g2b_t56_cpu_drypack_v3/` holds the authoritative
diagnostic outputs and failed-stage logs. v1/v2 outputs are retained historical
iterations. Preserve these groups; no deletion timer. The checked-in JSONs are
small evidence copies. The checkpoint SHA was freshly reverified with zhash;
all recorded source hashes still match the live source. No completed expensive
initialization or export attempt was repeated after recovery.

UNCLEAN residuals inherited from the emitter: 178 train / 4 validation legacy
locked-evaluation hits unresolved; 297 train / 2 selection lexical candidates
excluded without independent disposition; semantic, near-duplicate,
source-family and SFT all-turn scans incomplete; never train on or score lockbox.

Next evidence needed for PREREG row 8: graph-capable export + final T-50 tokenizer,
real cart/SD/RDRAM map and a functional inference ROM. This receipt finishes
the requested dry-pack investigation and reports those G3 blockers to SCO-869;
it does not approve a freeze or make the Lead's 8K decision.
