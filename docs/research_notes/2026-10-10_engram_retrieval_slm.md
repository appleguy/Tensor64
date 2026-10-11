# External engram / non-parametric memory for a cartridge-backed Tensor64 SLM

**Date:** 2026-10-10
**Status:** Literature-backed architecture and physical-hardware-informed proposal; **no Tensor64 retrieval prototype, quality gain, or no-stall result has been physically validated**.
**Target:** Nintendo 64 with Expansion Pak (8 MiB total RDRAM), MIPS R4300i CPU, eight-lane 16-bit RSP vector unit, 4 KiB RSP DMEM, SummerCart64 read-only ROM image.
**Question:** Can a 20M–50M parameter language-model *architecture* acquire much larger frozen factual capacity without requiring the entire knowledge bank in RDRAM or blocking each decoded token?

## Decision in one page

1. **Best first prototype: token-addressed, Engram-like frozen 2/3-gram slots** with exact deterministic offsets, a small resident tokenizer normalization map, a PI DMA prefetch issued immediately after the input token is known, and a learned **gated residual** in an early-but-not-first neural block. This has the clearest path to overlap, because addresses do not depend on the hidden state. It is not semantic nearest-neighbor retrieval.
2. **Second prototype: RAM-resident centroid router + prepacked ROM candidate bundles**, with a 32–64-dimensional projected hidden-state query, 64–256 int8 centroids and 4–8 candidate values per centroid. This meets a *two-memory-tier access pattern* (resident RAM routing, then one contiguous ROM DMA), but **does not produce query-specific global top-k nearest neighbors** unless a candidate-ranking mechanism is added.
3. **If true semantic approximate top-k is required:** route via resident centroids, scan small compressed keys / PQ codes in RAM for the shortlisted cells, then DMA selected ROM value vectors. This is a **three-stage computation / two-tier storage design**, not the same as a pure two-step centroid-to-ROM lookup. A ROM-resident inverted-list scan adds further I/O and usually loses the desired one-fetch latency.
4. **Merge first with gated residual addition**, not a full RETRO-style encoder and cross-attention layer. Test k=1,4,8 and use cross-attention as an accuracy/latency comparison. Train gates and adapters with memory present, quantization-aware noise and memory dropout. Do not simply splice unrelated teacher hidden vectors into an already-trained 20M model.
5. **No-stall is conditional, not guaranteed.** A cartridge miss can be hidden only when independent CPU/RSP work is long enough to overlap PI DMA and SP DMA *without creating bus contention that cancels the gain*. Token-hash retrieval admits early prefetch. Semantic hidden-state retrieval cannot issue its final ROM read until its query becomes available, unless using a predictive/surrogate query.
6. **Feasibility warning:** at 2 bits/weight, 20M weights occupy **5.0 MB**, and 50M occupy **12.5 MB**, before scales, embeddings, execution buffers, stack, graphics and index. At idealized 1.6 bits/weight, 20M is 4.0 MB, 50M is 10.0 MB. Therefore **a genuinely resident 50M unique-weight core cannot fit in 8 MiB** even before overhead; a larger model must stream weights, use much fewer *unique* recurrent/shared weights, or use another memory mechanism. Frozen bank capacity is separate from core residency. See local [architecture specification](../N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md), including its Oct 10 size correction.

**Evidence provenance:** RETRO [1] uses chunk retrieval, an encoder and chunked cross-attention; Memorizing Transformers [2] uses learned-key/value kNN memory and learned mixing; DeepSeek Engram [3] uses *deterministic hashed token n-grams*, not centroid ANN; Memory Grafting [4] uses offline teacher representations and exact longest-suffix lookup with an Engram fallback. IVF/PQ [5,6] supplies our *proposed* ANN component. The cartridge packaging, DMA schedule, model sizes and candidate bundle choices below are **Tensor64 design hypotheses**, not the cited papers' hardware measurements.

## 1. What each architecture actually does

| Family | Query and memory | Fusion | On-console lesson |
| --- | --- | --- | --- |
| RETRO [1], 2022 | Frozen document-chunk retriever, neighbors and their continuations; retrieved passage encoder | Chunked cross-attention at selected Transformer layers | Powerful semantic context, but token/passage encoder, storage I/O and cross-attention are expensive; pre-encode and compress aggressively if tried |
| Memorizing Transformers [2], 2022 | Approximate kNN among past activation-derived key/value pairs; original memory **grows/updates at inference** | kNN attention combined with local attention via learned *per-head* gate (the published gate need not be content-dependent) | Relevant kNN fusion template, but a **frozen ROM** variant is an adaptation, not their online memorization mechanism |
| Engram [3], 2026 | Compressed token IDs; multiple hashed 2/3-gram heads; learned embedding tables | Hidden-state/query and memory/key dot-product **scalar sigmoid gate**, projected value, short depthwise causal convolution, residual | Deterministic early address computation, best overlap mechanism; learned table is normally trained with the backbone, then can be frozen at deployment |
| Memory Grafting [4], 2026 | Frequent n-grams encoded *offline* by a larger teacher; longest exact suffix match and hash fallback | Light projections and gates learned by recipient | Potential way to make ROM rows substantially more useful than random or separately trained embeddings; published gains are at far larger model scales |
| IVF / PQ [5,6] | Hidden-state projected semantic query, coarse cells, compressed shortlist and approximate rerank | Not a language-model fusion method itself | Useful indexing building block, but must resolve RAM cost and non-contiguous ROM candidate fetch |

The original Engram results are large-model evidence, **not** proof that a tiny 20M–50M model will benefit comparably. The published Engram paper reports that deterministic address prefetch can overlap early layer computation on GPU/host memory; translating that to PI/RSP requires fresh N64 experiments [3].

### Architecture A: deterministic hash bank, recommended first

~~~mermaid
flowchart LR
  T["Token IDs x(t), x(t-1), x(t-2)"] --> N["Normalize IDs in CPU / small RAM table"]
  N --> H["2/3-gram hashes, deterministic ROM offsets"]
  H --> P["Async PI DMA: ROM -> RDRAM staging"]
  P --> S["SP DMA: RDRAM -> RSP DMEM"]
  X["RDRAM resident core: early layers"] --> G["Gate using h(t) and fetched memory"]
  S --> G
  G --> R["Residual add and remaining core layers"]
  R --> O["Logits / sample token t+1"]
  O --> T
~~~

**Timing note:** for autoregressive generation, x(t+1) does not exist until sampling completes. The *next* token's hashed addresses can be computed **immediately after it is sampled**, overlapping its early layers; do **not** claim prefetch across unknown future tokens. For teacher-forced prefill, all input IDs are already known and batch prefetch is easier.

### Architecture B: resident centroid router and one bundle read

~~~mermaid
flowchart LR
  E["Early hidden state h(t)"] --> Q["Quantized query q = U h(t)"]
  Q --> C["Score C RAM centroids; choose 1-2 cells"]
  C --> O["RAM: cell -> ROM bundle offset/length"]
  O --> D["PI DMA: one contiguous 1-4 KiB candidate bundle"]
  D --> V["SP DMA / unpack quantized K,V"]
  Q --> V
  V --> A["k-way scoring + softmax or weighted average"]
  A --> G["Learned gated residual -> later layers"]
~~~

**Accuracy caveat:** a fixed bundle per centroid is a *prototype/exemplar list*, not a full ANN search. A slightly different q in the same centroid gets the same ROM candidates; relevance varies only in reweighting. If global nearest-neighbor quality matters, benchmark recall@k versus an exact host oracle.

### Architecture C: actual semantic ANN with two storage tiers

~~~mermaid
flowchart LR
  Q["Query q"] --> R["RAM coarse centroids: top-nprobe"]
  R --> P["RAM inverted shortlist: compact codes and ROM offsets"]
  P --> S["ADC/PQ rank: approximate top-k by query"]
  S --> D["PI DMA selected ROM K,V or payloads"]
  D --> G["Gated fusion / optional attention"]
~~~

This requires **more computation and RAM** than B. If offsets are scattered, top-k becomes k PI transactions, so physical latency may dominate even if total bytes are tiny. Store candidate groups together whenever possible, and evaluate the shortlist with actual corpus distributions.

## 2. Retrieval definitions and mathematical formulations

Let input token IDs be x_t, hidden state h_t^(ell) in R^d, query dimension r <= d, and external bank of N immutable records (key k_i in R^r, value v_i in R^v). A decoder predicts p(x_(t+1) | x_<=t, M). All static bank values, codebooks, index seeds, tokenizer and projections must carry a **versioned compatible embedding-space ID**.

### 2.1 Engram-style O(1) address generation [3]

Canonicalize token IDs with a host-generated lookup P:

  x'_t = P(x_t);  g_(t,n) = (x'_(t-n+1), ..., x'_t), n in {2,3}.

For each gram order n and hash head a:

  z_(t,n,a) = hash_(n,a)(g_(t,n)) mod M_(n,a)
  addr_(n,a) = ROM_base_(n,a) + stride_(n,a) * z_(t,n,a)
  e_t = concat_(n,a) dequant(ROM[addr_(n,a)]).

This is **direct addressing**, not kNN. Multiple independent hashes ameliorate, but do not eliminate, collisions. Collisions can corrupt factual associations; keep a held-out corpus and compare exact/deterministic lookup with n-gram-only controls. For predictable I/O, consider one precomposed contiguous record per gram bucket; that trades duplication/ROM space for fewer DMAs.

### 2.2 Coarse centroid selection and RAM-addressed shortlist [5,6]

Project and normalize the early hidden state:

  q_t = norm(Q_r h_t^(ell_q)),  Q_r in R^(r x d).

For RAM-resident centroids c_j in R^r, j=1..C:

  j* = argmax_j <q_t, c_j>  (cosine when normalized; otherwise use squared L2).
  S_(j*) = [o_1, ..., o_k] = resident list of ROM offsets for cell j*.
  {k_i,v_i} = DMA_ROM(S_(j*)).

**Two-stage address-to-payload route:** the list S_(j*) can be packed into a **single contiguous per-centroid bundle**, so one DMA serves k candidates. This is only an **approximate fixed shortlist**, not query-specific exact top-k. If C is small or clusters are broad, quality may be worse than direct hash retrieval.

For stronger query-dependent ranking, keep compact PQ residual codes b_i and offsets o_i in RAM for candidates in nprobe cells:

  d_hat(q,k_i) = sum_(m=1)^M || q^(m) - c_(j(i))^(m) - p_(m, b_(i,m)) ||^2;
  I_k(q) = argmin_(i in union probed lists)^(k) d_hat(q,k_i).

Here p are product-quantization residual codewords, and d_hat is **asymmetric distance computation (ADC)**. The codebooks and distance tables may be held in RDRAM or generated in a small scratch region. Then fetch ROM vectors for i in I_k(q). Complexity is roughly O(C*r + R*M + k*v) distance/transfer work per lookup, for R shortlisted records, excluding DMA/setup. This is still approximate and requires a measured recall/latency frontier.

### 2.3 Attention, gated residual and fallback

For k fetched key/value records, single-query cross-attention uses

  s_i = (<W_Q h_t, k_i> / sqrt(r) + b_i) / tau,
  a_i = exp(s_i) / sum_j exp(s_j),
  m_t = sum_(i=1)^k a_i v_i,
  h'_t = h_t + W_O m_t.

Full RETRO additionally encodes retrieved chunks and runs chunked attention [1]; this reduced formula is only **single-token key/value cross-attention**. Its k-way weights may be more useful than a single static bundle average, but softmax, additional projections and KV unpacking consume limited RSP/CPU cycles. With k=1, softmax=1 and the attention mechanism alone cannot decide if memory is irrelevant.

**Recommended Tensor64 default** is the cheaper context-aware, confidence-aware residual:

  m_t = sum_i a_i v_i  (or a preaggregated single value),
  g_t = sigma(b_g + u_h^T RMSNorm(h_t) + u_m^T RMSNorm(W_K m_t) + beta * max_i s_i),
  h'_t = h_t + g_t * W_V m_t.

Simpler Engram-faithful comparison [3]:

  k_t = W_K e_t; v_t = W_V e_t;
  g_t = sigma( <RMSNorm(h_t), RMSNorm(k_t)> / sqrt(d) );
  h'_t = h_t + g_t v_t.

The published full Engram implementation additionally applies short causal depthwise convolution and has distinct per-branch gates in an mHC backbone; **those are optional ablations here**, not part of our lightweight baseline.

If DMA is unavailable, times out, record ID is invalid, confidence is low, or bank version mismatches, set **g_t = 0** and continue the core model without the memory contribution. Train with this fallback mode, because post-hoc removal of memory learned jointly with a backbone is not necessarily graceful [3]. Sigmoid / RMSNorm / exp should be quantized lookup tables or carefully validated fixed-point approximations on N64; this note makes no cycle-cost claim.

### 2.4 Why and when can overlap work?

Let T_PI(B,n) be the measured cartridge->RDRAM time for B total bytes in n transactions, T_SP the follow-on RDRAM->DMEM copy, T_rank the CPU/RSP routing/scoring time, and T_free the *independent computation window* before memory is consumed.

For a deterministic token-hash address generated at t0, a necessary critical-path condition is

  T_addr + T_PI(B,n) + T_SP + T_unpack <= T_free

**and** measured PI/RDRAM/RSP contention must not lengthen T_free enough to erase the benefit. For semantic retrieval that requires h_t^(ell_q), also pay the query-layer dependency:

  T_exposed >= max(0, T_rank + T_PI + T_SP + T_unpack - T_independent_after_query).

Without independent work after q is produced, its retrieval remains on the token's critical path. Scheduling the memory injection several layers after token hashing gives Engram a valid prefetch window; scheduling a semantic lookup after computing the hidden-state query does **not automatically** give one. Possible compromises: (a) query from an early layer and consume after several later independent substeps; (b) query from prior token state with a predictive penalty; (c) prefetch top candidate bundles speculatively; (d) decode multiple streams/batch while one DMA runs.

An average-bandwidth condition is also required for a sustained throughput target f tokens/s:

  f * B_ROM_per_token < B_PI_effective,

with **headroom for contention**, not just equality. This condition is necessary, not sufficient, and does not bound individual miss latency. Cartridge bandwidth cannot be converted into a promise of zero stalls.


## 3. Memory index choices, precision and realistic budgets

### 3.1 Shortlist and ANN index tradeoffs

| Index | Resident memory | ROM access | Exact/approximate? | Verdict |
| --- | --- | --- | --- | --- |
| Canonical token n-gram -> 1+ hash rows | Token ID projection table and hash seeds; potentially a few KiB | Direct indexed rows (1-4 DMAs, depending on layout) | Exact address, **hash collisions remain** | **P0** for pipelining and simple hardware |
| Minimal perfect hash on selected common n-grams | MPH metadata in RAM or ROM, plus string/fingerprint validation | Direct row when exact key found; fallback hash for miss | Exact *membership* only if fingerprints/canonical key validated | **P1**, useful when specific facts / phrases dominate |
| Centroid + fixed top-k bundle | C*r bytes for int8 centroids; C*4 bytes for bundle base addresses | 1 contiguous bundle/cell | Coarse *candidate generation*, not true query-specific top-k | **P1**, low-latency semantic coarse lookup |
| Centroid + resident fixed k offsets | C*r + 4*C*k bytes before overhead | k scattered DMAs unless offline repacked | Coarse prototype shortlist | Worse physical I/O than contiguous bundle |
| IVF + resident PQ posting codes and offsets | ~N*(M+4) bytes plus centroids/codebooks if M 8-bit PQ code bytes | k selected direct ROM reads | Approximate ANN, query-specific top-k within searched lists | **P2** only if RDRAM can spare substantial RAM |
| IVF list *on ROM* | Small RAM centroid/header table | DMA list, scan, then DMA payload(s) | Approximate ANN | More serial ROM transactions; likely poor latency |
| HNSW graph on ROM | Graph pointers or hot graph in RAM | Unpredictable pointer-chasing and branching | Approximate | **Reject initially**; graph navigation causes dependent PI misses |
| LSH / multi-probe hashes | Buckets/headers, possibly RAM offset lists | Variable number of buckets | Approximate | Alternative control, compare to contiguous centroid grouping |

**Important capacity trap:** with 128 centroids and 8 fixed exemplars per cell, only **1,024 distinct exemplar slots** are *directly addressable* by that index, regardless of a much larger ROM bank. Raising the bank from 1M to 100M entries does **not** improve coverage unless the router's candidate-generation structure also grows. A true 100k-entry semantic ANN needs larger centroids, encoded postings, a hierarchical scheme, or serial ROM scans.

### 3.2 Concrete hypothetical dimensions, not benchmark results

**Compact prototype B, d=512, r=32, k=8, C=128:**

| Component | Byte calculation | Bytes |
| --- | ---: | ---: |
| RAM centroids, int8 | 128 * 32 | 4,096 B |
| RAM contiguous-bundle descriptors, (address:uint32, length:uint16, count:uint8, flags:uint8) | 128 * 8 | 1,024 B |
| Query projection matrix, INT8 | 32 * 512 | 16,384 B |
| Temporary q, scores, results | implementation-dependent | ~2-8 KiB proposed |
| ROM candidate, 32-D int8 key + 128-D int8 value + 16-B ID/scale/tag/check | 32+128+16 | 176 B / candidate |
| ROM bundle of 8 such records | 8 * 176, padded to convenient DMA length | 1,408 B (+ padding) |
| ROM all 128 centroid bundles | 128 * 1,408 | 180,224 B (0.17 MiB) |

This is deliberately tiny, so it is a **latency proof of concept**, not a large factual knowledge memory. Larger bank capacity should first be tested with **direct gram-addressed rows**, then with true ANN and an explicit RAM budget.

**Higher-coverage IVF/PQ control:** N=65,536 records, 8-byte PQ code + 4-byte ROM offset per record: 786,432 bytes (0.75 MiB) *before* centroids, IDs, list offsets, codebooks, decoder state, models and software. N=100,000 gives 1,200,000 bytes. At fixed N, 4-byte codes reduce precision but save RAM; evaluate retrieval quality. If codes/postings spill to ROM, account for extra DMA stages.

**Memory-bank ROM example:** 100,000 x (128-D INT8 value + 32-D INT8 key + 16-B metadata) = 17,600,000 B (~16.78 MiB) plus alignment/index headers. This may be a practical immutable cartridge asset, but **not** resident N64 RDRAM. A 512-D INT8 value costs 512 B/entry; quantize/project values offline to a narrower adapter dimension if quality permits.

**Bandwidth floor:** under Tensor64's measured SC64 PI profile 5/7/15/1, sustained physical throughput is approximately **11.98 MB/s** (decimal) for the qualified transfer regime. A 1,408-B contiguous candidate bundle has an ideal streaming floor of 0.118 ms; 2 KiB has 0.171 ms, 4 KiB has 0.342 ms. These are **bytes/bandwidth floors**, *not measured end-to-end fetch latencies*. One must add PI issue/setup, RDRAM arbitration, SP DMA, synchronization, unpack, query, gate and any contention. Do not extrapolate the rev2 linear per-byte fit indiscriminately beyond its measured region [7].

### 3.3 Two-step indexing recommendation by use case

- **Static phrases, entities, programming symbols:** compressed-token 2/3-gram hash or selective MPH, direct grouped ROM rows. Highest address predictability; strongest early prefetch. It does not solve semantic paraphrases by itself.
- **Tiny semantic bank (<~1k–10k candidates):** 128–512 centroids, contiguous k bundles. Its coarse approximate candidate coverage is manageable and measurable. Prefer a calibrated confidence threshold and model fallback.
- **Large semantic bank (>~10k–100k records):** RAM IVF/PQ postings where memory allows; otherwise use a hybrid of exact hashed phrase memory + small semantic bank. Do not move to ROM HNSW merely because the bank is huge.
- **Text passage retrieval:** reserve for separate design lane. Even if the index is fast, tokenizing or encoding a passage at every decode step may cost far more than the PI transfer. Prefill or query-boundary retrieval and offline passage representations are worth evaluating against single-token ROM vectors.

## 4. Physical N64 execution and scheduling

### 4.1 Verified hardware facts and local evidence

- Cartridge payload uses **PI DMA into aligned RDRAM staging**, then **SP DMA into RSP DMEM** if the RSP needs it. These are two separate DMA engines/legs, **not direct cartridge-to-RSP-DMEM DMA**. CPU can use RDRAM values directly when appropriate [8,9].
- libdragon documents alignment constraints for low-level PI DMA (e.g. 8-byte-aligned RDRAM, 2-byte-aligned ROM, even transfer length for raw write; consult exact raw-read and safe wrapper rules) and notes that general cartridge memory must not be treated like ordinary memcpy RAM [8].
- RSP **DMEM and IMEM are each 4 KiB**, which strongly favors compact vector tiles and staging one key/value bundle at a time rather than materializing large cross-attention matrices [9].
- Physical SC64 rev2's 8–1,024-byte transactions were described by roughly **48 + 3.926 * B CP0 Count ticks** for the tested range; rev3/rev4 tracked source-placement/2 KiB row and 64 KiB crossing edge behavior. The **11.98 MB/s** observed ceiling is from later qualified work. See [physical PI synthesis](../PI_RESEARCH_PHYSICAL_SYNTHESIS_2026-10-05.md) and [N64 architecture audit](../N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md). Hardware **overlap/contended tail latency for these particular retrieval access patterns is unmeasured**.
- PI and RSP/RDRAM activities are not magically independent: test CPU+PI and RSP+SP-DMA conflict explicitly with the existing co-design contention capture and schedule model.

### 4.2 Buffer ownership and scheduling rules

Use two or three **aligned** RDRAM staging buffers (e.g. a conservative 4 KiB each; exact sizing from physical measurements), a descriptor queue with generation tags, and never re-use a buffer until both its PI transfer and any downstream SP transfer have completed. A DMA completion is not a semantic proof of correctness: include ROM version/record bounds, checksums on validation fixtures, valid count, and endian/scale conversion tests. Device-specific cache coherency rules must be qualified with cached/uncached aliases, no simultaneous writes and targeted correctness canaries.

Potential overlap schedule for **hash-based** variant:

~~~text
sample x_t
CPU  | normalize x_t / hash and request ROM bundle ------------------------------|
PI   |                  [ ROM -> RDRAM buffer A ] complete                       |
RSP  | [ early block 1 compute ] [ early block 2 compute ] ... wait if needed    |
SP   |                                              [ buffer A -> DMEM tile ]     |
RSP  |                                             [ gate + residual ] [rest]    |
CPU  | [ prepare next work, if actually independent ]
~~~

This is a **dependency diagram**, not a measurement. SP DMA may need to wait for PI completion, and shared-memory traffic can reduce overlap. A useful implementation should annotate CP0 Count boundaries for request, PI start/end, SP start/end, gate ready, and first stall (if any).

For **centroid** variant the projection query is available only after some early neural layer:

~~~text
RSP  | [ blocks 1..ell_q ] -> h_t(ell_q)   [ independent work? ] [ gate ] [rest] |
CPU  |                          [ project, score RAM centroid ]                  |
PI   |                                         [ ROM bundle -> staging ]          |
SP   |                                                                  [ DMEM ]  |
~~~

Unless truly independent work exists between query and gated consumption, the entire centroid rank + ROM fetch is exposed to the decode critical path. Make this dependency graph explicit in Chakra/co-design artifacts and do not borrow GPU-host Engram latency numbers [3] as N64 predictions.

### 4.3 ROM record layout sketch

~~~text
Cartridge ROM image (immutable, versioned)
+----------------------+ offset 0
| magic / schema / EOF |
| model & tokenizer IDs|
| bank/checkpoint hash |
| layout / scales / CRC|
+----------------------+
| gram hash heads      |  fixed-row, direct offsets
| gram rows / buckets  |  grouped for minimum PI operations
+----------------------+
| centroid bundles     |  base addresses in RAM directory
|  [K0|V0|meta] x k    |  8- or 16-byte aligned row records
+----------------------+
| optional ANN payloads|  index codes typically resident in RAM
+----------------------+
~~~

A suggested per-row descriptor: (record ID, embedding-space version, quant scale indices, key/value quantization format, length). Common metadata can be stored once per bank or per bundle to avoid an excessive per-record overhead. Use offsets relative to a validated ROM base and checked integer arithmetic. ROM rows should be laid out by **measured retrieval co-occurrence** rather than by an arbitrary training order; bundle duplicates are legitimate when they reduce random DMAs enough to outweigh space.

### 4.4 Pseudocode: hash path with asynchronous prefetch

~~~c
// Schematic only: transfer API names and cache synchronization are placeholders.
// Assumes an immutable, version-matched cartridge bank and one outstanding PI
// owner at a time; no claim this is drop-in libdragon or Tensor64 source code.
token_t decode_one(token_t x_t, CoreState *state) {
    GramKey g = normalize_and_make_grams(x_t, state->recent_tokens);
    RecordSpan spans[MAX_HASH_HEADS] = checked_lookup_rom_spans(g, state->bank);

    // Bounds + bank version have already been checked. Coalesce adjacent spans.
    Ticket ticket = request_prefetch_async(spans, state->dma_ring);

    Hidden h = run_independent_early_layers(state, x_t);

    if (ticket_valid(ticket) && await_pi_complete(ticket)) {
        // Existing PI DMA must finish before requesting dependent SP DMA.
        // Ensure buffer ownership + cache visibility on the real hardware.
        MemoryTile mem = load_memory_tile_via_sp_dma(ticket);
        if (validate_record_header(mem, state->bank)) {
            h = add_gated_memory_residual(h, mem, state->adapter);
        }
    }
    // For unavailable/invalid memory, gate=0 and use ordinary residual stream.
    h = run_remaining_layers(h, state);
    return sample_logits(h);
}
~~~

**Don't turn await_pi_complete into an unbounded wait in a production decode loop.** Choose a bounded, documented fallback policy and instrument misses. Keep the *correctness* behavior (possibly skipping memory) separate from *quality* consequences when the model expects memory.

### 4.5 Pseudocode: small RAM centroid + one grouped ROM DMA

~~~python
def route_bundle(h, Q, centroids_i8, directory):
    # CPU/RSP fixed-point operations; here written as floating-point pseudocode.
    q = normalize(Q @ h)
    j = argmax([dot(q, c) for c in centroids_i8])
    desc = directory[j]        # resident RAM: start, byte_count, record_count
    assert desc.valid and desc.within_read_only_rom
    # Exactly one *contiguous* PI DMA per selected cell.
    return (q, schedule_pi_dma(desc.start, desc.byte_count))

def fuse_if_ready(h, q, ticket, adapter):
    if not ticket.done_or_valid():
        return h               # trained no-memory fallback
    K, V, metadata = unpack_and_verify(ticket.buffer)
    scores = [dot(q, k) * adapter.scale for k in K]
    a = stable_softmax(scores)
    m = sum(ai * vi for ai, vi in zip(a, V))
    gate = adapter.gate(h, m, max(scores))
    return h + gate * adapter.project(m)
~~~

For the actual IVF/PQ variant, insert query-conditioned shortlist selection **before** DMA; a generic centroid bundle is not secretly a kNN oracle.

## 5. Offline construction and training / distillation recipe

1. **Freeze the target task and tokenizer:** choose factual QA, symbol/name completion or text generation; create train/dev/test documents with held-out entities and out-of-domain paraphrases. Record tokenizer normalization P and exact bank-embedding/model versions. If training data and retrieval bank are drawn from the same documents, enforce split hygiene: report both with-bank and without-bank generalization.
2. **Establish a frozen bank builder:** (A) Engram-like learned hashed 2/3-gram embeddings trained jointly, then exported as immutable rows; (B) Memory Grafting-inspired frequent n-gram vectors from an offline larger teacher, adapted to student hidden width; (C) semantic teacher-encoded passages/keys projected to r and a narrow value dimension. Do not claim an offline teacher's arbitrary vector is automatically aligned to the student's hidden space [3,4].
3. **Train a small recipient with memory injection:** fit core and adapters jointly where feasible, or freeze a pretrained core and train only rank/adapter/gating for a cheaper first test. For the latter, compare against full fine-tuning; an adapter-only ceiling may be lower. Start with a gate bias yielding small memory residual magnitude, not saturated at 0 or 1.
4. **Use explicit data losses:** autoregressive language CE, optional KL to a larger teacher, and (for ANN) contrastive/ranking loss for positive and hard-negative memory items. A conceptual objective is
   L = L_CE + lambda_KL * KL(p_teacher || p_student) + lambda_rank * L_InfoNCE + lambda_reg * ||g*v||^2.
   This is a **proposed** Tensor64 objective; none of these coefficients are established here.
5. **Train with the *deployed* representation:** fake-quantize keys/values/scales, inject measured small fixed-point saturation/rounding noise, and keep memory layout/same embedding-space version. Use 8-bit or 4-bit storage sweeps, not guessed cross-paper quality equivalence.
6. **Train failure tolerance:** apply memory dropout, wrong-neighbor/hard-negative injection, hash-collision corruption and low-confidence/no-hit examples so gating can reject bad associations. Evaluate how quickly generation deteriorates when memory is suppressed; Engram's published post-hoc ablations illustrate that learned reliance can be high [3].
7. **Build and freeze the index offline:** cluster coarse keys (e.g. k-means) and replicate representative queries; export unit-normalized fixed-point centroids and candidate layouts. For IVF/PQ train the codebooks offline, preserve codebook and projection IDs, calculate exact-vs-approx recall@k before testing on console.
8. **Record the bank's provenance and policy:** source document IDs/digests, redaction/access status, tokenizer/version, date, model and quantizer, vector checksum and chosen license. An immutable ROM bank is **not** a universal factual database and still needs quality controls.

### First experiments to run, in order

| Experiment | Comparison | Key metrics | Pass/stop criterion |
| --- | --- | --- | --- |
| E0: ROM DMA fixture, no model | sequential vs random 128 B–4 KiB reads; grouped vs k scattered reads | CP0 ticks, PI occupancy, SP DMA, byte/CRC correctness, bus conflicts | Correct reads + confidence intervals; no unsupported size extrapolation |
| E1: hash-only skeleton | zero/one/two/four hash heads, early/late fusion | DMA overlap fraction; per-token critical-path delta; valid ID/hash collision | Must not slow core excessively or corrupt output; only then train |
| E2: learned gated memory | no bank vs ungated residual vs gate, k=1/4/8 | perplexity, recall-like factual evals, retrieval usefulness, gate histograms | Statistically credible held-out improvement at bounded tok/s penalty |
| E3: centroid bundles | 64/128/256 cells, r=16/32/64, k=4/8 | candidate recall@k vs exact host search, bank reachable coverage, latency | Demonstrate benefit despite fixed-list coverage cap |
| E4: RAM PQ shortlist | 4/8-byte codes, nprobe=1/2/4 | recall@k, resident bytes, dependent PI transactions, stalled time | Promote only when gain compensates RAM + serial I/O |
| E5: grafted bank | learned-from-scratch vs offline teacher vectors | quality / ROM byte, held-out paraphrase correctness, calibration | Prefer simpler layout if gain does not survive quantization |
| E6: placement / contention | first vs second vs later memory injection | token latency p50/p95/p99, throughput, PI/RSP overlap, CPU/RDRAM stalls | Choose measured critical path, not headline bandwidth |

**Scheduler policy:** record both **cold and Zipf-skewed warm** access mixes, cache hit ratio, number of PI transactions, average and tail interarrival time; a tiny hot-entry RDRAM cache might dominate a more sophisticated ANN. Compare a no-memory core at identical resident-weight geometry. Use controlled, repeated physical captures with 46,875,216.6578 Count ticks/s calibration where the accepted schema-19 calibration is applicable, and preserve raw ticks in canonical evidence.

**Explicit non-goals at this stage:** no retraining of an entire 50M backbone on the N64, no assumption of graph ANN hardware acceleration, no claim of verified real-world QA accuracy, no mutation of production cartridge configuration or existing physical benchmark results from this research note.

## 6. Recommendation to the Tensor64 co-design program

- **Phase A, fastest value:** add a *simulation-only* deterministic two/three-gram hashed memory node in the co-design DAG, with ROM byte count, PI DMA issue/completion, staging buffer, optional SP DMA, gate compute and memory-miss fallback. Use the measured PI/CPU/RSP overlap and held-out hardware validation regime. A design claiming overlap must show a **dependency-valid** overlap schedule.
- **Phase B, actual primitive probe:** add a minimal read-only random/contiguous candidate bank ROM diagnostic with exact bytes/guard checks, no modification of a running physical test. Measure E0 before predicting tok/s.
- **Phase C, quality:** train a small gated adapter/student on host, export quantized frozen vectors and versioned index, and compare both word-level quality and on-device time/byte before expanding ROM bank.
- **Phase D, ANN only if justified:** prove centroid bundle recall limitations on offline oracle tests; move to a resident PQ shortlist *only* if semantic paraphrase retrieval materially outperforms n-gram hash and stays within the true RDRAM budget.

**Architecture verdict:** the most promising first mechanism is **Engram-like deterministic, early-prefetched ROM tables with lightweight gated residual fusion**. A centroid + direct DMA bundle is the simplest semantic comparison. A full RETRO-style chunk encoder or ROM HNSW should **not** be the initial cartridge deployment.

## 7. Primary literature and implementation / local references

1. **Borgeaud, S. et al. (2022).** *Improving Language Models by Retrieving from Trillions of Tokens.* Proceedings of the 39th International Conference on Machine Learning, PMLR 162:2206–2240. https://proceedings.mlr.press/v162/borgeaud22a.html ; https://arxiv.org/abs/2112.04426 . RETRO: frozen retriever, differentiable neighbor encoder, chunked cross-attention.
2. **Wu, Y., Rabe, M. N., Hutchins, D., and Szegedy, C. (2022).** *Memorizing Transformers.* International Conference on Learning Representations (ICLR). https://arxiv.org/abs/2203.08913 ; https://research.google/pubs/memorizing-transformers/ . kNN lookup on non-differentiable cache of past activations and learned per-head local-vs-memory interpolation.
3. **Cheng, X., Tian, R., Zeng, W., et al. (2026).** *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models.* arXiv:2601.07372, v2 (July 12, 2026). https://arxiv.org/html/2601.07372 ; https://github.com/deepseek-ai/Engram . Deterministic hashed n-grams, context-aware sigmoid gate, lightweight convolution, host prefetch. **Not a centroid ANN implementation.**
4. **Cheng, R., Guan, Y., Wei, Y., et al. (2026).** *Memory Grafting: Scaling Language Model Pre-training via Offline Conditional Memory.* arXiv:2605.20948 (May 20, 2026). https://arxiv.org/abs/2605.20948 . Offline teacher n-gram hidden vectors, exact suffix matching, projected gated injection and hash fallback.
5. **Jégou, H., Douze, M., and Schmid, C. (2011).** *Product Quantization for Nearest Neighbor Search.* IEEE Transactions on Pattern Analysis and Machine Intelligence 33(1):117–128. DOI:10.1109/TPAMI.2010.57. https://pubmed.ncbi.nlm.nih.gov/21088323/ . Coarse cells + compressed ADC shortlist.
6. **Johnson, J., Douze, M., and Jégou, H. (2017).** *Billion-scale similarity search with GPUs.* arXiv:1702.08734. https://arxiv.org/abs/1702.08734 ; FAISS index guide https://github.com/facebookresearch/faiss/wiki/Faiss-indexes . Modern IVF/PQ indexing comparison, **GPU results not transferable to MIPS RSP**.
7. **Tensor64 local (2026).** [PI Physical Synthesis](../PI_RESEARCH_PHYSICAL_SYNTHESIS_2026-10-05.md), [Rev4 physical/codesign execution cursor](../CODESIGN_EXECUTION_CURSOR.md), [N64 native architecture (corrected Oct 10)](../N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md). These supply hardware measurements/design history, **not external-memory QA experiments**.
8. **libdragon (current docs).** [DMA controller reference](https://libdragon.dev/ref/group__dma.html). Cartridge space PI DMA access and raw/safe DMA constraints.
9. **libdragon (current docs).** [RSP reference](https://libdragon.dev/ref/rsp_8h.html). 4-KiB DMEM/IMEM, SP DMA and RSP limitations.

### Distinguish verified from proposed

- **Paper-backed:** cited retrieval/gating mechanics, corpus/index classes and Engram's GPU host-prefetch experiments.
- **Tensor64 physical evidence:** PI profile bandwidth, calibrated Count, RSP primitive execution/transfer evidence in local docs; see caveats and source traces.
- **Engineering proposals only:** 128-centroid 1,408-byte bundles, 20M/50M knowledge quality, learned no-memory fallback reliability, semantic recall, actual overlap and tokens/sec with ROM memory. None is claimed measured in this note.
