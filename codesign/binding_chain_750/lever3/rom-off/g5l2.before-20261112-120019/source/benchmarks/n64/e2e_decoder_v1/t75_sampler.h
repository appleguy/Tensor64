#ifndef T64_T75_SAMPLER_H
#define T64_T75_SAMPLER_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* T-75 / G2-B R1 deterministic multiplicative repetition-penalty contract.
 * Input q[i] is the signed int32 Q6 accumulator emitted by the G3 rank-128
 * B-factor GEMV, BEFORE multiplication by its single, strictly positive
 * per-step activation scale / 64. This common scale cancels from comparisons.
 * Scores are compared exactly in signed int64: unseen 130*q; seen positive
 * 100*q; seen nonpositive 169*q. Highest wins; equal scores use lowest ID.
 * No float conversion, rounding, saturation, RNG, top-k or window eviction.
 * This defines fixed-Q6 ranking, NOT float32 trajectory equivalence. For a
 * different host model, q must first be defined/quantized identically; passing
 * arbitrary FP32 logits is not this ABI.
 *
 * seen is a 2048-byte bitset for vocabulary <=16384. Initialize for each
 * response, observe EVERY token in the complete templated prompt, then observe
 * EVERY emitted token exactly once (duplicates harmless), including EOS.
 * Selection is pure: the caller observes the winner only after committing it.
 * No state evictions occur; there is no 64-token window. Invalid arguments
 * return false without modifying state/output. The decoder must stop on its
 * tokenizer-bound EOS or context/cap separately.
 */
enum { T64_T75_MAX_VOCAB = 16384, T64_T75_SEEN_BYTES = 2048 };
typedef struct { uint32_t vocab; uint8_t seen[T64_T75_SEEN_BYTES]; } t64_t75;
bool t64_t75_init(t64_t75 *s, unsigned vocab);
bool t64_t75_observe(t64_t75 *s, unsigned token);
bool t64_t75_observe_many(t64_t75 *s, const unsigned *ids, size_t count);
bool t64_t75_select(const t64_t75 *s, const int32_t *q, unsigned count, unsigned *winner);
#endif
