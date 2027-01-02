#ifndef TENSOR64_TINYBRAIN_H
#define TENSOR64_TINYBRAIN_H

#include <stddef.h>
#include <stdint.h>

/* Single decoder, one sequence. A scalar model can supply its own shape. */
#ifdef TB_MODEL_CONFIG
#if defined(TB_V8) || defined(TB_HEAD_CACHE)
#error A custom model requires the scalar guest
#endif
#include TB_MODEL_CONFIG
#else
#ifdef TB_V8
#define TB_GGUF_BYTES 239386336u
#define TB_WEIGHT_LABEL "V8 Q4_K_M + V Q8_0"
#else
#define TB_GGUF_BYTES 408867040u
#define TB_WEIGHT_LABEL "Q8_0"
#endif
#define TB_VOCAB 32000
#define TB_IS_STOP(t) ((t) == 7 || (t) == 1)
#define TB_D 768
#define TB_LAYERS 12
#define TB_HEADS 12
#define TB_KV_HEADS 4
#define TB_DIM 64
#define TB_EXPERTS 24
#define TB_SELECTED 4
#define TB_HIDDEN 512
#define TB_RMS_EPS 1.0e-5f
#define TB_ROPE_BASE 10000.0f
#endif
#ifndef TB_MODEL_FILE_BYTES
#define TB_MODEL_FILE_BYTES TB_GGUF_BYTES
#endif
#ifndef TB_CONTEXT
#define TB_CONTEXT 128
#endif
#if (defined(TB_N64) || defined(TB_N64_TEST) || defined(__mips__)) && TB_CONTEXT != 128
#error N64 TinyBrain requires 128 total tokens
#endif

/* A prediction counts even if the terminal ID is never fed back. */
static inline int tb_reply_budget(int prompt_tokens) {
    return prompt_tokens > 0 && prompt_tokens < TB_CONTEXT ? TB_CONTEXT - prompt_tokens : 0;
}

/* Supply the model matching this build. TB_V8 accepts native GGUF or V8S1
 * (V-only stripe32). Read exactly size bytes or return nonzero. The
 * callback must handle unaligned reads and destinations. */
typedef int (*tb_reader)(uint32_t offset, void *dst, size_t size);
#ifdef TB_PACKED_GATE
int tb_packed_gate_configure(tb_reader read_at, uint32_t base, uint32_t size);
#endif
#ifdef TB_PACKED_EXECUTOR
struct v8xt;
int tb_packed_executor_configure(const uint8_t order[16], struct v8xt *trace);
#endif
int tb_init(tb_reader read_at);
int tb_read(uint32_t offset, void *dst, size_t size);
void tb_reset(void);
const char *tb_error(void);
/* Consume one native token, returning the greedy next token, or -1.
 * During prompt prefill use tb_prefill for every token except the last. */
int tb_prefill(int token);
int tb_step(int token);
#ifdef TB_MODEL_RSP_Q8
void tb_next_scores(int ids[2], float scores[2]);
#endif
/* Consume a nonempty prompt, reusing each streamed weight band across
 * causal positions. Returns the first generated ID, or -1. */
int tb_prompt_step(const int *tokens, int count);
int tb_piece(int token, char *out, int capacity);

#ifdef TB_MODEL_RSP_Q8_PIECES
void tb_cpu_report(unsigned token);
#ifdef TB_MODEL_ROUTER_TRACE_260
void tb_router_report(unsigned token);
#endif
#endif

#endif
