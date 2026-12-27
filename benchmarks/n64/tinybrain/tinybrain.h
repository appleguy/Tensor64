#ifndef TENSOR64_TINYBRAIN_H
#define TENSOR64_TINYBRAIN_H

#include <stddef.h>
#include <stdint.h>

/* TinyBrainBot 360M-A75M v6 Think. Single decoder, one sequence. */
#define TB_GGUF_BYTES 408867040u
#ifndef TB_CONTEXT
#define TB_CONTEXT 384
#endif
#define TB_VOCAB 32000
#define TB_IS_STOP(t) ((t) == 7 || (t) == 1)

/* Supply the original, unmodified GGUF. Read exactly size bytes or return
 * nonzero. The callback must handle unaligned reads and destinations. */
typedef int (*tb_reader)(uint32_t offset, void *dst, size_t size);
int tb_init(tb_reader read_at);
int tb_read(uint32_t offset, void *dst, size_t size);
void tb_reset(void);
const char *tb_error(void);
/* Consume one native token, returning the greedy next token, or -1.
 * During prompt prefill use tb_prefill for every token except the last. */
int tb_prefill(int token);
int tb_step(int token);
/* Consume a nonempty prompt, reusing each streamed weight band across
 * causal positions. Returns the first generated ID, or -1. */
int tb_prompt_step(const int *tokens, int count);
int tb_piece(int token, char *out, int capacity);

#endif
