/* Haidass-2.0-146M in the N64's number formats. No malloc, double or stdio. */
#ifndef HAIDASS_FIXED_H
#define HAIDASS_FIXED_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef HD_MAX_TOKENS
#define HD_MAX_TOKENS 128
#endif

enum { HD_LAYERS = 31, HD_HIDDEN = 512, HD_HEADS = 8, HD_HEAD = 64, HD_QKV = 1536,
       HD_INTER = 1664, HD_VOCAB = 36864, HD_RANK = 64, HD_ROWS_PER_CHUNK = 256,
       HD_KEYS_PER_PAGE = 512, HD_BIGRAMS = 210938, HD_TRIGRAMS = 23437 };

/* The four 4-bit matrices always use the kernel. These switch the other tensors
 * from float32 to 8-bit. Float paths exist only in PC builds (HD_PC). */
enum { HD_OUT8 = 1, HD_KV8 = 2, HD_NG8 = 4, HD_ALL8 = 7 };

/* Block ids. export_fixed.py uses the same numbering. */
enum {
    HD_B_NGIDX, HD_B_NORM, HD_B_PROJF, HD_B_PROJ8,
    HD_EMB_CHUNKS = 144, HD_BI_PAGES = 412, HD_TRI_PAGES = 46, HD_TAB_CHUNKS = 916,
    HD_B_EMBF = 4,
    HD_B_EMB8 = HD_B_EMBF + HD_EMB_CHUNKS,
    HD_B_BI = HD_B_EMB8 + HD_EMB_CHUNKS,
    HD_B_TRI = HD_B_BI + HD_BI_PAGES,
    HD_B_TABF = HD_B_TRI + HD_TRI_PAGES,
    HD_B_TAB8 = HD_B_TABF + HD_TAB_CHUNKS,
    HD_B_LAYER = HD_B_TAB8 + HD_TAB_CHUNKS,
    /* Inside a layer. */
    HD_L_SMALL = 0, HD_L_QKV = 1, HD_L_O = HD_L_QKV + 24, HD_L_GATE = HD_L_O + 8,
    HD_L_DOWN = HD_L_GATE + 52, HD_L_COUNT = HD_L_DOWN + 24,
    HD_BLOCKS = HD_B_LAYER + HD_LAYERS * HD_L_COUNT
};

/* Supplied by the platform: the first `bytes` of a block, 16-byte aligned,
 * valid until the next call. The console version waits for a card read. */
const void *hd_need(unsigned block, size_t bytes);

/* The two-step output scan. The first-pass blocks follow the plain file's blocks,
 * one for each 256 rows; HD_TOP in the state's flags selects the path. */
enum { HD_TOP = 8, HD_TOPN = 128, HD_B_TOP = HD_BLOCKS, HD_TOP_BLOCKS = HD_BLOCKS + HD_EMB_CHUNKS,
       HD_TOP_BYTES = 41984 + 4 * 256 };   /* the kernel's packet, then TOP4_TAIL */
#ifdef HD_TOP2
/* Supplied by the platform: the first pass over every row, then the best HD_TOPN
 * rows' 8-bit values (HD_HIDDEN bytes each), scales and ids, ids ascending. */
int hd_top_rows(const float *x, const int8_t *const **rows, const float **scales, const int **ids);
#endif

typedef struct {
    int flags, pos, prev, prev2, failed;
    float canon1[HD_LAYERS][HD_QKV], canon2[HD_LAYERS][HD_QKV];
    /* In tiles the RSP reads whole: k8 holds 8 positions together, v8 8 dimensions. */
    _Alignas(16) int8_t k8[HD_LAYERS][HD_HEADS][HD_MAX_TOKENS / 8][HD_HEAD][8];
    _Alignas(16) int8_t v8[HD_LAYERS][HD_HEADS][HD_HEAD / 8][HD_MAX_TOKENS][8];
    float ks[HD_LAYERS][HD_HEADS][HD_MAX_TOKENS], vs[HD_LAYERS][HD_HEADS][HD_MAX_TOKENS];
} HdState;

#ifdef HD_PC
/* float32 K/V for the checks of the other formats; not part of the console state. */
void hd_set_float_kv(float *k, float *v); /* each HD_LAYERS*HD_MAX_TOKENS*HD_HIDDEN */
#endif
#ifdef HD_TRACE
void hd_trace(int kind, int layer, const float *in, const float *out);
#endif

void hd_init(HdState *st, int flags);
/* Runs one token and returns the greedy next token, or -1 on failure.
 * logits (HD_VOCAB floats) may be NULL. Token 0 ends a document. */
int hd_step(HdState *st, int token, float *logits);
/* Pass as logits for a prompt token whose next token is not needed: the output
 * layer is skipped and hd_step returns 0. */
#define HD_NO_OUTPUT ((float *)1)
/* Runs n tokens (a prompt) through each layer together, so every weight block is
 * read once: up to `room` tokens at a time in `work` (hd_token_bytes() each,
 * 16-byte aligned). Returns the next token after the last one; `output` false
 * skips the output layer. The work memory is free again when the platform's
 * hd_work_free() is called, just before the output layer. */
int hd_prompt(HdState *st, const int *tokens, int n, void *work, int room, bool output);
void hd_work_free(void);
size_t hd_token_bytes(void);
size_t hd_scratch_bytes(void);
#endif
