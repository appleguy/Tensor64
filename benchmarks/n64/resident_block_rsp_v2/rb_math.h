#ifndef T64_RESIDENT_RSP_BLOCK_MATH_V2_H
#define T64_RESIDENT_RSP_BLOCK_MATH_V2_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "attention_ref.h"

enum { RB_D=512, RB_F=1024, RB_Q=8, RB_KV=2, RB_HD=64,
       RB_CTX=128, RB_LOOPS=4, RB_RANK=128, RB_VOCAB=8192, RB_MATRICES=9 };
enum { RB_WQ, RB_WK, RB_WV, RB_WO, RB_WG, RB_WU, RB_WD, RB_H1, RB_H2 };
typedef void *(*rb_alloc_fn)(size_t);
typedef struct { unsigned rows,cols; uint8_t *codes,*scales; } rb_matrix;
typedef struct { rb_matrix m[RB_MATRICES]; float rope_cos[32],rope_sin[32]; } rb_model;
typedef struct {
    float x[RB_D],n[RB_D],q[RB_D],k[128],v[128],a[RB_D],o[RB_D];
    float gate[RB_F],up[RB_F],ff[RB_F],down[RB_D],head_hidden[RB_RANK],logits[RB_VOCAB];
    int8_t kc[RB_LOOPS][RB_KV][RB_CTX*RB_HD],vc[RB_LOOPS][RB_KV][RB_CTX*RB_HD];
    float ks[RB_LOOPS][RB_KV][RB_CTX],vs[RB_LOOPS][RB_KV][RB_CTX];
} rb_state;
typedef struct { int16_t act[RB_F]; int32_t sums[RB_F/64]; float act_scale; } rb_quant;
typedef bool (*rb_linear_fn)(const rb_matrix *,const float *,float *,void *);
typedef struct { unsigned loop; const char *stage; uint32_t start,end; } rb_record;
typedef struct {
    rb_record records[80]; unsigned count;
    uint32_t (*clock)(void); void (*sample_heap)(void);
} rb_profile;

size_t rb_code_bytes(unsigned rows,unsigned cols);
size_t rb_scale_bytes(unsigned rows,unsigned cols);
bool rb_model_init(rb_model *,rb_alloc_fn);
void rb_state_reset(rb_state *);
int rb_code(const rb_matrix *,unsigned row,unsigned col);
float rb_scale(const rb_matrix *,unsigned row,unsigned group);
bool rb_prepare(const float *,unsigned cols,rb_quant *);
bool rb_linear_cpu(const rb_matrix *,const float *,float *,void *);
typedef bool (*rb_attention_fn)(rb_state *,unsigned,void *);
bool rb_attention_cpu(rb_state *,unsigned,void *);
bool rb_block(const rb_model *,rb_state *,rb_linear_fn,void *,rb_attention_fn,void *,bool,rb_profile *);
bool rb_scale_bound(const rb_matrix *);
bool rb_head(const rb_model *,rb_state *,rb_linear_fn,void *,rb_profile *);
bool rb_equal_bits(const float *,const float *,unsigned,unsigned *first_bad);
uint32_t rb_vector_crc(const float *,unsigned);
#endif
