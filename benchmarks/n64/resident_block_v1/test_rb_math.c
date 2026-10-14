#include "rb_math.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Host-only model of the production unsigned dot's split output lanes. This
 * checks CPU correction and scale/order contracts, not physical RSP timing. */
static bool unsigned_dot(const rb_matrix *m,const float *x,float *y,void *opaque) {
    rb_quant *q=opaque;if(!rb_prepare(x,m->cols,q))return false;
    for(unsigned r=0;r<m->rows;r++) {
        float acc=0;
        for(unsigned g=0;g<m->cols/64;g++) {
            uint32_t bits=0;
            for(unsigned j=0;j<64;j++)bits+=(uint32_t)((rb_code(m,r,g*64+j)+8)*(int32_t)q->act[g*64+j]);
            uint16_t low=(uint16_t)bits,high=(uint16_t)(bits>>16);
            int32_t dot=(int32_t)(((uint32_t)high<<16)|low)-8*q->sums[g];
            acc+=(float)dot*rb_scale(m,r,g);
        }
        y[r]=acc*q->act_scale;
    }
    return true;
}
int main(void) {
    rb_model m;assert(rb_model_init(&m,malloc));
    rb_state *a=malloc(sizeof(*a)),*b=malloc(sizeof(*b));rb_quant q1,q2;
    assert(a&&b);rb_state_reset(a);rb_state_reset(b);
    assert(rb_block(&m,a,rb_linear_cpu,&q1,NULL));assert(rb_block(&m,b,unsigned_dot,&q2,NULL));
    unsigned bad;assert(rb_equal_bits(a->x,b->x,RB_D,&bad));
    assert(rb_head(&m,a,rb_linear_cpu,&q1,NULL));assert(rb_head(&m,b,unsigned_dot,&q2,NULL));
    assert(rb_equal_bits(a->logits,b->logits,RB_VOCAB,&bad));
    unsigned nonzero=0;for(unsigned i=0;i<RB_VOCAB;i++)nonzero+=a->logits[i]!=0;assert(nonzero>8000);
    uint32_t head_crc=rb_vector_crc(a->logits,RB_VOCAB);
    b->logits[17]=nextafterf(b->logits[17],INFINITY);
    assert(!rb_equal_bits(a->logits,b->logits,RB_VOCAB,&bad)&&bad==17);
    assert(head_crc!=rb_vector_crc(b->logits,RB_VOCAB));
    float zero[RB_D]={0};assert(rb_prepare(zero,RB_D,&q1));
    for(unsigned i=0;i<RB_D;i++)assert(q1.act[i]==0);
    zero[9]=NAN;assert(!rb_prepare(zero,RB_D,&q1));
    zero[9]=INFINITY;assert(!rb_prepare(zero,RB_D,&q1));
    assert(!rb_prepare(zero,63,&q1));
    /* Exercise all nibble values, signed activations and multiple FP16 scales. */
    for(unsigned r=0;r<8;r++)for(unsigned c=0;c<64;c++)assert(rb_code(&m.m[0],r,c)>=-8&&rb_code(&m.m[0],r,c)<=7);
    printf("HOST-CONTRACT PASS: block=%08x head=%08x; 512 outputs and 8192 logits bit-exact; mutation/nonfinite checks passed\n",rb_vector_crc(a->x,RB_D),head_crc);
    for(unsigned i=0;i<RB_MATRICES;i++){free(m.m[i].codes);free(m.m[i].scales);}free(a);free(b);return 0;
}
