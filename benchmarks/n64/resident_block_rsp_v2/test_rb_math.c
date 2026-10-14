#include "rb_math.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void){
    rb_model m;assert(rb_model_init(&m,malloc));
    rb_state *s=malloc(sizeof(*s));rb_quant *q=malloc(sizeof(*q));
    ra_workspace *a=malloc(sizeof(*a));assert(s&&q&&a);
    for(unsigned n=0;n<RB_MATRICES;n++)assert(rb_scale_bound(&m.m[n]));
    rb_state_reset(s);
    assert(rb_linear_cpu(&m.m[RB_WQ],s->x,s->q,q));
    /* Independent mathematical bound to unrounded Q15-weight GEMV, rather
     * than a second implementation of the epilogue's word operations. */
    const rb_matrix *w=&m.m[RB_WQ];
    for(unsigned r=0;r<w->rows;r++){
        double exact=0;
        for(unsigned g=0;g<w->cols/64;g++){
            int64_t dot=0;
            for(unsigned c=0;c<64;c++)dot+=(int64_t)rb_code(w,r,g*64+c)*q->act[g*64+c];
            exact+=(double)dot*rb_scale(w,r,g)*q->act_scale;
        }
        double bound=(w->cols/64)*(double)q->act_scale/64.0;
        bound+=8*FLT_EPSILON*(fabs(exact)+1);
        assert(fabs((double)s->q[r]-exact)<=bound);
    }
    rb_matrix *down=&m.m[RB_WD];unsigned stride=(down->rows/8)*2;
    uint8_t saved[32];
    for(unsigned g=0;g<16;g++){
        saved[2*g]=down->scales[g*stride];saved[2*g+1]=down->scales[g*stride+1];
        down->scales[g*stride]=0x7f;down->scales[g*stride+1]=0xff;
    }
    assert(!rb_scale_bound(down));
    for(unsigned g=0;g<16;g++){
        down->scales[g*stride]=saved[2*g];down->scales[g*stride+1]=saved[2*g+1];
    }
    uint32_t crc[2];
    for(unsigned shared=0;shared<2;shared++){
        rb_state_reset(s);
        assert(rb_block(&m,s,rb_linear_cpu,q,rb_attention_cpu,a,shared,NULL));
        assert(rb_head(&m,s,rb_linear_cpu,q,NULL));
        crc[shared]=rb_vector_crc(s->x,RB_D);
        for(unsigned i=0;i<RB_VOCAB;i++)assert(isfinite(s->logits[i]));
        printf("HOST fixed-contract variant=%s block_crc=%08x head_crc=%08x\n",
            shared?"shared":"independent",crc[shared],rb_vector_crc(s->logits,RB_VOCAB));
    }
    assert(crc[0]!=crc[1]);
    for(unsigned i=0;i<RB_MATRICES;i++){free(m.m[i].codes);free(m.m[i].scales);}
    free(s);free(q);free(a);puts("block_ref: bounds and both KV variants passed");return 0;
}
