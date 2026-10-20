#include "gru_shape.h"
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
int main(void) {
    int8_t *a=malloc(T64_GRU_PARAM_COUNT), *b=malloc(T64_GRU_PARAM_COUNT);
    assert(a && b);
    t64_gru_shape_t x,y;
    uint8_t row[4]={60,64,48,40};
    assert(!t64_gru_shape_init(&x,a,T64_GRU_PARAM_COUNT-1,1996));
    assert(t64_gru_shape_init(&x,a,T64_GRU_PARAM_COUNT,1996));
    assert(t64_gru_shape_init(&y,b,T64_GRU_PARAM_COUNT,1996));
    for(int i=0;i<4;i++){ t64_gru_shape_step(&x,row); t64_gru_shape_step(&y,row); }
    assert(x.steps==4 && x.steps==y.steps);
    assert(x.checksum==y.checksum);
    assert(x.checksum!=0);
    printf("PASS INT8 GRU synthetic geometry: params=%d checksum=%08x\n",
           T64_GRU_PARAM_COUNT,x.checksum);
    free(a); free(b);
    return 0;
}
