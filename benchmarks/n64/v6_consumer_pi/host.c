#include <assert.h>
#include <stdio.h>
#include "plan.h"

static uint32_t data[(CAPACITY + 2*GUARD)/4];

int main(void)
{
    for (unsigned i = 0; i < SHAPES_PI; ++i) {
        unsigned len = lengths[i];
        assert(legal(CART,TARGET,len));
        inspect(data,0,true);
        pi_check idle = inspect(data,0,false);
        assert(!idle.bad && !idle.before && !idle.after);
        for (unsigned j = 0; j < len/4; ++j)
            data[GUARD/4+j] = pattern_pi(j);
        pi_check active = inspect(data,len,false);
        assert(!active.bad && !active.before && !active.after);
        data[GUARD/4-1] ^= 1;
        data[GUARD/4] ^= 1;
        data[(CAPACITY+GUARD)/4] ^= 1;
        pi_check corrupt = inspect(data,len,false);
        assert(corrupt.before == 1 && corrupt.after == 1 && corrupt.bad == 1);
        printf("V6P,HOST,shape=%u,bytes=%u,idle=0x%08x,active=0x%08x\n",
               i,len,idle.digest,active.digest);
    }
    assert(!legal(CART,TARGET,80640) && !legal(CART+2,TARGET,32));
    assert(!legal(CART,TARGET-64,32) && !legal(CART,TARGET,14));
    return 0;
}
