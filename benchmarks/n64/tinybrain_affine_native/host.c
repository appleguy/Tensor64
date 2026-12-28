#include <assert.h>
#include "fixture.h"

int main(void)
{
    unsigned groups=0;
    for (unsigned cols=512;cols<=768;cols+=256)
        for (unsigned variant=0;variant<3;++variant) {
            const unsigned blocks=cols/WIDTH;
            make_fixture(cols,variant);
            tb_v8_prepare(input,cols,&quant);
            shifted(blocks);
            scalar(cols);
            for (unsigned r=0;r<ROWS;r+=BATCH) {
                const uint8_t *start=weights+r*blocks*GGUF, *w=start;
                for (unsigned row=0;row<BATCH;++row)
                    for (unsigned b=0;b<blocks;++b,w+=GGUF)
                        for (unsigned g=0;g<GROUPS;++g) {
                            int lanes[8]={0};
                            for (unsigned j=0;j<32;++j) {
                                unsigned q=w[16+(g/2)*32+j] << 8;
                                int acc=act[b][g*32+j]*(int)(q & ((g&1)?0xf000:0x0f00));
                                assert(acc%65536==0);
                                lanes[j%8]+=acc/65536;
                            }
                            for (unsigned h=0;h<2;++h) {
                                int sum=0;
                                for (unsigned i=0;i<4;++i)
                                    sum+=lanes[h*4+i];
                                assert(sum>=-30720 && sum<=30720);
                                raw.blocks[row*blocks+b].halves[g][h]=(int16_t)sum;
                            }
                            ++groups;
                        }
                assert(check_raw(start,blocks,raw.blocks)==0);
                consume(start,blocks,r);
            }
            assert(float_errors()==0);
        }
    printf("TBAQ_HOST groups=%u extrema=pass fp=pass\n",groups);
}
