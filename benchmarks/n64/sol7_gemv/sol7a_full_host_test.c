/* Host-independent SOL7A full-matrix packing and formatting checks.
 * Compile with AddressSanitizer+UBSan. No emulator/console.
 */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include <inttypes.h>
#include "sol7_layout.h"
#include "sol7a_full_pack.h"
static uint32_t st=0x45da7ef2u;
static uint32_t rng(void){st^=st<<13;st^=st>>17;st^=st<<5;return st;}
static void ck(int ok,const char *msg) {
    if(!ok){fprintf(stderr,"HOST FULL FAILED %s\n",msg);exit(1);}
}
static void wr16(uint8_t *p,uint16_t v){p[0]=(uint8_t)(v>>8);p[1]=(uint8_t)v;}
static uint16_t rd16(const uint8_t *p){return (uint16_t)(((unsigned)p[0]<<8)|p[1]);}
static int64_t floor512(int64_t v){return v>=0?v/512:-1-((-1-v)/512);}
static int canonical_code(const uint8_t *raw,unsigned rows,unsigned row,unsigned col){
    size_t pos=((size_t)(col/64)*(rows/8)+row/8)*256+((col%64)/4)*16+(row%8)*2;
    uint16_t half=((uint16_t)raw[pos]<<8)|raw[pos+1];
    return (int)((half>>(4*(col%4)))&15)-8;
}
static uint64_t compared,groups_checked,bytes_checked;
static void run_shape(unsigned rows,unsigned cols,int mode){
    unsigned K=cols/64;
    size_t weight_bytes=sol7a_full_weight_bytes(rows,cols);
    size_t meta_bytes=sol7a_full_meta_bytes(rows,cols);
    uint8_t *canon=malloc(weight_bytes),*pair=malloc(weight_bytes);
    uint8_t *raw=malloc(weight_bytes+32),*mb=malloc(meta_bytes+32);
    int16_t *act=malloc(cols*2);
    uint16_t *scale=malloc((size_t)rows*cols/512*2);
    int32_t *sums=malloc(K*4);
    uint8_t *planar=malloc((size_t)rows*6);
    ck(canon&&pair&&raw&&mb&&act&&scale&&sums&&planar,"allocate");
    memset(raw,0xa5,weight_bytes+32);
    memset(mb,0xa5,meta_bytes+32);
    for(size_t b=0;b<weight_bytes;b++)
        canon[b]=(uint8_t)(mode==0?0:mode==1?255:mode==2?0x5a:mode==4?(b/((size_t)rows*32)<10?255:0):mode==5?255:rng());
    for(unsigned i=0;i<cols;i++)
        act[i]=(int16_t)(mode==0?-8191:mode==1?8191:
                         mode==2?((i&1)?-8191:8191):mode==4?8191:mode==5?8191:(int)(rng()%16383)-8191);
    for(unsigned g=0;g<K;g++) {
        int32_t x=0;for(unsigned j=0;j<64;j++)x+=act[g*64+j];
        sums[g]=x;
        for(unsigned r8=0;r8<rows/8;r8++)
            scale[(size_t)g*(rows/8)+r8]=(uint16_t)(mode==0?(K>=16?16384:32767):
                       mode==1?1:mode==2?(r8&1?512:511):mode==4?32767:mode==5?32767:1+rng()%32767);
    }
    ck(sol7_repack(pair,canon,rows,cols),"canonical->pair");
    ck(sol7a_full_pack_weights(raw,pair,rows,cols),"chunk-major weight pack");
    ck(sol7a_full_pack_metadata(mb,act,scale,sums,rows,cols),"metadata pack");
    for(unsigned chunk=0;chunk<rows/32;chunk++)
      for(unsigned g=0;g<K;g++){
        const uint8_t *m=mb+((size_t)chunk*K+g)*288;
        int16_t even[32],hi[32],lo[32];
        ck(sol7_preprocess_act(act+g*64,even,hi,lo),"activation preproc");
        uint32_t correction=(uint32_t)(-(int64_t)sums[g]*1024);
        for(unsigned pairid=0;pairid<32;pairid++) {
            ck(rd16(m+pairid*2)==(uint16_t)even[pairid],"even meta");
            ck(rd16(m+64+pairid*2)==(uint16_t)hi[pairid],"high meta");
            ck(rd16(m+128+pairid*2)==(uint16_t)lo[pairid],"low meta");
        }
        for(unsigned lane=0;lane<8;lane++) {
            ck(rd16(m+192+lane*2)==(uint16_t)correction,"bias low");
            ck(rd16(m+208+lane*2)==(uint16_t)(correction>>16),"bias high");
        }
        for(unsigned tile=0;tile<4;tile++){
            uint16_t s=scale[(size_t)g*(rows/8)+chunk*4+tile];
            for(unsigned lane=0;lane<8;lane++)
                ck(rd16(m+224+tile*16+lane*2)==s,"scale tiles");
            const uint8_t *was=pair+((size_t)g*(rows/8)+chunk*4+tile)*256;
            const uint8_t *now=raw+((size_t)chunk*K+g)*1024+tile*256;
            ck(!memcmp(was,now,256),"weight lossless tile");
            bytes_checked+=256;
        }
        groups_checked++;
      }
    for(size_t j=0;j<32;j++){
        ck(raw[weight_bytes+j]==0xa5,"weight guard");
        ck(mb[meta_bytes+j]==0xa5,"metadata guard");
    }
    /* Invalid supplied group sums must fail closed. */
    sums[0]++;
    ck(!sol7a_full_pack_metadata(mb,act,scale,sums,rows,cols),"stale sums reject");
    sums[0]--;
    memset(planar,0,(size_t)rows*6);
    int crossed=0;
    for(unsigned row=0;row<rows;row++){
        int64_t output=0;
        for(unsigned g=0;g<K;g++){
            int64_t dot=0;
            for(unsigned col=0;col<64;col++)
                dot+=(int64_t)canonical_code(canon,rows,row,g*64+col)*act[g*64+col];
            output+=floor512(dot*scale[(size_t)g*(rows/8)+row/8]);
            if(output>INT32_MAX || output<INT32_MIN)crossed=1;
        }
        bool fits=output>=INT32_MIN&&output<=INT32_MAX;
        ck(mode==5?!fits:fits,"final32 expected validity");
        uint64_t v=(uint64_t)output & UINT64_C(0xffffffffffff);
        size_t pos=(size_t)(row/32)*192+((row%32)/8)*48+2*(row%8);
        wr16(planar+pos,(uint16_t)v);
        wr16(planar+pos+16,(uint16_t)(v>>16));
        wr16(planar+pos+32,(uint16_t)(v>>32));
        int32_t decoded=0x13572468;
        ck(sol7a_full_read_output_checked(&decoded,planar,row)==fits,
           "checked per-row signed32 accept/reject");
        if(fits)ck(decoded==output,"exact signed32");
        else ck(decoded==0x13572468,"invalid result leaves destination untouched");
        compared++;
    }
    if(mode==4)ck(crossed,"signed32 prefix crossing");
    int32_t *all=malloc((size_t)rows*4);
    ck(all!=NULL,"whole decode allocation");
    for(unsigned r=0;r<rows;r++)all[r]=0x13572468;
    bool accepted=sol7a_full_decode_checked(all,planar,rows);
    ck(accepted==(mode!=5),"whole result checked");
    if(!accepted)
        for(unsigned r=0;r<rows;r++)ck(all[r]==0x13572468,"atomic rejection");
    else for(unsigned r=0;r<rows;r++)
        ck(all[r]==sol7a_full_read_output(planar,r),"decoded all");
    free(all);
    free(canon);free(pair);free(raw);free(mb);
    free(act);free(scale);free(sums);free(planar);
}
int main(void) {
    const unsigned shape[][2]={{512,512},{128,512},{1024,512},{512,1024},{8192,128}};
    for(unsigned i=0;i<5;i++)for(int mode=0;mode<4;mode++)
        run_shape(shape[i][0],shape[i][1],mode);
    run_shape(512,1024,4);
    run_shape(512,1024,5);
    ck(compared==42496,"row count"); /* 4*(512+128+1024+512+8192) */
    printf("HOST FULL PASS shapes=5 modes=4 rows=%"PRIu64
           " groups=%"PRIu64" weight_bytes_checked=%"PRIu64"\n",
           compared,groups_checked,bytes_checked);
    return 0;
}
