#include <stdio.h>
#include <string.h>
#include "contract.h"
int main(int argc,char **argv) {
    if(argc!=4) return 2;
    FILE *weights=fopen(argv[1],"wb"), *json=fopen(argv[2],"w"), *header=fopen(argv[3],"w");
    if(!weights||!json||!header) return 2;
    uint8_t codes[8192], scales[64], out[1024];
    int16_t act[8][512]; int32_t sums[8][8], y[8][32];
    fprintf(json,"{\"schema\":\"tensor64.q6-integrated-oracle.v1\",\"banks\":[\n");
    fprintf(header,"/* Generated HOST int64 oracle hashes, not measurements. */\nstatic const uint32_t qi_golden[4][16][4] = {\n");
    for(unsigned f=0;f<4;f++) {
        fprintf(header,"{\n");
        for(unsigned b=0;b<16;b++) {
            qi_fixture(f,b,codes,scales,act,sums);
            if(f==0 && fwrite(codes,1,8192,weights)!=8192) return 3;
            for(unsigned p=0;p<8;p++) if(!t64mp_oracle(codes,scales,act[p],y[p])) return 4;
            fprintf(json,"%s{\"fixture\":%u,\"bank\":%u,\"weights\":\"%08x\",\"outputs\":[",f||b?",\n":"",f,b,qi_hash(codes,8192));
            fprintf(header,"{");
            for(unsigned mi=0;mi<4;mi++) {
                unsigned m=1u<<mi;
                for(unsigned p=0;p<m;p++) for(unsigned r=0;r<32;r++) t64mp_be32(out+(p*32+r)*4,(uint32_t)y[p][r]);
                uint32_t hash=qi_hash(out,m*128);
                fprintf(json,"%s\"%08x\"",mi?",":"",hash);
                fprintf(header,"%s0x%08xu",mi?",":"",hash);
            }
            fprintf(json,"]}"); fprintf(header,"},\n");
        }
        fprintf(header,"},\n");
    }
    fprintf(json,"\n]}\n"); fprintf(header,"};\n");
    return fclose(weights)||fclose(json)||fclose(header);
}
