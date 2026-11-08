/* Extract the actual four teacher-forced SOL11 rows for host_engram_replay.
 * Uses the exact guest hash/index and reads the bank's 8192-based extents. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "x5v6_engram_real.h"
int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr,"usage: %s BANK PROMPTS OUTPUT_ROWS\n",argv[0]); return 2; }
    FILE *bank=fopen(argv[1],"rb"), *p=fopen(argv[2],"rb");
    if (!bank || !p) return 3;
    uint8_t prompt[276], sector[512];
    if (fread(prompt,1,sizeof prompt,p)!=sizeof prompt || memcmp(prompt,"T64PRM01",8) ||
        prompt[11]!=1 || prompt[15]!=1 || prompt[16]!=0 || prompt[17]!=0 || prompt[18]!=0 || prompt[19]!=128) return 4;
    fclose(p);
    FILE *out=fopen(argv[3],"wbx"); if(!out) return 5;
    for(unsigned tok=124;tok<128;tok++) for(unsigned j=0;j<8;j++) {
        uint32_t ent, lba=x5r_lookup(prompt+20,tok,j,&ent);
        if (lba<X5R_BASE_LBA || lba>X5R_LAST_LBA || fseek(bank,(long)(lba-X5R_BASE_LBA)*512,SEEK_SET) ||
            fread(sector,1,512,bank)!=512 || fwrite(sector+ent*X5R_ENTRY_STRIDE,1,34,out)!=34) return 6;
    }
    if(fclose(out) || fclose(bank)) return 7;
    return 0;
}
