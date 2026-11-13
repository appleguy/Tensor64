#include "row_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Host-only independent oracle: input files are SHA-verified by harness. */
typedef struct { FILE *f; uint32_t base; } file_backend;
static t64_row_status read_sector(void *ctx, uint32_t lba, uint8_t *dst, size_t cap, uint32_t timeout, size_t *actual) {
    file_backend *b=ctx; (void)timeout;
    if (lba<b->base || fseek(b->f,(long)(lba-b->base)*512L,SEEK_SET)) return T64_ROW_BACKEND;
    *actual=fread(dst,1,cap,b->f);
    return ferror(b->f) ? T64_ROW_BACKEND : T64_ROW_OK;
}
int main(int argc, char **argv) {
    FILE *rom,*packed; file_backend backend; uint8_t stage[512], expected[272];
    const uint8_t *row; t64_row_manifest m={16384,2932444,16384,2048,250347519}; uint32_t i;
    if(argc!=4) {fprintf(stderr,"usage: crosscheck ROM PACKED ROW_OFFSET\n"); return 2;}
    rom=fopen(argv[1],"rb"); packed=fopen(argv[2],"rb");
    if(!rom || !packed || fseek(rom,strtol(argv[3],NULL,10),SEEK_SET)) {fprintf(stderr,"input open/seek error\n"); return 2;}
    backend.f=packed; backend.base=m.first_lba;
    for(i=0;i<m.count;i++) {
        if(fread(expected,1,sizeof expected,rom)!=sizeof expected ||
           t64_row_fetch(&m,i,stage,sizeof stage,read_sector,&backend,100,2048,250347519,&row)!=T64_ROW_OK ||
           memcmp(row,expected,sizeof expected)) {fprintf(stderr,"mismatch at token %u\n",i); return 1;}
    }
    if(fgetc(packed)!=EOF || ferror(packed)) {fprintf(stderr,"trailing sector data or I/O error\n"); return 1;}
    fclose(rom); fclose(packed); printf("C independently crosschecked %u real rows\n",i); return 0;
}
