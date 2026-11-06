/* HOST functional mocks. Fabricated ticks test control flow only. */
#include "libdragon.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
uint32_t n3_test_pi_registers[5]={0,64,18,7,3};
int cart_type=1;
static uint32_t ticks,lba,data0,sc_status;
static uint8_t bram[512];
static uint32_t be32(FILE *f) { uint8_t b[4];if(fread(b,1,4,f)!=4)exit(3);return (uint32_t)b[0]<<24|(uint32_t)b[1]<<16|(uint32_t)b[2]<<8|b[3]; }
static int sector(void *dst,uint32_t target) {
    if(target==0) {
        uint8_t *p=dst;memset(p,0,512);p[510]=0x55;p[511]=0xaa;p[450]=0x0c;
        /* MBR partition start2048, length1048576: geometry-only fake. */
        p[455]=8;p[460]=16;return 0;
    }
    FILE *f=fopen(getenv("N3_SPARSE_FILE"),"rb");if(!f)return -1;
    if(fseek(f,12,SEEK_SET))exit(3);
    uint32_t n=be32(f),lo=0,hi=n;
    while(lo<hi) { uint32_t mid=lo+(hi-lo)/2;fseek(f,16L+mid*516L,SEEK_SET);uint32_t got=be32(f);if(got<target)lo=mid+1;else hi=mid; }
    fseek(f,16L+lo*516L,SEEK_SET);
    if(lo==n||be32(f)!=target) {fclose(f);return -1;}
    if(fread(dst,1,512,f)!=512)exit(3);fclose(f);
    if(getenv("N3_CORRUPT"))memset(dst,0,512);
    return 0;
}
uint32_t n3_host_ticks(void){return ++ticks;}
bool debug_init_usblog(void){return true;}
void debugf(const char *s,...){va_list v;va_start(v,s);vprintf(s,v);va_end(v);}
int get_memory_size(void){return 8388608;}
int dfs_init(uint32_t x){(void)x;return 0;}
uint32_t dfs_rom_addr(const char *s){(void)s;return 0x10010000;}
int dfs_rom_size(const char *s){(void)s;return 131072;}
void data_cache_hit_writeback_invalidate(void *p,size_t n){(void)p;(void)n;}
void data_cache_hit_invalidate(void *p,size_t n){(void)p;(void)n;}
void dma_read_raw_async(void *dst,uint32_t src,size_t n){
    if(src==0x1ffe0000) {memcpy(dst,bram,n);ticks+=2000;}
    else {uint8_t *p=dst;for(size_t i=0;i<n;i++)p[i]=(uint8_t)(i*13+17);ticks+=207750;}
}
void dma_wait(void){}
uint32_t io_read(uint32_t reg){(void)reg;return sc_status;}
void io_write(uint32_t reg,uint32_t value){
    if(reg==0x1fff0004)data0=value;
    if(reg==0x1fff0000&&value=='I'){lba=data0;ticks+=7000;}
    if(reg==0x1fff0000&&value=='s'){sc_status=sector(bram,lba)?0x40000000:0;ticks+=500;}
}
void disable_interrupts(void){}
void enable_interrupts(void){}
int cart_init(void){return 0;}
int cart_card_init(void){return 0;}
int cart_card_rd_dram(void *p,unsigned l,unsigned n){if(n!=1)return -1;ticks+=41000;return sector(p,l);}
