#include "stream_contract.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint8_t *banks[3];static unsigned active_case;static sol5_wide wide;
bool sol5_after_pass(e_state *s,unsigned p){
    if(!active_case)return true;
    if(p==6)return sol5_knowledge(s,&wide,banks[active_case==1?0:1],active_case==1?2048:4096,sol5_cpu_wide);
    if(p==12&&active_case==3)return sol5_knowledge(s,&wide,banks[2],4096,sol5_cpu_wide);
    return true;
}
static uint8_t *readall(const char *name,size_t *n){
    FILE *f=fopen(name,"rb");if(!f)return NULL;fseek(f,0,SEEK_END);long z=ftell(f);rewind(f);
    if(z<=0){fclose(f);return NULL;}uint8_t *p=malloc((size_t)z);
    if(!p||fread(p,1,(size_t)z,f)!=(size_t)z){fclose(f);free(p);return NULL;}
    fclose(f);*n=(size_t)z;return p;
}
int main(int argc,char **argv){
    if(argc!=5)return 2;size_t n;uint8_t *core=readall(argv[1],&n);
    e_model *m=calloc(1,sizeof(*m));e_state *s=calloc(1,sizeof(*s));
    if(!core||!m||!s||!sol5_core_load(m,core,n))return 3;
    for(unsigned i=0;i<3;i++){banks[i]=readall(argv[2+i],&n);if(!banks[i]||n!=(i?SOL5_BANK_MAX:SOL5_BANK_SMALL))return 4;}
    for(active_case=0;active_case<4;active_case++){
        sol5_initial_state(s);memset(&wide,0,sizeof(wide));
        if(e_step(m,s,&e_cpu_backend,0,false)<0)return 5;
        printf("case=%u,crc=%08x\n",active_case,e_crc32_be_floats(s->x,512));fflush(stdout);
    }
    return 0;
}
