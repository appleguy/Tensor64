/* CPU-only component probe of the archived decoder's normalization and GEMV. */
#include "e2e_core.h"
#include "../kernels/t64_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static e_model model;
static e_state state;
static void *read_exact(const char *path, size_t *size) {
    FILE *f=fopen(path,"rb"); if(!f || fseek(f,0,SEEK_END)) exit(2);
    long n=ftell(f); if(n<=0 || fseek(f,0,SEEK_SET)) exit(2);
    void *p=malloc((size_t)n); if(!p || fread(p,1,(size_t)n,f)!=(size_t)n || fclose(f)) exit(2);
    *size=(size_t)n; return p;
}
static void write_exact(const char *prefix, const char *name, const void *p, size_t n) {
    char path[4096]; if(snprintf(path,sizeof path,"%s.%s",prefix,name)>=(int)sizeof path) exit(3);
    FILE *f=fopen(path,"wb"); if(!f || fwrite(p,1,n,f)!=n || fclose(f)) exit(3);
}
int main(int argc,char **argv) {
    if(argc!=5) return 1;
    size_t wn=0,xn=0,nn=0; uint8_t *weights=read_exact(argv[1],&wn);
    float *x=read_exact(argv[2],&xn), *normalized=read_exact(argv[3],&nn);
    if(xn!=E_D*sizeof(float) || nn!=xn || !e_model_load(&model,weights,wn)) return 4;
    float norm[E_D], out[E_D]; t64_quant tq={state.quant.act,state.quant.sums,0.0f,E_D};
    if(!t64_norm_quant(x,model.attn_norm[0],E_D,&tq,norm)) return 5;
    write_exact(argv[4],"rms",norm,sizeof norm);
    write_exact(argv[4],"gamma",model.attn_norm[0],sizeof norm);
    if(!t64_quantize_act(normalized,E_D,&tq)) return 6;
    state.quant.scale=tq.scale;
    if(!e_cpu_backend.gemv(&state,&model.w[0][M_WQ],&state.quant,state.q6)) return 7;
    float factor=tq.scale/64.0f;
    for(unsigned i=0;i<E_D;i++) out[i]=(float)state.q6[i]*factor;
    write_exact(argv[4],"act",tq.act,E_D*sizeof(int16_t));
    write_exact(argv[4],"sums",tq.sums,(E_D/64)*sizeof(int32_t));
    write_exact(argv[4],"scale",&tq.scale,sizeof(float));
    write_exact(argv[4],"q6",state.q6,E_D*sizeof(int32_t));
    write_exact(argv[4],"out",out,sizeof out);
    free(weights); free(x); free(normalized); return 0;
}
