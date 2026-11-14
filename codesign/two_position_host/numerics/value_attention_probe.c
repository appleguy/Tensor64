/* Exercise the archived decoder's actual private first-token functions. */
#include "e2e_core.c"
#include <stdio.h>
#include <stdlib.h>
static e_model model;
static e_state state;
static void *readfile(const char *path, size_t *n) {
    FILE *f=fopen(path,"rb"); if(!f || fseek(f,0,SEEK_END)) exit(2);
    long z=ftell(f); if(z<=0 || fseek(f,0,SEEK_SET)) exit(2);
    void *p=malloc((size_t)z); if(!p || fread(p,1,(size_t)z,f)!=(size_t)z || fclose(f)) exit(2);
    *n=(size_t)z; return p;
}
static void save(const char *p,const char *name,const void *data,size_t n) {
    char path[4096]; if(snprintf(path,sizeof path,"%s.%s",p,name)>=(int)sizeof path) exit(3);
    FILE *f=fopen(path,"wb"); if(!f || fwrite(data,1,n,f)!=n || fclose(f)) exit(3);
}
#define SAVE(name,data) save(argv[5],name,data,sizeof(data))
int main(int argc,char **argv) {
    if(argc!=6) return 1;
    size_t wn,xn,qn,kn; void *w=readfile(argv[1],&wn), *x=readfile(argv[2],&xn), *q=readfile(argv[3],&qn), *k=readfile(argv[4],&kn);
    if(xn!=512*sizeof(float)||qn!=512*sizeof(float)||kn!=128*sizeof(float)||!e_model_load(&model,w,wn)) return 4;
    e_state_reset(&state); memcpy(state.q,q,qn); memcpy(state.k,k,kn);
    if(!quantize(x,512,&state.quant)) return 5;
    save(argv[5],"v_act",state.quant.act,512*sizeof(int16_t)); save(argv[5],"v_sums",state.quant.sums,8*sizeof(int32_t)); save(argv[5],"v_scale",&state.quant.scale,sizeof(float));
    if(!gemv_with_quant(&state,&e_cpu_backend,&model.w[0][M_WV],&state.quant,state.v)) return 6;
    save(argv[5],"v_q6",state.q6,128*sizeof(int32_t)); SAVE("v",state.v);
    rope(&model,0,state.q,E_NH); rope(&model,0,state.k,2);
    if(!store_kv(&state,&e_cpu_backend,0)||!attention(&state,&e_cpu_backend,0)) return 7;
    int8_t vc[128]; float vs[2]; int16_t wc[8];
    for(int h=0;h<2;h++){memcpy(vc+h*64,state.vc[0][h],64);vs[h]=state.vs[0][h][0];}
    for(int h=0;h<8;h++) wc[h]=state.wcodes[h*E_CTX];
    SAVE("vc",vc); SAVE("vs",vs); SAVE("wc",wc); SAVE("ws",state.wscale); SAVE("a",state.a); SAVE("vdots",state.vdots);
    float out[512], raw[512], alternate[512];
    for(int h=0;h<8;h++) memcpy(raw+h*64,state.v+(h/4)*64,64*sizeof(float));
    if(!linear(&state,&e_cpu_backend,&model.w[0][M_WO],state.a,out)) return 8;
    save(argv[5],"o_act",state.quant.act,512*sizeof(int16_t)); save(argv[5],"o_sums",state.quant.sums,8*sizeof(int32_t)); save(argv[5],"o_scale",&state.quant.scale,sizeof(float)); save(argv[5],"o_q6",state.q6,512*sizeof(int32_t)); SAVE("out",out);
    if(!linear(&state,&e_cpu_backend,&model.w[0][M_WO],raw,alternate)) return 9;
    SAVE("raw",raw); SAVE("alternate",alternate); save(argv[5],"alternate_q6",state.q6,512*sizeof(int32_t));
    free(w);free(x);free(q);free(k);return 0;
}
