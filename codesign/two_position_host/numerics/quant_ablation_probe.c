/* Actual archived C KV store and attention on supplied post-RoPE inputs. */
#include "e2e_core.c"
#include <stdio.h>
#include <stdlib.h>
static e_state s;
static void load(const char *p,void *buf,size_t n) {
    FILE *f=fopen(p,"rb"); if(!f || fread(buf,1,n,f)!=n || fgetc(f)!=EOF || fclose(f)) exit(2);
}
static void save(const char *dir,const char *name,const void *buf,size_t n) {
    char path[4096]; if(snprintf(path,sizeof path,"%s/c.%s",dir,name)>=(int)sizeof path) exit(3);
    FILE *f=fopen(path,"wb"); if(!f || fwrite(buf,1,n,f)!=n || fclose(f)) exit(3);
}
#define SAVE(name,arr) save(argv[4],name,arr,sizeof(arr))
int main(int argc,char **argv) {
    if(argc!=5) return 1;
    float q[8][64],k[2][8][64],v[2][8][64];
    load(argv[1],q,sizeof q);load(argv[2],k,sizeof k);load(argv[3],v,sizeof v);
    e_state_reset(&s);memcpy(s.q,q,sizeof q);
    for(unsigned t=0;t<8;t++) {
        s.pos=t;for(unsigned h=0;h<2;h++){memcpy(s.k+h*64,k[h][t],64*sizeof(float));memcpy(s.v+h*64,v[h][t],64*sizeof(float));}
        if(!store_kv(&s,&e_cpu_backend,0))return 4;
    }
    if(!attention(&s,&e_cpu_backend,0))return 5;
    int8_t kc[2][8][64],vc[2][8][64];float ks[2][8],vs[2][8];int32_t kd[8][8];int16_t wc[8][8];
    for(unsigned h=0;h<2;h++)for(unsigned t=0;t<8;t++){
        ks[h][t]=s.ks[0][h][t];vs[h][t]=s.vs[0][h][t];
        for(unsigned d=0;d<64;d++){kc[h][t][d]=s.kc[0][h][d*8+t];vc[h][t][d]=s.vc[0][h][t*64+d];}
    }
    for(unsigned h=0;h<8;h++)for(unsigned t=0;t<8;t++){kd[h][t]=s.kdots[h*E_CTX+t];wc[h][t]=s.wcodes[h*E_CTX+t];}
    SAVE("kc",kc);SAVE("vc",vc);SAVE("ks",ks);SAVE("vs",vs);SAVE("kdots",kd);SAVE("wcodes",wc);
    SAVE("qcodes",s.qcodes);SAVE("qscale",s.qscale);SAVE("wscale",s.wscale);SAVE("vdots",s.vdots);SAVE("a",s.a);
    return 0;
}
