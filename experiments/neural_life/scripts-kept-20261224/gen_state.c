/* Generate realistic fine phase/energy fields for the texture timing model. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define LIFE_FINE_WORLD 1
#define LIFE_FINE_WIDE 1
#define LIFE_VIDEO_480I 1
#define LIFE_DIAG_GATE 1
#define LIFE_MIX_NUCLEATION 0
#define LIFE_ROUND_SEEDS 0
#include "fine_world.h"
#include "life_seeding.h"

static uint8_t phase[2][LIFE_FINE_CELLS];
static uint8_t energy[LIFE_FINE_CELLS];
static uint8_t driver[32*32];

int main(int argc,char **argv){
    int gens = argc>1?atoi(argv[1]):300;
    int variant = argc>2?atoi(argv[2]):0;
    unsigned cur=0;
    life_seed_colonies(phase[0],phase[1],energy,LIFE_FINE_W,LIFE_FINE_H,1,1);
    /* Synthetic macro driver and light fields. */
    static uint8_t light[32*32];
    for(int my=0;my<32;my++)for(int mx=0;mx<32;mx++){
        double x=(mx-16)/6.0,y=(my-16)/6.0;
        double r=sqrt(x*x+y*y);
        double v=120.0*exp(-r*r*0.8)+60.0*exp(-((mx-8)*(mx-8)+(my-22)*(my-22))/18.0);
        if(variant==1) v = 200.0*(0.5+0.5*sin(mx*0.5)*cos(my*0.4));
        if(variant==2) v = 40.0 + 180.0*((mx*7+my*13)%29)/29.0;
        if(v>255)v=255; if(v<0)v=0;
        light[my*32+mx]=(uint8_t)v;
        double d=90.0*exp(-r*r*0.5)+30.0*exp(-((mx-9)*(mx-9)+(my-21)*(my-21))/12.0);
        if(variant==1) d=180.0*(0.5+0.5*cos(mx*0.33+my*0.21));
        if(variant==2) d=30.0 + 180.0*((mx*5+my*11)%31)/31.0;
        if(d>255)d=255; if(d<0)d=0;
        driver[my*32+mx]=(uint8_t)d;
    }
    for(int g=0;g<gens;g++){
        life_fine_step_band(phase[cur],phase[cur^1],energy,driver,0,LIFE_FINE_H,g);
        cur^=1;
    }
    char fn[256];
    snprintf(fn,sizeof fn,"/private/var/folders/kk/8f91x46n0_76hss0y8pjfv7m0000gn/T/opencode/state_phase_v%d.bin",variant);
    FILE *f=fopen(fn,"wb"); fwrite(phase[cur],1,LIFE_FINE_CELLS,f); fclose(f);
    snprintf(fn,sizeof fn,"/private/var/folders/kk/8f91x46n0_76hss0y8pjfv7m0000gn/T/opencode/state_energy_v%d.bin",variant);
    f=fopen(fn,"wb"); fwrite(energy,1,LIFE_FINE_CELLS,f); fclose(f);
    snprintf(fn,sizeof fn,"/private/var/folders/kk/8f91x46n0_76hss0y8pjfv7m0000gn/T/opencode/state_light_v%d.bin",variant);
    f=fopen(fn,"wb"); fwrite(light,1,32*32,f); fclose(f);
    /* Stats */
    int ph[16]={0}; unsigned long esum=0; int ehist[8]={0};
    for(int i=0;i<LIFE_FINE_CELLS;i++){ph[phase[cur][i]&15]++; esum+=energy[i]; ehist[energy[i]>>5]++;}
    printf("gens=%d variant=%d\nphase hist:",gens,variant);
    for(int i=0;i<16;i++)printf(" %d",ph[i]);
    printf("\nenergy mean=%.1f hist8:",(double)esum/LIFE_FINE_CELLS);
    for(int i=0;i<8;i++)printf(" %d",ehist[i]);
    printf("\n");
    return 0;
}
