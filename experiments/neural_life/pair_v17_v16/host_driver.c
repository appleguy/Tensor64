/* Uses a generated, verbatim prefix of the ROM's main.c and shared hooks. */
#include "main_kernel.c"
#include "pair_hooks.h"
int main(int argc,char **argv){
    bool paced=argc>1 && strcmp(argv[1],"paced")==0;
    struct timespec start;clock_gettime(CLOCK_MONOTONIC,&start);
    static uint16_t framebuffer[256*240];static uint8_t texture[TEX_CELLS];
    surface_t fb={framebuffer,512};tex.buffer=texture;tex.stride=TEX_W;
    for(int i=0;i<256;i++)phase_sin[i]=sinf((float)i*(2.f*PI/256.f));
    init_version_cells();rng=PAIR_SEED;reset_world();write_texture();update_palette();cpu_draw_life(&fb);pair_start();
    for(frame=1;frame<=720;frame++){
        if(paced){
            int64_t target=(int64_t)(frame-1)*100000000;
            for(;;){
                struct timespec now;clock_gettime(CLOCK_MONOTONIC,&now);
                int64_t remaining=target-((int64_t)(now.tv_sec-start.tv_sec)*1000000000+now.tv_nsec-start.tv_nsec);
                if(remaining<=0)break;
                struct timespec pause={remaining/1000000000,remaining%1000000000};nanosleep(&pause,NULL);
            }
        }
        pair_host_ms=(frame-1)*100u;pair_controls();
#if LIFE_FINE_WORLD
        int band=(frame-1)%2,first=band*(TEX_H/2),rows=TEX_H/2;
        if(frame%3==0)sim_step();
        if(band==0){memcpy(fine_driver_snapshot,macro_driver,1024);memcpy(fine_light_snapshot,macro_light,1024);}
        life_fine_step_band(micro_phase[micro_current],micro_phase[micro_current^1],fine_energy,fine_driver_snapshot,first,rows,fine_generation);
        write_fine_texture_band(micro_phase[micro_current^1],first,rows);
        if(band==0)update_palette();
        life_fine_paint_band(framebuffer,256,texture,TEX_W,palette,version_cells,first,rows);
        if(band==1){micro_current^=1;fine_generation++;}
#else
        if(frame%3==0)sim_step();if(frame%2==0)micro_step();
        if(frame%2==0||frame%3==0)write_texture();
        update_palette();cpu_draw_life(&fb);
#endif
        pair_sample(&fb);
    }
    return 0;
}
