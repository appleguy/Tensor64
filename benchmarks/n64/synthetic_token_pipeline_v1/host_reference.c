#include <stdio.h>
#include <inttypes.h>
#include "cpu_contract.h"
#include <stp_plan.h>
#include <oracle_generated.h>
static stp_cpu s;
int main(void){
    for(unsigned f=0;f<2;f++)for(unsigned rep=0;rep<STP_REPS;rep++){
        stp_init(&s,rep);uint32_t routes=2166136261u;
        for(unsigned layer=0;layer<stp_layers[f];layer++){
            unsigned route=f?stp_route(&s,layer):0;routes=stp_mix(routes,route);
            unsigned n=stp_share(stp_rsp_tiles[f],stp_layers[f],layer);uint32_t h=2166136261u;
            for(unsigned b=0;b<n;b++){unsigned bank=(b+layer*3+route*5)&15u;h=stp_mix(h,qi_golden[0][bank][0]);}
            stp_post(&s,layer,h);
        }
        printf("%u %u %08" PRIx32 " %08" PRIx32 "\n",f,rep,stp_result(&s),routes);
    }
    return 0;
}
