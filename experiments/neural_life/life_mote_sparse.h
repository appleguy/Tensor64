/* Exact touched-density and active-afterglow algorithms, CPU-only.
 * No heap or SDK dependency, all arrays preallocated by caller.
 */
#ifndef T64_LIFE_MOTE_SPARSE_H
#define T64_LIFE_MOTE_SPARSE_H
#include <stdint.h>
#include <stddef.h>

static inline void life_mote_sparse_clear(
        uint8_t *density,const uint32_t *touched,unsigned count){
    for(unsigned i=0;i<count;i++)density[touched[i]]=0;
}

/* Called before incrementing density, only if density[idx] < saturation.
 * At most N source particles can newly mark N distinct destinations.
 */
static inline void life_mote_sparse_record(
        const uint8_t *density,uint32_t idx,
        uint32_t *touched,unsigned *touched_n,
        uint8_t *active_flag,uint32_t *active_indices,unsigned *active_n){
    if(density[idx])return;
    touched[(*touched_n)++]=idx;
    if(active_flag && !active_flag[idx]){
        active_flag[idx]=1;
        active_indices[(*active_n)++]=idx;
    }
}
static inline uint8_t life_mote_decay_231_45(uint8_t trail,uint8_t density){
    unsigned next=((unsigned)trail*231u+(unsigned)density*45u)/256u;
    return (uint8_t)(next>255u?255u:next);
}
static inline unsigned life_mote_sparse_decay(
        uint8_t *trail,const uint8_t *density,
        uint32_t *active_indices,uint8_t *active_flag,unsigned count){
    unsigned kept=0;
    for(unsigned j=0;j<count;j++){
        uint32_t i=active_indices[j];
        trail[i]=life_mote_decay_231_45(trail[i],density[i]);
        if(trail[i] || density[i]){
            active_indices[kept++]=i;
        }else{
            active_flag[i]=0;
        }
    }
    return kept;
}
#endif
