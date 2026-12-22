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

/* Interleaved 16-bit cell layout: high byte trail, low byte density.
 * One cache line and one halfword access serve both fields. */
static inline void life_mote_sparse_clear_td(
        uint16_t *td,const uint32_t *touched,unsigned count){
    for(unsigned i=0;i<count;i++)td[touched[i]]&=0xff00u;
}
static inline void life_mote_sparse_record_td(
        const uint16_t *td,uint32_t idx,
        uint32_t *touched,unsigned *touched_n,
        uint8_t *active_flag,uint32_t *active_indices,unsigned *active_n){
    if(td[idx]&255u)return;
    touched[(*touched_n)++]=idx;
    if(active_flag && !active_flag[idx]){
        active_flag[idx]=1;
        active_indices[(*active_n)++]=idx;
    }
}
static inline uint16_t life_mote_decay_word(uint16_t word){
    unsigned trail=word>>8,density=word&255u;
    unsigned next=(trail*231u+density*45u)>>8;
    if(next>255u)next=255u;
    return (uint16_t)((next<<8)|density);
}
static inline unsigned life_mote_sparse_decay_td(
        uint16_t *td,
        uint32_t *active_indices,uint8_t *active_flag,unsigned count){
    unsigned kept=0;
    for(unsigned j=0;j<count;j++){
        uint32_t i=active_indices[j];
        uint16_t w=life_mote_decay_word(td[i]);
        td[i]=w;
        if(w){
            active_indices[kept++]=i;
        }else{
            active_flag[i]=0;
        }
    }
    return kept;
}
/* Fixed-width per-row buckets, maintained incrementally in place of the
 * global active list: activation appends to its row slice; decay compacts
 * each row slice in place. No per-step full-list bucket rebuild. */
static inline void life_mote_sparse_record_td_rows(
        const uint16_t *td,uint32_t idx,
        uint32_t *touched,unsigned *touched_n,
        uint8_t *active_flag,
        uint32_t *row_indices,uint16_t *row_counts,
        unsigned row_width){
    if(td[idx]&255u)return;
    touched[(*touched_n)++]=idx;
    if(!active_flag[idx]){
        active_flag[idx]=1;
        unsigned y=idx/row_width;
        row_indices[y*row_width+row_counts[y]++]=idx;
    }
}
static inline unsigned life_mote_sparse_decay_td_rows(
        uint16_t *td,uint32_t *row_indices,uint16_t *row_counts,
        uint8_t *active_flag,unsigned rows,unsigned row_width){
    unsigned total=0;
    for(unsigned y=0;y<rows;y++){
        unsigned base=y*row_width;
        unsigned n=row_counts[y],kept=0;
        for(unsigned j=0;j<n;j++){
            uint32_t i=row_indices[base+j];
            uint16_t w=life_mote_decay_word(td[i]);
            td[i]=w;
            if(w){
                row_indices[base+kept++]=i;
            }else{
                active_flag[i]=0;
            }
        }
        row_counts[y]=(uint16_t)kept;
        total+=kept;
    }
    return total;
}
/* Flag-free variants: td[idx]!=0 is exactly the active-list membership
 * invariant (a cell is listed iff its word is nonzero). Called from the
 * particle path only when density==0, so !td[idx] selects the trail==0
 * cell that must join the row bucket, while a nonzero word already listed
 * is skipped. Decay compacts without any extra flag write. */
static inline void life_mote_sparse_record_td_rows_nf(
        const uint16_t *td,uint32_t idx,
        uint32_t *touched,unsigned *touched_n,
        uint32_t *row_indices,uint16_t *row_counts,
        unsigned row_width){
    if(td[idx]&255u)return;
    touched[(*touched_n)++]=idx;
    if(!td[idx]){
        unsigned y=idx/row_width;
        row_indices[y*row_width+row_counts[y]++]=idx;
    }
}
static inline unsigned life_mote_sparse_decay_td_rows_nf(
        uint16_t *td,uint32_t *row_indices,uint16_t *row_counts,
        unsigned rows,unsigned row_width){
    unsigned total=0;
    for(unsigned y=0;y<rows;y++){
        unsigned base=y*row_width;
        unsigned n=row_counts[y],kept=0;
        for(unsigned j=0;j<n;j++){
            uint32_t i=row_indices[base+j];
            uint16_t w=life_mote_decay_word(td[i]);
            td[i]=w;
            if(w)row_indices[base+kept++]=i;
        }
        row_counts[y]=(uint16_t)kept;
        total+=kept;
    }
    return total;
}
#endif
