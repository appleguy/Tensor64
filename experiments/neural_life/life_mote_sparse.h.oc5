/* Exact touched-density and active-afterglow algorithms, CPU-only.
 * No heap or SDK dependency, all arrays preallocated by caller.
 */
#ifndef T64_LIFE_MOTE_SPARSE_H
#define T64_LIFE_MOTE_SPARSE_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>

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
/* Packed row-bucket motes: each row-bucket entry stores its 16-bit
 * trail/density word inline in the high half and x in the low 16 bits.
 * This removes all dense mote_td accesses from particle accumulation,
 * decay and texture overlay. A small L1-resident open-addressing pending
 * table accumulates this step's particle density per target cell; the
 * merge pass combines it with each sorted row bucket in one sequential
 * pass and clears hash slots as they are consumed. Semantics are exact
 * with the dense interleaved trail/density path above. */
static inline uint32_t life_mote_packed_entry(uint16_t word,unsigned x){
    return ((uint32_t)word<<16)|(x&65535u);
}
static inline uint16_t life_mote_packed_word(uint32_t entry){
    return (uint16_t)(entry>>16);
}
static inline unsigned life_mote_packed_x(uint32_t entry){
    return (unsigned)(entry&65535u);
}
/* Add one particle increment (+28 density, saturation at 8 increments)
 * to cell idx. hash has slot_count power-of-two entries (caller keeps
 * unused slots zero); inserted tracks hash slots first populated this
 * step so the merge pass can consume and clear them and never scans the
 * table. Each hash entry is (count<<17)|(idx+1); count starts at 1 and
 * caps at max_count (8 => 224 density). */
static inline void life_mote_packed_add(
        uint32_t *hash,unsigned slot_mask,
        uint32_t *inserted,unsigned *inserted_n,
        uint32_t idx,unsigned max_count){
    uint32_t key=idx+1u;
    unsigned slot=(unsigned)((idx*2654435761u)>>22)&slot_mask;
    for(;;){
        uint32_t e=hash[slot];
        if(!e){
            hash[slot]=(1u<<17)|key;
            inserted[(*inserted_n)++]=slot;
            return;
        }
        if((e&0x1ffffu)==key){
            if((e>>17)<max_count)hash[slot]=e+(1u<<17);
            return;
        }
        slot=(slot+1u)&slot_mask;
    }
}
/* Merge all unique pending cells from hash/inserted with row buckets and
 * decay every cell once. Row buckets are written back sorted by x with
 * packed entries (word<<16)|x, dropping zero words. row_width must be a
 * power of two <= 512, rows <= 255, TEX cell indices < 2^17. If dense is
 * non-NULL it mirrors the exact dense trail/density words for validation
 * oracles. Returns the number of live entries. */
static inline unsigned life_mote_packed_merge(
        uint16_t *dense,
        uint32_t *row_entries,uint16_t *row_counts,
        uint32_t *hash,
        const uint32_t *inserted,unsigned inserted_n,
        uint16_t *row_start,uint16_t *row_cur,
        uint16_t *pending,uint32_t *rowbuf,
        unsigned rows,unsigned row_width){
    memset(row_start,0,(size_t)(rows+1u)*sizeof(uint16_t));
    for(unsigned i=0;i<inserted_n;i++){
        uint32_t e=hash[inserted[i]];
        uint32_t idx=(e&0x1ffffu)-1u;
        row_start[idx/row_width]++;
    }
    unsigned acc=0;
    for(unsigned y=0;y<rows;y++){
        unsigned c=row_start[y];
        row_start[y]=(uint16_t)acc;
        row_cur[y]=(uint16_t)acc;
        acc+=c;
    }
    row_start[rows]=(uint16_t)acc;
    for(unsigned i=0;i<inserted_n;i++){
        unsigned slot=inserted[i];
        uint32_t e=hash[slot];
        hash[slot]=0;
        uint32_t idx=(e&0x1ffffu)-1u;
        unsigned y=(unsigned)(idx/row_width);
        unsigned x=(unsigned)(idx-y*row_width);
        unsigned count=(unsigned)(e>>17);
        pending[row_cur[y]++]=(uint16_t)((count<<9)|x);
    }
    unsigned kept_total=0;
    for(unsigned y=0;y<rows;y++){
        unsigned p0=row_start[y],p1=row_start[y+1];
        for(unsigned i=p0+1u;i<p1;i++){
            uint16_t v=pending[i];
            unsigned vx=(unsigned)(v&0x1ffu);
            unsigned j=i;
            while(j>p0&&((unsigned)(pending[j-1u]&0x1ffu))>vx){
                pending[j]=pending[j-1u];
                j--;
            }
            pending[j]=v;
        }
        size_t row_base=(size_t)y*row_width;
        uint32_t *base_entries=row_entries+row_base;
        unsigned old_n=row_counts[y];
        for(unsigned i=0;i<old_n;i++){
            uint32_t e=base_entries[i];
            rowbuf[i]=e;
            if(dense)dense[row_base+life_mote_packed_x(e)]=0;
        }
        unsigned io=0,ip=p0,out=0;
        while(io<old_n||ip<p1){
            unsigned oldx=io<old_n?
                life_mote_packed_x(rowbuf[io]):0xffffu;
            unsigned pendx=ip<p1?
                (unsigned)(pending[ip]&0x1ffu):0xffffu;
            unsigned x,word;
            if(pendx<oldx){
                x=pendx;
                unsigned d=(unsigned)(pending[ip]>>9)*28u;
                unsigned newt=(d*45u)>>8;
                word=(newt<<8)|d;
                ip++;
            }else if(oldx<pendx){
                x=oldx;
                unsigned t=(unsigned)(life_mote_packed_word(rowbuf[io])>>8);
                unsigned newt=(t*231u)>>8;
                io++;
                if(!newt)continue;
                word=newt<<8;
            }else{
                x=oldx;
                unsigned t=(unsigned)(life_mote_packed_word(rowbuf[io])>>8);
                unsigned d=(unsigned)(pending[ip]>>9)*28u;
                unsigned newt=(t*231u+d*45u)>>8;
                if(newt>255u)newt=255u;
                word=(newt<<8)|d;
                io++;
                ip++;
            }
            base_entries[out++]=(uint32_t)word<<16|x;
            if(dense)dense[row_base+x]=(uint16_t)word;
        }
        row_counts[y]=(uint16_t)out;
        kept_total+=out;
    }
    return kept_total;
}
#endif
