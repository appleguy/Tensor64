/* Included only by the SOL5 private harness; uses its existing DMA scratch. */
bool sol5_rsp_batch_raw(const e_mat *const *mat,unsigned count,const e_quant *q,int32_t *const *out){
    unsigned bytes=0;
    for(unsigned k=0;k<count;k++){
        if(mat[k]->rows%32||mat[k]->cols%64||mat[k]->cols!=mat[0]->cols)return false;
        bytes+=mat[k]->rows*4;
    }
    if(bytes>DOT_BYTES)return false;
    data_cache_hit_writeback((void*)q->act,mat[0]->cols*2);
    data_cache_hit_writeback((void*)q->sums,mat[0]->cols/64*4);
    unsigned off=0;
    for(unsigned k=0;k<count;k++){
        const e_mat *m=mat[k];
        rspq_write(scaled_overlay,1,phys24(m->codes),phys24(q->act),phys24((uint8_t*)raw+off),m->rows,
            phys24(m->scales),phys24(q->sums),m->cols/64,0);
        off+=m->rows*4;
    }
    rspq_flush();rspq_wait();data_cache_hit_invalidate(raw,bytes);
    off=0;for(unsigned k=0;k<count;k++){unpack_dots((uint16_t*)((uint8_t*)raw+off),mat[k]->rows,out[k]);off+=mat[k]->rows*4;}
    return true;
}
