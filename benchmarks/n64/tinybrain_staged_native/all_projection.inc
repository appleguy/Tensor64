/* Q and K share normalized inputs. Final-layer prefill projects only
 * the last Q/O, but K/V for all positions, matching the native path. */
static int project_matrix(unsigned layer,enum v8_role role,unsigned expert_id,
                          const struct matvec *jobs,unsigned count,unsigned first)
{
    const bool down=role==V8_DOWN;
    const unsigned cols=down ? HIDDEN : D;
    const unsigned rows=role==V8_ATTN_K || role==V8_ATTN_V ? KV : D;
    const bool half=down && down_type(layer)==Q6_K;
    const unsigned format=half ? V8_Q6_HALF : role==V8_ATTN_V ? V8_Q8_V6R : V8_Q4;
    const enum tb_pk_format f=half ? TB_PK_Q6_HALF : role==V8_ATTN_V ? TB_PK_Q8_A12 : TB_PK_Q4;
    const unsigned bytes=tb_pk_band_bytes(f,cols,64);
    if (!count || first>count || count>TILE || !bytes ||
        (first==count && role!=V8_ATTN_Q)) goto fault;
    /* Prepare Q for all inputs once, including K-only positions. */
    if (role!=V8_ATTN_K) {
        for (unsigned i=role==V8_ATTN_Q ? 0 : first;i<count;i++)
            if (!tb_pk_prepare(&projection_input[i],f,jobs[i].in,cols)) goto fault;
    }
    if (first==count) return 0; /* K consumes the prepared inputs next. */
    for (unsigned row=0;row<rows;row+=64) {
        const void *packet=fetch_projection(layer,role,expert_id,row,64,cols,format);
        if (!packet) goto fault;
        for (unsigned i=first;i<count;i++) {
            if (!tb_pk_project(&packed_sp,&projection_input[i],packet,bytes,64,jobs[i].out+row))
                goto fault;
        }
        if (down) {
            if (half) ++measured.q6_down;
            else ++measured.q4_down;
            measured.down_jobs+=count-first;
        } else {
            ++measured.attn;
            measured.attn_jobs+=count-first;
        }
    }
    if (!tb_pk_drain(&packed_sp)) return fail("packed projection drain");
    ++measured.drains;
    return 0;
fault:
    tb_pk_drain(&packed_sp);
    return fail("packed projection");
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
