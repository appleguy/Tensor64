/* The original transport and status helpers still own hardware effects. */
static bool jl_v6_grants(void)
{
    uintptr_t base=(uintptr_t)file.scratch;
#ifdef __mips__
    if (base!=JL_SCRATCH_ADDRESS) return false;
#endif
    return !(base&63u) && file.scratch==scratch.payload &&
           file.scratch_bytes==JL_SCRATCH_BYTES && file.max_sectors==JL_SCRATCH_BYTES/JL_SECTOR &&
           file.max_sectors<=V8C_MAX && sizeof(scratch.payload)>=file.scratch_bytes;
}

static void jl_v6_hook(struct jl_session *s, enum jl_action op)
{
    switch (op) {
    case JL_RECOVERY_INSTALL:
        t64_crash_recovery_install();
        break;
    case JL_DISPLAY_INIT:
        t64_status_init(TARGET,BUILD);
        break;
    case JL_READY_AUX:
        debug_init_usblog();
        if (!sc64aux_ready()) {
            debugf(TAG ",NO_CART,issued=0\n");
            for (;;) { sc64aux_poll(); wait_ms(1); }
        }
        jvr_wait_start();
        break;
    case JL_SP_HALT:
        *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
        break;
    case JL_SHOW_WORKLOAD:
        t64_status_update(&(t64_status_data){.phase="Native b18"});
        for (unsigned j=0;j<16;++j) scratch.lo[j]=scratch.hi[j]=0xa5a5a5a5u;
        break;
    case JL_VALIDATE_GRANTS:
        if (!jl_v6_grants()) s->bad=2;
        break;
    case JL_SD_ACQUIRE:
        if (s->bad) break;
        s->sd_attempted=true;
        if (v8_image_c_begin(&controller)) s->bad=1;
        break;
    case JL_READER_BIND:
        if (s->bad) break;
        packed=file;
        packed.file_bytes=PACKED_SIZE;
        packed.extents=&packed_span;
        if (!(s->bound=bind_packets()==0)) s->bad=2;
        break;
    case JL_MODEL_CONFIGURE:
        if (!s->bad && configure_mixed()) s->bad=9;
        break;
    case JL_LIST_START:
        if (!s->bad) {
            jvs_begin();
            if (v8c_roll.owner!=&controller) v8c_retain(&controller,232);
        }
        break;
    case JL_DECODER_INIT:
        if (!s->bad && tb_init(v8_staged_read_at)) s->bad=3;
        break;
    case JL_DECODER_RESET:
        if (!s->bad) tb_reset();
        break;
    case JL_FINAL_USE:
        if ((*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
            v8c_retain(&controller,114);
        if (jc.packet || jv.kind || v8c_hp_pending() || v8c_ahead_pending())
            v8c_retain(&controller,232);
        if (mr_wave.active) v8c_retain(&controller,178);
        break;
    case JL_LIST_DRAIN:
        if (v8c_roll.owner) jvs_finish();
        if (v8c_roll.owner) v8c_retain(&controller,115);
        break;
    case JL_SD_RELEASE:
        if (!s->sd_attempted) break;
        if (v8_image_c_finish(&controller) && !s->bad) s->bad=6;
        if (!controller.quiesced || controller.active || controller.acquired)
            v8c_retain(&controller,115);
        break;
    case JL_READER_UNBIND:
        if (s->bound) {
            if (v8_staged_unbind(controller.quiesced)) v8c_retain(&controller,115);
            s->bound=false;
        }
        break;
    case JL_CHECK_GUARDS:
        for (unsigned j=0;j<16;++j)
            if (scratch.lo[j]!=0xa5a5a5a5u || scratch.hi[j]!=0xa5a5a5a5u) s->bad=8;
        break;
    default:
        v8c_retain(&controller,115);
    }
}

static void jl_execute(struct jl_session *s, const enum jl_action *rows, size_t count,
                       enum jl_action end)
{
    if (!jl_run(s,rows,count,end,jl_v6_hook)) v8c_retain(&controller,115);
}

/* Author · v6-q8-host · Codex GPT-6 · 01a2c2ee-be82-79f0-8a3d-2d08f7258979 · trial-r79.1 */
