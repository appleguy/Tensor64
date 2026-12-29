static void reset_attention(unsigned phase)
{
    reset_mock(NORMAL);
    expect_direct=true;
    rh.phase=phase;
    owner=3;
    rq.visited=band_use=0;
    memset(&jv,0,sizeof jv);
    memset(&v8c_hp,0,sizeof v8c_hp);
    pi_status=0;
    mock_sp=SP_STATUS_HALTED;
    fail_fold=false;
    wrong_landing=false;
    pi_ordinal=0;
    assert(!v8_image_c_begin(&controller));
}

static void layer(unsigned l)
{
    float out[D];
    struct matvec job={.out=out};
    now_layer=l;
    for (now_role=V8_ATTN_Q;now_role<=V8_ATTN_O;now_role++) {
        matrix_first=band_use;
        matrix_packets=now_role==V8_ATTN_K || now_role==V8_ATTN_V ? 4 : 12;
        assert(!project_matrix(l,now_role,0,&job,1,0));
        assert(!jv.kind && !v8c_hp_pending() && !wrong_landing && tuple==V8C_BOOT);
        assert(band_use==matrix_first+matrix_packets);
    }
}

static unsigned stop_at, step_calls;
static int tb_step(int token)
{
    assert(token==2);
    return ++step_calls==stop_at ? 7 : 2;
}
static void boundary(unsigned i) { assert(i==step_calls+2); }
