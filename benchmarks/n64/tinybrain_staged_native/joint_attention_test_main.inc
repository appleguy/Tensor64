int main(void)
{
    reset_attention(1);
    for (unsigned phase=1;phase<=4;phase++) {
        rh.phase=phase;
        phase_index=phase;
        rq.visited=band_use=pi_ordinal=0;
        for (unsigned l=0;l<12;l++) layer(l);
        assert(rq.filled==384 && rq.visited==384 && band_use==384);
        assert(controller.stages==384 && controller.calls==phase*384 &&
               controller.calls==controller.restored);
        assert(!v8c_hp_pending());
    }
    jva_report(4);
    assert(!v8_image_c_finish(&controller) && controller.quiesced && !lock);
    puts("COMPLETE");

    reset_attention(2);
    assert(rq.filled==384);
    fault=PI_ERROR;
    int status=setjmp(retained);
    if (!status) {
        assert(jva_open(0,0,12));
        (void)jva_read(0);
        assert(false);
    }
    assert(status==226 && v8c_hp_pending() && v8c_hp.ram==decoder &&
           !rq.visited && jv.kind==JV_ATTN && lock && !controller.quiesced);
    puts("PI fault retained ticket and unpublished packet");

    reset_attention(2);
    fail_fold=true;
    status=setjmp(retained);
    if (!status) { layer(0); assert(false); }
    assert(status==232 && jv.kind==JV_ATTN && jv.pull && jv.payload==decoder &&
           rq.visited==1 && v8c_hp_pending()==expects_successor(0,0) && lock && !controller.quiesced);
    assert(!MR_SP_JOINED);
    puts("fold fault retained consumer and any submitted successor");

    reset_attention(2);
    --rq.filled;
    status=setjmp(retained);
    if (!status) { (void)jva_open(0,0,12); assert(false); }
    assert(status==232 && !v8c_hp_pending() && !controller.calls && lock);
    puts("incomplete prefill refused before PI");

    int tokens[3];
    for (unsigned stop=0;stop<=4;stop++) {
        unsigned steps=0;
        stop_at=stop;
        step_calls=0;
        assert(!decode_three(stop ? 2 : 1,tokens,&steps,boundary));
        assert(steps==(stop<3 ? stop : 3) && step_calls==steps);
        if (stop && stop<=3) assert(tokens[steps-1]==7);
    }
    puts("b18 native STOP and cap passed");
}
