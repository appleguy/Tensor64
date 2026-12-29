static void begin_mock(unsigned scenario)
{
    reset_mock(scenario);
    memset(&rh,0,sizeof rh);
#ifdef WITH_QKVO
    memset(&rq,0,sizeof rq);
#endif
    owner=9;
    rh.phase=1;
    expected=RH_CART;
    length=128;
    assert(!v8_image_c_begin(&ctx));
}
static void check_read(unsigned lba,unsigned sectors)
{
    length=sectors;
    assert(!v8_image_c_read_sectors(&ctx,lba,sectors,landing));
    expected+=sectors*512;
}
int main(void)
{
    begin_mock(NORMAL);
    unsigned calls=308;
#ifdef WITH_QKVO
    calls+=384;
#endif
    for (unsigned pass=1;pass<=4;pass++) {
        rh.phase=pass;
#ifdef WITH_QKVO
        owner=3;
        expected=RQ_CART;
        rq.visited=0;
        for (unsigned j=0;j<384;j++)
            check_read(rq_lba[j],j%32>=16 && j%32<20 ? 102 : 56);
        assert(expected==RQ_END && rq.filled==384 && rq.visited==384);
#endif
        owner=9;
        expected=RH_CART;
        rh.visited=0;
        for (unsigned j=0;j<308;j++) check_read(RH_LBA+j*128,j==307 ? 89 : 128);
        assert(expected==RH_END && rh.filled==308 && rh.visited==308);
        assert(posted==calls && consumed==calls*pass && ctx.stages==calls);
    }
    assert(!v8_image_c_finish(&ctx) && ctx.quiesced && !lock);
    begin_mock(BAD_SD);
    assert(v8_image_c_read_sectors(&ctx,RH_LBA,128,landing));
    assert(!rh.filled && !consumed && v8_image_c_finish(&ctx));
    for (unsigned i=0;i<3;i++) {
        begin_mock(NORMAL);
        if (i==0) rh.phase=2;
        assert(v8_image_c_read_sectors(&ctx,RH_LBA+(i==1),128-(i==2),landing));
        assert(!posted && !consumed && !rh.filled && v8_image_c_finish(&ctx));
    }
    begin_mock(NORMAL);
    ++rh.hi;
    assert(v8_image_c_finish(&ctx) && ctx.failure==9);
#ifdef WITH_QKVO
    begin_mock(NORMAL);
    owner=3;
    assert(v8_image_c_read_sectors(&ctx,rq_lba[1],56,landing));
    assert(!posted && !consumed && !rq.filled && v8_image_c_finish(&ctx));
    begin_mock(NORMAL);
    ++rq.lo;
    assert(v8_image_c_finish(&ctx) && ctx.failure==9);
#endif
    printf("PASS %u fills, %u hits, exact PI sources, cold/failed/order/size/guard faults\n",calls,3*calls);
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
