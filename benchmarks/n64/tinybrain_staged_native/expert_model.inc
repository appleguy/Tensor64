/* Synthetic four-way selections cover warm hits and misses in every slot.
 * Reverse batch order, and give the non-final expert higher fanout. */
static void test_experts(void)
{
    reset_mock(NORMAL);
    memset(&rh,0,sizeof rh);
    memset(&rq,0,sizeof rq);
    assert(!v8_image_c_begin(&ctx));
    unsigned count=0,slots=0;
    for (unsigned pass=1;pass<=4;pass++) {
        rh.phase=pass;
        rx_layers=0;
        slots=0;
        for (unsigned l=0;l<12;l++) {
            bool half=rx_map[l].down==53;
            unsigned quota=2+half;
            struct v8x_consumer c[5][3]={0};
            struct v8x_batch b[5]={0};
            unsigned groups=pass==1 && l!=11 ? 5 : 4;
            for (unsigned i=0;i<groups;i++) {
                unsigned e=groups-1-i;
                c[i][0].tile=groups==5 && e!=4 ? 3 : 0;
                c[i][1].tile=1; c[i][2].tile=2;
                b[i].expert=e;
                b[i].consumers=c[i];
                b[i].count=groups==5 && e==4 ? 3 : 1;
                b[i].down_id=1;
            }
            struct v8x_plan p={b,1,2,l,groups==5 ? 4 : 1,groups};
            assert(rx_plan(&p));
            assert(rx_chosen[l]==(1u<<quota)-1);
            for (unsigned i=0;i<groups;i++) {
                unsigned e=b[i].expert;
                bool selected=e<quota;
                expected=selected ? rx_base[slots+e] : V8C_CART;
                for (unsigned j=0;j<28;j++) {
                    unsigned role=j<16 ? j%2 : 2;
                    unsigned index=j<16 ? e*8+j/2 : e*12+j-16;
                    owner=j<16 ? 5 : 7;
                    length=j<16 ? 56 : half ? 53 : 37;
                    unsigned lba=rx_map[l].lba[role]+index*length;
                    assert(!v8_image_c_read_sectors(&ctx,lba,length,landing));
                    if (selected) expected+=512*length;
                    count++;
                }
            }
            slots+=quota;
        }
        assert(rx_next==rx_limit && slots==30 && rx_ready==(1u<<30)-1);
        assert(rx_count[pass].hits==(pass==1 ? 0 : 840));
        assert(rx_count[pass].fills==(pass==1 ? 840 : 0));
    }
    assert(posted==count-2520 && consumed==count && ctx.stages==posted);
    assert(!v8_image_c_finish(&ctx) && ctx.quiesced && !lock);
    reset_mock(NORMAL);
    assert(!v8_image_c_begin(&ctx));
    ++rx_guard[29][1];
    assert(v8_image_c_finish(&ctx) && ctx.failure==9);
    puts("PASS 30 expert slots, final membership over frequency, tie ordering, 840 fills, 2520 hits, bypass, guard");
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
