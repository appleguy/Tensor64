"""Exercise TBRG's generated controller through the TBRF register mock."""
import build
import resident_model
from resident_follow_build import backend, configure, check_lookup, edit
from resident_frequency_build import by_count


def mock():
    data=backend(by_count(resident_model.model(True)))
    data=edit(data,"ring[32]","ring[64]")
    data=edit(data,"if (!stalled) head=tail;",
              "if (!stalled && head<tail && (++concurrent%4)==1) ++head;")
    data=edit(data,"case V8L_GATE+V8L_PAGE:", "case FC_GATE-4: case FC_GATE+2*FC_BYTES:")
    data=edit(data,"a<V8L_RING+128","a<V8L_RING+256")
    i=data.index("        assert(list_on && head==tail")
    j=data.index("        tail=v;",i)
    data=data[:i]+"""        assert(list_on && head==tail && v==tail+4 && v<=16);
        for (unsigned d=tail;d<v;d++) {
            unsigned e=rx_batch[rx_next/28],role=(d/2)%2;
            assert(ring[4*d]==((d&1)?0x375:0x1375));
            assert(ring[4*d+1]==(role?0x2010800:0x2000800)+(d%2)*28672);
            assert(ring[4*d+2]==28672);
            assert(ring[4*d+3]==rx_map[rx_layer].lba[role]+(e*8+d/4*2+d%2)*56);
            ++posted;
        }
"""+data[j:]
    data=data.replace("p==decoder && n==V8L_VALID","p==landing && n==28672")
    i=data.index("        unsigned i=consumed++;")
    j=data.index("        clean=false;",i)
    data=data[:i]+"""        unsigned j=rx_next%28;
        unsigned d=(j/4)*4 + (j%2)*2 + (j%4)/2;
        assert(head>d && tail==(j/4+1)*4);
        assert(src==ring[4*d+1]+0x10000000 && n==28672 && p==landing);
        assert(lock && clean && !cart_irq && !pi_irq && tuple==V8C_PWD0 && mode==0x5b06);
        ++consumed;
"""+data[j:]
    return edit(data,"    test_experts();","""    test_experts();
    for (unsigned i=1;i<=4;i++) {
        struct fc_totals *m=fc_stat+i;
        assert(m->lists==(i==1?29:18) && m->closed==m->lists);
        assert(m->hints==8*m->lists && m->posted==m->joined && m->posted==16*m->lists);
        assert(m->pending && m->quiet && m->pending+m->quiet==m->posted);
    }
    puts("PASS 83 lists, 1328 exact 56-sector descriptors, pending and quiet PI, shutdown");
    reset_mock(NORMAL);
    assert(!v8_image_c_begin(&ctx));
    rh.phase=2; owner=5; rx_next=0; rx_limit=28; rx_layer=11; rx_batch[0]=23;
    stalled=true;
    int code=setjmp(retained);
    if (!code) {
        (void)v8_image_c_read_sectors(&ctx,rx_map[11].lba[0]+23*448,56,landing);
        assert(false);
    }
    assert(code==184 && list_on && fc.active && lock && !consumed);
    list_on=false;
    code=setjmp(retained);
    if (!code) { fc_observe(&ctx,1,false); assert(false); }
    assert(code==184 && fc.active && !ctx.quiesced);
    code=setjmp(retained);
    if (!code) { (void)v8_image_c_finish(&ctx); assert(false); }
    assert(code==194 && lock && !ctx.quiesced);
    puts("PASS stalled list, lost enable and premature finish retain custody");""")


if __name__=="__main__":
    configure("all")
    check_lookup()
    base="/Volumes/NVM/T64-build"
    image="tbrg-register-model-20261228"
    build.remote("env","TMPDIR="+base,"clang","-std=c11","-fsanitize=address,undefined",
                 "-DV8C_ENABLE_PACKED","-DWITH_QKVO","-DALL_FREQUENCIES",
                 "-x","c","-","-o",image,directory=base,data=mock())
    try:
        build.remote("./"+image,directory=base)
    finally:
        build.remote("rm","--",image,directory=base)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
