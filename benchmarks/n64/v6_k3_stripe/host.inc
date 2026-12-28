static int make_carrier(void)
{
    static uint8_t carrier[0xe0000+VHIGH-CARRIER];
    for (enum part i = K2; i < PARTS; ++i) {
        uint8_t *dst = carrier + (packets[i].src-CARRIER);
        if (i <= K3)
            k_fixture(shapes[0],i == K3);
        for (unsigned j = 0; j < packets[i].bytes; ++j)
            dst[j] = i <= K3 ? expected_k_byte(j) :
                projected_v_byte(j+(i == V1H ? VLOW : 0),i != V0);
    }
    return fwrite(carrier,1,sizeof carrier,stdout) != sizeof carrier;
}

int main(int argc, char **argv)
{
    const shape p = shapes[0];
    unsigned bad = !valid_packets();
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return bad || make_carrier();
    for (unsigned id = 0; id < 2; ++id) {
        unsigned exceptions_seen;
        k_fixture(p,id != 0);
        bad += !classify_band(p,2,&exceptions_seen);
        prepare(p);
        reference(p);
        poison();
        selective_scale = true;
        for (unsigned i = 0; i < tile_count(p); ++i) {
            model_tile(p,i);
            reduce(p,i);
        }
        const checks c = verify(p);
        bad += c.raw+c.logits+c.guards;
        set_value_fixture();
        uint8_t band[PAYLOAD];
        for (unsigned r = 0; r < ROWS; ++r)
            for (unsigned g = 0; g < GROUPS; ++g)
                for (unsigned j = 0; j < BLOCK; ++j) {
                    const unsigned off = block_offset('b',r,g)+j;
                    band[off] = projected_v_byte(off,id != 0);
                    bad += band[off] != payload_byte(r*STRIDE+g*BLOCK+j,id != 0);
                }
        project_stripe(band,vmap.out);
        project_stripe(band+PAYLOAD/2,vmap.out+STRIPE);
        bad += v_oracle(vmap.out,id != 0);
    }
    printf("V6KV,HOST,k_bands=2,v_bands=2,raw=768,kout=128,vout=128,bad=%u,ok=%u\n",bad,!bad);
    return bad != 0;
}
