    const char methods[] = "tbms";
    for (unsigned k = 0; k < sizeof methods - 1; ++k) {
        const char impl = methods[k];
        const unsigned stripe = weight_layout(impl) == 'b' ? STRIPE : 1;
        prepare_layout(weight_layout(impl));
        memset(&output, 0xa5, sizeof output);
        reset_pair();
        project_for(impl)();
        checks c = verify_pair(impl);
        if (c.logits || c.guards || c.inputs)
            return 5;

        unsigned records = 0;
        for (unsigned base = 0; base < ROWS; base += stripe) {
            for (unsigned g = 0; g < GROUPS; ++g) {
                for (unsigned r = base; r < base + stripe; ++r) {
                    const unsigned native = (r * GROUPS + g) * BLOCK;
                    for (unsigned j = 0; j < BLOCK; ++j)
                        if (current.vox[records * BLOCK + j] != payload_byte(native + j, false))
                            return 6;
                    ++records;
                }
            }
        }
        if (records * BLOCK != PAYLOAD)
            return 7;
        current.vox[PAYLOAD - 1] ^= 1;
        output2.before[0] ^= 1;
        ((uint8_t *)output2.vox)[0] ^= 1;
        c = verify_pair(impl);
        if (c.inputs != 1 || c.guards != 1 || c.logits != 1)
            return 8;
    }
    puts("V6VT,HOST,methods=4,logits=384,blocks=6144,negative=4,ok=1");
