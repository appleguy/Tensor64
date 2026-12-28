    /* A separate enumeration proves each native block appears once and
       its FP16 bytes and signed codes round-trip without modification. */
    for (unsigned k = 0; k < 3; ++k) {
        uint8_t seen[ROWS * GROUPS] = {0};
        const char impl = implementations[k];
        prepare_layout(impl);
        for (unsigned r = 0; r < ROWS; ++r)
            for (unsigned g = 0; g < GROUPS; ++g) {
                const unsigned dst = block_offset(impl, r, g);
                const unsigned src = (r * GROUPS + g) * BLOCK;
                if (dst % BLOCK || dst >= PAYLOAD || seen[dst / BLOCK]++)
                    return 6;
                for (unsigned byte = 0; byte < BLOCK; ++byte)
                    if (current.vox[dst+byte] != payload_byte(src+byte,false))
                        return 7;
            }
        current.vox[block_offset(impl, ROWS-1, GROUPS-1)] ^= 1;
        if (verify_pair(impl).inputs != 1)
            return 8;
    }
    puts("V6VB,HOST,methods=3,logits=192,blocks=4608,negative=3,ok=1");
