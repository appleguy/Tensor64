static void model_rsp(void)
{
    for (unsigned s = 0; s < STRIPS; ++s)
        for (unsigned t = 0; t < TILES; ++t) {
            for (unsigned g = 0; g < GROUPS; ++g)
                for (unsigned r = 0; r < LANES; ++r) {
                    int32_t dot = 0;
                    for (unsigned c = 0; c < GROUP; ++c) {
                        uint8_t u = packed.tile[s][t].weight[g][c][r];
                        dot += ((int)u-(u >= 128 ? 256 : 0))*activation[s][g][c];
                    }
                    /* Model ACC bits 47..16 of the signed value dot*2^24. */
                    const uint32_t bits = (uint32_t)dot*256u;
                    raw.tile[s][t].groups[g].hi[r] = (int16_t)(bits>>16);
                    raw.tile[s][t].groups[g].mid[r] = (uint16_t)bits;
                }
            reduce_strip(s,t);
        }
}

int main(int argc, char **argv)
{
    prepare_next();
    if (pack_errors(current.vox,next_packet))
        return 1;
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return fwrite(next_packet,1,sizeof next_packet,stdout) != sizeof next_packet;
    for (fixture = 0; fixture < 2; ++fixture) {
        prepare_fixture();
        prepare_activation();
        reference();
        if (fixture) {
            if (bits_of(input.vox[0]) || bits_of(input.vox[1]) != 0x80000000u ||
                bits_of(scales[0]) || oracle_dots[1][0] != 520192 || oracle_dots[1][1] != -516128 ||
                oracle_dots[2][0] != -520192)
                return 2;
            for (unsigned i = 0; i < GROUP; ++i)
                if (codes[i] != 0)
                    return 3;
        }
        memset(&raw,0xa5,sizeof raw);
        memset(&output,0xa5,sizeof output);
        memset(output.vox,0,sizeof output.vox);
        model_rsp();
        checks c = verify();
        if (c.dots || c.logits || c.guards || c.inputs)
            return 4;
        raw.tile[0][0].groups[0].mid[0] ^= 1;
        packed.before[0] ^= 1;
        c = verify();
        if (c.dots != 1 || c.guards != 1 || c.logits || c.inputs)
            return 5;
    }
    printf("V6R,HOST,fixtures=2,dots=%u,logits=%u,guards=2,ok=1\n",2*ROWS*COLS/GROUP,2*ROWS);
    return 0;
}
