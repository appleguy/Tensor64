
#line 1 "host.inc"
static const uint8_t zero[PAGE];

static int stream_carrier(void)
{
    unsigned offset = STREAM_ASSET;
    for (unsigned which = 0; which < 2; ++which) {
        const char arm = which ? 't' : 'b';
        for (unsigned b = 0; b < stream_bands(arm); ++b) {
            const unsigned src = stream_source(arm,b);
            const unsigned bytes = stream_shape(arm).rows*ROW_BYTES;
            if (!stream_legal(arm,b,bytes) || !stream_pack(arm,b) || src < offset)
                return 1;
            while (offset < src) {
                const unsigned n = src-offset > PAGE ? PAGE : src-offset;
                if (fwrite(zero,1,n,stdout) != n)
                    return 1;
                offset += n;
            }
            for (unsigned i = 0; i < bytes; ++i)
                if (fputc(packet_byte(i),stdout) == EOF)
                    return 1;
            offset += bytes;
        }
    }
    return fflush(stdout) == EOF;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return stream_carrier();
    if (donor_main(argc,argv))
        return 1;
    unsigned checked = 0, combined = 0;
    for (unsigned id = 0; stream_arms[id]; ++id) {
        if (id < 8 && implementations[id] == implementations[id^1])
            return 1;
        if (id >= 8 && implementations[id] != 'd')
            return 1;
    }
    for (unsigned which = 0; which < 2; ++which) {
        const char arm = which ? 't' : 'b';
        const shape p = stream_shape(arm);
        for (unsigned b = 0; b < stream_bands(arm); ++b) {
            const unsigned n = p.rows*ROW_BYTES;
            if (!stream_legal(arm,b,n) || stream_legal(arm,b,n+16) || !stream_pack(arm,b))
                return 1;
            if (!which && stream_source(arm,b) != 0x1a0000+b*65520+(b/2)*32)
                return 1;
            if (stream_target(arm,b) != ((which || b%2) ? 0x620040 : 0x600040))
                return 1;
            if (!which && b == 0) {
                native_oracle(p);
                float saved[MAX_ROWS];
                memcpy(saved,expected,sizeof saved);
                reference(p);
                if (memcmp(saved,expected,sizeof saved))
                    return 1;
            }
            native_oracle(p);
            poison();
            for (unsigned i = 0; i < tile_count(p); ++i) {
                model_tile(p,i);
                reduce(p,i);
                if (packet_byte(i*sizeof(tile6)+Q6_DMA) != (packed.q6[i].halves[Q6_DMA/2] >> 8))
                    return 1;
            }
            const checks c = verify(p);
            if (c.guards || c.logits || c.raw)
                return 1;
            ++checked;
            combined += n;
        }
    }
    printf("V6HS,HOST,packets=%u,bytes=%u,ok=1\n",checked,combined);
    return checked != 17 || combined != 1093680;
}
