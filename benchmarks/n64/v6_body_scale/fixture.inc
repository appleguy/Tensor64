enum { BODY_BYTES = 28416, BODY_CASES = 24 };

static bool classify_band(shape p, unsigned fixture, unsigned *count_out)
{
    static const unsigned counts[] = {2,8,0};
    static const uint32_t masks[] = {0x010100,0x030101,0};
    unsigned count = 0;
    uint32_t mask = 0;
    for (unsigned i = 0; i < tile_count(p); ++i) {
        const uint16_t *meta = packed.q4[i].halves+Q4_DMA/2;
        for (unsigned l = 0; l < 16; ++l) {
            const uint16_t bits = meta[l];
            if (bits < 1024) {
                if (!bits || l >= 8)
                    return false;
                mask |= UINT32_C(1) << i;
                ++count;
            } else if (bits >= 0x7c00) {
                return false;
            }
        }
    }
    *count_out = count;
    exact_tiles = mask;
    return count == counts[fixture] && mask == masks[fixture];
}

static void build_next_band(shape p)
{
    fixture_class = 2;
    fixture_salt = salt_case(0,true);
    make_fixture(p);
    repack(p);
}

static bool build_current_band(shape p, unsigned k, unsigned *count_out)
{
    fixture_class = k;
    fixture_salt = salt_case(k,false);
    make_fixture(p);
    repack(p);
    return classify_band(p,k,count_out);
}
