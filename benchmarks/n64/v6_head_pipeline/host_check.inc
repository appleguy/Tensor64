/* Check the complete alternating-bank ownership sequence used by strip.S.
 * The two in-flight operations must touch the inactive weight/result banks. */
static int strip_model(void)
{
    for (unsigned slab = 0; slab < 3; ++slab) {
        int weights[2] = {0,-1}, output[2] = {-1,-1};
        bool joined[13] = {false};
        for (unsigned tile = 0; tile < 13; ++tile) {
            const unsigned bank = tile&1, alternate = bank^1;
            if (weights[bank] != (int)tile)
                return 1;
            if (tile+1 < 13)
                weights[alternate] = tile+1;
            if (tile) {
                if (output[alternate] != (int)tile-1)
                    return 1;
                joined[tile-1] = true;
            }
            if (tile == 4 || tile == 9)
                for (unsigned released = 0; released < tile; ++released)
                    if (!joined[released])
                        return 1;
            output[bank] = tile;
        }
        if (output[0] != 12)
            return 1;
        joined[12] = true;
        for (unsigned i = 0; i < 13; ++i)
            if (!joined[i] || (slab*13+i)*sizeof(slot)+16+32 > sizeof returned ||
                (slab*13+i)*sizeof(tile6)+Q6_DMA > sizeof packed)
                return 1;
    }
    puts("V6HP,HOST_STRIPS,tiles=39,returns=39,ok=1");
    return 0;
}
