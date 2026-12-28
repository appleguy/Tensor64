#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "window.h"
#include "carrier.h"

static void check(void)
{
    assert(strlen(formats) == CASES && strlen(seeds) == CASES);
    assert(strlen(arms) == CASES*3-1);
    int16_t act[COLS];
    for (unsigned k = 0; k < COLS; ++k)
        act[k] = code_a(k);
    activation_sums a = summarize(act);
    assert(cart_for(NATIVE, 1) % PAGE == 108640);
    assert(next_cut(cart_for(NATIVE, 1), FULL) == 22432);
    assert(next_cut(cart_for(SIX, 1), HIGH) == 38816);
    assert(landing(SIX, 1) + HIGH <= HELD);
    assert(landing(SIX, 2) + HIGH <= LOW_DST);
    assert(LOW_DST + ROWS * 2 * LOW < RING_HI);
    assert(raw_addr(9) != raw_addr(10) && raw_addr(9) == raw_addr(11));
    for (unsigned f = 0; f < 3; ++f) {
        for (unsigned i = 0; i < 3; ++i) {
            unsigned bytes = bytes_for(f);
            unsigned first = next_cut(cart_for(f, i), bytes);
            assert((cart_for(f,i) | landing(f,i) | first | bytes) % 8 == 0);
            assert(bytes == first || next_cut(cart_for(f,i)+first, bytes-first) == bytes-first);
        }
    }
    for (unsigned r = 0; r < 2; ++r) {
        best_pair b = {scaled(exact_dot(9, 0), fp32(scale_bits(9, 0, r))*ACT_SCALE), 1152};
        for (unsigned band = 10; band <= 11; ++band) {
            unsigned candidates = 0;
            best_pair previous = b;
            for (unsigned row = 0; row < ROWS; ++row) {
                uint8_t low[LOW];
                for (unsigned j = 0; j < LOW; ++j)
                    low[j] = low_byte(band,row,j);
                int exact = exact_dot(band,row);
                int omitted = omitted_dot(low,act);
                int coarse = exact-omitted;
                assert(omitted >= a.lower && omitted <= a.upper);
                float c = fp32(scale_bits(band,row,r))*ACT_SCALE;
                unsigned id = band*ROWS+row;
                if (can_win(coarse,a,c,id,previous)) {
                    ++candidates;
                    assert(row == (band == 10 ? ROW10 : ROW11));
                } else {
                    best_pair same = previous;
                    consider(&same,id,scaled(exact,c));
                    assert(same.id == previous.id);
                }
                consider(&b,id,scaled(exact,c));
            }
            assert(candidates == r);
            assert(b.id == ((r && band == 11) ? 11*ROWS+ROW11 : 1152));
        }
    }
}

int main(int argc, char **argv)
{
    check();
    if (argc == 1) {
        puts("checked W10/W11 seed, bounds, tie, refinements and PI cuts");
        return 0;
    }
    assert(argc == 2 && !strcmp(argv[1],"carrier"));
    const size_t bytes = CART_LOW-CARRIER+2*ROWS*LOW;
    uint8_t *rom = calloc(bytes,1);
    assert(rom);
    for (unsigned r = 0; r < 2; ++r)
        packet(rom+seed_cart(r)-CARRIER,NATIVE,9,r);
    for (unsigned f = 0; f < 3; ++f)
        for (unsigned i = 0; i < 3; ++i)
            packet(rom+cart_for(f,i)-CARRIER,f,i+10,false);
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned r = 0; r < ROWS; ++r)
            for (unsigned j = 0; j < LOW; ++j)
                rom[low_cart(i,r)-CARRIER+j] = low_byte(i+10,r,j);
    bool ok = fwrite(rom,1,bytes,stdout) == bytes && fflush(stdout) == 0;
    free(rom);
    return !ok;
}
