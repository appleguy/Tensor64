int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "carrier")) {
        for (unsigned i = 0; i < CARRIER_SIZE; ++i)
            fputc(carrier_byte(i), stdout);
        return ferror(stdout) != 0;
    }
    if (hint_host())
        return 1;

    uint8_t storage[FULL + 2 * LAND_GUARD];
    uint8_t *const dst = storage + LAND_GUARD;
    for (unsigned i = 0; i < sizeof landings / sizeof *landings; ++i) {
        const Landing l = landings[i];
        if (!valid_landing(l))
            return 2;
        memset(storage, 0xa5, sizeof storage);
        CarrierErrors bad = inspect(dst, l, false);
        if (bad.data || bad.guard)
            return 3;
        for (unsigned j = 0; j < l.bytes; ++j)
            dst[l.dst - TARGET + j] = carrier_byte(l.offset + j);
        bad = inspect(dst, l, true);
        if (bad.data || bad.guard)
            return 4;
        dst[l.dst - TARGET] ^= 1;
        storage[0] ^= 1;
        bad = inspect(dst, l, true);
        if (bad.data != 1 || bad.guard != 1)
            return 5;
    }
    if (valid_landing((Landing){'x', 0x1ef00, TARGET, QUERY}) ||
        valid_landing((Landing){'x', 0x1000, TARGET + LEFT, FULL}))
        return 6;
    puts("V6HL,HOST,geometry=3,hint_fixtures=3,negative=1,ok=1");
    return 0;
}
