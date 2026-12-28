static int prior_main(int argc, char **argv);

int main(int argc, char **argv)
{
    if (argc > 1)
        return prior_main(argc, argv);
    uint32_t words[4*MIX_JOBS] = {0};
    assert(!batch_words(words, accepted_lba[1]));
    assert(!batch_words(words, accepted_lba[0]-1) && words[0] == 0);
    assert(batch_words(words, accepted_lba[0]));
    for (unsigned i = 0; i < MIX_JOBS; ++i) {
        const uint32_t *w = words + 4*i;
        assert(w[0] == 0x6e5 && w[2] == 56832);
        assert(w[1] == 0x02000000u + 131072*i);
        assert(w[3] == 6888736u + 256*i && w[3]+111 <= 6890784);
        assert(w[1]+w[2] < mixed_cart[0]+MIX_BYTES);
    }
    for (unsigned i = 0; i < sizeof physical_arms-1; i+=2)
        assert(physical_arms[i] != physical_arms[i+1]);
    assert(mixed_offsets[0]+MIX_SECTORS < mixed_offsets[1]);
    printf("V6HD,HOST,jobs=8,sectors=111,bytes=454656,ok=1\n");
    return prior_main(argc, argv);
}
