int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier")) {
        for (unsigned i = 0; i < PAYLOAD; ++i)
            fputc(payload_byte(i,true),stdout);
        return ferror(stdout) != 0;
    }
    for (unsigned i = 0; i < 256; ++i)
        if (bits_of(byte_float[i]) != bits_of((float)((int)i-(i >= 128 ? 256 : 0))))
            return 1;
    for (unsigned i = 0; i < 65536; ++i) {
        if ((i&0x7fff) >= 0x7c00)
            continue;
        uint8_t h[] = {i&255,i>>8};
        if (bits_of(scale_of(h)) != bits_of(oracle_scale(h)))
            return 2;
    }

    prepare();
    reference();
    for (unsigned mode = 0; mode < 2; ++mode) {
        memset(&output,0xa5,sizeof output);
        (mode ? project_table : project_scalar)();
        checks c = verify();
        if (c.logits || c.guards || c.inputs)
            return 3;
        output.before[0] ^= 1;
        current.vox[0] ^= 1;
        c = verify();
        if (c.guards != 1 || c.inputs != 1)
            return 4;
        current.vox[0] ^= 1;
    }
    printf("V6V,HOST,methods=2,logits=128,half_finite=63488,codes=256,ok=1\n");
    return 0;
}
