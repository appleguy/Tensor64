
#line 1 "host.inc"
static int down_carrier(void)
{
    static const uint8_t zeros[DOWN_PI_PAGE];
    unsigned offset = DOWN_ASSET;
    for (int q6 = 1; q6 >= 0; --q6) {
        const unsigned src = down_source(q6), n = down_bytes(q6);
        if (offset > src || !down_packet(q6))
            return 1;
        while (offset < src) {
            const unsigned gap = src-offset > DOWN_PI_PAGE ? DOWN_PI_PAGE : src-offset;
            if (fwrite(zeros,1,gap,stdout) != gap)
                return 1;
            offset += gap;
        }
        for (unsigned i = 0; i < n; ++i)
            if (fputc(down_byte(q6,i),stdout) == EOF)
                return 1;
        offset += n;
    }
    return fflush(stdout) == EOF;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return down_carrier();
    if (donor_main(argc,argv))
        return 1;
    for (unsigned q6 = 0; q6 < 2; ++q6) {
        if (!down_packet(q6))
            return 1;
        for (unsigned edge = 0; edge < 3; ++edge) {
            final_gate();
            if (edge == 1)
                memset(inputs[0],0,sizeof inputs[0]);
            if (edge == 2) {
                inputs[1][0] = -32.0f;
                inputs[1][1] = 32.0f;
            }
            prep_oracle(q6);
            prepare(down_shape(q6));
            float coeff[SLABS];
            if (q6)
                for (unsigned s = 0; s < SLABS; ++s)
                    if (!t64_q6_scale_prepare_vr4300(alpha[s],coeff+s))
                        return 1;
            if (check_bytes(activation(q6),&expected_activation,activation_bytes(q6)) ||
                check_coeff(q6,coeff))
                return 1;
        }
    }
    printf("V6AD,HOST,formats=2,fixtures=6,pi_bytes=45824,ok=1\n");
    for (unsigned i = 0; i < sizeof schedule-1; i += 2)
        if (schedule[i] == schedule[i+1])
            return 1;
    return strcmp(schedule,"saassaas") != 0;
}
