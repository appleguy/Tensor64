static bool host_quantizer(void)
{
    /* Choose exactly 1.0f for the scale, with ties, values on either
     * side, signed zeros, and both legal endpoints. */
    static const float special[] = {
        2047.0f, -2047.0f, 0.5f, -0.5f, 1.5f, -1.5f,
        0.499f, -0.499f, 0.501f, -0.501f, 0.0f, -0.0f,
    };
    static const int16_t expected_a12[] = {2047,-2047,1,-1,2,-2,0,0,1,-1,0,0};
    memset(input.vox,0,sizeof input.vox);
    memcpy(input.vox,special,sizeof special);
    prepare_activation();
    prepare_reference();
    if (bits_of(scales[0]) != 0x3f800000 || bits_of(scales[1]))
        return false;
    for (unsigned i = 0; i < sizeof expected_a12/sizeof *expected_a12; ++i)
        if (activation[0][0][i] != expected_a12[i] || reference_codes[0][i] != expected_a12[i])
            return false;
    for (unsigned i = 0; i < GROUP; ++i)
        if (activation[0][1][i] != 0)
            return false;
    return true;
}
