static _Alignas(64) output_vector output2;
static float expected2[ROWS];

static float input2_word(unsigned i)
{
    return -input_word(COLS-1-i);
}

static void prepare_pair(void)
{
    memset(&input2,0xa5,sizeof input2);
    for (unsigned i=0; i<COLS; ++i)
        input2.vox[i] = input2_word(i);
    for (unsigned r=0; r<ROWS; ++r)
        expected2[r] = oracle_row(current.vox+r*STRIDE,input2.vox);
}

static void reset_pair(void)
{
    memset(&output2,0xa5,sizeof output2);
}

static void __attribute__((noinline)) project_decode(void)
{
    for (unsigned r=0; r<ROWS; r+=2)
        decode_pair(current.vox+r*STRIDE,current.vox+(r+1)*STRIDE,
                    input.vox,input.vox,&output.vox[r],&output.vox[r+1]);
}

static void __attribute__((noinline)) project_serial(void)
{
    project_table();
    for (unsigned r=0; r<ROWS; ++r)
        output2.vox[r] = dot_table(current.vox+r*STRIDE,input2.vox,COLS);
}

static void __attribute__((noinline)) project_multi(void)
{
    for (unsigned r=0; r<ROWS; ++r) {
        const uint8_t *w = current.vox+r*STRIDE;
        prefill_pair(w,w,input.vox,input2.vox,&output.vox[r],&output2.vox[r]);
    }
}

static void (*const projects[])(void) = {
    project_table, project_decode, project_serial, project_multi
};

static inline __attribute__((unused)) unsigned impl_index(char impl)
{
    return impl == 't' ? 0 : impl == 'd' ? 1 : impl == 's' ? 2 : 3;
}

static checks verify_pair(bool paired)
{
    checks c = verify();
    c.guards += guard_errors(input2.before,input2.after) +
                guard_errors(output2.before,output2.after);
    for (unsigned i=0; i<COLS; ++i)
        c.inputs += bits_of(input2.vox[i]) != bits_of(input2_word(i));
    for (unsigned r=0; r<ROWS; ++r) {
        const uint32_t want = paired ? bits_of(expected2[r]) : 0xa5a5a5a5;
        c.logits += bits_of(output2.vox[r]) != want;
    }
    return c;
}
