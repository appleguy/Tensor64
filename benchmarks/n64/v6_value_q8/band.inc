static void __attribute__((noinline)) project_scalar(void)
{
    for (unsigned r = 0; r < ROWS; ++r)
        output.vox[r] = dot(current.vox+r*STRIDE,input.vox,COLS);
}

static void __attribute__((noinline)) project_table(void)
{
    for (unsigned r = 0; r < ROWS; ++r)
        output.vox[r] = dot_table(current.vox+r*STRIDE,input.vox,COLS);
}

static void reference(void)
{
    for (unsigned r = 0; r < ROWS; ++r)
        expected[r] = oracle_row(current.vox+r*STRIDE,input.vox);
}

static unsigned guard_errors(const uint8_t *a, const uint8_t *b)
{
    unsigned errors = 0;
    for (unsigned i = 0; i < GUARD; ++i)
        errors += (a[i] != 0xa5) + (b[i] != 0xa5);
    return errors;
}

typedef struct { unsigned logits, guards, inputs; } checks;

static checks verify(void)
{
    checks c = {0};
    for (unsigned r = 0; r < ROWS; ++r)
        c.logits += bits_of(expected[r]) != bits_of(output.vox[r]);
    c.guards = guard_errors(current.before,current.after) +
               guard_errors(input.before,input.after) +
               guard_errors(output.before,output.after);
    for (unsigned i = 0; i < COLS; ++i)
        c.inputs += bits_of(input.vox[i]) != bits_of(input_word(i));
    for (unsigned i = 0; i < PAYLOAD; ++i)
        c.inputs += current.vox[i] != payload_byte(i,false);
    return c;
}
