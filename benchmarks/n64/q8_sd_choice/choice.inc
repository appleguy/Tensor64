
static const uint8_t choice_masks[625] = {
@MASKS@
};

static unsigned choice_code(unsigned a, unsigned b, unsigned c, unsigned d)
{
    return 125 * a + 25 * b + 5 * c + d;
}

/* Keep one audited implementation and require the target to perform the load. */
#ifdef __mips__
__attribute__((noipa))
#endif
static unsigned selected_ranks(char policy, unsigned code)
{
    if (policy == 'b')
        return 0;
    if (policy == 'r')
        return 8;
    return ((const volatile uint8_t *)choice_masks)[code];
}

#ifdef __mips__
static unsigned carry_ranks;
#endif
