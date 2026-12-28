static void __attribute__((noinline)) project_adjacent(void)
{
    for (unsigned r = 0; r < ROWS; r += 2) {
        const uint8_t *w = current.vox + r * STRIDE;
        decode_adjacent(w, w+BLOCK, input.vox, input.vox, &output.vox[r], &output.vox[r+1]);
    }
}

static void __attribute__((noinline)) project_blocked(void)
{
    memset(output.vox, 0, sizeof output.vox);
    const uint8_t *w = current.vox;
    for (unsigned tile = 0; tile < ROWS; tile += STRIPE) {
        for (unsigned g = 0; g < GROUPS; ++g) {
            const float *x = input.vox + g * GROUP;
            for (unsigned r = tile; r < tile + STRIPE; r += 2, w += 2 * BLOCK)
                add_block_pair(w, w+BLOCK, x, &output.vox[r], &output.vox[r+1]);
        }
    }
}

static void (*const projects[])(void) = {project_decode, project_adjacent, project_blocked};
static const char implementations[] = "cpbcpbbpcbpc";
