/* TB_IS_STOP covers both native stop IDs, including a stop at prefill. */
static int decode_three(int first,int tokens[3],unsigned *steps,void (*boundary)(unsigned))
{
    int input=first;
    while (*steps<3 && !TB_IS_STOP(input)) {
        int output=tb_step(input);
        tokens[(*steps)++]=output;
        boundary(2+*steps);
        if (output<0 || output>=TB_VOCAB) return -1;
        input=output;
    }
    return 0;
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
