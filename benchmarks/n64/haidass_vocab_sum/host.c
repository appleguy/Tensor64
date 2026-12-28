/* check_donor supplies the selected HVP layout, boot and score oracles. */
static uint32_t combine(uint32_t a, uint32_t b)
{
    unsigned md = (a & 65535u) + (b & 65535u);
    unsigned hi = (a >> 16) + (b >> 16) + (md >> 16);
    return (hi << 16) | (md & 65535u);
}

static int32_t lanes(unsigned b, unsigned r, unsigned g, bool edge)
{
    uint32_t v[8] = {0};
    for (unsigned j = 0; j < GROUP; j++) {
        unsigned k = g*GROUP+j;
        int a = edge ? edge_act(k) : activation(k);
        int w = edge ? edge_code(g,r,j) : (int)expected_byte(b*BAND + (g*ROWS+r)*GROUP+j);
        if (w > 127) w -= 256;
        v[j%8] += (uint32_t)(a*w) << 8;
    }
    for (unsigned stride=1; stride < 8; stride*=2)
        for (unsigned i=0; i<8; i+=2*stride)
            v[i] = combine(v[i], v[i+stride]);
    int32_t raw;
    memcpy(&raw, v, sizeof(raw));
    return raw;
}

int main(void)
{
    check_donor();
    assert(edge_sum(0)==134217712 && edge_sum(1)==134217712 && edge_sum(2)==-134217728);
    for (unsigned b=0; b<=PIPE_BANDS; b++) {
        bool edge = b==PIPE_BANDS;
        float best = -0x1p120f;
        unsigned winner = ROWS;
        for (unsigned r=0; r<ROWS; r++) {
            int32_t sum = 0;
            for (unsigned g=0; g<GROUPS; g++) {
                int32_t raw = lanes(b,r,g,edge);
                int32_t dot = edge ? edge_dot(g,r) : ref_group(b,r,g);
                assert(raw == 256*dot && (raw >> 8) == dot);
                sum += raw >> 8;
            }
            if (edge) {
                assert(sum == edge_sum(r));
                float score = (float)sum*ACT_SCALE;
                if (score > best) { best = score; winner = r; }
            }
        }
        if (edge) assert(winner==0);
    }
    printf("HVS host 20480 wrapped group dots, 128 edge sums, strict tie row 0, 12-case order=%s PASS\n",pipe_arms);
    return 0;
}

// sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.259
