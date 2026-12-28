"""W8 folded FFN norm/router hint on saved fixed histories."""
import v6_early_router as early
original = early.observe

def observe(transform, *, a12):
    code = original(transform, a12=a12)
    start = code.index("    if (norm(l->ffn_norm, 1)", code.index("static int early_rank"))
    end = code.index("    for (int e = 0; e < EXPERTS; ++e)\n        if (!isfinite", start)
    code = code[:start] + r'''
    static int8_t packed[LAYERS][EXPERTS][D];
    static float scale[LAYERS][EXPERTS];
    static unsigned ready;
    if (!(ready & (1u << layer))) {
        float norm_weights[D];
        if (tb_read(l->ffn_norm, buffer, D*4)) return -1;
        for (int i=0; i<D; ++i) norm_weights[i]=from_bits(u32(buffer+i*4));
        if (tb_read(l->router, buffer, EXPERTS*D*4)) return -1;
        for (int e=0; e<EXPERTS; ++e) {
            float folded[D], max_abs=0;
            for (int i=0; i<D; ++i) {
                folded[i]=norm_weights[i]*from_bits(u32(buffer+(e*D+i)*4));
                max_abs=fmaxf(max_abs,fabsf(folded[i]));
            }
            scale[layer][e]=max_abs/127.0f;
            for (int i=0; i<D; ++i) {
                float q=scale[layer][e] ? folded[i]/scale[layer][e] : 0;
                int n=(int)(q+(q<0 ? -0.5f : 0.5f));
                if (n>127) n=127;
                if (n< -127) n= -127;
                packed[layer][e][i]=n;
            }
        }
        ready |= 1u << layer;
    }
    float peak=0, weights[EXPERTS];
    int16_t activation[D];
    for (int i=0; i<D; ++i) peak=fmaxf(peak,fabsf(s->residual[i]));
    float act_scale=peak/2047.0f;
    for (int i=0; i<D; ++i) {
        float q=act_scale ? s->residual[i]/act_scale : 0;
        int n=(int)(q+(q<0 ? -0.5f : 0.5f));
        if (n>2047) n=2047;
        if (n< -2047) n= -2047;
        activation[i]=n;
    }
    for (int e=0; e<EXPERTS; ++e) {
        int32_t dot=0;
        for (int i=0; i<D; ++i) dot+=(int32_t)packed[layer][e][i]*activation[i];
        weights[e]=(float)dot*scale[layer][e];
    }
''' + code[end:]
    return code

if __name__ == "__main__":
    early.observe = observe
    early.main()
