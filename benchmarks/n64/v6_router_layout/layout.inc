/* Each FP32 accumulation follows increasing column order, starting at +0. */
static float fixture_weight(bool ties, unsigned e, unsigned i)
{
    if (ties)
        return i == 0 ? (float)(3-(int)(e/3)) : ((e+i)&1 ? -0.0f : 0.0f);
    return val(e*D+i+0xecd4,0x1p-13f);
}

static bool panel_arm(char arm)
{
    return arm == 'e' || arm == 'p';
}

static bool post_arm(char arm)
{
    return arm == 'b' || arm == 's' || arm == 'p';
}

/* Synthetic equivalent of the offline file transform. Only one table exists.
 * The native row and panel members have the same extent and alignment. */
static void fill_weights(bool ties, bool panel)
{
    for (unsigned e = 0; e < EXPERTS; ++e)
        for (unsigned i = 0; i < D; ++i) {
            const float value = fixture_weight(ties,e,i);
            if (panel)
                weights.panel[e/4][i][e%4] = value;
            else
                weights.row[e][i] = value;
        }
}

static __attribute__((noinline)) void norm_native(void)
{
    float sum = 0.0f;
    for (unsigned i = 0; i < D; i += 4) {
        const float a = residual[i], b = residual[i+1];
        const float c = residual[i+2], d = residual[i+3];
        sum += a*a;
        sum += b*b;
        sum += c*c;
        sum += d*d;
    }
    const float inv = 1.0f/sqrtf(sum/D+1e-5f);
    for (unsigned i = 0; i < D; i += 4) {
        normalized[i]   = (residual[i]  *inv)*norm_native_weights[i];
        normalized[i+1] = (residual[i+1]*inv)*norm_native_weights[i+1];
        normalized[i+2] = (residual[i+2]*inv)*norm_native_weights[i+2];
        normalized[i+3] = (residual[i+3]*inv)*norm_native_weights[i+3];
    }
}

static __attribute__((noinline)) void scores_row4(void)
{
    for (unsigned e = 0; e < EXPERTS; e += 4) {
        float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
        for (unsigned i = 0; i < D; ++i) {
            const float x = normalized[i];
            a += x*weights.row[e][i];
            b += x*weights.row[e+1][i];
            c += x*weights.row[e+2][i];
            d += x*weights.row[e+3][i];
        }
        logits[e] = a;
        logits[e+1] = b;
        logits[e+2] = c;
        logits[e+3] = d;
    }
}

static __attribute__((noinline)) void scores_panel4(void)
{
    for (unsigned g = 0; g < EXPERTS/4; ++g) {
        float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
        for (unsigned i = 0; i < D; ++i) {
            const float x = normalized[i];
            const float *w = weights.panel[g][i];
            a += x*w[0];
            b += x*w[1];
            c += x*w[2];
            d += x*w[3];
        }
        logits[4*g] = a;
        logits[4*g+1] = b;
        logits[4*g+2] = c;
        logits[4*g+3] = d;
    }
}

typedef void (*stage)(void);

static stage norm_for(char arm)
{
    return arm == 'a' || arm == 'b' ? norm_exact : norm_native;
}

static stage scores_for(char arm)
{
    switch (arm) {
        case 'a': return scores_interleaved;
        case 'b': return scores_exact;
        case 'r':
        case 's': return scores_row4;
        default: return scores_panel4;
    }
}
