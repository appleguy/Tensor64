enum { A12_MAX = 2047, DOT_BOUND = 32*128*A12_MAX };
_Static_assert(DOT_BOUND == 8384512 && DOT_BOUND < (1<<23) &&
               DOT_BOUND <= INT32_MAX/256, "signed dot and returned scaled slices");

static float reference_scales[COLS/GROUP];

/* Same FP32 division and half-away sequence as the pinned q8_head_prepare.
 * Write the signed halfwords directly to the three DMA-ready strips. */
static void prepare_a12(const float *x, int16_t dst[STRIPS][GROUPS][GROUP], float *out_scales)
{
    for (unsigned s = 0; s < STRIPS; ++s) {
        for (unsigned g = 0; g < GROUPS; ++g, x += GROUP) {
            float max_abs = 0.0f;
            for (unsigned i = 0; i < GROUP; ++i)
                max_abs = fmaxf(max_abs,fabsf(x[i]));
            const float scale = max_abs / 2047.0f;
            out_scales[s*GROUPS+g] = scale;
            if (scale == 0.0f) {
                memset(dst[s][g],0,sizeof dst[s][g]);
                continue;
            }
            for (unsigned i = 0; i < GROUP; ++i) {
                const float units = x[i] / scale;
                int q = (int)(units + (units < 0.0f ? -0.5f : 0.5f));
                if (q < -A12_MAX)
                    q = -A12_MAX;
                if (q > A12_MAX)
                    q = A12_MAX;
                dst[s][g][i] = (int16_t)q;
            }
        }
    }
}

static void prepare_activation(void)
{
    prepare_a12(input.vox,activation,scales);
}

/* Scalar oracle on the original FP32 vector. Explicit staged FP32
 * rounding and an independent magnitude walk make the check reproducible. */
static void prepare_reference(void)
{
    for (unsigned g = 0; g < COLS/GROUP; ++g) {
        const float *x = input.vox+g*GROUP;
        float max_abs = 0.0f;
        for (unsigned i = 0; i < GROUP; ++i) {
            const float abs_x = fabsf(x[i]);
            if (abs_x > max_abs)
                max_abs = abs_x;
        }
        volatile float scale = max_abs / 2047.0f;
        reference_scales[g] = scale;
        for (unsigned i = 0; i < GROUP; ++i) {
            int value = 0;
            if (scale != 0.0f) {
                volatile float units = x[i] / scale;
                volatile float shifted = units >= 0.0f ? units+0.5f : units-0.5f;
                value = (int)shifted;
                value = value < -A12_MAX ? -A12_MAX : value;
                value = value > A12_MAX ? A12_MAX : value;
            }
            reference_codes[g][i] = (int16_t)value;
        }
    }
}

static float reference_dot(const uint8_t *row)
{
    float sum = 0.0f;
    for (unsigned g = 0; g < COLS/GROUP; ++g, row += BLOCK) {
        int32_t dot = 0;
        for (unsigned i = 0; i < GROUP; ++i) {
            const int32_t weight = (int32_t)row[2+i]-(row[2+i] >= 128 ? 256 : 0);
            dot += weight*reference_codes[g][i];
        }
        const uint16_t h = (uint16_t)(row[0] | row[1]<<8);
        const float combined_scale = reference_scales[g]*q8_head_half(h);
        const float contribution = (float)dot*combined_scale;
        sum += contribution;
    }
    return sum;
}
