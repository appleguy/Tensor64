/* HOST: output-major/input-minor binary32 linear order for the Run 3 fixture. */
#include <math.h>
#include <stddef.h>

int t64_student_linear_f32(const float *inputs, const float *weights,
                           unsigned tokens, unsigned input_width,
                           unsigned output_width, float *outputs) {
    if (inputs == NULL || weights == NULL || outputs == NULL
            || tokens == 0 || input_width == 0 || output_width == 0)
        return 0;
    for (size_t i = 0; i < (size_t)tokens * input_width; ++i)
        if (!isfinite(inputs[i])) return 0;
    for (size_t i = 0; i < (size_t)output_width * input_width; ++i)
        if (!isfinite(weights[i])) return 0;
    for (unsigned token = 0; token < tokens; ++token) {
        for (unsigned out = 0; out < output_width; ++out) {
            float accumulator = 0.0f;
            for (unsigned in = 0; in < input_width; ++in) {
                volatile float product = inputs[(size_t)token * input_width + in]
                                       * weights[(size_t)out * input_width + in];
                volatile float next = accumulator + product;
                accumulator = next;
            }
            outputs[(size_t)token * output_width + out]
                = accumulator == 0.0f ? 0.0f : accumulator;
        }
    }
    return 1;
}
