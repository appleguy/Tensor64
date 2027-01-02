#include "two_step.h"

static float size_of(float v) { return v < 0.0f ? -v : v; }
static int nearest(float v) { return (int)(v < 0.0f ? v - 0.5f : v + 0.5f); }

unsigned two_step_first(int16_t *image, const float *x, unsigned cols)
{
    const unsigned groups = cols / 32;
    float top = 0.0f, most = 0.0f;
    for (unsigned g = 0; g < groups; ++g) {
        float sum = 0.0f;
        for (unsigned i = 0; i < 32; ++i) {
            const float a = size_of(x[32 * g + i]);
            sum += a;
            if (a > top) top = a;
        }
        if (sum > most) most = sum;
    }
    /* Rounding adds at most half a code a column, 16 a group. */
    const float by_sum = most > 0.0f ? (TWO_STEP_LIMIT - 16) / most : 0.0f, by_top = top > 0.0f ? 127.0f / top : 0.0f;
    const float unit = by_sum < by_top ? by_sum : by_top;
    int16_t *bias = image + cols;
    for (unsigned g = 0; g < groups; ++g) {
        int even = 0, odd = 0;
        for (unsigned i = 0; i < 32; i += 2, x += 2, image += 2) {
            const int a = nearest(x[0] * unit), b = nearest(x[1] * unit);
            image[0] = (int16_t)(16 * a);
            image[1] = (int16_t)(4 * b);
            even += a;
            odd += b;
        }
        *bias++ = (int16_t)(-24 * (even + odd));
        *bias++ = (int16_t)(2 * ((3 * even - odd) >> 1));       /* -2 x (-1.5 sum + 2 odd, rounded up) */
    }
    while ((uintptr_t)(bias - (image - cols)) % 8) *bias++ = 0;
    static const uint16_t constants[8] = {0x3003, 0xc00c, 2048, 1, 0x8000};
    for (unsigned i = 0; i < 8; ++i) *bias++ = (int16_t)constants[i];
    return (unsigned)(bias - (image - cols)) * 2;
}

float two_step_second(int16_t *code, const float *x, unsigned cols)
{
    const float total = (float)((0x7f000000u / (127u * 64u)) - cols);      /* the sum of codes that fits 32 bits */
    float top = 0.0f, sum = 0.0f;
    for (unsigned i = 0; i < cols; ++i) {
        const float a = size_of(x[i]);
        sum += a;
        if (a > top) top = a;
    }
    float step = top / 2047.0f;
    if (sum > step * total) step = sum / total;
    const float unit = step > 0.0f ? 1.0f / step : 0.0f;
    for (unsigned i = 0; i < cols; ++i) code[i] = (int16_t)nearest(x[i] * unit);
    return step;
}

int32_t two_step_margin(const int16_t *code, unsigned cols, double weight_sum, double scale_sum)
{
    int32_t sum = 0;
    for (unsigned i = 0; i < cols; ++i) sum += code[i] < 0 ? -code[i] : code[i];
    return (int32_t)(weight_sum / 1024.0 + 4.0 * (scale_sum / 16.0 + cols / 32) + sum * 127.0 / 64.0) + 1;
}

void two_step_clear(struct two_step_list *list)
{
    for (unsigned i = 0; i < TWO_STEP_KEEP; ++i) list->key[i] = INT32_MIN;
    list->rows = 0;
}

int two_step_offer(struct two_step_list *list, const int16_t *out, unsigned blocks, unsigned row)
{
    int32_t *heap = list->key;
    const uint16_t *flags = (const uint16_t *)out + 256;
    for (unsigned b = 0; b < blocks; ++b, out += 16, row += 16)
        for (unsigned f = flags[b], i = 0; f; f >>= 1, ++i) {
            const int32_t key = out[i] * 65536 + (int32_t)(0xffffu - row - i);
            if (!(f & 1u) || key <= heap[0]) continue;
            unsigned at = 0;
            for (unsigned next; (next = 2 * at + 1) < TWO_STEP_KEEP; at = next) {
                if (next + 1 < TWO_STEP_KEEP && heap[next + 1] < heap[next]) ++next;
                if (key <= heap[next]) break;
                heap[at] = heap[next];
            }
            heap[at] = key;
            ++list->rows;
        }
    /* A later row with the same score loses, so only a better one is of use. */
    const int least = heap[0] >> 16;
    return least < 32767 && heap[0] != INT32_MIN ? least + 1 : least;
}

unsigned two_step_rows(const struct two_step_list *list, uint16_t *row)
{
    unsigned count = 0;
    for (unsigned i = 0; i < TWO_STEP_KEEP; ++i) {
        if (list->key[i] == INT32_MIN) continue;
        const uint16_t id = (uint16_t)(0xffffu - (unsigned)(list->key[i] & 0xffff));
        unsigned at = count++;
        for (; at && row[at - 1] > id; --at) row[at] = row[at - 1];
        row[at] = id;
    }
    return count;
}
