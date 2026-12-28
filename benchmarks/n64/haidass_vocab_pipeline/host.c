#include "schedule.h"
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

static bool intersects(unsigned a, unsigned b)
{
    return landing[a] < landing[b] + BAND && landing[b] < landing[a] + BAND;
}

static void check_boot_handoff(void)
{
    const uint32_t boot = 0x03071240;
    const boot_receipt fallback = {.tuple = boot, .reads_ok = true};
    assert(boot_audit_ok(&fallback, boot, false));
    assert(!boot_audit_ok(&fallback, boot, true));

    const boot_receipt image = {.tuple = boot, .reads_ok = true,
        .fast = 0x5b00001f, .trace = 0x08000000, .irq_before = true, .irq_after = true};
    assert(boot_audit_ok(&image, boot, true));
    assert(!boot_audit_ok(&image, boot, false));
    boot_receipt bad = image;
    bad.armed = true;
    assert(!boot_audit_ok(&bad, boot, true));
    bad = image;
    bad.tuple = 0x000f0028;
    assert(!boot_audit_ok(&bad, boot, true));
    bad = image;
    bad.fast = 0x5b06001f;
    assert(!boot_audit_ok(&bad, boot, true));
    bad = image;
    bad.trace = 0x88000000;
    assert(!boot_audit_ok(&bad, boot, true));
    bad = image;
    bad.irq_after = false;
    assert(!boot_audit_ok(&bad, boot, true));
    bad = image;
    bad.reads_ok = false;
    assert(!boot_audit_ok(&bad, boot, true));
    for (unsigned bit = 1; bit <= 8; bit <<= 1) {
        bad = image;
        bad.pi_before = bit;
        assert(!boot_audit_ok(&bad, boot, true));
        bad = image;
        bad.pi_after = bit;
        assert(!boot_audit_ok(&bad, boot, true));
    }
}

int main(void)
{
    check_boot_handoff();
    assert(strcmp(pipe_arms, "sppsspps") == 0);
    assert(raw_addr(0) == raw_addr(2) && raw_addr(1) == RAW + RAW_BYTES);
    assert(score_addr(0) == score_addr(2) && score_addr(1) == SCORE + 4 * ROWS);
    unsigned piece = 0;
    for (unsigned b = 0; b < PIPE_READY; b++) {
        assert(landing[b] >= RING_LO && landing[b] + BAND <= RING_HI);
        unsigned first_live = 0;
        for (unsigned old = 0; old < b; old++)
            if (intersects(old, b))
                first_live = old + 1;
        assert(first_live == release[b]);
        if (b == 0)
            continue;
        unsigned offset = 0;
        do {
            assert(piece < PIPE_WIRES);
            wire w = wires[piece++];
            assert(w.band == b && w.offset == offset && w.bytes);
            assert((wire_cart(w) % PAGE) + w.bytes <= PAGE);
            assert(((wire_dest(w) | wire_cart(w) | w.bytes) & 15u) == 0);
            offset += w.bytes;
        } while (offset < BAND);
        assert(offset == BAND);
    }
    assert(piece == PIPE_WIRES);
    for (unsigned pipe = 0; pipe < 2; pipe++) {
        unsigned retired = 0, live[2] = {PIPE_BANDS, PIPE_BANDS};
        for (unsigned i = 0; i < PIPE_BANDS; i++) {
            assert(retired >= release[i + 1]);
            assert(live[i % 2] == PIPE_BANDS);
            live[i % 2] = i;
            if (pipe && i) {
                assert(live[retired % 2] == i - 1);
                live[retired++ % 2] = PIPE_BANDS;
            } else if (!pipe) {
                assert(live[retired % 2] == i);
                live[retired++ % 2] = PIPE_BANDS;
            }
        }
        if (pipe) {
            assert(live[retired % 2] == PIPE_BANDS - 1);
            retired++;
        }
        assert(retired == PIPE_BANDS);
    }
    float best = -0x1p120f;
    unsigned winner = 0;
    float measured_best = best;
    unsigned measured_winner = winner;
    static int32_t raw[GROUPS * ROWS];
    float scales[ROWS], out[ROWS], oracle[ROWS];
    for (unsigned b = 0; b < PIPE_BANDS; b++) {
        for (unsigned r = 0; r < ROWS; r++) {
            int64_t dot = 0;
            scales[r] = fp32(scale_bits(b, r));
            for (unsigned g = 0; g < GROUPS; g++) {
                int32_t d = ref_group(b, r, g);
                dot += d;
                raw[g * ROWS + r] = 256 * d;
            }
            float score = (float)dot * (fp32(scale_bits(b, r)) * ACT_SCALE);
            oracle[r] = score;
            if (score > best) {
                best = score;
                winner = b * ROWS + r;
            }
        }
        scaled_rows(raw, scales, out, b, &measured_winner, &measured_best);
        assert(memcmp(out, oracle, sizeof(out)) == 0);
    }
    assert(measured_winner == winner && measured_best == best);
    printf("host bands=%u split_wires=%u ring=[%u,%u) winner=%u boot_handoff=ok\n",
           PIPE_BANDS, PIPE_WIRES, RING_LO, RING_HI, winner);
}
